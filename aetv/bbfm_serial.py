"""RadioFoundry half-duplex 8 kHz PCM transport for BBFM."""

import binascii
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain, pairwise
import math
from queue import Full, Queue
import statistics
import struct
from threading import Event, Thread
import time

COMMAND = 0x25
GET_VIEW, RADIO, VFO_SET = 0x09, 0x0a, 5
BLOCK = 800
CAPACITY = 2048
INFO, OPEN_RX, OPEN_TX, STATUS, READ, WRITE, STOP, CHECK_WRITE, CHECK_READ, OPEN_SCALED, SCALED_INFO = range(11)
TX_RAM_INFO, OPEN_TIMED, FINISH_WRITE = 11, 12, 13
RX_FLAT_INFO = 14
OPEN_RX_BYPASS, RX_BYPASS_INFO = 15, 16
IDLE, RX, WAIT_PTT, TX = range(4)
BAD_ARG, UNAVAILABLE, REFUSED = 2, 4, 7
BYPASS_AVAILABLE, BYPASS_ACTIVE, BYPASS_RESTORED = 1, 2, 4
RX_FILTERS, VOICE_FILTER = 0x0700, 0x40
_BYPASS_REPORT = struct.Struct("<BHHHIII")
TIMED_TX_MAX_MS = 40_000


def _crc(body):
    return struct.pack("<H", binascii.crc_hqx(body, 0xffff))


@contextmanager
def buffered_tx(blocks, *, prime=True):
    """Overlap live audio encoding with cable I/O and prime about 0.8 s before PTT."""
    source = iter(blocks)
    queue = Queue(maxsize=8)
    stop = Event()
    failure = []

    def offer(item):
        while not stop.is_set():
            try:
                queue.put(item, timeout=.1)
                return True
            except Full:
                continue
        return False

    def produce():
        try:
            for chunk in source:
                if not offer(chunk):
                    break
        except Exception as exc:
            failure.append(exc)
        finally:
            try:
                close = getattr(source, "close", None)
                if close is not None:
                    close()
            except Exception as exc:
                if not failure:
                    failure.append(exc)
            offer(None)

    def consume():
        for chunk in iter(queue.get, None):
            yield chunk
        if failure:
            raise failure[0]

    producer = Thread(target=produce, name="bbfm-encoder", daemon=True)
    producer.start()
    try:
        chunks = consume()
        lead = []
        samples = 0
        if prime:
            for chunk in chunks:
                lead.append(chunk)
                samples += len(chunk)
                if samples >= 6400:
                    break
        yield chain(lead, chunks)
    finally:
        stop.set()
        producer.join(timeout=1.)


class StatusError(OSError):
    def __init__(self, operation, status):
        super().__init__(f"radio refused sample operation {operation} (status {status})")
        self.status = status
        self.operation = operation


@dataclass(frozen=True)
class RxBypassReport:
    flags: int
    rf_saved: int
    rf_active: int
    rf_restored: int
    modem_saved: int
    modem_active: int
    modem_restored: int

    @property
    def active(self):
        return bool(self.flags & BYPASS_ACTIVE)

    @property
    def restored(self):
        return bool(self.flags & BYPASS_RESTORED)


class Cable:
    def __init__(self, port):
        self.port = port
        self.sequence = 0
        self._tx_ram_version = 0
        if self.request(INFO) != b"FM25\x02":
            raise OSError("RadioFoundry FM sample streaming firmware is required")

    def scaled_supported(self):
        try:
            return self.request(SCALED_INFO) == b"BBFM\x01"
        except StatusError as exc:
            if exc.status == 2:
                return False
            raise

    def tx_ram_supported(self):
        try:
            reply = self.request(TX_RAM_INFO)
            self._tx_ram_version = reply[-1] if reply in (b"RAM\x01", b"RAM\x02") else 0
        except StatusError as exc:
            if exc.status not in (1, 2, 4):
                raise
            self._tx_ram_version = 0
        return self._tx_ram_version != 0

    def flat_rx_supported(self):
        try:
            return self.request(RX_FLAT_INFO) == b"RXF\x01"
        except StatusError as exc:
            if exc.status in (1, 2, 4):
                return False
            raise

    def _read(self, size):
        data = self.port.read(size)
        if len(data) != size:
            raise OSError("incomplete radio reply")
        return data

    def _exchange(self, command, payload):
        seq = self.sequence
        self.sequence = (seq + 1) & 255
        body = struct.pack("<BBH", command, seq, len(payload)) + payload
        wire = b"\xa5\x5a" + body + _crc(body)
        if self.port.write(wire) != len(wire):
            raise OSError("short radio write")
        head = self._read(6)
        if head == wire[:6]:
            if self._read(len(wire) - 6) != wire[6:]:
                raise OSError("programming cable echo mismatch")
            head = self._read(6)
        sof, cmd, echo, length = struct.unpack("<2sBBH", head)
        if (sof, cmd, echo) != (b"\xa5\x5a", command | 0x80, seq) or not 1 <= length <= 1024:
            raise OSError("invalid radio reply header")
        answer = self._read(length)
        if self._read(2) != _crc(head[2:] + answer):
            raise OSError("invalid radio reply CRC")
        return answer

    def request(self, op, data=b""):
        answer = self._exchange(COMMAND, bytes([op]) + data)
        if answer[0] == 3 and op in (WRITE, FINISH_WRITE):
            return None
        if answer[0]:
            if op in (OPEN_RX_BYPASS, RX_BYPASS_INFO) and len(answer) != 1:
                raise OSError("Invalid DM32 RX filter bypass error reply")
            raise StatusError(op, answer[0])
        return answer[1:]

    def _core_view(self):
        # GET_VIEW section zero returns a status byte, uptime, next section, and key=value lines.
        reply = self._exchange(GET_VIEW, b"\x00")
        if reply[0] or len(reply) < 6:
            raise OSError("Cannot read the DM32 operating frequency")
        lines = reply[6:].decode("ascii", errors="replace").splitlines()
        fields = dict(line.split("=", 1) for line in lines if "=" in line)
        if not fields.get("rx_hz", "").isdigit() or not fields.get("tx_hz", "").isdigit():
            raise OSError("DM32 frequency readback is incomplete")
        return fields

    def tune(self, hz, *, transmit=False):
        if not 0 < hz <= 1_000_000_000:
            raise ValueError("Enter a valid DM32 frequency in MHz.")
        target = str(hz)
        view = self._core_view()
        if view["rx_hz"] != target:
            ack = self._exchange(RADIO, struct.pack("<BI", VFO_SET, hz))
            if ack != b"\x00":
                raise OSError(f"DM32 refused to tune to {hz / 1e6:g} MHz")
            # The radio task applies VFO_SET asynchronously, after acknowledging the request.
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                view = self._core_view()
                if view["rx_hz"] == target:
                    break
                time.sleep(.025)
            else:
                raise OSError(f"DM32 did not tune to {hz / 1e6:g} MHz (read back {view['rx_hz']} Hz)")
        if transmit and view["tx_hz"] != target:
            raise OSError(f"DM32 TX is {view['tx_hz']} Hz. Select simplex for {hz / 1e6:g} MHz.")

    def rssi_label(self):
        value = self._core_view().get("rssi_dbm")
        return f"RSSI {value} dBm" if value is not None else "RSSI unavailable"

    def status(self):
        return struct.unpack("<BHH", self.request(STATUS))

    def _rx_bypass_report(self):
        reply = self.request(RX_BYPASS_INFO)
        if len(reply) != _BYPASS_REPORT.size:
            raise OSError("Invalid DM32 RX filter bypass report length")
        report = RxBypassReport(*_BYPASS_REPORT.unpack(reply))
        if report.flags not in (0, BYPASS_AVAILABLE, BYPASS_AVAILABLE | BYPASS_ACTIVE,
                                BYPASS_AVAILABLE | BYPASS_RESTORED):
            raise OSError("Invalid DM32 RX filter bypass report flags")
        if report.active and (report.rf_active != (report.rf_saved | RX_FILTERS)
                              or report.modem_active & VOICE_FILTER):
            raise OSError("DM32 RX filter bypass failed readback")
        if report.restored and ((report.rf_saved ^ report.rf_restored) & RX_FILTERS
                                or (report.modem_saved ^ report.modem_restored) & VOICE_FILTER):
            raise OSError("DM32 RX filter restoration failed readback")
        return report

    def rx_bypass_supported(self):
        # The FM25 command is present. Older firmware returns BAD_ARG for
        # the unknown subcommand, or UNAVAILABLE when the handler is absent.
        try:
            report = self._rx_bypass_report()
        except StatusError as exc:
            if exc.status in (BAD_ARG, UNAVAILABLE):
                return False
            raise
        if report.active:
            raise OSError("DM32 RX filter bypass is already in use")
        return bool(report.flags & BYPASS_AVAILABLE)

    def _stop_rx_bypass(self, active):
        if self.request(STOP):
            raise OSError("Invalid DM32 RX stop acknowledgement")
        until = time.monotonic() + 2
        while time.monotonic() < until:
            if self.status()[0] == IDLE:
                report = self._rx_bypass_report()
                if not report.active:
                    if not report.flags & BYPASS_AVAILABLE or (active is not None and (
                            not report.restored or report.rf_saved != active.rf_saved
                            or report.modem_saved != active.modem_saved)):
                        raise OSError("DM32 RX filter restoration could not be confirmed")
                    return
            time.sleep(.025)
        raise OSError("Timed out waiting for DM32 RX filter restoration")

    @contextmanager
    def rx_bypass_session(self, *, gain):
        if not 1 <= gain <= 32:
            raise ValueError("gain must be 1–32")
        active = None
        try:
            if self.request(OPEN_RX_BYPASS, bytes([gain])):
                raise OSError("Invalid DM32 RX filter bypass acknowledgement")
        except StatusError:
            # A CRC-verified refusal did not open a session.
            raise
        except OSError:
            # A lost acknowledgement can leave the request armed.
            self._stop_rx_bypass(active)
            raise
        try:
            until = time.monotonic() + 3
            while time.monotonic() < until:
                if self.status()[0] == RX:
                    break
                time.sleep(.025)
            else:
                raise TimeoutError("DM32 RX filter bypass did not start. Select idle wide FM.")
            active = self._rx_bypass_report()
            if not active.active:
                raise OSError("DM32 RX filter bypass is not active")
            yield
        finally:
            self._stop_rx_bypass(active)

    @contextmanager
    def session(self, *, tx_peak=None, gain=1, wait=30, armed=None,
                auto_hz=None, duration_ms=None):
        if not 1 <= gain <= 32 or not math.isfinite(wait) or wait <= 0:
            raise ValueError("gain must be 1–32 and wait must be finite and positive")
        if tx_peak is not None and not 1 <= tx_peak <= 32768:
            raise ValueError("TX PCM peak must be 1–32768")
        if auto_hz is not None:
            if (tx_peak is None or not 0 < auto_hz <= 0xffffffff or duration_ms is None
                    or not 250 <= duration_ms <= TIMED_TX_MAX_MS):
                raise ValueError(f"timed TX requires a frequency and a deadline of 250–{TIMED_TX_MAX_MS} ms")
            if not self.tx_ram_supported():
                raise OSError("timed TX requires the DM32 TX RAM firmware patch")
            if self._tx_ram_version == 1 and duration_ms > 30_000:
                raise OSError("this DM32 firmware supports timed bursts of at most 30 seconds")
        elif duration_ms is not None:
            raise ValueError("a TX deadline requires an automatic transmit frequency")
        opened = False
        try:
            if tx_peak is None:
                self.request(OPEN_RX, bytes([gain]))
            elif auto_hz is None:
                self.request(OPEN_SCALED, struct.pack("<H", tx_peak))
            else:
                self.request(OPEN_TIMED, struct.pack("<HIH", tx_peak, auto_hz, duration_ms))
            opened = True
            if armed is not None:
                armed()
            until = time.monotonic() + wait
            while time.monotonic() < until:
                if self.status()[0] == (RX if tx_peak is None else TX):
                    break
                time.sleep(.025)
            else:
                raise TimeoutError("radio did not enter the requested FM sample mode")
            yield
        finally:
            if opened:
                self.request(STOP)

    def send(self, blocks, *, stopped=lambda: False):
        fill = sent = 0
        packets = (block[i:i + BLOCK] for block in blocks for i in range(0, len(block), BLOCK))
        marked = self._tx_ram_version >= 2
        chunks = pairwise(chain(packets, (None,))) if marked else ((chunk, True) for chunk in packets)
        for chunk, following in chunks:
            if stopped():
                return sent
            op = FINISH_WRITE if following is None else WRITE
            until = time.monotonic() + .7
            while True:
                if stopped():
                    return sent
                delay = (fill + len(chunk) - CAPACITY) / 8000 - (len(chunk) + 9) / 11520
                if delay > 0:
                    time.sleep(delay + .001)
                ack = self.request(op, chunk)
                if ack is not None:
                    fill, underruns = struct.unpack("<HH", ack)
                    if underruns:
                        raise OSError(f"radio TX underruns ({underruns}) after {sent} PCM samples")
                    sent += len(chunk)
                    break
                if time.monotonic() > until:
                    raise TimeoutError("radio TX sample FIFO stalled")
                time.sleep(.004)
        until = time.monotonic() + .55
        while time.monotonic() < until:
            if stopped():
                return sent
            state, fill, gaps = self.status()
            if state != TX:
                raise OSError("radio left TX before draining")
            if fill == 0:
                # The RAM path can still have two 32 ms halves to play.
                time.sleep(.070 if self._tx_ram_version else .016)
                if marked and (gaps or self.status()[2]):
                    raise OSError("radio TX underrun before the final packet")
                return sent
            time.sleep(min(fill / 8000, .03))
        raise TimeoutError("radio TX drain stalled")

    def receive(self, seconds, *, stopped=lambda: False):
        until = time.monotonic() + seconds
        previous = 0
        while not stopped() and time.monotonic() < until:
            reply = self.request(READ)
            gaps, = struct.unpack_from("<H", reply)
            if gaps != previous:
                previous = gaps
                yield None
            if reply[2:]:
                yield reply[2:]
            else:
                time.sleep(.012)

    def timing_test(self, seconds):
        result = {}
        pattern = bytes(i & 255 for i in range(BLOCK))
        for direction in ("tx", "rx"):
            start = time.monotonic()
            delays = []
            while not delays or time.monotonic() - start < seconds:
                before = time.monotonic()
                if direction == "tx":
                    token = struct.pack("<I", len(delays))
                    if self.request(CHECK_WRITE, token + pattern[4:]) != token:
                        raise OSError("cable write timing test lost its token")
                elif self.request(CHECK_READ) != b"\0\0" + pattern:
                    raise OSError("cable read timing test returned corrupted samples")
                delays.append(time.monotonic() - before)
            result[direction] = {
                "samples_per_s": len(delays) * BLOCK / (time.monotonic() - start),
                "median_ms": 1000 * statistics.median(delays),
                "worst_ms": 1000 * max(delays),
            }
        return result
