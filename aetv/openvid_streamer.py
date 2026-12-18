"""Continuous OpenVid-1M streaming + persistent disk pool for H3-BBFM training."""

from __future__ import annotations

from pathlib import Path
import queue
import random
import subprocess
import threading
import time

import numpy as np
import torch

from .bbfm_video import VIDEO_FPS, VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH
from .video_data import HFDatasetsVideoDataset, SharpSyntheticVideoDataset, VideoClipSpec

DEFAULT_SEED_CACHE = Path("/home/plaing/AETV/data/openvid_aetv_cache/mode_ac6_192x108_12f")
DEFAULT_POOL_DIR = Path("/pool0/aetv_h3_runs/openvid_192x108_12f_pool")
DEFAULT_CELEBV_DIR = Path("/home/plaing/AETV/data/celebv_hq_clips/head_talk")
DEFAULT_EVAL_PATH = Path(
    "/home/plaing/.gemini/antigravity/worktrees/AETV/neural_video_codec_hf/data/v9_eval_16clips_18f.pt"
)


def _decode_mp4_4fps(
    path: Path,
    frames: int,
    fps: float,
    rng: random.Random,
    *,
    height: int = VIDEO_HEIGHT,
    width: int = VIDEO_WIDTH,
) -> torch.Tensor | None:
    """Decode a random clip segment from a local MP4 as uint8 `(3, T, H, W)`."""
    start_s = rng.uniform(0.0, 1.5)
    for ss in (start_s, 0.0):
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{ss:.3f}",
            "-i",
            str(path),
            "-vf",
            (
                f"fps={fps},"
                f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height}"
            ),
            "-frames:v",
            str(frames),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
        except subprocess.TimeoutExpired:
            return None
        expected = frames * height * width * 3
        if proc.returncode == 0 and len(proc.stdout) == expected:
            arr = (
                np.frombuffer(proc.stdout, dtype=np.uint8)
                .reshape(frames, height, width, 3)
                .copy()
            )
            return torch.from_numpy(arr).permute(3, 0, 1, 2).contiguous()
    return None


def _load_eval_celebv_stems(eval_path: Path | None) -> set[str]:
    if eval_path is None or not eval_path.is_file():
        return set()
    try:
        items = torch.load(eval_path, map_location="cpu", weights_only=False)
    except Exception:
        return set()
    stems: set[str] = set()
    for item in items:
        name = str(item.get("name", ""))
        if name.startswith("celebv_"):
            stems.add(name[len("celebv_") :])
        elif name:
            stems.add(name)
    return stems


class StreamingOpenVidPool:
    """Non-blocking training clip provider backed by 8 live `lance-format/Openvid-1M`
    streaming shards + an expanding `/pool0` uint8 `.pt` cache + CelebV-HQ + synthetic.
    """

    def __init__(
        self,
        *,
        num_gops: int = 3,
        height: int = VIDEO_HEIGHT,
        width: int = VIDEO_WIDTH,
        pool_dir: Path = DEFAULT_POOL_DIR,
        seed_cache_dir: Path | None = DEFAULT_SEED_CACHE,
        celebv_dir: Path = DEFAULT_CELEBV_DIR,
        eval_path: Path | None = DEFAULT_EVAL_PATH,
        dataset_name: str = "lance-format/Openvid-1M",
        n_stream_workers: int = 8,
        n_batch_workers: int = 4,
        max_disk_clips: int = 80_000,
        celebv_frac: float = 0.15,
        synth_frac: float = 0.03,
        seed: int = 20261209,
    ):
        self.frames = int(num_gops) * VIDEO_GOP_FRAMES
        self.height = int(height)
        self.width = int(width)
        self.pool_dir = Path(pool_dir)
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_name = dataset_name
        self.n_stream_workers = int(n_stream_workers)
        self.max_disk_clips = int(max_disk_clips)
        self.celebv_frac = float(celebv_frac)
        self.synth_frac = float(synth_frac)
        self.stop_event = threading.Event()

        self._lock = threading.Lock()
        self.disk_paths: list[Path] = []
        if (
            seed_cache_dir is not None
            and seed_cache_dir.is_dir()
            and self.height == VIDEO_HEIGHT
            and self.width == VIDEO_WIDTH
        ):
            self.disk_paths.extend(sorted(seed_cache_dir.glob("*.pt")))
        existing_pool = sorted(self.pool_dir.glob("*.pt"))
        self.disk_paths.extend(existing_pool)
        self._saved_count = len(existing_pool)
        self._fresh_count = 0

        eval_stems = _load_eval_celebv_stems(eval_path)
        self.celebv_files: list[Path] = []
        if celebv_dir.is_dir():
            self.celebv_files = [
                p for p in sorted(celebv_dir.glob("*.mp4")) if p.stem not in eval_stems
            ]

        self.synth_ds = SharpSyntheticVideoDataset(
            n=100_000,
            spec=VideoClipSpec(
                frames=self.frames, fps=VIDEO_FPS, height=self.height, width=self.width
            ),
            seed=seed + 777,
        )

        self.fresh_q: queue.Queue[torch.Tensor] = queue.Queue(maxsize=512)
        self.batch_q: queue.Queue[torch.Tensor] = queue.Queue(maxsize=256)

        print(
            f"StreamingOpenVidPool ({self.width}x{self.height}): disk_pool={len(self.disk_paths)} (seed+pool), "
            f"celebv_train={len(self.celebv_files)} (eval_excluded={len(eval_stems)}), "
            f"stream_shards={self.n_stream_workers}",
            flush=True,
        )

        self.stream_threads: list[threading.Thread] = []
        for sid in range(self.n_stream_workers):
            t = threading.Thread(
                target=self._stream_worker, args=(sid, seed + sid * 131), daemon=True
            )
            t.start()
            self.stream_threads.append(t)

        self.batch_threads: list[threading.Thread] = []
        for wid in range(n_batch_workers):
            t = threading.Thread(
                target=self._batch_worker, args=(seed + 1009 * (wid + 1),), daemon=True
            )
            t.start()
            self.batch_threads.append(t)

    def _to_u8(self, clip: torch.Tensor) -> torch.Tensor | None:
        if clip.ndim != 4 or clip.shape[0] != 3 or clip.shape[1] < self.frames:
            return None
        c = clip[:, : self.frames]
        if c.shape[2] != self.height or c.shape[3] != self.width:
            return None
        if c.dtype == torch.uint8:
            return c.contiguous()
        return c.clamp(0.0, 1.0).mul(255.0).round().byte().contiguous()

    def _stream_worker(self, shard_id: int, seed: int) -> None:
        spec = VideoClipSpec(
            frames=self.frames, fps=VIDEO_FPS, height=self.height, width=self.width
        )
        epoch = 0
        while not self.stop_event.is_set():
            try:
                ds = HFDatasetsVideoDataset(
                    dataset=self.dataset_name,
                    spec=spec,
                    epoch_size=20_000,
                    seed=seed + epoch * 9973,
                    shuffle_buffer=8,
                    shard_index=shard_id,
                    num_shards=self.n_stream_workers,
                )
                for clip in ds:
                    if self.stop_event.is_set():
                        return
                    u8 = self._to_u8(clip)
                    if u8 is None:
                        continue
                    with self._lock:
                        self._fresh_count += 1
                        save_idx = self._saved_count if self._saved_count < self.max_disk_clips else -1
                        if save_idx >= 0:
                            self._saved_count += 1
                    if save_idx >= 0:
                        out_path = self.pool_dir / f"ov_s{shard_id:02d}_{save_idx:07d}.pt"
                        tmp_path = out_path.with_suffix(".tmp")
                        try:
                            torch.save(u8, tmp_path)
                            tmp_path.replace(out_path)
                            with self._lock:
                                self.disk_paths.append(out_path)
                        except Exception:
                            tmp_path.unlink(missing_ok=True)
                    while not self.stop_event.is_set():
                        try:
                            self.fresh_q.put(u8, timeout=0.4)
                            break
                        except queue.Full:
                            continue
            except Exception as err:
                if not self.stop_event.is_set():
                    print(
                        f"[StreamingOpenVidPool shard {shard_id}] reconnecting after: {err}",
                        flush=True,
                    )
                    time.sleep(3.0)
            epoch += 1

    def _sample_disk_u8(self, rng: random.Random) -> torch.Tensor | None:
        with self._lock:
            n = len(self.disk_paths)
            p = self.disk_paths[rng.randrange(n)] if n > 0 else None
        if p is None:
            return None
        try:
            t = torch.load(p, map_location="cpu", weights_only=False)
            return self._to_u8(t)
        except Exception:
            return None

    def _batch_worker(self, seed: int) -> None:
        rng = random.Random(seed)
        while not self.stop_event.is_set():
            if self.batch_q.qsize() >= 192:
                time.sleep(0.02)
                continue
            r = rng.random()
            u8: torch.Tensor | None = None
            if self.celebv_files and r < self.celebv_frac:
                u8 = _decode_mp4_4fps(
                    rng.choice(self.celebv_files),
                    self.frames,
                    VIDEO_FPS,
                    rng,
                    height=self.height,
                    width=self.width,
                )
            elif r < (1.0 - self.synth_frac):
                # Prefer newly streamed OpenVid clips, fall back immediately to disk pool
                try:
                    if rng.random() < 0.70 or not self.disk_paths:
                        u8 = self.fresh_q.get_nowait()
                except queue.Empty:
                    u8 = None
                if u8 is None:
                    u8 = self._sample_disk_u8(rng)
            if u8 is None:
                syn = self.synth_ds[rng.randrange(len(self.synth_ds))]
                u8 = self._to_u8(syn)
            if u8 is None:
                continue
            try:
                self.batch_q.put(u8, timeout=0.4)
            except queue.Full:
                continue

    def get_batch(self, batch_size: int, device: torch.device) -> torch.Tensor:
        clips: list[torch.Tensor] = []
        for _ in range(batch_size):
            u8: torch.Tensor | None = None
            try:
                u8 = self.batch_q.get(timeout=2.0)
            except queue.Empty:
                u8 = self._sample_disk_u8(random.Random())
            if u8 is None:
                syn = self.synth_ds[random.randrange(len(self.synth_ds))]
                u8 = self._to_u8(syn)
                assert u8 is not None
            c = u8.float().div_(255.0)
            if random.random() < 0.5:
                c = torch.flip(c, dims=[-1])
            if random.random() < 0.25:
                c = torch.flip(c, dims=[1])
            clips.append(c)
        batch = torch.stack(clips, dim=0)
        if device.type == "cuda":
            batch = batch.pin_memory()
        return batch.to(device, non_blocking=True)

    def wait_ready(
        self,
        *,
        min_batch: int = 16,
        min_pool: int = 0,
        timeout_s: float = 45.0,
    ) -> dict[str, int]:
        """Wait until batch queue and optional disk pool reach warm-up targets."""
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            st = self.stats()
            if st["q_batch"] >= min_batch and st["disk_pool"] >= min_pool:
                return st
            time.sleep(0.2)
        return self.stats()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "fresh_streamed": self._fresh_count,
                "disk_pool": len(self.disk_paths),
                "q_fresh": self.fresh_q.qsize(),
                "q_batch": self.batch_q.qsize(),
            }

    def close(self) -> None:
        self.stop_event.set()
        for t in self.batch_threads:
            t.join(timeout=1.5)
        for t in self.stream_threads:
            t.join(timeout=1.5)
