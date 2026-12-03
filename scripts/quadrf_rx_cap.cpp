// Coherent 4-channel RX capture utility for ScaleRF QuadRF (SoapySDR driver=mipi).
// Architecture (3 pipeline stages, completely decoupled from microSD writeback stalls):
//   1. Reader thread: drains /dev/csi_stream0 nonstop into a pre-allocated block pool.
//   2. DSP Coordinator + 4 Channel Worker threads (batched ~14 ms/cycle across Pi 5's 4 cores):
//      runs exact L-tap bandpass FIR + decimation per channel in parallel.
//   3. Writer thread: buffers decimated int16 chunks in RAM and writes sequentially to disk.

#include <SoapySDR/Device.hpp>
#include <SoapySDR/Errors.hpp>
#include <SoapySDR/Formats.hpp>
#include <SoapySDR/Logger.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_stop{false};

void on_signal(int) {
    g_stop.store(true);
}

struct Args {
    std::string out_path = "/home/dietpi/quadrf_ota_rx.bin";
    double sec = 2.0;
    double freq_hz = 5800000000.0;
    double if_hz = 350000.0;
    int gain = 55;
    std::string pol = "rhcp";
    double bw_hz = 5000000.0;
    int decim = 48;
};

Args parse_args(int argc, char **argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto need = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
            return argv[++i];
        };
        if (k == "--out") a.out_path = need("--out");
        else if (k == "--sec") a.sec = std::stod(need("--sec"));
        else if (k == "--freq-hz") a.freq_hz = std::stod(need("--freq-hz"));
        else if (k == "--if-hz") a.if_hz = std::stod(need("--if-hz"));
        else if (k == "--gain") a.gain = std::stoi(need("--gain"));
        else if (k == "--pol") a.pol = need("--pol");
        else if (k == "--bw-hz") a.bw_hz = std::stod(need("--bw-hz"));
        else if (k == "--decim") a.decim = std::stoi(need("--decim"));
        else if (k == "-h" || k == "--help") {
            std::cout << "Usage: quadrf_rx_cap [--out path] [--sec F] [--freq-hz F] "
                      << "[--if-hz F] [--gain N] [--pol rhcp|lhcp] [--bw-hz F] [--decim N]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown arg: " + k);
        }
    }
    if (a.decim < 1 || a.decim > 128) throw std::runtime_error("--decim must be in [1, 128]");
    if (!(a.sec > 0.0 && a.sec <= 300.0)) throw std::runtime_error("--sec must be in (0, 300]");
    if (a.pol != "rhcp" && a.pol != "lhcp") throw std::runtime_error("--pol must be rhcp or lhcp");
    return a;
}

static inline int16_t clamp_i16(double v) {
    long r = static_cast<long>(std::llround(v));
    if (r > 32767) return 32767;
    if (r < -32767) return -32767;
    return static_cast<int16_t>(r);
}

struct Block {
    size_t n_elems = 0;
    std::vector<int8_t> ch[4];
};

}  // namespace

int main(int argc, char **argv) {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    Args args;
    try {
        args = parse_args(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << "Argument error: " << e.what() << "\n";
        return 2;
    }

    SoapySDR::Device *dev = nullptr;
    SoapySDR::Stream *rxStream = nullptr;

    try {
        dev = SoapySDR::Device::make("driver=mipi");
        if (!dev) throw std::runtime_error("SoapySDR::Device::make('driver=mipi') returned null");

        dev->writeSetting(SOAPY_SDR_RX, 0, "antennas", "15");
        dev->writeSetting(SOAPY_SDR_RX, 0, "pol", args.pol);
        dev->writeSetting(SOAPY_SDR_RX, 0, "autosteer", "false");
        dev->writeSetting(SOAPY_SDR_RX, 0, "tone_en", "false");
        dev->writeSetting(SOAPY_SDR_RX, 0, "p1", "0");
        dev->writeSetting(SOAPY_SDR_RX, 0, "p2", "0");
        dev->writeSetting(SOAPY_SDR_RX, 0, "p3", "0");
        dev->writeSetting(SOAPY_SDR_RX, 0, "p4", "0");

        dev->setFrequency(SOAPY_SDR_RX, 0, "RF", args.freq_hz);
        dev->setBandwidth(SOAPY_SDR_RX, 0, args.bw_hz);
        dev->setGainMode(SOAPY_SDR_RX, 0, false);
        dev->setGain(SOAPY_SDR_RX, 0, static_cast<double>(args.gain));

        // Do NOT call setSampleRate: keeps Farrow resampler disabled and streams raw native CS8.
        rxStream = dev->setupStream(SOAPY_SDR_RX, SOAPY_SDR_CS8, {0, 1, 2, 3});
        if (!rxStream) throw std::runtime_error("setupStream returned null");

        const double fs_native = dev->getSampleRate(SOAPY_SDR_RX, 0);
        const double fs_out_nom = fs_native / static_cast<double>(args.decim);
        const double actual_freq = dev->getFrequency(SOAPY_SDR_RX, 0, "RF");
        const double actual_gain = dev->getGain(SOAPY_SDR_RX, 0);
        const double actual_bw = dev->getBandwidth(SOAPY_SDR_RX, 0);
        const std::string actual_pol = dev->readSetting(SOAPY_SDR_RX, 0, "pol");

        const size_t mtu = std::max<size_t>(dev->getStreamMTU(rxStream), 4096);
        const int L = std::max(64, 2 * args.decim);
        const double fc_norm = 0.36 / static_cast<double>(args.decim);
        const double M = 0.5 * static_cast<double>(L - 1);
        const double w_if = 2.0 * M_PI * args.if_hz / fs_native;

        // Forward-order taps h_fwd[j] = h_bp[L - 1 - j]
        std::vector<float> h_fwd_re(L), h_fwd_im(L);
        std::vector<double> h_lp(L, 0.0);
        double lp_sum = 0.0;
        for (int k = 0; k < L; ++k) {
            double x = static_cast<double>(k) - M;
            double sinc = (std::abs(x) < 1e-12)
                              ? (2.0 * fc_norm)
                              : (std::sin(2.0 * M_PI * fc_norm * x) / (M_PI * x));
            double win = 0.54 - 0.46 * std::cos(2.0 * M_PI * k / static_cast<double>(L - 1));
            h_lp[k] = sinc * win;
            lp_sum += h_lp[k];
        }
        for (int k = 0; k < L; ++k) {
            double g = h_lp[k] / lp_sum;
            int j = (L - 1) - k;
            h_fwd_re[j] = static_cast<float>(g * std::cos(w_if * k));
            h_fwd_im[j] = static_cast<float>(g * std::sin(w_if * k));
        }

        FILE *fp = std::fopen(args.out_path.c_str(), "wb");
        if (!fp) throw std::runtime_error("Cannot open output file: " + args.out_path);
        static char stdio_buf[1 << 20];
        std::setvbuf(fp, stdio_buf, _IOFBF, sizeof(stdio_buf));

        const uint64_t target_out = static_cast<uint64_t>(std::ceil(args.sec * fs_out_nom));
        const uint64_t target_in = static_cast<uint64_t>(L - 1) + target_out * static_cast<uint64_t>(args.decim);

        // Stage 1 <-> Stage 2 pool (384 blocks * 131 KB = 50 MB RAM)
        std::mutex q_mtx;
        std::condition_variable q_cv;
        std::deque<Block *> free_q;
        std::deque<Block *> work_q;
        std::vector<Block> pool(384);
        for (auto &b : pool) {
            for (int c = 0; c < 4; ++c) b.ch[c].resize(mtu * 2);
            free_q.push_back(&b);
        }

        // Stage 2 -> Stage 3 async disk write queue
        std::mutex disk_mtx;
        std::condition_variable disk_cv;
        std::deque<std::vector<int16_t>> disk_q;
        std::atomic<bool> dsp_done{false};
        std::atomic<bool> disk_error{false};

        std::atomic<bool> reader_done{false};
        uint64_t total_in_per_ch = 0;
        uint64_t read_errors = 0;
        uint64_t timeouts = 0;
        uint64_t overflows = 0;
        uint64_t queue_drops = 0;

        int act_rc = dev->activateStream(rxStream, 0, 0, 0);
        if (act_rc != 0) {
            std::fclose(fp);
            throw std::runtime_error(std::string("activateStream failed: ") + SoapySDR::errToStr(act_rc));
        }
        {
            void *p[4] = {pool[0].ch[0].data(), pool[0].ch[1].data(), pool[0].ch[2].data(), pool[0].ch[3].data()};
            int fl = 0;
            long long tn = 0;
            dev->readStream(rxStream, p, mtu, fl, tn, 200000);
        }

        const auto t_start = std::chrono::steady_clock::now();
        const auto deadline = t_start + std::chrono::duration<double>(args.sec + 10.0);

        std::thread writer([&]() {
            while (true) {
                std::deque<std::vector<int16_t>> local;
                {
                    std::unique_lock<std::mutex> lk(disk_mtx);
                    disk_cv.wait(lk, [&]() { return !disk_q.empty() || dsp_done.load(); });
                    local.swap(disk_q);
                    if (local.empty() && dsp_done.load()) break;
                }
                for (auto &buf : local) {
                    if (std::fwrite(buf.data(), sizeof(int16_t), buf.size(), fp) != buf.size()) {
                        disk_error = true;
                        g_stop = true;
                        return;
                    }
                }
            }
        });

        std::thread reader([&]() {
            while (!g_stop.load() && total_in_per_ch < target_in &&
                   std::chrono::steady_clock::now() < deadline) {
                Block *blk = nullptr;
                {
                    std::lock_guard<std::mutex> lk(q_mtx);
                    if (!free_q.empty()) {
                        blk = free_q.front();
                        free_q.pop_front();
                    }
                }
                Block scratch;
                void *ptrs[4];
                if (blk) {
                    for (int c = 0; c < 4; ++c) ptrs[c] = blk->ch[c].data();
                } else {
                    for (int c = 0; c < 4; ++c) {
                        scratch.ch[c].resize(mtu * 2);
                        ptrs[c] = scratch.ch[c].data();
                    }
                }
                int flags = 0;
                long long timeNs = 0;
                int nread = dev->readStream(rxStream, ptrs, mtu, flags, timeNs, 200000);
                auto return_blk = [&]() {
                    if (blk) {
                        std::lock_guard<std::mutex> lk(q_mtx);
                        free_q.push_back(blk);
                    }
                };
                if (nread == SOAPY_SDR_TIMEOUT) { ++timeouts; return_blk(); if (timeouts > 50) break; continue; }
                if (nread == SOAPY_SDR_OVERFLOW) { ++overflows; return_blk(); break; }
                if (nread < 0) { ++read_errors; return_blk(); break; }
                if (nread == 0) { return_blk(); continue; }

                total_in_per_ch += static_cast<uint64_t>(nread);
                if (!blk) { ++queue_drops; break; }
                blk->n_elems = static_cast<size_t>(nread);
                {
                    std::lock_guard<std::mutex> lk(q_mtx);
                    work_q.push_back(blk);
                }
                q_cv.notify_one();
            }
            reader_done.store(true);
            q_cv.notify_all();
        });

        constexpr size_t CH = 4;
        constexpr size_t BATCH_MAX = 32;
        const size_t overlap = static_cast<size_t>(L - 1);
        std::vector<int8_t> ch_buf[CH];
        for (size_t c = 0; c < CH; ++c) {
            ch_buf[c].reserve(overlap * 2 + mtu * 2 * (BATCH_MAX + 2));
            ch_buf[c].assign(overlap * 2, 0);
        }

        const double iq_scale = 32767.0 / 128.0;
        const double step_re = std::cos(-w_if * static_cast<double>(args.decim));
        const double step_im = std::sin(-w_if * static_cast<double>(args.decim));

        uint64_t total_in = 0;
        uint64_t next_decim_n = static_cast<uint64_t>(L - 1);
        uint64_t samples_out = 0;
        uint64_t peak_cs8[CH] = {0, 0, 0, 0};
        uint64_t clip_cnt[CH] = {0, 0, 0, 0};
        std::vector<int16_t> ch_out[CH];

        std::vector<Block *> cur_batch;
        uint64_t cur_n_out = 0;
        uint64_t cur_first_decim_n = 0;
        uint64_t epoch = 0;
        bool stop_workers = false;
        int finished_workers = 0;

        std::mutex w_mtx;
        std::condition_variable w_cv;
        std::condition_variable done_cv;

        std::thread ch_workers[CH];
        for (size_t c = 0; c < CH; ++c) {
            ch_workers[c] = std::thread([&, c]() {
                uint64_t seen_epoch = 0;
                const float * __restrict__ hre = h_fwd_re.data();
                const float * __restrict__ him = h_fwd_im.data();
                while (true) {
                    {
                        std::unique_lock<std::mutex> lk(w_mtx);
                        w_cv.wait(lk, [&]() { return epoch != seen_epoch || stop_workers; });
                        if (stop_workers) break;
                        seen_epoch = epoch;
                    }
                    uint64_t pk = peak_cs8[c];
                    uint64_t cc = clip_cnt[c];
                    for (const Block *blk : cur_batch) {
                        const size_t n = blk->n_elems;
                        const int8_t *src = blk->ch[c].data();
                        for (size_t i = 0; i < 2 * n; ++i) {
                            int v = std::abs(static_cast<int>(src[i]));
                            if (static_cast<uint64_t>(v) > pk) pk = static_cast<uint64_t>(v);
                            if (v >= 126) ++cc;
                        }
                        ch_buf[c].insert(ch_buf[c].end(), src, src + 2 * n);
                    }
                    peak_cs8[c] = pk;
                    clip_cnt[c] = cc;

                    ch_out[c].resize(cur_n_out * 2);
                    const int8_t * __restrict__ p = ch_buf[c].data();
                    uint64_t dn = cur_first_decim_n;
                    const double theta0 = -w_if * static_cast<double>(dn);
                    double c_lo = std::cos(theta0);
                    double s_lo = std::sin(theta0);

                    for (uint64_t m = 0; m < cur_n_out; ++m) {
                        const size_t idx_cur = static_cast<size_t>(dn + overlap - total_in);
                        const size_t base = (idx_cur - overlap) * 2;
                        float r = 0.0f, im = 0.0f;
                        for (int j = 0; j < L; ++j) {
                            const size_t pos = base + static_cast<size_t>(j) * 2;
                            const float xr = static_cast<float>(p[pos]);
                            const float xi = static_cast<float>(p[pos + 1]);
                            const float hr = hre[j];
                            const float hi = him[j];
                            r += hr * xr - hi * xi;
                            im += hr * xi + hi * xr;
                        }
                        const double y_re = (static_cast<double>(r) * c_lo - static_cast<double>(im) * s_lo) * iq_scale;
                        const double y_im = (static_cast<double>(r) * s_lo + static_cast<double>(im) * c_lo) * iq_scale;
                        ch_out[c][2 * m] = clamp_i16(y_re);
                        ch_out[c][2 * m + 1] = clamp_i16(y_im);

                        const double c_next = c_lo * step_re - s_lo * step_im;
                        const double s_next = c_lo * step_im + s_lo * step_re;
                        c_lo = c_next;
                        s_lo = s_next;
                        dn += static_cast<uint64_t>(args.decim);
                    }

                    const size_t tot_s = ch_buf[c].size() / 2;
                    if (tot_s > overlap) {
                        const size_t drop = (tot_s - overlap) * 2;
                        std::memmove(ch_buf[c].data(), ch_buf[c].data() + drop, overlap * 2);
                        ch_buf[c].resize(overlap * 2);
                    }

                    {
                        std::lock_guard<std::mutex> lk(w_mtx);
                        if (++finished_workers == static_cast<int>(CH)) done_cv.notify_one();
                    }
                }
            });
        }

        while (samples_out < target_out) {
            cur_batch.clear();
            {
                std::unique_lock<std::mutex> lk(q_mtx);
                q_cv.wait(lk, [&]() { return !work_q.empty() || reader_done.load(); });
                while (!work_q.empty() && cur_batch.size() < BATCH_MAX) {
                    cur_batch.push_back(work_q.front());
                    work_q.pop_front();
                }
            }
            if (cur_batch.empty()) {
                if (reader_done.load()) break;
                continue;
            }

            uint64_t batch_in = 0;
            for (const Block *b : cur_batch) batch_in += static_cast<uint64_t>(b->n_elems);
            const uint64_t batch_end = total_in + batch_in;
            cur_first_decim_n = next_decim_n;
            uint64_t cnt = 0;
            while (next_decim_n < batch_end && samples_out + cnt < target_out) {
                ++cnt;
                next_decim_n += static_cast<uint64_t>(args.decim);
            }
            cur_n_out = cnt;

            {
                std::lock_guard<std::mutex> lk(w_mtx);
                finished_workers = 0;
                ++epoch;
            }
            w_cv.notify_all();
            {
                std::unique_lock<std::mutex> lk(w_mtx);
                done_cv.wait(lk, [&]() { return finished_workers == static_cast<int>(CH); });
            }

            {
                std::lock_guard<std::mutex> lk(q_mtx);
                for (Block *b : cur_batch) free_q.push_back(b);
            }
            total_in = batch_end;

            if (cur_n_out > 0) {
                std::vector<int16_t> inter_out(cur_n_out * CH * 2);
                for (uint64_t m = 0; m < cur_n_out; ++m) {
                    const size_t base = static_cast<size_t>(m) * CH * 2;
                    for (size_t c = 0; c < CH; ++c) {
                        inter_out[base + 2 * c] = ch_out[c][2 * m];
                        inter_out[base + 2 * c + 1] = ch_out[c][2 * m + 1];
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(disk_mtx);
                    disk_q.push_back(std::move(inter_out));
                }
                disk_cv.notify_one();
                samples_out += cur_n_out;
            }
        }

        g_stop.store(true);
        reader.join();
        const auto t_end = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lk(w_mtx);
            stop_workers = true;
        }
        w_cv.notify_all();
        for (size_t c = 0; c < CH; ++c) ch_workers[c].join();

        dsp_done.store(true);
        disk_cv.notify_all();
        writer.join();
        const bool write_failed = std::fclose(fp) != 0 || disk_error.load();

        const double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();

        dev->deactivateStream(rxStream, 0, 0);
        dev->closeStream(rxStream);
        rxStream = nullptr;
        SoapySDR::Device::unmake(dev);
        dev = nullptr;

        const double measured_fs_out = elapsed_s > 0.0 ? (static_cast<double>(samples_out) / elapsed_s) : 0.0;
        const std::string json_path = args.out_path + ".json";
        std::ofstream jout(json_path, std::ios::trunc);
        jout << std::fixed << std::setprecision(6)
             << "{\n"
             << "  \"fs_native\": " << fs_native << ",\n"
             << "  \"decim\": " << args.decim << ",\n"
             << "  \"fir_taps\": " << L << ",\n"
             << "  \"fs_out_nom\": " << fs_out_nom << ",\n"
             << "  \"if_hz\": " << args.if_hz << ",\n"
             << "  \"freq_hz\": " << actual_freq << ",\n"
             << "  \"gain_db\": " << actual_gain << ",\n"
             << "  \"bw_hz\": " << actual_bw << ",\n"
             << "  \"pol\": \"" << actual_pol << "\",\n"
             << "  \"samples_out\": " << samples_out << ",\n"
             << "  \"total_in_per_ch\": " << total_in_per_ch << ",\n"
             << "  \"elapsed_s\": " << elapsed_s << ",\n"
             << "  \"measured_fs_out\": " << measured_fs_out << ",\n"
             << "  \"peak_cs8\": [" << peak_cs8[0] << ", " << peak_cs8[1] << ", "
             << peak_cs8[2] << ", " << peak_cs8[3] << "],\n"
             << "  \"clip_frac\": ["
             << (total_in_per_ch ? static_cast<double>(clip_cnt[0]) / (2.0 * total_in_per_ch) : 0.0) << ", "
             << (total_in_per_ch ? static_cast<double>(clip_cnt[1]) / (2.0 * total_in_per_ch) : 0.0) << ", "
             << (total_in_per_ch ? static_cast<double>(clip_cnt[2]) / (2.0 * total_in_per_ch) : 0.0) << ", "
             << (total_in_per_ch ? static_cast<double>(clip_cnt[3]) / (2.0 * total_in_per_ch) : 0.0) << "],\n"
             << "  \"read_errors\": " << read_errors << ",\n"
             << "  \"timeouts\": " << timeouts << ",\n"
             << "  \"overflows\": " << overflows << ",\n"
             << "  \"queue_drops\": " << queue_drops << "\n"
             << "}\n";
        jout.close();
        if (!jout) throw std::runtime_error("Could not write capture metadata: " + json_path);

        std::cout << "Captured " << samples_out << " samples/ch in " << std::fixed << std::setprecision(3)
                  << elapsed_s << " s (fs_out=" << std::setprecision(1) << measured_fs_out
                  << " Hz, nom=" << fs_out_nom << " Hz) peak_cs8=["
                  << peak_cs8[0] << "," << peak_cs8[1] << "," << peak_cs8[2] << "," << peak_cs8[3]
                  << "] errors=" << read_errors << " timeouts=" << timeouts
                  << " overflows=" << overflows << " queue_drops=" << queue_drops << "\n";
        if (samples_out != target_out || write_failed || read_errors || overflows || queue_drops) {
            std::cerr << "Capture was incomplete or lost IQ samples\n";
            return 1;
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "Capture error: " << e.what() << "\n";
        if (dev && rxStream) {
            try { dev->deactivateStream(rxStream, 0, 0); } catch (...) {}
            try { dev->closeStream(rxStream); } catch (...) {}
        }
        if (dev) {
            try { SoapySDR::Device::unmake(dev); } catch (...) {}
        }
        return 1;
    }
}
