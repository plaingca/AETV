# H3–QuadRF OTA handoff

Status as of 2026-12-02. One RTX 4090 sustained live H3 encoding, Pluto transmission, and four-channel QuadRF decoding for the full 4:36 *Dayvan Cowboy* clip. The RF link ran in one direction, Pluto to QuadRF. Both host workloads ran concurrently in one CUDA context with independent streams and a pre-warmed compiled decoder.

## Current verified results

| Live OTA benchmark | Result |
|---|---|
| Format | 512 × 288 at 16 fps, four frames per 250 ms GOP |
| Coverage | 4,418 playout slots, 1,105 encoded and received GOPs |
| Compute | 183 ms encode p95, 224 ms receive processing p95, 249.4 ms receive maximum |
| Continuity | Zero empty transmit FIFO fetches, capture drops, and repeats caused by decode deadlines |
| Playout | 1.5 s buffer, 63.8 ms longest frame interval, 88 frame repeats during RF fades |
| GPU headroom | 1.78 GiB minimum sampled free memory |

The separate-process baseline missed deadlines for 2,420 frame slots. The shared-context run fed newly encoded I/Q through a bounded FIFO during capture. The nominal TX envelope ranged from −10 to −24 dB gain equivalent. Pluto TX was verified off afterward, the original settings were restored, and the QuadRF services were active.

## Receiver behavior

- The continuous stream sends a guard pilot and a diversity-coded beacon with a rolling counter. The receiver holds CFO and sample-clock references through fades. An expected beacon plus sufficient timing correlation is required to move those references. A valid beacon can still confirm reception while the sample clock is held.
- When the guard pilot is coherent, the array combiner first bounds residual CFO to ±750 Hz. This excludes the ±1.78 kHz symbol-rate aliases. A wider fallback remains available. On matched I/Q, the updated tracker recovered all 26 previously missed beacons in GOPs that had reported at least −3 dB effective pilot SNR. Search time fell from 17.25 s to 3.75 s.
- During search, playout can show a GOP with the expected beacon or with usable pilot evidence at the held clock. A pilot-only decision requires alignment within one baseband sample, a verified clock observation within 3 s, timing score ≥3, pilot SNR ≥−8 dB, and residual CFO within ±300 Hz. Holdover pictures leave the recurrent decoder state on the regular decode path.
- On the original continuous capture, the playout change reduced deliberate repeats from 48 to 32 and raised measured clip PSNR from 25.34 to 25.42 dB. The four recovered GOPs gained 1.16–4.56 dB each. Those are matched replay results. The live benchmark above used a fresh capture.

## Remaining RF and picture-quality issues

- In the saved demo, 24 frames still repeat at 3:41.00 and eight at 3:54.25. Reference-assisted phase estimation and combining raised mean PSNR for the first gap from 13.11 to 16.14 dB. The second gap improved from 13.65 to 13.70 dB. This diagnostic used the known transmitted waveform.
- At 3:53.75 and 3:54.00, the near-static GOPs delivered fresh vectors of 19,056 latents. Matched waveform checks found alignment throughout both GOPs. Payload SNR estimated with the transmitted reference was around −16 dB, while the short pilot estimator reported −6.1 and −8.5 dB. Mean latent confidence was still 0.83 and 0.85 even though cosine similarity to the clean latents was only 0.18 and 0.22. Clean latents restored motion with the same decoder state.
- Track deliberate repeats and near-static fresh decodes separately. For follow-up work on the remaining fades, the saved I/Q supports matched comparisons of phase estimation, effective payload SNR, latent reliability, PSNR, and temporal motion.

## Files and reproduction

The working checkout is `/home/plaing/.gemini/antigravity/worktrees/AETV/neural_video_codec_hf` at HEAD `b3199498fc61a085c4bd5dc6f56e02add290c4a0`. The QuadRF implementation is present locally, including untracked files. Inspect the checkout state before moving the work to another host.

- Worktree PHY and model entry points are [ota_pluto_to_quadrf.py](../scripts/ota_pluto_to_quadrf.py), [quadrf_sync.py](../aetv/quadrf_sync.py), [quadrf_phy.py](../aetv/quadrf_phy.py), and [quadrf_h3_jscc.py](../aetv/quadrf_h3_jscc.py).
- The continuous receiver and transport harness live under `/pool0/aetv_quadrf/dayvan_continuous_20261202`. Start with [receiver.py](/pool0/aetv_quadrf/dayvan_continuous_20261202/receiver.py), [transport.py](/pool0/aetv_quadrf/dayvan_continuous_20261202/transport.py), and [live_4090_shared.py](/pool0/aetv_quadrf/dayvan_continuous_20261202/live_4090_shared.py).
- The [updated demo](/pool0/aetv_quadrf/dayvan_continuous_20261202/playout_holdover/dayvan_continuous_quadrf_updated.mp4) uses [the original I/Q](/pool0/aetv_quadrf/dayvan_continuous_20261202/verified/rx.iq). See the [holdover comparison](/pool0/aetv_quadrf/dayvan_continuous_20261202/playout_holdover/summary.json), [timing audit](/pool0/aetv_quadrf/dayvan_continuous_20261202/playout_holdover/near_freeze_timing_audit.json), and [latent audit](/pool0/aetv_quadrf/dayvan_continuous_20261202/playout_holdover/near_freeze_latent_audit.json).
- The [live benchmark summary](/pool0/aetv_quadrf/dayvan_continuous_20261202/live_4090/summary.json), [fresh I/Q](/pool0/aetv_quadrf/dayvan_continuous_20261202/live_4090/rx.iq), and accompanying logs and frame commits are archived together.

Run the following from the worktree on the bench host with Pluto and QuadRF available. A full run needs roughly 5.3 GiB of free space in `/dev/shm` for I/Q and playout frames. The harness checks receiver ownership before starting, bounds the transmission, and restores Pluto settings on exit.

```bash
bench=/pool0/aetv_quadrf/dayvan_continuous_20261202
runtime=$(mktemp -d /dev/shm/h3-quadrf.XXXXXX)/run
py=/home/plaing/AETV/.venv/bin/python
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=. TORCHINDUCTOR_CACHE_DIR=/pool0/aetv_quadrf/compile_cache TORCHINDUCTOR_COMPILE_THREADS=2
"$py" "$bench/live_4090_shared.py" "$runtime"
"$py" "$bench/summarize_live_4090.py" "$runtime" --results "${runtime%/run}/results"
```
