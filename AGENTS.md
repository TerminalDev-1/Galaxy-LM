# Galaxy-LM — Living Project Guide (`AGENTS.md`)

> Copyright (c) 2026 **Talmeez Ahmad**.
> Status: **Planning Phase** (architecture & throughput design before writing kernels).

## 1. Mission & Non-Negotiable Rules

1. **8 GB VRAM Ceiling (100% GPU-Resident):** Both training and inference fit strictly inside an **8 GB RTX 4060 Ti** (`8,188 MiB` total, target **`≤ 7.0 GiB` / `7,168 MiB` usable** leaving ~1 GiB for Windows/CUDA driver headroom). **Zero CPU/PCIe offloading.**
2. **Keep Sharp Attention (No Blurry Zero-Attention):** Replace full `M × N` sequence cross-checking with **Local `M × M` + Global `M × M` Normalized Squared Attention (`ReLU(s)²`)** plus a sharp local ↔ global bridge so exact recall and prompt following stay intact.
3. **All-Layer Looping (`K = 3` default target):** Run the entire layer stack `K` passes for maximum reasoning depth per GB of VRAM, protected by a **2-slot read-only `Pass 0` cache**, **per-layer gradient checkpointing**, and a **loop-index embedding**.
4. **Native Stack:** **C / C++ + native CUDA** (zero PyTorch runtime overhead, direct control over VRAM, fused kernels, and CUDA Graphs).
5. **Symmetric `INT8` Weights:** Use per-block **symmetric `INT8`** quantization (`-127..+127`, centered at exact `0`, single FP16 scale per block, no zero-point offset) to halve memory bandwidth and unlock Ada `INT8` Tensor Core speed.
6. **Push the Real Hardware Throughput Roof:** Measure tokens/sec (`tok/s`), VRAM peak, and validation loss on every single milestone. Kill software, padding, launch, and bandwidth waste—never claim unverified speedups.
7. **Always Use Replay Mixing (≥ 20%) in Post-Training / RL:** Any fine-tuning, SFT, DPO, or RL stage must blend at least 20% replay data.
8. **QA Is Always Required (Three Bug-Scouting Subagents for Galaxy-LM):** Verify math parity, zero-leakage causality (`past_diff == 0`), exact Needle-in-a-Haystack recall, `ReLU(s)²` vs. softmax head-to-head ablations, and real GPU benchmarks before locking in any design choice. **For `Galaxy-LM`, always spawn three independent, skeptical-yet-constructive read-only bug-scouting subagents** in parallel after every iteration (skeptical of bugs, silent shortcuts, parity mismatches, and partial implementations — auditing the full end-to-end path including the trainer itself — without being dismissive of the project's research goals). Fix every real bug they find and re-verify on GPU before claiming clean.
9. **Living Documentation:** Update this file and [ARCHITECTURE.md](ARCHITECTURE.md) whenever architecture, benchmarks, or milestones change.

## 2. Current Phase & Hardware Target

- **Phase:** **Iterations 1–16 COMPLETE** — every core pillar built, audited by **three independent skeptical-yet-constructive bug-scouting subagents**, hardened, and **verified passing with ZERO compiler warnings** on local CPU (`g++`) and `gpupc` RTX 4060 Ti (`nvcc 12.6`, `sm_89`). Iteration 16 promotes the **8×8 Sparse Grid (`max K = 4`) into every other layer (`l % 2 == 1`)** in symmetric `INT8` block-64 + `G-Opt v1` with exact L1-normalization router Jacobian, `fb_adamw_kernel` for small FP32 tensors, `.glm` v5 checkpoints, and proves **`750m` (`756.69M` unique / `2.27B` eff., `120` eff. layers, `20L` grid)** inside **`5,606.5 MiB` VRAM**.
- **Locked Defaults:** `M = 256` (`3 × M²`), symmetric `INT8` `block-64`, every-other-layer `8 × 8 = 64` uniform Tensor-Core grid (`max K = 4`, symmetric zero-mean bias-balanced), `G-Opt v1` (`~0.56 B/p`, FP32 `row_rms`/`col_rms`, per-row block-64), all-layer looping `K = 3`, `.glm` v5 versioned checkpoint format w/ CRC32.
- **Verified Iteration 16 — Every-Other-Layer INT8 8×8 Sparse Grid & `750m` (`2.27B` eff.) Proof (2026-12-21, Zero Warnings, 3-Scout Audit):**
  - 3-scout fixes: `if (!isfinite(pre)) continue;` + product finiteness guards in `fb_grid_sparse_bwd_qint8_kernel`, removed double `1/sqrt(D)` router scaling + symmetric post-mean-clamped bias update, validation-tail `cudaGetLastError()`/`first_cuda_err` checks, `nullptr` `d_global_mass_sum` in val, per-row `est_payload`, removed unused `fb_sgd_clip_kernel`.
  - `--preset small` (`2L` grid, `1.32M` unique / `3.68M` eff., 40 steps): `1,136.5 MiB` | `13,969.2 tok/s` | `6.0018 → 3.3373` | **`VAL BPC = 4.7876`** (**new best!**, `g_mass=0.774`, `halt_p=0.646`, **`grid=52.5/64 (2L)`**, `CRC32=0xC3C31142`, **PASS**)
  - `--preset 50m` (`6L` grid, `57.25M` unique / `170.50M` eff., 25 steps): `1,514.5 MiB` | `915.7 tok/s` | `6.2069 → 3.3935` | `VAL BPC = 5.0646` (`g_mass=0.504`, `halt_p=0.528`, **`grid=30.8/64 (6L)`**, `CRC32=0xA72BEABD`, **PASS**)
  - `--preset 100m` (`12L` grid, `113.97M` unique / `340.46M` eff., 20 steps): `1,876.5 MiB` | `460.2 tok/s` | `5.7609 → 4.7492` | `VAL BPC = 6.9546` (`g_mass=0.449`, `halt_p=0.506`, **`grid=19.8/64 (12L)`**, `CRC32=0x6D8429C9`, **PASS**)
  - **`--preset 750m`** (`20L` grid, **`756.69M` unique / `2.27B` eff.**, `120` eff. layers, 10 steps, `ga=1`): **`5,606.5 MiB / 8,188 MiB`** (`1.56 GiB` headroom!) | `95.8 tok/s` | `5.9648 → 5.2666` | `VAL BPC = 8.9296` (`g_mass=0.510`, `halt_p=0.508`, **`grid=17.4/64 (20L)`**, `.glm` v5 `783.9 MB`, `CRC32=0x3C6F3162`, **PASS**)
- **Verified Iteration 1–15 QA (2026-12-21, Zero Compiler Warnings Across All Binaries):**
  - **Iter 15 Bug-Hardening Pass (3-scout pre-fix + 3-scout post-fix audit, `gpupc` RTX 4060 Ti `8,188 MiB`, `SM 8.9`):**
    - **CPU (`src/test_sanity.cpp`, `g++ -O2 -Wall -Wextra`):** **9/9 PASS** (incl. `G-Opt v1` deep-layer `g=1e-3, eps=1e-4`, `1e20f` spike, `M=512` huge-score ReLU², `2e38f` grid overflow).
    - **GPU Core + Regressions (`cuda/test_gpu_qa.cu`):** **8/8 PASS** (`Tiled __dp4a GEMM`: **`11,437.3 GOP/s`, `38.96×`**; `G-Opt v1` `32×128` 10-step & `7×19` odd-tail **`wq=0 ws=0 mp=0 ms=0 rr=0 cr=0`**; Test 8a deep-layer `w0=0.4901` + `1e20f` spike exact CPU parity; Test 8b `5×7×19` `quant_2d → G-Opt v1 → Tiled GEMM` **`max_diff=0.00e+00`**; Test 8c ReLU² `M=512` `y=1.0000`, grid overflow `sum=1.0000`).
    - `--preset small` (Global ON, 40 steps): `1,134.5 MiB` | `14,049.4 tok/s` | `5.8932 → 3.3951` | **`VAL BPC = 4.8556`** (**-0.168 BPC vs Iter 14! PASS**, `g_mass=0.628`, `halt_p=0.506`, `grid=7/64`, `CRC32=0xAF6D2BC2`)
    - `--preset 50m` (Global ON, 25 steps): **`1,486.5 MiB`** | `1,044.3 tok/s` | `6.0536 → 3.4510` | **`VAL BPC = 5.0462`** (**-0.075 BPC vs Iter 14! PASS**, `g_mass=0.518`, `halt_p=0.497`, `grid=5/64`, `CRC32=0x66D82215`)
    - **Iter 6 Ablation (clean non-mutating warmup, TinyShakespeare 90/10, 250 steps × `M=256`):** `Softmax`: `Val BPC = 4.1560`, `0.0%` sparsity, `141,527.9 tok/s` | **`ReLU(s)²`**: **`Val BPC = 4.2103`**, **`45.0%` sparsity**, **`174,274.9 tok/s` (`+23.1%` faster!)** (clean `step 1` init loss `5.5442` / `5.5438` ≈ `ln(256)`).
  - **CPU (`src/test_sanity.cpp`, `g++ -O2 -Wall -Wextra`):** **9/9 PASS** (`junk_mass ReLU² = 0.0000 vs softmax = 0.0199`).
  - **GPU Core (`cuda/test_gpu_qa.cu`, RTX 4060 Ti `8,188 MiB`, `SM 8.9`):** **7/7 PASS** (`Tiled __dp4a GEMM`: **`10,726.0 GOP/s`, `37.46×`**; `G-Opt v1` FP32-var 10-step spike+`NaN` & `7×19` odd-tail **`wq=0 ws=0 mp=0 ms=0 rr=0 cr=0`**; Test 5c `1e-6f` tiny grad **`rr=5.00e-14 cr=5.00e-14 > 0`**).
  - **Iter 4–5 Smoke (`cuda/galaxy_train_smoke.cu`, `6.29M` unique / `14.68M` eff., `K=3`, `LM-head + Wo` `G-Opt v1`):** **`loss 4.4654 → 0.0003`**, **`34,143.8 tok/s`**, **`1,134.5 MiB` VRAM**.
  - **Iter 6 Real-Text Ablation (`cuda/galaxy_ablation_relu2.cu`, TinyShakespeare 90/10, 250 steps × `M=256`, exact full backward):**
    - `Softmax`: `Val BPC = 4.1538` | Sparsity = `0.0%` | `141,999.6 tok/s`
    - **`ReLU(s)²`**: **`Val BPC = 4.1880`** (`+0.0342` near parity) | Sparsity = **`48.0%`** | **`178,712.4 tok/s` (`+25.9%` faster!)**
  - **Iter 7 (`cuda/galaxy_iter7_trainer.cu`, Full `K=3` BPTT + `Global M=256` Salience Whiteboard):** **2/2 PASS** — Test 7A 4K Needle Recall **`100.00%` (`256/256`, `min_cos = 1.000000`)**; Test 7B TinyShakespeare `K=3` BPTT **`loss 5.5435 → 3.3946`**, **`Val BPC = 4.7600`**, **`58,210.1 tok/s`**, **`1,130.5 MiB` VRAM**.
  - **Iter 8 (`cuda/galaxy_iter8_grid.cu`, `8×8` Sparse Grid `128×128` tiles, `max K=4`, zero-mean bias balancing):** **3/3 PASS** — Test 8A parity **`0` mismatches**, `max_out_diff = 8.94e-08`; Test 8B dead-grid rescue **`1/64 → 62/64` active**, **`bias[0] = -0.1272`**; Test 8C sparse fwd **`757,346 tok/s`** vs naive dense **`82,043 tok/s` (`9.23×` faster)**, bwd **`382,474 tok/s`**, **`1,122.5 MiB` VRAM**.
  - **Iter 9 (`cuda/galaxy_iter9_ckpt.cu`, `.glm` save/load + CRC32 + generation):** **3/3 PASS** — Test 9A **bit-for-bit weight match**, **`max_logit_diff = 0.000000`**; Test 9B 1-byte corruption rejected via CRC32; Test 9C **`598.38 tok/s`** decode, **`1,114.5 MiB` VRAM**.
  - **Iter 10 (`cuda/galaxy_iter10_draft_exit.cu`, Integrated Chunked-LM-Head Drafting + Adaptive Early Exit `halt_gate`):** **2/2 PASS** — Test 10A **`mismatches = 0`**, `accept = 25.8%`, **`draft+halt = 1.71×` faster** (**`701,815 tok/s`** vs `410,432 tok/s`); Test 10B **`avg_easy = 1.00L` / `avg_hard = 3.00L`** (`1.50×` theoretical loop ratio), **`1,114.5 MiB` VRAM**.
  - **Iter 14 — Global `M=256` Salience Whiteboard + Local `M=256` Joint `ReLU(s)²` Attention (`cuda/galaxy_train.cu`, zero warnings, 3-scout audit):** Exact joint Local+Global forward/backward (`dQ` receives exact gradients from BOTH local and global keys; detached read-only whiteboard updates only after `loop == 0` backward finishes), `--no-global-attn` ablation toggle, live `g_mass` telemetry. Fixed all 3-scout findings: `fb_salience_write_wb_kernel` `G_score` WAR/RAW race (`__shared__ bool s_take`), strict non-overlapping stride `M=256` + wrap-around reset (zero cross-chunk target leakage), chunk-by-chunk cold-start validation whiteboard population, and `ds != 0` local `dQ` guard.
    - `--preset small` (Global ON, 40 steps): `1,134.5 MiB` | `14,338.4 tok/s` | `5.7696 → 3.4327` | **`VAL BPC = 5.0234`** (**PASS**, `g_mass=0.724`, `halt_p=0.516`, `grid=4/64`, `CRC32=0x1C0ECF26`)
    - `--preset small` (`--no-global-attn`, 40 steps): `1,130.5 MiB` | `23,478.2 tok/s` | `6.0154 → 3.4072` | `VAL BPC = 5.2134` (**PASS**, `g_mass=0.000`, `CRC32=0x6D174D09`)
    - `--preset 50m` (Global ON, 25 steps): **`1,486.5 MiB`** | `1,046.7 tok/s` | **`6.4199 → 3.4002`** | **`VAL BPC = 5.1211`** (**-1.96 BPC vs Iter 13! PASS**, `g_mass=0.487`, `halt_p=0.508`, `grid=5/64`, `CRC32=0x25A2BD0B`)
    - `--preset 100m` (Global ON, 20 steps): **`1,812.5 MiB`** | `530.0 tok/s` | **`5.8046 → 4.0099`** | **`VAL BPC = 5.4141`** (**-3.17 BPC vs Iter 13! First 100M full-BPTT PASS!**, `g_mass=0.411`, `halt_p=0.504`, `grid=12/64`, `CRC32=0x73BC601F`)
  - **Iter 13 — Local-Only Unified Trainer (`cuda/galaxy_train.cu`, zero warnings, 3-scout audit):** `small` `1,130.5 MiB` / `22,525.3 tok/s` (`VAL BPC = 4.9736`, PASS); `50m` `1,454.5 MiB` / `1,547.4 tok/s` (`VAL BPC = 7.0789`, PASS); `100m` `1,756.5 MiB` / `777.5 tok/s` (`VAL BPC = 8.5798`).
  - **Iter 12 — Full-BPTT Baseline (un-tiled bwd GEMMs, `grad_accum=1`, `.glm` v3):** `small` `1,130.5 MiB` / `18,881.6 tok/s` (`VAL BPC = 5.2715`, PASS); `50m` `1,448.5 MiB` / `1,017.6 tok/s` (`6.0201 → 4.1169`, PASS); `100m` `1,752.5 MiB` / `509.0 tok/s` (`VAL BPC = 8.7081`).
  - **Prior Unified Trainer Baseline (`b0e44d4`, `Whead + Wo[last]` only, for reference):** `small` `1,118.5 MiB` / `78,399.5 tok/s` (`6.0465 → 3.0654`, PASS); `50m` `1,180.5 MiB` / `7,126.5 tok/s` (`6.0201 → 4.1644`, PASS); `100m` `1,230.5 MiB` / `3,669.9 tok/s` (`6.0678 → 4.4723` @ `lr=0.008`, PASS); `300m` `1,668.5 MiB` / `1,724.2 tok/s` (`6.0855 → 5.6063`, PASS).
  - **Honest PyTorch Baseline (`bench/bench_pytorch_baseline.py`, `SDPA Softmax + AdamW`, TinyShakespeare `M=256, D=256, 4H, 250 steps`, seed `4242`):** **`Val BPC = 4.1500`** | **`233,739.9 tok/s`** | `Peak alloc = 24.3 MiB`. Matches our CUDA Softmax (`4.1538 BPC`, `0.0038` apart) and sits `0.038 BPC` ahead of our **`ReLU(s)²` (`4.1880 BPC`, `48.0%` exact-zero sparsity, `178,712.4 tok/s`, `+25.9%` faster than our Softmax)**.
- **Primary Training / Benchmark GPU (`gpupc`):** NVIDIA GeForce RTX 4060 Ti (**8,188 MiB** VRAM, Ada Lovelace, `INT8`/`BF16`/`FP8` Tensor Cores).
- **Active Workspace:** `c:\Users\gamer\Desktop\Cosmic\Galaxy-LM`.
- **Historical Context:** Prior repos `TerminalDev-1/Cosmic` and `TerminalDev-1/universe-LM` are archived on GitHub as read-only history; `Galaxy-LM` is a clean-slate C/C++ + CUDA restart.

## 3. Planned Build & Verification Order

1. **Lock spec** (`ARCHITECTURE.md`): confirm `M`, `d_model`, `L`, `K`, MoE vs. dense starting preset, symmetric `INT8` block size (`64` or `128`), and optimizer format (`INT4` vs. `INT8` Muon/Adam).
2. **Core CUDA sanity kernels:** symmetric `INT8` pack/unpack + `INT8` GEMM, `ReLU(s)²` normalized attention forward/backward, zero-leakage causality check.
3. **Throughput harness:** `mmap` binary shard loader, double-buffered async H2D transfer, document packing (0% pad waste), and CUDA Graph step replay.
4. **Head-to-head receipts (small scale first):**
   - `ReLU(s)²` squared attention vs. standard softmax on **val loss** + **4K Needle-in-a-Haystack exact recall**.
   - Unlooped `K = 1` vs. all-layer looped `K = 3` (2-slot read-only cache) at equal VRAM.
   - `G-Opt v1` (`INT4` sym momentum + factored RMS + stochastic rounding + cautious gate) vs. `FP32 AdamW` (and optional block-orthogonal mode).
   - `INT8` symmetric vs. `BF16` throughput (`tok/s`) & peak VRAM on RTX 4060 Ti.
5. **Scale up inside 8 GB VRAM** once receipts are green.
