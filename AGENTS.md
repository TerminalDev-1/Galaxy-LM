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
8. **QA Is Always Required:** Verify math parity, zero-leakage causality (`past_diff == 0`), exact Needle-in-a-Haystack recall, `ReLU(s)²` vs. softmax head-to-head ablations, and real GPU benchmarks before locking in any design choice.
9. **Living Documentation:** Update this file and [ARCHITECTURE.md](ARCHITECTURE.md) whenever architecture, benchmarks, or milestones change.

## 2. Current Phase & Hardware Target

- **Phase:** **Iterations 1–12 COMPLETE** — every core pillar built, audited by **independent dual bug-scouting subagents**, hardened, and **verified passing with ZERO compiler warnings** on local CPU (`g++`) and `gpupc` RTX 4060 Ti (`nvcc 12.6`, `sm_89`). Iteration 12 wires **true 100%-parameter full-layer checkpointed BPTT** into `cuda/galaxy_train.cu`.
- **Locked Defaults:** `M = 256` (`3 × M²`), symmetric `INT8` `block-64`, `8 × 8 = 64` uniform Tensor-Core grid (`max K = 4`, zero-mean bias-balanced), `G-Opt v1` (`~0.56 B/p`, FP32 `row_rms`/`col_rms`), all-layer looping `K = 3`, `.glm` versioned checkpoint format w/ CRC32.
- **Verified Iteration 1–9 QA (2026-12-20, Zero Compiler Warnings Across All Binaries):**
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
  - **Iter 12 — Unified Trainer TRUE 100%-Parameter Full-Layer Checkpointed BPTT (`cuda/galaxy_train.cu`, `build_train.bat`, zero warnings):** Every `Wq/Wk/Wv/Wo` + `Whead` uses `G-Opt v1` (FP32-var) with deferred per-layer gradient accumulators (`d_gq/d_gk/d_gv/d_go`) so tied weights never mutate mid-BPTT and step **once per unique matrix per step**, plus `tok_emb` + `loop_emb`. Dual bug-scout fixes applied: `fb_sub_loop_emb_kernel` for uncorrupted loop-boundary RMSNorm backward, `isfinite` guard in `fb_emb_bwd_scatter_kernel`, `QLinearGOpt::free_all()` reset, and `est_payload` fix (excluding unused `d_w_halt`).
    - `--preset small`: `1.18M` unique / `3.28M` eff. (`12L`) | **`1,130.5 MiB`** | **`18,881.6 tok/s`** | `loss 6.1504 → 3.1669 → 3.6673` (`VAL BPC = 5.2715`, **PASS**, `CRC32=0xD1783673`)
    - `--preset 50m`: **`50.86M` unique / `151.52M` eff. (`36L`)** | **`1,448.5 MiB`** | **`1,017.6 tok/s`** | `loss 6.0201 → 4.1169` (`VAL BPC = 6.9194`, **PASS**, `CRC32=0x91AE7740`)
    - `--preset 100m`: **`101.19M` unique / `302.52M` eff. (`72L`)** | **`1,752.5 MiB`** | **`509.0 tok/s`** | `loss 6.0678 → 5.9442 → 6.4357` (30 steps @ `lr=0.002`, `VAL BPC = 8.7081` — noisy 256-tok/step single batch, `CRC32=0x3B965ADC`)
    - *Next speedup milestone:* replace naive un-tiled `16×16` FP32 `fb_accum_dw_kernel` / `fb_accum_dh_qint8_kernel` with tiled GEMMs / cuBLAS.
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
