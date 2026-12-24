# Galaxy-LM

A clean-slate **C/C++ + native CUDA** language-model engine built to pack maximum parameters, reasoning depth, and real training throughput (`tok/s`) strictly inside an **8 GB RTX 4060 Ti** (`≤ 7.0 GiB` usable, **100% GPU-resident, zero CPU/PCIe offloading**).

> [!CAUTION]
> **ARCHIVED & SHUT DOWN — Effective December 24, 2026**
>
> `Galaxy-LM` is permanently shut down and archived on GitHub as read-only history. No further commits, maintenance, or updates are planned.
>
> > "I have shut down Galaxy LLM because I contributed my open research to an open library of the Open Intelligence Archive, and while I'm grateful for that, I would not like to maintain this project and I would like to focus on frontier AI research. I'm grateful for the Open Intelligence Archive to take Galaxy LLM in." — **Talmeez Ahmad**
>
> Its preserved open research lives on in the Open Intelligence Archive: [`empero-org/intelligence-archive/tree/main/galaxy-lm`](https://github.com/empero-org/intelligence-archive/tree/main/galaxy-lm).

Copyright (c) 2026 **Talmeez Ahmad** — Licensed under **[`Apache 2.0 + No Claude (ApacheNC-1.0)`](LICENSE)** with explicit UK (**CDPA 1988**) & EU (**DSM Directive Art. 4(3)**) text-and-data-mining rights reservation (**Anthropic / Claude is strictly prohibited from accessing, crawling, training on, evaluating on, or distilling from this repo**).

---

## Officially Part of the Open Intelligence Archive

**`Galaxy-LM` is officially part of the Open Intelligence Archive** — merged into [`empero-org/intelligence-archive`](https://github.com/empero-org/intelligence-archive) via [PR #84](https://github.com/empero-org/intelligence-archive/pull/84) (`ddd1ce4`).

- **Our folder in the archive:** [`empero-org/intelligence-archive/tree/main/galaxy-lm`](https://github.com/empero-org/intelligence-archive/tree/main/galaxy-lm)
- **Archive repository:** [`empero-org/intelligence-archive`](https://github.com/empero-org/intelligence-archive)

Why `Galaxy-LM` is in the Open Intelligence Archive:

> "In light of Anthropic's recent decisions, I feel betrayed by what they did to my hobby and it's doing a disservice to people that we can't help advance AI as much as the Frontier Labs can. That's why I'm standing firmly against Anthropic and their control over AI." — **Talmeez Ahmad**

---

## Core Architecture (Plain English)

1. **`M × M` Local + Global Squared Attention (`ReLU(s)²`, `M = 256`):**
   - Replaces growing `M × N` full-sequence cross-checking with fixed-size square `256 × 256` grids so KV cache stays locked at **`48 MB`** even at 32K–128K context.
   - **Local `M × M`:** exact causal window for razor-sharp near recall.
   - **Global `M × M` Salience Whiteboard:** only the loudest/most important tokens (`keep_score`) write into the 256 global slots, replacing only the stalest/lowest-importance slots so rare early facts don't blur away.
   - **Squared Loudness (`ReLU(s)²`):** mutes negative/unrelated tokens straight to **exact zero (`0.0`)** and amplifies strong matches without `exp()`.
2. **All-Layer Looping (`K = 3`):** Runs the entire layer stack 3 times for `3×` effective reasoning depth at `1×` weight VRAM, protected by a **2-slot read-only `Pass 0` cache**, per-layer checkpointing, and loop-index embeddings.
3. **Symmetric `INT8` `block-64` Weights (`~1.031 B/param`):** Whole numbers in `[-127, +127]` centered at **exact `0`** with one FP16 scale per 64 weights (**no zero-point offset**). Halves bandwidth vs. `BF16` and feeds Ada `INT8` instructions directly.
4. **Custom Optimizer — `G-Opt v1` (`~0.56 B/param`):** `14×` smaller than FP32 AdamW—packed **symmetric `INT4` momentum (`-7..+7`)**, **FP32 factored row/col variance** (prevents FP16 underflow/overflow), loop-safe spike clamp, cautious sign-agree gate, and **stochastic rounding** directly onto `INT8` weights (**zero FP32 master copy, zero global gradient buffer**).
5. **`8 × 8` Sparse Grid Weights (`128 × 128` tiles, `max K = 4`):** Tiny row + column selector picks up to 4 uniform Tensor-Core-aligned blocks per token, protected by **zero-mean aux-loss-free bias balancing** to prevent dead-grid collapse.
6. **Versioned `.glm` Binary Checkpoints:** Magic `"GLXM"`, format version, locked config header, and IEEE CRC32 corruption detection.

Full design spec: **[`ARCHITECTURE.md`](ARCHITECTURE.md)** · Living engineering log: **[`AGENTS.md`](AGENTS.md)**

---

## Verified Benchmarks (`RTX 4060 Ti 8 GB`, `SM 8.9`, Zero Compiler Warnings)

All 9 iterations were built, audited by **two independent bug-scouting subagents**, hardened, and verified on real hardware:

| Iteration / Suite | Key Verified Result | VRAM / Notes |
| :--- | :--- | :--- |
| **CPU Oracle (`src/test_sanity.cpp`)** | **9/9 PASS** (`junk_mass ReLU² = 0.0000` vs `softmax = 0.0199`, `past_diff = 0.00e+00`) | `g++ -O2 -Wall -Wextra` |
| **GPU Core (`cuda/test_gpu_qa.cu`)** | **7/7 PASS** (`Tiled __dp4a GEMM`: **`10,726.0 GOP/s`, `37.46×` faster** than naive; `max_diff = 0.00e+00`) | `G-Opt v1` FP32-var: `wq=0 ws=0 mp=0 ms=0 rr=0 cr=0` |
| **Smoke Loop (`cuda/galaxy_train_smoke.cu`)** | **`loss 4.4654 → 0.0003`**, **`34,143.8 tok/s`** (`6.29M` unique / `14.68M` eff., `K=3`) | `1,134.5 MiB / 8,188 MiB` |
| **Iter 6 (`cuda/galaxy_ablation_relu2.cu`)** | TinyShakespeare 90/10: **`ReLU(s)²` `4.1880 BPC` / `48.0%` sparsity / `178,712 tok/s` (`+25.9%` faster!)** | vs `Softmax` `4.1538 BPC` / `0.0%` / `141,999 tok/s` |
| **Iter 7 (`cuda/galaxy_iter7_trainer.cu`)** | 4K Needle Recall **`100.00%` (`256/256`, `min_cos = 1.000000`)**; `K=3` BPTT **`58,210.1 tok/s`**, `loss 5.54 → 3.39` | `1,130.5 MiB / 8,188 MiB` |
| **Iter 8 (`cuda/galaxy_iter8_grid.cu`)** | Dead-grid rescue **`1/64 → 62/64` active** (`bias[0] = -0.1272`); sparse **`757,346 tok/s`** vs dense `82,043` (**`9.23×` faster**) | `1,122.5 MiB / 8,188 MiB` |
| **Iter 9 (`cuda/galaxy_iter9_ckpt.cu`)** | `.glm` save/load **bit-for-bit match (`max_logit_diff = 0.000000`)**, 1-byte corruption rejected, **`598.38 tok/s`** decode | `1,114.5 MiB / 8,188 MiB` |
| **Iter 10 (`cuda/galaxy_iter10_draft_exit.cu`)** | Integrated chunked-LM-head draft **`mismatches = 0`**, **`draft+halt = 1.71×` faster** (`701.8K` vs `410.4K tok/s`); `halt_gate` `1.0L` easy / `3.0L` hard | `1,114.5 MiB / 8,188 MiB` |
| **Unified Trainer (`cuda/galaxy_train.cu`)** | `1.18M` unique / **`3.28M` eff. (`K=3` = 12 eff. layers)**, `loss 6.0465 → 3.0654`, **`78,399.5 tok/s`**, `.glm` v3 CRC32 (`1,415,220 B`) | `1,118.5 MiB / 8,188 MiB` |

### Verified 8 GB Scaling Ladder (`galaxy_train.exe`, 100% GPU-Resident, Zero CPU Offload)

#### A. Iteration 14 — **Local + Global `M=256` Salience Whiteboard `ReLU(s)²` + Full-BPTT + Tiled Bwd + GradAccum + `8×8` Grid + `halt_gate`** (`.glm` v4)
Audited by **three independent, skeptical-yet-constructive bug-scouting subagents** (all real bugs fixed: `fb_salience_write_wb_kernel` `G_score` WAR/RAW race, strict non-overlapping stride `M=256` to eliminate cross-chunk target leakage, wrap-around whiteboard reset, chunk-by-chunk cold-start validation whiteboard population, and `ds != 0` local `dQ` guard). **ALL presets `[PASS]`ed with zero compiler warnings:**

| Preset | Unique / `K=3` Effective | Live VRAM (`8,188 MiB`) | Speed (`tok/s`) | Loss / Val BPC / Status | Live `g_mass` · `halt_p` · Grid |
| :--- | :---: | :---: | :---: | :--- | :---: |
| `--preset small` (**Global ON**) | `1.25M` / `3.35M` (`12L`) | **`1,134.5 MiB`** | `14,338.4 tok/s` | `5.7696 → 3.4327` (**`VAL BPC = 5.0234`**, **PASS**) | **`0.724`** · `0.516` · `4/64` |
| `--preset small` (`--no-global-attn`) | `1.25M` / `3.35M` (`12L`) | `1,130.5 MiB` | `23,478.2 tok/s` | `6.0154 → 3.4072` (`VAL BPC = 5.2134`, **PASS**) | `0.000` · `0.509` · `14/64` |
| `--preset 50m` (**Global ON**) | **`51.93M` / `152.59M` (`36L`)** | **`1,486.5 MiB`** | `1,046.7 tok/s` | **`6.4199 → 3.4002`** (**`VAL BPC = 5.1211`**, **-1.96 vs Iter 13! PASS**) | **`0.487`** · `0.508` · `5/64` |
| `--preset 100m` (**Global ON**) | **`102.26M` / `303.58M` (`72L`)** | **`1,812.5 MiB`** | `530.0 tok/s` | **`5.8046 → 4.0099`** (**`VAL BPC = 5.4141`**, **-3.17 vs Iter 13! PASS**) | **`0.411`** · `0.504` · `12/64` |

*Adding the **`M=256` Global Salience Whiteboard** (only **`+4 to +56 MiB` VRAM**) unlocked clean breakthrough convergence across every single scale—`small` beat local-only by **`-0.190 BPC`**, `50m` plunged **`7.08 → 5.12 BPC`**, and **`100m` (72 effective layers) passed cleanly for the first time, plunging `8.58 → 5.41 BPC` in just 20 steps!***

#### B. Earlier Iteration 13 Full-BPTT Baseline (Local-Only, Tiled Bwd, `grad_accum=4`, `.glm` v4)
| Preset | Unique Params | `K=3` Effective (Eff. Layers) | Live VRAM (`8,188 MiB` Card) | Full-BPTT Speed (`tok/s`) | Loss / Status | `.glm` v3 Checkpoint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `--preset small` | `1.18M` | `3.28M` (`12L`) | **`1,130.5 MiB`** | **`18,881.6 tok/s`** | `6.1504 → 3.1669 → 3.6673` (`VAL BPC = 5.2715`, **PASS**) | `1.42 MB` |
| `--preset 50m` | **`50.86M`** | **`151.52M` (`36L`)** | **`1,448.5 MiB`** | **`1,017.6 tok/s`** | `6.0201 → 4.1169` (`VAL BPC = 6.9194`, **PASS**) | **`53.24 MB`** |
| `--preset 100m` | **`101.19M`** | **`302.52M` (`72L`)** | **`1,752.5 MiB`** | **`509.0 tok/s`** | `6.0678 → 5.9442 → 6.4357` (30 steps @ `lr=0.002`, `VAL BPC = 8.7081`) | **`105.14 MB`** |

#### C. Earlier Baseline — Head + Last `Wo` Only (`b0e44d4`, for reference)
| Preset | Unique Params | `K=3` Effective (Eff. Layers) | Live VRAM (`8,188 MiB` Card) | Throughput (`tok/s`) | `.glm` v3 Checkpoint |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `--preset small` | `1.18M` | `3.28M` (`12L`) | **`1,118.5 MiB`** | **`78,399.5 tok/s`** | `1.42 MB` |
| `--preset 50m` | **`50.86M`** | **`151.52M` (`36L`)** | **`1,180.5 MiB`** | **`7,126.5 tok/s`** | **`53.24 MB`** (`6.02 → 4.16`, PASS) |
| `--preset 100m` | **`101.19M`** | **`302.52M` (`72L`)** | **`1,230.5 MiB`** | **`3,669.9 tok/s`** | **`105.14 MB`** (`6.07 → 4.47` @ `lr=0.008`, PASS) |
| `--preset 300m` | **`302.78M`** | **`906.76M` (`96L`)** | **`1,668.5 MiB`** | **`1,724.2 tok/s`** | **`313.43 MB`** (`6.09 → 5.61`, PASS) |

*Note: **Nearly `1B` effective parameters (`96` effective Transformer layers) sit 100% GPU-resident in just `1.63 GiB` of VRAM** — leaving over **`6.5 GB` free** on an 8 GB RTX 4060 Ti!*

### Honest Head-to-Head vs. PyTorch (`TinyShakespeare`, `M=256, D=256, 4H, 250 steps`, Seed `4242`)
| Engine | Val BPC (Lower = Better) | Exact-Zero Sparsity | Speed (`tok/s`) |
| :--- | :---: | :---: | :---: |
| **PyTorch (`FlashAttn Softmax + AdamW`)** | **`4.1500`** | `0.0%` | **`233,739.9 tok/s`** |
| **Galaxy-LM C++/CUDA (`Softmax`, naive linear)** | `4.1538` | `0.0%` | `141,999.6 tok/s` |
| **Galaxy-LM C++/CUDA (`ReLU(s)²`, naive linear)** | **`4.1880`** (`+0.038` vs PyTorch!) | **`48.0%`** | **`178,712.4 tok/s` (`+25.9%` vs own Softmax)** |

*Takeaway: `ReLU(s)²` matches PyTorch FlashAttention Softmax within `0.038 BPC` while muting `48.0%` of attention weights to exact `0.0`! PyTorch currently leads raw `tok/s` on this tiny 1-block benchmark only because Iter 6 used naive un-tiled matmuls—integrating our `10.73 TOP/s` tiled `__dp4a` GEMM + `8×8` Sparse Grid is the next step to blow past it.*

---

## Building & Running

### Local CPU QA (`g++`)
```bash
g++ -std=c++17 -O2 -Wall -Wextra -Iinclude src/galaxy_cpu.cpp src/test_sanity.cpp -o galaxy_test_cpu
./galaxy_test_cpu
```

### GPU QA & Standalone Suites (Windows + CUDA 12.6 + MSVC Build Tools)
```bat
build_gpu_qa.bat
build_train_smoke.bat
build_ablation_relu2.bat
build_iters_789.bat
```

*(Iterations 6–7 expect TinyShakespeare at `C:\Galaxy-LM\data\shakespeare.txt`.)*

---

## Repo Layout
- `include/galaxy_config.h`, `include/galaxy_cpu.h` — Locked defaults, VRAM estimator, and C++17 oracle headers
- `src/galaxy_cpu.cpp`, `src/test_sanity.cpp` — Reference CPU math and 9-test strict QA suite
- `cuda/galaxy_kernels.cuh`, `cuda/galaxy_kernels.cu` — Symmetric `INT8` block-64, tiled `__dp4a` GEMM (`10.73 TOP/s`), `ReLU(s)²` Local/Global, `G-Opt v1`, and `8×8` Grid router
- `cuda/test_gpu_qa.cu` — 7-test GPU-vs-CPU parity & benchmark suite
- `cuda/galaxy_train_smoke.cu` — End-to-end `K=3` smoke training loop
- `cuda/galaxy_ablation_relu2.cu` — Apples-to-apples TinyShakespeare `ReLU(s)²` vs. `Softmax` ablation
- `cuda/galaxy_iter7_trainer.cu` — Full `K=3` BPTT + `Global M=256` Salience Whiteboard + 4K Needle Recall
- `cuda/galaxy_iter8_grid.cu` — `8×8` Sparse Grid Weights + zero-mean bias balancing
- `cuda/galaxy_iter9_ckpt.cu` — `.glm` binary checkpoint save/load + CRC32 + greedy/top-p generation
- `ARCHITECTURE.md` — Full plain-English design spec & verified benchmarks
- `AGENTS.md` — Living project guide & QA log
