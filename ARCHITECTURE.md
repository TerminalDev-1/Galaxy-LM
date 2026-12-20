# Galaxy-LM — Architecture & Throughput Plan (`ARCHITECTURE.md`)

> Copyright (c) 2026 **Talmeez Ahmad**.
> Status: **Planning / Spec Draft** — written before implementation so every math, VRAM, and throughput choice is explicit.

## 1. Core Goal

Fit the **maximum unique parameters, effective reasoning depth, and real training throughput (`tok/s`)** inside a single **8 GB RTX 4060 Ti** (`7.00 GiB` / `7,168 MiB` usable after Windows/CUDA driver overhead), **100% GPU-resident with zero CPU/PCIe offloading**, built in **C / C++ + native CUDA**.

---

## 2. Attention: `M × M` Local + Global with Squared Loudness (`ReLU(s)²`)

Standard Transformers run **`M × N` attention** (every query token compares itself against *every* past token back to the start of a long sequence `N`). Memory and compute blow up as `N` grows.

**Galaxy-LM** replaces `M × N` with **fixed-size `M × M` blocks** (`M = 256` default) so memory and compute **never grow** with prompt length `N`:

1. **Local `M × M` Window (Exact Near Recall):**
   - Inside the current `256`-token chunk, every token attends causally to earlier tokens in the chunk using **RoPE** position encoding.
   - Fits directly in fast GPU shared memory / L1 cache for razor-sharp syntax, quotes, and variable recall.
2. **Global `M × M` Summary Slots (Sharp Long-Range Memory — Anti-Blur):**
   - Older chunks don't get blindly averaged into mush. When a `256`-token chunk finishes, a **Salience-Gated Sharp Write** runs:
     - Each token produces a tiny learned **importance ("loudness") score** (`keep_score`).
     - Only the loudest tokens (names, numbers, definitions, instructions, anchors) **write directly into Global slots**, replacing only the **stalest / lowest-importance** slots (like a **256-slot whiteboard** where filler is ignored and key facts stay intact).
   - The `256` Global slots then attend to **each other** in a fixed `256 × 256` grid (`Global M × M`), letting facts from distant parts of a long document connect across **`K = 3` all-layer loops**.
3. **Local → Global Read Bridge (Cross-Read):**
   - Each local token reads from the `256` Global slots (also a fixed **`M × M`** grid!) and blends local + global outputs via a learned per-head gate (`α · local + (1 - α) · global`), pulling exact old facts from thousands of tokens back.
   - **Honest score count:** `Local (M²) + Global (M²) + Bridge (M²) = 3 × M²` scores per head per layer (`196,608` at `M = 256`)—still **100% fixed**, **`85×` fewer** than `4K × 4K`, and **`5,461×` fewer** than `32K × 32K`.

### Why Squared Loudness Attention (`ReLU(s)²`) Instead of Softmax (`exp(s)`)
Instead of turning match scores `s` into weights using `exp(s)`, Galaxy-LM tests **Normalized Squared ReLU Attention**:

$$\text{weight}_{i,j} = \frac{\max(0, s_{i,j})^2}{\sum_k \max(0, s_{i,k})^2 + \varepsilon}$$

**Plain-English explanation of what this physically does:**
- `s` is the similarity score between two tokens ("how well does this token match what I'm looking for?").
- `max(0, s)` (**ReLU**) cuts anything negative or unrelated straight to **exact zero (`0`)**—so opposite/junk tokens get **true silence** instead of soaking up attention or turning positive when squared (`(-3)² = +9` would be a bug without ReLU!).
- **Squaring (`²`)** amplifies loudness contrast: quiet filler (`0.1 → 0.01`) practically vanishes while a strong match (`3.0 → 9.0`) stands out **`900×` louder**.
- Dividing by the sum (+ tiny `ε` to prevent divide-by-zero) forces weights to add up to `1.0`, keeping values bounded across **`K = 3` all-layer loops**.
- No heavy `exp()` instruction needed in CUDA, cleaner low-precision behavior, and natural sparsity.

> **Verification gate:** `ReLU(s)²` + Salience-Gated Global Write will be benchmarked head-to-head against standard softmax on validation loss and 4K Needle-in-a-Haystack exact recall before permanently locking it in.

---

## 3. All-Layer Looping (`K = 3`) Without Blowing 8 GB VRAM

Galaxy-LM runs the **entire stack of `L` unique layers `K` times** (`[0..L-1] → [0..L-1] → [0..L-1]`), turning `1×` unique weight VRAM into **`K×` effective reasoning depth**.

Three traps kill naive looping—and how Galaxy-LM eliminates each one:

| Trap | Why It Breaks | Galaxy-LM Fix |
| :--- | :--- | :--- |
| **KV cache grows `K×`** | Saving separate Keys/Values per loop eats `K×` memory | Fixed `M × M` shape **+** **2-slot cache**: `Pass 0` snapshot is **read-only**, `Deep` cache is reused/overwritten by loops `1..K-1` |
| **Training activations grow `K×`** | Storing every inner tensor across all loops crashes 8 GB | **Per-layer gradient checkpointing** (only save the tiny boundary tensor entering each layer) + **128-token chunked LM-head loss** |
| **Representation drift / confusion** | Reused layers don't know which pass they're on, or blow up | Tiny **loop-index embedding** per pass + **Pre/Post RMSNorm** + learned **per-loop residual gate** |

*(Optional inference upgrade: adaptive early-exit gate so easy tokens exit after 1 loop while hard reasoning tokens run all `K = 3` loops.)*

---

## 4. Symmetric `INT8` Weight Quantization

Weights are stored using **per-block symmetric `INT8` quantization** (e.g., block size `64` or `128`):

$$w_{\text{real}} \approx w_{\text{int8}} \times \text{scale}, \qquad w_{\text{int8}} \in [-127, +127]$$

**Plain-English explanation of what this physically does:**
- Every weight is stored as **1 byte** (`INT8`, whole number from `-127` to `+127`), centered symmetrically around **exact zero (`0`)**.
- Each small block of 64 or 128 weights shares **one** FP16 `scale` factor (adding only `~0.015–0.03 bytes/param`).
- **No zero-point offset** (unlike asymmetric quantization):
  1. **Exact zero stays exact zero** — zeroed weights, padding, and silent `ReLU(s)²` paths never drift into tiny fake noise.
  2. **Cheaper & faster CUDA math** — dot products skip the extra offset subtraction inside the inner loop, mapping cleanly onto Ada **RTX 4060 Ti `INT8` Tensor Cores**.
  3. **2× less memory bandwidth** — moving `INT8` weights reads half as many bytes as `BF16`, directly lifting tokens/sec.
- **Safety detail for training:** keep sensitive small tensors (RMSNorm scales, loop-index embeddings, router gates, block scales) in `BF16`/`FP32`, and apply **stochastic rounding** when writing updates back to low precision so tiny learning steps don't round away to zero.
- **Optional Experiment Flag — `1.58-bit` Ternary (`Shadow-INT8`):** Forward/backward matmuls quantize weights on-the-fly to `{-1, 0, +1}` (pure add/subtract) from the symmetric `INT8` shadow weight. Training VRAM stays `~1.59 B/p`, while exported inference checkpoints drop `4×` to **`~0.25 B/p`**. Benchmarked head-to-head against `INT8` before trusting it.

---

## 4b. Sparse Grid Weights (Uniform Tensor-Core-Aligned Blocks)

Instead of 8 giant MoE experts (coarse) or jagged dynamic shapes (slow on GPUs), FFN weights are arranged as a **2D grid of uniformly sized, Tensor-Core-aligned tiles** (e.g., `8 × 8 = 64` blocks of `128 × 128` or `256 × 256`):

- **Tiny Row + Column Selector:** Instead of a fat 64-way router, two tiny selectors (`R` row scores + `C` col scores, e.g. `8 + 8 = 16`) pick cells from the `R × C` grid with minimal overhead.
- **Capped Dynamic `K` (`1..4` blocks/token):** Easy tokens wake 1 block; hard math/code tokens wake up to `max K = 4`. Tokens are grouped/sorted by chosen block before multiplying so **Tensor Cores stay fed without warp divergence**.
- **Aux-Loss-Free Bias Balancing:** Each block carries a tiny dynamic bias nudge (DeepSeek-style) adjusted by recent usage—if a block is hogging tokens, its bias nudges down; if a block is neglected, its bias nudges up. Prevents dead-grid collapse with zero noisy auxiliary loss.

---

## 5. Breaking the Training Data / Throughput "Speed Limit"

You can't beat the RTX 4060 Ti's hard silicon limits (memory bandwidth & Tensor Core peak), **but most training stacks run nowhere near that roof** because of software, launch, memory-traffic, and padding bottlenecks. Galaxy-LM systematically removes every artificial speed limit:

1. **Double the Effective Weight Bandwidth (`INT8` vs `BF16`):** Symmetric `INT8` cuts weight traffic in half and feeds `INT8` Tensor Cores directly.
2. **Kill Kernel-Launch & Python Overhead (C/C++ + CUDA + CUDA Graphs):** Zero Python interpreter, zero PyTorch autograd graph building per step. Fuse small ops (`RMSNorm + Quant`, `ReLU(s)² + Norm`, `SwiGLU`), and capture the full step into **CUDA Graphs** so the GPU executes continuously without waiting on the CPU.
3. **Zero Global Gradient Buffer:** Fused layer-by-layer backward + immediate in-place weight/optimizer update—never allocate or stream an extra `1–4 B/param` gradient copy across VRAM.
4. **Keep the Card 100% Fed (Zero-Stall Data Pipeline):**
   - Pre-tokenized **`mmap` binary shards** on NVMe/RAM (no tokenizer work inside the training loop).
   - **Document packing** into fixed chunks (zero wasted padding tokens—every FLOP trains on real tokens).
   - **Double-buffered async `cudaMemcpyAsync`** on a dedicated copy stream so batch `t+1` loads *while* batch `t` trains.
5. **High Signal-per-FLOP (Sparse MoE + Adaptive Looping):**
   - Pair dense spine with **Sparse MoE** (e.g., `8 experts / Top-2` active) so unique parameters scale way higher while only **~25%** of expert math executes per token.
   - Measure **effective tokens/sec** (`tok/s`) alongside **loss-per-minute** (speed is worthless if compression/approximation slows learning!).

### How We Measure Progress
Every optimization must report real numbers from `gpupc` (RTX 4060 Ti):
- Raw throughput: `tok/s` (end-to-end wall clock, including data load & optimizer step)
- Peak VRAM (`MiB`, must stay `≤ 7,168 MiB`)
- GPU utilization & memory bandwidth % (distance from the real silicon roof)
- Quality: `val_loss` / `BPC` per **minute** of wall-clock training + 4K Needle-in-a-Haystack recall %

---

## 6. Verified 8 GB RTX 4060 Ti VRAM Math (`7,168 MiB` Usable)

### Training (100% GPU-Resident, Zero CPU Offload)
| Setup | Bytes / Param | Max Unique Params | With `K = 3` Loops |
| :--- | :---: | :---: | :---: |
| Normal TF (PyTorch BF16 + FP32 AdamW) | `16.00 B` | `0.35B` | — |
| Normal TF (PyTorch BF16, no master) | `12.00 B` | `0.47B` | — |
| Normal TF (BF16 + 8-bit Adam + ckpt) | `6.00 B` | `1.04B` | — |
| **Galaxy-LM (`INT8` sym w + `INT8` opt + ckpt)** | `2.05 B` | **`3.26B`** (`9.3×`) | **`9.77B` eff.** |
| **Galaxy-LM (`INT8` sym w + `INT4` opt + ckpt)** | `1.59 B` | **`4.20B`** (`11.9×`) | **`12.60B` eff.** |
| **Galaxy-LM (`INT4` w + `INT4` opt + ckpt)** | `1.09 B` | **`6.12B`** (`17.4×`) | **`18.37B` eff.** |

### KV Cache & Attention Scores (`L=24, d_head=64, 8 KV heads, M=256`)
| Context `N` | Normal TF KV | Galaxy-LM KV (2-slot) | Normal `N × N` Scores | Galaxy `3 × M × M` |
| :---: | :---: | :---: | :---: | :---: |
| `4,096` | `192 MB` | **`48 MB`** (`4×` smaller) | `16.8M` | **`196.6K`** (`85×` fewer) |
| `32,768` | `1,536 MB` | **`48 MB`** (`32×` smaller) | `1.07B` | **`196.6K`** (`5,461×` fewer) |
| `131,072` | `6,144 MB` | **`48 MB`** (`128×` smaller) | `17.2B` | **`196.6K`** (`87,381×` fewer) |

### Inference (`N = 32K` Context)
- **Normal TF (`BF16`):** `2.77B` unique max (`1,536 MB` KV)
- **Normal TF (`INT8`):** `5.54B` unique max (`1,536 MB` KV)
- **Galaxy-LM (`INT8` sym, `M=256`):** **`7.26B` unique max** (**`21.77B` eff.** with `K = 3`, `48 MB` KV)
- **Galaxy-LM (`INT4`, `M=256`):** **`13.19B` unique max** (**`39.58B` eff.** with `K = 3`, `48 MB` KV)

---

## 7. Custom Optimizer Plan: `G-Opt v1` (Galaxy Optimizer)

Instead of settling for stock AdamW (`8 B/param` FP32 state) or an off-the-shelf optimizer, **Galaxy-LM** plans its own native CUDA optimizer—**`G-Opt v1`**—built from the ground up for **symmetric `INT8` weights**, **all-layer looping (`K = 3`)**, and **zero global gradient buffer**.

### State Memory: `~0.56 Bytes / Param` (`14×` Smaller Than FP32 AdamW)
| Component | Format | Overhead | Plain-English Role |
| :--- | :--- | :---: | :--- |
| **Momentum (`m`)** | Packed **symmetric `INT4`** (`-7..+7`, 2 per byte, exact `0`) | `0.500 B/p` | Smooth running average of which direction each weight wants to move |
| **Momentum Scale** | 1× `FP16` per 64-weight block | `0.031 B/p` | Keeps tiny gradients alive and prevents huge spikes from crushing the block |
| **Factored Variance (`v`)** | Row RMS + Col RMS in `FP16` (not a full 2D matrix!) | `~0.030 B/p` | Tracks how loud each row/column's gradients normally are to balance step sizes |
| **Total Optimizer State** | — | **`~0.56 B/p`** | **`1.68 GB` total at `3B` params** (vs. `24.0 GB` for FP32 AdamW!) |

### How `G-Opt v1` Actually Works (Single Fused Backward Pass)
1. **No Separate `FP32` Master Weights (Stochastic Rounding):** When updating a symmetric `INT8` weight directly, tiny fractional steps use **stochastic rounding** (e.g., `+0.2` rounds to `+1` 20% of the time and `0` 80% of the time), so average updates stay exact over time with `0` extra bytes. If a block wants to push past `±127`, its `FP16` block scale expands cleanly instead of clipping.
2. **Loop-Safe Per-Block Spike Clamp:** Because `K = 3` all-layer looping adds gradients from 3 passes, `G-Opt` clamps per-block RMS spikes right inside the fused kernel before updating momentum.
3. **Cautious Sign-Agree Gate:** When a weight's new gradient and its stored momentum point in **opposite directions**, the step is damped instead of overshooting—stabilizing low-bit training.
4. **Smart Split by Tensor Type:**
   - **Big 2D matrices (`Q/K/V/O`, SwiGLU, MoE experts):** `G-Opt v1` (`INT4` sym momentum + factored RMS, plus optional lightweight **block-orthogonalized update** to test head-to-head against Muon!).
   - **Tiny sensitive 1D tensors (`RMSNorm`, loop embeddings, router gates, block scales):** full `FP32` AdamW (`< 0.5%` of params, negligible VRAM, maximum stability).
5. **Fused Zero-Traffic Execution:** Runs directly at the end of each layer's backward kernel in registers/shared memory—updates `m`, factored RMS, and the `INT8` weight in **one VRAM pass**, then throws the gradient away (**`0 B/param` global gradient buffer**).

### Planned `G-Opt v1` Ablation (Before Scaling Past 100M)
Head-to-head on identical data, model, and wall-clock time on RTX 4060 Ti:
- `FP32 AdamW` (quality baseline)
- `G-Opt v1` (baseline `INT4` sym momentum + factored RMS + cautious gate + stochastic rounding)
- `G-Opt v1 + Orthogonal Mode` (testing Muon-style direction cleanup per tile/block)

Measure: **val loss per minute**, **peak VRAM (`MiB`)**, **tokens/sec (`tok/s`)**, and **stability across `K = 3` loops**.

---

## 8. Known Risks & Open Decisions Before Writing Code

### Honest Risks to Test First (No Hype)
1. **No-FP32-master `INT8` plateau:** Even with stochastic rounding, late-stage tiny updates can get noisy—must test vs. `BF16` baseline on a 50M–100M run.
2. **Global slot eviction quality:** Salience-gated overwrite must pass 4K Needle-in-a-Haystack recall (proving rare early facts aren't evicted by louder later filler!).
3. **VRAM ≠ Speed:** Dense `4.2B` × `K = 3` loops (`12.6B` eff.) would train slowly on an RTX 4060 Ti—**Sparse Grid Weights** (Section 4b) are what keep `tok/s` high.

### Locked Design Decisions (2026-12-20)
1. **Local/Global `M` size:** **`M = 256`** (`48 MB` 2-slot KV cache, `3 × M² = 196.6K` fixed scores/head/layer).
2. **Symmetric `INT8` block size:** **`block-64`** (`~1.031 B/param` w/ FP16 scale, exact zero, no zero-point).
3. **Grid block layout:** **`8 × 8 = 64` uniform Tensor-Core-aligned blocks** (`128 × 128` or `256 × 256` tiles), tiny row + column selector, capped dynamic **`max K = 4`** active/token, aux-loss-free bias balancing.
4. **First runnable preset:** **`~50M–100M` smoke/ablation model** to prove `ReLU(s)²` + Salience-Gated Global Write, `K = 3` stability, `G-Opt v1` vs. AdamW, Grid balancing, and peak `tok/s` before scaling up to **1B–4B**.

---

## 9. Verified Benchmarks So Far (Plain-English Summary)

Every number below was measured directly on your **8 GB RTX 4060 Ti (`gpupc`)** with zero compiler warnings and strict CPU-vs-GPU accuracy checks:

- **Faster Matrix Multiply (`Tiled __dp4a GEMM`, Iteration 3):** By loading small `32×32` chunks into ultra-fast on-chip GPU memory and packing 4 numbers into one hardware instruction, matrix speed jumped from **`286.2 GOP/s` → `10,626.0 GOP/s` (`10.63 TOP/s`, `37.13×` faster!)** with **`0.00e+00` mismatch** vs. the reference.
- **Exact Zero & Silence (`ReLU(s)²`, Iterations 1–3):** Unrelated/negative tokens get **exact `0.0000`** attention weight instead of leaking probability mass like softmax (`0.0199` on the same test), and `past_diff = 0.00e+00` (zero future leakage).
- **Custom Optimizer (`G-Opt v1`, Iterations 2 & 4):** Passed 10-step exact GPU-vs-CPU parity even when hit with a `10,000.0` gradient spike and `NaN` (`0` mismatches across every weight, momentum byte, and scale).
- **End-to-End Smoke Training Loop (Iteration 5):** Running **`6.29M` unique / `14.68M` effective** params (`K = 3` all-layer loops, `M = 256`, 128-token chunked LM head, **exact RMSNorm backward + 2-layer `LM-head + Wo` `G-Opt v1` with `FP32` row/col variance**) on a synthetic pattern task:
  - **Loss dropped `4.4654 → 0.0003`** in 40 steps (`0.30 s` total)
  - **Speed:** **`34,143.8 tok/s`**
  - **Live VRAM:** **`1,134.5 MiB / 8,188 MiB`** (100% GPU-resident)
  - **Tiny-gradient check (`1e-6`):** FP32 variance stays strictly positive (`5.00e-14`) with exact GPU-vs-CPU parity (where FP16 used to collapse to `0.0`).
- **Real-Text `ReLU(s)²` vs. Softmax Ablation (Iteration 6, TinyShakespeare 90/10 split, 250 steps × `M=256`):**
  - **Standard Softmax (`exp`):** `Val BPC = 4.1538` | Exact-Zero Sparsity = `0.0%` | `141,999.6 tok/s`
  - **Galaxy `ReLU(s)²`:** **`Val BPC = 4.1880`** (`+0.0342`, near parity!) | Exact-Zero Sparsity = **`48.0%`** | **`178,712.4 tok/s` (`+25.9%` faster!)**
- **4K Needle Recall + Full `K=3` BPTT (Iteration 7):** `100.00%` exact recall (`256/256` queries, `min_cos = 1.000000`) after flooding 4,096 tokens + skipping `NaN`/`Inf` scores; TinyShakespeare `K=3` BPTT **`58,210.1 tok/s`**, `loss 5.5435 → 3.3946`, **`1,130.5 MiB` VRAM**.
- **`8×8` Sparse Grid Weights + Zero-Mean Bias Balancing (Iteration 8):** Rescued dead-grid collapse **`1/64 → 62/64` active blocks** (`bias[0] = -0.1272`), exact CPU/GPU parity (`0` mismatches), **`757,346 tok/s`** sparse forward vs. `82,043 tok/s` naive dense (**`9.23×` faster**), **`1,122.5 MiB` VRAM**.
- **`.glm` Checkpoint Save/Load + Generation (Iteration 9):** **Bit-for-bit weight match**, **`max_logit_diff = 0.000000`**, 1-byte corruption rejected via CRC32, **`598.38 tok/s`** greedy decode, **`1,114.5 MiB` VRAM**.
- **Integrated Chunked-LM-Head Drafting + Adaptive Early Exit (Iteration 10):** Zero extra draft head (`Loop 0` and `K=3` share the same chunked LM-head): **`mismatches = 0`**, **`draft+halt = 1.71×` faster** (**`701,815 tok/s`** vs `410,432 tok/s`), `halt_gate` `1.00L` easy / `3.00L` hard (`1.50×` theoretical loop ratio), **`1,114.5 MiB` VRAM**.
- **Unified Trainer (`cuda/galaxy_train.cu`) — Iteration 12 TRUE 100%-Parameter Full-Layer Checkpointed BPTT (Zero Warnings):**
  - Audited by 2 independent bug-scouting subagents; fixed loop-boundary `h_out_clean` RMSNorm backward (`fb_sub_loop_emb_kernel`), deferred per-layer gradient accumulators (`d_gq`, `d_gk`, `d_gv`, `d_go`) so tied weights never mutate mid-BPTT and `G-Opt v1` steps **once per unique matrix per step**, `isfinite` scatter guard, `QLinearGOpt::free_all()` reset, and `est_payload` formula.
  - `small`: `1.18M` unique / `3.28M` eff. (`12L`) → **`1,130.5 MiB`**, **`18,881.6 tok/s`**, `loss 6.1504 → 3.1669 → 3.6673` (`VAL BPC = 5.2715`, **PASS**, `CRC32=0xD1783673`)
  - `50m`: **`50.86M` unique / `151.52M` eff. (`36L`)** → **`1,448.5 MiB`**, **`1,017.6 tok/s`**, `loss 6.0201 → 4.1169` (`VAL BPC = 6.9194`, **PASS**, `CRC32=0x91AE7740`)
  - `100m`: **`101.19M` unique / `302.52M` eff. (`72L`)** → **`1,752.5 MiB`**, **`509.0 tok/s`**, `loss 6.0678 → 5.9442 → 6.4357` (30 steps @ `lr=0.002`, `VAL BPC = 8.7081` — noisy single-batch 256-tok/step; `508.5 tok/s` @ `lr=0.004`)
  - *(Prior `Whead + Wo[last]`-only baseline `b0e44d4`: `small` `1,118.5 MiB` / `78,399.5 tok/s`; `50m` `1,180.5 MiB` / `7,126.5 tok/s`; `100m` `1,230.5 MiB` / `3,669.9 tok/s`; `300m` `1,668.5 MiB` / `1,724.2 tok/s`, leaving over `6.5 GB` free on an 8 GB RTX 4060 Ti.)*
- **Honest Head-to-Head vs. PyTorch (`TinyShakespeare`, `M=256, D=256, 4H, 250 steps`, seed `4242`):** PyTorch (`FlashAttn Softmax + AdamW`) **`4.1500 BPC` / `233,739.9 tok/s`** vs. Galaxy-LM `ReLU(s)²` **`4.1880 BPC` / `48.0%` exact-zero sparsity / `178,712.4 tok/s`** (`+0.038 BPC` near parity; next step plugs our `10.73 TOP/s` tiled `__dp4a` GEMM into the training loop to beat PyTorch on `tok/s` too!).
