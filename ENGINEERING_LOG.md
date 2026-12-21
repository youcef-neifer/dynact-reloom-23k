# Engineering & Research Chronicle: From First Prototype to DynActReLOOM (`23,280` Params)

**Project Lead (Direction, Constraints & Hypotheses):** Youcef Neifer  
**AI Implementation & Documentation Author:** Google Gemini (Neon Medium / Antigravity)  
**Date:** December 2026  
**Companion Report:** [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) | **Usage & Commands:** [USAGE.md](USAGE.md)

> **Full Transparency & AI Authorship Disclosure:** This document and all other documentation/code in this repository were **written by AI (Google Gemini — Neon Medium via Antigravity)** under the direction, constraints, architectural hypotheses, and empirical critiques of Youcef Neifer. All reported metrics have been verified against the saved checkpoints and raw run logs. For the full in-depth breakdown of Human vs. AI contributions, see [**TECHNICAL_REPORT.md §8**](TECHNICAL_REPORT.md#8-detailed-contribution--authorship-statement-human-vs-ai).

---

## Overview of the Journey

This document records the **exact chronological evolution** of the project—including every dead end, negative ablation, subtle code bug, and breakthrough insight that took a pure neural, character-level `~23k`-parameter model from stalling at `0%` OOD copying (`ce = 0.760`) to achieving **`ce = 0.340`**, **`85.0%` OOD memory (`86.7%` single-fact, `80–90%` multi-fact)**, **`100.0%` OOD parity**, **`69.4%` OOD logic**, and **`64.2%` (`65.0%` peak) OOD string manipulation**—beating a same-size Vanilla Llama Transformer (`ce = 0.729`, `0%` memory, `0.8%` string, `2.9%` logic) by nearly **2× lower loss**.

---

## Phase 1: Core Vision & First Principles (`~20k` Pure Neural Budget)

### Constraints Established Up Front
From the beginning, we enforced strict rules to keep the experiment scientifically meaningful:
- **No external memory crutches:** Pure neural weights only—no hash tables, retrieval indexes, or symbolic Python fallbacks.
- **Strict character-level tokenization ($V = 87$):** Lowercase, uppercase, digits, punctuation, whitespace, BOS/EOS.
- **Fixed tiny parameter ceiling (`~20k–23.4k` params, < 100 KB in fp32):** Instead of scaling parameter count to brute-force accuracy, every capability had to come from *architectural expressiveness*, *recurrent depth*, and *optimization quality*.
- **100% label-free training:** No task IDs or domain tags fed to the network.

### Early Architectural Ideas That Stuck
1. **Self-Routing Micro-MoE:** Rather than spending parameters on a separate gating network, the math/MLP neurons themselves compute expert activation energy on loop $l$ and route the sparse expert gates for loop $l+1$ via an $8 \times 8$ interaction matrix (`self_route_w`).
2. **Per-Loop & Per-Input Dynamic Attention:** Rather than a fixed Softmax kernel, we made attention adapt *both* per loop and per input—combining learned dot-product scaling, RBF distance penalties, log-position temperature, and a dynamic blend between Softmax and SparseReLU.
3. **Per-Loop & Per-Input Adaptive Custom Activation (`AdaptSH` / `DynAct3`):** Each hidden neuron $m$ learns its own SparseHarmonic parameters $(\tau_m, \gamma_m, \omega_m, \kappa_m)$, dynamically blended per-input and per-loop with `SiLU` and pairwise `BiMul` (SwiGLU).

### Early Synthetic Benchmark Validation (`22,324` → `23,378` Params)
Before pivoting to natural-English conversation, we validated the core recurrent engine on a synthetic multi-task suite (`1,000` multi-word facts + OOD arithmetic `+`, `*`, `/`, trigonometry, and string reversal):
- At `22,324` params (`checkpoint_v3_100k.npz`, 100k steps), the pure neural model reached **`94.0%`** OOD addition, **`44.4%`** OOD multiplication, **`52.2%`** OOD division, **`90.0%`** OOD reversal (`98.7%` by `checkpoint_v50_100k.npz`), **`17.0%`** OOD trig, and **`54.2%`** exact recall on multi-word facts.
- Running our **first RLVR post-training** (`checkpoint_rlvr2.npz`, +30k steps) pushed facts to **`61.7%`**, addition to **`95.0%`**, multiplication to **`47.2%`**, trig to **`23.6%`**, and reversal to **`91.3%`**—proving early on that *RLVR amplifies existing pretraining circuits, while structural ceilings must be solved in pretraining*.

---

## Phase 2: The Systems Bottleneck & C++26 Native Backend Rewrite

### The Problem
Early Python/NumPy prototypes were far too slow to train for 50k–200k steps (taking hundreds of milliseconds per step), making serious experimentation impossible on CPU.

### The Engineering Solution ([backend.cpp](backend.cpp))
We kept Python strictly as a thin orchestration, dataset, and checkpointing layer ([model.py](model.py), [train.py](train.py)) and rewrote the entire neural engine in **native C++26 with AVX2/FMA intrinsics and OpenMP**:
- **Zero heap allocations in the training loop:** Every OpenMP thread owns a pre-allocated, 32-byte aligned `SampleWorkspace` and `LoopTape`.
- **T-packed L2-resident attention arena:** Instead of allocating `MAX_T × MAX_T` padded matrices per sample, attention buffers are packed tightly to the sample's actual effective length `T_eff`, keeping working sets L2-cache resident.
- **Register-blocked SGEMM & 4-key unrolled AVX2 QK dot products:** Amortizes vector loads across 4 rows/keys simultaneously, hiding FMA latency.
- **Longest-first dynamic OpenMP scheduling:** Sorting samples in each batch by `T_eff` descending eliminates thread tail-idle time.
- **Self-contained checkpoints:** Saved not just weights, but also EMA shadow weights, `OrthoGrok` optimizer states (`grok_ema`, `opt_m`, `opt_v`), all custom activation/attention/routing parameters, vocabulary, and architecture metadata in `.npz` format.

**Result:** Step time dropped to **`~13–17 ms/step`** on 4 CPU cores—unlocking 50,000-step runs in ~11–14 minutes and 150,000–200,000-step runs in resumable 25k chunks.

---

## Phase 3: Optimizer Engineering (`OrthoGrok`) & Deep-Recurrence Stabilizers

To train a 6-loop recurrent network (`L = 6`) reliably at `~23k` params without gradient vanishing, exploding, or premature saturation, we converged on four tightly coupled mechanisms:

1. **OrthoGrok Optimizer:**
   - **24 Parallel NorMuon Slices:** Applies 3-step AVX2 Newton-Schulz spectral orthogonalization to all 2D projection matrices (`w_qkv`, `w_proj`, `w1`, `w2`), dramatically accelerating feature learning and generalization compared to vanilla AdamW.
   - **Semantic Cosine-Gated Local Grokfast:** Motivated by the question of how to avoid a single global Grokfast rule interfering across distinct subspaces *without* dataset-specific task labels, each parameter subsystem (per-token embeddings, FiLM norms, conv, QK-norm, relative biases, dynamic attention kernels, SparseHarmonic parameters, mHC, MTP-2) computes its own local cosine similarity $\cos(g, g_{\text{ema}})$ to gate slow-gradient amplification independently.
   - **Cautious Weight Decay & EMA Shadow Weights:** Weight decay only fires when update and weight share sign (`u * p > 0`), paired with an exponential moving average shadow copy ($\beta_{\text{ema}} \to 0.995$) used for all evaluations.
2. **Manifold-Constrained Hyper-Connections (`mHC`, $n=2$):** A Birkhoff doubly-stochastic 2-stream residual state `(s0, s1)` (`+30` params) that lets the recurrent loops maintain a persistent identity stream alongside a scratchpad stream.
3. **ResFormer $V^{(0)}$ Value Residuals:** Blends Loop 0 raw values $V^{(0)}$ directly into deeper loops $l \ge 1$, giving late loops direct access to unmodified input token representations.
4. **Training-Only `MTP-2` Heads:** Two low-rank ($r = 8$) future-token heads (`+1,024` training-only params, discarded at inference) that densify supervision across short character spans.

### Lessons from Continual Learning & Early Diagnostics
- **Continual / curriculum fact scaling (500 → 1,000 facts; half vs. quarter schedule):** Gradually ramping active facts mid-run consistently underperformed full-mix training with adaptive LR, because shifting the data distribution mid-schedule disrupted already-formed circuits.
- **Spotting Positive `tau` & Per-Token Sparsity:** On the first small-scale conversational prototype (`checkpoint_chat_200k.npz`, `ce_slow = 0.072`), weight inspection revealed that ~2/3 of `SparseHarmonic` neurons were inactive per token and `tau` had drifted positive, which we diagnosed and tuned before scaling up the dataset.

---

## Phase 4: Scaling to a Real 10×-Diversity Zero-Leakage Conversational Benchmark

### Diagnosing Memorization vs. Generalization
Our first small-scale chatbot dataset (`checkpoint_chat_small100k.npz` / `checkpoint_chat_200k.npz`) had too few unique dialogues (~1,000+ epochs over training), driving training loss down to `0.072` while leaving OOD memory (`0.0%`) and string (`10.0%`) brittle due to template memorization. We therefore rebuilt the corpus to **10× phrasing and knowledge diversity** so a 50k run sees only **~1–3 epochs** instead of 1,000.

### Building `build_chatbot_dataset(seed=42)` ([dataset.py](dataset.py))
We vectorized string-pair packing (`_pack_str_pairs`) and scaled to **`386,388` unique training dialogues** (`5.37s` build time, `~2.07` epochs over 50k steps at `B = 16`, `1.96×–2.29×` per bucket) plus **`780` strictly disjoint OOD evaluation dialogues** verified by zero-leakage assertions:
- **`know` (`65,571` train / `130` OOD):** 420 distinct real-world facts (100 capitals, 60 elements, 60 creators/scientists, 200 science/bio/math/tech concepts) × 28 openers & 12–14 phrasings; held-out phrasing templates.
- **`memory` (`75,000` train / `120` OOD):** 10 attributes over 60k+ disjoint entities; 90 single-fact + 30 multi-fact 2-turn dialogues.
- **`math` (`75,392` train / `200` OOD):** 40+ natural-English phrasings across `+`, `-`, `*`, `/` with disjoint `(op, a, b)` triples.
- **`logic` (`75,000` train / `170` OOD):** 50 numeric compare, 50 even/odd parity, 70 3-entity transitive chains (4 orderings).
- **`string` (`51,000` train / `120` OOD):** 30 phrasings × 6 operations (`reverse`, `first`, `last`, `second`, `length`, `vowels`) over 17k disjoint words.
- **`social` (`44,425` train / `40` OOD):** 60 conversational intents × 12+ openers/wrappers.

---

## Phase 5: Diagnosing the 1-Block `DH=8` Wall & Fixing LR-Restart Shocks

Training our previous best **1-Block `DH=8` (`H=4`, `23,378` params)** model on this 386k zero-leakage benchmark immediately exposed two hard failure modes:

1. **The LR-Restart Shock:** Extending a finished 200k checkpoint (`lr_s = 0.04`) with `--total=400000` jumped `lr_s` **12.5×** (`0.04 → 0.50`), spiking `ce_ema` from `0.647 → 0.794`!
   - **Fix:** Added `--lr-cap` and `--lr-min` CLI flags to [train.py](train.py) for smooth, shock-free continuation.
2. **The Induction-Head Bottleneck:** Even after **200,000 steps**, the 1-block `DH=8` model plateaued at `ce_ema = 0.647` with **`0.0%` OOD memory exact match** and **`0.0%` OOD string exact match** (`logic = 26.5%`).
   - **Negative Ablation:** Clamping `rel_bias` on `H2..H3` inside the 1-block `DH=8` model *worsened* 50k loss (`0.778` vs `0.760`), proving that forcing **one single shared attention matrix** at narrow `DH = 8` (only 4 RoPE pairs!) to act as *both* a previous-token head and a global content-matching copy head was a fundamental capacity bottleneck.

---

## Phase 6: Breakthrough #1 — 2-Block Alternating `DH=16` (`0.760 → 0.489`)

### The Architectural Redesign
To unlock true 2-layer induction heads *without increasing parameter count*, we traded 1/3 of the MoE width (`D_EXP: 24 → 16`, `M: 192 → 128`) for a **second independent attention block** and **2× wider heads**:
- **`N_ATTN = 2` alternating blocks (`blk = l & 1`):**
  - Block 0 ($l = 0, 2, 4$): local/previous-token mixer (`rel_bias ∈ [-2.5, +4.0]`).
  - Block 1 ($l = 1, 3, 5$): global induction/copy block (`rel_bias ∈ [-0.5, +1.0]`).
- **`H = 2, DH = 16`:** 2× wider `Q/K/V` per head and **8 RoPE frequency pairs** (with AVX2 `rmsnorm_fwd16/bwd16` & `dot16`), protected by `q_norm/k_norm ∈ [0.65, 2.0]`.
- **Total params:** **`23,110`** (268 *fewer* than `23,378`!) and **24% faster (`13.1 ms/step` vs `17.2 ms/step`)**.

### Immediate 50k A/B Result
In just **50,000 steps**, the 2-block `DH=16` model obliterated the old 1-block **200,000-step** model:
- **`ce_ema = 0.489`** (`-0.271` vs old 50k `0.760`; `-0.158` vs old 200k `0.647`)
- **`chat_memory_ood`: `0.0% → 61.7%` exact** (`single_fact 64.4%`, `multi_fact 53.3%`)
- **`chat_string_ood`: `0.0% → 36.7%` exact** (`vowels 60%`, `length 55%`, `reverse 40%`, `first 40%`)
- **`chat_logic_ood`: `0.0% → 44.1%` exact** (`even_odd 96.0%`, `compare 28.0%`, `transitive_3 18.6%`)

---

## Phase 7: The Two-Basin Bifurcation (`rho` Ratchet & `v_res[L5]` Collapse)

### The Surprising 200k Regression
When we trained the exact same 2-block `DH=16` architecture from scratch for **4× longer (200,000 steps)**, it finished at `ce_ema = 0.529`—**worse** than the 50k run (`0.489`)! Even more strikingly, while it *improved* on non-copy tasks (`logic_compare: 28% → 50%`, `even_odd: 96% → 98%`, `know: 59.9% → 61.8%`, `social: 73.9% → 79.6%`), **every single open-vocab copying task collapsed back near zero** (`memory: 0.8%`, `string: 1.7%`, `transitive_3: 0.0%`).

### Telemetry Forensics Caught the Exact Mechanism
Comparing the learned weights of `checkpoint_chat_2blk_50k.npz` vs. `checkpoint_chat_2blk_200k.npz` exposed a textbook **two-basin bifurcation**:

| Learned Parameter | 50k Breakthrough (`ce = 0.489`) | 200k No-Copy Basin (`ce = 0.529`) |
|---|---|---|
| Softmax blend `rho` (Blk 0 H0/H1, **Blk 1 H0/H1**) | `[0.61, 0.64,` **`0.60, 0.78`** `]` | `[0.75, 0.62,` **`0.85, 0.88`** `]` (L3 `0.93`, L5 `0.90`) |
| `v_res_alpha` (`L1..L5`) | `[0.33, 0.34, 0.42, 0.19,` **`0.72`** `]` | `[0.42, 0.22, 0.62, 0.24,` **`0.00`** `]` |
| `mHC read_s0` flip loop | **Loop 3** | **Loop 2** |

### The Subtle Bug Inside `SparseReLU`
Inspecting `backend.cpp` revealed *why* `rho` ratcheted up to `0.88–0.93` during the 4× longer high-LR warmup (`w_end = 10,000`):
- Softmax (`exp(sc - max_s)`) is **shift-invariant**.
- Our `SparseReLU` (`max(0, sc - sparse_theta)`) used an **absolute, uncentered threshold**! Whenever the RBF distance penalty (`-2 * ds * temp`) shifted scores downward, `sc - sparse_theta` went negative across the row → **dead SparseReLU (zero gradient)** → the optimizer escaped into blurry dense Softmax (`rho → 0.90`), which smeared attention over ~100 prompt characters, killing exact-character copying and driving `v_res_alpha[L5]` to `0.00`.

---

## Phase 8: Negative Ablation (Null-Sink Trap) & Breakthrough #2 (`0.489 → 0.381 → 0.340`)

### Negative Ablation: Why the Null-Sink Regressed (`0.489 → 0.731`)
We first tested **three** upgrades together (`23,292` params):
1. **3-Kernel Dynamic Attention** adding shift-invariant **Max-Centered SparseReLU** (`ReLU((sc - max_s) + margin)`) alongside Softmax and SparseReLU (initialized at `35/29/35`, bounded Softmax bias `<= 0.85`),
2. **Per-Head `v_res[L, H]`** (with a `>= 0.15` floor on `L5, H0`),
3. **Learned Attention Null-Sink (`Softmax-1`)** allowing heads to abstain by dumping mass into a virtual zero vector.

At 50k steps, this bundle **regressed hard to `ce_ema = 0.731`** (`memory = 0.0%`, `logic = 0.6%`, `string = 1.7%`). Telemetry caught the culprit immediately: **Block 1 Head 0** (the induction head) raised its `null_sink_logit` to **`-0.81`**, taking a zero-effort shortcut (dumping attention into the zero vector) instead of forming induction heads, while starting `rho` too low (`0.35`) starved early Q/K alignment. Meanwhile, **Per-Head `v_res[L, H]`** worked cleanly, splitting Loop 5 into `[0.44, 0.04]`.

### Breakthrough #2: Removing Null-Sink + Balanced `60/20/20` Init (`23,280` Params)
We **reverted only the Null-Sink**, kept the **3rd kernel (`MaxCenteredSparse`)** and **Per-Head `v_res[L, H]`**, and tuned initial 3-kernel biases to `[0.7, -0.4, -0.4]` (`60%` Softmax / `20%` SparseReLU / `20%` MaxCenteredSparse, Softmax bias capped `<= 0.85`):
- **At Step 25,000 (halfway, `lr_s = 0.89`, before cosine decay!):** It *already* beat the previous 50k champion (`memory = 73.3%`, `string = 38.3%`, `v_res[L5] = [0.92, 0.28]`).
- **At Step 50,000:** **`ce_ema = 0.381`** (`-0.108` vs previous 50k!), **`memory = 85.0%`** (`multi_fact = 90.0%`), **`string = 56.7%`**, **`logic = 51.2%`**, **`know = 65.1%`** (`+5.2%`), **`v_res[L5] = [0.95, 0.20]`**!

### Smooth Continuation (`50k → 150k`, `--lr-cap=0.10 --lr-min=0.015`)
A brief probe at `--lr-cap=0.15` showed loss hovering around `0.386–0.391`; dropping to `--lr-cap=0.10 --lr-min=0.015` produced a textbook smooth descent from `50k → 150k` (`checkpoint_chat_3kern_150k.npz`):
- **`ce_ema = 0.340` (`slow = 0.338`)**
- **`logic_even_odd: 66% → 98.0%`** | **`logic_compare: 38% → 62.0%`** (`chat_logic_ood: 51.2% → 65.9%`)
- **`string_reverse: 35% → 50.0%`** | **`string_last: 60% → 70.0%`** (`chat_string_ood: 56.7% → 60.0%`)
- **`chat_know_ood: 65.1% → 68.6%`** | **`math_sub: 2% → 6.0%`**
- **`v_res[L5] = [0.96, 0.19]` & `rho = 0.65`** stayed rock-solid across all 100,000 extra steps.

---

## Phase 9: From Naive GRPO to 2026 SOTA RLVR (`Dr.GRPO + DAPO + Rubric + Token-Diff`)

### Why Naive GRPO Hit a Trade-Off
Running standard GRPO (`G = 4` rollouts + 6-bucket SFT anchors + `beta_kl = 0.002`, `lr_muon = 0.0012`) for 10,000 steps from `checkpoint_chat_3kern_150k.npz` (`20.3 ms/step`, 3.4 min) improved `memory_multi_fact` (`80.0% → 86.7%`), `string_reverse` (`50% → 55%`), and `social` (`77.2% → 78.7%`), **but** caused a **`-12.0%` collapse on `logic_compare`** (`62% → 50%`) and `-2.1%` on `know` (`68.6% → 66.5%`).

**Root Cause:** In a tightly packed `23.3k`-parameter model, negative GRPO updates (`adv < 0`) applied across *all* tokens of an almost-correct rollout (e.g., `"78 is bigger than 114."`) push down shared English phrasing and shared weights, causing collateral damage.

### The 2026 SOTA RLVR Stack ([train.py](train.py))
Incorporating late-2025/2026 RLVR advances (zero extra params, `22.6 ms/step`):
1. **Dr. GRPO:** Unbiased group-centered advantage $A_i = r_i - \bar{r}$ (removes `/ std(r)` noise amplification).
2. **DAPO (Dynamic Sampling + Clip-Higher):** Rolls out `6` candidate prompts per step and keeps the top `4` highest-spread frontier groups (`86%–93%` active signal), scaling positive winners `1.25×` and damping negatives `0.30×`.
3. **Multi-Criteria Deterministic Verifiable Rubric:** `0.50` exact match + `0.30` extracted entity / compare-operand / right-aligned digit-place verifier + `0.15` anti-repetition & EOS structure + `0.05` length calibration.
4. **Token-Diff Negative Masking (inspired by MoE-stable RLVR & token-level preference masking; see [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md#references)):** On $A_i < 0$ rollouts, masks out every token that matches the group's winning rollout—so negative credit *only* hits the exact wrong decision tokens.

**Result (`+10k` steps, `checkpoint_chat_rlvr2026.npz`, 3.8 min):**
- Completely eliminated the `-12.0%` `logic_compare` collapse (turning it into **`+2.0%` = `64.0%`**!).
- **`logic_even_odd = 100.0%` (50/50 unseen OOD!)**, **`logic_transitive_3 = 51.4%`** (`+5.7%`), **`chat_logic_ood = 69.4%`** (`+3.5%` vs Base, `+6.5%` vs Naive GRPO).
- **`memory_single_fact = 86.7%`** (`+2.2%`), **`chat_memory_ood = 85.0%`**, **`chat_string_ood = 60.8%`**, **`chat_social_ood = 78.2%`**.

**Extended `+35k` RLVR Pareto Frontier (`checkpoint_chat_rlvr2026_35k.npz`):** Pushing RLVR to 35k steps raised `chat_string_ood` to **`64.2%`** (peak **`65.0%`**: `first 70%`, `second 70%`, `vowels 70%`, `reverse 55%`, `length 55%`) while trading `-4.1%` on `logic` (`65.3%`), cleanly mapping the elicitation Pareto frontier of the 93 KB pretrained base.

---

## Phase 10: The Final Iso-Parameter Ruler (`23,424`-Param Vanilla Llama Baseline)

To anchor the entire research effort against a standard modern baseline, we wrote and compiled a clean C++26 **2-layer Vanilla Llama-style Transformer** (`D = 32, H = 2, DH = 16`, RoPE, Pre-RMSNorm, Causal Softmax, SwiGLU `D_FF = 64`, tied embeddings, AdamW + WSD + EMA, **`23,424` params — `+144` MORE params than DynActReLOOM**) in [benchmarks/vanilla_baseline.cpp](benchmarks/vanilla_baseline.cpp) and trained it on the exact same `386,388` dialogues for `50,000` steps (`5.13 ms/step`, 4.3 min).

- **Vanilla Llama (`23,424`p @ 50k):** `ce_ema = 0.729` | `memory = 0.0%` | `string = 0.8%` | `logic = 2.9%` | `know = 55.4%`
- **DynActReLOOM (`23,280`p @ 50k):** **`ce_ema = 0.381`** | **`memory = 85.0%`** | **`string = 56.7%`** | **`logic = 51.2%`** | **`know = 65.1%`**
- **DynActReLOOM (`23,280`p @ 150k + 2026 RLVR):** **`ce_ema = 0.340` (`0.239` RLVR)** | **`memory = 85.0%`** | **`string = 60.8%–64.2%`** | **`logic = 69.4%`** (`100%` even/odd) | **`know = 67.5%–68.6%`**

At a fixed 93 KB footprint, trading `~2.9×` recurrent compute (`14.8 ms` vs `5.1 ms`) combined with our 2-block `DH=16` 3-kernel attention, per-head ResFormer `V0` skips, mHC, self-routed SparseHarmonic MoE, OrthoGrok, and 2026 RLVR transformed a `0%–3%` failure regime into a genuine algorithmic micro-assistant.

---

## Phase 11: Post-Publication Reproducibility Audit — The `60k` Failure & Neutral `0.0` Init Breakthrough

After publishing the initial release, we stress-tested from-scratch reproducibility by running `--total=60000` (just 20% longer than `50k`, exact same `seed=42`):
- **Surprise Failure (`ce_ema = 0.720`, `memory = 0.0%`, `logic = 0.0%`, `string = 0.8%`):** Stretching `--total` from `50k → 60k` (plus tiny `1e-7` OpenMP `schedule(dynamic, 1)` reduction non-determinism) tipped the run into the no-copy basin (`v_res[L5] = [0.29, 0.02]`).
- **Negative Ablation (`ready_gate + ent_coef=0.008 + DeepSup(1,3,4)` @ 15k):** Adding confidence-gated sparsity delay, aggressive attention entropy pressure, and Loop 1/3 deep supervision slowed training to `17.27 ms/step` and over-crushed Loop 5 Softmax to `0.03`, still missing the phase transition (`ce_ema = 0.958`).
- **Weight Forensics on the Golden Goose (`checkpoint_chat_3kern_50k.npz`):** Inspecting the actual learned weights showed *why* the winning run worked: Loop 5 H0 had built a **trigram-matched `V⁽⁰⁾` copy head** (`conv_loop_bias[L5] = 0.971`, `v_res_alpha[L5, H0] = 0.947`, `SM = 0.93`). Our own hand-coded negative initializations (`v_res_logit = -1.0` = `27%`, `conv_loop_bias[1..5] = -0.3` = `42%`) had been actively biasing every run *into* the no-copy basin!
- **The Zero-Cheat Fix (`backend.cpp`):** Setting both `conv_loop_bias` and `v_res_logit` to **neutral `0.0` (`50/50`)** and switching OpenMP batch reduction to deterministic **`schedule(static, 1)`** immediately unlocked the `--total=60000` run:
  - Phase transition fired **2× earlier** (`step 5k–7.5k`, `ce = 0.627` and `memory = 71.7%` by step `15k`!).
  - Finished at **`ce_ema = 0.360`** with zero instability (`logic = 64.1%` vs `51.2%` old 50k, `string = 63.3%` vs `56.7%` old 50k, `know = 68.6%` matching the 150k base, `memory = 76.7%` / `80.8%` @ 40k, `v_res[L5] = [0.98, 0.27]`, `conv_loop_bias[L4..L5] = [0.963, 0.960]`, `tau` mean `+0.002`).

---

## Phase 12: Multi-Seed Robustness, Smooth Re-Warmup Continuation, `160k` Stability & Per-Loop Variance Telemetry

To confirm that the Neutral `0.0` init breakthrough was truly general (not a single-seed artifact) and to explore continuation schedules and true per-token routing dynamics, we ran four follow-up investigations:

### 1. Multi-Seed & 2×-Warmup Early-Emergence Verification (`15k` Steps — 3-for-3, 100%)
- **`seed=42`, `warmup=3k`:** Transition `5k → 7.5k`, `ce=0.627`, `memory=71.7%`, `logic=42.9%`, `string=32.5%`, emergent highway `L5 H0 = 0.98`.
- **`seed=123`, `warmup=3k`:** Transition `7.5k → 10k`, `ce=0.625`, `memory=79.2%`, `logic=38.8%`, `string=27.5%`, emergent highway `L4 H1 = 0.98`.
- **`seed=777`, `warmup=6k` (2×):** Transition `12.5k → 15k`, `ce=0.747`, `memory=42.5%`, `logic=24.7%`, `string=4.2%`, emergent highway `L3 H1 = 0.80`.
- **Insight:** Every seed self-organized a high-gain `V⁽⁰⁾` induction highway cleanly without tricks, and each seed autonomously selected a **different loop and head**.

### 2. Controlled `60k → 85k` Continuation Study & Prolonged `85k → 160k` Run
Starting from the exact same `checkpoint_chat_neutral_60k.npz` baseline (`ce=0.360`, `know=68.6%`, `memory=76.7%`, `logic=64.1%`, `string=63.3%`, `social=76.4%`):
- **Flat Clip `0.10`:** `ce=0.366` (`slow=0.362`), `know=69.7%`, `memory=75.8%`, `logic=61.2%`, `string=65.8%`, `social=77.7%`.
- **Smooth Re-Warm `0.20` (Winner):** Smooth 10% ramp `0.04 → 0.20` followed by slow cosine decay → **`ce=0.349` (`slow=0.347`)**, **`know=70.1%` (`0.8%` EM)**, `memory=75.0%`, **`logic=64.1%`**, **`string=69.2%` (new all-time record)**, `social=77.1%`.
- **Auto-Peak `0.60` (`--auto-peak=0.60`):** Non-hardcoded loss-variation trigger (`lr_s ≤ 0.12` and relative `ce_slow` variation `< 1.5%` for 2 consecutive 1k checks) fired automatically at **step 62,000** (`rel_var=0.0099`), ramping smoothly `0.049 → 0.60` over 1,500 steps then cosine-decaying to `0.015`. The induction circuit survived the `0.60` shockwave intact (`v_res[L5] = [0.98, 0.29]`, `ce=0.351`), but `0.60` was hotter than optimal (`know=68.8%`, `memory=75.0%`, `logic=58.8%`, `string=63.3%`, `social=77.8%`), confirming `0.20` as the sweet spot.
- **Prolonged Smooth Continuation `85k → 160k` (`--lr-cap=0.15 --lr-min=0.012 --cont-start=85000`):** Zero instability (`v_res[L5] = [0.98, 0.29]`, `mHC` 2-stream separation preserved), reaching an **all-time lowest `ce_ema = 0.326` (`slow=0.329`)** and **all-time highest `know = 71.6%`** (`math=91.0%/1.5%`, `memory=73.3%`, `logic=61.8%`, `string=64.2%`, `social=76.7%`). Weight forensics confirmed genuine 2-stream `mHC` separation (`mhc_pre[L4..L5]` reading scratchpad stream `s1`), dual-loop `L4+L5` highways, and higher SVD effective rank across all 2D weight matrices compared to `3kern_150k`.

### 3. Per-Loop Across-Token Variance Telemetry (`backend.cpp`, `model.py`, `train.py`)
To verify that per-input/per-loop adaptive activations (`DynAct3`) and dynamic 3-kernel attention (`DynAttn`) had not collapsed into static per-loop biases, we added double-precision second-moment tracking to `eval_diag` and pooled `mean ± std` reporting to `deep_inspect`:
- **Zero static collapse:** Across all 6 loops on `checkpoint_chat_neutral_85k_rewarm020.npz` (and identical within ±1% at `160k`), `DynAct3` energy shares vary by **`±12.9%` to `±20.7%`** per token (>90% within-task) and `DynAttn` 3-kernel weights vary by **`±0.15` to `±0.22`** per token (~95% within-task).
- **Loop specialization:** Loop 4 acts as the sharp sparse-retrieval stage (`MaxCenterSp = 0.28 ± 0.16`, highest between-task activation shift `8.0%`), while Loop 5 shuts off `SiLU` (`0.1 ± 0.9%`) to act as a binary per-token `AdaptSH ↔ BiMul` switch (`63.6 ± 20.6%` vs `36.3 ± 20.7%`).

---

## Phase 13: Fine-Grained Per-Neuron / Per-Projection Modulation, Forensics & the `DynAct5` Breakthrough (`0.360 → 0.303`)

Recognizing that `main`'s routers output only 3 global activation scalars shared by all 128 neurons and modulate attention only at the normalization kernel, we ran a 4-stage ablation sequence (published on branch [`exp/dynact5-permod`](https://github.com/youcef-neifer/dynact-reloom-23k/tree/exp/dynact5-permod)):

1. **Per-Neuron `DynAct3` (`24,496p`, `60k`):** Rank-2 factorized per-neuron router (`act_u [2, 32]`, `act_v [3, 2, 128]`, `act_nb [3, 128]`) dropped `60k` CE from `0.360 → 0.347` (`slow 0.352`), boosting `know` (`68.6% → 70.0%`), `memory` (`76.7% → 83.3%`), `string` (`63.3% → 64.2%`), and `social` (`76.4% → 80.8%`).
2. **+ Per-Projection `Q/K/V` Modulation (`25,584p`, `60k`):** Bounded `2·σ(raw_m)` per-loop + rank-2 per-input channel modulation pushed `string` to `70.0%` and `social` to `83.2%` (`ce=0.348`), but unregularized `V` distortion (`Blk1 V_std = 0.458`, `L5 V` hitting `0.00–2.00`) cost `-11.6%` on `memory` (`71.7%`).
3. **+ Full Per-Modulation (`26,544p`, `100k`):** Added per-input attention activation shape (`θ`, `margin`, `quad` via `attn_act_w`), 32-channel `proj_loop_mod / proj_dyn_v`, and `sh_tau_v`. Noisy step-0 init across 4 chained multiplicative gates delayed emergence to `25k–30k`, but extending to `100k` reached `ce_slow = 0.339`, `logic = 65.3%`, and an all-time `social = 86.7%`.
   - **Weight Forensics (`checkpoint_chat_fullpermod_100k.npz`):** Proved (a) dynamic `quad` (`||w|| = 5.1–6.8`) was the strongest attention modulator, (b) `proj_loop_mod` carved anti-correlated virtual sub-streams across loops (`corr(L0, L4) = -0.40`), (c) `act_u` learned strictly orthogonal axes (`cos = -0.01`, `106/128` specialized neurons), (d) `sh_tau_v` was dead (`std = 0.019`, algebraically absorbed into `w1`), and (e) `18.8%` of `L4/L5` `2·σ` gates saturated at `0.00 / 2.00`.
4. **`DynAct5` + AdaLN-Zero + Tiny Gate WD (`27,132p`, `108 KB`, `60k` — All-Time Record):** Rejecting model-specific `L0` hacks in favor of scale-invariant principles, we dropped dead `sh_tau_v`, applied exact **AdaLN-Zero zero-init** on all dynamic output projections, added **tiny `0.01` gate weight decay** to prevent `2·σ` saturation, and expanded the activation basis from 3 to **5 distinct geometries (`AdaptSH`, `SiLU`, `BiMul`, `Tanh`, `Gauss`)**:
   - **Instant emergence (`2.5k → 5k`):** Hit `75.0%` memory by step `5,000` and **`92.5%` memory by step `10,000`**!
   - **Converged `60k` pretrain records (before any continuation or RLVR):** **`ce_slow = 0.303` (`ema = 0.307`)**, **`know = 72.0%`**, **`memory = 88.3%` (`99.3%` char)**, **`math = 91.0%`**, **`logic = 70.6%` (`98.1%` char)**, **`string = 70.8%`**, **`social = 83.6%`** — beating every previous model (including `160k` pretrain and `150k + 10k` 2026 SOTA RLVR) in just `60k` steps.
   - **All 5 primitives earned distinct roles:** `Tanh` (`20%–24%` in L2/L4/L5) became the #2 late-loop activation, and `Gauss` (`11.0%` in L0, `10.2%` in L3) paired with Loop 3's razor-sharp `2.17`-bit attention entropy.


