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

## Phase 13: Per-Neuron `DynAct5`, AdaLN-Zero Per-Modulation & `RLVR v2` (`exp/neuroattn-v3` Foundation)

Moving from the `23,280`-parameter `main` branch onto the experimental research branch (`exp/neuroattn-v3`), we shifted focus from chasing a fixed 93 KB ceiling to **deterministic, telemetry-driven science at ultra-small scale (`24k–59k` params)**: isolating one causal mechanism at a time so we can build a verified scaling playbook before later scaling to millions of parameters.

- **Factorized Per-Neuron `DynAct3` (`874fa9a`, `24,496`p) → QKV Modulation (`48ec98d`, `25,584`p) → Full Per-Modulation (`6996cdd`, `26,544`p):** Replacing global activation routing with a rank-2 factorized per-neuron router (`act_u`, `act_v`, `act_nb`) and per-loop/per-input QKV & projection channel modulation reached `ce_slow = 0.339`, `logic = 65.3%`, `social = 86.7%` at 100k.
- **`DynAct5` + AdaLN-Zero + Tiny Gate WD (`6121d74`, `27,132`p):** Expanded the per-neuron activation bank to **5 primitives** (`AdaptSH`, `SiLU`, `BiMul`, `Tanh`, `Gauss`) with tiny gate weight decay and AdaLN-Zero modulation: at 60k, **`ce_slow = 0.303`**, `know = 72.0%`, `memory = 88.3%`, `logic = 70.6%`, `string = 70.8%`, `social = 83.6%`.
- **`RLVR v2` (`be79186`):** Added a rollout distinctness penalty, DAPO frontier filtering, and social cycling to post-training.

---

## Phase 14: NeuroAttn v1 (`28,514`p) & C++26 High-Performance Refactor

### Per-Neuron Per-Loop Attention Gate (`9caad27`, `28,514`p)
To dissolve the rigid wall between "attention layers" and "FFN layers," we let every MoE neuron dynamically decide—per input and per loop—whether to act as an **FFN neuron** or an **Attention neuron**, while retaining that role decision to shift its own `DynAct5` primitive routing (`na_ab`):
- **60k Result (`checkpoint_chat_neuroattn_60k.npz`):** `ce_ema = 0.302` (`slow = 0.297`), **`memory = 99.1% / 91.7% EM`** (new all-time memory record!), `logic = 97.8% / 71.2% EM`, `string = 98.2% / 69.2% EM`, `know = 73.6%`, `social = 85.1%`.

### Exact-Math Optimization & Modern C++26 Adoption (`d743dd3`, `2d67008`)
- **1.45× Exact-Math Speedup (`26.65 → 18.41 ms/step`):** Eliminated redundant normalization/transposition passes and tightened AVX2/FMA micro-kernels with zero numerical drift.
- **C++26 Modernization:** Adopted `consteval` `cmath` `StaticTables`, `[[assume]]`, deducing-`this`, `static operator()`, and `std::bit_cast` across `backend.cpp`, paired with PGO + LTO builds.

---

## Phase 15: NeuroAttn v2 → v3 → v3.1 → v3.2 (`54k–58.8k` Params) & The `D=32` Superposition Discovery

To break past the `0%` exact-match wall on `chat_know_ood` and `chat_social_ood` under a hard `≤ 60k` parameter cap, we redesigned the MoE and neuron roles around three interacting roles (`FFN`, `Attn`, `Bridge`) and an L1-resident associative working memory:

1. **NeuroAttn v2 (`a40d09f`, `54,174`p, `16.64 ms/step`):** Scaled to **`E = 24` Top-3 sparse MoE** (`M = 384` total neurons, `48` active/token), streamlined to 2-kernel dynamic attention, added rank-4 attention readout, explicit FFN/Attn trade-off, and cross-loop feedback. At 60k: **`ce_slow = 0.181`**, `know = 87.7% / 2.3% EM`, `string = 73.3%`, `social = 91.1%` (first non-zero `know` EM, but `memory` dipped to `70.8%`).
2. **NeuroAttn v3 (`99f7d0f`, `58,728`p, `19.55 ms/step`):** Introduced the **3rd neuron role — Associative Bridge** (`FFN / Attn / Bridge` exact 3-way softmax), an L1-resident **Delta-Rule Fast-Weight STM** (`S_t = λ S_{t-1} + β (v_t - S_{t-1} k_t) k_t^T`), and a **Cartesian `Attn × FFN` MoE router** (`exp_route_w`, `exp_route_attn`, `exp_route_bind`).
   - **60k:** `ce_slow = 0.163`, `know = 88.3% / 5.4% EM`, `memory = 75.0%`, `logic = 72.4%`, `string = 76.7%`, `social = 89.9% / 2.5% EM`.
   - **100k:** **`ce_slow = 0.134`**, `know = 92.6% / 10.8% EM`, `logic = 77.1%`, `string = 75.8%`, `social = 90.2% / 2.5% EM`.
3. **NeuroAttn v3.1 (`e87fc8f`, `58,824`p, `23.73 ms/step`):** Un-choked the rank-4 attention/bridge bottleneck into a **full-rank 16D per-neuron readout** (`na_u [16, D]`, `na_s [M]`, `fw_rot [16, 16]`, `na_br_s [M]`) + rank-2 global broadcast, widened Delta-Rule STM to **`8 × 16 = 128` floats**, and sharpened Tri-Role switching.
   - **60k:** `ce_slow = 0.174`, **`know = 88.5% / 16.9% EM`** (3.1× jump in factual exact match!), `memory = 72.5%`, `logic = 65.9%`, `string = 70.0%`, `social = 91.5%`.
   - **100k:** `ce_slow = 0.144`, **`know = 91.8% / 18.5% EM`**, `string = 74.2%`, `social = 91.8%`.
4. **NeuroAttn v3.2 Negative Ablation & `loom_probe_sample` Telemetry (`e663fcb`, `58,734`p, `24.28 ms/step`):** Tested dynamic switching between the 16D-private and rank-4-global buses (`ce_slow = 0.194`, `know = 3.8% EM`, `logic = 57.6%`, `memory = 80.8%`), and built C-level internal state probing (`loom_probe_sample`).
   - **Core Theoretical Insight (`D = 32` Superposition Ceiling):** SVD effective-rank telemetry proved that `s0` was already running at `~28.5 / 32` dimensions—packing **> 3 bits/parameter** of relational/factual structure into a 32-float residual wire. Adding dynamic *bandwidth* (more experts, richer activations, 6 loops) multiplied compute gain but **could not expand the 32D address space**, causing fact retrieval (`know`) and in-context copying (`memory`) to overwrite each other on the same 32-float bus.

---

## Phase 16: The Harvard Split-Bus Series (`v3.3 → v3.4 → v3.5`, Strictly `58,824` Params, `0` Extra)

Taking direct inspiration from computer architecture (**Harvard Architecture**: separate Instruction/Compute bus vs. Data/Memory bus), we repurposed `mHC`'s existing 2-stream state `(s0, s1)` into a **64D Split-Bus** at **zero extra parameters** (`58,824` exact):

1. **NeuroAttn v3.3 — Harvard Split-Bus (`1b84fdd`, `20.57 ms/step`):** Routed `s0` as the Compute/Control bus (Attention + `(1 - p_bridge) * w2`) and `s1` as the persistent Data/Memory bus (`p_bridge * w2`, cross-loop memory).
   - **60k:** `ce_slow = 0.178`, `memory = 98.9% / 84.2% EM` (+11.7% over v3.1!), `string = 75.8%`, `logic = 67.6%`, `know = 89.5% / 8.5% EM`, `social = 92.1% / 2.5% EM`.
   - **Address-Space Breakthrough:** Proved `[s0 || s1]` broke the 32D ceiling: **`49.65 / 64` effective rank @ L1**, **`41.22 / 64` @ L5** (`cos(s0, s1) = +0.79`, `read_s0[L5] = 0.98`).
2. **NeuroAttn v3.4 — `8/8` `w1` Split + Orthogonal Page-Offset (`9cd3e5f`, `22.59 ms/step`):** Split `w1`'s 16 neurons 8/8 between `s0` and `s1` and added a parameter-free orthogonal page-offset residual.
   - **60k:** **`ce_slow = 0.167`**, **`memory = 98.9% / 88.3% EM`**, **`logic = 98.0% / 76.5% EM`**, `string = 98.3% / 71.7% EM`, `know = 88.8% / 7.7% EM`, `social = 90.4%`.
   - **Telemetry Warning:** Rank probing caught a hidden flaw—splitting `w1` 8/8 + Page-Offset compressed `s0` effective rank from `28.5 → 19.9 / 32` (`L5 64D = 31.1 / 64`).
3. **NeuroAttn v3.5 — Cross-Bus & Loop Multiplicative Modulation (`c2a5c99`, `24.16 ms/step`):** Replaced v3.4's `8/8` split + Page-Offset with a 1-line multiplicative bus modulation feeding all 16 `w1` neurons:
   $$x_{\text{ffn}} = x_{\text{norm}} \odot \big(1 + \tanh(\text{RMSNorm}(s_1) + \text{loop\_emb}[l])\big)$$
   - **60k:** **`ce_slow = 0.166`**, **`memory = 99.2% / 88.3% EM`**, `logic = 71.8%`, `string = 71.7%`, `know = 89.1% / 8.5% EM`, `social = 91.4%`.
   - **Rank Restored:** Recovered `s0` rank to `28.5 / 32` and lifted L5 `[s0 || s1]` to **`43.87 / 64`** (`cos = +0.70`).

---

## Phase 17: The 5-Substation Electrical-Grid Audit & Soft Bus Voltage Regulation (`v3.6`, `f00adda`)

Treating the 6-loop recurrent network like an **electrical power grid** where we are pushing maximum information through a narrow pipe, we built `loom_grid_probe` in `backend.cpp` to instrument **5 physical substations** across `v3.1` and `v3.5`. The audit exposed three previously invisible failure modes:

1. **Substation 3 — Expert Congestion:** `45 / 45` `"capital of X"` prompts funneled through the exact same 2 experts (`E8/E12` in v3.1, `E12/E13` in v3.5; routing entropy `1.08–1.31 / 4.52 bits`).
2. **Substations 2 & 4 — L5 Voltage Swell & Gain Saturation:** Across loops `L0 → L5`, `||s0_out||` swelled monotonically from **`4.67 → 24.56`**, forcing Loop 5 to slam `g0_post = 1.994` (ceiling `2.0`), `||proj_mod|| = 8.30`, and `v_res(h1) = 0.95`. This drowned Loop 5 FFN (`||ffn|| = 0.81` vs `||attn|| = 4.38`) and turned `L4 → L5` **net destructive** on `social` (`+48 / -49` flips) and `memory` (`+3 / -10`).
3. **Substations 1 & 5 — Logit-Lens Overwrite:** `37%–56%` of failed tokens were *already* rank-1 at `L3` or `L4` before being overwritten at `L5`; `65%–69%` of failed `know`/`social` tokens had the gold character in the top 3 (median rank `2.0–3.0`, logit gap `1.04–1.54`).

### NeuroAttn v3.6 — Soft Bus Voltage Regulation (`f00adda`, `58,824`p, `0` Extra Params, `23.41 ms/step`)
We inserted a smooth, differentiable L2 voltage regulator at the end of every loop on both `s0` and `s1` (`BUS_REG_VMAX = 1.5f`, ceiling `||v|| ≤ √32 · 1.5 ≈ 8.485`):
$$y = \frac{v}{\sqrt{1 + \|v\|_2^2 / (D \cdot V_{\max}^2)}}$$
- **Grid Stabilized:** Bus voltage flatlined across all 6 loops (`||s0_out|| = 6.10, 7.31, 6.64, 6.19, 5.91, 6.17` instead of `4.67 → 24.56`).
- **All-Time Record 64D Address Space:** `[s0 || s1]` hit **`51.20 / 64` @ L1** and sustained **`48.85 / 64` @ L5** (`+5.0` full dimensions over v3.5!).
- **Stopped `read_s0` Collapse:** `read_s0[L4] = 0.48`, `read_s0[L5] = 0.75` (25% direct `s1` readout into the final logits, vs `0.98` in v3.3).
- **4.6× More Productive Final Loop:** `L4 → L5` net flips on `know` jumped from `+58 → +265`.
- **60k Benchmark (`checkpoint_chat_neuroattn_v36_60k.npz`):** `ce_slow = 0.166`, **`know = 90.3% char / 10.0% EM`** (`CE = 0.3550`, new 60k record!), `memory = 98.5% / 79.2% EM`, `logic = 97.3% / 70.0% EM`, `string = 97.2% / 75.0% EM` (`CE = 0.1000`), `social = 91.6% / 5.0% EM`.

---

## Phase 18: Surgical Measurement Audit, Modular Refactor, `tools/grid_telemetry.py` & `v3.6b` (`5c185fd`)

### Solving the `v3.1` vs. `v3.6` `know` EM Paradox
Why did `v3.6` beat `v3.1` on `chat_know_ood` char accuracy (`90.3%` vs `88.5%`) and CE (`0.355` vs `0.384`), yet trail on `know` exact match (`10.0%` vs `16.9%`)? Auditing measurement quality exposed two noisy proxies (`social EM` on `n = 40` has `2.5%` quantization noise per prompt; aggregate `know CE` over `6,061` tokens is ~98% template/spelling) and isolated the true associative-recall signal: **Entity 1st-Char (`n = 130`)**:

| `chat_know_ood` Slice (60k EMA) | `v3.1` (No Harvard, No Reg) | `v3.6` (Harvard + Voltage Reg) | Causal Diagnosis |
|---|---:|---:|---|
| **Template** (`2,761` tok) CE | `0.461` | **`0.377`** | v3.6 wins decisively on phrasing/structure |
| **Entity Body** (`3,300` tok) CE | `0.426` | **`0.396`** | v3.6 wins on entity spelling/completion |
| **Entity 1st-Char** (`130` tok) CE / Acc / med $p_{\text{gold}}$ | **`0.752` / `77.7%` / `0.705`** | `0.881` / `72.3%` / `0.615` | `23.1%` of v3.6 tokens sit softly in $p \in [0.2, 0.5]$ |

**Exact Root Cause:** In `v3.3–v3.6`, `p_bridge` grew to `43.3%` overall (`~70%` at `L5`), so subtracting `(1 - p_bridge)` on the `w2 → s0` write starved `s0` of `w2`'s associative fact-write impulse (`L5 ||ffn_s0|| = 0.40` vs `||ffn_s1|| = 0.88`).

### Modular Backend Refactor, Permanent Telemetry & `v3.6b` (`5c185fd`)
- **Single-Source-of-Truth Inline Helpers (`backend.cpp`):** Extracted 5 `[[gnu::always_inline]]` helpers (`harvard_ffn_mod_fwd`, `harvard_w2_accum_fwd`, `harvard_w2_bwd`, `mhc_voltage_reg_fwd`, `mhc_voltage_reg_bwd`) shared across `forward_sample`, `backward_sample`, and `forward_token_cached` so future architectural edits require touching one place only.
- **Permanent High-Signal Telemetry Suite ([`tools/grid_telemetry.py`](tools/grid_telemetry.py)):** Automates all 5 high-signal meters (exact EMA CE/EM, Template/Entity/Entity-1st-Char split, 64D `[s0 || s1]` rank & Tri-Role/STM stats, Power Flow, and `L3→L4→L5` Logit-Lens Flip Matrix) on any `.npz` checkpoint.
- **NeuroAttn v3.6b (1-Variable Causal Test, `58,824`p, `0` extra, `22.02 ms/step`):** Removed `(1 - p_bridge)` on `w2 → s0` so `s0` receives `100%` of `w2` (like `v3.1`) while `s1` still receives `p_bridge * w2` as its persistent Harvard Data Bus. Verified `16/16` cached-vs-full parity and 33-block FD gradcheck (`w1/w2`: `cos = +0.99999`, `ratio = 1.001`; `mhc_*`: `cos = +0.9967..+1.0000`).
  - **60k Verified Result (`checkpoint_chat_neuroattn_v36b_60k.npz`):** Causal prediction confirmed on cue — **`Entity 1st-Char Acc` jumped `72.3% → 78.5%`** (beating `v3.1`'s `77.7%`!), `Entity 1st-Char CE` dropped `0.881 → 0.835` (`p_med: 0.615 → 0.669`), **`chat_know_ood` EM jumped `10.0% → 16.2%` (`21/130`)**, L5 64D rank hit a **new all-time record `49.99 / 64` (`L0 = 51.51/64`, `cos = +0.67`)**, bus voltage stayed flat (`5.36 → 6.59`), and `L4 → L5` productivity surged to **`+719 / -124` (`+595` net on `know`, `2.2×` v3.6)** and **`+212 / -3` on `memory`**.
  - **Causal Trade-Off Exposed by Power Flow:** Sending `100%` of `w2` into `s0` at every loop caused `L0/L1` FFN to flood `s0` (`||ffn_s0|| = 14.15` vs `||attn_d|| = 3.59` = `3.94×` at L0; `2.96×` at L1), overpowering early attention/induction and shifting `ce_slow = 0.175`, `memory = 67.5%`, `logic = 60.6%`, `string = 70.8%` toward `v3.1`'s operating point — cleanly proving that `w2 → s0` gating is the exact Pareto dial between early induction (`v3.6`) and associative fact-write impulse (`v3.6b`).

---

## Phase 19: 16-Pathway Neuron Knockout Autopsy & NeuroAttn v3.7 (`ba2b979`, `58,824`p, `0` Extra)

### Auditing What Every Neuron Actually Decides (`18,398` Selection Params = `31.3%`)
Rather than pruning the neuron's rich decision axes, we ran a **16-pathway zero-shot knockout audit** on `v3.6b` (`checkpoint_chat_neuroattn_v36b_60k.npz`) and inspected `backend.cpp` to diagnose *why* certain selectors under-delivered despite large learned weights (`na_ab` rms `0.84`, `na_gamma` rms `0.96` clamped at `2.0`):
1. **The 2-Scalar Keyhole (`ACT_R = 2`):** `act_v` (`3,840`p) and `na_v` (`1,536`p) — `5,376` params (`9.1%` of the model) — both read 32D context through the exact same 2 floats (`act_u @ x_cond`).
2. **Unnormalized `DynAct5` ReLU (`max(0, va) / √5`):** 5 independent unnormalized ReLUs had zero competition, letting static bias (`act_nb = +0.812 ΔCE`) dominate over input-conditional switching (`act_v = +1.194 ΔCE`, ratio `1.47×`).
3. **Saturated `tanh * tanh` Binders (`na_gamma`, `exp_route_bind`)** and **Weak `route_bal` Expert Congestion** (`45/45` capitals funneled through 2/24 experts).

### NeuroAttn v3.7 — Fix #1 (Decoupled Tri-Role) + Fix #2 (5-Way Softmax `DynAct5`, `ba2b979`)
Built on `v3.6b` with **0 extra params** (`58,824` exact; modular `dynact5_softmax_fwd/bwd` helpers, `act_bias` neutral `0.0` init & `[-3, +3]` clamp; `na_v` decoupled onto bounded Attention + STM `(tanh(na_a16[0]), tanh(br_c[0]))`; verified `16/16` parity & exact FD gradcheck `cos = +0.9985..+0.99998`):
- **All-Time Record Associative Recall (`checkpoint_chat_neuroattn_v37_60k.npz`, `25.07 ms/step`):**
  - **`Entity 1st-Char` (`n=130`):** **`82.3%` Acc / `CE = 0.7029` / `p_med = 0.695`** (`+3.8%` over `v3.6b`, `+4.6%` over `v3.1`, `+10.0%` over `v3.6`!).
  - **Massive OOD CE drops vs `v3.6b`:** `memory` CE cut nearly in half (**`0.2305 → 0.1247`**, EM `67.5% → 75.0%`), `logic` CE **`0.1418 → 0.1169`** (EM `60.6% → 64.1%`), `string` CE **`0.1285 → 0.1031`** (`98.1%` char / `70.8%` EM), `Template` CE **`0.4385 → 0.3922`**.
  - **Power Flow Tamed Automatically:** Softmax normalization (`sum(w_p) = 1.0`) cut `L0 ||ffn_s0||` flooding by **39.4%** (`14.15 → 8.57`).
  - **Before/After Knockout Proof:** `act_v` jumped to **`+1.345` mean `ΔCE`** (`dm = +2.052`!) while static `act_nb` dropped **4×** (`+0.812 → +0.200`), making per-neuron activation switching **4.6× more dynamic** (`act_v / act_nb: 1.47× → 6.73×`) and raising `na_router` to `+1.926` (`+30.1 / 1k` params). Meanwhile, `na_v` dipped (`+1.414 → +0.571`) on the 2-scalar Attn/STM input, and `Entity Body` spelling CE (`0.491`) remained gated by **Substation 3 Expert Congestion** — directly motivating Fix #4 (`v3.8`).

### NeuroAttn v3.8 — Negative Ablation: Aggressive Global `route_bal` (`527ddeb`, Reverted in `08fff00`)
Auditing `route_bal` on `v3.7` showed `89.3%` of `know` answer-start tokens hitting 2 experts at `L0` and `99.6%` hitting `E18/E12` at `L2` (`ent = 1.03/4.52b`), while the fixed-sign `±0.002` bias drifted to `+1.0` and hit `±1.5`. We tested **Fix #4 (`v3.8`)**: proportional overload `(cnt - avg)/avg`, zero-centered every step, LR-coupled (`bal_lr = 2.0 * lr_adam`, `~5×` stronger at peak), clamped to `±3.5` (`0` extra params):
- **60k Result (`checkpoint_chat_neuroattn_v38_60k.npz`, `22.99 ms/step`):** Clear negative ablation across every split — `ce_slow = 0.203` (vs `v3.7 = 0.181`), **`Entity 1st-Char = 70.8%` / `CE = 1.1017`** (vs `82.3% / 0.7029`), `know EM = 4.6%` (vs `13.8%`), `memory = 69.2%` (vs `75.0%`), `logic = 51.8%` (vs `64.1%`), `string = 65.8%` (vs `70.8%`).
- **Scaling Law Proved (Marginal vs. Conditional Routing Entropy):** Although `v3.8` lifted `L2` `know` entropy (`1.03b → 2.19b`) and eliminated mean-drift, **Expert 18 STILL took `50.0%` of `know` answer-start tokens across `L1–L4`** while the `5×` hotter `bal_lr` churned expert boundaries during steps `0–40k`. Because batch-level `route_bal` only constrains **marginal** entropy $H(E)$ across all 6 mixed domains, it is mathematically blind to **conditional** intra-domain congestion $H(E \mid \text{domain})$. Reverted `route_bal` to `v3.7`'s stable `±0.002 / ±1.5` rule (`08fff00`, keeping the `lr_adam > 0` eval guard).

---

## Phase 20: Substation 0 Attention Pointer Forensics & NeuroAttn v3.9 Double-Attenuation Discovery (`09451c3`, `1411d45`)

### Building Substation 0 (`loom_attn_probe` + Panel [7]) & Substation 3 (`Panel [5]`)
- **Substation 3 (`3763560`):** Measuring the exact **Entity 1st-Char** lookup token (`mi[sp]`) rather than the template opener (`"The ..."`) proved that `v3.7` already self-organized the optimal MoE regime — sharding facts across `19–22 / 23` experts (`H(E | ent1) = 3.59–3.74b`, `H(E2|E1) = 3.54b`) while focusing `logic` (`3.16–3.56b`) and `memory` (`3.34–3.92b`) on specialist experts.
- **Substation 0 (`09451c3`):** Added read-only `loom_attn_probe` dumping exact causal attention maps `[L,H,T,T]` and post-Attention pre-FFN `h_mid[L,T,D]`. On `v3.7`'s failed copy tokens, **`74.4%–81.0%`** were sharp-but-misaligned Attention pointers (`max_a = 0.440, ent = 1.85b` pointing 1 character off) and **`19.0%–25.6%`** were pure `L5` FFN overwrites (`h_mid[L5]` right, `h_out[L5]` wrong).

### NeuroAttn v3.9 (`1411d45`, `58,824`p, `0` Extra): Softmax `DynAct5` + Protected `(1 - p_bridge) w2 → s0`
Completing the 2×2 factorial (`ReLU vs. Softmax DynAct5` × `Protected vs. Full w2 → s0`):
- **All-Time Algorithmic Records (`checkpoint_chat_neuroattn_v39_60k.npz`, `25.91 ms/step`):** `ce_slow = 0.167`, **`memory = 84.2%` (`CE = 0.0686`)**, **`logic = 75.9%` (`CE = 0.0971`, first ever `< 0.10`!)**, **`string = 76.7%` (`CE = 0.0785`, `78.3%` @ 40k!)**, `L5 64D = 49.95/64` (`cos = +0.63`).
- **Substation 0 Proof:** Total copy failures were **cut in half** (`memory: 58→29`, `string: 69→33`, `logic: 39→23`) and **`L5_FFN_OVERWRITE` dropped to `0.0%`** (`0/29` memory, `1/33` string, `0/23` logic).
- **Double-Attenuation Discovery on `know` & `social`:** Combining Softmax `DynAct5` (`sum(w_p) = 1.0`) *and* `(1 - p_bridge) w2 → s0` (`p_bridge = 52–53%` at `L2–L5`) double-attenuated `w2 → s0` (`||ffn_s0||[L5] = 0.46`, `L1` spiked to `18.24`), turning `s0` into a pure copy pipe that starved weight-generated text (`know EM = 0.8%`, `Template CE = 0.526`, `Entity 1st-Char = 66.2%`, garbled autoregressive `know`/`social`). This directly motivates **`v3.10`**: a learned per-loop `harv_s0_gate[L]` (`+6` params, `58,830` total).

### NeuroAttn v3.10 (`600d506`, `58,830`p, `+6` Params): Learned Per-Loop `harv_s0_gate[L]` — Best Overall 60k Champion
Replaced hardcoded `w2 → s0` scaling with $w_{s_0}(l) = 1 - \sigma(g_l)\cdot p_{\text{bridge}}$ (neutral `0.0` init; exact FD gradcheck `cos = +0.99988, ratio = 0.971`):
- **Autonomous U-Shape Discovery:** From uniform `0.50` init, the network self-organized $\alpha(L_0 \dots L_5) = [0.533,\; 0.270,\; 0.193,\; 0.236,\; \mathbf{0.073},\; \mathbf{0.599}]$ — protecting `s0` at `L0` and `L5` (`0/39 = 0.0%` `L5_FFN_OVERWRITE` on `memory`) while opening `L4` wide (`92.7%` full `w2 → s0`) for factual writes!
- **Best All-Around 60k Benchmark (`checkpoint_chat_neuroattn_v310_60k.npz`, `26.97 ms/step`):** `ce_ema = 0.163 (slow = 0.167)`, **`memory = 99.1% / 90.0% EM`** (`CE = 0.0849`; peaked **`93.3%`** @ 40k!), **`logic = 98.0% / 75.9% EM`** (all-time record **`CE = 0.0848`**!), **`string = 98.1% / 75.8% EM`** (peaked **`80.0%`** @ 40k!), **`Template CE = 0.3360`** (all-time lowest!), `know = 88.4% / 6.9% EM` (cured `v3.9`'s autoregressive collapse: exact `"The capital of Japan is Tokyo."`, `"Germany → Berlin"`, `"Egypt → Cairo"`), `L5 64D = 49.25/64`.

### NeuroAttn v3.11 (`f1d7e6d`, `58,862`p, `+32` Params): Shared Per-Token `mhc_read_w[D]` — Domain-Conditional Readout Confirmed, Early-Loop Sharing Conflict Exposed
Added a shared per-token readout slope $r_t^{(l)} = \sigma(\text{mhc\_read}[l] + \text{mhc\_read\_w}\cdot x_{\text{norm}}[t])$ (`0.0` init; exact FD gradcheck `mhc_read_w`: `cos = +1.00000, ratio = 0.998`; `mhc_read`: `cos = +1.00000, ratio = 0.997`; `norm2`: `cos = +0.99924, ratio = 1.012`), paired with Panel `[7b]` in `tools/grid_telemetry.py`:
- **Domain-Conditional `L5` Readout Confirmed (`||mhc_read_w||_2 = 2.819`, `rms = 0.498`):** The network autonomously routed algorithmic copy tokens to `s0` (**`memory`: `0.908±0.088`**, **`string`: `0.890±0.111`** — **new all-time record `77.5%` EM (`93/120`)!**, **`logic`: `0.869±0.104`** — `75.3%` EM) while giving `2.4–3.1×` more `s1` Data Bus share to weight-generated domains (**`know`: `0.785±0.172` (`21.5%` `s1`)**, **`math`: `0.784±0.224`**, **`social`: `0.719±0.194` (`28.1%` `s1`)**). Consequently, `L4 → L5` `know` net flips **quadrupled** vs `v3.10` (`+30 → +120`, `+249/-129`)!
- **Shared-Weight Early-Loop Saturation Discovery:** Because `mhc_read_w[D]` was shared across all 6 loops (`L0..L5`), optimizing it for `L3..L5` drove `L0..L2` into `s1` saturation (`read_s0[L0..L2] = [0.005, 0.025, 0.029]`, `97–99.5%` `s1`!), spiking `cos(s0, s1)` to `+0.85/+0.87` at `L1/L2`, collapsing `L0` 64D rank to `43.55/64`, and forcing `harv_alpha[L4]` back up from `0.073` to `0.445` (`Template CE = 0.5163`, `know EM = 0.0%`). **Takeaway:** Input-dependent Harvard readout works at `L5` (`+4×` `L4→L5` flips, `77.5%` `string` EM), and must be **scoped to `L5` only** (or per-loop) so `L0–L2` retain balanced bus separation.






