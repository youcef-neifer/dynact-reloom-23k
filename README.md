# DynActReLOOM (23.3k Params / 93 KB)

> **A pure neural, character-level 23,280-parameter recurrent language model in C++26 AVX2/FMA + OpenMP that beats a same-size Vanilla Llama Transformer by ~2× lower loss and +50–85% OOD exact match.**

📄 **Technical Report:** Read [**TECHNICAL_REPORT.md**](TECHNICAL_REPORT.md) for the mathematical formulation, audited parameter budget, iso-parameter benchmark, verified references, and 2026 RLVR analysis.  
📓 **Engineering Chronicle:** Read [**ENGINEERING_LOG.md**](ENGINEERING_LOG.md) for the complete chronological journey from first prototype to final 93 KB model (every ablation, bug, and insight).  
🛠️ **Usage & Exact Commands Guide:** Read [**USAGE.md**](USAGE.md) for build steps, interactive chat, evaluation, all exact training/RLVR commands used, and full CLI reference.  
🤝 **Full AI Transparency Disclosure:** Directed by **Youcef Neifer** (research goals, hard constraints, architectural/diagnostic hypotheses, experimental decisions, and review). All code and documentation (`README.md`, `TECHNICAL_REPORT.md`, `ENGINEERING_LOG.md`, `USAGE.md`) were **written by Google Gemini (Neon Medium / Antigravity)**. See [**TECHNICAL_REPORT.md §8**](TECHNICAL_REPORT.md#8-detailed-contribution--authorship-statement-human-vs-ai) for the full in-depth breakdown of Human vs. AI contributions.

---

## Headline Results (386,388-Dialogue Zero-Leakage Benchmark)

All models are trained on the **exact same 386,388-dialogue dataset** ($V = 87$ strict character-level, zero hash tables, zero RAG, strictly disjoint 780 OOD eval dialogues):

| Model | Params | Steps | Train CE | `memory` OOD | `logic` OOD | `string` OOD | `know` OOD (char / EM) | `social` OOD (char / EM) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Vanilla Llama Transformer** (`2L, D=32, RoPE, SwiGLU, AdamW`) | `23,424` | 50k | `0.729` | `0.0%` | `2.9%` | `0.8%` | `55.4% / 0.0%` | `77.0% / 0.0%` |
| **DynActReLOOM (`main`)** *(ours)* | **`23,280`** | 50k | **`0.381`** | **`85.0%`** | `51.2%` | `56.7%` | `65.1% / 0.8%` | `77.1% / 0.0%` |
| **DynActReLOOM (`main`)** *(ours)* | **`23,280`** | 150k | **`0.340`** | `83.3%` | `65.9%` | `60.0%` | `68.6% / 0.0%` | `77.2% / 0.0%` |
| **DynActReLOOM + 2026 RLVR** *(Dr.GRPO + DAPO + Rubric + Token-Diff)* | **`23,280`** | +10k | **`0.239`** | **`85.0%`** | `69.4%` | `60.8%` | `67.5% / 0.0%` | `78.2% / 0.0%` |
| **NeuroAttn v3 (`exp/neuroattn-v3`)** *(Tri-Role + Delta-Rule STM)* | `58,728` | 100k | **`0.134`** | `73.3%` | **`77.1%`** | `75.8%` | **`92.6%`** `/ 10.8%` | `90.2% / 2.5%` |
| **NeuroAttn v3.1** *(Full-Rank 16D + `8×16` STM)* | `58,824` | 100k | `0.144` | `70.8%` | `67.1%` | `74.2%` | `91.8% /` **`18.5%`** | `91.8% / 0.0%` |
| **NeuroAttn v3.5** *(Harvard Split-Bus + Cross-Bus Mult. Mod.)* | `58,824` | 60k | `0.166` | **`88.3%`** | `71.8%` | `71.7%` | `89.1% / 8.5%` | `91.4% / 0.0%` |
| **NeuroAttn v3.6** *(Harvard Split-Bus + Soft Bus Voltage Reg.)* | `58,824` | 60k | `0.166` | `79.2%` | `70.0%` | `75.0%` | **`90.3%`** `/ 10.0%` | `91.6% /` **`5.0%`** |
| **NeuroAttn v3.6b** *(Full `w2→s0` + `pb·w2→s1` + Voltage Reg.)* | `58,824` | 60k | `0.175` | `67.5%` | `60.6%` | `70.8%` | `88.7% /` **`16.2%`** | `90.5% / 2.5%` |
| **NeuroAttn v3.7** *(Decoupled Tri-Role + Softmax `DynAct5`)* | `58,824` | 60k | `0.181` | `75.0%` | `64.1%` | `70.8%` | `87.9% / 13.8%` *(**82.3%** 1st-ch)* | `88.9% / 0.0%` |
| **NeuroAttn v3.10** *(+ Learned `harv_s0_gate[L]`, `+6`p)* | `58,830` | 60k | `0.167` | **`90.0%`** *(93.3% pk)* | **`75.9%`** | `75.8%` *(80.0% pk)* | `88.4% / 6.9%` *(**0.336** tmpl)* | `90.2% / 0.0%` |
| **NeuroAttn v3.11** *(+ Shared `mhc_read_w[D]`, `+32`p)* | `58,862` | 60k | `0.170` | `84.2%` | `75.3%` | **`77.5%`** | `87.6% / 0.0%` *(L0-L2 s1-sat.)* | `86.9% / 0.0%` |

### Architecture Overview

![DynActReLOOM Recurrent Architecture](assets/architecture.svg)

### Key Innovations
- **2-Block Alternating Recurrent Attention (`L=6, H=2, DH=16`):** Separates local/previous-token mixing (Block 0) from global induction/copying (Block 1), unlocking true 2-layer induction heads.
- **Per-Head ResFormer $V^{(0)}$ Value Residuals + Dynamic Attention Kernels:** Spontaneously specializes Loop 5 into Head 0 = copy highway (`0.96`) and Head 1 = semantic mixer (`0.19`).
- **Tri-Role NeuroAttn (`FFN / Attn / Bridge`) + `8×16` Delta-Rule STM + `E=24` Top-3 `DynAct5` MoE (`exp/neuroattn-v3`):** Dissolves the FFN/Attention wall per neuron and per loop, paired with an L1-resident associative fast-weight state and 5-primitive per-neuron activations (`AdaptSH`, `SiLU`, `BiMul`, `Tanh`, `Gauss`).
- **Harvard Split-Bus (`mHC`, $n=2$) + Soft Bus Voltage Regulation (`0` extra params):** Breaks the `D=32` superposition ceiling (`51.20/64` @ L1, `48.85/64` @ L5) and flatlines recurrent bus voltage (`6.10 → 6.17` vs `4.67 → 24.56`), lifting `L4 → L5` `know` productivity **4.6×**.
- **Native C++26 AVX2/FMA + OpenMP Engine (`consteval`, `[[assume]]`, deducing-`this`, PGO+LTO)** + **OrthoGrok** (NorMuon Newton-Schulz + cosine-gated Local Grokfast) + **5-Substation Electrical-Grid Telemetry ([`tools/grid_telemetry.py`](tools/grid_telemetry.py))**.
- **2026 SOTA RLVR:** Dr. GRPO + DAPO Dynamic Sampling & Clip-Higher + Multi-Criteria Verifiable Rubric + Token-Diff Negative Masking.

---

## Quickstart

### 1. Build the C++26 Native Backend (Linux x86_64 with AVX2/FMA + `g++-14`)
```bash
g++-14 -std=c++26 -O3 -march=native -ffast-math -fopenmp -shared -fPIC backend.cpp -o _loom_backend.so
```
*(For PGO + LTO training speedups on `exp/neuroattn-v3`, see [USAGE.md §2](USAGE.md#2-build-the-c26-native-backends).)*

### 2. Run High-Signal Grid Telemetry (`exp/neuroattn-v3`)
```bash
python3 tools/grid_telemetry.py checkpoint_chat.npz
```

### 3. Reproduce Pretraining, 2026 RLVR, and Vanilla Llama Baseline
```bash
# Pretrain from scratch (chunked 20k-step runs to 60k, seed=42)
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 train.py --chatbot --steps=20000 --total=60000 --seed=42
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 train.py --chatbot --resume --steps=20000 --total=60000 --seed=42
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 train.py --chatbot --resume --steps=20000 --total=60000 --seed=42

# Run 2026 SOTA RLVR post-training (main 23.3k branch)
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 train.py --posttrain --chatbot \
  --from=checkpoint_chat_3kern_150k.npz --out=checkpoint_chat_rlvr2026.npz --steps=10000 --eval-every=2500

# Reproduce the 23,424-param Vanilla Llama Transformer baseline (~4.3 min)
g++-14 -std=c++26 -O3 -march=native -ffast-math -fopenmp -shared -fPIC \
  benchmarks/vanilla_baseline.cpp -o benchmarks/_vanilla_backend.so
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 benchmarks/run_vanilla_baseline.py
```

---

## Repository Structure

- [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) — Independent technical report covering both the `23,280`-param `main` baseline (§1–§8) and the `58,824`-param `exp/neuroattn-v3` Harvard Split-Bus & Electrical-Grid Telemetry series (§9)
- [ENGINEERING_LOG.md](ENGINEERING_LOG.md) — Complete chronological technical chronicle (Phases 1–18, every ablation, bug, and telemetry discovery)
- [USAGE.md](USAGE.md) — Build steps (including PGO+LTO), interactive chat, OOD evaluation, `tools/grid_telemetry.py`, exact training/RLVR commands, and full CLI reference
- [backend.cpp](backend.cpp) — C++26 AVX2/FMA + OpenMP engine (modular Harvard/mHC inline helpers, `loom_probe_sample`, `loom_grid_probe`, KV-cache generation, OrthoGrok, RLVR rollouts)
- [tools/grid_telemetry.py](tools/grid_telemetry.py) — Permanent 5-panel high-signal grid telemetry suite (EMA CE/EM, Entity 1st-Char breakdown, 64D rank, Power Flow, Logit-Lens Flip Matrix)
- [model.py](model.py) — Thin Python `ctypes` wrapper & self-contained `.npz` checkpointing
- [train.py](train.py) — Pretraining (WSD + smooth continuation) & 2026 SOTA RLVR (`Dr.GRPO + DAPO + Rubric + Token-Diff`)
- [dataset.py](dataset.py) — Vectorized 386,388-dialogue zero-leakage conversational dataset generator
- [tokenizer.py](tokenizer.py) — Strict $V = 87$ character-level tokenizer
- [benchmarks/](benchmarks/) — Fair 23,424-param Vanilla Llama Transformer baseline (`vanilla_baseline.cpp` + `run_vanilla_baseline.py`)

