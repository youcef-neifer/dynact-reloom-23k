# DynActReLOOM (23.3k Params / 93 KB)

> **A pure neural, character-level 23,280-parameter recurrent language model in C++26 AVX2/FMA + OpenMP that beats a same-size Vanilla Llama Transformer by ~2× lower loss and +50–85% OOD exact match.**

📄 **Technical Report:** Read [**TECHNICAL_REPORT.md**](TECHNICAL_REPORT.md) for the mathematical formulation, audited parameter budget, iso-parameter benchmark, verified references, and 2026 RLVR analysis.  
📓 **Engineering Chronicle:** Read [**ENGINEERING_LOG.md**](ENGINEERING_LOG.md) for the complete chronological journey from first prototype to final 93 KB model (every ablation, bug, and insight).  
🛠️ **Usage & Exact Commands Guide:** Read [**USAGE.md**](USAGE.md) for build steps, interactive chat, evaluation, all exact training/RLVR commands used, and full CLI reference.  
🤝 **Full AI Transparency Disclosure:** Directed by **Youcef Neifer** (research goals, hard constraints, architectural/diagnostic hypotheses, experimental decisions, and review). All code and documentation (`README.md`, `TECHNICAL_REPORT.md`, `ENGINEERING_LOG.md`, `USAGE.md`) were **written by Google Gemini (Neon Medium / Antigravity)**. See [**TECHNICAL_REPORT.md §8**](TECHNICAL_REPORT.md#8-detailed-contribution--authorship-statement-human-vs-ai) for the full in-depth breakdown of Human vs. AI contributions.

---

## Headline Results (386,388-Dialogue Zero-Leakage Benchmark)

All models are trained on the **exact same 386,388-dialogue dataset** ($V = 87$ strict character-level, zero hash tables, zero RAG, strictly disjoint 780 OOD eval dialogues):

| Model | Params | Steps | Train CE | `memory` OOD | `logic` OOD | `string` OOD | `know` OOD (char) | `social` OOD (char) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Vanilla Llama Transformer** (`2L, D=32, RoPE, SwiGLU, AdamW`) | `23,424` | 50k | `0.729` | `0.0%` | `2.9%` | `0.8%` | `55.4%` | `77.0%` |
| **DynActReLOOM** *(ours)* | **`23,280`** | 50k | **`0.381`** | **`85.0%`** | `51.2%` | `56.7%` | `65.1%` | `77.1%` |
| **DynActReLOOM** *(ours)* | **`23,280`** | 150k | **`0.340`** | `83.3%` | `65.9%` | `60.0%` | **`68.6%`** | `77.2%` |
| **DynActReLOOM + 2026 RLVR** *(Dr.GRPO + DAPO + Rubric + Token-Diff)* | **`23,280`** | +10k | **`0.239`** | **`85.0%`** (`86.7%` single) | **`69.4%`** (`100%` even/odd, `64%` compare, `51.4%` 3-hop) | **`60.8%`** (`64.2%` @ 35k) | `67.5%` | **`78.2%`** |

### Architecture Overview

![DynActReLOOM Recurrent Architecture](assets/architecture.svg)

### Key Innovations
- **2-Block Alternating Recurrent Attention (`L=6, H=2, DH=16`):** Separates local/previous-token mixing (Block 0) from global induction/copying (Block 1), unlocking true 2-layer induction heads at 23k params.
- **3-Kernel Dynamic Attention:** Per-loop & per-input router over **Softmax**, **SparseReLU**, and shift-invariant **Max-Centered SparseReLU** with bounded Softmax bias ($\le 0.85$).
- **Per-Head ResFormer $V^{(0)}$ Value Residuals:** Spontaneously specializes Loop 5 into Head 0 = copy highway (`0.96`) and Head 1 = semantic mixer (`0.19`).
- **mHC ($n=2$) + Self-Routed 8-Expert MoE + Per-Neuron Adaptive SparseHarmonic (`DynAct3`) + `MTP-2`.**
- **Native C++26 AVX2/FMA + OpenMP Engine (`14.8 ms/step` on 4 CPU cores)** + **OrthoGrok** (24-slice NorMuon Newton-Schulz + cosine-gated Local Grokfast).
- **2026 SOTA RLVR:** Dr. GRPO + DAPO Dynamic Sampling & Clip-Higher + Multi-Criteria Verifiable Rubric + Token-Diff Negative Masking.

---

## Quickstart

### 1. Build the C++26 Native Backend (Linux x86_64 with AVX2/FMA + `g++-14`)
```bash
g++-14 -std=c++26 -O3 -march=native -ffast-math -fopenmp -shared -fPIC backend.cpp -o _loom_backend.so
```

### 2. Chat with the Included 93 KB Pretrained Champion (`checkpoint_chat_rlvr2026.npz`)
```bash
python3 -c "
from model import LoomEngine
from tokenizer import encode, decode, EOS_ID

eng = LoomEngine()
eng.load_checkpoint('checkpoint_chat_rlvr2026.npz')
for p in [
    'U: Call me Sora.\nA: Got it, Sora!\nU: Who am I?\nA: ',
    'U: Which number is smaller, 530 or 127?\nA: ',
    'U: How many letters are in nebula?\nA: ',
    'U: Reverse the word pixel.\nA: ',
]:
    out = eng.generate(encode(p, add_bos=True), max_new_tokens=64, eos_id=EOS_ID, use_ema=True)
    print(p.replace('\n', ' | '), '->', decode(out))
"
```

### 3. Reproduce Pretraining, 2026 RLVR, and Vanilla Llama Baseline
```bash
# Pretrain from scratch (50k steps, ~12 min on 4 CPU cores)
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 train.py --chatbot --steps=50000 --total=50000 --eval-every=25000

# Run 2026 SOTA RLVR post-training (+10k steps, ~3.8 min)
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 train.py --posttrain --chatbot \
  --from=checkpoint_chat_3kern_150k.npz --out=checkpoint_chat_rlvr2026.npz --steps=10000 --eval-every=2500

# Reproduce the 23,424-param Vanilla Llama Transformer baseline (~4.3 min)
g++-14 -std=c++26 -O3 -march=native -ffast-math -fopenmp -shared -fPIC \
  benchmarks/vanilla_baseline.cpp -o benchmarks/_vanilla_backend.so
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 benchmarks/run_vanilla_baseline.py
```

---

## Repository Structure

- [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) — Independent technical report with equations, ablations, basin dynamics, verified references, and 2026 RLVR analysis
- [ENGINEERING_LOG.md](ENGINEERING_LOG.md) — Detailed chronological technical chronicle from first prototype to final 93 KB champion
- [USAGE.md](USAGE.md) — Step-by-step usage guide, interactive chat, OOD evaluation, exact training/RLVR commands used, and full CLI reference
- [backend.cpp](backend.cpp) — C++26 AVX2/FMA + OpenMP engine (forward/backward, KV-cache generation, OrthoGrok, RLVR rollouts)
- [model.py](model.py) — Thin Python `ctypes` wrapper & self-contained `.npz` checkpointing
- [train.py](train.py) — Pretraining (WSD + smooth continuation) & 2026 SOTA RLVR (`Dr.GRPO + DAPO + Rubric + Token-Diff`)
- [dataset.py](dataset.py) — Vectorized 386,388-dialogue zero-leakage conversational dataset generator
- [tokenizer.py](tokenizer.py) — Strict $V = 87$ character-level tokenizer
- [benchmarks/](benchmarks/) — Fair 23,424-param Vanilla Llama Transformer baseline (`vanilla_baseline.cpp` + `run_vanilla_baseline.py`)
- `checkpoint_chat_3kern_150k.npz` — 150k pretrained base (`ce = 0.340`)
- `checkpoint_chat_rlvr2026.npz` — Best overall 2026 RLVR champion (`memory 85.0%`, `logic 69.4%`, `even_odd 100%`, `string 60.8%`)
