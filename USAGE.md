# Usage & Reproducibility Guide — DynActReLOOM (`23,280` Params)

> *Transparency Note: This guide and the repository documentation/code were written by **Google Gemini (Neon Medium / Antigravity)** under the direction of **Youcef Neifer**.*

This guide documents **how to build, run, chat with, evaluate, and reproduce** every training and post-training stage reported in [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) and [ENGINEERING_LOG.md](ENGINEERING_LOG.md), along with all exact CLI commands and flags used.

---

## 1. Prerequisites & Environment Setup

- **OS / CPU:** Linux x86_64 with **AVX2 + FMA** (4+ CPU cores recommended).
- **Compiler:** `g++-14` (C++26 + OpenMP).
- **Python:** Python 3.10+ with `numpy` (zero PyTorch/JAX/GPU dependencies).

```bash
git clone https://github.com/youcef-neifer/dynact-reloom-23k.git
cd dynact-reloom-23k

python3 -m venv .venv
source .venv/bin/activate
pip install numpy
```

---

## 2. Build the C++26 Native Backends

### Core DynActReLOOM Engine (`_loom_backend.so`)
```bash
g++-14 -std=c++26 -O3 -march=native -ffast-math -fopenmp -shared -fPIC \
  backend.cpp -o _loom_backend.so
```

### Iso-Parameter Vanilla Llama Baseline (`benchmarks/_vanilla_backend.so`)
*(Only needed if you want to reproduce the `23,424`-param Vanilla Llama baseline in Section 5.1 of [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md).)*
```bash
g++-14 -std=c++26 -O3 -march=native -ffast-math -fopenmp -shared -fPIC \
  benchmarks/vanilla_baseline.cpp -o benchmarks/_vanilla_backend.so
```

---

## 3. Chat & Inference with the Included 93 KB Checkpoints

Two self-contained checkpoints are included directly in the repository:
- **`checkpoint_chat_rlvr2026.npz`** — Best overall **2026 RLVR champion** (`memory 85.0%`, `logic 69.4%`, `even_odd 100.0%`, `string 60.8%`, `social 78.2%`).
- **`checkpoint_chat_3kern_150k.npz`** — **150k pretrained base** (`ce_ema = 0.340`, `know 68.6%`).

### Prompt Format
The model is strictly character-level ($V = 87$, max sequence length `128`) and expects the dialogue format:
- **Single-turn:** `U: <question>\nA: `
- **Multi-turn memory:** `U: <statement>\nA: <ack>\nU: <question>\nA: `

### Quick Batch Demo
```bash
python3 -c "
from model import LoomEngine
from tokenizer import encode, decode, EOS_ID

eng = LoomEngine()
eng.load_checkpoint('checkpoint_chat_rlvr2026.npz')

prompts = [
    'U: Call me Sora.\nA: Got it, Sora!\nU: Who am I?\nA: ',
    'U: My favorite language is Rust.\nA: Rust is awesome!\nU: What is my favorite language?\nA: ',
    'U: Which number is smaller, 530 or 127?\nA: ',
    'U: Is 842 even or odd?\nA: ',
    'U: How many letters are in nebula?\nA: ',
    'U: Reverse the word pixel.\nA: ',
    'U: Hello! How are you today?\nA: ',
]
for p in prompts:
    out = eng.generate(encode(p, add_bos=True), max_new_tokens=80, eos_id=EOS_ID, use_ema=True)
    print(p.replace('\n', ' | '), '->', decode(out))
"
```

### Interactive Terminal Chat Loop
```bash
python3 -c "
from model import LoomEngine
from tokenizer import encode, decode, EOS_ID

eng = LoomEngine()
eng.load_checkpoint('checkpoint_chat_rlvr2026.npz')
print('DynActReLOOM (23,280 params / 93 KB) — type \"quit\" to exit, \"reset\" to clear context.\n')

history = ''
while True:
    user = input('You: ').strip()
    if user.lower() in ('quit', 'exit'):
        break
    if user.lower() == 'reset':
        history = ''
        print('[Context cleared]')
        continue
    prompt = f'{history}U: {user}\nA: '
    # Keep within T=128 context window
    if len(prompt) > 96:
        prompt = f'U: {user}\nA: '
        history = ''
    out_ids = eng.generate(encode(prompt, add_bos=True), max_new_tokens=64, eos_id=EOS_ID, use_ema=True)
    reply = decode(out_ids).strip()
    print(f'Bot: {reply}\n')
    history = f'{prompt}{reply}\n'
"
```

---

## 4. Evaluate Any Checkpoint on the 780 OOD Zero-Leakage Benchmark

```bash
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 -c "
from model import LoomEngine
from dataset import build_chatbot_dataset
from train import evaluate_all

ds = build_chatbot_dataset(seed=42)
eng = LoomEngine(seed=42, threads=4)
step = eng.load_checkpoint('checkpoint_chat_rlvr2026.npz')
print(f'Evaluating checkpoint @ step {step:,} on {sum(v[0].shape[0] for v in ds.eval_splits.values())} OOD dialogues:')
for k, (c_acc, e_acc) in evaluate_all(eng, ds.eval_splits).items():
    print(f'  {k:16s} | char_acc={c_acc:5.1f}% | exact_match={e_acc:5.1f}%')
"
```

---

## 5. Exact Commands Used to Reproduce the Technical Report

> **CPU Performance Note:** Always prefix training commands with `OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread` to keep OpenMP worker threads pinned and hot on 4 cores (`~14.8 ms/step` for DynActReLOOM, `~5.1 ms/step` for Vanilla Llama).

### Stage 1 — Pretraining From Scratch (`0 → 50,000` steps, `ce_ema = 0.381`)
Trains on all `386,388` zero-leakage dialogues (`B = 16` stratified) and writes `checkpoint_chat.npz` (~12 min on 4 CPU cores):
```bash
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 train.py \
  --chatbot --steps=50000 --total=50000 --eval-every=25000
```
*(Optional: snapshot the 50k checkpoint via `cp checkpoint_chat.npz checkpoint_chat_3kern_50k.npz`.)*

### Stage 2 — Smooth Low-LR Continuation (`50,000 → 150,000` steps, `ce_ema = 0.340`)
Resumes `checkpoint_chat.npz` smoothly without LR-restart shock using `--lr-cap=0.10 --lr-min=0.015`. We ran this in 25k-step resumable chunks (~6 min per 25k chunk):
```bash
# 50k -> 75k
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 train.py \
  --chatbot --resume --steps=25000 --total=150000 --eval-every=25000 --lr-cap=0.10 --lr-min=0.015

# 75k -> 100k
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 train.py \
  --chatbot --resume --steps=25000 --total=150000 --eval-every=25000 --lr-cap=0.10 --lr-min=0.015

# 100k -> 125k
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 train.py \
  --chatbot --resume --steps=25000 --total=150000 --eval-every=25000 --lr-cap=0.10 --lr-min=0.015

# 125k -> 150k
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 train.py \
  --chatbot --resume --steps=25000 --total=150000 --eval-every=25000 --lr-cap=0.10 --lr-min=0.015

cp checkpoint_chat.npz checkpoint_chat_3kern_150k.npz
```
*(Or run all 100k continuation steps in a single command by setting `--steps=100000`.)*

### Stage 3 — 2026 SOTA RLVR Post-Training (`Dr.GRPO + DAPO + Rubric + Token-Diff`)

#### `+10k` Steps — Best Overall Champion (`checkpoint_chat_rlvr2026.npz`, ~3.8 min)
```bash
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 train.py \
  --posttrain --chatbot \
  --from=checkpoint_chat_3kern_150k.npz \
  --out=checkpoint_chat_rlvr2026.npz \
  --steps=10000 --eval-every=2500
```

#### `+35k` Steps — String-Peak Pareto Point (`+25k` continuation, ~9.5 min)
```bash
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 train.py \
  --posttrain --chatbot \
  --from=checkpoint_chat_rlvr2026.npz \
  --out=checkpoint_chat_rlvr2026_35k.npz \
  --steps=25000 --eval-every=5000
```

### Stage 4 — Iso-Parameter Vanilla Llama Baseline (`23,424` params, `50,000` steps, ~4.3 min)
```bash
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 benchmarks/run_vanilla_baseline.py
```

---

## 6. Complete CLI Reference (`train.py`)

### Pretraining Mode (`python3 train.py --chatbot ...`)
| Flag | Default | Description |
|---|---|---|
| `--chatbot` | `False` | Use the `386,388`-dialogue zero-leakage conversational dataset (`checkpoint_chat.npz`). |
| `--resume` | `False` | Resume weights, EMA, and OrthoGrok optimizer state from `checkpoint_chat.npz`. |
| `--steps=N` | `20000` | Number of steps to run in this invocation (chunk size). |
| `--total=N` | `20000` | Total target step count for the WSD learning-rate schedule. |
| `--eval-every=N` | `5000` | Run full 780-dialogue OOD EMA evaluation every `N` steps. |
| `--lr-cap=F` | `1.05` | Upper cap on the LR schedule multiplier (when `< 1.0` with `--resume`, performs a smooth 10% re-warmup `0.04 → lr_cap` followed by slow cosine decay to `--lr-min`; `0.20` is the verified continuation sweet spot). |
| `--lr-min=F` | `0.04` | Floor of the cosine decay multiplier (use `0.015` for `85k` or `0.012` for `160k` continuation). |
| `--cont-start=N` | `0` | Starting step of a continuation segment (sets the anchor for the 10% smooth re-warmup window). |
| `--seed=N` | `42` | Random seed for weight initialization and batch sampling (verified 3-for-3 across seeds `42`, `123`, `777`). |
| `--warmup=N` | `0` | Override warmup length in steps (`0` = default 5% of `--total`). |
| `--auto-peak=F` | `0.0` | Optional non-hardcoded loss-variation-triggered LR peak (when `> 0`, triggers a 1,500-step smooth ramp to `F` once `lr_s ≤ 0.12` and relative `ce_slow` variation `< 1.5%` for two consecutive 1k checks). |

### RLVR Post-Training Mode (`python3 train.py --posttrain --chatbot ...`)
| Flag | Default | Description |
|---|---|---|
| `--posttrain --chatbot` | — | Launches 2026 SOTA RLVR (`Dr.GRPO + DAPO + Rubric + Token-Diff Masking`). |
| `--from=PATH` | `checkpoint_chat_3kern_150k.npz` | Starting pretrained checkpoint (also snapshotted as KL reference policy). |
| `--out=PATH` | `checkpoint_chat_rlvr2026.npz` | Output path for the post-trained checkpoint. |
| `--steps=N` | `10000` | Total RLVR optimization steps. |
| `--eval-every=N` | `2500` | Evaluate on all 780 OOD dialogues every `N` steps. |
| `--temp=F` | `0.72` | Sampling temperature for `G=4` on-policy rollouts. |
| `--beta-kl=F` | `0.003` | KL regularization weight against the frozen reference snapshot. |

---

## 7. Inspecting Checkpoint Metadata

Every `.npz` checkpoint embeds its step count, architecture config, vocabulary, and last OOD evaluation metrics:
```bash
python3 -c "
import json, numpy as np
for fn in ['checkpoint_chat_3kern_150k.npz', 'checkpoint_chat_rlvr2026.npz']:
    d = np.load(fn, allow_pickle=True)
    print(f'=== {fn} (step={int(d[\"step\"]):,}, params={d[\"params\"].size:,}) ===')
    print('Config :', json.loads(str(d['config_json'])))
    print('Metrics:', json.loads(str(d['metrics_json'])))
"
```

---

## 8. `exp/neuroattn-v3` Branch: PGO+LTO Build, Chunked 60k Runs & High-Signal Grid Telemetry

### Profile-Guided Optimization (PGO + LTO) Build
For fastest CPU training on `exp/neuroattn-v3` (`~20–23 ms/step` at `58,824` params):
```bash
# 1. Instrumented build
g++-14 -std=c++26 -O3 -march=native -ffast-math -fopenmp -flto=auto \
  -fprofile-generate=/tmp/loom_pgo -shared -fPIC backend.cpp -o _loom_backend.so

# 2. Collect representative profile (~200 training steps)
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 train.py --chatbot --steps=200 --total=200 --eval-every=999999

# 3. Profile-guided final build
g++-14 -std=c++26 -O3 -march=native -ffast-math -fopenmp -flto=auto \
  -fprofile-use=/tmp/loom_pgo -fprofile-correction -shared -fPIC backend.cpp -o _loom_backend.so
```

### Standard 60k Benchmark (Chunked in 3 × 20k Runs, `seed=42`)
```bash
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 -u train.py --chatbot --steps=20000 --total=60000 --seed=42
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 -u train.py --chatbot --resume --steps=20000 --total=60000 --seed=42
OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread python3 -u train.py --chatbot --resume --steps=20000 --total=60000 --seed=42
```

### Unified High-Signal Grid Telemetry ([`tools/grid_telemetry.py`](tools/grid_telemetry.py))
Run the permanent 6-panel diagnostic suite on any `v3.3+` checkpoint (add `--knockout` for the 16-pathway zero-shot neuron decision knockout):
```bash
python3 tools/grid_telemetry.py checkpoint_chat.npz
python3 tools/grid_telemetry.py checkpoint_chat.npz --knockout
```
This outputs six verified high-signal panels:
1. **Exact EMA Benchmark:** Exact cross-entropy (`CE`), char accuracy, and exact match (`EM`) on all 6 OOD splits.
2. **64D `[s0 || s1]` Harvard Address Space & Tri-Role/STM:** Effective SVD rank (`s0`, `s1`, `[s0||s1]`), $\cos(s_0, s_1)$, Tri-Role shares (`p_ffn`, `p_attn`, `p_bridge`), and Delta-Rule STM norms per loop.
3. **Logit-Lens `L3 → L4 → L5` Flip Matrix & Surgical Entity 1st-Char:** Exact `+fixed / -broken` transitions plus Template (`2,761`) vs. Entity Body (`3,300`) vs. Entity 1st-Char (`130`, true associative recall) CE, accuracy, and median $p_{\text{gold}}$.
4. **Power Flow (Substation 2):** Per-loop L2 norms `||h_in||`, `||attn_d||`, `||ffn_s0||`, `||ffn_s1||`, `||s0_out||`, `||s1_out||`.
5. **Substation 3 — MoE Routing Anatomy:** Marginal $H(E)$, Per-Sequence $H_{\text{seq}}(E)$, Pairwise Co-Occurrence $H(E_2 \mid E_1)$, exact Entity 1st-Char conditional routing $H(E \mid \text{ent1})$, and Router Key SVD rank / cosine geometry.
6. **Neuron Decision Weight Health (+ `--knockout`):** RMS, max`|w|`, and near-zero % across all 18,398 neuron-selection parameters, plus optional 16-pathway zero-shot `ΔCE` knockout.

