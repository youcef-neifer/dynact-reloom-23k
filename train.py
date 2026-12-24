"""
50,000-Step Trainer & Deep Telemetry for C++26 Native Self-Routing DynActReLOOM (~21.5k params)
on 10,000 multi-word facts (1-to-9 words) + multiplication, division, trig (sin/cos/tan),
2-digit addition, and mixed-case reversal.
"""

import math
import sys
import time
import numpy as np

from tokenizer import VOCAB_SIZE, EOS_ID, encode, decode
from dataset import build_dataset, build_chatbot_dataset
from model import LoomEngine


def evaluate_all(engine: LoomEngine, eval_splits):
    metrics = {}
    for tname, (x, y, m, _) in eval_splits.items():
        res = engine.eval_batch(x, y, m, collect_diag=False)
        c_acc = res.ok_chars / max(1.0, res.tot_chars) * 100.0
        e_acc = res.ok_ex / max(1.0, res.tot_ex) * 100.0
        metrics[tname] = (c_acc, e_acc)
    return metrics


def deep_inspect(engine: LoomEngine, eval_splits):
    print("\n================ DEEP TELEMETRY (C++26) ================", flush=True)
    n_t = len(eval_splits)
    loop_e_t = np.zeros((n_t, 6, 5), dtype=np.float64)
    loop_es_t = np.zeros((n_t, 6, 5), dtype=np.float64)
    loop_kw_t = np.zeros((n_t, 6, 3), dtype=np.float64)
    loop_kws_t = np.zeros((n_t, 6, 3), dtype=np.float64)
    loop_ent_t = np.zeros((n_t, 6), dtype=np.float64)
    loop_ents_t = np.zeros((n_t, 6), dtype=np.float64)
    exp_u = np.zeros(24, dtype=np.float64)

    for ti, (tname, (x, y, m, _)) in enumerate(eval_splits.items()):
        # Subsample up to 200 for fast diagnostic readout
        res = engine.eval_batch(x[:200], y[:200], m[:200], collect_diag=True)
        for l in range(6):
            loop_ent_t[ti, l] = res.loop_ent[l]
            loop_ents_t[ti, l] = res.loop_ent_std[l]
            for p in range(5):
                loop_e_t[ti, l, p] = res.loop_energy[l][p]
                loop_es_t[ti, l, p] = res.loop_energy_std[l][p]
            for k in range(3):
                loop_kw_t[ti, l, k] = res.loop_kw[l][k]
                loop_kws_t[ti, l, k] = res.loop_kw_std[l][k]
        for e in range(24):
            exp_u[e] += res.exp_usage[e]

        print(
            f"  {tname:15s} | k_t={res.k_mean:.2f}(0%:{res.zero_exp_pct:4.1f}) | L_t={res.depth_mean:.2f}/6 "
            f"| ent={res.attn_ent:.2f}b(0%:{res.attn_zero_pct:4.1f} rho:{res.attn_rho:.2f}) | vG={res.val_gate_pct:4.1f}% "
            f"| SHdead={res.sh_dead_pct:4.1f}% | [SH:{res.task_energy[0]:4.1f}% SiLU:{res.task_energy[1]:4.1f}% Mul:{res.task_energy[2]:4.1f}% Th:{res.task_energy[3]:4.1f}% Gs:{res.task_energy[4]:4.1f}%]",
            flush=True,
        )

    # Pooled mean & total across-token std (law of total variance: mean(var_t) + var(mean_t))
    loop_e = loop_e_t.mean(axis=0)
    loop_e_std = np.sqrt((loop_es_t ** 2).mean(axis=0) + loop_e_t.var(axis=0))
    loop_kw = loop_kw_t.mean(axis=0)
    loop_kw_std = np.sqrt((loop_kws_t ** 2).mean(axis=0) + loop_kw_t.var(axis=0))
    loop_ent = loop_ent_t.mean(axis=0)
    loop_ent_std = np.sqrt((loop_ents_t ** 2).mean(axis=0) + loop_ent_t.var(axis=0))

    print("\n  --- Per-Loop DynAct5 Share (% mean±std) & Dynamic 3-Kernel Attn (mean±std) [Loop 0 -> Loop 5] ---", flush=True)
    for l in range(6):
        print(
            f"    L{l}: SH:{loop_e[l,0]:4.1f}±{loop_e_std[l,0]:4.1f} "
            f"SiLU:{loop_e[l,1]:4.1f}±{loop_e_std[l,1]:4.1f} "
            f"Mul:{loop_e[l,2]:4.1f}±{loop_e_std[l,2]:4.1f} "
            f"Th:{loop_e[l,3]:4.1f}±{loop_e_std[l,3]:4.1f} "
            f"Gs:{loop_e[l,4]:4.1f}±{loop_e_std[l,4]:4.1f}% | "
            f"SM:{loop_kw[l,0]:.2f}±{loop_kw_std[l,0]:.2f} "
            f"Sp:{loop_kw[l,1]:.2f}±{loop_kw_std[l,1]:.2f} "
            f"MC:{loop_kw[l,2]:.2f}±{loop_kw_std[l,2]:.2f} | "
            f"ent:{loop_ent[l]:.2f}±{loop_ent_std[l]:.2f}b",
            flush=True,
        )

    exp_u /= len(eval_splits)
    print(
        "  --- Self-Routed Expert Utilization (% active) ---\n    "
        + " ".join(f"E{i}:{v:4.1f}%" for i, v in enumerate(exp_u)),
        flush=True,
    )

    cs = engine.custom_stats()
    print(
        f"  --- Per-Neuron SparseHarmonic Distribution (128 neurons) ---\n"
        f"    tau   : mean={cs['tau'][1]:.3f} [min={cs['tau'][0]:.2f}, max={cs['tau'][2]:.2f}]\n"
        f"    gamma : mean={cs['gamma'][1]:.3f} [min={cs['gamma'][0]:.2f}, max={cs['gamma'][2]:.2f}]\n"
        f"    omega : mean={cs['omega'][1]:.3f} [min={cs['omega'][0]:.2f}, max={cs['omega'][2]:.2f}]\n"
        f"    kappa : mean={cs['kappa'][1]:.3f} [min={cs['kappa'][0]:.2f}, max={cs['kappa'][2]:.2f}]\n"
        f"  --- Learned 3-Kernel Attention (per head) & Per-Head ResFormer V0 (L1..L5) ---\n"
        f"    dot_scale={cs['dot_scale']} | rbf_dist_scale={cs['dist_scale']} | quad_blend={cs['quad']}\n"
        f"    3-kernel [SM={cs['rho']} | SpReLU={cs['rho_sp']} | MaxCenterSp={cs['rho_mc']}] | mc_margin={cs['margin']}\n"
        f"    v_res_alpha(L1..L5 x H0..H1)={cs['v_res']}\n"
        f"    mHC(n=2) mix_alpha(L0..L5)={cs['mhc_mix']} | read_s0(L0..L5)={cs['mhc_read']}",
        flush=True,
    )

    print("\n  --- Live Autoregressive Generations (Char-by-Char) ---", flush=True)
    for tname, (_, _, _, text_pairs) in eval_splits.items():
        for prompt, gold in text_pairs[:3]:
            p_ids = encode(prompt, add_bos=True)
            pred_str = decode(engine.generate(p_ids, max_new_tokens=84, eos_id=EOS_ID))
            ok = "OK" if pred_str == gold else "XX"
            p_disp = prompt.replace("\n", " | ")
            print(f"    [{tname:15s}] {ok} | {p_disp} -> '{pred_str}' (gold: '{gold}')", flush=True)


def wsd_scale(step: int, total_steps: int, min_ratio: float = 0.03) -> float:
    """Warmup (5%) -> Stable (70%) -> Cosine Decay (25%) schedule."""
    w_end = max(1, int(0.05 * total_steps))
    s_end = max(w_end + 1, int(0.75 * total_steps))
    if step <= w_end:
        return min_ratio + (1.0 - min_ratio) * (step / w_end)
    if step <= s_end:
        return 1.0
    prog = (step - s_end) / max(1, total_steps - s_end)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def main():
    resume = "--resume" in sys.argv
    chatbot_mode = "--chatbot" in sys.argv
    total_steps = 20000
    chunk_steps = 20000
    eval_every = 5000
    n_facts = 1000
    lr_cap = 1.05
    lr_min = 0.04
    cont_start_arg = -1
    seed = 42
    warmup_arg = -1
    auto_peak = 0.0
    curriculum = (not chatbot_mode) and ("--no-curriculum" not in sys.argv)
    for arg in sys.argv[1:]:
        if arg.startswith("--steps="):
            chunk_steps = int(arg.split("=")[1])
        elif arg.startswith("--total="):
            total_steps = int(arg.split("=")[1])
        elif arg.startswith("--eval-every="):
            eval_every = int(arg.split("=")[1])
        elif arg.startswith("--n-facts="):
            n_facts = int(arg.split("=")[1])
        elif arg.startswith("--lr-cap="):
            lr_cap = float(arg.split("=")[1])
        elif arg.startswith("--lr-min="):
            lr_min = float(arg.split("=")[1])
        elif arg.startswith("--cont-start="):
            cont_start_arg = int(arg.split("=")[1])
        elif arg.startswith("--seed="):
            seed = int(arg.split("=")[1])
        elif arg.startswith("--warmup="):
            warmup_arg = int(arg.split("=")[1])
        elif arg.startswith("--auto-peak="):
            auto_peak = float(arg.split("=")[1])

    ckpt_path = "checkpoint_chat.npz" if chatbot_mode else "checkpoint.npz"
    if chatbot_mode:
        data = build_chatbot_dataset(seed=42)
    else:
        data = build_dataset(seed=42, n_facts=n_facts)
    engine = LoomEngine(seed=seed, threads=4)

    if chatbot_mode:
        print(
            f"C++26 AVX2/OpenMP Self-Routing DynAct3-DynAttn-FiLM-ResFormer | params={engine.n_params:,} | vocab={VOCAB_SIZE}\n"
            f"CHATBOT MODE: {data.total_train:,} natural-English dialogues ({data.n_facts} knowledge topics + memory/math/logic/string/social) "
            f"| B=16 stratified | 100% OOD eval",
            flush=True,
        )
    else:
        print(
            f"C++26 AVX2/OpenMP Self-Routing DynAct3-DynAttn-FiLM-ResFormer | params={engine.n_params:,} | vocab={VOCAB_SIZE}\n"
            f"Dataset: {data.n_facts:,} multi-word facts (1-9w, curriculum={curriculum}) + stratified add/mul/div/trig/rev "
            f"| B=16 (6 facts + 2x5 reasoning) | EMA eval",
            flush=True,
        )

    start_step = 0
    if resume:
        start_step = engine.load_checkpoint(ckpt_path)
        print(f"Resumed cleanly from {ckpt_path} step {start_step:,}/{total_steps:,}", flush=True)

    end_step = min(start_step + chunk_steps, total_steps)
    if chatbot_mode:
        # Stratified B=16 across all 6 chatbot skills: 3 know + 3 mem + 3 math + 3 logic + 2 string + 2 social
        n_f_slot = 3
        r_keys = ["memory", "math", "logic", "string", "social"]
        r_slots = [3, 3, 3, 2, 2]
        batch_size = n_f_slot + sum(r_slots)  # 16
    else:
        # Stratified B=16: 6 facts + 2 add + 2 mul + 2 div + 2 trig + 2 rev -> ZERO missing tasks per step!
        n_f_slot = 6
        r_keys = ["add", "mul", "div", "trig", "rev"]
        r_slots = [2, 2, 2, 2, 2]
        batch_size = n_f_slot + sum(r_slots)  # 16

    fp = data.fact_pool
    rps = data.reason_pools
    T_max = max(fp.x.shape[1], max(b.x.shape[1] for b in rps.values()))
    bx = np.zeros((batch_size, T_max), dtype=np.int32)
    by = np.zeros((batch_size, T_max), dtype=np.int32)
    bm = np.zeros((batch_size, T_max), dtype=np.uint8)

    rng = np.random.default_rng(seed + start_step)
    lr_muon_max, lr_adam_max = 0.0045, 0.0020
    wd_circuit = 0.05

    t0 = time.time()
    metrics = {}
    ce_ema = None

    # Tapered-WSD + Bounded Dual-EMA SmartLR (smoothly adapts without premature collapse!)
    f_total = fp.x.shape[0]
    active_facts = min(96, f_total) if curriculum else f_total
    adapt_mult = 1.0
    ce_slow = None
    if resume:
        import json as _json
        _ck = np.load(ckpt_path, allow_pickle=False)
        if "metrics_json" in _ck:
            _m = _json.loads(str(_ck["metrics_json"]))
            active_facts = int(_m.get("_active_facts", active_facts))
            adapt_mult = float(_m.get("_adapt_mult", 1.0))
            ce_slow = _m.get("_ce_slow", None)
            print(f"Restored state: active_facts={active_facts}, adapt_mult={adapt_mult:.3f}", flush=True)

    hard_idx = np.arange(active_facts)
    easy_idx = np.arange(active_facts)
    m_rate = 0.0

    w_end = warmup_arg if warmup_arg > 0 else max(1, int(0.05 * total_steps))
    taper_end = int(0.65 * total_steps)
    smooth_cont = resume and (lr_cap < 1.0)
    cont_start = cont_start_arg if cont_start_arg >= 0 else start_step
    cont_span = max(1, total_steps - cont_start)
    cont_rw_end = cont_start + max(1, int(0.10 * cont_span))
    prev_ce_slow = ce_slow

    # Auto-Peak state (triggers once automatically when LR is low and ce_slow variation flattens)
    peak_active = False
    peak_used = False
    peak_start = 0
    peak_rw_end = 0
    peak_lr0 = 0.05
    flat_streak = 0
    prev_var_ce = ce_slow

    for step in range(start_step + 1, end_step + 1):
        if peak_active:
            if step <= peak_rw_end:
                rw_prog = (step - peak_start) / max(1, peak_rw_end - peak_start)
                base_lr = peak_lr0 + (auto_peak - peak_lr0) * 0.5 * (1.0 - math.cos(math.pi * rw_prog))
                lr_s = base_lr
            else:
                d_prog = (step - peak_rw_end) / max(1, total_steps - peak_rw_end)
                base_lr = lr_min + (auto_peak - lr_min) * 0.5 * (1.0 + math.cos(math.pi * d_prog))
                lr_s = max(lr_min, base_lr)
        elif smooth_cont:
            # Smooth continuous-pretraining schedule: gentle half-cosine re-warmup (0.04 -> lr_cap)
            # over first 10% of continuation, then slow cosine decay (lr_cap -> lr_min) over remaining 90%
            if step <= cont_rw_end:
                rw_prog = (step - cont_start) / max(1, cont_rw_end - cont_start)
                lr_start = max(lr_min, 0.04)
                base_lr = lr_start + (lr_cap - lr_start) * 0.5 * (1.0 - math.cos(math.pi * rw_prog))
                lr_s = base_lr
            else:
                d_prog = (step - cont_rw_end) / max(1, total_steps - cont_rw_end)
                base_lr = lr_min + (lr_cap - lr_min) * 0.5 * (1.0 + math.cos(math.pi * d_prog))
                lr_s = max(lr_min, base_lr * min(1.0, adapt_mult))
        elif step <= w_end:
            base_lr = 0.05 + 0.95 * (step / w_end)
            lr_s = base_lr
        else:
            if step <= taper_end:
                t_prog = (step - w_end) / max(1, taper_end - w_end)
                base_lr = 1.00 - 0.30 * t_prog  # 1.00 -> 0.70 gentle taper!
            else:
                c_prog = (step - taper_end) / max(1, total_steps - taper_end)
                base_lr = lr_min + (0.70 - lr_min) * 0.5 * (1.0 + math.cos(math.pi * c_prog))
            lr_s = max(lr_min, min(lr_cap, base_lr * adapt_mult))

        # Automatic loss-variation detector for --auto-peak (no hardcoded step!)
        if auto_peak > 0.0 and (not peak_used) and step % 1000 == 0 and ce_slow is not None:
            if prev_var_ce is not None and lr_s <= 0.12:
                rel_var = abs(prev_var_ce - ce_slow) / max(1e-4, prev_var_ce)
                if rel_var < 0.015:
                    flat_streak += 1
                else:
                    flat_streak = 0
                if flat_streak >= 2 and (total_steps - step) > 4000:
                    peak_active = True
                    peak_used = True
                    peak_start = step
                    peak_rw_end = step + 1500
                    peak_lr0 = lr_s
                    print(
                        f"  >>> [AUTO-PEAK TRIGGERED @ step {step:,}] ce_slow={ce_slow:.3f} (rel_var={rel_var:.4f}) "
                        f"| smooth ramp {peak_lr0:.3f} -> {auto_peak:.2f} (1,500 steps) -> decay to {lr_min:.3f}",
                        flush=True,
                    )
            prev_var_ce = ce_slow

        # Every 2,000 steps: bounded noise-free SmartLR adaptation using ce_slow trend
        if step > w_end and step % 2000 == 0 and ce_slow is not None:
            if prev_ce_slow is not None:
                rel_imp = (prev_ce_slow - ce_slow) / max(1e-4, prev_ce_slow)
                if rel_imp > 0.02:
                    adapt_mult = min(1.15, adapt_mult * 1.04)  # strong progress -> ride momentum
                elif rel_imp < 0.005:
                    adapt_mult = max(0.65, adapt_mult * 0.90)  # plateau/bounce -> cool gently to settle
            prev_ce_slow = ce_slow

        # Optional continual curriculum only when enabled (skipped cleanly under --no-curriculum)
        if curriculum and step > w_end and (step % 500 == 0 or step == start_step + 1):
            ok_f = engine.eval_exact_mask(
                fp.x[:active_facts], fp.y[:active_facts], fp.mask[:active_facts], use_ema=True
            )
            m_rate = float(ok_f.mean())
            hard_idx = np.flatnonzero(ok_f == 0)
            easy_idx = np.flatnonzero(ok_f == 1)
            if len(hard_idx) == 0:
                hard_idx = np.arange(active_facts)
            if len(easy_idx) == 0:
                easy_idx = np.arange(active_facts)
            if step % 500 == 0 and active_facts < f_total:
                continual_end = int(0.50 * total_steps)
                c_frac = min(1.0, max(0.0, (step - w_end) / max(1.0, continual_end - w_end)))
                f_floor = int(round(min(96, f_total) + (f_total - min(96, f_total)) * c_frac))
                if m_rate >= 0.85:
                    active_facts = min(f_total, max(f_floor, active_facts + max(32, f_total // 16)))
                elif m_rate >= 0.72:
                    active_facts = min(f_total, max(f_floor, active_facts + max(20, f_total // 25)))
                elif f_floor > active_facts:
                    active_facts = min(f_total, f_floor)

        lr_m = lr_muon_max * lr_s
        lr_a = lr_adam_max * lr_s

        bx.fill(0); by.fill(0); bm.fill(0)
        if curriculum and step > w_end:
            f_idx = np.concatenate([
                hard_idx[rng.integers(0, len(hard_idx), size=3)],
                easy_idx[rng.integers(0, len(easy_idx), size=3)],
            ])
        else:
            # Pure uniform sampling across all 1,000 facts (zero hard-mining siphon!)
            f_idx = rng.integers(0, active_facts, size=n_f_slot)
        Tf = fp.x.shape[1]
        bx[:n_f_slot, :Tf] = fp.x[f_idx]
        by[:n_f_slot, :Tf] = fp.y[f_idx]
        bm[:n_f_slot, :Tf] = fp.mask[f_idx]

        # Reasoning / chatbot skills: 100% direct uniform stratified sampling
        pos = n_f_slot
        for rk, n_sl in zip(r_keys, r_slots):
            rb = rps[rk]
            Tr = rb.x.shape[1]
            r_idx = rng.integers(0, rb.x.shape[0], size=n_sl)
            bx[pos : pos + n_sl, :Tr] = rb.x[r_idx]
            by[pos : pos + n_sl, :Tr] = rb.y[r_idx]
            bm[pos : pos + n_sl, :Tr] = rb.mask[r_idx]
            pos += n_sl

        ce, k_t, L_t, rho = engine.train_step(bx, by, bm, lr_m, lr_a, wd_circuit=wd_circuit)
        ce_ema = ce if ce_ema is None else (0.98 * ce_ema + 0.02 * ce)
        ce_slow = ce if ce_slow is None else (0.999 * ce_slow + 0.001 * ce)

        if step % 2500 == 0 or step == end_step or (step == start_step + 500):
            done = step - start_step
            dt = time.time() - t0
            ms = dt / done * 1000.0
            print(
                f"  step {step:6d}/{total_steps} | ce_ema={ce_ema:.3f} (slow={ce_slow:.3f}) | facts={active_facts:4d} "
                f"| k_t={k_t:.2f}/8 | L_t={L_t:.2f} | rho={rho:.2f} | lr_s={lr_s:.2f}(x{adapt_mult:.2f}) | {dt:5.1f}s ({ms:5.2f} ms/step)",
                flush=True,
            )

        if eval_every > 0 and (step % eval_every == 0 or step == end_step):
            metrics = evaluate_all(engine, data.eval_splits)
            save_m = dict(metrics)
            save_m["_active_facts"] = active_facts
            save_m["_adapt_mult"] = adapt_mult
            save_m["_ce_slow"] = ce_slow
            engine.save_checkpoint(ckpt_path, metrics=save_m)
            print(f"\n--- EMA Benchmark Report @ Step {step:,}/{total_steps:,} (active_facts={active_facts}, lr_s={lr_s:.2f}) ---", flush=True)
            for k, (c_acc, e_acc) in metrics.items():
                print(f"  {k:16s} | char_acc={c_acc:5.1f}% | exact_match={e_acc:5.1f}%", flush=True)
            print("", flush=True)

    elapsed = time.time() - t0
    ms_final = elapsed / max(1, end_step - start_step) * 1000.0
    save_m = dict(metrics)
    save_m["_active_facts"] = active_facts
    save_m["_adapt_mult"] = adapt_mult
    save_m["_ce_slow"] = ce_slow
    engine.save_checkpoint(ckpt_path, metrics=save_m)
    print(f"Finished steps {start_step}->{end_step} in {elapsed:.1f}s ({ms_final:.2f} ms/step)", flush=True)
    deep_inspect(engine, data.eval_splits)

    if chatbot_mode:
        print("\n================ LIVE UNSEEN CHATBOT DEMO (23.4k PARAMS) ================", flush=True)
        demo_prompts = [
            "U: Hi, how are you?\nA: ",
            "U: Tell me about yourself.\nA: ",
            "U: Hi, my name is Youcef.\nA: Nice to meet you, Youcef!\nU: What is my name?\nA: ",
            "U: I love coding in Haskell.\nA: Haskell is a great choice!\nU: What language do I like?\nA: ",
            "U: I live in Lyon.\nA: Lyon sounds lovely!\nU: Where do I live?\nA: ",
            "U: Name the capital city of Japan.\nA: ",
            "U: Tell me why our sky is blue.\nA: ",
            "U: Show me how to reverse a list in Python.\nA: ",
            "U: I have 37 apples and get 25 more. Total?\nA: ",
            "U: What is 13 times 9?\nA: ",
            "U: Which is bigger, 83 or 47?\nA: ",
            "U: Is 147 even or odd?\nA: ",
            "U: Dante is taller than Freya, and Freya is taller than Kian. Who is shortest?\nA: ",
            "U: Spell galaxy backwards.\nA: ",
            "U: Share a quick joke.\nA: ",
        ]
        for pr in demo_prompts:
            p_ids = encode(pr, add_bos=True)
            reply = decode(engine.generate(p_ids, max_new_tokens=84, eos_id=EOS_ID))
            print(f"  {pr.replace(chr(10), ' | ')}-> {reply}", flush=True)


def _extract_prompts_and_golds(pool):
    """Extract exact prompt token arrays and gold answer token slices from a packed LengthBucket."""
    N, T = pool.x.shape
    prompts = np.zeros((N, T), dtype=np.int32)
    p_lens = np.zeros(N, dtype=np.int32)
    golds = []
    for i in range(N):
        m_idx = np.flatnonzero(pool.mask[i])
        p_len = int(m_idx[0]) + 1
        a_len = len(m_idx)
        prompts[i, :p_len] = pool.x[i, :p_len]
        p_lens[i] = p_len
        golds.append(pool.y[i, m_idx[0] : m_idx[0] + a_len].copy())
    return prompts, p_lens, golds


def _score_rollout(gen_ids: np.ndarray, gen_len: int, gold: np.ndarray, gold_str: str = "", is_numeric: bool = False) -> float:
    """Verifiable reward: 1.0 exact match; dense char + numeric closeness + EOS bonus otherwise."""
    g_len = len(gold)
    if gen_len == g_len and np.array_equal(gen_ids[:gen_len], gold):
        return 1.0
    m = min(gen_len, g_len)
    if m == 0:
        return 0.0
    matches = int(np.sum(gen_ids[:m] == gold[:m]))
    r = 0.20 * (matches / max(gen_len, g_len))
    if gen_len > 0 and gen_ids[gen_len - 1] == EOS_ID:
        r += 0.05
    if is_numeric and gold_str:
        # Dense numeric closeness reward for mul/div/trig/add so GRPO always has gradient even before exact match!
        toks = gen_ids[: gen_len - 1] if (gen_len > 0 and gen_ids[gen_len - 1] == EOS_ID) else gen_ids[:gen_len]
        pred_s = decode(toks.tolist())
        try:
            pv = float(pred_s)
            gv = float(gold_str)
            scale = max(1.0, abs(gv) * 0.25) if "." not in gold_str else 0.15
            r += 0.20 * math.exp(-abs(pv - gv) / scale)
        except ValueError:
            pass
    return float(r)


def _build_fresh_rlvr_pools(data, seed: int = 2026):
    """Build strictly OOD-disjoint fresh procedural RLVR prompt pools (NO overlap with eval_splits!)."""
    import random, string
    eval_prompts = set()
    for tname, (_, _, _, pairs) in data.eval_splits.items():
        if tname != "fact1_mw":
            for p, _ in pairs:
                eval_prompts.add(p)

    rng = random.Random(seed)
    pools = {"add": [], "mul": [], "div": [], "trig": [], "rev": []}

    # 1. Fresh unseen Addition pairs (all 50x50 minus eval)
    for a in range(50):
        for b in range(50):
            p = f"A:{a}+{b}="
            if p not in eval_prompts:
                pools["add"].append((p, str(a + b)))

    # 2. Fresh unseen Multiplication pairs (2..31 x 2..31 minus eval)
    for a in range(2, 32):
        for b in range(2, 32):
            p = f"X:{a}*{b}="
            if p not in eval_prompts:
                pools["mul"].append((p, str(a * b)))

    # 3. Fresh unseen Exact Division pairs (b in 2..26, q in 2..31 minus eval)
    for b in range(2, 27):
        for q in range(2, 32):
            p = f"D:{b * q}/{b}="
            if p not in eval_prompts:
                pools["div"].append((p, str(q)))

    # 4. Fresh unseen Trigonometry on ODD degrees 1,3,5..359 (100% disjoint from even-degree train & eval!)
    for deg in range(1, 360, 2):
        rad = math.radians(deg)
        for p, ans in [(f"T:sin({deg})=", f"{math.sin(rad):.2f}"), (f"T:cos({deg})=", f"{math.cos(rad):.2f}")]:
            if p not in eval_prompts:
                pools["trig"].append((p, ans))
        if abs(math.cos(rad)) > 0.12:
            p = f"T:tan({deg})="
            if p not in eval_prompts:
                pools["trig"].append((p, f"{math.tan(rad):.2f}"))

    # 5. Fresh unseen Reversal strings (2,000 brand-new 3-6 char mixed-case + digits)
    alpha = string.ascii_lowercase + string.ascii_uppercase + string.digits
    seen = set(eval_prompts)
    while len(pools["rev"]) < 2000:
        w = "".join(rng.choice(alpha) for _ in range(rng.randint(3, 6)))
        p = f"R:{w}="
        if p not in seen:
            seen.add(p)
            pools["rev"].append((p, w[::-1]))

    # Pre-encode prompts & gold token arrays for zero-overhead C++26 RLVR sampling
    encoded = {}
    for k, items in pools.items():
        N = len(items)
        p_arr = np.zeros((N, 128), dtype=np.int32)
        p_lens = np.zeros(N, dtype=np.int32)
        golds = []
        gold_strs = []
        for i, (p, ans) in enumerate(items):
            assert p not in eval_prompts, f"Leakage detected: {p}"
            pids = encode(p, add_bos=True, add_eos=False)
            gids = encode(ans, add_bos=False, add_eos=True)
            p_arr[i, : len(pids)] = pids
            p_lens[i] = len(pids)
            golds.append(np.asarray(gids, dtype=np.int32))
            gold_strs.append(ans)
        encoded[k] = (p_arr, p_lens, golds, gold_strs)
    return encoded


def run_posttrain():
    """Balanced Procedural RLVR (GRPO on fresh unseen verifier-only reasoning) + Hard-Fact & Reasoning-Anchor SFT."""
    post_steps = 15000
    eval_every = 3000
    n_facts = 1000
    grpo_G = 4
    grpo_temp = 0.85
    grpo_scale = 0.85
    beta_kl = 0.001
    from_ckpt = "checkpoint.npz"
    out_ckpt = "checkpoint_rlvr.npz"
    for arg in sys.argv[1:]:
        if arg.startswith("--steps="):
            post_steps = int(arg.split("=")[1])
        elif arg.startswith("--eval-every="):
            eval_every = int(arg.split("=")[1])
        elif arg.startswith("--n-facts="):
            n_facts = int(arg.split("=")[1])
        elif arg.startswith("--temp="):
            grpo_temp = float(arg.split("=")[1])
        elif arg.startswith("--beta-kl="):
            beta_kl = float(arg.split("=")[1])
        elif arg.startswith("--from="):
            from_ckpt = arg.split("=")[1]
        elif arg.startswith("--out="):
            out_ckpt = arg.split("=")[1]

    data = build_dataset(seed=42, n_facts=n_facts)
    rlvr_pools = _build_fresh_rlvr_pools(data, seed=2026)
    engine = LoomEngine(seed=42, threads=4)
    base_step = engine.load_checkpoint(from_ckpt)
    engine.snapshot_ref(sync_params_to_ema=True)

    pool_desc = ", ".join(f"{k}:{len(v[2])}" for k, v in rlvr_pools.items())
    print(
        f"=== C++26 BALANCED PROCEDURAL RLVR (Verifier-Only GRPO + Hard-Fact & Reasoning Anchors) ===\n"
        f"Base checkpoint: {from_ckpt} @ step {base_step:,} | params={engine.n_params:,} (unchanged!)\n"
        f"Fresh OOD-disjoint RLVR pools: [{pool_desc}]\n"
        f"Post steps={post_steps:,} | G={grpo_G} | temp={grpo_temp:.2f} | beta_kl={beta_kl:.4f} | ZERO OOD leakage",
        flush=True,
    )

    base_metrics = evaluate_all(engine, data.eval_splits)
    print(f"\n--- Baseline ({from_ckpt}, EMA) ---", flush=True)
    for k, (c_acc, e_acc) in base_metrics.items():
        print(f"  {k:16s} | char_acc={c_acc:5.1f}% | exact_match={e_acc:5.1f}%", flush=True)
    print("", flush=True)

    fp = data.fact_pool
    rps = data.reason_pools
    r_keys = ["add", "mul", "div", "trig", "rev"]
    rl_r_keys = ["mul", "div", "trig", "mul", "div", "trig", "add", "rev"]

    T_max = 128
    n_f_sft = 5   # 3 hard facts + 2 easy replay facts
    n_sft = n_f_sft + len(r_keys)  # 10 (5 facts + 5 reasoning anchors: 1 per task!)
    n_rl_prompts = 4  # 4 fresh unseen reasoning prompts x G=4 rollouts = 16 verifier-only RLVR rollouts!
    max_B = n_sft + n_rl_prompts * grpo_G  # 26
    bx = np.zeros((max_B, T_max), dtype=np.int32)
    by = np.zeros((max_B, T_max), dtype=np.int32)
    bm = np.zeros((max_B, T_max), dtype=np.uint8)
    sw = np.zeros(max_B, dtype=np.float32)

    rl_prompts = np.zeros((n_rl_prompts, T_max), dtype=np.int32)
    rl_plens = np.zeros(n_rl_prompts, dtype=np.int32)

    rng = np.random.default_rng(7777)
    lr_muon_max, lr_adam_max = 0.0018, 0.0008
    wd_circuit, wd_emb = 0.012, 0.0005

    hard_idx = np.arange(fp.x.shape[0])
    easy_idx = np.arange(fp.x.shape[0])

    t0 = time.time()
    ce_ema = None
    rl_rew_ema = 0.0
    rl_exact_ema = 0.0
    rl_active_ema = 0.0
    metrics = base_metrics

    for step in range(1, post_steps + 1):
        # Refresh online hard-example mine every 500 steps (~0.15s in C++26 OpenMP)
        if step == 1 or step % 500 == 0:
            ok_mask = engine.eval_exact_mask(fp.x, fp.y, fp.mask, use_ema=True)
            hard_idx = np.flatnonzero(ok_mask == 0)
            easy_idx = np.flatnonzero(ok_mask == 1)
            if len(hard_idx) == 0:
                hard_idx = np.arange(fp.x.shape[0])
            if len(easy_idx) == 0:
                easy_idx = np.arange(fp.x.shape[0])

        w_end = max(1, int(0.05 * post_steps))
        if step <= w_end:
            scale = 0.1 + 0.9 * (step / w_end)
        else:
            prog = (step - w_end) / max(1, post_steps - w_end)
            scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        lr_m = lr_muon_max * scale
        lr_a = lr_adam_max * scale

        bx.fill(0); by.fill(0); bm.fill(0); sw.fill(0.0)

        # ---- Half A: Balanced SFT (3 hard facts + 2 easy replay facts + 5 reasoning anchors) ----
        Tf = fp.x.shape[1]
        h_pick = hard_idx[rng.integers(0, len(hard_idx), size=3)]
        e_pick = easy_idx[rng.integers(0, len(easy_idx), size=2)]
        f_pick = np.concatenate([h_pick, e_pick])
        bx[:n_f_sft, :Tf] = fp.x[f_pick]
        by[:n_f_sft, :Tf] = fp.y[f_pick]
        bm[:n_f_sft, :Tf] = fp.mask[f_pick]
        sw[:n_f_sft] = 0.55 / n_sft

        pos = n_f_sft
        for rk in r_keys:
            rb = rps[rk]
            Tr = rb.x.shape[1]
            ri = int(rng.integers(0, rb.x.shape[0]))
            bx[pos, :Tr] = rb.x[ri]
            by[pos, :Tr] = rb.y[ri]
            bm[pos, :Tr] = rb.mask[ri]
            sw[pos] = 0.55 / n_sft
            pos += 1

        # ---- Half B: TRUE Procedural RLVR (4 fresh unseen reasoning prompts x G=4 rollouts, VERIFIER ONLY!) ----
        rl_prompts.fill(0)
        rl_golds = []
        rl_gold_strs = []
        rl_is_num = []
        for j in range(n_rl_prompts):
            rk = rl_r_keys[(step * n_rl_prompts + j) % len(rl_r_keys)]
            rp_arr, rp_lens, rp_golds, rp_gstrs = rlvr_pools[rk]
            ri = int(rng.integers(0, len(rp_golds)))
            pl = int(rp_lens[ri])
            rl_prompts[j, :pl] = rp_arr[ri, :pl]
            rl_plens[j] = pl
            rl_golds.append(rp_golds[ri])
            rl_gold_strs.append(rp_gstrs[ri])
            rl_is_num.append(rk != "rev")

        out_ids, out_lens = engine.sample_rollouts(
            rl_prompts, rl_plens, G=grpo_G, max_new=14, eos_id=EOS_ID, temp=grpo_temp, seed=step * 9973
        )

        step_rew = 0.0
        step_ex = 0.0
        active_groups = 0
        rl_start = pos
        for j in range(n_rl_prompts):
            pl = int(rl_plens[j])
            gold = rl_golds[j]
            gstr = rl_gold_strs[j]
            is_num = rl_is_num[j]
            rews = np.array(
                [_score_rollout(out_ids[j, g], int(out_lens[j, g]), gold, gstr, is_num) for g in range(grpo_G)],
                dtype=np.float32,
            )
            step_rew += float(rews.mean())
            step_ex += float(np.mean(rews >= 0.999))
            r_std = float(rews.std())
            if r_std < 1e-4:
                continue
            active_groups += 1
            advs = np.clip((rews - float(rews.mean())) / (r_std + 0.05), -1.5, 1.5)
            for g in range(grpo_G):
                gl = int(out_lens[j, g])
                if gl <= 0 or pl + gl > T_max + 1:
                    continue
                full_len = min(pl + gl, T_max + 1)
                eff_gl = full_len - pl
                if eff_gl <= 0:
                    continue
                bx[pos, :pl] = rl_prompts[j, :pl]
                if eff_gl > 1:
                    bx[pos, pl : pl + eff_gl - 1] = out_ids[j, g, : eff_gl - 1]
                by[pos, : pl - 1] = rl_prompts[j, 1:pl]
                by[pos, pl - 1 : pl - 1 + eff_gl] = out_ids[j, g, :eff_gl]
                bm[pos, pl - 1 : pl - 1 + eff_gl] = 1
                sw[pos] = float(advs[g])
                pos += 1

        # Normalize active RLVR groups cleanly so RLVR isn't diluted when some groups have 0 variance
        if active_groups > 0 and pos > rl_start:
            sw[rl_start:pos] *= float(grpo_scale / (active_groups * grpo_G))

        rl_rew_ema = 0.98 * rl_rew_ema + 0.02 * (step_rew / n_rl_prompts)
        rl_exact_ema = 0.98 * rl_exact_ema + 0.02 * (step_ex / n_rl_prompts)
        rl_active_ema = 0.98 * rl_active_ema + 0.02 * (active_groups / n_rl_prompts)

        ce, k_t, L_t, rho = engine.posttrain_step(
            bx[:pos], by[:pos], bm[:pos], sw[:pos],
            lr_m, lr_a, wd_circuit=wd_circuit, wd_emb=wd_emb, beta_kl=beta_kl,
        )
        ce_ema = ce if ce_ema is None else (0.98 * ce_ema + 0.02 * ce)

        if step % 1500 == 0 or step == post_steps or step == 250:
            dt = time.time() - t0
            ms = dt / step * 1000.0
            print(
                f"  rlvr2 {step:5d}/{post_steps} | ce={ce_ema:.3f} | hard_facts={len(hard_idx):3d} "
                f"| rl_rew={rl_rew_ema:.2f} (ex={rl_exact_ema*100:4.1f}% act={rl_active_ema*100:4.1f}%) "
                f"| k_t={k_t:.2f} | L_t={L_t:.2f} | {dt:5.1f}s ({ms:5.2f} ms/step)",
                flush=True,
            )

        if eval_every > 0 and (step % eval_every == 0 or step == post_steps):
            metrics = evaluate_all(engine, data.eval_splits)
            print(f"\n--- Stage 2 Balanced RLVR EMA Benchmark @ Step +{step:,}/{post_steps:,} ---", flush=True)
            for k, (c_acc, e_acc) in metrics.items():
                bc, be = base_metrics[k]
                print(
                    f"  {k:16s} | char_acc={c_acc:5.1f}% ({c_acc-bc:+5.1f}) | exact_match={e_acc:5.1f}% ({e_acc-be:+5.1f})",
                    flush=True,
                )
            print("", flush=True)

    elapsed = time.time() - t0
    engine.save_checkpoint(out_ckpt, metrics=metrics)
    print(f"Saved RLVR checkpoint -> {out_ckpt} ({elapsed:.1f}s, {elapsed/post_steps*1000:.2f} ms/step)", flush=True)
    deep_inspect(engine, data.eval_splits)


def _rubric_score_chatbot(gen_ids: np.ndarray, gen_len: int, gold: np.ndarray, gold_str: str, bucket: str) -> float:
    """
    2026 Multi-Criteria Deterministic Verifiable Rubric (zero LLM judge, zero leakage):
      - 0.50: Exact full-sequence + EOS match (dominates shaping -> unhackable!)
      - 0.30: Core payload / answer verification (extracted entity, final number + place-value digits, even/odd, target word)
      - 0.15: Structural / anti-repetition / valid EOS fidelity
      - 0.05: Length calibration
    """
    g_len = len(gold)
    if gen_len <= 0:
        return 0.0
    # 1. Exact full match (including EOS) -> 1.00 immediately
    if gen_len == g_len and np.array_equal(gen_ids[:gen_len], gold):
        return 1.0

    pred_str = decode(gen_ids[:gen_len].tolist())
    g_clean = gold_str.strip()
    p_clean = pred_str.strip()
    if p_clean == g_clean and len(g_clean) > 0:
        return 0.95  # exact text match, minor EOS/trailing whitespace diff

    # 2. Core payload verification (0.30 max)
    payload_score = 0.0
    if bucket == "math":
        # Extract last integer in gold and pred for digit-by-digit place-value verification
        import re
        g_nums = re.findall(r"-?\d+", g_clean)
        p_nums = re.findall(r"-?\d+", p_clean)
        if g_nums and p_nums:
            gn, pn = g_nums[-1], p_nums[-1]
            if gn == pn:
                payload_score = 0.30
            else:
                # Right-aligned digit accuracy (ones, tens, hundreds) + numeric proximity
                g_rev, p_rev = gn[::-1], pn[::-1]
                d_ok = sum(1 for a, b in zip(g_rev, p_rev) if a == b)
                d_acc = d_ok / max(len(gn), len(pn))
                try:
                    gi, pi = int(gn), int(pn)
                    rel_err = abs(gi - pi) / (abs(gi) + 1.0)
                    prox = max(0.0, 1.0 - rel_err)
                except ValueError:
                    prox = 0.0
                payload_score = 0.24 * (0.65 * d_acc + 0.35 * prox)
    elif bucket in ("memory", "logic", "string", "know"):
        # Extract core answer word(s): last word before '.' or first word for compare/transitive
        g_words = [w.strip(".,!?") for w in g_clean.split() if w.strip(".,!?")]
        p_words = [w.strip(".,!?") for w in p_clean.split() if w.strip(".,!?")]
        if g_words and p_words:
            # Check both first and last content tokens (covers '114 is bigger than 78.' AND 'Your name is Dante.')
            first_ok = 1.0 if p_words[0] == g_words[0] else 0.0
            last_ok = 1.0 if p_words[-1] == g_words[-1] else 0.0
            # Character-level match on the critical last token (entity/letter/reversed word)
            gw_last, pw_last = g_words[-1], p_words[-1]
            ml = min(len(gw_last), len(pw_last))
            c_last = sum(1 for k in range(ml) if gw_last[k] == pw_last[k]) / max(len(gw_last), len(pw_last), 1)
            if bucket == "logic":
                # Penalize self-contradictory operand duplication (e.g. '114 is bigger than 114.')
                dup_pen = 0.25 if (len(p_words) >= 3 and p_words[0] == p_words[-1] and g_words[0] != g_words[-1]) else 1.0
                payload_score = 0.30 * dup_pen * (0.45 * first_ok + 0.45 * last_ok + 0.10 * c_last)
            else:
                payload_score = 0.30 * (0.60 * last_ok + 0.30 * c_last + 0.10 * first_ok)

    # 3. Structural & anti-repetition fidelity (0.15 max)
    has_eos = 1.0 if (gen_len > 0 and int(gen_ids[gen_len - 1]) == EOS_ID) else 0.0
    m = min(gen_len, g_len)
    char_acc = float(np.sum(gen_ids[:m] == gold[:m])) / float(max(gen_len, g_len))
    # Penalize degenerate word repetition (e.g. 'your your your')
    p_toks = p_clean.split()
    rep_pen = 0.0
    if len(p_toks) >= 3:
        uniq_ratio = len(set(p_toks)) / len(p_toks)
        if uniq_ratio < 0.6:
            rep_pen = 0.10
    struct_score = max(0.0, 0.15 * (0.70 * char_acc + 0.30 * has_eos) - rep_pen)

    # 4. Length calibration (0.05 max)
    len_score = 0.05 * (min(gen_len, g_len) / max(gen_len, g_len))

    return float(min(0.85, payload_score + struct_score + len_score))


def run_chatbot_posttrain():
    """
    2026 SOTA Chatbot RLVR v2 (Tuned for DynAct5 + Per-Modulation):
      1. Dr. GRPO: unbiased group-centered advantage A_i = r_i - mean(r) (no /std(r) noise amplification!)
      2. DAPO Frontier Sampling: 8 candidate prompts -> top 4 highest-spread groups (stays ~95%+ active even at CE=0.30!)
         + Clip-Higher asymmetry (1.25x positive winners, 0.25x damped negatives)
      3. Verifiable Rubric v2: exact (0.50) + payload/entity/digit-place + operand-distinctness (0.30) + structure (0.15) + length (0.05)
      4. Token-Diff Negative Masking: negative credit ONLY hits tokens differing from the group's winning rollout
      5. Modulator-Safe RLVR: gentler Adam LR on per-neuron/per-proj modulators (0.00018 vs 0.00050 Muon),
         tighter KL trust region (beta_kl=0.005), 6-bucket Anchor SFT (0.60), and longer rollouts (max_new=52).
    """
    post_steps = 10000
    eval_every = 2500
    grpo_G = 4
    grpo_temp = 0.78
    grpo_scale = 0.85
    beta_kl = 0.005
    from_ckpt = "checkpoint_chat_dynact5_60k.npz"
    out_ckpt = "checkpoint_chat_dynact5_rlvr.npz"
    for arg in sys.argv[1:]:
        if arg.startswith("--steps="):
            post_steps = int(arg.split("=")[1])
        elif arg.startswith("--eval-every="):
            eval_every = int(arg.split("=")[1])
        elif arg.startswith("--temp="):
            grpo_temp = float(arg.split("=")[1])
        elif arg.startswith("--beta-kl="):
            beta_kl = float(arg.split("=")[1])
        elif arg.startswith("--from="):
            from_ckpt = arg.split("=")[1]
        elif arg.startswith("--out="):
            out_ckpt = arg.split("=")[1]

    data = build_chatbot_dataset(seed=42)
    engine = LoomEngine(seed=42, threads=4)
    base_step = engine.load_checkpoint(from_ckpt)
    engine.snapshot_ref(sync_params_to_ema=True)

    print(
        f"=== C++26 2026-SOTA CHATBOT RLVR v2 (DynAct5 + Per-Mod Tuned: Dr.GRPO + DAPO-8 + Rubric-v2 + Token-Diff) ===\n"
        f"Base checkpoint: {from_ckpt} @ step {base_step:,} | params={engine.n_params:,} (unchanged!)\n"
        f"Post steps={post_steps:,} | G={grpo_G} | temp={grpo_temp:.2f} | beta_kl={beta_kl:.4f} | ZERO OOD leakage",
        flush=True,
    )

    base_metrics = evaluate_all(engine, data.eval_splits)
    print(f"\n--- Baseline ({from_ckpt}, EMA) ---", flush=True)
    for k, (c_acc, e_acc) in base_metrics.items():
        print(f"  {k:16s} | char_acc={c_acc:5.1f}% | exact_match={e_acc:5.1f}%", flush=True)
    print("", flush=True)

    # Index all 6 training buckets (strictly disjoint from eval_splits)
    b_map = {"know": (data.fact_pool.x, data.fact_pool.y, data.fact_pool.mask)}
    for k, pool in data.reason_pools.items():
        b_map[k] = (pool.x, pool.y, pool.mask)
    all_bnames = list(b_map.keys())
    # Verifiable RLVR rollout rotation: cover logic, string, memory, math, know, social
    rl_cycle = ["memory", "logic", "string", "math", "logic", "string", "know", "logic", "social", "math"]
    rl_cycle = [k for k in rl_cycle if k in b_map]

    T_max = 128
    n_sft = len(all_bnames)  # 6 stratified SFT anchors (1 per bucket)
    n_cand = 8               # DAPO dynamic sampling: roll out 8 candidate prompts, keep top 4 frontier groups!
    n_keep = 4
    max_B = n_sft + n_keep * grpo_G
    bx = np.zeros((max_B, T_max), dtype=np.int32)
    by = np.zeros((max_B, T_max), dtype=np.int32)
    bm = np.zeros((max_B, T_max), dtype=np.uint8)
    sw = np.zeros(max_B, dtype=np.float32)

    rl_prompts = np.zeros((n_cand, T_max), dtype=np.int32)
    rl_plens = np.zeros(n_cand, dtype=np.int32)

    rng = np.random.default_rng(202612)
    # Modulator-safe gentle LR (crisp NorMuon on matrices, gentler Adam on DynAct5 & per-proj modulators)
    lr_muon_max, lr_adam_max = 0.00050, 0.00018
    wd_circuit, wd_emb = 0.008, 0.0003

    t0 = time.time()
    ce_ema = None
    rl_rew_ema = 0.0
    rl_exact_ema = 0.0
    rl_active_ema = 0.0
    metrics = base_metrics

    for step in range(1, post_steps + 1):
        w_end = max(1, int(0.05 * post_steps))
        if step <= w_end:
            scale = 0.1 + 0.9 * (step / w_end)
        else:
            prog = (step - w_end) / max(1, post_steps - w_end)
            scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
        lr_m = lr_muon_max * scale
        lr_a = lr_adam_max * scale

        bx.fill(0); by.fill(0); bm.fill(0); sw.fill(0.0)

        # ---- Half A: 6-Bucket Stratified SFT Anchors (protects know/social/memory stability) ----
        pos = 0
        for bname in all_bnames:
            xb, yb, mb = b_map[bname]
            ri = int(rng.integers(0, xb.shape[0]))
            Tb = xb.shape[1]
            bx[pos, :Tb] = xb[ri]
            by[pos, :Tb] = yb[ri]
            bm[pos, :Tb] = mb[ri]
            sw[pos] = 0.60 / n_sft
            pos += 1

        # ---- Half B: DAPO Dynamic Sampling (8 candidates -> top 4 frontier groups) + Dr.GRPO + Token-Diff ----
        rl_prompts.fill(0)
        rl_golds = []
        rl_gstrs = []
        rl_bkts = []
        for j in range(n_cand):
            rk = rl_cycle[(step * n_cand + j) % len(rl_cycle)]
            xb, yb, mb = b_map[rk]
            ri = int(rng.integers(0, xb.shape[0]))
            x_row, y_row, m_row = xb[ri], yb[ri], mb[ri]
            m_pos = np.flatnonzero(m_row > 0)
            if len(m_pos) == 0:
                pl = 1
                gold = np.array([EOS_ID], dtype=np.int32)
            else:
                first_m = int(m_pos[0])
                last_m = int(m_pos[-1])
                pl = first_m + 1
                gold = y_row[first_m : last_m + 1].astype(np.int32)
            rl_prompts[j, :pl] = x_row[:pl]
            rl_plens[j] = pl
            rl_golds.append(gold)
            rl_gstrs.append(decode(gold.tolist()))
            rl_bkts.append(rk)

        out_ids, out_lens = engine.sample_rollouts(
            rl_prompts, rl_plens, G=grpo_G, max_new=52, eos_id=EOS_ID, temp=grpo_temp, seed=step * 9973
        )

        # Score all n_cand groups with 2026 Verifiable Rubric and pick top n_keep frontier groups (highest reward spread)
        scored_groups = []
        step_rew = 0.0
        step_ex = 0.0
        for j in range(n_cand):
            gold = rl_golds[j]
            gstr = rl_gstrs[j]
            bkt = rl_bkts[j]
            rews = np.array(
                [_rubric_score_chatbot(out_ids[j, g], int(out_lens[j, g]), gold, gstr, bkt) for g in range(grpo_G)],
                dtype=np.float32,
            )
            step_rew += float(rews.mean())
            step_ex += float(np.mean(rews >= 0.949))
            spread = float(rews.max() - rews.min())
            if spread >= 0.03:  # DAPO dynamic filter: drop dead / zero-variance groups
                scored_groups.append((spread, j, rews))

        scored_groups.sort(key=lambda t: t[0], reverse=True)
        selected = scored_groups[:n_keep]
        active_groups = len(selected)
        rl_start = pos

        for _, j, rews in selected:
            pl = int(rl_plens[j])
            r_mean = float(rews.mean())
            best_g = int(np.argmax(rews))
            best_len = int(out_lens[j, best_g])
            best_ids = out_ids[j, best_g, :best_len]
            # Dr. GRPO unbiased advantage (NO /std(r) noise amplification!) + DAPO Clip-Higher asymmetry
            for g in range(grpo_G):
                gl = int(out_lens[j, g])
                if gl <= 0 or pl + gl > T_max + 1:
                    continue
                full_len = min(pl + gl, T_max + 1)
                eff_gl = full_len - pl
                if eff_gl <= 0:
                    continue
                raw_adv = float(rews[g]) - r_mean
                if abs(raw_adv) < 1e-4:
                    continue
                # DAPO Clip-Higher: boost positive winners (1.25x), gently damp negatives (0.25x) for modulator stability
                adv = (1.25 * raw_adv) if raw_adv > 0.0 else (0.25 * raw_adv)
                adv = float(np.clip(adv, -0.35, 1.25))

                bx[pos, :pl] = rl_prompts[j, :pl]
                if eff_gl > 1:
                    bx[pos, pl : pl + eff_gl - 1] = out_ids[j, g, : eff_gl - 1]
                by[pos, : pl - 1] = rl_prompts[j, 1:pl]
                by[pos, pl - 1 : pl - 1 + eff_gl] = out_ids[j, g, :eff_gl]

                if adv > 0.0:
                    bm[pos, pl - 1 : pl - 1 + eff_gl] = 1
                else:
                    # Token-Diff Negative Masking (TI-DPO/DHPO): ONLY penalize tokens that differ from the group's winner!
                    diff_cnt = 0
                    for k in range(eff_gl):
                        if k >= best_len or out_ids[j, g, k] != best_ids[k]:
                            bm[pos, pl - 1 + k] = 1
                            diff_cnt += 1
                    if diff_cnt == 0:
                        continue

                sw[pos] = adv
                pos += 1

        if active_groups > 0 and pos > rl_start:
            sw[rl_start:pos] *= float(grpo_scale / (active_groups * grpo_G))

        rl_rew_ema = 0.98 * rl_rew_ema + 0.02 * (step_rew / n_cand)
        rl_exact_ema = 0.98 * rl_exact_ema + 0.02 * (step_ex / n_cand)
        rl_active_ema = 0.98 * rl_active_ema + 0.02 * (active_groups / n_keep)

        ce, k_t, L_t, rho = engine.posttrain_step(
            bx[:pos], by[:pos], bm[:pos], sw[:pos],
            lr_m, lr_a, wd_circuit=wd_circuit, wd_emb=wd_emb, beta_kl=beta_kl,
        )
        ce_ema = ce if ce_ema is None else (0.98 * ce_ema + 0.02 * ce)

        if step % 1000 == 0 or step == post_steps or step == 250:
            dt = time.time() - t0
            ms = dt / step * 1000.0
            print(
                f"  rlvr2026 {step:5d}/{post_steps} | ce={ce_ema:.3f} "
                f"| rub={rl_rew_ema:.2f} (ex={rl_exact_ema*100:4.1f}% dapo_act={rl_active_ema*100:4.1f}%) "
                f"| k_t={k_t:.2f} | L_t={L_t:.2f} | rho={rho:.2f} | {dt:5.1f}s ({ms:5.2f} ms/step)",
                flush=True,
            )

        if eval_every > 0 and (step % eval_every == 0 or step == post_steps):
            metrics = evaluate_all(engine, data.eval_splits)
            print(f"\n--- 2026 SOTA RLVR EMA Benchmark @ Step +{step:,}/{post_steps:,} ---", flush=True)
            for k, (c_acc, e_acc) in metrics.items():
                bc, be = base_metrics[k]
                print(
                    f"  {k:16s} | char_acc={c_acc:5.1f}% ({c_acc-bc:+5.1f}) | exact_match={e_acc:5.1f}% ({e_acc-be:+5.1f})",
                    flush=True,
                )
            print("", flush=True)

    elapsed = time.time() - t0
    engine.save_checkpoint(out_ckpt, metrics=metrics)
    print(f"Saved 2026 RLVR checkpoint -> {out_ckpt} ({elapsed:.1f}s, {elapsed/post_steps*1000:.2f} ms/step)", flush=True)
    deep_inspect(engine, data.eval_splits)


if __name__ == "__main__":
    if "--posttrain" in sys.argv:
        if "--chatbot" in sys.argv:
            run_chatbot_posttrain()
        else:
            run_posttrain()
    else:
        main()
