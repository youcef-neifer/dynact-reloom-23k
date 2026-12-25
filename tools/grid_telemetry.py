#!/usr/bin/env python3
"""Unified High-Signal Grid Telemetry for DynActReLOOM (v3.3+).

Measures:
  1. Exact EMA Cross-Entropy & Exact Match per split
  2. Surgical Template vs. Entity vs. Entity 1st-Char breakdown on chat_know_ood
  3. 64D [s0 || s1] Harvard Address Space rank, cos(s0, s1), Tri-Role, Delta-Rule
  4. Power Flow (||h_in||, ||attn_d||, ||ffn_s0||, ||ffn_s1||, ||s0||, ||s1||)
  5. Logit-Lens L3->L4->L5 + Flip Matrix (+fixed / -broken)
"""
import sys, os, ctypes
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import model as M
import dataset as D_mod

V, D, L, FW_D, E, K_TOP = 87, 32, 6, 16, 24, 3
RMS_EPS = 1e-5
SPLITS = ["chat_know_ood", "chat_memory_ood", "chat_math_ood", "chat_logic_ood", "chat_string_ood", "chat_social_ood"]


def rmsnorm_np(x, w):
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + RMS_EPS)) * w


def softmax_np(lg):
    m = np.max(lg, axis=-1, keepdims=True)
    e = np.exp(lg - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def log_softmax_np(lg):
    m = np.max(lg, axis=-1, keepdims=True)
    return lg - (m + np.log(np.sum(np.exp(lg - m), axis=-1, keepdims=True)))


def eff_rank(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, full_matrices=False, compute_uv=False)
    p = s / (s.sum() + 1e-12)
    h = -(p * np.log(p + 1e-12)).sum()
    v95 = int(np.searchsorted(np.cumsum(s**2) / (np.sum(s**2) + 1e-12), 0.95)) + 1
    return float(np.exp(h)), v95


def main():
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "checkpoint_chat.npz")
    eng = M.LoomEngine(seed=42, threads=4)
    step = eng.load_checkpoint(ckpt_path)
    print(f"=== GRID TELEMETRY: {os.path.basename(ckpt_path)} (step={step}, n_params={eng.n_params}) ===")

    ds = D_mod.build_chatbot_dataset(seed=42)
    lib = eng.lib
    lib.loom_probe_sample.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.loom_grid_probe.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
    ]

    # 1. Exact EMA CE + char/EM per split
    P_ema = eng._view(lib.loom_ema_ptr).copy()
    eng._view(lib.loom_params_ptr)[:] = P_ema
    tok_emb = P_ema[:V * D].reshape(V, D)
    norm_f = P_ema[V * D + 2 * L * D : V * D + 2 * L * D + D]

    print("\n[1] EXACT EMA BENCHMARK (CE, CHAR ACC, EXACT MATCH)")
    for tname in SPLITS:
        x, y, m, _ = ds.eval_splits[tname]
        ce, _, _, _ = eng.train_step(x, y, m, 0.0, 0.0, 0.0, 0.0)
        r = eng.eval_batch(x, y, m, collect_diag=False, use_ema=True)
        print(f"  {tname:16s} | CE={ce:.4f} | char={100*r.ok_chars/max(1,r.tot_chars):5.1f}% | EM={100*r.ok_ex/max(1,r.tot_ex):5.1f}% ({int(r.ok_ex)}/{int(r.tot_ex)})")

    # 2. 64D Harvard rank + Tri-Role + Delta-Rule
    all_s0 = {l: [] for l in range(L)}
    all_s1 = {l: [] for l in range(L)}
    roles_sum = np.zeros((L, 6), dtype=np.float64)
    fw_sum = np.zeros((L, 2), dtype=np.float64)
    n_probe_tot = 0
    for tname in SPLITS:
        x_arr = ds.eval_splits[tname][0]
        for i in range(min(len(x_arr), 48)):
            row = x_arr[i]
            te = len(row)
            while te > 1 and row[te - 1] == 0:
                te -= 1
            xc = np.ascontiguousarray(row[:te], dtype=np.int32)
            o_s0 = np.empty((L, te, D), dtype=np.float32)
            o_s1 = np.empty((L, te, D), dtype=np.float32)
            o_hc = np.empty((L, te, D), dtype=np.float32)
            o_st = np.empty((L, te, FW_D), dtype=np.float32)
            o_rl = np.empty((L, 6), dtype=np.float32)
            o_fw = np.empty((L, 2), dtype=np.float32)
            o_ex = np.empty((L, E), dtype=np.int32)
            lib.loom_probe_sample(
                eng.ptr, xc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), te, 1,
                o_s0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                o_s1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                o_hc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                o_st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                o_rl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                o_fw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                o_ex.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            roles_sum += o_rl
            fw_sum += o_fw
            n_probe_tot += 1
            for l in range(L):
                all_s0[l].append(o_s0[l])
                all_s1[l].append(o_s1[l])

    roles_avg = roles_sum / max(1, n_probe_tot)
    fw_avg = fw_sum / max(1, n_probe_tot)
    print("\n[2] 64D HARVARD ADDRESS SPACE & TRI-ROLE / STM")
    for l in range(L):
        S0 = np.concatenate(all_s0[l], axis=0)
        S1 = np.concatenate(all_s1[l], axis=0)
        er01, v01 = eff_rank(np.concatenate([S0, S1], axis=1))
        er0, _ = eff_rank(S0)
        er1, _ = eff_rank(S1)
        cos01 = float(np.mean(np.sum(S0 * S1, axis=1) / ((np.linalg.norm(S0, axis=1) + 1e-8) * (np.linalg.norm(S1, axis=1) + 1e-8))))
        r, f = roles_avg[l], fw_avg[l]
        print(f"  L{l} | 64D={er01:5.2f}/64(95%={v01:2d}d) s0={er0:4.1f} s1={er1:4.1f} cos={cos01:+.2f} | (F:{r[0]:.2f} A:{r[1]:.2f} B:{r[2]:.2f} >0.7:{100*r[3]:4.1f}%) | lam={f[0]:.2f} bet={f[1]:.2f}")

    # 3. Surgical Template vs Entity 1st-Char + Logit-Lens Flip Matrix + Power Flow
    power_all = np.zeros((L, 7), dtype=np.float64)
    wexit_all = np.zeros(L, dtype=np.float64)
    n_grid = 0
    print("\n[3] LOGIT-LENS FLIP MATRIX & SURGICAL ENTITY 1ST-CHAR")
    for tname, max_n in [("chat_know_ood", 130), ("chat_memory_ood", 64), ("chat_logic_ood", 64), ("chat_social_ood", 40)]:
        x_arr, y_arr, m_arr, pairs = ds.eval_splits[tname]
        ce_l = np.zeros(L + 1); acc_l = np.zeros(L + 1); tot = 0
        l3_ok_l4_f = l3_f_l4_ok = l4_ok_l5_f = l4_f_l5_ok = 0
        tmpl_ce, ent_ce, ent1_ce, ent1_ok, ent1_p = [], [], [], [], []
        for i in range(min(len(x_arr), max_n)):
            rx, ry, rm = x_arr[i], y_arr[i], m_arr[i]
            te = len(rx)
            while te > 1 and rx[te - 1] == 0:
                te -= 1
            xc = np.ascontiguousarray(rx[:te], dtype=np.int32)
            hl = np.empty((L, te, D), dtype=np.float32); hf = np.empty((te, D), dtype=np.float32)
            pw = np.empty((L, 7), dtype=np.float32); we = np.empty(L, dtype=np.float32)
            mw = np.empty((L, L), dtype=np.float32); top = np.empty((L, te, K_TOP), dtype=np.int32)
            lib.loom_grid_probe(
                eng.ptr, xc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), te, 1,
                hl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                hf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                pw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                we.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                mw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                top.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            power_all += pw; wexit_all += we; n_grid += 1
            mi = np.where(rm[:te] > 0)[0]
            if len(mi) == 0:
                continue
            yt = ry[mi]; tot += len(mi)
            hits = []
            for l in range(L):
                lg = rmsnorm_np(hl[l, mi], norm_f) @ tok_emb.T
                ce_l[l] += -np.sum(log_softmax_np(lg)[np.arange(len(mi)), yt])
                h = (np.argmax(lg, axis=-1) == yt); hits.append(h); acc_l[l] += np.sum(h)
            lgf = rmsnorm_np(hf[mi], norm_f) @ tok_emb.T
            probs_f = softmax_np(lgf)
            preds_f = np.argmax(lgf, axis=-1)
            ce_l[L] += -np.sum(log_softmax_np(lgf)[np.arange(len(mi)), yt])
            acc_l[L] += np.sum(preds_f == yt)
            l3_ok_l4_f += int(np.sum(hits[3] & ~hits[4])); l3_f_l4_ok += int(np.sum(~hits[3] & hits[4]))
            l4_ok_l5_f += int(np.sum(hits[4] & ~hits[5])); l4_f_l5_ok += int(np.sum(~hits[4] & hits[5]))

            if tname == "chat_know_ood":
                p_gold = probs_f[np.arange(len(mi)), yt]
                ce_tok = -np.log(np.clip(p_gold, 1e-12, 1.0))
                _, g_str = pairs[i]
                sp = (g_str.index(" is ") + 4) if " is " in g_str else (len(g_str) // 2)
                for k_i in range(len(mi)):
                    if k_i < sp:
                        tmpl_ce.append(ce_tok[k_i])
                    else:
                        ent_ce.append(ce_tok[k_i])
                        if k_i == sp:
                            ent1_ce.append(ce_tok[k_i])
                            ent1_ok.append(int(preds_f[k_i] == yt[k_i]))
                            ent1_p.append(p_gold[k_i])
        print(f"  {tname:15s} | L3:{ce_l[3]/tot:.3f} L4:{ce_l[4]/tot:.3f} L5:{ce_l[5]/tot:.3f} FIN:{ce_l[L]/tot:.3f} | L3->L4: +{l3_f_l4_ok}/-{l3_ok_l4_f} | L4->L5: +{l4_f_l5_ok}/-{l4_ok_l5_f}")
        if tname == "chat_know_ood":
            ep = np.array(ent1_p)
            print(f"    -> Template CE={np.mean(tmpl_ce):.4f} | Entity CE={np.mean(ent_ce):.4f} | Entity 1st-Char: CE={np.mean(ent1_ce):.4f} acc={100*np.mean(ent1_ok):5.1f}% p_med={np.median(ep):.3f} (>0.5:{100*np.mean(ep>0.5):.1f}%, 0.2-0.5:{100*np.mean((ep>=0.2)&(ep<=0.5)):.1f}%)")

    power_all /= max(1, n_grid); wexit_all /= max(1, n_grid)
    print("\n[4] POWER FLOW (REGULATED BUS)")
    print("  Loop | ||h_in|| | ||attn_d|| | ||ffn_s0|| | ||ffn_s1|| | ||s0_out|| | ||s1_out|| | FFN/Attn | w_exit")
    for l in range(L):
        p = power_all[l]
        print(f"   L{l}  |  {p[0]:6.2f}  |   {p[1]:6.2f}   |   {p[2]:6.2f}   |   {p[3]:6.2f}   |   {p[5]:6.2f}   |   {p[6]:6.2f}   |  {p[2]/(p[1]+1e-8):5.2f}x  | {wexit_all[l]:.3f}")


if __name__ == "__main__":
    main()
