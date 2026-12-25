#!/usr/bin/env python3
"""Unified High-Signal Grid Telemetry for DynActReLOOM (v3.3+).

Usage:
  python3 tools/grid_telemetry.py [checkpoint.npz] [--knockout]

Measures:
  1. Exact EMA Cross-Entropy & Exact Match per split
  2. 64D [s0 || s1] Harvard Address Space rank, cos(s0, s1), Tri-Role, Delta-Rule
  3. Logit-Lens L3->L4->L5 Flip Matrix & Surgical Entity 1st-Char breakdown
  4. Power Flow (||h_in||, ||attn_d||, ||ffn_s0||, ||ffn_s1||, ||s0||, ||s1||)
  5. Substation 3 MoE Routing Anatomy (Marginal H(E), Per-Seq H_seq, Co-Occur H(E2|E1), Entity 1st-Char congestion, Router geometry)
  6. Neuron Decision Weight Health (+ optional 16-pathway --knockout audit)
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
    pos_args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ckpt_path = pos_args[0] if pos_args else os.path.join(ROOT, "checkpoint_chat.npz")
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

    # 3. Surgical Template vs Entity 1st-Char + Logit-Lens Flip Matrix + Power Flow + Substation 3 Routing
    power_all = np.zeros((L, 7), dtype=np.float64)
    wexit_all = np.zeros(L, dtype=np.float64)
    n_grid = 0
    sub3_stats = {}
    ent1_exp_cnt = np.zeros((L, E), dtype=np.int64)
    print("\n[3] LOGIT-LENS FLIP MATRIX & SURGICAL ENTITY 1ST-CHAR")
    for tname, max_n in [("chat_know_ood", 130), ("chat_memory_ood", 64), ("chat_logic_ood", 64), ("chat_string_ood", 64), ("chat_social_ood", 40)]:
        x_arr, y_arr, m_arr, pairs = ds.eval_splits[tname]
        ce_l = np.zeros(L + 1); acc_l = np.zeros(L + 1); tot = 0
        l3_ok_l4_f = l3_f_l4_ok = l4_ok_l5_f = l4_f_l5_ok = 0
        tmpl_ce, ent_ce, ent1_ce, ent1_ok, ent1_p = [], [], [], [], []
        marg_cnt = np.zeros((L, E), dtype=np.int64)
        co_cnt = np.zeros((L, E, E), dtype=np.int64)
        seq_ents = [[] for _ in range(L)]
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
            # Substation 3: marginal, per-sequence, and Top-2 co-occurrence counts on answer tokens
            for l in range(L):
                e1 = top[l, mi, 1]
                e2 = top[l, mi, 2]
                sc = np.zeros(E, dtype=np.int64)
                for a_e, b_e in zip(e1, e2):
                    marg_cnt[l, a_e] += 1; marg_cnt[l, b_e] += 1
                    sc[a_e] += 1; sc[b_e] += 1
                    co_cnt[l, a_e, b_e] += 1; co_cnt[l, b_e, a_e] += 1
                sp_cnt = sc[1:]
                s_tot = sp_cnt.sum()
                if s_tot > 0:
                    ps = sp_cnt[sp_cnt > 0] / s_tot
                    seq_ents[l].append(float(-np.sum(ps * np.log2(ps))))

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
                            pos_1st = mi[k_i]
                            for l in range(L):
                                ent1_exp_cnt[l, top[l, pos_1st, 1]] += 1
                                ent1_exp_cnt[l, top[l, pos_1st, 2]] += 1
        sub3_stats[tname] = (marg_cnt, co_cnt, seq_ents)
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

    # 5. Substation 3: MoE Routing Anatomy (Marginal H(E), Per-Sequence H_seq(E), Co-Occurrence H(E2|E1), Entity 1st-Char)
    print("\n[5] SUBSTATION 3: MoE ROUTING ANATOMY (Marginal H(E) vs Per-Seq H_seq vs Co-Occur H(E2|E1))")
    for tname in ["chat_know_ood", "chat_memory_ood", "chat_logic_ood", "chat_string_ood"]:
        marg_cnt, co_cnt, seq_ents = sub3_stats[tname]
        h_m_list, h_s_list, h_c_list, act_list = [], [], [], []
        for l in range(L):
            mc = marg_cnt[l, 1:]
            mt = mc.sum()
            pm = mc[mc > 0] / max(1, mt)
            h_m_list.append(float(-np.sum(pm * np.log2(pm))))
            h_s_list.append(float(np.mean(seq_ents[l])) if seq_ents[l] else 0.0)
            act_list.append(int(np.sum(mc > 0)))
            # Conditional co-occurrence entropy H(E2 | E1) = sum_e1 P(e1) H(E2 | E1=e1)
            co = co_cnt[l, 1:, 1:]
            ctot = co.sum()
            hc = 0.0
            if ctot > 0:
                row_s = co.sum(axis=1)
                for r_i in range(E - 1):
                    if row_s[r_i] > 0:
                        pr = co[r_i, co[r_i] > 0] / row_s[r_i]
                        hc += (row_s[r_i] / ctot) * float(-np.sum(pr * np.log2(pr)))
            h_c_list.append(hc)
        print(f"  {tname:15s} | H(E)={[round(float(x),2) for x in h_m_list]} | H_seq={[round(float(x),2) for x in h_s_list]} | H(E2|E1)={[round(float(x),2) for x in h_c_list]} | act={act_list}")

    print("  Entity 1st-Char (exact fact lookup, n=130) conditional congestion:")
    for l in range(L):
        ec = ent1_exp_cnt[l, 1:]
        et = ec.sum()
        pe = ec[ec > 0] / max(1, et)
        he = float(-np.sum(pe * np.log2(pe))) if et > 0 else 0.0
        top3 = np.argsort(-ec)[:3] + 1
        top3_p = [round(float(100.0 * ec[e - 1] / max(1, et)), 1) for e in top3]
        print(f"    L{l} | H(E|ent1)={he:.2f}/4.52b | active={int(np.sum(ec>0)):2d}/23 | top3={[int(x) for x in top3]} ({top3_p}%)")

    # Router key geometry + route_bal summary
    off = _build_layout()
    for rname, rkey in [("exp_route_w (FFN)", "exp_route_w"), ("exp_route_attn (Attn)", "exp_route_attn")]:
        s, n = off[rkey]
        W = P_ema[s:s + n].reshape(E, D)[1:]
        Wn = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)
        G = Wn @ Wn.T
        od = G[~np.eye(E - 1, dtype=bool)]
        sv = np.linalg.svd(W, compute_uv=False)
        ps = sv / (sv.sum() + 1e-12)
        er = float(np.exp(-np.sum(ps * np.log(ps + 1e-12))))
        print(f"  Router {rname:22s} | eff_rank={er:.2f}/23 | |cos| mean={np.abs(od).mean():.3f} max={od.max():+.3f}")

    # 6. Neuron Decision Weight Health + Optional 16-Pathway Zero-Shot Knockout (--knockout)
    print("\n[6] NEURON DECISION HEALTH (18,398 selection params = 31.3%)")
    keys_audit = [
        ("act_router", 160), ("act_v", 3840), ("act_nb", 1920), ("na_ab", 1920),
        ("na_router", 64), ("na_v", 1536), ("na_nb", 768), ("na_gamma", 384),
        ("na_br_s", 384), ("na_br_w", 768), ("exp_route_attn", 768), ("exp_route_bind", 24),
    ]
    for k, _ in keys_audit:
        s, n = off[k]
        w = P_ema[s:s + n]
        rms = float(np.sqrt(np.mean(w * w)))
        mx = float(np.max(np.abs(w)))
        n0 = 100.0 * float(np.mean(np.abs(w) < 0.05))
        print(f"  {k:16s} (n={n:4d}) | rms={rms:.4f} | max={mx:.4f} | |w|<0.05:{n0:5.1f}%")

    if "--knockout" in sys.argv:
        print("\n[6b] 16-PATHWAY ZERO-SHOT KNOCKOUT (dCE on EMA)")
        P_ptr = eng._view(lib.loom_params_ptr)
        ko_splits = ["chat_know_ood", "chat_memory_ood", "chat_logic_ood", "chat_string_ood"]
        def _eval_ce(P_in):
            P_ptr[:] = P_in
            return {sp: eng.train_step(*ds.eval_splits[sp][:3], 0.0, 0.0, 0.0, 0.0)[0] for sp in ko_splits}
        base_ce = _eval_ce(P_ema)
        ko_tests = [
            ("act_v (3840p)", ["act_v"]), ("act_nb (1920p)", ["act_nb"]), ("act_router (160p)", ["act_router"]),
            ("na_ab (1920p)", ["na_ab"]), ("na_v (1536p)", ["na_v"]), ("na_nb (768p)", ["na_nb"]),
            ("na_router (64p)", ["na_router"]), ("na_s (384p)", ["na_s"]), ("na_w (768p)", ["na_w"]),
            ("na_gamma (384p)", ["na_gamma"]), ("na_fb_* (256p)", ["na_fb_v", "na_fb_br_v"]),
            ("na_br_s (384p)", ["na_br_s"]), ("na_br_w (768p)", ["na_br_w"]),
            ("exp_route_attn (768p)", ["exp_route_attn"]), ("exp_route_bind (24p)", ["exp_route_bind"]),
            ("exp_route_bias (144p)", ["exp_route_bias"]),
        ]
        for label, ks in ko_tests:
            Pt = P_ema.copy()
            for k in ks:
                s, n = off[k]; Pt[s:s + n] = 0.0
            r = _eval_ce(Pt)
            d = [r[sp] - base_ce[sp] for sp in ko_splits]
            print(f"  {label:24s} | dk={d[0]:+.4f} dm={d[1]:+.4f} dl={d[2]:+.4f} ds={d[3]:+.4f} | mean={sum(d)/4:+.4f}")
        P_ptr[:] = P_ema

    # 7. Substation 0: Attention Pointer Telemetry & Post-Attn vs Post-FFN Overwrite Forensics
    if hasattr(lib, "loom_attn_probe"):
        lib.loom_attn_probe.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ]
        H_ATTN = 2
        print("\n[7] SUBSTATION 0: ATTENTION POINTER & POST-ATTN vs POST-FFN FORENSICS (Copy Tokens)")
        for tname, max_n in [("chat_memory_ood", 120), ("chat_string_ood", 120), ("chat_logic_ood", 100)]:
            x_arr, y_arr, m_arr, _ = ds.eval_splits[tname]
            pass_src, fail_src = [], []
            pass_max, fail_max = [], []
            pass_ent, fail_ent = [], []
            n_fail = 0; fail_mid5_ok = 0; fail_mid4_ok = 0; fail_attn_wrong = 0
            n_pass = 0; pass_mid5_ok = 0
            for i in range(min(len(x_arr), max_n)):
                rx, ry, rm = x_arr[i], y_arr[i], m_arr[i]
                te = len(rx)
                while te > 1 and rx[te - 1] == 0:
                    te -= 1
                mi = np.where(rm[:te] > 0)[0]
                if len(mi) == 0:
                    continue
                p_ans = int(mi[0])
                xc = np.ascontiguousarray(rx[:te], dtype=np.int32)
                aw = np.empty((L, H_ATTN, te, te), dtype=np.float32)
                hm = np.empty((L, te, D), dtype=np.float32)
                ho = np.empty((L, te, D), dtype=np.float32)
                lib.loom_attn_probe(
                    eng.ptr, xc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), te, 1,
                    aw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    hm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ho.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                pred_out = np.argmax(rmsnorm_np(ho[5, mi], norm_f) @ tok_emb.T, axis=-1)
                pred_mid5 = np.argmax(rmsnorm_np(hm[5, mi], norm_f) @ tok_emb.T, axis=-1)
                pred_mid4 = np.argmax(rmsnorm_np(hm[4, mi], norm_f) @ tok_emb.T, axis=-1)
                prefix = rx[:p_ans]
                for k_i, t_pos in enumerate(mi):
                    yt = int(ry[t_pos])
                    src_idx = np.where(prefix == yt)[0]
                    if len(src_idx) == 0:
                        continue  # not a copy-from-prompt token
                    # Inspect L5 copy head (best of H0/H1 on source-char mass)
                    m_h0 = float(aw[5, 0, t_pos, src_idx].sum())
                    m_h1 = float(aw[5, 1, t_pos, src_idx].sum())
                    best_h = 0 if m_h0 >= m_h1 else 1
                    row_a = aw[5, best_h, t_pos, :t_pos + 1]
                    src_m = max(m_h0, m_h1)
                    mx_a = float(row_a.max())
                    p_pos = row_a[row_a > 1e-9]
                    ent_a = float(-np.sum(p_pos * np.log2(p_pos)))
                    if int(pred_out[k_i]) == yt:
                        n_pass += 1
                        if int(pred_mid5[k_i]) == yt:
                            pass_mid5_ok += 1
                        pass_src.append(src_m); pass_max.append(mx_a); pass_ent.append(ent_a)
                    else:
                        n_fail += 1
                        if int(pred_mid5[k_i]) == yt:
                            fail_mid5_ok += 1
                        else:
                            fail_attn_wrong += 1
                        if int(pred_mid4[k_i]) == yt:
                            fail_mid4_ok += 1
                        fail_src.append(src_m); fail_max.append(mx_a); fail_ent.append(ent_a)
            if n_fail > 0 and n_pass > 0:
                print(f"  {tname:15s} | PASS(n={n_pass:4d}): src_mass={np.mean(pass_src):.3f} max_a={np.mean(pass_max):.3f} ent={np.mean(pass_ent):.2f}b (mid5_ok={100*pass_mid5_ok/n_pass:4.1f}%)")
                print(f"                  | FAIL(n={n_fail:4d}): src_mass={np.mean(fail_src):.3f} max_a={np.mean(fail_max):.3f} ent={np.mean(fail_ent):.2f}b | Attn_WRONG={fail_attn_wrong}/{n_fail} ({100*fail_attn_wrong/n_fail:4.1f}%) | L5_FFN_OVERWRITE={fail_mid5_ok}/{n_fail} ({100*fail_mid5_ok/n_fail:4.1f}%) | L4_mid_ok={fail_mid4_ok}/{n_fail}")

        if eng.n_params >= 58862:
            print("\n[7b] PER-DOMAIN INPUT-DEPENDENT HARVARD READOUT r_rd = sig(mhc_read[l] + dot(mhc_read_w, x_norm))")
            s_n2, _ = off["norm2"]
            norm2_w = P_ema[s_n2:s_n2 + L * D].reshape(L, D)
            s_mr, _ = off["mhc_read"]
            mhc_rb = P_ema[s_mr:s_mr + L]
            s_hg, _ = off["harv_s0_gate"]
            harv_a = 1.0 / (1.0 + np.exp(-P_ema[s_hg:s_hg + L]))
            s_rw, _ = off["mhc_read_w"]
            r_w = P_ema[s_rw:s_rw + D]
            print(f"  harv_alpha(L0..L5) = {[round(float(x), 3) for x in harv_a]} | ||mhc_read_w||_2 = {float(np.linalg.norm(r_w)):.3f} (rms={float(np.sqrt(np.mean(r_w*r_w))):.3f})")
            for tname in SPLITS:
                x_arr, y_arr, m_arr, pairs = ds.eval_splits[tname]
                vals_l = [[] for _ in range(L)]
                ent1_l5 = []
                for i in range(min(len(x_arr), 80)):
                    rx, ry, rm = x_arr[i], y_arr[i], m_arr[i]
                    te = len(rx)
                    while te > 1 and rx[te - 1] == 0:
                        te -= 1
                    mi = np.where(rm[:te] > 0)[0]
                    if len(mi) == 0:
                        continue
                    xc = np.ascontiguousarray(rx[:te], dtype=np.int32)
                    aw = np.empty((L, H_ATTN, te, te), dtype=np.float32)
                    hm = np.empty((L, te, D), dtype=np.float32)
                    ho = np.empty((L, te, D), dtype=np.float32)
                    lib.loom_attn_probe(
                        eng.ptr, xc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), te, 1,
                        aw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        hm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        ho.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    )
                    for l in range(L):
                        xn = rmsnorm_np(hm[l, mi], norm2_w[l])
                        r_tok = 1.0 / (1.0 + np.exp(-(mhc_rb[l] + xn @ r_w)))
                        vals_l[l].append(r_tok)
                    if tname == "chat_know_ood":
                        _, g_str = pairs[i]
                        sp = (g_str.index(" is ") + 4) if " is " in g_str else (len(g_str) // 2)
                        if sp < len(mi):
                            pos = mi[sp]
                            xn5 = rmsnorm_np(hm[5, pos:pos + 1], norm2_w[5])
                            ent1_l5.append(float(1.0 / (1.0 + np.exp(-(mhc_rb[5] + (xn5 @ r_w)[0])))))
                means = [round(float(np.concatenate(vals_l[l]).mean()), 3) for l in range(L)]
                std5 = float(np.concatenate(vals_l[5]).std())
                extra = f" | ent1_L5={np.mean(ent1_l5):.3f}±{np.std(ent1_l5):.3f}" if ent1_l5 else ""
                print(f"  {tname:15s} | read_s0(L0..L5)={means} | L5_std={std5:.3f}{extra}")


def _build_layout():
    N_ATTN, H, DH, D_EXP, P_ACT, ACT_R, NA_R, NA_R_LOW, NA_ROLES, FW_R, QKV_R, MTP_R, MAX_T = 2, 2, 16, 16, 5, 2, 4, 2, 2, 8, 2, 8, 128
    M_n = E * D_EXP
    off, cur = {}, 0
    def add(name, sz):
        nonlocal cur; off[name] = (cur, sz); cur += sz
    add("tok_emb", V * D); add("norm1", L * D); add("norm2", L * D); add("norm_f", D)
    add("w_qkv", N_ATTN * 3 * D * D); add("w_proj", N_ATTN * D * D)
    add("conv_w0", 3 * D); add("conv_w1", 3 * D); add("conv_w2", 3 * D); add("conv_gate", D); add("conv_loop_bias", L)
    add("qkv_loop_mod", L * 3 * D); add("qkv_dyn_u", N_ATTN * QKV_R * D); add("qkv_dyn_v", N_ATTN * QKV_R * 3 * D)
    add("q_norm", N_ATTN * DH); add("k_norm", N_ATTN * DH)
    add("dot_loop_b", L * H); add("dot_w", N_ATTN * H * D); add("dist_loop_b", L * H); add("dist_w", N_ATTN * H * D)
    add("log_alpha", N_ATTN * H); add("rel_bias", N_ATTN * H * MAX_T)
    add("rho_loop_b", L * H); add("rho_w", N_ATTN * H * D); add("sparse_margin", L * H); add("sparse_quad", L * H)
    add("attn_act_w", N_ATTN * H * 2 * D); add("val_gate_w", N_ATTN * H * D); add("val_gate_b", N_ATTN * H)
    add("proj_loop_mod", L * D); add("proj_dyn_v", N_ATTN * QKV_R * D); add("v_res_logit", L * H)
    add("w1", E * D_EXP * D); add("w2", E * D_EXP * D)
    add("sh_tau", M_n); add("sh_gamma", M_n); add("sh_omega", M_n); add("sh_kappa", M_n)
    add("act_router", P_ACT * D); add("act_bias", L * P_ACT); add("act_u", ACT_R * D); add("act_v", P_ACT * ACT_R * M_n); add("act_nb", P_ACT * M_n)
    add("na_router", NA_ROLES * D); add("na_bias", L * NA_ROLES); add("na_v", NA_ROLES * ACT_R * M_n); add("na_nb", NA_ROLES * M_n)
    add("na_u", D_EXP * D); add("na_s", M_n); add("na_w", NA_R_LOW * M_n); add("na_gamma", M_n); add("na_ab", P_ACT * M_n)
    add("na_fb_v", NA_R * D); add("na_fb_br_v", NA_R * D)
    add("fw_k", FW_R * D); add("fw_v", FW_D * D); add("fw_q", FW_R * D); add("fw_gate_w", 2 * D); add("fw_gate_b", L * 2)
    add("fw_rot", FW_D * FW_D); add("fw_u", NA_R_LOW * FW_D); add("na_br_s", M_n); add("na_br_w", NA_R_LOW * M_n)
    add("loop_emb", L * D); add("exp_route_w", E * D); add("exp_route_attn", E * D); add("exp_route_bind", E); add("exp_route_bias", L * E)
    add("halt_delta_scale", L); add("halt_bias", L); add("in_gate", L); add("loop_mix", L * L)
    add("mhc_mix", L); add("mhc_pre", L); add("mhc_post", L * 2); add("mhc_read", L)
    add("harv_s0_gate", L); add("mhc_read_w", D)
    return off


if __name__ == "__main__":
    main()
