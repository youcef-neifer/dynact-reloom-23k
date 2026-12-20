import ctypes, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import build_chatbot_dataset

SCRATCH = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(SCRATCH, "_vanilla_backend.so"))
c_i_p = ctypes.POINTER(ctypes.c_int32)
c_u_p = ctypes.POINTER(ctypes.c_uint8)
c_f_p = ctypes.POINTER(ctypes.c_float)

lib.van_create.argtypes = [ctypes.c_uint32, ctypes.c_int]
lib.van_create.restype = ctypes.c_void_p
lib.van_destroy.argtypes = [ctypes.c_void_p]
lib.van_n_params.restype = ctypes.c_int
lib.van_train_step.argtypes = [ctypes.c_void_p, c_i_p, c_i_p, c_u_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
lib.van_train_step.restype = ctypes.c_float
lib.van_eval_batch.argtypes = [ctypes.c_void_p, c_i_p, c_i_p, c_u_p, ctypes.c_int, ctypes.c_int, c_f_p]

def wsd_scale(step, total, min_r=0.04):
    w_end = max(1, int(0.05 * total))
    s_end = max(w_end + 1, int(0.75 * total))
    if step <= w_end:
        return min_r + (1.0 - min_r) * (step / w_end)
    if step <= s_end:
        return 1.0
    prog = (step - s_end) / max(1, total - s_end)
    return min_r + 0.5 * (1.0 - min_r) * (1.0 + math.cos(math.pi * prog))

def eval_split(ptr, x, y, m):
    x = np.ascontiguousarray(x, dtype=np.int32)
    y = np.ascontiguousarray(y, dtype=np.int32)
    m = np.ascontiguousarray(m, dtype=np.uint8)
    out = np.zeros(4, dtype=np.float32)
    lib.van_eval_batch(ptr, x.ctypes.data_as(c_i_p), y.ctypes.data_as(c_i_p), m.ctypes.data_as(c_u_p),
                       x.shape[0], x.shape[1], out.ctypes.data_as(c_f_p))
    return 100.0 * out[0] / max(1.0, out[1]), 100.0 * out[2] / max(1.0, out[3])

def main():
    total_steps = 50000
    ds = build_chatbot_dataset(seed=42)
    ptr = lib.van_create(42, 4)
    n_params = int(lib.van_n_params())
    print(f"=== VANILLA LLAMA-STYLE TRANSFORMER BASELINE (2L, D=32, H=2, DH=16, RoPE, SwiGLU, AdamW) ===", flush=True)
    print(f"params={n_params:,} | dataset=386,388 zero-leakage dialogues | steps={total_steps:,} | B=16 stratified", flush=True)

    # Exact same stratified sampling as train.py --chatbot (3 know, 3 memory, 3 math, 3 logic, 2 string, 2 social = 16)
    pools = [
        ("know",   ds.fact_pool,                3),
        ("memory", ds.reason_pools["memory"],   3),
        ("math",   ds.reason_pools["math"],     3),
        ("logic",  ds.reason_pools["logic"],    3),
        ("string", ds.reason_pools["string"],   2),
        ("social", ds.reason_pools["social"],   2),
    ]
    B, T = 16, 128
    bx = np.zeros((B, T), dtype=np.int32)
    by = np.zeros((B, T), dtype=np.int32)
    bm = np.zeros((B, T), dtype=np.uint8)
    rng = np.random.default_rng(42)

    lr_max = 0.0035
    wd = 0.01
    ce_ema = None
    t0 = time.time()

    for step in range(1, total_steps + 1):
        bx.fill(0); by.fill(0); bm.fill(0)
        pos = 0
        for _, pool, cnt in pools:
            idx = rng.integers(0, pool.x.shape[0], size=cnt)
            Tp = pool.x.shape[1]
            bx[pos:pos+cnt, :Tp] = pool.x[idx]
            by[pos:pos+cnt, :Tp] = pool.y[idx]
            bm[pos:pos+cnt, :Tp] = pool.mask[idx]
            pos += cnt

        lr = lr_max * wsd_scale(step, total_steps)
        ce = float(lib.van_train_step(ptr, bx.ctypes.data_as(c_i_p), by.ctypes.data_as(c_i_p),
                                      bm.ctypes.data_as(c_u_p), B, T, lr, wd))
        ce_ema = ce if ce_ema is None else (0.98 * ce_ema + 0.02 * ce)

        if step % 5000 == 0 or step == 1000:
            dt = time.time() - t0
            print(f"  vanilla {step:5d}/{total_steps} | ce_ema={ce_ema:.3f} | lr={lr:.5f} | {dt:5.1f}s ({dt/step*1000:5.2f} ms/step)", flush=True)

        if step in (25000, 50000):
            print(f"\n--- Vanilla Llama Baseline EMA @ Step {step:,}/{total_steps:,} ---", flush=True)
            for k, (x, y, m, _) in ds.eval_splits.items():
                ca, ea = eval_split(ptr, x, y, m)
                print(f"  {k:16s} | char_acc={ca:5.1f}% | exact_match={ea:5.1f}%", flush=True)
            print("", flush=True)

    # Final OOD sub-task breakdown
    print("=== VANILLA BASELINE 50k OOD SUB-TASK BREAKDOWN ===", flush=True)
    eb = ds.eval_splits
    def sub(name, tup, sl):
        x, y, m, _ = tup
        ca, ea = eval_split(ptr, x[sl], y[sl], m[sl])
        print(f"  {name:<22} | char={ca:5.1f}% | exact={ea:5.1f}%", flush=True)
    sub("memory_single_fact", eb["chat_memory_ood"], slice(0, 90))
    sub("memory_multi_fact",  eb["chat_memory_ood"], slice(90, 120))
    sub("logic_compare",      eb["chat_logic_ood"],  slice(0, 50))
    sub("logic_even_odd",     eb["chat_logic_ood"],  slice(50, 100))
    sub("logic_transitive_3", eb["chat_logic_ood"],  slice(100, 170))
    for i, op in enumerate(["reverse", "first", "last", "second", "length", "vowels"]):
        sub(f"string_{op}", eb["chat_string_ood"], slice(i*20, (i+1)*20))

    lib.van_destroy(ptr)

if __name__ == "__main__":
    main()
