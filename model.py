"""
Thin Python ctypes wrapper over the native C++26 AVX2/OpenMP backend (`_loom_backend.so`).
Handles self-contained checkpoints (ALL weights + custom activation/attention/routing/halting
params + OrthoGrok state + config + vocab + metrics).
"""

import ctypes
import json
import os
from typing import Dict, List, Tuple
import numpy as np

from tokenizer import VOCAB, VOCAB_SIZE, EOS_ID


class DiagResult(ctypes.Structure):
    _fields_ = [
        ("ok_chars", ctypes.c_float),
        ("tot_chars", ctypes.c_float),
        ("ok_ex", ctypes.c_float),
        ("tot_ex", ctypes.c_float),
        ("k_mean", ctypes.c_float),
        ("zero_exp_pct", ctypes.c_float),
        ("depth_mean", ctypes.c_float),
        ("attn_ent", ctypes.c_float),
        ("attn_zero_pct", ctypes.c_float),
        ("attn_rho", ctypes.c_float),
        ("val_gate_pct", ctypes.c_float),
        ("conv_gate_pct", ctypes.c_float),
        ("sh_dead_pct", ctypes.c_float),
        ("task_energy", ctypes.c_float * 5),
        ("loop_energy", (ctypes.c_float * 5) * 6),
        ("loop_energy_std", (ctypes.c_float * 5) * 6),
        ("loop_rho", ctypes.c_float * 6),
        ("loop_kw", (ctypes.c_float * 3) * 6),
        ("loop_kw_std", (ctypes.c_float * 3) * 6),
        ("loop_ent", ctypes.c_float * 6),
        ("loop_ent_std", ctypes.c_float * 6),
        ("exp_usage", ctypes.c_float * 24),
    ]


class LoomEngine:
    """Python interface to the C++26 Self-Routing DynActReLOOM + OrthoGrok backend."""

    CONFIG = {
        "arch": "2Blk-DH16-mHC2-MTP2-DeepSup-SelfRouting-DynAct3-DynAttn-FiLM-ResFormer-PerNeuronSH",
        "vocab_size": VOCAB_SIZE,
        "d": 32,
        "n_attn_blocks": 2,
        "n_heads": 2,
        "d_head": 16,
        "n_experts": 8,
        "d_exp": 16,
        "n_loops": 6,
        "n_act_primitives": 3,
        "max_seq_len": 128,
    }

    def __init__(self, seed: int = 42, threads: int = 4):
        so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_loom_backend.so")
        self.lib = ctypes.CDLL(so_path)
        self._bind()
        self.ptr = self.lib.loom_create(ctypes.c_uint32(seed), ctypes.c_int(threads))
        self.n_params = int(self.lib.loom_n_params())

    def _bind(self):
        c_f_p = ctypes.POINTER(ctypes.c_float)
        c_i_p = ctypes.POINTER(ctypes.c_int32)
        c_u_p = ctypes.POINTER(ctypes.c_uint8)
        L = self.lib
        L.loom_create.argtypes = [ctypes.c_uint32, ctypes.c_int]
        L.loom_create.restype = ctypes.c_void_p
        L.loom_destroy.argtypes = [ctypes.c_void_p]
        L.loom_n_params.restype = ctypes.c_int

        L.loom_train_step.argtypes = [
            ctypes.c_void_p, c_i_p, c_i_p, c_u_p,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            c_f_p,
        ]
        L.loom_snapshot_ref.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.loom_eval_exact_mask.argtypes = [
            ctypes.c_void_p, c_i_p, c_i_p, c_u_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u_p,
        ]
        L.loom_sample_rollouts.argtypes = [
            ctypes.c_void_p, c_i_p, c_i_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_uint32,
            c_i_p, c_i_p,
        ]
        L.loom_posttrain_step.argtypes = [
            ctypes.c_void_p, c_i_p, c_i_p, c_u_p, c_f_p,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            c_f_p,
        ]
        L.loom_eval_diag.argtypes = [
            ctypes.c_void_p, c_i_p, c_i_p, c_u_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(DiagResult),
        ]
        L.loom_generate.argtypes = [
            ctypes.c_void_p, c_i_p, ctypes.c_int, c_i_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        L.loom_generate.restype = ctypes.c_int

        for fn in ("loom_params_ptr", "loom_ema_ptr", "loom_grok_ptr", "loom_opt_m_ptr", "loom_opt_v_ptr", "loom_route_bal_ptr"):
            getattr(L, fn).argtypes = [ctypes.c_void_p]
            getattr(L, fn).restype = c_f_p
        L.loom_get_step.argtypes = [ctypes.c_void_p]
        L.loom_get_step.restype = ctypes.c_int
        L.loom_get_lam.argtypes = [ctypes.c_void_p]
        L.loom_get_lam.restype = ctypes.c_float
        L.loom_set_state.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
        L.loom_get_custom_stats.argtypes = [ctypes.c_void_p, ctypes.c_int, c_f_p]

    def __del__(self):
        if getattr(self, "ptr", None):
            self.lib.loom_destroy(self.ptr)
            self.ptr = None

    def train_step(
        self,
        bx: np.ndarray,
        by: np.ndarray,
        bm: np.ndarray,
        lr_muon: float,
        lr_adam: float,
        wd_circuit: float = 0.05,
        wd_emb: float = 0.002,
    ) -> Tuple[float, float, float, float]:
        bx = np.ascontiguousarray(bx, dtype=np.int32)
        by = np.ascontiguousarray(by, dtype=np.int32)
        bm = np.ascontiguousarray(bm, dtype=np.uint8)
        stats = np.zeros(4, dtype=np.float32)
        self.lib.loom_train_step(
            self.ptr,
            bx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            by.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bx.shape[0], bx.shape[1],
            lr_muon, lr_adam, wd_circuit, wd_emb,
            stats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return float(stats[0]), float(stats[1]), float(stats[2]), float(stats[3])

    def snapshot_ref(self, sync_params_to_ema: bool = True):
        self.lib.loom_snapshot_ref(self.ptr, 1 if sync_params_to_ema else 0)

    def eval_exact_mask(self, bx: np.ndarray, by: np.ndarray, bm: np.ndarray, use_ema: bool = True) -> np.ndarray:
        bx = np.ascontiguousarray(bx, dtype=np.int32)
        by = np.ascontiguousarray(by, dtype=np.int32)
        bm = np.ascontiguousarray(bm, dtype=np.uint8)
        out = np.zeros(bx.shape[0], dtype=np.uint8)
        self.lib.loom_eval_exact_mask(
            self.ptr,
            bx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            by.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bx.shape[0], bx.shape[1],
            1 if use_ema else 0,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return out

    def sample_rollouts(
        self, prompts: np.ndarray, p_lens: np.ndarray, G: int = 4, max_new: int = 56,
        eos_id: int = EOS_ID, temp: float = 0.75, seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        prompts = np.ascontiguousarray(prompts, dtype=np.int32)
        p_lens = np.ascontiguousarray(p_lens, dtype=np.int32)
        B, p_stride = prompts.shape
        out_ids = np.zeros((B * G, max_new), dtype=np.int32)
        out_lens = np.zeros(B * G, dtype=np.int32)
        self.lib.loom_sample_rollouts(
            self.ptr,
            prompts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            p_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            B, p_stride, G, max_new, eos_id, ctypes.c_float(temp), ctypes.c_uint32(seed & 0xFFFFFFFF),
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out_ids.reshape(B, G, max_new), out_lens.reshape(B, G)

    def posttrain_step(
        self,
        bx: np.ndarray,
        by: np.ndarray,
        bm: np.ndarray,
        sample_weights: np.ndarray,
        lr_muon: float,
        lr_adam: float,
        wd_circuit: float = 0.02,
        wd_emb: float = 0.001,
        beta_kl: float = 0.02,
    ) -> Tuple[float, float, float, float]:
        bx = np.ascontiguousarray(bx, dtype=np.int32)
        by = np.ascontiguousarray(by, dtype=np.int32)
        bm = np.ascontiguousarray(bm, dtype=np.uint8)
        sw = np.ascontiguousarray(sample_weights, dtype=np.float32)
        stats = np.zeros(4, dtype=np.float32)
        self.lib.loom_posttrain_step(
            self.ptr,
            bx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            by.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            sw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            bx.shape[0], bx.shape[1],
            lr_muon, lr_adam, wd_circuit, wd_emb, beta_kl,
            stats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return float(stats[0]), float(stats[1]), float(stats[2]), float(stats[3])

    def eval_batch(
        self, bx: np.ndarray, by: np.ndarray, bm: np.ndarray, collect_diag: bool = False, use_ema: bool = True
    ) -> DiagResult:
        bx = np.ascontiguousarray(bx, dtype=np.int32)
        by = np.ascontiguousarray(by, dtype=np.int32)
        bm = np.ascontiguousarray(bm, dtype=np.uint8)
        res = DiagResult()
        self.lib.loom_eval_diag(
            self.ptr,
            bx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            by.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bx.shape[0], bx.shape[1],
            1 if collect_diag else 0,
            1 if use_ema else 0,
            ctypes.byref(res),
        )
        return res

    def generate(
        self, prompt_ids: List[int], max_new_tokens: int = 56, eos_id: int = EOS_ID, use_ema: bool = True
    ) -> List[int]:
        p = np.asarray(prompt_ids, dtype=np.int32)
        out = np.zeros(max_new_tokens, dtype=np.int32)
        n = self.lib.loom_generate(
            self.ptr,
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(p),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            max_new_tokens,
            eos_id,
            1 if use_ema else 0,
        )
        return out[:n].tolist()

    def custom_stats(self, use_ema: bool = True) -> Dict:
        buf = np.zeros(62, dtype=np.float32)
        self.lib.loom_get_custom_stats(
            self.ptr, 1 if use_ema else 0, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        return {
            "tau": (float(buf[0]), float(buf[1]), float(buf[2])),
            "gamma": (float(buf[3]), float(buf[4]), float(buf[5])),
            "omega": (float(buf[6]), float(buf[7]), float(buf[8])),
            "kappa": (float(buf[9]), float(buf[10]), float(buf[11])),
            "dot_scale": [round(float(v), 2) for v in buf[12:16]],
            "dist_scale": [round(float(v), 2) for v in buf[16:20]],
            "rho": [round(float(v), 2) for v in buf[20:24]],
            "rho_sp": [round(float(v), 2) for v in buf[50:54]],
            "rho_mc": [round(float(v), 2) for v in buf[54:58]],
            "margin": [round(float(v), 2) for v in buf[58:62]],
            "quad": [round(float(v), 2) for v in buf[24:28]],
            "v_res": [[round(float(buf[28 + l * 2 + h]), 2) for h in range(2)] for l in range(5)],
            "mhc_mix": [round(float(v), 2) for v in buf[38:44]],
            "mhc_read": [round(float(v), 2) for v in buf[44:50]],
        }

    def _view(self, ptr_fn) -> np.ndarray:
        ptr = ptr_fn(self.ptr)
        return np.ctypeslib.as_array(ptr, shape=(self.n_params,))

    def _route_bal_view(self) -> np.ndarray:
        ptr = self.lib.loom_route_bal_ptr(self.ptr)
        return np.ctypeslib.as_array(ptr, shape=(6 * 24,))

    def save_checkpoint(self, path: str, metrics: Dict = None):
        """Self-contained checkpoint: ALL params + EMA shadow params + OrthoGrok state + route_bal + config + vocab + metrics."""
        np.savez(
            path,
            params=self._view(self.lib.loom_params_ptr).copy(),
            ema_params=self._view(self.lib.loom_ema_ptr).copy(),
            grok_ema=self._view(self.lib.loom_grok_ptr).copy(),
            opt_m=self._view(self.lib.loom_opt_m_ptr).copy(),
            opt_v=self._view(self.lib.loom_opt_v_ptr).copy(),
            route_bal=self._route_bal_view().copy(),
            step=np.int64(self.lib.loom_get_step(self.ptr)),
            lambda_l1=np.float32(self.lib.loom_get_lam(self.ptr)),
            config_json=np.array(json.dumps(self.CONFIG)),
            vocab_json=np.array(json.dumps(VOCAB)),
            metrics_json=np.array(json.dumps(metrics or {})),
        )

    def load_checkpoint(self, path: str) -> int:
        data = np.load(path, allow_pickle=False)
        self._view(self.lib.loom_params_ptr)[:] = data["params"]
        if "ema_params" in data:
            self._view(self.lib.loom_ema_ptr)[:] = data["ema_params"]
        else:
            self._view(self.lib.loom_ema_ptr)[:] = data["params"]
        self._view(self.lib.loom_grok_ptr)[:] = data["grok_ema"]
        self._view(self.lib.loom_opt_m_ptr)[:] = data["opt_m"]
        self._view(self.lib.loom_opt_v_ptr)[:] = data["opt_v"]
        if "route_bal" in data:
            self._route_bal_view()[:] = data["route_bal"]
        else:
            self._route_bal_view()[:] = 0.0
        step = int(data["step"])
        lam = float(data["lambda_l1"])
        self.lib.loom_set_state(self.ptr, step, lam)
        return step
