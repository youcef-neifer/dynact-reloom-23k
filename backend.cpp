// Modern C++26 Native AVX2/FMA + OpenMP Backend for Self-Routing DynActReLOOM + OrthoGrok
// Compile: g++-14 -std=c++26 -O3 -march=native -ffast-math -fopenmp -shared -fPIC backend.cpp -o _loom_backend.so

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <span>
#include <utility>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace loom {

// Compile-time architecture constants (enables full AVX2 unrolling & L1 cache residency)
inline constexpr int V = 87;
inline constexpr int D = 32;
inline constexpr int N_ATTN = 2;         // 2 alternating attention blocks: blk=0 (local/prev-tok), blk=1 (global induction/copy)
inline constexpr int H = 2;              // 2 wider heads per block!
inline constexpr int DH = D / H;         // 16 (2x wider Q/K/V + 8 RoPE frequency pairs!)
inline constexpr int E = 24;             // 24 sparse experts x 16 = 384 neurons (3x associative memory!)
inline constexpr int K_TOP = 3;          // Strict Top-3 active experts/token on ALL 6 loops (48 active neurons!)
inline constexpr int D_EXP = 16;
inline constexpr int M = E * D_EXP;      // 384 total neurons
inline constexpr int K_ACT = K_TOP * D_EXP; // 48 active neurons/token
inline constexpr int L = 6;
inline constexpr int P_ACT = 5;          // AdaptSH, SiLU, BiMul, Tanh, Gauss
inline constexpr int ACT_R = 2;          // Per-neuron factorized DynAct5 router rank
inline constexpr int NA_R  = 4;          // Cross-loop feedback rank
inline constexpr int NA_R_LOW = 2;       // Global broadcast rank alongside full-rank 16D per-neuron readout
inline constexpr int NA_ROLES = 2;       // 2 learned relative role logits (Attn, Bridge) with FFN=0 reference -> exact 3-way softmax
inline constexpr float NA_SHARP = 2.5f;  // Sharpness temperature for Tri-Role switching (prevents mushy 40/30/30 soup)
inline constexpr int FW_R  = 8;          // Delta-Rule fast-weight working memory key dim (2x orthogonal slots!)
inline constexpr int FW_D  = 16;         // Delta-Rule fast-weight working memory value dim (8x16=128 floats, L1-resident!)
inline constexpr int QKV_R = 2;          // Per-projection factorized Q/K/V modulation rank
inline constexpr int MTP_R = 8;          // Multi-Token Prediction low-rank bottleneck dim
inline constexpr int MAX_T = 128;
// C++26 P1383R2 constexpr <cmath>: exact compile-time transcendental constants
inline constexpr float INV_SQRT_DH = 1.0f / std::sqrt(static_cast<float>(DH));
inline constexpr float INV_SQRT_E  = 1.0f / std::sqrt(static_cast<float>(K_TOP));
inline constexpr float RES_SCALE   = 1.0f / std::sqrt(static_cast<float>(L));
inline constexpr float INV_SQRT_P  = 1.0f / std::sqrt(static_cast<float>(P_ACT));
static_assert(D % 8 == 0 && M % 8 == 0 && DH == 16 && FW_D == 16 && D_EXP == 16, "AVX2 vector width invariants");
inline constexpr float RMS_EPS     = 1e-6f;

// Flat parameter offsets
struct Layout {
    static constexpr int tok_emb          = 0;
    static constexpr int norm1            = tok_emb + V * D;          // per-loop FiLM RMSNorm1 [L, D]
    static constexpr int norm2            = norm1 + L * D;            // per-loop FiLM RMSNorm2 [L, D]
    static constexpr int norm_f           = norm2 + L * D;
    static constexpr int w_qkv            = norm_f + D;               // [N_ATTN, 3*D, D]
    static constexpr int w_proj           = w_qkv + N_ATTN * 3 * D * D; // [N_ATTN, D, D]
    static constexpr int conv_w0          = w_proj + N_ATTN * D * D;
    static constexpr int conv_w1          = conv_w0 + 3 * D;
    static constexpr int conv_w2          = conv_w1 + 3 * D;
    static constexpr int conv_gate        = conv_w2 + 3 * D;
    static constexpr int conv_loop_bias   = conv_gate + D;
    static constexpr int qkv_loop_mod     = conv_loop_bias + L;       // per-loop Q/K/V channel modulation [L, 3*D]
    static constexpr int qkv_dyn_u        = qkv_loop_mod + L * 3 * D; // per-input Q/K/V mod input proj [N_ATTN, QKV_R, D]
    static constexpr int qkv_dyn_v        = qkv_dyn_u + N_ATTN * QKV_R * D; // per-input Q/K/V mod loadings [N_ATTN, QKV_R, 3*D]
    static constexpr int q_norm           = qkv_dyn_v + N_ATTN * QKV_R * 3 * D; // [N_ATTN, DH]
    static constexpr int k_norm           = q_norm + N_ATTN * DH;     // [N_ATTN, DH]
    static constexpr int dot_loop_b       = k_norm + N_ATTN * DH;     // per-loop dot scale bias [L, H]
    static constexpr int dot_w            = dot_loop_b + L * H;       // per-block per-input dot scale proj [N_ATTN, H, D]
    static constexpr int dist_loop_b      = dot_w + N_ATTN * H * D;   // per-loop RBF dist bias [L, H]
    static constexpr int dist_w           = dist_loop_b + L * H;      // per-block per-input RBF dist proj [N_ATTN, H, D]
    static constexpr int log_alpha        = dist_w + N_ATTN * H * D;  // [N_ATTN, H]
    static constexpr int rel_bias         = log_alpha + N_ATTN * H;   // [N_ATTN, H, MAX_T]
    static constexpr int rho_loop_b       = rel_bias + N_ATTN * H * MAX_T; // per-loop 2-kernel attn logit [L, H]
    static constexpr int rho_w            = rho_loop_b + L * H;       // per-block per-input 2-kernel proj [N_ATTN, H, D]
    static constexpr int sparse_margin    = rho_w + N_ATTN * H * D;   // per-loop MaxCenteredSparse margin [L, H]
    static constexpr int sparse_quad      = sparse_margin + L * H;    // per-loop Sparse quad blend [L, H]
    static constexpr int attn_act_w       = sparse_quad + L * H;      // per-input attn shape proj [N_ATTN, H, 2, D]
    static constexpr int val_gate_w       = attn_act_w + N_ATTN * H * 2 * D; // [N_ATTN, H, D]
    static constexpr int val_gate_b       = val_gate_w + N_ATTN * H * D; // [N_ATTN, H]
    static constexpr int proj_loop_mod    = val_gate_b + N_ATTN * H;  // per-loop attn-out channel mod [L, D]
    static constexpr int proj_dyn_v       = proj_loop_mod + L * D;    // per-input attn-out channel mod [N_ATTN, QKV_R, D]
    static constexpr int v_res_logit      = proj_dyn_v + N_ATTN * QKV_R * D; // per-head ResFormer value residual [L, H]
    static constexpr int w1               = v_res_logit + L * H;
    static constexpr int w2               = w1 + E * D_EXP * D;
    static constexpr int sh_tau           = w2 + E * D_EXP * D;
    static constexpr int sh_gamma         = sh_tau + M;
    static constexpr int sh_omega         = sh_gamma + M;
    static constexpr int sh_kappa         = sh_omega + M;
    static constexpr int act_router       = sh_kappa + M;             // global per-input 5-primitive router [5, D]
    static constexpr int act_bias         = act_router + P_ACT * D;   // per-loop 5-primitive bias [L, 5]
    static constexpr int act_u            = act_bias + L * P_ACT;     // per-neuron router input proj [ACT_R, D]
    static constexpr int act_v            = act_u + ACT_R * D;        // per-neuron router loading [P_ACT, ACT_R, M]
    static constexpr int act_nb           = act_v + P_ACT * ACT_R * M;// per-neuron primitive bias [P_ACT, M]
    // NeuroAttn v3.1: Sharp Tri-Role Softmax + Full-Rank 16D Attn & Bridge Readout + 8x16 Delta-Rule STM (58,824 params!)
    static constexpr int na_router        = act_nb + P_ACT * M;       // [2, D] per-input Attn & Bridge role logits
    static constexpr int na_bias          = na_router + NA_ROLES * D; // [L, 2] per-loop Attn & Bridge role biases
    static constexpr int na_v             = na_bias + L * NA_ROLES;   // [2, ACT_R, M] per-neuron role loadings on c0,c1
    static constexpr int na_nb            = na_v + NA_ROLES * ACT_R * M; // [2, M] per-neuron role biases
    static constexpr int na_u             = na_nb + NA_ROLES * M;     // [D_EXP=16, D] FULL-RANK 16D attention projection!
    static constexpr int na_s             = na_u + D_EXP * D;         // [M] per-neuron direct 16D attention readout (zero-init)
    static constexpr int na_w             = na_s + M;                 // [NA_R_LOW=2, M] rank-2 global attention broadcast (zero-init)
    static constexpr int na_gamma         = na_w + NA_R_LOW * M;      // [M] Bridge bilinear FFNxAttn bind strength (zero-init)
    static constexpr int na_ab            = na_gamma + M;             // [P_ACT, M] retained tri-role -> primitive routing shift (zero-init)
    static constexpr int na_fb_v          = na_ab + P_ACT * M;        // [NA_R, D] cross-loop attention feedback into loop l+1 (zero-init)
    static constexpr int na_fb_br_v       = na_fb_v + NA_R * D;       // [NA_R, D] cross-loop bridge feedback into loop l+1 (zero-init)
    // Causal Delta-Rule Fast-Weight Working Memory (S_t in R^{8x16}) + Full-Rank 16D Bridge readout
    static constexpr int fw_k             = na_fb_br_v + NA_R * D;    // [FW_R=8, D] write key from attn_v
    static constexpr int fw_v             = fw_k + FW_R * D;          // [FW_D=16, D] write value from attn_v
    static constexpr int fw_q             = fw_v + FW_D * D;          // [FW_R=8, D] read query from x_cond
    static constexpr int fw_gate_w        = fw_q + FW_R * D;          // [2, D] decay lambda & write beta weights
    static constexpr int fw_gate_b        = fw_gate_w + 2 * D;        // [L, 2] per-loop decay & write biases
    static constexpr int fw_rot           = fw_gate_b + L * 2;        // [FW_D=16, FW_D=16] FULL-RANK 16x16 STM rotation!
    static constexpr int fw_u             = fw_rot + FW_D * FW_D;     // [NA_R_LOW=2, FW_D] rank-2 global STM broadcast
    static constexpr int na_br_s          = fw_u + NA_R_LOW * FW_D;   // [M] per-neuron direct 16D STM readout (zero-init)
    static constexpr int na_br_w          = na_br_s + M;              // [NA_R_LOW=2, M] rank-2 global STM broadcast (zero-init)
    static constexpr int loop_emb         = na_br_w + NA_R_LOW * M;
    // Cartesian Attention x FFN Product-Key Expert Router (E=24: Expert 0 shared + Top-2 of 1..23)
    static constexpr int exp_route_w      = loop_emb + L * D;         // [E, D] FFN/local expert router
    static constexpr int exp_route_attn   = exp_route_w + E * D;      // [E, D] Attention/prompt expert router (zero-init)
    static constexpr int exp_route_bind   = exp_route_attn + E * D;   // [E] bilinear FFNxAttn bind weight (zero-init)
    static constexpr int exp_route_bias   = exp_route_bind + E;       // [L, E] per-loop expert router bias
    static constexpr int halt_delta_scale = exp_route_bias + L * E;
    static constexpr int halt_bias        = halt_delta_scale + L;
    static constexpr int in_gate          = halt_bias + L;
    static constexpr int loop_mix         = in_gate + L;
    // mHC (n=2 Manifold-Constrained Hyper-Connections, Birkhoff doubly-stochastic) [+30 params]
    static constexpr int mhc_mix          = loop_mix + L * L;         // [L] doubly-stochastic stream mix logit
    static constexpr int mhc_pre          = mhc_mix + L;              // [L] stream read blend into block
    static constexpr int mhc_post         = mhc_pre + L;              // [L, 2] block write gates into s0, s1
    static constexpr int mhc_read         = mhc_post + L * 2;         // [L] stream readout blend into h_cand
    static constexpr int harv_s0_gate     = mhc_read + L;             // [L] learned per-loop w2->s0 protection: 1 - sig(g_l)*p_bridge (+6 params)
    static constexpr int mhc_read_w       = harv_s0_gate + L;         // [D] input-dependent per-token s0/s1 readout router (+32 params)
    // MTP-2 (Multi-Token Prediction t+1, t+2 training-only heads) [+1,024 params, 0 inference cost]
    static constexpr int mtp1_v           = mhc_read_w + D;           // [MTP_R, D]
    static constexpr int mtp1_u           = mtp1_v + MTP_R * D;       // [D, MTP_R]
    static constexpr int mtp2_v           = mtp1_u + D * MTP_R;       // [MTP_R, D]
    static constexpr int mtp2_u           = mtp2_v + MTP_R * D;       // [D, MTP_R]
    static constexpr int TOTAL            = mtp2_u + D * MTP_R;
};

// ---------------- AVX2 / FMA Micro-Kernels ----------------
inline float hsum256(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

[[gnu::always_inline]] inline void store_f16_8(uint16_t* __restrict dst, __m256 v) noexcept {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
}
[[gnu::always_inline]] inline __m256 load_f16_8(const uint16_t* __restrict src) noexcept {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src)));
}
[[gnu::always_inline]] inline float f16_to_f32(uint16_t h) noexcept {
    return _cvtsh_ss(h);
}

inline float dot32(const float* __restrict a, const float* __restrict b) noexcept {
    __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(a),      _mm256_loadu_ps(b));
    __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(a + 8),  _mm256_loadu_ps(b + 8));
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 16), _mm256_loadu_ps(b + 16), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 24), _mm256_loadu_ps(b + 24), s1);
    return hsum256(_mm256_add_ps(s0, s1));
}

// 4-row dot product against preloaded x0..x3 (hides FMA latency & amortizes x loads 4x!)
inline void dot32_4rows(const float* __restrict W, __m256 x0, __m256 x1, __m256 x2, __m256 x3,
                        float* __restrict out4) noexcept {
    __m256 r0 = _mm256_mul_ps(_mm256_loadu_ps(W),       x0);
    __m256 r1 = _mm256_mul_ps(_mm256_loadu_ps(W + 32),  x0);
    __m256 r2 = _mm256_mul_ps(_mm256_loadu_ps(W + 64),  x0);
    __m256 r3 = _mm256_mul_ps(_mm256_loadu_ps(W + 96),  x0);

    r0 = _mm256_fmadd_ps(_mm256_loadu_ps(W + 8),   x1, r0);
    r1 = _mm256_fmadd_ps(_mm256_loadu_ps(W + 40),  x1, r1);
    r2 = _mm256_fmadd_ps(_mm256_loadu_ps(W + 72),  x1, r2);
    r3 = _mm256_fmadd_ps(_mm256_loadu_ps(W + 104), x1, r3);

    r0 = _mm256_fmadd_ps(_mm256_loadu_ps(W + 16),  x2, r0);
    r1 = _mm256_fmadd_ps(_mm256_loadu_ps(W + 48),  x2, r1);
    r2 = _mm256_fmadd_ps(_mm256_loadu_ps(W + 80),  x2, r2);
    r3 = _mm256_fmadd_ps(_mm256_loadu_ps(W + 112), x2, r3);

    r0 = _mm256_fmadd_ps(_mm256_loadu_ps(W + 24),  x3, r0);
    r1 = _mm256_fmadd_ps(_mm256_loadu_ps(W + 56),  x3, r1);
    r2 = _mm256_fmadd_ps(_mm256_loadu_ps(W + 88),  x3, r2);
    r3 = _mm256_fmadd_ps(_mm256_loadu_ps(W + 120), x3, r3);

    // 4-way horizontal sum in one shot
    __m256 t0 = _mm256_hadd_ps(r0, r1);
    __m256 t1 = _mm256_hadd_ps(r2, r3);
    __m256 t2 = _mm256_hadd_ps(t0, t1); // [r0_lo, r1_lo, r2_lo, r3_lo | r0_hi, r1_hi, r2_hi, r3_hi]
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(t2), _mm256_extractf128_ps(t2, 1));
    _mm_storeu_ps(out4, sum);
}

inline void axpy32(float* __restrict y, const float* __restrict x, float s) noexcept {
    __m256 vs = _mm256_set1_ps(s);
    _mm256_storeu_ps(y,      _mm256_fmadd_ps(_mm256_loadu_ps(x),      vs, _mm256_loadu_ps(y)));
    _mm256_storeu_ps(y + 8,  _mm256_fmadd_ps(_mm256_loadu_ps(x + 8),  vs, _mm256_loadu_ps(y + 8)));
    _mm256_storeu_ps(y + 16, _mm256_fmadd_ps(_mm256_loadu_ps(x + 16), vs, _mm256_loadu_ps(y + 16)));
    _mm256_storeu_ps(y + 24, _mm256_fmadd_ps(_mm256_loadu_ps(x + 24), vs, _mm256_loadu_ps(y + 24)));
}

inline void axpy32_pre(float* __restrict y, __m256 x0, __m256 x1, __m256 x2, __m256 x3, float s) noexcept {
    __m256 vs = _mm256_set1_ps(s);
    _mm256_storeu_ps(y,      _mm256_fmadd_ps(x0, vs, _mm256_loadu_ps(y)));
    _mm256_storeu_ps(y + 8,  _mm256_fmadd_ps(x1, vs, _mm256_loadu_ps(y + 8)));
    _mm256_storeu_ps(y + 16, _mm256_fmadd_ps(x2, vs, _mm256_loadu_ps(y + 16)));
    _mm256_storeu_ps(y + 24, _mm256_fmadd_ps(x3, vs, _mm256_loadu_ps(y + 24)));
}

// 4-token x 2-row AVX2/FMA SGEMM: Y[t, r] = dot32(X[t], W[r])
// Uses 11 YMM registers (zero spills), amortizes W loads 4x and X loads 2x!
inline void gemm_nt_d32(const float* __restrict X, int ldX,
                        const float* __restrict W,
                        float* __restrict Y, int ldY,
                        int T, int Rows) noexcept {
    [[assume(T > 0 && T <= MAX_T)]];
    [[assume(Rows > 0)]];
    int t = 0;
    for (; t + 4 <= T; t += 4) {
        const float* x0 = X + (t + 0) * ldX;
        const float* x1 = X + (t + 1) * ldX;
        const float* x2 = X + (t + 2) * ldX;
        const float* x3 = X + (t + 3) * ldX;
        float* y0 = Y + (t + 0) * ldY;
        float* y1 = Y + (t + 1) * ldY;
        float* y2 = Y + (t + 2) * ldY;
        float* y3 = Y + (t + 3) * ldY;

        int r = 0;
        for (; r + 2 <= Rows; r += 2) {
            const float* wa = W + (r + 0) * 32;
            const float* wb = W + (r + 1) * 32;
            __m256 va = _mm256_loadu_ps(wa), vb = _mm256_loadu_ps(wb);
            __m256 vx;
            vx = _mm256_loadu_ps(x0); __m256 a0 = _mm256_mul_ps(vx, va), b0 = _mm256_mul_ps(vx, vb);
            vx = _mm256_loadu_ps(x1); __m256 a1 = _mm256_mul_ps(vx, va), b1 = _mm256_mul_ps(vx, vb);
            vx = _mm256_loadu_ps(x2); __m256 a2 = _mm256_mul_ps(vx, va), b2 = _mm256_mul_ps(vx, vb);
            vx = _mm256_loadu_ps(x3); __m256 a3 = _mm256_mul_ps(vx, va), b3 = _mm256_mul_ps(vx, vb);

            for (int k = 8; k < 32; k += 8) {
                va = _mm256_loadu_ps(wa + k);
                vb = _mm256_loadu_ps(wb + k);
                vx = _mm256_loadu_ps(x0 + k); a0 = _mm256_fmadd_ps(vx, va, a0); b0 = _mm256_fmadd_ps(vx, vb, b0);
                vx = _mm256_loadu_ps(x1 + k); a1 = _mm256_fmadd_ps(vx, va, a1); b1 = _mm256_fmadd_ps(vx, vb, b1);
                vx = _mm256_loadu_ps(x2 + k); a2 = _mm256_fmadd_ps(vx, va, a2); b2 = _mm256_fmadd_ps(vx, vb, b2);
                vx = _mm256_loadu_ps(x3 + k); a3 = _mm256_fmadd_ps(vx, va, a3); b3 = _mm256_fmadd_ps(vx, vb, b3);
            }
            // 4-way horizontal sums for row r and row r+1
            __m256 ta = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
            __m128 sa = _mm_add_ps(_mm256_castps256_ps128(ta), _mm256_extractf128_ps(ta, 1));
            __m256 tb = _mm256_hadd_ps(_mm256_hadd_ps(b0, b1), _mm256_hadd_ps(b2, b3));
            __m128 sb = _mm_add_ps(_mm256_castps256_ps128(tb), _mm256_extractf128_ps(tb, 1));
            alignas(16) float fa[4], fb[4];
            _mm_store_ps(fa, sa);
            _mm_store_ps(fb, sb);
            y0[r] = fa[0]; y0[r + 1] = fb[0];
            y1[r] = fa[1]; y1[r + 1] = fb[1];
            y2[r] = fa[2]; y2[r + 1] = fb[2];
            y3[r] = fa[3]; y3[r + 1] = fb[3];
        }
        for (; r < Rows; ++r) {
            const float* wa = W + r * 32;
            y0[r] = dot32(wa, x0);
            y1[r] = dot32(wa, x1);
            y2[r] = dot32(wa, x2);
            y3[r] = dot32(wa, x3);
        }
    }
    for (; t < T; ++t) {
        const float* xt = X + t * ldX;
        float* yt = Y + t * ldY;
        __m256 x0 = _mm256_loadu_ps(xt),      x1 = _mm256_loadu_ps(xt + 8);
        __m256 x2 = _mm256_loadu_ps(xt + 16), x3 = _mm256_loadu_ps(xt + 24);
        int r = 0;
        for (; r + 4 <= Rows; r += 4) dot32_4rows(W + r * 32, x0, x1, x2, x3, yt + r);
        for (; r < Rows; ++r) yt[r] = dot32(W + r * 32, xt);
    }
}

// 2-row outer, T-inner AVX2/FMA outer-product accumulation:
// G[r, 0..31] += sum_{t=0..T-1} S[t, r] * X[t, 0..31]
// Loads & stores G[r] ONCE per sequence instead of T times (26x less cache traffic)!
template <bool CheckZero = false>
inline void gemm_tn_d32_acc(float* __restrict G,
                            const float* __restrict S, int ldS,
                            const float* __restrict X, int ldX,
                            int T, int Rows) noexcept {
    int r = 0;
    for (; r + 4 <= Rows; r += 4) {
        float* g0 = G + (r + 0) * 32;
        float* g1 = G + (r + 1) * 32;
        float* g2 = G + (r + 2) * 32;
        float* g3 = G + (r + 3) * 32;
        // Half 0: cols 0..15 (8 accumulators + 2 X + 4 S = 14 YMM, zero spills!)
        __m256 a0 = _mm256_loadu_ps(g0),     a1 = _mm256_loadu_ps(g0 + 8);
        __m256 b0 = _mm256_loadu_ps(g1),     b1 = _mm256_loadu_ps(g1 + 8);
        __m256 c0 = _mm256_loadu_ps(g2),     c1 = _mm256_loadu_ps(g2 + 8);
        __m256 d0 = _mm256_loadu_ps(g3),     d1 = _mm256_loadu_ps(g3 + 8);
        for (int t = 0; t < T; ++t) {
            const float* st = S + t * ldS + r;
            const float* xt = X + t * ldX;
            __m256 x0 = _mm256_loadu_ps(xt), x1 = _mm256_loadu_ps(xt + 8);
            __m256 s0 = _mm256_set1_ps(st[0]), s1 = _mm256_set1_ps(st[1]);
            __m256 s2 = _mm256_set1_ps(st[2]), s3 = _mm256_set1_ps(st[3]);
            a0 = _mm256_fmadd_ps(x0, s0, a0); a1 = _mm256_fmadd_ps(x1, s0, a1);
            b0 = _mm256_fmadd_ps(x0, s1, b0); b1 = _mm256_fmadd_ps(x1, s1, b1);
            c0 = _mm256_fmadd_ps(x0, s2, c0); c1 = _mm256_fmadd_ps(x1, s2, c1);
            d0 = _mm256_fmadd_ps(x0, s3, d0); d1 = _mm256_fmadd_ps(x1, s3, d1);
        }
        _mm256_storeu_ps(g0, a0); _mm256_storeu_ps(g0 + 8, a1);
        _mm256_storeu_ps(g1, b0); _mm256_storeu_ps(g1 + 8, b1);
        _mm256_storeu_ps(g2, c0); _mm256_storeu_ps(g2 + 8, c1);
        _mm256_storeu_ps(g3, d0); _mm256_storeu_ps(g3 + 8, d1);

        // Half 1: cols 16..31
        a0 = _mm256_loadu_ps(g0 + 16); a1 = _mm256_loadu_ps(g0 + 24);
        b0 = _mm256_loadu_ps(g1 + 16); b1 = _mm256_loadu_ps(g1 + 24);
        c0 = _mm256_loadu_ps(g2 + 16); c1 = _mm256_loadu_ps(g2 + 24);
        d0 = _mm256_loadu_ps(g3 + 16); d1 = _mm256_loadu_ps(g3 + 24);
        for (int t = 0; t < T; ++t) {
            const float* st = S + t * ldS + r;
            const float* xt = X + t * ldX + 16;
            __m256 x0 = _mm256_loadu_ps(xt), x1 = _mm256_loadu_ps(xt + 8);
            __m256 s0 = _mm256_set1_ps(st[0]), s1 = _mm256_set1_ps(st[1]);
            __m256 s2 = _mm256_set1_ps(st[2]), s3 = _mm256_set1_ps(st[3]);
            a0 = _mm256_fmadd_ps(x0, s0, a0); a1 = _mm256_fmadd_ps(x1, s0, a1);
            b0 = _mm256_fmadd_ps(x0, s1, b0); b1 = _mm256_fmadd_ps(x1, s1, b1);
            c0 = _mm256_fmadd_ps(x0, s2, c0); c1 = _mm256_fmadd_ps(x1, s2, c1);
            d0 = _mm256_fmadd_ps(x0, s3, d0); d1 = _mm256_fmadd_ps(x1, s3, d1);
        }
        _mm256_storeu_ps(g0 + 16, a0); _mm256_storeu_ps(g0 + 24, a1);
        _mm256_storeu_ps(g1 + 16, b0); _mm256_storeu_ps(g1 + 24, b1);
        _mm256_storeu_ps(g2 + 16, c0); _mm256_storeu_ps(g2 + 24, c1);
        _mm256_storeu_ps(g3 + 16, d0); _mm256_storeu_ps(g3 + 24, d1);
    }
    for (; r < Rows; ++r) {
        float* ga = G + r * 32;
        __m256 a0 = _mm256_loadu_ps(ga),      a1 = _mm256_loadu_ps(ga + 8);
        __m256 a2 = _mm256_loadu_ps(ga + 16), a3 = _mm256_loadu_ps(ga + 24);
        for (int t = 0; t < T; ++t) {
            float sa = S[t * ldS + r];
            if constexpr (CheckZero) { if (sa == 0.0f) continue; }
            const float* xt = X + t * ldX;
            __m256 vsa = _mm256_set1_ps(sa);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xt),      vsa, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(xt + 8),  vsa, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(xt + 16), vsa, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(xt + 24), vsa, a3);
        }
        _mm256_storeu_ps(ga, a0);      _mm256_storeu_ps(ga + 8, a1);
        _mm256_storeu_ps(ga + 16, a2); _mm256_storeu_ps(ga + 24, a3);
    }
}

// 2-token blocked AVX2/FMA GEMM: Y[t, 0..31] (+)= sum_{k=0..K-1} A[t, k] * W[k, 0..31]
// Amortizes W[k] loads 2x across tokens with 14 YMM registers (zero spills)!
template <bool Accumulate = false, bool CheckZero = false>
inline void gemm_nn_d32_2t(const float* __restrict A, int ldA,
                           const float* __restrict W,
                           float* __restrict Y, int ldY,
                           int T, int K) noexcept {
    const __m256 vzero = _mm256_setzero_ps();
    int t = 0;
    for (; t + 2 <= T; t += 2) {
        const float* a0 = A + (t + 0) * ldA;
        const float* a1 = A + (t + 1) * ldA;
        float* y0 = Y + (t + 0) * ldY;
        float* y1 = Y + (t + 1) * ldY;
        __m256 c00 = Accumulate ? _mm256_loadu_ps(y0)      : vzero;
        __m256 c01 = Accumulate ? _mm256_loadu_ps(y0 + 8)  : vzero;
        __m256 c02 = Accumulate ? _mm256_loadu_ps(y0 + 16) : vzero;
        __m256 c03 = Accumulate ? _mm256_loadu_ps(y0 + 24) : vzero;
        __m256 c10 = Accumulate ? _mm256_loadu_ps(y1)      : vzero;
        __m256 c11 = Accumulate ? _mm256_loadu_ps(y1 + 8)  : vzero;
        __m256 c12 = Accumulate ? _mm256_loadu_ps(y1 + 16) : vzero;
        __m256 c13 = Accumulate ? _mm256_loadu_ps(y1 + 24) : vzero;

        for (int k = 0; k < K; ++k) {
            float s0 = a0[k], s1 = a1[k];
            if constexpr (CheckZero) {
                if (s0 == 0.0f && s1 == 0.0f) continue;
            }
            const float* wk = W + k * 32;
            __m256 w0 = _mm256_loadu_ps(wk),      w1 = _mm256_loadu_ps(wk + 8);
            __m256 w2 = _mm256_loadu_ps(wk + 16), w3 = _mm256_loadu_ps(wk + 24);
            __m256 vs0 = _mm256_set1_ps(s0);
            __m256 vs1 = _mm256_set1_ps(s1);
            c00 = _mm256_fmadd_ps(w0, vs0, c00); c01 = _mm256_fmadd_ps(w1, vs0, c01);
            c02 = _mm256_fmadd_ps(w2, vs0, c02); c03 = _mm256_fmadd_ps(w3, vs0, c03);
            c10 = _mm256_fmadd_ps(w0, vs1, c10); c11 = _mm256_fmadd_ps(w1, vs1, c11);
            c12 = _mm256_fmadd_ps(w2, vs1, c12); c13 = _mm256_fmadd_ps(w3, vs1, c13);
        }
        _mm256_storeu_ps(y0, c00);      _mm256_storeu_ps(y0 + 8, c01);
        _mm256_storeu_ps(y0 + 16, c02); _mm256_storeu_ps(y0 + 24, c03);
        _mm256_storeu_ps(y1, c10);      _mm256_storeu_ps(y1 + 8, c11);
        _mm256_storeu_ps(y1 + 16, c12); _mm256_storeu_ps(y1 + 24, c13);
    }
    for (; t < T; ++t) {
        const float* a0 = A + t * ldA;
        float* y0 = Y + t * ldY;
        __m256 c00 = Accumulate ? _mm256_loadu_ps(y0)      : vzero;
        __m256 c01 = Accumulate ? _mm256_loadu_ps(y0 + 8)  : vzero;
        __m256 c02 = Accumulate ? _mm256_loadu_ps(y0 + 16) : vzero;
        __m256 c03 = Accumulate ? _mm256_loadu_ps(y0 + 24) : vzero;
        for (int k = 0; k < K; ++k) {
            float s0 = a0[k];
            if constexpr (CheckZero) {
                if (s0 == 0.0f) continue;
            }
            const float* wk = W + k * 32;
            __m256 vs0 = _mm256_set1_ps(s0);
            c00 = _mm256_fmadd_ps(_mm256_loadu_ps(wk),      vs0, c00);
            c01 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 8),  vs0, c01);
            c02 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 16), vs0, c02);
            c03 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 24), vs0, c03);
        }
        _mm256_storeu_ps(y0, c00);      _mm256_storeu_ps(y0 + 8, c01);
        _mm256_storeu_ps(y0 + 16, c02); _mm256_storeu_ps(y0 + 24, c03);
    }
}

// Generic contiguous TwinCore-style [N_STRIPES, D, 8] vertical SIMD SGEMM (ZERO haddps, 8 FMA chains!)
template <int N_STRIPES>
inline void gemm_nt_stripe_d32(const float* __restrict X, int ldX,
                               const float (* __restrict W_stripe)[D][8],
                               float* __restrict Y, int ldY, int T) noexcept {
    int t = 0;
    for (; t + 4 <= T; t += 4) {
        const float* x0 = X + (t + 0) * ldX;
        const float* x1 = X + (t + 1) * ldX;
        const float* x2 = X + (t + 2) * ldX;
        const float* x3 = X + (t + 3) * ldX;
        float* y0 = Y + (t + 0) * ldY;
        float* y1 = Y + (t + 1) * ldY;
        float* y2 = Y + (t + 2) * ldY;
        float* y3 = Y + (t + 3) * ldY;
        int s = 0;
        for (; s + 2 <= N_STRIPES; s += 2) {
            const float (*w0s)[8] = W_stripe[s + 0];
            const float (*w1s)[8] = W_stripe[s + 1];
            __m256 w0 = _mm256_load_ps(w0s[0]), w1 = _mm256_load_ps(w1s[0]);
            __m256 vx;
            vx = _mm256_broadcast_ss(x0); __m256 c00 = _mm256_mul_ps(vx, w0), c01 = _mm256_mul_ps(vx, w1);
            vx = _mm256_broadcast_ss(x1); __m256 c10 = _mm256_mul_ps(vx, w0), c11 = _mm256_mul_ps(vx, w1);
            vx = _mm256_broadcast_ss(x2); __m256 c20 = _mm256_mul_ps(vx, w0), c21 = _mm256_mul_ps(vx, w1);
            vx = _mm256_broadcast_ss(x3); __m256 c30 = _mm256_mul_ps(vx, w0), c31 = _mm256_mul_ps(vx, w1);
            for (int k = 1; k < D; ++k) {
                w0 = _mm256_load_ps(w0s[k]); w1 = _mm256_load_ps(w1s[k]);
                vx = _mm256_broadcast_ss(x0 + k); c00 = _mm256_fmadd_ps(vx, w0, c00); c01 = _mm256_fmadd_ps(vx, w1, c01);
                vx = _mm256_broadcast_ss(x1 + k); c10 = _mm256_fmadd_ps(vx, w0, c10); c11 = _mm256_fmadd_ps(vx, w1, c11);
                vx = _mm256_broadcast_ss(x2 + k); c20 = _mm256_fmadd_ps(vx, w0, c20); c21 = _mm256_fmadd_ps(vx, w1, c21);
                vx = _mm256_broadcast_ss(x3 + k); c30 = _mm256_fmadd_ps(vx, w0, c30); c31 = _mm256_fmadd_ps(vx, w1, c31);
            }
            _mm256_storeu_ps(y0 + s * 8, c00); _mm256_storeu_ps(y0 + (s + 1) * 8, c01);
            _mm256_storeu_ps(y1 + s * 8, c10); _mm256_storeu_ps(y1 + (s + 1) * 8, c11);
            _mm256_storeu_ps(y2 + s * 8, c20); _mm256_storeu_ps(y2 + (s + 1) * 8, c21);
            _mm256_storeu_ps(y3 + s * 8, c30); _mm256_storeu_ps(y3 + (s + 1) * 8, c31);
        }
        if constexpr (N_STRIPES % 2 == 1) {
            const float (*w0s)[8] = W_stripe[s];
            __m256 w0 = _mm256_load_ps(w0s[0]);
            __m256 c0 = _mm256_mul_ps(_mm256_broadcast_ss(x0), w0);
            __m256 c1 = _mm256_mul_ps(_mm256_broadcast_ss(x1), w0);
            __m256 c2 = _mm256_mul_ps(_mm256_broadcast_ss(x2), w0);
            __m256 c3 = _mm256_mul_ps(_mm256_broadcast_ss(x3), w0);
            for (int k = 1; k < D; ++k) {
                w0 = _mm256_load_ps(w0s[k]);
                c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(x0 + k), w0, c0);
                c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(x1 + k), w0, c1);
                c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(x2 + k), w0, c2);
                c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(x3 + k), w0, c3);
            }
            _mm256_storeu_ps(y0 + s * 8, c0);
            _mm256_storeu_ps(y1 + s * 8, c1);
            _mm256_storeu_ps(y2 + s * 8, c2);
            _mm256_storeu_ps(y3 + s * 8, c3);
        }
    }
    for (; t < T; ++t) {
        const float* xt = X + t * ldX;
        float* yt = Y + t * ldY;
        int s = 0;
        for (; s + 2 <= N_STRIPES; s += 2) {
            const float (*w0s)[8] = W_stripe[s + 0];
            const float (*w1s)[8] = W_stripe[s + 1];
            __m256 vx = _mm256_broadcast_ss(xt);
            __m256 c0 = _mm256_mul_ps(vx, _mm256_load_ps(w0s[0]));
            __m256 c1 = _mm256_mul_ps(vx, _mm256_load_ps(w1s[0]));
            for (int k = 1; k < D; ++k) {
                vx = _mm256_broadcast_ss(xt + k);
                c0 = _mm256_fmadd_ps(vx, _mm256_load_ps(w0s[k]), c0);
                c1 = _mm256_fmadd_ps(vx, _mm256_load_ps(w1s[k]), c1);
            }
            _mm256_storeu_ps(yt + s * 8,       c0);
            _mm256_storeu_ps(yt + (s + 1) * 8, c1);
        }
        if constexpr (N_STRIPES % 2 == 1) {
            const float (*w0s)[8] = W_stripe[s];
            __m256 c0 = _mm256_mul_ps(_mm256_broadcast_ss(xt), _mm256_load_ps(w0s[0]));
            for (int k = 1; k < D; ++k) c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(xt + k), _mm256_load_ps(w0s[k]), c0);
            _mm256_storeu_ps(yt + s * 8, c0);
        }
    }
}

// TwinCore-style [2, D, 8] vertical SIMD SGEMM with indirect token indexing (ZERO haddps, ZERO memcpy!)
// 4 tokens x 16 outputs = 8 independent FMA chains in a single k=0..31 pass (11 YMM regs, 0 spills!)
inline void gemm_nt_stripe16_d32_idx(const float (* __restrict X)[D], const int16_t* __restrict tok,
                                     const float (* __restrict W_stripe)[D][8],
                                     float (* __restrict Y)[D_EXP], int cnt) noexcept {
    const float (*w0s)[8] = W_stripe[0];
    const float (*w1s)[8] = W_stripe[1];
    int i = 0;
    for (; i + 4 <= cnt; i += 4) {
        const float* x0 = X[tok[i + 0]];
        const float* x1 = X[tok[i + 1]];
        const float* x2 = X[tok[i + 2]];
        const float* x3 = X[tok[i + 3]];
        __m256 w0 = _mm256_load_ps(w0s[0]), w1 = _mm256_load_ps(w1s[0]);
        __m256 vx;
        vx = _mm256_broadcast_ss(x0); __m256 c00 = _mm256_mul_ps(vx, w0), c01 = _mm256_mul_ps(vx, w1);
        vx = _mm256_broadcast_ss(x1); __m256 c10 = _mm256_mul_ps(vx, w0), c11 = _mm256_mul_ps(vx, w1);
        vx = _mm256_broadcast_ss(x2); __m256 c20 = _mm256_mul_ps(vx, w0), c21 = _mm256_mul_ps(vx, w1);
        vx = _mm256_broadcast_ss(x3); __m256 c30 = _mm256_mul_ps(vx, w0), c31 = _mm256_mul_ps(vx, w1);
        for (int k = 1; k < D; ++k) {
            w0 = _mm256_load_ps(w0s[k]); w1 = _mm256_load_ps(w1s[k]);
            vx = _mm256_broadcast_ss(x0 + k); c00 = _mm256_fmadd_ps(vx, w0, c00); c01 = _mm256_fmadd_ps(vx, w1, c01);
            vx = _mm256_broadcast_ss(x1 + k); c10 = _mm256_fmadd_ps(vx, w0, c10); c11 = _mm256_fmadd_ps(vx, w1, c11);
            vx = _mm256_broadcast_ss(x2 + k); c20 = _mm256_fmadd_ps(vx, w0, c20); c21 = _mm256_fmadd_ps(vx, w1, c21);
            vx = _mm256_broadcast_ss(x3 + k); c30 = _mm256_fmadd_ps(vx, w0, c30); c31 = _mm256_fmadd_ps(vx, w1, c31);
        }
        _mm256_store_ps(Y[i + 0], c00); _mm256_store_ps(Y[i + 0] + 8, c01);
        _mm256_store_ps(Y[i + 1], c10); _mm256_store_ps(Y[i + 1] + 8, c11);
        _mm256_store_ps(Y[i + 2], c20); _mm256_store_ps(Y[i + 2] + 8, c21);
        _mm256_store_ps(Y[i + 3], c30); _mm256_store_ps(Y[i + 3] + 8, c31);
    }
    for (; i < cnt; ++i) {
        const float* xt = X[tok[i]];
        __m256 vx = _mm256_broadcast_ss(xt);
        __m256 c0 = _mm256_mul_ps(vx, _mm256_load_ps(w0s[0]));
        __m256 c1 = _mm256_mul_ps(vx, _mm256_load_ps(w1s[0]));
        for (int k = 1; k < D; ++k) {
            vx = _mm256_broadcast_ss(xt + k);
            c0 = _mm256_fmadd_ps(vx, _mm256_load_ps(w0s[k]), c0);
            c1 = _mm256_fmadd_ps(vx, _mm256_load_ps(w1s[k]), c1);
        }
        _mm256_store_ps(Y[i],     c0);
        _mm256_store_ps(Y[i] + 8, c1);
    }
}

// Single-pass fused dual-input vertical SIMD SGEMM: computes Y0=X0[tok]@W^T and Y1=X1[tok]@W^T loading W ONCE!
inline void gemm_nt_stripe16_d32_dual_idx(const float (* __restrict X0)[D], const float (* __restrict X1)[D],
                                          const int16_t* __restrict tok,
                                          const float (* __restrict W_stripe)[D][8],
                                          float (* __restrict Y0)[D_EXP], float (* __restrict Y1)[D_EXP],
                                          int cnt) noexcept {
    const float (*w0s)[8] = W_stripe[0];
    const float (*w1s)[8] = W_stripe[1];
    int i = 0;
    for (; i + 2 <= cnt; i += 2) {
        const int t0 = tok[i + 0], t1 = tok[i + 1];
        const float* a0 = X0[t0]; const float* b0 = X1[t0];
        const float* a1 = X0[t1]; const float* b1 = X1[t1];
        __m256 w0 = _mm256_load_ps(w0s[0]), w1 = _mm256_load_ps(w1s[0]);
        __m256 vx;
        vx = _mm256_broadcast_ss(a0); __m256 c00 = _mm256_mul_ps(vx, w0), c01 = _mm256_mul_ps(vx, w1);
        vx = _mm256_broadcast_ss(b0); __m256 d00 = _mm256_mul_ps(vx, w0), d01 = _mm256_mul_ps(vx, w1);
        vx = _mm256_broadcast_ss(a1); __m256 c10 = _mm256_mul_ps(vx, w0), c11 = _mm256_mul_ps(vx, w1);
        vx = _mm256_broadcast_ss(b1); __m256 d10 = _mm256_mul_ps(vx, w0), d11 = _mm256_mul_ps(vx, w1);
        for (int k = 1; k < D; ++k) {
            w0 = _mm256_load_ps(w0s[k]); w1 = _mm256_load_ps(w1s[k]);
            vx = _mm256_broadcast_ss(a0 + k); c00 = _mm256_fmadd_ps(vx, w0, c00); c01 = _mm256_fmadd_ps(vx, w1, c01);
            vx = _mm256_broadcast_ss(b0 + k); d00 = _mm256_fmadd_ps(vx, w0, d00); d01 = _mm256_fmadd_ps(vx, w1, d01);
            vx = _mm256_broadcast_ss(a1 + k); c10 = _mm256_fmadd_ps(vx, w0, c10); c11 = _mm256_fmadd_ps(vx, w1, c11);
            vx = _mm256_broadcast_ss(b1 + k); d10 = _mm256_fmadd_ps(vx, w0, d10); d11 = _mm256_fmadd_ps(vx, w1, d11);
        }
        _mm256_store_ps(Y0[i + 0], c00); _mm256_store_ps(Y0[i + 0] + 8, c01);
        _mm256_store_ps(Y1[i + 0], d00); _mm256_store_ps(Y1[i + 0] + 8, d01);
        _mm256_store_ps(Y0[i + 1], c10); _mm256_store_ps(Y0[i + 1] + 8, c11);
        _mm256_store_ps(Y1[i + 1], d10); _mm256_store_ps(Y1[i + 1] + 8, d11);
    }
    for (; i < cnt; ++i) {
        const int t0 = tok[i];
        const float* a0 = X0[t0]; const float* b0 = X1[t0];
        __m256 w0 = _mm256_load_ps(w0s[0]), w1 = _mm256_load_ps(w1s[0]);
        __m256 vx;
        vx = _mm256_broadcast_ss(a0); __m256 c0 = _mm256_mul_ps(vx, w0), c1 = _mm256_mul_ps(vx, w1);
        vx = _mm256_broadcast_ss(b0); __m256 d0 = _mm256_mul_ps(vx, w0), d1 = _mm256_mul_ps(vx, w1);
        for (int k = 1; k < D; ++k) {
            w0 = _mm256_load_ps(w0s[k]); w1 = _mm256_load_ps(w1s[k]);
            vx = _mm256_broadcast_ss(a0 + k); c0 = _mm256_fmadd_ps(vx, w0, c0); c1 = _mm256_fmadd_ps(vx, w1, c1);
            vx = _mm256_broadcast_ss(b0 + k); d0 = _mm256_fmadd_ps(vx, w0, d0); d1 = _mm256_fmadd_ps(vx, w1, d1);
        }
        _mm256_store_ps(Y0[i], c0); _mm256_store_ps(Y0[i] + 8, c1);
        _mm256_store_ps(Y1[i], d0); _mm256_store_ps(Y1[i] + 8, d1);
    }
}

// Zero-copy indexed 4-row register-blocked outer-product GEMM: G[0..15, 0..31] += S^T @ X[tok]
inline void gemm_tn_d32_acc_idx(float* __restrict G,
                                const float (* __restrict S)[D_EXP],
                                const float (* __restrict X)[D], const int16_t* __restrict tok,
                                int cnt) noexcept {
    for (int r = 0; r < D_EXP; r += 4) {
        float* g0 = G + (r + 0) * D;
        float* g1 = G + (r + 1) * D;
        float* g2 = G + (r + 2) * D;
        float* g3 = G + (r + 3) * D;
        __m256 a0 = _mm256_loadu_ps(g0), a1 = _mm256_loadu_ps(g0 + 8);
        __m256 b0 = _mm256_loadu_ps(g1), b1 = _mm256_loadu_ps(g1 + 8);
        __m256 c0 = _mm256_loadu_ps(g2), c1 = _mm256_loadu_ps(g2 + 8);
        __m256 d0 = _mm256_loadu_ps(g3), d1 = _mm256_loadu_ps(g3 + 8);
        for (int i = 0; i < cnt; ++i) {
            const float* st = S[i] + r;
            const float* xt = X[tok[i]];
            __m256 x0 = _mm256_loadu_ps(xt), x1 = _mm256_loadu_ps(xt + 8);
            __m256 s0 = _mm256_broadcast_ss(st + 0), s1 = _mm256_broadcast_ss(st + 1);
            __m256 s2 = _mm256_broadcast_ss(st + 2), s3 = _mm256_broadcast_ss(st + 3);
            a0 = _mm256_fmadd_ps(x0, s0, a0); a1 = _mm256_fmadd_ps(x1, s0, a1);
            b0 = _mm256_fmadd_ps(x0, s1, b0); b1 = _mm256_fmadd_ps(x1, s1, b1);
            c0 = _mm256_fmadd_ps(x0, s2, c0); c1 = _mm256_fmadd_ps(x1, s2, c1);
            d0 = _mm256_fmadd_ps(x0, s3, d0); d1 = _mm256_fmadd_ps(x1, s3, d1);
        }
        _mm256_storeu_ps(g0, a0); _mm256_storeu_ps(g0 + 8, a1);
        _mm256_storeu_ps(g1, b0); _mm256_storeu_ps(g1 + 8, b1);
        _mm256_storeu_ps(g2, c0); _mm256_storeu_ps(g2 + 8, c1);
        _mm256_storeu_ps(g3, d0); _mm256_storeu_ps(g3 + 8, d1);

        a0 = _mm256_loadu_ps(g0 + 16); a1 = _mm256_loadu_ps(g0 + 24);
        b0 = _mm256_loadu_ps(g1 + 16); b1 = _mm256_loadu_ps(g1 + 24);
        c0 = _mm256_loadu_ps(g2 + 16); c1 = _mm256_loadu_ps(g2 + 24);
        d0 = _mm256_loadu_ps(g3 + 16); d1 = _mm256_loadu_ps(g3 + 24);
        for (int i = 0; i < cnt; ++i) {
            const float* st = S[i] + r;
            const float* xt = X[tok[i]] + 16;
            __m256 x0 = _mm256_loadu_ps(xt), x1 = _mm256_loadu_ps(xt + 8);
            __m256 s0 = _mm256_broadcast_ss(st + 0), s1 = _mm256_broadcast_ss(st + 1);
            __m256 s2 = _mm256_broadcast_ss(st + 2), s3 = _mm256_broadcast_ss(st + 3);
            a0 = _mm256_fmadd_ps(x0, s0, a0); a1 = _mm256_fmadd_ps(x1, s0, a1);
            b0 = _mm256_fmadd_ps(x0, s1, b0); b1 = _mm256_fmadd_ps(x1, s1, b1);
            c0 = _mm256_fmadd_ps(x0, s2, c0); c1 = _mm256_fmadd_ps(x1, s2, c1);
            d0 = _mm256_fmadd_ps(x0, s3, d0); d1 = _mm256_fmadd_ps(x1, s3, d1);
        }
        _mm256_storeu_ps(g0 + 16, a0); _mm256_storeu_ps(g0 + 24, a1);
        _mm256_storeu_ps(g1 + 16, b0); _mm256_storeu_ps(g1 + 24, b1);
        _mm256_storeu_ps(g2 + 16, c0); _mm256_storeu_ps(g2 + 24, c1);
        _mm256_storeu_ps(g3 + 16, d0); _mm256_storeu_ps(g3 + 24, d1);
    }
}

// Single-pass fused dual outer-product GEMM for gw2: G += S0^T @ X0[tok] + S1^T @ X1[tok] (loads/stores gw2 ONCE!)
inline void gemm_tn_d32_acc_dual_idx(float* __restrict G,
                                     const float (* __restrict S0)[D_EXP], const float (* __restrict X0)[D],
                                     const float (* __restrict S1)[D_EXP], const float (* __restrict X1)[D],
                                     const int16_t* __restrict tok, int cnt) noexcept {
    for (int r = 0; r < D_EXP; r += 4) {
        float* g0 = G + (r + 0) * D;
        float* g1 = G + (r + 1) * D;
        float* g2 = G + (r + 2) * D;
        float* g3 = G + (r + 3) * D;
        for (int off = 0; off < D; off += 16) {
            __m256 a0 = _mm256_loadu_ps(g0 + off), a1 = _mm256_loadu_ps(g0 + off + 8);
            __m256 b0 = _mm256_loadu_ps(g1 + off), b1 = _mm256_loadu_ps(g1 + off + 8);
            __m256 c0 = _mm256_loadu_ps(g2 + off), c1 = _mm256_loadu_ps(g2 + off + 8);
            __m256 d0 = _mm256_loadu_ps(g3 + off), d1 = _mm256_loadu_ps(g3 + off + 8);
            for (int i = 0; i < cnt; ++i) {
                const int t = tok[i];
                const float* st0 = S0[i] + r;
                const float* xt0 = X0[t] + off;
                __m256 x0 = _mm256_loadu_ps(xt0), x1 = _mm256_loadu_ps(xt0 + 8);
                __m256 s0 = _mm256_broadcast_ss(st0 + 0), s1 = _mm256_broadcast_ss(st0 + 1);
                __m256 s2 = _mm256_broadcast_ss(st0 + 2), s3 = _mm256_broadcast_ss(st0 + 3);
                a0 = _mm256_fmadd_ps(x0, s0, a0); a1 = _mm256_fmadd_ps(x1, s0, a1);
                b0 = _mm256_fmadd_ps(x0, s1, b0); b1 = _mm256_fmadd_ps(x1, s1, b1);
                c0 = _mm256_fmadd_ps(x0, s2, c0); c1 = _mm256_fmadd_ps(x1, s2, c1);
                d0 = _mm256_fmadd_ps(x0, s3, d0); d1 = _mm256_fmadd_ps(x1, s3, d1);

                const float* st1 = S1[i] + r;
                const float* xt1 = X1[t] + off;
                x0 = _mm256_loadu_ps(xt1); x1 = _mm256_loadu_ps(xt1 + 8);
                s0 = _mm256_broadcast_ss(st1 + 0); s1 = _mm256_broadcast_ss(st1 + 1);
                s2 = _mm256_broadcast_ss(st1 + 2); s3 = _mm256_broadcast_ss(st1 + 3);
                a0 = _mm256_fmadd_ps(x0, s0, a0); a1 = _mm256_fmadd_ps(x1, s0, a1);
                b0 = _mm256_fmadd_ps(x0, s1, b0); b1 = _mm256_fmadd_ps(x1, s1, b1);
                c0 = _mm256_fmadd_ps(x0, s2, c0); c1 = _mm256_fmadd_ps(x1, s2, c1);
                d0 = _mm256_fmadd_ps(x0, s3, d0); d1 = _mm256_fmadd_ps(x1, s3, d1);
            }
            _mm256_storeu_ps(g0 + off, a0); _mm256_storeu_ps(g0 + off + 8, a1);
            _mm256_storeu_ps(g1 + off, b0); _mm256_storeu_ps(g1 + off + 8, b1);
            _mm256_storeu_ps(g2 + off, c0); _mm256_storeu_ps(g2 + off + 8, c1);
            _mm256_storeu_ps(g3 + off, d0); _mm256_storeu_ps(g3 + off + 8, d1);
        }
    }
}

// Zero-copy indexed 2-token blocked GEMM: Y[tok[i], 0..31] (+)= A[i, 0..15] @ W[0..15, 0..31]
template <bool Accumulate>
inline void gemm_nn_d32_2t_idx(const float (* __restrict A)[D_EXP],
                               const float* __restrict W,
                               float (* __restrict Y)[D], const int16_t* __restrict tok,
                               int cnt) noexcept {
    const __m256 vzero = _mm256_setzero_ps();
    int i = 0;
    for (; i + 2 <= cnt; i += 2) {
        const float* a0 = A[i + 0];
        const float* a1 = A[i + 1];
        float* y0 = Y[tok[i + 0]];
        float* y1 = Y[tok[i + 1]];
        __m256 c00 = Accumulate ? _mm256_loadu_ps(y0)      : vzero;
        __m256 c01 = Accumulate ? _mm256_loadu_ps(y0 + 8)  : vzero;
        __m256 c02 = Accumulate ? _mm256_loadu_ps(y0 + 16) : vzero;
        __m256 c03 = Accumulate ? _mm256_loadu_ps(y0 + 24) : vzero;
        __m256 c10 = Accumulate ? _mm256_loadu_ps(y1)      : vzero;
        __m256 c11 = Accumulate ? _mm256_loadu_ps(y1 + 8)  : vzero;
        __m256 c12 = Accumulate ? _mm256_loadu_ps(y1 + 16) : vzero;
        __m256 c13 = Accumulate ? _mm256_loadu_ps(y1 + 24) : vzero;
        for (int k = 0; k < D_EXP; ++k) {
            const float* wk = W + k * D;
            __m256 w0 = _mm256_loadu_ps(wk),      w1 = _mm256_loadu_ps(wk + 8);
            __m256 w2 = _mm256_loadu_ps(wk + 16), w3 = _mm256_loadu_ps(wk + 24);
            __m256 vs0 = _mm256_broadcast_ss(a0 + k);
            __m256 vs1 = _mm256_broadcast_ss(a1 + k);
            c00 = _mm256_fmadd_ps(w0, vs0, c00); c01 = _mm256_fmadd_ps(w1, vs0, c01);
            c02 = _mm256_fmadd_ps(w2, vs0, c02); c03 = _mm256_fmadd_ps(w3, vs0, c03);
            c10 = _mm256_fmadd_ps(w0, vs1, c10); c11 = _mm256_fmadd_ps(w1, vs1, c11);
            c12 = _mm256_fmadd_ps(w2, vs1, c12); c13 = _mm256_fmadd_ps(w3, vs1, c13);
        }
        _mm256_storeu_ps(y0, c00);      _mm256_storeu_ps(y0 + 8, c01);
        _mm256_storeu_ps(y0 + 16, c02); _mm256_storeu_ps(y0 + 24, c03);
        _mm256_storeu_ps(y1, c10);      _mm256_storeu_ps(y1 + 8, c11);
        _mm256_storeu_ps(y1 + 16, c12); _mm256_storeu_ps(y1 + 24, c13);
    }
    for (; i < cnt; ++i) {
        const float* a0 = A[i];
        float* y0 = Y[tok[i]];
        __m256 c00 = Accumulate ? _mm256_loadu_ps(y0)      : vzero;
        __m256 c01 = Accumulate ? _mm256_loadu_ps(y0 + 8)  : vzero;
        __m256 c02 = Accumulate ? _mm256_loadu_ps(y0 + 16) : vzero;
        __m256 c03 = Accumulate ? _mm256_loadu_ps(y0 + 24) : vzero;
        for (int k = 0; k < D_EXP; ++k) {
            const float* wk = W + k * D;
            __m256 vs0 = _mm256_broadcast_ss(a0 + k);
            c00 = _mm256_fmadd_ps(_mm256_loadu_ps(wk),      vs0, c00);
            c01 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 8),  vs0, c01);
            c02 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 16), vs0, c02);
            c03 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 24), vs0, c03);
        }
        _mm256_storeu_ps(y0, c00);      _mm256_storeu_ps(y0 + 8, c01);
        _mm256_storeu_ps(y0 + 16, c02); _mm256_storeu_ps(y0 + 24, c03);
    }
}

// Single-pass fused dual-output GEMM: Y0[tok[i]] (+)= A0[i]@W and Y1[tok[i]] (+)= A1[i]@W loading W ONCE!
template <bool Accumulate>
inline void gemm_nn_d32_dual_idx(const float (* __restrict A0)[D_EXP], const float (* __restrict A1)[D_EXP],
                                 const float* __restrict W,
                                 float (* __restrict Y0)[D], float (* __restrict Y1)[D],
                                 const int16_t* __restrict tok, int cnt) noexcept {
    const __m256 vzero = _mm256_setzero_ps();
    for (int i = 0; i < cnt; ++i) {
        const int t = tok[i];
        const float* a0 = A0[i];
        const float* a1 = A1[i];
        float* y0 = Y0[t];
        float* y1 = Y1[t];
        __m256 c00 = Accumulate ? _mm256_loadu_ps(y0)      : vzero;
        __m256 c01 = Accumulate ? _mm256_loadu_ps(y0 + 8)  : vzero;
        __m256 c02 = Accumulate ? _mm256_loadu_ps(y0 + 16) : vzero;
        __m256 c03 = Accumulate ? _mm256_loadu_ps(y0 + 24) : vzero;
        __m256 c10 = Accumulate ? _mm256_loadu_ps(y1)      : vzero;
        __m256 c11 = Accumulate ? _mm256_loadu_ps(y1 + 8)  : vzero;
        __m256 c12 = Accumulate ? _mm256_loadu_ps(y1 + 16) : vzero;
        __m256 c13 = Accumulate ? _mm256_loadu_ps(y1 + 24) : vzero;
        for (int k = 0; k < D_EXP; ++k) {
            const float* wk = W + k * D;
            __m256 w0 = _mm256_loadu_ps(wk),      w1 = _mm256_loadu_ps(wk + 8);
            __m256 w2 = _mm256_loadu_ps(wk + 16), w3 = _mm256_loadu_ps(wk + 24);
            __m256 vs0 = _mm256_broadcast_ss(a0 + k);
            __m256 vs1 = _mm256_broadcast_ss(a1 + k);
            c00 = _mm256_fmadd_ps(w0, vs0, c00); c01 = _mm256_fmadd_ps(w1, vs0, c01);
            c02 = _mm256_fmadd_ps(w2, vs0, c02); c03 = _mm256_fmadd_ps(w3, vs0, c03);
            c10 = _mm256_fmadd_ps(w0, vs1, c10); c11 = _mm256_fmadd_ps(w1, vs1, c11);
            c12 = _mm256_fmadd_ps(w2, vs1, c12); c13 = _mm256_fmadd_ps(w3, vs1, c13);
        }
        _mm256_storeu_ps(y0, c00);      _mm256_storeu_ps(y0 + 8, c01);
        _mm256_storeu_ps(y0 + 16, c02); _mm256_storeu_ps(y0 + 24, c03);
        _mm256_storeu_ps(y1, c10);      _mm256_storeu_ps(y1 + 8, c11);
        _mm256_storeu_ps(y1 + 16, c12); _mm256_storeu_ps(y1 + 24, c13);
    }
}

// Expert-block-sparse 2-token AVX2/FMA MoE down-projection:
// Skips whole 24-row inactive experts with 1 branch per expert (cuts FLOPs ~55% at k_t=3.4/8!)
inline void moe_w2_fwd_sparse(const float* __restrict ZG, const float (*gates)[E],
                              const float* __restrict W2, float (*out)[D], int T) noexcept {
    const __m256 vzero = _mm256_setzero_ps();
    int t = 0;
    for (; t + 2 <= T; t += 2) {
        const float* a0 = ZG + (t + 0) * M;
        const float* a1 = ZG + (t + 1) * M;
        __m256 c00 = vzero, c01 = vzero, c02 = vzero, c03 = vzero;
        __m256 c10 = vzero, c11 = vzero, c12 = vzero, c13 = vzero;
        for (int e = 0; e < E; ++e) {
            bool act0 = (gates[t + 0][e] > 0.0f);
            bool act1 = (gates[t + 1][e] > 0.0f);
            if (!act0 && !act1) continue;
            int base = e * D_EXP;
            if (act0 && act1) {
                for (int k = base; k < base + D_EXP; ++k) {
                    const float* wk = W2 + k * 32;
                    __m256 w0 = _mm256_loadu_ps(wk),      w1 = _mm256_loadu_ps(wk + 8);
                    __m256 w2 = _mm256_loadu_ps(wk + 16), w3 = _mm256_loadu_ps(wk + 24);
                    __m256 vs0 = _mm256_set1_ps(a0[k]);
                    __m256 vs1 = _mm256_set1_ps(a1[k]);
                    c00 = _mm256_fmadd_ps(w0, vs0, c00); c01 = _mm256_fmadd_ps(w1, vs0, c01);
                    c02 = _mm256_fmadd_ps(w2, vs0, c02); c03 = _mm256_fmadd_ps(w3, vs0, c03);
                    c10 = _mm256_fmadd_ps(w0, vs1, c10); c11 = _mm256_fmadd_ps(w1, vs1, c11);
                    c12 = _mm256_fmadd_ps(w2, vs1, c12); c13 = _mm256_fmadd_ps(w3, vs1, c13);
                }
            } else if (act0) {
                for (int k = base; k < base + D_EXP; ++k) {
                    const float* wk = W2 + k * 32;
                    __m256 vs0 = _mm256_set1_ps(a0[k]);
                    c00 = _mm256_fmadd_ps(_mm256_loadu_ps(wk),      vs0, c00);
                    c01 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 8),  vs0, c01);
                    c02 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 16), vs0, c02);
                    c03 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 24), vs0, c03);
                }
            } else {
                for (int k = base; k < base + D_EXP; ++k) {
                    const float* wk = W2 + k * 32;
                    __m256 vs1 = _mm256_set1_ps(a1[k]);
                    c10 = _mm256_fmadd_ps(_mm256_loadu_ps(wk),      vs1, c10);
                    c11 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 8),  vs1, c11);
                    c12 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 16), vs1, c12);
                    c13 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 24), vs1, c13);
                }
            }
        }
        _mm256_storeu_ps(out[t + 0], c00);      _mm256_storeu_ps(out[t + 0] + 8, c01);
        _mm256_storeu_ps(out[t + 0] + 16, c02); _mm256_storeu_ps(out[t + 0] + 24, c03);
        _mm256_storeu_ps(out[t + 1], c10);      _mm256_storeu_ps(out[t + 1] + 8, c11);
        _mm256_storeu_ps(out[t + 1] + 16, c12); _mm256_storeu_ps(out[t + 1] + 24, c13);
    }
    if (t < T) {
        const float* a0 = ZG + t * M;
        __m256 c00 = vzero, c01 = vzero, c02 = vzero, c03 = vzero;
        for (int e = 0; e < E; ++e) {
            if (gates[t][e] <= 0.0f) continue;
            int base = e * D_EXP;
            for (int k = base; k < base + D_EXP; ++k) {
                const float* wk = W2 + k * 32;
                __m256 vs0 = _mm256_set1_ps(a0[k]);
                c00 = _mm256_fmadd_ps(_mm256_loadu_ps(wk),      vs0, c00);
                c01 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 8),  vs0, c01);
                c02 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 16), vs0, c02);
                c03 = _mm256_fmadd_ps(_mm256_loadu_ps(wk + 24), vs0, c03);
            }
        }
        _mm256_storeu_ps(out[t], c00);      _mm256_storeu_ps(out[t] + 8, c01);
        _mm256_storeu_ps(out[t] + 16, c02); _mm256_storeu_ps(out[t] + 24, c03);
    }
}

// Expert-block-sparse 2-row outer AVX2/FMA gw2 accumulation:
// Gathers active token indices once per expert -> branchless FMA over only ~42% active tokens!
inline void moe_gw2_bwd_sparse(float* __restrict GW2, const float* __restrict ZG,
                               const float (*gates)[E], const float (*d_moe)[D], int T) noexcept {
    int act_t[MAX_T];
    for (int e = 0; e < E; ++e) {
        int n_act = 0;
        for (int t = 0; t < T; ++t) {
            if (gates[t][e] > 0.0f) act_t[n_act++] = t;
        }
        if (n_act == 0) continue;
        int base = e * D_EXP;
        for (int k = 0; k < D_EXP; k += 2) {
            int r = base + k;
            float* ga = GW2 + (r + 0) * 32;
            float* gb = GW2 + (r + 1) * 32;
            __m256 a0 = _mm256_loadu_ps(ga),      a1 = _mm256_loadu_ps(ga + 8);
            __m256 a2 = _mm256_loadu_ps(ga + 16), a3 = _mm256_loadu_ps(ga + 24);
            __m256 b0 = _mm256_loadu_ps(gb),      b1 = _mm256_loadu_ps(gb + 8);
            __m256 b2 = _mm256_loadu_ps(gb + 16), b3 = _mm256_loadu_ps(gb + 24);
            for (int ia = 0; ia < n_act; ++ia) {
                int t = act_t[ia];
                const float* xt = d_moe[t];
                __m256 x0 = _mm256_loadu_ps(xt),      x1 = _mm256_loadu_ps(xt + 8);
                __m256 x2 = _mm256_loadu_ps(xt + 16), x3 = _mm256_loadu_ps(xt + 24);
                __m256 vsa = _mm256_set1_ps(ZG[t * M + r]);
                __m256 vsb = _mm256_set1_ps(ZG[t * M + r + 1]);
                a0 = _mm256_fmadd_ps(x0, vsa, a0); a1 = _mm256_fmadd_ps(x1, vsa, a1);
                a2 = _mm256_fmadd_ps(x2, vsa, a2); a3 = _mm256_fmadd_ps(x3, vsa, a3);
                b0 = _mm256_fmadd_ps(x0, vsb, b0); b1 = _mm256_fmadd_ps(x1, vsb, b1);
                b2 = _mm256_fmadd_ps(x2, vsb, b2); b3 = _mm256_fmadd_ps(x3, vsb, b3);
            }
            _mm256_storeu_ps(ga, a0);      _mm256_storeu_ps(ga + 8, a1);
            _mm256_storeu_ps(ga + 16, a2); _mm256_storeu_ps(ga + 24, a3);
            _mm256_storeu_ps(gb, b0);      _mm256_storeu_ps(gb + 8, b1);
            _mm256_storeu_ps(gb + 16, b2); _mm256_storeu_ps(gb + 24, b3);
        }
    }
}

inline float dot8(const float* __restrict a, const float* __restrict b) noexcept {
    return hsum256(_mm256_mul_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b)));
}

inline void axpy8(float* __restrict y, const float* __restrict x, float s) noexcept {
    __m256 vs = _mm256_set1_ps(s);
    _mm256_storeu_ps(y, _mm256_fmadd_ps(_mm256_loadu_ps(x), vs, _mm256_loadu_ps(y)));
}

// 8-wide AVX2 fast_exp (degree-4 polynomial, accurate to <1e-4 on [-20, 20])
inline __m256 fast_exp8(__m256 x) noexcept {
    x = _mm256_max_ps(_mm256_set1_ps(-20.0f), _mm256_min_ps(_mm256_set1_ps(20.0f), x));
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2   = _mm256_set1_ps(0.6931471805599453f);
    __m256 fk = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r  = _mm256_fnmadd_ps(fk, ln2, x);
    __m256 p  = _mm256_fmadd_ps(r, _mm256_set1_ps(0.041666668f), _mm256_set1_ps(0.16666667f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f));
    __m256i ki = _mm256_add_epi32(_mm256_cvtps_epi32(fk), _mm256_set1_epi32(127));
    __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
    return _mm256_mul_ps(p, pow2k);
}

inline __m256 fast_rcp8(__m256 x) noexcept {
    __m256 r = _mm256_rcp_ps(x);
    return _mm256_mul_ps(r, _mm256_fnmadd_ps(x, r, _mm256_set1_ps(2.0f)));
}

// Fast exp8 for guaranteed non-positive inputs (x <= 0): skips upper clamp + degree-3 poly (<3e-4 error)
inline __m256 fast_exp8_neg(__m256 x) noexcept {
    x = _mm256_max_ps(_mm256_set1_ps(-20.0f), x);
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2   = _mm256_set1_ps(0.6931471805599453f);
    __m256 fk = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r  = _mm256_fnmadd_ps(fk, ln2, x);
    __m256 p  = _mm256_fmadd_ps(r, _mm256_set1_ps(0.16666667f), _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f));
    __m256i ki = _mm256_add_epi32(_mm256_cvtps_epi32(fk), _mm256_set1_epi32(127));
    __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
    return _mm256_mul_ps(p, pow2k);
}

inline __m256 fast_sigmoid8(__m256 x) noexcept {
    __m256 one = _mm256_set1_ps(1.0f);
    return _mm256_rcp_ps(_mm256_add_ps(one, fast_exp8(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}

// Exact algebraic identity: tanh(z) = (2s - 1) / (1 - 2s(1-s)) where s = sigmoid(z) (zero exp!)
inline __m256 fast_tanh_from_sig8(__m256 vsig) noexcept {
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_two = _mm256_set1_ps(2.0f);
    __m256 num = _mm256_fmsub_ps(v_two, vsig, v_one);
    __m256 den = _mm256_fnmadd_ps(v_two, _mm256_mul_ps(vsig, _mm256_sub_ps(v_one, vsig)), v_one);
    return _mm256_mul_ps(num, fast_rcp8(den));
}

// Direct Padé rational tanh8 (zero exp, zero int-cvt, max err < 2e-5 on R, ~2.2x faster than tanh_from_sig(sigmoid))
inline __m256 fast_tanh8(__m256 x) noexcept {
    x = _mm256_max_ps(_mm256_set1_ps(-5.0f), _mm256_min_ps(_mm256_set1_ps(5.0f), x));
    __m256 x2 = _mm256_mul_ps(x, x);
    __m256 num = _mm256_fmadd_ps(x2, _mm256_fmadd_ps(x2, _mm256_add_ps(_mm256_set1_ps(378.0f), x2), _mm256_set1_ps(17325.0f)), _mm256_set1_ps(135135.0f));
    __m256 den = _mm256_fmadd_ps(x2, _mm256_fmadd_ps(x2, _mm256_fmadd_ps(x2, _mm256_set1_ps(28.0f), _mm256_set1_ps(3150.0f)), _mm256_set1_ps(62370.0f)), _mm256_set1_ps(135135.0f));
    return _mm256_mul_ps(_mm256_mul_ps(x, num), fast_rcp8(den));
}

// 8-wide AVX2 fast_sin only (half the ops of fast_sincos8 for forward pass)
inline __m256 fast_sin8(__m256 x) noexcept {
    const __m256 inv_2pi = _mm256_set1_ps(0.15915494309189535f);
    const __m256 two_pi  = _mm256_set1_ps(6.2831853071795865f);
    const __m256 pi      = _mm256_set1_ps(3.1415926535897932f);
    const __m256 half_pi = _mm256_set1_ps(1.5707963267948966f);
    const __m256 neg_hpi = _mm256_set1_ps(-1.5707963267948966f);
    const __m256 neg_pi  = _mm256_set1_ps(-3.1415926535897932f);
    __m256 fk = _mm256_round_ps(_mm256_mul_ps(x, inv_2pi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r  = _mm256_fnmadd_ps(fk, two_pi, x);
    __m256 m_hi = _mm256_cmp_ps(r, half_pi, _CMP_GT_OQ);
    __m256 m_lo = _mm256_cmp_ps(r, neg_hpi, _CMP_LT_OQ);
    r = _mm256_blendv_ps(r, _mm256_sub_ps(pi, r), m_hi);
    r = _mm256_blendv_ps(r, _mm256_sub_ps(neg_pi, r), m_lo);
    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 sp = _mm256_fmadd_ps(r2, _mm256_set1_ps(-0.0001984127f), _mm256_set1_ps(0.0083333338f));
    sp = _mm256_fmadd_ps(r2, sp, _mm256_set1_ps(-0.16666667f));
    sp = _mm256_fmadd_ps(r2, sp, _mm256_set1_ps(1.0f));
    return _mm256_mul_ps(r, sp);
}

// 8-wide AVX2 fast_sincos (accurate to <5e-4)
inline void fast_sincos8(__m256 x, __m256& s, __m256& c) noexcept {
    const __m256 inv_2pi = _mm256_set1_ps(0.15915494309189535f);
    const __m256 two_pi  = _mm256_set1_ps(6.2831853071795865f);
    const __m256 pi      = _mm256_set1_ps(3.1415926535897932f);
    const __m256 half_pi = _mm256_set1_ps(1.5707963267948966f);
    const __m256 neg_hpi = _mm256_set1_ps(-1.5707963267948966f);
    const __m256 neg_pi  = _mm256_set1_ps(-3.1415926535897932f);

    __m256 fk = _mm256_round_ps(_mm256_mul_ps(x, inv_2pi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r  = _mm256_fnmadd_ps(fk, two_pi, x);

    __m256 m_hi = _mm256_cmp_ps(r, half_pi, _CMP_GT_OQ);
    __m256 m_lo = _mm256_cmp_ps(r, neg_hpi, _CMP_LT_OQ);
    r = _mm256_blendv_ps(r, _mm256_sub_ps(pi, r), m_hi);
    r = _mm256_blendv_ps(r, _mm256_sub_ps(neg_pi, r), m_lo);
    __m256 sign_c = _mm256_blendv_ps(_mm256_set1_ps(1.0f), _mm256_set1_ps(-1.0f), _mm256_or_ps(m_hi, m_lo));

    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 sp = _mm256_fmadd_ps(r2, _mm256_set1_ps(-0.0001984127f), _mm256_set1_ps(0.0083333338f));
    sp = _mm256_fmadd_ps(r2, sp, _mm256_set1_ps(-0.16666667f));
    sp = _mm256_fmadd_ps(r2, sp, _mm256_set1_ps(1.0f));
    s = _mm256_mul_ps(r, sp);

    __m256 cp = _mm256_fmadd_ps(r2, _mm256_set1_ps(-0.0013888889f), _mm256_set1_ps(0.041666668f));
    cp = _mm256_fmadd_ps(r2, cp, _mm256_set1_ps(-0.5f));
    cp = _mm256_fmadd_ps(r2, cp, _mm256_set1_ps(1.0f));
    c = _mm256_mul_ps(sign_c, cp);
}

// Fast branchless scalar exp(x) accurate to <1e-4 for x in [-20, 20]
inline float fast_exp(float x) noexcept {
    x = x < -20.0f ? -20.0f : (x > 20.0f ? 20.0f : x);
    constexpr float log2e = 1.4426950408889634f;
    constexpr float ln2   = 0.6931471805599453f;
    float fx = x * log2e;
    int k = static_cast<int>(fx >= 0.0f ? (fx + 0.5f) : (fx - 0.5f));
    float r = x - static_cast<float>(k) * ln2;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.041666668f)));
    const uint32_t bits = static_cast<uint32_t>(k + 127) << 23;
    return p * std::bit_cast<float>(bits);
}

inline float fast_sigmoid(float x) noexcept { return 1.0f / (1.0f + fast_exp(-x)); }
inline float fast_log(float x) noexcept {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    int e = static_cast<int>((bits >> 23) & 0xFF) - 127;
    bits = (bits & 0x007FFFFFu) | 0x3F800000u;
    float m;
    std::memcpy(&m, &bits, sizeof(float));
    float y = m - 1.0f;
    float p = y * (0.9999964239f + y * (-0.4998741238f + y * (0.3317990258f + y * (-0.2407338084f + y * 0.1676540711f))));
    return static_cast<float>(e) * 0.6931471805599453f + p;
}
inline float fast_softplus(float x) noexcept {
    if (x > 15.0f) return x;
    if (x < -15.0f) return fast_exp(x);
    return fast_log(1.0f + fast_exp(x));
}

inline void rmsnorm_fwd32(const float* __restrict x, const float* __restrict w,
                          float* __restrict y, float& inv_rms) noexcept {
    __m256 x0 = _mm256_loadu_ps(x),      x1 = _mm256_loadu_ps(x + 8);
    __m256 x2 = _mm256_loadu_ps(x + 16), x3 = _mm256_loadu_ps(x + 24);
    __m256 s0 = _mm256_fmadd_ps(x2, x2, _mm256_mul_ps(x0, x0));
    __m256 s1 = _mm256_fmadd_ps(x3, x3, _mm256_mul_ps(x1, x1));
    float ss = hsum256(_mm256_add_ps(s0, s1));
    inv_rms = 1.0f / std::sqrt(ss * (1.0f / 32.0f) + RMS_EPS);
    __m256 vi = _mm256_set1_ps(inv_rms);
    _mm256_storeu_ps(y,      _mm256_mul_ps(_mm256_mul_ps(x0, vi), _mm256_loadu_ps(w)));
    _mm256_storeu_ps(y + 8,  _mm256_mul_ps(_mm256_mul_ps(x1, vi), _mm256_loadu_ps(w + 8)));
    _mm256_storeu_ps(y + 16, _mm256_mul_ps(_mm256_mul_ps(x2, vi), _mm256_loadu_ps(w + 16)));
    _mm256_storeu_ps(y + 24, _mm256_mul_ps(_mm256_mul_ps(x3, vi), _mm256_loadu_ps(w + 24)));
}

inline void rmsnorm_bwd32(const float* __restrict x, const float* __restrict w,
                          const float* __restrict dy, float inv_rms,
                          float* __restrict dx, float* __restrict dw) noexcept {
    __m256 vi = _mm256_set1_ps(inv_rms);
    __m256 xh0 = _mm256_mul_ps(_mm256_loadu_ps(x),      vi);
    __m256 xh1 = _mm256_mul_ps(_mm256_loadu_ps(x + 8),  vi);
    __m256 xh2 = _mm256_mul_ps(_mm256_loadu_ps(x + 16), vi);
    __m256 xh3 = _mm256_mul_ps(_mm256_loadu_ps(x + 24), vi);

    __m256 dy0 = _mm256_loadu_ps(dy),      dy1 = _mm256_loadu_ps(dy + 8);
    __m256 dy2 = _mm256_loadu_ps(dy + 16), dy3 = _mm256_loadu_ps(dy + 24);
    __m256 w0  = _mm256_loadu_ps(w),       w1  = _mm256_loadu_ps(w + 8);
    __m256 w2  = _mm256_loadu_ps(w + 16),  w3  = _mm256_loadu_ps(w + 24);

    _mm256_storeu_ps(dw,      _mm256_fmadd_ps(dy0, xh0, _mm256_loadu_ps(dw)));
    _mm256_storeu_ps(dw + 8,  _mm256_fmadd_ps(dy1, xh1, _mm256_loadu_ps(dw + 8)));
    _mm256_storeu_ps(dw + 16, _mm256_fmadd_ps(dy2, xh2, _mm256_loadu_ps(dw + 16)));
    _mm256_storeu_ps(dw + 24, _mm256_fmadd_ps(dy3, xh3, _mm256_loadu_ps(dw + 24)));

    __m256 dw0 = _mm256_mul_ps(dy0, w0), dw1 = _mm256_mul_ps(dy1, w1);
    __m256 dw2 = _mm256_mul_ps(dy2, w2), dw3 = _mm256_mul_ps(dy3, w3);
    __m256 d0 = _mm256_fmadd_ps(dw2, xh2, _mm256_mul_ps(dw0, xh0));
    __m256 d1 = _mm256_fmadd_ps(dw3, xh3, _mm256_mul_ps(dw1, xh1));
    __m256 vc = _mm256_set1_ps(hsum256(_mm256_add_ps(d0, d1)) * (1.0f / 32.0f));

    _mm256_storeu_ps(dx,      _mm256_fmadd_ps(vi, _mm256_fnmadd_ps(xh0, vc, dw0), _mm256_loadu_ps(dx)));
    _mm256_storeu_ps(dx + 8,  _mm256_fmadd_ps(vi, _mm256_fnmadd_ps(xh1, vc, dw1), _mm256_loadu_ps(dx + 8)));
    _mm256_storeu_ps(dx + 16, _mm256_fmadd_ps(vi, _mm256_fnmadd_ps(xh2, vc, dw2), _mm256_loadu_ps(dx + 16)));
    _mm256_storeu_ps(dx + 24, _mm256_fmadd_ps(vi, _mm256_fnmadd_ps(xh3, vc, dw3), _mm256_loadu_ps(dx + 24)));
}

inline void rmsnorm_fwd16(const float* __restrict x, const float* __restrict w,
                          float* __restrict y, float& inv_rms) noexcept {
    __m256 x0 = _mm256_loadu_ps(x), x1 = _mm256_loadu_ps(x + 8);
    float ss = hsum256(_mm256_fmadd_ps(x1, x1, _mm256_mul_ps(x0, x0)));
    inv_rms = 1.0f / std::sqrt(ss * 0.0625f + RMS_EPS);
    __m256 vi = _mm256_set1_ps(inv_rms);
    _mm256_storeu_ps(y,     _mm256_mul_ps(_mm256_mul_ps(x0, vi), _mm256_loadu_ps(w)));
    _mm256_storeu_ps(y + 8, _mm256_mul_ps(_mm256_mul_ps(x1, vi), _mm256_loadu_ps(w + 8)));
}

inline void rmsnorm_bwd16(const float* __restrict x, const float* __restrict w,
                          const float* __restrict dy, float inv_rms,
                          float* __restrict dx, float* __restrict dw) noexcept {
    __m256 vi = _mm256_set1_ps(inv_rms);
    __m256 xh0 = _mm256_mul_ps(_mm256_loadu_ps(x), vi);
    __m256 xh1 = _mm256_mul_ps(_mm256_loadu_ps(x + 8), vi);
    __m256 dy0 = _mm256_loadu_ps(dy), dy1 = _mm256_loadu_ps(dy + 8);
    __m256 w0  = _mm256_loadu_ps(w),  w1  = _mm256_loadu_ps(w + 8);
    _mm256_storeu_ps(dw,     _mm256_fmadd_ps(dy0, xh0, _mm256_loadu_ps(dw)));
    _mm256_storeu_ps(dw + 8, _mm256_fmadd_ps(dy1, xh1, _mm256_loadu_ps(dw + 8)));
    __m256 dw0 = _mm256_mul_ps(dy0, w0), dw1 = _mm256_mul_ps(dy1, w1);
    __m256 vc = _mm256_set1_ps(hsum256(_mm256_fmadd_ps(dw1, xh1, _mm256_mul_ps(dw0, xh0))) * 0.0625f);
    _mm256_storeu_ps(dx,     _mm256_fmadd_ps(vi, _mm256_fnmadd_ps(xh0, vc, dw0), _mm256_loadu_ps(dx)));
    _mm256_storeu_ps(dx + 8, _mm256_fmadd_ps(vi, _mm256_fnmadd_ps(xh1, vc, dw1), _mm256_loadu_ps(dx + 8)));
}

inline float dot16(const float* __restrict a, const float* __restrict b) noexcept {
    __m256 s = _mm256_fmadd_ps(_mm256_loadu_ps(a + 8), _mm256_loadu_ps(b + 8),
                               _mm256_mul_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b)));
    return hsum256(s);
}

// ---------------- Modular Harvard Split-Bus & Voltage-Regulated mHC Helpers ----------------
// Single source of truth shared by forward_sample, backward_sample, and forward_token_cached!
inline constexpr float BUS_REG_VMAX = 1.5f;
inline constexpr float BUS_REG_C    = 1.0f / (static_cast<float>(D) * BUS_REG_VMAX * BUS_REG_VMAX);

[[gnu::always_inline]] inline void harvard_ffn_mod_fwd(
    const float* __restrict x_norm, __m256 xm0, __m256 xm1, __m256 xm2, __m256 xm3,
    __m256& xf0, __m256& xf1, __m256& xf2, __m256& xf3) noexcept {
    const __m256 v_one = _mm256_set1_ps(1.0f);
    xf0 = _mm256_mul_ps(_mm256_loadu_ps(x_norm),      _mm256_add_ps(v_one, fast_tanh8(xm0)));
    xf1 = _mm256_mul_ps(_mm256_loadu_ps(x_norm + 8),  _mm256_add_ps(v_one, fast_tanh8(xm1)));
    xf2 = _mm256_mul_ps(_mm256_loadu_ps(x_norm + 16), _mm256_add_ps(v_one, fast_tanh8(xm2)));
    xf3 = _mm256_mul_ps(_mm256_loadu_ps(x_norm + 24), _mm256_add_ps(v_one, fast_tanh8(xm3)));
}

// NeuroAttn v3.6b: Full w2 -> Compute Bus s0 (100%, restoring v3.1 associative fact strength) + pb * w2 -> Data Bus s1!
[[gnu::always_inline]] inline void harvard_w2_accum_fwd(
    const float* __restrict w2_base, const float* __restrict zg, const float* __restrict pb,
    float harv_alpha,
    __m256& mo0, __m256& mo1, __m256& mo2, __m256& mo3,
    __m256& mo_d0, __m256& mo_d1, __m256& mo_d2, __m256& mo_d3) noexcept {
    for (int k = 0; k < D_EXP; ++k) {
        const float zg_k = zg[k];
        const float pb_k = pb[k];
        __m256 vzgi = _mm256_set1_ps(zg_k * (1.0f - harv_alpha * pb_k));
        __m256 vzgd = _mm256_set1_ps(zg_k * pb_k);
        const float* wr = w2_base + k * D;
        __m256 w0 = _mm256_loadu_ps(wr),      w1r = _mm256_loadu_ps(wr + 8);
        __m256 w2r = _mm256_loadu_ps(wr + 16), w3r = _mm256_loadu_ps(wr + 24);
        mo0   = _mm256_fmadd_ps(vzgi, w0,  mo0);
        mo1   = _mm256_fmadd_ps(vzgi, w1r, mo1);
        mo2   = _mm256_fmadd_ps(vzgi, w2r, mo2);
        mo3   = _mm256_fmadd_ps(vzgi, w3r, mo3);
        mo_d0 = _mm256_fmadd_ps(vzgd, w0,  mo_d0);
        mo_d1 = _mm256_fmadd_ps(vzgd, w1r, mo_d1);
        mo_d2 = _mm256_fmadd_ps(vzgd, w2r, mo_d2);
        mo_d3 = _mm256_fmadd_ps(vzgd, w3r, mo_d3);
    }
}

[[gnu::always_inline]] inline void harvard_w2_bwd(
    const float* __restrict w2_base, float* __restrict gw2_base,
    __m256 dm0, __m256 dm1, __m256 dm2, __m256 dm3,
    __m256 dmd0, __m256 dmd1, __m256 dmd2, __m256 dmd3,
    const float* __restrict zg, const float* __restrict pb,
    float harv_alpha,
    float* __restrict dzg_raw, float* __restrict dpb_harv,
    float& d_harv_alpha) noexcept {
    // Single-pass fused w2 dot (dm + dmd) AND single-pass fused gw2 RMW (2x less memory traffic!)
    for (int k = 0; k < D_EXP; ++k) {
        const float* wr = w2_base + k * D;
        __m256 w0 = _mm256_loadu_ps(wr),      w1r = _mm256_loadu_ps(wr + 8);
        __m256 w2r = _mm256_loadu_ps(wr + 16), w3r = _mm256_loadu_ps(wr + 24);
        __m256 si = _mm256_add_ps(_mm256_fmadd_ps(w2r, dm2, _mm256_mul_ps(w0, dm0)),
                                  _mm256_fmadd_ps(w3r, dm3, _mm256_mul_ps(w1r, dm1)));
        __m256 sd = _mm256_add_ps(_mm256_fmadd_ps(w2r, dmd2, _mm256_mul_ps(w0, dmd0)),
                                  _mm256_fmadd_ps(w3r, dmd3, _mm256_mul_ps(w1r, dmd1)));
        const float dzgi = hsum256(si);
        const float dzgd = hsum256(sd);
        const float zg_k = zg[k];
        const float pb_k = pb[k];
        const float w_s0 = 1.0f - harv_alpha * pb_k;
        dzg_raw[k]    = w_s0 * dzgi + pb_k * dzgd;
        dpb_harv[k]   = zg_k * (dzgd - harv_alpha * dzgi);
        d_harv_alpha -= zg_k * pb_k * dzgi;
        __m256 vs0 = _mm256_set1_ps(zg_k * w_s0);
        __m256 vs1 = _mm256_set1_ps(zg_k * pb_k);
        float* gwr = gw2_base + k * D;
        _mm256_storeu_ps(gwr,      _mm256_fmadd_ps(vs1, dmd0, _mm256_fmadd_ps(vs0, dm0, _mm256_loadu_ps(gwr))));
        _mm256_storeu_ps(gwr + 8,  _mm256_fmadd_ps(vs1, dmd1, _mm256_fmadd_ps(vs0, dm1, _mm256_loadu_ps(gwr + 8))));
        _mm256_storeu_ps(gwr + 16, _mm256_fmadd_ps(vs1, dmd2, _mm256_fmadd_ps(vs0, dm2, _mm256_loadu_ps(gwr + 16))));
        _mm256_storeu_ps(gwr + 24, _mm256_fmadd_ps(vs1, dmd3, _mm256_fmadd_ps(vs0, dm3, _mm256_loadu_ps(gwr + 24))));
    }
}

[[gnu::always_inline]] inline void mhc_voltage_reg_fwd(
    const float* __restrict s0_in, const float* __restrict s1_in,
    const float* __restrict h_mid, const float* __restrict h_in,
    const float* __restrict moe_s0, const float* __restrict moe_s1,
    __m256 vms, __m256 vam, __m256 vom_a, __m256 vg0_p, __m256 vg1_p, __m256 vrd, __m256 vom_r,
    float* __restrict s0_out, float* __restrict s1_out, float* __restrict h_cand,
    float* __restrict blk_delta_opt, float* __restrict blk_delta_d_opt,
    float* __restrict reg_inv0_opt, float* __restrict reg_inv1_opt) noexcept {
    alignas(32) float s0_raw[D], s1_raw[D];
    for (int i = 0; i < D; i += 8) {
        __m256 h_out_blk = _mm256_fmadd_ps(vms, _mm256_loadu_ps(moe_s0 + i), _mm256_loadu_ps(h_mid + i));
        __m256 delta_i = _mm256_sub_ps(h_out_blk, _mm256_loadu_ps(h_in + i));
        __m256 delta_d = _mm256_mul_ps(vms, _mm256_loadu_ps(moe_s1 + i));
        if (blk_delta_opt)   _mm256_storeu_ps(blk_delta_opt + i,   delta_i);
        if (blk_delta_d_opt) _mm256_storeu_ps(blk_delta_d_opt + i, delta_d);
        __m256 s0v = _mm256_loadu_ps(s0_in + i), s1v = _mm256_loadu_ps(s1_in + i);
        __m256 s0m = _mm256_fmadd_ps(vom_a, s0v, _mm256_mul_ps(vam, s1v));
        __m256 s1m = _mm256_fmadd_ps(vam, s0v, _mm256_mul_ps(vom_a, s1v));
        _mm256_storeu_ps(s0_raw + i, _mm256_fmadd_ps(vg0_p, delta_i, s0m));
        _mm256_storeu_ps(s1_raw + i, _mm256_fmadd_ps(vg1_p, delta_d, s1m));
    }
    const float inv0 = 1.0f / std::sqrt(1.0f + BUS_REG_C * dot32(s0_raw, s0_raw));
    const float inv1 = 1.0f / std::sqrt(1.0f + BUS_REG_C * dot32(s1_raw, s1_raw));
    if (reg_inv0_opt) *reg_inv0_opt = inv0;
    if (reg_inv1_opt) *reg_inv1_opt = inv1;
    const __m256 vi0 = _mm256_set1_ps(inv0), vi1 = _mm256_set1_ps(inv1);
    for (int i = 0; i < D; i += 8) {
        __m256 s0n = _mm256_mul_ps(_mm256_loadu_ps(s0_raw + i), vi0);
        __m256 s1n = _mm256_mul_ps(_mm256_loadu_ps(s1_raw + i), vi1);
        _mm256_storeu_ps(s0_out + i, s0n);
        _mm256_storeu_ps(s1_out + i, s1n);
        _mm256_storeu_ps(h_cand + i, _mm256_fmadd_ps(vrd, s0n, _mm256_mul_ps(vom_r, s1n)));
    }
}

[[gnu::always_inline]] inline void mhc_voltage_reg_bwd(
    const float* __restrict s0_in, const float* __restrict s1_in,
    const float* __restrict s0_out, const float* __restrict s1_out,
    const float* __restrict blk_delta, const float* __restrict blk_delta_d,
    float reg_inv0, float reg_inv1,
    __m256 vrd, __m256 vom_r, __m256 vam, __m256 vom_a, __m256 vg0, __m256 vg1,
    float* __restrict dh_hist_t, float* __restrict d_moe_d_t,
    float* __restrict d_s0_t, float* __restrict d_s1_t,
    float& dmhc_r, float& dmhc_m, float& dmhc_p0, float& dmhc_p1) noexcept {
    alignas(32) float ds0_out[D], ds1_out[D], ds0_n[D], ds1_n[D];
    for (int i = 0; i < D; i += 8) {
        __m256 dhc = _mm256_loadu_ps(dh_hist_t + i);
        _mm256_storeu_ps(ds0_out + i, _mm256_fmadd_ps(vrd,   dhc, _mm256_loadu_ps(d_s0_t + i)));
        _mm256_storeu_ps(ds1_out + i, _mm256_fmadd_ps(vom_r, dhc, _mm256_loadu_ps(d_s1_t + i)));
    }
    for (int i = 0; i < D; ++i) dmhc_r += dh_hist_t[i] * (s0_out[i] - s1_out[i]);
    const float c0 = BUS_REG_C * dot32(ds0_out, s0_out);
    const float c1 = BUS_REG_C * dot32(ds1_out, s1_out);
    const __m256 vc0 = _mm256_set1_ps(c0), vi0 = _mm256_set1_ps(reg_inv0);
    const __m256 vc1 = _mm256_set1_ps(c1), vi1 = _mm256_set1_ps(reg_inv1);
    for (int i = 0; i < D; i += 8) {
        _mm256_storeu_ps(ds0_n + i, _mm256_mul_ps(vi0, _mm256_fnmadd_ps(vc0, _mm256_loadu_ps(s0_out + i), _mm256_loadu_ps(ds0_out + i))));
        _mm256_storeu_ps(ds1_n + i, _mm256_mul_ps(vi1, _mm256_fnmadd_ps(vc1, _mm256_loadu_ps(s1_out + i), _mm256_loadu_ps(ds1_out + i))));
    }
    for (int i = 0; i < D; ++i) {
        dmhc_m  += (ds0_n[i] - ds1_n[i]) * (s1_in[i] - s0_in[i]);
        dmhc_p0 += ds0_n[i] * blk_delta[i];
        dmhc_p1 += ds1_n[i] * blk_delta_d[i];
    }
    for (int i = 0; i < D; i += 8) {
        __m256 v0 = _mm256_loadu_ps(ds0_n + i), v1 = _mm256_loadu_ps(ds1_n + i);
        _mm256_storeu_ps(dh_hist_t + i, _mm256_mul_ps(vg0, v0));
        _mm256_storeu_ps(d_moe_d_t + i, _mm256_mul_ps(vg1, v1));
        _mm256_storeu_ps(d_s0_t + i, _mm256_fmadd_ps(vom_a, v0, _mm256_mul_ps(vam,   v1)));
        _mm256_storeu_ps(d_s1_t + i, _mm256_fmadd_ps(vam,   v0, _mm256_mul_ps(vom_a, v1)));
    }
}

// ---------------- C++26 Compile-Time Precomputed Tables (P1383R2 constexpr <cmath>) ----------------
struct StaticTables {
    alignas(32) float rope_cos[MAX_T][DH / 2]{};
    alignas(32) float rope_sin[MAX_T][DH / 2]{};
    alignas(32) float log_pos[MAX_T]{};
};

consteval StaticTables make_static_tables() noexcept {
    StaticTables tbl{};
    constexpr int half = DH / 2;
    for (int t = 0; t < MAX_T; ++t) {
        tbl.log_pos[t] = std::log(static_cast<float>(t + 2));
        for (int i = 0; i < half; ++i) {
            const float inv_f = 1.0f / std::pow(1000.0f, static_cast<float>(i) / static_cast<float>(half));
            const float ang = static_cast<float>(t) * inv_f;
            tbl.rope_cos[t][i] = std::cos(ang);
            tbl.rope_sin[t][i] = std::sin(ang);
        }
    }
    return tbl;
}

inline constexpr StaticTables TABLES = make_static_tables();

// ---------------- L1d-Contiguous AoSoA Per-Expert Neuron Weights & Gradients ----------------
struct alignas(32) ExpertNeuW {
    float tau[D_EXP], gam[D_EXP], omg[D_EXP], kap_sp[D_EXP], kap_sig[D_EXP];
    float anb[P_ACT][D_EXP];
    float av_w[P_ACT][ACT_R][D_EXP];
    float na_gam[D_EXP];
    float na_ab_w[P_ACT][D_EXP];
    float na_v_w[NA_ROLES][ACT_R][D_EXP];
    float na_b_w[NA_ROLES][D_EXP];
    float na_s_w[D_EXP];
    float na_w_w[NA_R_LOW][D_EXP];
    float na_br_s[D_EXP];
    float na_br_w[NA_R_LOW][D_EXP];
};

struct alignas(32) ExpertNeuG {
    float tau[D_EXP], gam[D_EXP], omg[D_EXP], kap[D_EXP];
    float anb[P_ACT][D_EXP];
    float av_w[P_ACT][ACT_R][D_EXP];
    float na_gam[D_EXP];
    float na_ab_w[P_ACT][D_EXP];
    float na_v_w[NA_ROLES][ACT_R][D_EXP];
    float na_b_w[NA_ROLES][D_EXP];
    float na_s_w[D_EXP];
    float na_w_w[NA_R_LOW][D_EXP];
    float na_br_s[D_EXP];
    float na_br_w[NA_R_LOW][D_EXP];
};

// ---------------- Per-Thread Workspace (Zero Heap Allocations!) ----------------
// C++26 static operator() functor: Sharp Tri-Role Softmax (beta=2.5) + Full-Rank 16D & Rank-2 Global Attn/Bridge Readouts
struct TriRoleGate {
    static inline void operator()(const float* __restrict na_vp, const float* __restrict na_nbp,
                                  const float* __restrict na_sp, const float* __restrict na_wp,
                                  const float* __restrict na_brsp, const float* __restrict na_brp, int m,
                                  __m256 vgs0, __m256 vgs1, __m256 vc0, __m256 vc1,
                                  __m256 va16_k, __m256 vac0, __m256 vac1,
                                  __m256 vm16_k, __m256 vbc0, __m256 vbc1,
                                  __m256& vpf, __m256& vpa, __m256& vpb,
                                  __m256& vctx, __m256& vstm) noexcept {
        const __m256 vz = _mm256_setzero_ps();
        const __m256 vsh = _mm256_set1_ps(NA_SHARP);
        __m256 la = _mm256_mul_ps(vsh, _mm256_fmadd_ps(vc0, _mm256_loadu_ps(na_vp + (0 * ACT_R + 0) * M + m),
                    _mm256_fmadd_ps(vc1, _mm256_loadu_ps(na_vp + (0 * ACT_R + 1) * M + m),
                    _mm256_add_ps(vgs0, _mm256_loadu_ps(na_nbp + 0 * M + m)))));
        __m256 lb = _mm256_mul_ps(vsh, _mm256_fmadd_ps(vc0, _mm256_loadu_ps(na_vp + (1 * ACT_R + 0) * M + m),
                    _mm256_fmadd_ps(vc1, _mm256_loadu_ps(na_vp + (1 * ACT_R + 1) * M + m),
                    _mm256_add_ps(vgs1, _mm256_loadu_ps(na_nbp + 1 * M + m)))));
        __m256 mx = _mm256_max_ps(vz, _mm256_max_ps(la, lb));
        __m256 ef = fast_exp8_neg(_mm256_sub_ps(vz, mx));
        __m256 ea = fast_exp8_neg(_mm256_sub_ps(la, mx));
        __m256 eb = fast_exp8_neg(_mm256_sub_ps(lb, mx));
        __m256 inv_z = _mm256_rcp_ps(_mm256_add_ps(ef, _mm256_add_ps(ea, eb)));
        vpf = _mm256_mul_ps(ef, inv_z);
        vpa = _mm256_mul_ps(ea, inv_z);
        vpb = _mm256_mul_ps(eb, inv_z);
        vctx = _mm256_fmadd_ps(va16_k, _mm256_loadu_ps(na_sp + m),
               _mm256_fmadd_ps(vac0, _mm256_loadu_ps(na_wp + 0 * M + m),
               _mm256_mul_ps(vac1,   _mm256_loadu_ps(na_wp + 1 * M + m))));
        vstm = _mm256_fmadd_ps(vm16_k, _mm256_loadu_ps(na_brsp + m),
               _mm256_fmadd_ps(vbc0, _mm256_loadu_ps(na_brp + 0 * M + m),
               _mm256_mul_ps(vbc1,   _mm256_loadu_ps(na_brp + 1 * M + m))));
    }

    // L1d-contiguous AoSoA overload (zero set-associativity conflict misses, 32B aligned loads!)
    static inline void operator()(const ExpertNeuW& nw, int k,
                                  __m256 vgs0, __m256 vgs1, __m256 vc0, __m256 vc1,
                                  __m256 va16_k, __m256 vac0, __m256 vac1,
                                  __m256 vm16_k, __m256 vbc0, __m256 vbc1,
                                  __m256& vpf, __m256& vpa, __m256& vpb,
                                  __m256& vctx, __m256& vstm) noexcept {
        const __m256 vz = _mm256_setzero_ps();
        const __m256 vsh = _mm256_set1_ps(NA_SHARP);
        __m256 la = _mm256_mul_ps(vsh, _mm256_fmadd_ps(vc0, _mm256_load_ps(nw.na_v_w[0][0] + k),
                    _mm256_fmadd_ps(vc1, _mm256_load_ps(nw.na_v_w[0][1] + k),
                    _mm256_add_ps(vgs0, _mm256_load_ps(nw.na_b_w[0] + k)))));
        __m256 lb = _mm256_mul_ps(vsh, _mm256_fmadd_ps(vc0, _mm256_load_ps(nw.na_v_w[1][0] + k),
                    _mm256_fmadd_ps(vc1, _mm256_load_ps(nw.na_v_w[1][1] + k),
                    _mm256_add_ps(vgs1, _mm256_load_ps(nw.na_b_w[1] + k)))));
        __m256 mx = _mm256_max_ps(vz, _mm256_max_ps(la, lb));
        __m256 ef = fast_exp8_neg(_mm256_sub_ps(vz, mx));
        __m256 ea = fast_exp8_neg(_mm256_sub_ps(la, mx));
        __m256 eb = fast_exp8_neg(_mm256_sub_ps(lb, mx));
        __m256 inv_z = _mm256_rcp_ps(_mm256_add_ps(ef, _mm256_add_ps(ea, eb)));
        vpf = _mm256_mul_ps(ef, inv_z);
        vpa = _mm256_mul_ps(ea, inv_z);
        vpb = _mm256_mul_ps(eb, inv_z);
        vctx = _mm256_fmadd_ps(va16_k, _mm256_load_ps(nw.na_s_w + k),
               _mm256_fmadd_ps(vac0, _mm256_load_ps(nw.na_w_w[0] + k),
               _mm256_mul_ps(vac1,   _mm256_load_ps(nw.na_w_w[1] + k))));
        vstm = _mm256_fmadd_ps(vm16_k, _mm256_load_ps(nw.na_br_s + k),
               _mm256_fmadd_ps(vbc0, _mm256_load_ps(nw.na_br_w[0] + k),
               _mm256_mul_ps(vbc1,   _mm256_load_ps(nw.na_br_w[1] + k))));
    }
};
inline constexpr TriRoleGate tri_chunk{};

// NeuroAttn v3.7: Normalized 5-way Softmax competition for DynAct5 (0 extra params)
[[gnu::always_inline]] inline void dynact5_softmax_fwd(
    __m256 va0, __m256 va1, __m256 va2, __m256 va3, __m256 va4,
    __m256& vw0, __m256& vw1, __m256& vw2, __m256& vw3, __m256& vw4) noexcept {
    __m256 mx = _mm256_max_ps(va0, _mm256_max_ps(_mm256_max_ps(va1, va2), _mm256_max_ps(va3, va4)));
    __m256 e0 = fast_exp8_neg(_mm256_sub_ps(va0, mx));
    __m256 e1 = fast_exp8_neg(_mm256_sub_ps(va1, mx));
    __m256 e2 = fast_exp8_neg(_mm256_sub_ps(va2, mx));
    __m256 e3 = fast_exp8_neg(_mm256_sub_ps(va3, mx));
    __m256 e4 = fast_exp8_neg(_mm256_sub_ps(va4, mx));
    __m256 inv = fast_rcp8(_mm256_add_ps(e0, _mm256_add_ps(_mm256_add_ps(e1, e2), _mm256_add_ps(e3, e4))));
    vw0 = _mm256_mul_ps(e0, inv);
    vw1 = _mm256_mul_ps(e1, inv);
    vw2 = _mm256_mul_ps(e2, inv);
    vw3 = _mm256_mul_ps(e3, inv);
    vw4 = _mm256_mul_ps(e4, inv);
}

[[gnu::always_inline]] inline void dynact5_softmax_bwd(
    __m256 vw0, __m256 vw1, __m256 vw2, __m256 vw3, __m256 vw4,
    __m256 vdw0, __m256 vdw1, __m256 vdw2, __m256 vdw3, __m256 vdw4,
    __m256& vda0, __m256& vda1, __m256& vda2, __m256& vda3, __m256& vda4) noexcept {
    __m256 dot = _mm256_fmadd_ps(vw0, vdw0, _mm256_fmadd_ps(vw1, vdw1,
                 _mm256_fmadd_ps(vw2, vdw2, _mm256_fmadd_ps(vw3, vdw3, _mm256_mul_ps(vw4, vdw4)))));
    vda0 = _mm256_mul_ps(vw0, _mm256_sub_ps(vdw0, dot));
    vda1 = _mm256_mul_ps(vw1, _mm256_sub_ps(vdw1, dot));
    vda2 = _mm256_mul_ps(vw2, _mm256_sub_ps(vdw2, dot));
    vda3 = _mm256_mul_ps(vw3, _mm256_sub_ps(vdw3, dot));
    vda4 = _mm256_mul_ps(vw4, _mm256_sub_ps(vdw4, dot));
}

struct LoopTape {
    alignas(32) float h_prev[MAX_T][D];
    alignas(32) float h_in[MAX_T][D];
    alignas(32) float n1_raw[MAX_T][D];
    alignas(32) float n1_out[MAX_T][D];
    float n1_inv[MAX_T];

    alignas(32) float qkv_raw[MAX_T][3 * D];
    alignas(32) float qkv_c[MAX_T][3 * D];
    float c_gate[MAX_T];
    alignas(32) float qkv_mc[MAX_T][QKV_R];

    alignas(32) float q_raw[H][MAX_T][DH];
    alignas(32) float k_raw[H][MAX_T][DH];
    float q_inv[H][MAX_T];
    float k_inv[H][MAX_T];
    alignas(32) float q_rot[H][MAX_T][DH];
    alignas(32) float k_rot[H][MAX_T][DH];
    alignas(32) float v_raw[H][MAX_T][DH];
    alignas(32) float v_mat[H][MAX_T][DH];

    float mc_sum[H][MAX_T];
    float max_tok[H][MAX_T];
    int16_t arg_max[H][MAX_T];
    float dyn_dot[H][MAX_T];
    float dyn_dist_pre[H][MAX_T];
    float dyn_mg_pre[H][MAX_T];
    float dyn_qd_pre[H][MAX_T];
    float dyn_w_mc[H][MAX_T];
    alignas(32) float attn_v[MAX_T][D];
    alignas(32) float v_gate[MAX_T][H];

    alignas(32) float h_mid[MAX_T][D];
    alignas(32) float x_norm[MAX_T][D];
    float n2_inv[MAX_T];

    // Causal Delta-Rule Fast-Weight Working Memory tape (S_prev [MAX_T][8][16] = 64 KB/loop)
    alignas(32) float fw_S[MAX_T][FW_R][FW_D];
    alignas(32) float fw_k_norm[MAX_T][FW_R];
    alignas(32) float fw_q_vec[MAX_T][FW_R];
    alignas(32) float fw_err[MAX_T][FW_D];
    alignas(32) float fw_m_stm[MAX_T][FW_D];
    alignas(32) float fw_m_rot[MAX_T][FW_D];
    float fw_inv_k[MAX_T];
    float fw_lam[MAX_T];
    float fw_bet[MAX_T];
    float br_c[MAX_T][NA_R_LOW];

    // Compact F16C active-only tape: [MAX_T][K_ACT=48] in hardware FP16 (2x smaller + caches DynAct5 softmax weights!)
    alignas(32) uint16_t z_ffn[MAX_T][K_ACT];
    alignas(32) uint16_t z_pre[MAX_T][K_ACT];
    alignas(32) uint16_t sig_z[MAX_T][K_ACT];
    alignas(32) uint16_t z_act[MAX_T][K_ACT];
    alignas(32) uint16_t z_gated[MAX_T][K_ACT];
    alignas(32) uint16_t act_w[P_ACT][MAX_T][K_ACT];
    alignas(32) float act_g[MAX_T][P_ACT];
    alignas(32) float act_c[MAX_T][ACT_R];
    alignas(32) uint16_t na_pf[MAX_T][K_ACT];
    alignas(32) uint16_t na_pa[MAX_T][K_ACT];
    alignas(32) uint16_t na_pb[MAX_T][K_ACT];
    alignas(32) uint16_t na_ctx[MAX_T][K_ACT];
    alignas(32) uint16_t na_stm[MAX_T][K_ACT];
    float na_s[MAX_T][NA_ROLES];
    alignas(32) float na_a16[MAX_T][D_EXP];
    float fb_c[MAX_T][NA_R];
    float fb_br_c[MAX_T][NA_R];

    int16_t top_idx[MAX_T][K_TOP];
    float top_g[MAX_T][K_TOP];
    float er_sf[MAX_T][K_TOP];
    float er_sa[MAX_T][K_TOP];

    alignas(32) float s0_in[MAX_T][D];
    alignas(32) float s1_in[MAX_T][D];
    alignas(32) float s1_norm[MAX_T][D];
    float s1_inv[MAX_T];
    alignas(32) float s0_out[MAX_T][D];
    alignas(32) float s1_out[MAX_T][D];
    float s0_reg_inv[MAX_T];
    float s1_reg_inv[MAX_T];
    alignas(32) float blk_delta[MAX_T][D];
    alignas(32) float blk_delta_d[MAX_T][D];
    alignas(32) float h_cand[MAX_T][D];
    alignas(32) float h_out_l[MAX_T][D];
    float mix_w[L];

    float state_delta[MAX_T];
    float p_halt[MAX_T];
    float w_exit[MAX_T];
    float survival_before[MAX_T];
};

struct SampleWorkspace {
    alignas(32) float x0[MAX_T][D];
    alignas(32) float h_final[MAX_T][D];
    alignas(32) float norm_f_out[MAX_T][D];
    float nf_inv[MAX_T];
    alignas(32) float logits[MAX_T][V];
    alignas(32) float probs[MAX_T][V];
    float tok_conf[MAX_T];

    LoopTape tape[L];
    // C++26 deducing-this + L1d-dealiased 2-plane attention arena (psm, rmc — 33% less attn memory!)
    static constexpr int ATTN_PLANE_PAD = 16;
    alignas(32) float attn_arena[L * 2 * H * (MAX_T * MAX_T + ATTN_PLANE_PAD)];
    inline auto* attn_psm(this auto&& self, int l, int h, int i, int T) noexcept {
        return self.attn_arena + ((l * 2 + 0) * H + h) * (T * T + ATTN_PLANE_PAD) + i * T;
    }
    inline auto* attn_rmc(this auto&& self, int l, int h, int i, int T) noexcept {
        return self.attn_arena + ((l * 2 + 1) * H + h) * (T * T + ATTN_PLANE_PAD) + i * T;
    }

    // Backward scratch buffers
    alignas(32) float dh_out[MAX_T][D];
    alignas(32) float dh_hist[L][MAX_T][D];
    alignas(32) float dx0[MAX_T][D];
    alignas(32) float d_fb_c_next[MAX_T][NA_R];
    alignas(32) float d_fb_br_next[MAX_T][NA_R];
    alignas(32) float d_br_rot[MAX_T][FW_D];
    alignas(32) float d_br_c[MAX_T][NA_R_LOW];
    alignas(32) float dsurvival_next[MAX_T];
    alignas(32) float d_h_cur[MAX_T][D];
    alignas(32) float d_s0[MAX_T][D];
    alignas(32) float d_s1[MAX_T][D];
    alignas(32) float d_s1_norm[MAX_T][D];
    alignas(32) float d_moe_d[MAX_T][D];
    alignas(32) float d_h_mid[MAX_T][D];
    alignas(32) float d_attn_out[MAX_T][D];
    alignas(32) float d_attn_ffn[MAX_T][D];
    alignas(32) float d_q_rot[H][MAX_T][DH];
    alignas(32) float d_k_rot[H][MAX_T][DH];
    alignas(32) float d_v[H][MAX_T][DH];
    alignas(32) float d_v0[H][MAX_T][DH];
    alignas(32) float d_qkv[MAX_T][3 * D];
    alignas(32) float d_qkv_raw[MAX_T][3 * D];
    alignas(32) float d_z_act[MAX_T][K_ACT];
    alignas(32) float dz_buf[MAX_T][K_ACT];
    uint32_t exp_cnt[L][E];
    alignas(32) float d_moe_out[MAX_T][D];
    alignas(32) float gated_buf[MAX_T][D];
    alignas(32) float d_proj_scaled[MAX_T][D];
    alignas(32) float d_x_norm[MAX_T][D];
};

// ---------------- AVX2 Newton-Schulz Spectral Orthogonalization (2D & Batched 3D) ----------------
inline void newton_schulz_2d(float* __restrict dst, const float* __restrict src,
                             int rows, int cols, int steps = 3) {
    constexpr float a = 3.4445f, b = -4.7750f, c = 2.0315f;
    const bool trans = rows > cols;
    const int R = trans ? cols : rows;
    const int C = trans ? rows : cols;
    // R <= 32, C <= 32 (all our slices are 32x32 or 24x32 -> C is multiple of 8, R is multiple of 8!)
    alignas(32) float X[32 * 32];
    alignas(32) float A[32 * 32];
    alignas(32) float B[32 * 32];
    alignas(32) float Xn[32 * 32];

    float norm2 = 0.0f;
    for (int r = 0; r < R; ++r) {
        for (int col = 0; col < C; ++col) {
            float val = trans ? src[col * cols + r] : src[r * cols + col];
            X[r * C + col] = val;
            norm2 += val * val;
        }
    }
    float inv_n = 1.0f / (std::sqrt(norm2) + 1e-7f);
    __m256 vinv = _mm256_set1_ps(inv_n);
    int n_tot = R * C;
    int idx = 0;
    for (; idx + 8 <= n_tot; idx += 8) _mm256_storeu_ps(X + idx, _mm256_mul_ps(_mm256_loadu_ps(X + idx), vinv));
    for (; idx < n_tot; ++idx) X[idx] *= inv_n;

    for (int s = 0; s < steps; ++s) {
        // A = X @ X^T (R x R, symmetric) using AVX2
        for (int i = 0; i < R; ++i) {
            const float* xi = X + i * C;
            for (int j = i; j < R; ++j) {
                const float* xj = X + j * C;
                __m256 vacc = _mm256_setzero_ps();
                int k = 0;
                for (; k + 8 <= C; k += 8) vacc = _mm256_fmadd_ps(_mm256_loadu_ps(xi + k), _mm256_loadu_ps(xj + k), vacc);
                float sum = hsum256(vacc);
                for (; k < C; ++k) sum += xi[k] * xj[k];
                A[i * R + j] = sum;
                A[j * R + i] = sum;
            }
        }
        // B = b*A + c*(A @ A) using AVX2 (A is symmetric, so A[k][j] == A[j][k]!)
        for (int i = 0; i < R; ++i) {
            const float* ai = A + i * R;
            for (int j = i; j < R; ++j) {
                const float* aj = A + j * R;
                __m256 vacc = _mm256_setzero_ps();
                int k = 0;
                for (; k + 8 <= R; k += 8) vacc = _mm256_fmadd_ps(_mm256_loadu_ps(ai + k), _mm256_loadu_ps(aj + k), vacc);
                float sum = hsum256(vacc);
                for (; k < R; ++k) sum += ai[k] * aj[k];
                float val = b * ai[j] + c * sum;
                B[i * R + j] = val;
                B[j * R + i] = val;
            }
        }
        // Xn = a*X + B @ X using AVX2 row broadcast-FMA
        __m256 va = _mm256_set1_ps(a);
        for (int i = 0; i < R; ++i) {
            float* xni = Xn + i * C;
            const float* xi = X + i * C;
            const float* bi = B + i * R;
            int col = 0;
            for (; col + 8 <= C; col += 8) {
                __m256 acc = _mm256_mul_ps(va, _mm256_loadu_ps(xi + col));
                for (int k = 0; k < R; ++k) {
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(bi[k]), _mm256_loadu_ps(X + k * C + col), acc);
                }
                _mm256_storeu_ps(xni + col, acc);
            }
            for (; col < C; ++col) {
                float sum = a * xi[col];
                for (int k = 0; k < R; ++k) sum += bi[k] * X[k * C + col];
                xni[col] = sum;
            }
        }
        std::memcpy(X, Xn, sizeof(float) * n_tot);
    }

    float scale = std::sqrt(std::max(1.0f, static_cast<float>(rows) / static_cast<float>(cols)));
    for (int r = 0; r < R; ++r) {
        for (int col = 0; col < C; ++col) {
            float val = X[r * C + col] * scale;
            if (trans) dst[col * cols + r] = val;
            else       dst[r * cols + col] = val;
        }
    }
}

// ---------------- Telemetry Output Struct (C ABI) ----------------
struct DiagResult {
    float ok_chars;
    float tot_chars;
    float ok_ex;
    float tot_ex;
    float k_mean;
    float zero_exp_pct;
    float depth_mean;
    float attn_ent;
    float attn_zero_pct;
    float attn_rho;
    float val_gate_pct;
    float conv_gate_pct;
    float sh_dead_pct;
    float task_energy[P_ACT];
    float loop_energy[L][P_ACT];
    float loop_energy_std[L][P_ACT];
    float loop_rho[L];
    float loop_kw[L][3];
    float loop_kw_std[L][3];
    float loop_ent[L];
    float loop_ent_std[L];
    float exp_usage[E];
};

// ---------------- Engine ----------------
struct Engine {
    static constexpr int N_PARAMS = Layout::TOTAL;
    static constexpr const StaticTables& tables = TABLES;

    std::vector<float> params;
    std::vector<float> ema_params;
    std::vector<float> ref_params;
    std::vector<float> grok_ema;
    std::vector<float> opt_m;
    std::vector<float> opt_v;

    int opt_step = 0;
    float lambda_l1 = 0.003f;
    float target_active_frac = static_cast<float>(K_TOP) / static_cast<float>(E);
    float route_bal[L][E]{};
    float ponder_coef = 0.0f;

    struct KVCache {
        alignas(32) float qkv_prev[L][2][3 * D]; // 3-tap causal conv ring buffer (4.6 KB!)
        alignas(32) float k_rot[L][H][MAX_T][DH];
        alignas(32) float v_mat[L][H][MAX_T][DH];
        alignas(32) float fw_S[L][FW_R][FW_D];   // Causal Delta-Rule Working Memory cache (1.5 KB!)
    };

    struct alignas(32) PackedWeights {
        float w1_stripe[E][2][D][8]; // 48 KiB TwinCore vertical SIMD stripes for w1
        float w2_stripe[E][2][D][8];          // 48 KiB TwinCore vertical SIMD stripes for w2
        float w_qkv_stripe[N_ATTN][12][D][8]; // 24 KiB vertical SIMD stripes for w_qkv
        float w_proj_stripe[N_ATTN][4][D][8]; //  8 KiB vertical SIMD stripes for w_proj
        float er_w_stripe[3][D][8];           //  3 KiB vertical SIMD stripes for exp_route_w
        float er_a_stripe[3][D][8];           //  3 KiB vertical SIMD stripes for exp_route_attn
        float na_u_stripe[2][D][8];           //  2 KiB vertical SIMD stripes for na_u
        ExpertNeuW neu_w[E];                  // 57 KiB L1d-contiguous AoSoA neuron weights (total 193 KiB, L2-resident!)
    };
    PackedWeights packed;

    void pack_weights(const float* P) noexcept {
        auto pack_mat = [](float (*dst)[D][8], const float* src, int n_stripes) noexcept {
            for (int s = 0; s < n_stripes; ++s) {
                for (int k = 0; k < D; ++k) {
                    for (int r = 0; r < 8; ++r) {
                        dst[s][k][r] = src[(s * 8 + r) * D + k];
                    }
                }
            }
        };
        for (int b = 0; b < N_ATTN; ++b) {
            pack_mat(packed.w_qkv_stripe[b],  P + Layout::w_qkv  + b * (3 * D * D), 12);
            pack_mat(packed.w_proj_stripe[b], P + Layout::w_proj + b * (D * D),      4);
        }
        pack_mat(packed.er_w_stripe, P + Layout::exp_route_w,    3);
        pack_mat(packed.er_a_stripe, P + Layout::exp_route_attn, 3);
        pack_mat(packed.na_u_stripe, P + Layout::na_u,           2);

        const float* w1      = P + Layout::w1;
        const float* w2      = P + Layout::w2;
        const float* tau     = P + Layout::sh_tau;
        const float* gam     = P + Layout::sh_gamma;
        const float* omg     = P + Layout::sh_omega;
        const float* kap     = P + Layout::sh_kappa;
        const float* anb     = P + Layout::act_nb;
        const float* av_w    = P + Layout::act_v;
        const float* na_gam  = P + Layout::na_gamma;
        const float* na_ab_w = P + Layout::na_ab;
        const float* na_v_w  = P + Layout::na_v;
        const float* na_b_w  = P + Layout::na_nb;
        const float* na_s_w  = P + Layout::na_s;
        const float* na_w_w  = P + Layout::na_w;
        const float* na_br_s = P + Layout::na_br_s;
        const float* na_br_w = P + Layout::na_br_w;
        for (int e = 0; e < E; ++e) {
            const int base = e * D_EXP;
            for (int h = 0; h < 2; ++h) {
                for (int k = 0; k < D; ++k) {
                    for (int r = 0; r < 8; ++r) {
                        packed.w1_stripe[e][h][k][r] = w1[(base + h * 8 + r) * D + k];
                        packed.w2_stripe[e][h][k][r] = w2[(base + h * 8 + r) * D + k];
                    }
                }
            }
            ExpertNeuW& nw = packed.neu_w[e];
            std::memcpy(nw.tau,    tau    + base, sizeof(float) * D_EXP);
            std::memcpy(nw.gam,    gam    + base, sizeof(float) * D_EXP);
            std::memcpy(nw.omg,    omg    + base, sizeof(float) * D_EXP);
            for (int k = 0; k < D_EXP; ++k) {
                nw.kap_sp[k]  = fast_softplus(kap[base + k]);
                nw.kap_sig[k] = fast_sigmoid(kap[base + k]);
            }
            for (int p = 0; p < P_ACT; ++p) {
                std::memcpy(nw.anb[p],     anb     + p * M + base, sizeof(float) * D_EXP);
                std::memcpy(nw.na_ab_w[p], na_ab_w + p * M + base, sizeof(float) * D_EXP);
                for (int r = 0; r < ACT_R; ++r) {
                    std::memcpy(nw.av_w[p][r], av_w + (p * ACT_R + r) * M + base, sizeof(float) * D_EXP);
                }
            }
            std::memcpy(nw.na_gam, na_gam + base, sizeof(float) * D_EXP);
            for (int rl = 0; rl < NA_ROLES; ++rl) {
                std::memcpy(nw.na_b_w[rl], na_b_w + rl * M + base, sizeof(float) * D_EXP);
                for (int r = 0; r < ACT_R; ++r) {
                    std::memcpy(nw.na_v_w[rl][r], na_v_w + (rl * ACT_R + r) * M + base, sizeof(float) * D_EXP);
                }
            }
            std::memcpy(nw.na_s_w,  na_s_w  + base, sizeof(float) * D_EXP);
            std::memcpy(nw.na_br_s, na_br_s + base, sizeof(float) * D_EXP);
            for (int r = 0; r < NA_R_LOW; ++r) {
                std::memcpy(nw.na_w_w[r],  na_w_w  + r * M + base, sizeof(float) * D_EXP);
                std::memcpy(nw.na_br_w[r], na_br_w + r * M + base, sizeof(float) * D_EXP);
            }
        }
    }

    int n_threads = 4;
    std::vector<SampleWorkspace> ws;
    std::vector<KVCache> kv_base_ws;
    std::vector<KVCache> kv_ws;
    std::vector<std::vector<float>> t_grads;

    explicit Engine(uint32_t seed, int threads) : n_threads(std::max(1, threads)) {
        params.assign(N_PARAMS, 0.0f);
        ema_params.assign(N_PARAMS, 0.0f);
        ref_params.assign(N_PARAMS, 0.0f);
        grok_ema.assign(N_PARAMS, 0.0f);
        opt_m.assign(N_PARAMS, 0.0f);
        opt_v.assign(N_PARAMS, 0.0f);
        ws.resize(n_threads);
        kv_base_ws.resize(n_threads);
        kv_ws.resize(n_threads);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        auto hint_hp = [](void* ptr, size_t bytes) noexcept {
            uintptr_t p = reinterpret_cast<uintptr_t>(ptr) & ~uintptr_t(4095);
            size_t len = bytes + (reinterpret_cast<uintptr_t>(ptr) - p);
            ::madvise(reinterpret_cast<void*>(p), len, MADV_HUGEPAGE);
        };
        hint_hp(ws.data(),         ws.size()         * sizeof(SampleWorkspace));
        hint_hp(kv_base_ws.data(), kv_base_ws.size() * sizeof(KVCache));
        hint_hp(kv_ws.data(),      kv_ws.size()      * sizeof(KVCache));
#endif
        t_grads.resize(n_threads, std::vector<float>(N_PARAMS, 0.0f));
        init_params(seed);
    }

    void init_params(uint32_t seed) {
        std::mt19937 rng(seed);
        auto randn = [&](int off, int n, float std_v) {
            std::normal_distribution<float> dist(0.0f, std_v);
            for (int i = 0; i < n; ++i) params[off + i] = dist(rng);
        };
        auto randu = [&](int off, int n, float bound) {
            std::uniform_real_distribution<float> dist(-bound, bound);
            for (int i = 0; i < n; ++i) params[off + i] = dist(rng);
        };
        auto fill = [&](int off, int n, float v) {
            std::fill_n(params.data() + off, n, v);
        };

        randn(Layout::tok_emb, V * D, 1.0f / std::sqrt(static_cast<float>(D)));
        fill(Layout::norm1, L * D, 1.0f);
        fill(Layout::norm2, L * D, 1.0f);
        fill(Layout::norm_f, D, 1.0f);

        randu(Layout::w_qkv, N_ATTN * 3 * D * D, 1.0f / std::sqrt(static_cast<float>(D)));
        randu(Layout::w_proj, N_ATTN * D * D, 1.0f / std::sqrt(static_cast<float>(D)));
        fill(Layout::conv_w0, 3 * D, 0.0f);
        fill(Layout::conv_w1, 3 * D, 0.2f);
        fill(Layout::conv_w2, 3 * D, 0.8f);
        randu(Layout::conv_gate, D, 1.0f / std::sqrt(static_cast<float>(D)));
        fill(Layout::conv_loop_bias, L, 0.0f);      // neutral 50/50 conv gate across all loops
        fill(Layout::qkv_loop_mod, L * 3 * D, 0.0f);// neutral 2*sigmoid(0) = 1.0 identity Q/K/V modulation
        randn(Layout::qkv_dyn_u, N_ATTN * QKV_R * D, 0.10f);
        fill(Layout::qkv_dyn_v, N_ATTN * QKV_R * 3 * D, 0.0f); // AdaLN-Zero: zero step-0 noise

        fill(Layout::q_norm, N_ATTN * DH, 1.0f);
        fill(Layout::k_norm, N_ATTN * DH, 1.0f);
        fill(Layout::dot_loop_b, L * H, std::sqrt(static_cast<float>(DH)));
        randn(Layout::dot_w, N_ATTN * H * D, 0.05f);
        fill(Layout::dist_loop_b, L * H, 0.15f);
        randn(Layout::dist_w, N_ATTN * H * D, 0.05f);
        fill(Layout::log_alpha, N_ATTN * H, 0.15f);
        fill(Layout::rel_bias, N_ATTN * H * MAX_T, 0.0f);
        fill(Layout::rho_loop_b, L * H, -0.25f);    // ~56% Softmax / ~44% MaxCenteredSparse at init (sharper copy!)
        randn(Layout::rho_w, N_ATTN * H * D, 0.05f);
        fill(Layout::sparse_margin, L * H, 0.2f);   // softplus(0.2)+0.1 ~= 0.90 sharp margin below max_s
        fill(Layout::sparse_quad, L * H, 0.0f);
        fill(Layout::attn_act_w, N_ATTN * H * 2 * D, 0.0f); // AdaLN-Zero: clean early attention alignment
        randu(Layout::val_gate_w, N_ATTN * H * D, 1.0f / std::sqrt(static_cast<float>(D)));
        fill(Layout::val_gate_b, N_ATTN * H, 1.0f);
        fill(Layout::proj_loop_mod, L * D, 0.0f);
        fill(Layout::proj_dyn_v, N_ATTN * QKV_R * D, 0.0f); // AdaLN-Zero: zero step-0 noise
        fill(Layout::v_res_logit, L * H, 0.0f);     // neutral 50/50 ResFormer value residual across all loops & heads

        randu(Layout::w1, E * D_EXP * D, 1.0f / std::sqrt(static_cast<float>(D)));
        randu(Layout::w2, E * D_EXP * D, 1.0f / std::sqrt(static_cast<float>(D_EXP)));

        fill(Layout::sh_tau, M, 0.05f);
        fill(Layout::sh_gamma, M, 0.35f);
        for (int i = 0; i < M; ++i) {
            params[Layout::sh_omega + i] = 0.8f + 2.0f * (static_cast<float>(i) / static_cast<float>(M - 1));
        }
        fill(Layout::sh_kappa, M, 0.15f);

        randu(Layout::act_router, P_ACT * D, 1.0f / std::sqrt(static_cast<float>(D)));
        fill(Layout::act_bias, L * P_ACT, 0.0f);
        randn(Layout::act_u, ACT_R * D, 0.10f);
        fill(Layout::act_v, P_ACT * ACT_R * M, 0.0f);       // AdaLN-Zero: zero step-0 noise
        fill(Layout::act_nb, P_ACT * M, 0.0f);
        // NeuroAttn v3.1: Sharp Tri-Role Softmax (beta=2.5, bias=-0.5 -> p_ffn~0.64, p_attn~0.18, p_bridge~0.18)
        randn(Layout::na_router, NA_ROLES * D, 0.05f);
        fill(Layout::na_bias, L * NA_ROLES, -0.5f);
        randn(Layout::na_v, NA_ROLES * ACT_R * M, 0.03f);
        fill(Layout::na_nb, NA_ROLES * M, 0.0f);
        randn(Layout::na_u, D_EXP * D, 1.0f / std::sqrt(static_cast<float>(D)));
        fill(Layout::na_s, M, 0.0f);                        // AdaLN-Zero: direct 16D attention readout
        fill(Layout::na_w, NA_R_LOW * M, 0.0f);             // AdaLN-Zero: rank-2 global attention broadcast
        fill(Layout::na_gamma, M, 0.0f);                    // AdaLN-Zero: Bridge bilinear FFNxAttn bind
        fill(Layout::na_ab, P_ACT * M, 0.0f);
        fill(Layout::na_fb_v, NA_R * D, 0.0f);              // AdaLN-Zero: cross-loop attn feedback
        fill(Layout::na_fb_br_v, NA_R * D, 0.0f);           // AdaLN-Zero: cross-loop bridge feedback
        // Causal Delta-Rule Fast-Weight Working Memory (S_t in R^{8x16}) + Full-Rank 16D Bridge readout
        randn(Layout::fw_k, FW_R * D, 0.15f);
        randn(Layout::fw_v, FW_D * D, 0.12f);
        randn(Layout::fw_q, FW_R * D, 0.15f);
        randn(Layout::fw_gate_w, 2 * D, 0.05f);
        for (int l = 0; l < L; ++l) {
            params[Layout::fw_gate_b + l * 2 + 0] =  1.5f;  // lam ~ 0.82
            params[Layout::fw_gate_b + l * 2 + 1] = -1.0f;  // bet ~ 0.27
        }
        randn(Layout::fw_rot, FW_D * FW_D, 0.05f);
        for (int d = 0; d < FW_D; ++d) params[Layout::fw_rot + d * FW_D + d] += 1.0f; // near-identity full-rank 16D!
        randn(Layout::fw_u, NA_R_LOW * FW_D, 0.15f);
        fill(Layout::na_br_s, M, 0.0f);                     // AdaLN-Zero: direct 16D STM readout
        fill(Layout::na_br_w, NA_R_LOW * M, 0.0f);          // AdaLN-Zero: rank-2 global STM broadcast
        randn(Layout::loop_emb, L * D, 0.05f);

        // Cartesian Attention x FFN Product-Key Expert Router
        randn(Layout::exp_route_w, E * D, 0.08f);
        fill(Layout::exp_route_attn, E * D, 0.0f);          // AdaLN-Zero: clean early routing
        fill(Layout::exp_route_bind, E, 0.0f);              // AdaLN-Zero: bilinear bind
        fill(Layout::exp_route_bias, L * E, 0.0f);
        std::memset(route_bal, 0, sizeof(route_bal));

        fill(Layout::halt_delta_scale, L, 1.5f);
        fill(Layout::halt_bias, L, -2.2f);
        fill(Layout::in_gate, L, 0.12f);
        fill(Layout::loop_mix, L * L, 0.0f);

        // mHC Harvard Split-Bus (s0 = Compute/Control Bus, s1 = Persistent Memory/Data Bus, 0 extra params!)
        fill(Layout::mhc_mix, L, -1.5f);       // ~0.18 cross-bus exchange (82% lane retention!)
        fill(Layout::mhc_pre, L, 1.0f);        // ~0.73 read from s0 (Compute Bus) + 0.27 s1 (Data Bus)
        for (int l = 0; l < L; ++l) {
            params[Layout::mhc_post + l * 2 + 0] = 0.0f;   // 2*sig(0)=1.0 write to s0 (Compute Bus)
            params[Layout::mhc_post + l * 2 + 1] = 0.0f;   // 2*sig(0)=1.0 write to s1 (Data Bus)
        }
        fill(Layout::mhc_read, L, 0.0f);       // 0.50 s0 + 0.50 s1 balanced Harvard readout
        fill(Layout::harv_s0_gate, L, 0.0f);   // 0.50 neutral per-loop w2->s0 protection (0=full, 1=protected)
        fill(Layout::mhc_read_w, D, 0.0f);     // 0.0 neutral per-token Harvard readout slope (input-dependent mhc_read)

        // MTP-2 (training-only lookahead heads for y[t+1] and y[t+2])
        randu(Layout::mtp1_v, MTP_R * D, 1.0f / std::sqrt(static_cast<float>(D)));
        randn(Layout::mtp1_u, D * MTP_R, 0.02f);
        randu(Layout::mtp2_v, MTP_R * D, 1.0f / std::sqrt(static_cast<float>(D)));
        randn(Layout::mtp2_u, D * MTP_R, 0.02f);

        ema_params = params;
        pack_weights(params.data());
    }

    // Forward pass for ONE sample (length T), writing full tape for backward or diagnostics
    void forward_sample(const int32_t* x_ids, int T, SampleWorkspace& w,
                        float& out_l1, float& out_af, float& out_depth,
                        const float* P_override = nullptr,
                        const uint8_t* mask = nullptr) const {
        [[assume(T > 0 && T <= MAX_T)]];
        const float* P = P_override ? P_override : params.data();
        const float* tok_emb = P + Layout::tok_emb;
        for (int t = 0; t < T; ++t) {
            int id = x_ids[t];
            std::memcpy(w.x0[t], tok_emb + id * D, sizeof(float) * D);
            std::memset(w.h_final[t], 0, sizeof(float) * D);
        }

        // Precompute loop-invariant log_alpha [N_ATTN][H]
        float alpha_log[N_ATTN][H];
        for (int b = 0; b < N_ATTN; ++b)
            for (int h = 0; h < H; ++h)
                alpha_log[b][h] = fast_softplus(P[Layout::log_alpha + b * H + h]);

        float survival[MAX_T];
        float exp_depth[MAX_T];
        for (int t = 0; t < T; ++t) {
            survival[t] = 1.0f;
            exp_depth[t] = 0.0f;
        }

        // mHC (n=2) parallel residual streams: s0 = identity stream, s1 = scratchpad/carry stream!
        alignas(32) float s0[MAX_T][D], s1[MAX_T][D], h_cur[MAX_T][D];
        for (int t = 0; t < T; ++t) {
            std::memcpy(s0[t], w.x0[t], sizeof(float) * D);
            std::memset(s1[t], 0, sizeof(float) * D);
            std::memcpy(h_cur[t], w.x0[t], sizeof(float) * D);
        }

        float l1_acc = 0.0f;
        float af_acc = 0.0f;

        for (int l = 0; l < L; ++l) {
            LoopTape& tp = w.tape[l];
            float ig = P[Layout::in_gate + l];
            float p_pre = fast_sigmoid(P[Layout::mhc_pre + l]);
            const float* n1_w = P + Layout::norm1 + l * D;
            const float* n2_w = P + Layout::norm2 + l * D;
            __m256 vig = _mm256_set1_ps(ig);
            __m256 vp0 = _mm256_set1_ps(p_pre);
            __m256 vp1 = _mm256_set1_ps(1.0f - p_pre);
            for (int t = 0; t < T; ++t) {
                std::memcpy(tp.h_prev[t], h_cur[t], sizeof(float) * D);
                std::memcpy(tp.s0_in[t], s0[t], sizeof(float) * D);
                std::memcpy(tp.s1_in[t], s1[t], sizeof(float) * D);
                for (int i = 0; i < D; i += 8) {
                    __m256 h_st = _mm256_fmadd_ps(vp0, _mm256_loadu_ps(s0[t] + i),
                                  _mm256_mul_ps(vp1, _mm256_loadu_ps(s1[t] + i)));
                    _mm256_storeu_ps(tp.h_in[t] + i, _mm256_fmadd_ps(vig, _mm256_loadu_ps(w.x0[t] + i), h_st));
                }
                rmsnorm_fwd32(tp.h_in[t], n1_w, tp.n1_raw[t], tp.n1_inv[t]);
                if (l == 0) {
                    std::memcpy(tp.n1_out[t], tp.n1_raw[t], sizeof(float) * D);
                } else {
                    const float* fb_prev = w.tape[l - 1].fb_c[t];
                    const float* fb_br_prev = w.tape[l - 1].fb_br_c[t];
                    const float* fb_v = P + Layout::na_fb_v;
                    const float* fb_br_v = P + Layout::na_fb_br_v;
                    __m256 f0 = _mm256_set1_ps(fb_prev[0]), f1 = _mm256_set1_ps(fb_prev[1]);
                    __m256 f2 = _mm256_set1_ps(fb_prev[2]), f3 = _mm256_set1_ps(fb_prev[3]);
                    __m256 b0 = _mm256_set1_ps(fb_br_prev[0]), b1 = _mm256_set1_ps(fb_br_prev[1]);
                    __m256 b2 = _mm256_set1_ps(fb_br_prev[2]), b3 = _mm256_set1_ps(fb_br_prev[3]);
                    for (int i = 0; i < D; i += 8) {
                        __m256 vfb = _mm256_fmadd_ps(f0, _mm256_loadu_ps(fb_v + 0 * D + i),
                                     _mm256_fmadd_ps(f1, _mm256_loadu_ps(fb_v + 1 * D + i),
                                     _mm256_fmadd_ps(f2, _mm256_loadu_ps(fb_v + 2 * D + i),
                                     _mm256_mul_ps(f3,   _mm256_loadu_ps(fb_v + 3 * D + i)))));
                        __m256 vbr = _mm256_fmadd_ps(b0, _mm256_loadu_ps(fb_br_v + 0 * D + i),
                                     _mm256_fmadd_ps(b1, _mm256_loadu_ps(fb_br_v + 1 * D + i),
                                     _mm256_fmadd_ps(b2, _mm256_loadu_ps(fb_br_v + 2 * D + i),
                                     _mm256_mul_ps(b3,   _mm256_loadu_ps(fb_br_v + 3 * D + i)))));
                        _mm256_storeu_ps(tp.n1_out[t] + i,
                            _mm256_add_ps(_mm256_loadu_ps(tp.n1_raw[t] + i), _mm256_add_ps(vfb, vbr)));
                    }
                }
            }

            // ---- Dynamic Per-Input & Per-Loop LearnedKernelAttention (2 Alternating Blocks, DH=16) ----
            const int blk = l & 1; // 0 = Local/Prev-Token block (l=0,2,4), 1 = Global Induction/Copy block (l=1,3,5)
            const float* w_qkv = P + Layout::w_qkv + blk * (3 * D * D);
            const float* cw0 = P + Layout::conv_w0;
            const float* cw1 = P + Layout::conv_w1;
            const float* cw2 = P + Layout::conv_w2;
            const float* cg_w = P + Layout::conv_gate;
            float cg_b = P[Layout::conv_loop_bias + l];
            const float* qm_lb = P + Layout::qkv_loop_mod + l * (3 * D);
            const float* qm_u  = P + Layout::qkv_dyn_u + blk * (QKV_R * D);
            const float* qm_v  = P + Layout::qkv_dyn_v + blk * (QKV_R * 3 * D);
            const __m256 v_two = _mm256_set1_ps(2.0f);

            // 4-token register-blocked SGEMM for QKV projection!
            gemm_nt_stripe_d32<12>(&tp.n1_out[0][0], D, packed.w_qkv_stripe[blk], &tp.qkv_raw[0][0], 3 * D, T);

            for (int t = 0; t < T; ++t) {
                float cg = fast_sigmoid(dot32(cg_w, tp.n1_out[t]) + cg_b);
                tp.c_gate[t] = cg;
                float om_cg = 1.0f - cg;
                __m256 vcg = _mm256_set1_ps(cg);
                __m256 vom = _mm256_set1_ps(om_cg);
                float mc0 = dot32(qm_u + 0 * D, tp.n1_out[t]);
                float mc1 = dot32(qm_u + 1 * D, tp.n1_out[t]);
                tp.qkv_mc[t][0] = mc0;
                tp.qkv_mc[t][1] = mc1;
                __m256 vmc0 = _mm256_set1_ps(mc0);
                __m256 vmc1 = _mm256_set1_ps(mc1);
                alignas(32) float qkv_v[3 * D];
                for (int r = 0; r < 3 * D; r += 8) {
                    __m256 raw0 = _mm256_loadu_ps(tp.qkv_raw[t] + r);
                    __m256 cv = _mm256_mul_ps(raw0, _mm256_loadu_ps(cw2 + r));
                    if (t >= 1) cv = _mm256_fmadd_ps(_mm256_loadu_ps(tp.qkv_raw[t - 1] + r), _mm256_loadu_ps(cw1 + r), cv);
                    if (t >= 2) cv = _mm256_fmadd_ps(_mm256_loadu_ps(tp.qkv_raw[t - 2] + r), _mm256_loadu_ps(cw0 + r), cv);
                    _mm256_storeu_ps(tp.qkv_c[t] + r, cv);
                    __m256 vpre = _mm256_fmadd_ps(vcg, cv, _mm256_mul_ps(vom, raw0));
                    __m256 vrm  = _mm256_fmadd_ps(vmc0, _mm256_loadu_ps(qm_v + 0 * (3 * D) + r),
                                  _mm256_fmadd_ps(vmc1, _mm256_loadu_ps(qm_v + 1 * (3 * D) + r),
                                  _mm256_loadu_ps(qm_lb + r)));
                    __m256 vmod = _mm256_mul_ps(v_two, fast_sigmoid8(vrm));
                    _mm256_storeu_ps(qkv_v + r, _mm256_mul_ps(vpre, vmod));
                }
                for (int h = 0; h < H; ++h) {
                    std::memcpy(tp.q_raw[h][t], qkv_v + h * DH, sizeof(float) * DH);
                    std::memcpy(tp.k_raw[h][t], qkv_v + D + h * DH, sizeof(float) * DH);
                    std::memcpy(tp.v_raw[h][t], qkv_v + 2 * D + h * DH, sizeof(float) * DH);
                }
            }

            // Per-Head ResFormer Value Residual: blend Loop 0 raw values V^(0) into V^(l)
            if (l == 0) {
                for (int h = 0; h < H; ++h)
                    for (int t = 0; t < T; ++t)
                        std::memcpy(tp.v_mat[h][t], tp.v_raw[h][t], sizeof(float) * DH);
            } else {
                for (int h = 0; h < H; ++h) {
                    float vr = fast_sigmoid(P[Layout::v_res_logit + l * H + h]);
                    __m256 vvr = _mm256_set1_ps(vr);
                    __m256 vom = _mm256_set1_ps(1.0f - vr);
                    for (int t = 0; t < T; ++t)
                        for (int k = 0; k < DH; k += 8)
                            _mm256_storeu_ps(tp.v_mat[h][t] + k,
                                _mm256_fmadd_ps(vvr, _mm256_loadu_ps(w.tape[0].v_mat[h][t] + k),
                                                _mm256_mul_ps(vom, _mm256_loadu_ps(tp.v_raw[h][t] + k))));
                }
            }

            // QK-RMSNorm + RoPE (DH=16 -> 8 RoPE frequency pairs!)
            const float* qn_w = P + Layout::q_norm + blk * DH;
            const float* kn_w = P + Layout::k_norm + blk * DH;
            for (int h = 0; h < H; ++h) {
                for (int t = 0; t < T; ++t) {
                    alignas(32) float qn[DH], kn[DH];
                    rmsnorm_fwd16(tp.q_raw[h][t], qn_w, qn, tp.q_inv[h][t]);
                    rmsnorm_fwd16(tp.k_raw[h][t], kn_w, kn, tp.k_inv[h][t]);
                    for (int p = 0; p < DH / 2; ++p) {
                        float cs = tables.rope_cos[t][p], sn = tables.rope_sin[t][p];
                        tp.q_rot[h][t][2 * p]     = qn[2 * p] * cs - qn[2 * p + 1] * sn;
                        tp.q_rot[h][t][2 * p + 1] = qn[2 * p] * sn + qn[2 * p + 1] * cs;
                        tp.k_rot[h][t][2 * p]     = kn[2 * p] * cs - kn[2 * p + 1] * sn;
                        tp.k_rot[h][t][2 * p + 1] = kn[2 * p] * sn + kn[2 * p + 1] * cs;
                    }
                }
            }

            // Dynamic per-input & per-loop 2-kernel attention (Softmax + MaxCenteredSparse)
            const float* sp_mg = P + Layout::sparse_margin + l * H;
            const float* sp_qd = P + Layout::sparse_quad + l * H;
            const float* dot_lb = P + Layout::dot_loop_b + l * H;
            const float* dot_w  = P + Layout::dot_w + blk * (H * D);
            const float* dist_lb = P + Layout::dist_loop_b + l * H;
            const float* dist_w  = P + Layout::dist_w + blk * (H * D);
            const float* rho_lb = P + Layout::rho_loop_b + l * H;
            const float* rho_w  = P + Layout::rho_w + blk * (H * D);
            const float* rel_b  = P + Layout::rel_bias + blk * (H * MAX_T);
            const float* aa_w   = P + Layout::attn_act_w + blk * (H * 2 * D);
            for (int t = 0; t < T; ++t) std::memset(tp.attn_v[t], 0, sizeof(float) * D);

            alignas(32) float sc_row[MAX_T];
            const __m256 v_zero = _mm256_setzero_ps();
            for (int h = 0; h < H; ++h) {
                const float* rbh = rel_b + h * MAX_T;
                const float* rw_h = rho_w + h * D;
                const float* aaw_mg = aa_w + (h * 2 + 0) * D;
                const float* aaw_qd = aa_w + (h * 2 + 1) * D;
                alignas(32) float k_t[DH][MAX_T];
                for (int t = 0; t < T; ++t) {
                    const float* kr = tp.k_rot[h][t];
                    for (int d = 0; d < DH; ++d) k_t[d][t] = kr[d];
                }
                const __m256i v_rev8 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
                const __m256i v_idx8_0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
                const __m256i v_eight_i = _mm256_set1_epi32(8);

                alignas(32) float sc_mat[4][MAX_T];
                alignas(32) float aw_mat[4][MAX_T];
                alignas(32) float raw_mc_tmp[MAX_T];
                for (int i0 = 0; i0 < T; i0 += 4) {
                    const int nb = std::min(4, T - i0);
                    float aq_arr[4], omaq_arr[4], marg_arr[4], wmc_arr[4], wsm_arr[4], qks_arr[4], dbt_arr[4];
                    for (int q = 0; q < nb; ++q) {
                        const int i = i0 + q;
                        float mg_p = sp_mg[h] + dot32(aaw_mg, tp.n1_out[i]);
                        float qd_p = sp_qd[h] + dot32(aaw_qd, tp.n1_out[i]);
                        tp.dyn_mg_pre[h][i] = mg_p;
                        tp.dyn_qd_pre[h][i] = qd_p;
                        float aq_h = fast_sigmoid(qd_p);
                        aq_arr[q] = aq_h;
                        omaq_arr[q] = 1.0f - aq_h;
                        marg_arr[q] = fast_softplus(mg_p) + 0.1f;

                        float dot_v = dot_lb[h] + dot32(dot_w + h * D, tp.n1_out[i]);
                        float dist_p = dist_lb[h] + dot32(dist_w + h * D, tp.n1_out[i]);
                        float ds = fast_softplus(dist_p);
                        float w_mc = fast_sigmoid(rho_lb[h] + dot32(rw_h, tp.n1_out[i]));
                        wmc_arr[q] = w_mc;
                        wsm_arr[q] = 1.0f - w_mc;

                        tp.dyn_dot[h][i] = dot_v;
                        tp.dyn_dist_pre[h][i] = dist_p;
                        tp.dyn_w_mc[h][i] = w_mc;

                        float dot_c = (dot_v + ds * (2.0f * INV_SQRT_DH)) * INV_SQRT_DH;
                        float dist_b = -2.0f * ds;
                        float temp = (1.0f + alpha_log[blk][h] * tables.log_pos[i]) * INV_SQRT_DH;
                        qks_arr[q] = dot_c * temp;
                        dbt_arr[q] = dist_b * temp;
                    }

                    // 4-query tiled Q @ K^T over shared causal prefix j = 0 .. j_vec (4x less k_t loads!)
                    const int j_vec = (nb == 4) ? ((i0 + 1) & ~7) : 0;
                    __m256 vmax0 = _mm256_set1_ps(-1e30f), vmax1 = vmax0, vmax2 = vmax0, vmax3 = vmax0;
                    __m256i varg0 = _mm256_setzero_si256(), varg1 = varg0, varg2 = varg0, varg3 = varg0;
                    if (nb == 4 && j_vec > 0) {
                        const float* q0 = tp.q_rot[h][i0 + 0];
                        const float* q1 = tp.q_rot[h][i0 + 1];
                        const float* q2 = tp.q_rot[h][i0 + 2];
                        const float* q3 = tp.q_rot[h][i0 + 3];
                        const __m256 vqs0 = _mm256_set1_ps(qks_arr[0]), vdb0 = _mm256_set1_ps(dbt_arr[0]);
                        const __m256 vqs1 = _mm256_set1_ps(qks_arr[1]), vdb1 = _mm256_set1_ps(dbt_arr[1]);
                        const __m256 vqs2 = _mm256_set1_ps(qks_arr[2]), vdb2 = _mm256_set1_ps(dbt_arr[2]);
                        const __m256 vqs3 = _mm256_set1_ps(qks_arr[3]), vdb3 = _mm256_set1_ps(dbt_arr[3]);
                        __m256i vj_vec = v_idx8_0;
                        for (int j = 0; j < j_vec; j += 8) {
                            __m256 kd = _mm256_loadu_ps(k_t[0] + j);
                            __m256 c0 = _mm256_mul_ps(_mm256_broadcast_ss(q0), kd);
                            __m256 c1 = _mm256_mul_ps(_mm256_broadcast_ss(q1), kd);
                            __m256 c2 = _mm256_mul_ps(_mm256_broadcast_ss(q2), kd);
                            __m256 c3 = _mm256_mul_ps(_mm256_broadcast_ss(q3), kd);
                            for (int d = 1; d < DH; ++d) {
                                kd = _mm256_loadu_ps(k_t[d] + j);
                                c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(q0 + d), kd, c0);
                                c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(q1 + d), kd, c1);
                                c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(q2 + d), kd, c2);
                                c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(q3 + d), kd, c3);
                            }
                            __m256 rb0 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(rbh + i0 + 0 - j - 7), v_rev8);
                            __m256 rb1 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(rbh + i0 + 1 - j - 7), v_rev8);
                            __m256 rb2 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(rbh + i0 + 2 - j - 7), v_rev8);
                            __m256 rb3 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(rbh + i0 + 3 - j - 7), v_rev8);
                            c0 = _mm256_fmadd_ps(c0, vqs0, _mm256_add_ps(vdb0, rb0));
                            c1 = _mm256_fmadd_ps(c1, vqs1, _mm256_add_ps(vdb1, rb1));
                            c2 = _mm256_fmadd_ps(c2, vqs2, _mm256_add_ps(vdb2, rb2));
                            c3 = _mm256_fmadd_ps(c3, vqs3, _mm256_add_ps(vdb3, rb3));
                            _mm256_store_ps(sc_mat[0] + j, c0);
                            _mm256_store_ps(sc_mat[1] + j, c1);
                            _mm256_store_ps(sc_mat[2] + j, c2);
                            _mm256_store_ps(sc_mat[3] + j, c3);
                            __m256 cmp;
                            cmp = _mm256_cmp_ps(c0, vmax0, _CMP_GT_OQ); vmax0 = _mm256_max_ps(vmax0, c0);
                            varg0 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(varg0), _mm256_castsi256_ps(vj_vec), cmp));
                            cmp = _mm256_cmp_ps(c1, vmax1, _CMP_GT_OQ); vmax1 = _mm256_max_ps(vmax1, c1);
                            varg1 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(varg1), _mm256_castsi256_ps(vj_vec), cmp));
                            cmp = _mm256_cmp_ps(c2, vmax2, _CMP_GT_OQ); vmax2 = _mm256_max_ps(vmax2, c2);
                            varg2 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(varg2), _mm256_castsi256_ps(vj_vec), cmp));
                            cmp = _mm256_cmp_ps(c3, vmax3, _CMP_GT_OQ); vmax3 = _mm256_max_ps(vmax3, c3);
                            varg3 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(varg3), _mm256_castsi256_ps(vj_vec), cmp));
                            vj_vec = _mm256_add_epi32(vj_vec, v_eight_i);
                        }
                    }

                    const int max_j = i0 + nb - 1;
                    for (int q = 0; q < nb; ++q) {
                        const int i = i0 + q;
                        const float aq_h = aq_arr[q], one_m_aq_h = omaq_arr[q], margin_h = marg_arr[q];
                        const float w_mc = wmc_arr[q], w_sm = wsm_arr[q], qk_s = qks_arr[q], db_t = dbt_arr[q];
                        const __m256 v_aq = _mm256_set1_ps(aq_h), v_omaq = _mm256_set1_ps(one_m_aq_h);
                        float max_tok = -1e30f;
                        int arg_max = 0;
                        int j = j_vec;
                        if (nb == 4 && j_vec > 0) {
                            alignas(32) float fm[8]; alignas(32) int fa[8];
                            __m256 vm = (q == 0) ? vmax0 : (q == 1) ? vmax1 : (q == 2) ? vmax2 : vmax3;
                            __m256i va = (q == 0) ? varg0 : (q == 1) ? varg1 : (q == 2) ? varg2 : varg3;
                            _mm256_store_ps(fm, vm); _mm256_store_si256(reinterpret_cast<__m256i*>(fa), va);
                            for (int r = 0; r < 8; ++r) {
                                if (fm[r] > max_tok) { max_tok = fm[r]; arg_max = fa[r]; }
                            }
                        } else if (nb < 4) {
                            const float* qi = tp.q_rot[h][i];
                            __m256 vqks8 = _mm256_set1_ps(qk_s), vdbt8 = _mm256_set1_ps(db_t);
                            __m256 vmax8 = _mm256_set1_ps(-1e30f);
                            __m256i varg8 = _mm256_setzero_si256(), vj_vec = v_idx8_0;
                            for (; j + 8 <= i + 1; j += 8) {
                                __m256 qk8 = _mm256_mul_ps(_mm256_broadcast_ss(qi), _mm256_loadu_ps(k_t[0] + j));
                                for (int d = 1; d < DH; ++d) qk8 = _mm256_fmadd_ps(_mm256_broadcast_ss(qi + d), _mm256_loadu_ps(k_t[d] + j), qk8);
                                __m256 rb8 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(rbh + i - j - 7), v_rev8);
                                __m256 sc8 = _mm256_fmadd_ps(qk8, vqks8, _mm256_add_ps(vdbt8, rb8));
                                _mm256_store_ps(sc_mat[q] + j, sc8);
                                __m256 cmp = _mm256_cmp_ps(sc8, vmax8, _CMP_GT_OQ);
                                vmax8 = _mm256_max_ps(vmax8, sc8);
                                varg8 = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(varg8), _mm256_castsi256_ps(vj_vec), cmp));
                                vj_vec = _mm256_add_epi32(vj_vec, v_eight_i);
                            }
                            if (j > 0) {
                                alignas(32) float fm[8]; alignas(32) int fa[8];
                                _mm256_store_ps(fm, vmax8); _mm256_store_si256(reinterpret_cast<__m256i*>(fa), varg8);
                                for (int r = 0; r < 8; ++r) {
                                    if (fm[r] > max_tok) { max_tok = fm[r]; arg_max = fa[r]; }
                                }
                            }
                        }
                        for (; j <= i; ++j) {
                            float sc = dot16(tp.q_rot[h][i], tp.k_rot[h][j]) * qk_s + db_t + rbh[i - j];
                            sc_mat[q][j] = sc;
                            if (sc > max_tok) { max_tok = sc; arg_max = j; }
                        }

                        float mc_shift = margin_h - max_tok;
                        float* psm_row = w.attn_psm(l, h, i, T);
                        float* rmc_row = w.attn_rmc(l, h, i, T);
                        j = 0;
                        __m256 vmax = _mm256_set1_ps(max_tok), vmcsh = _mm256_set1_ps(mc_shift);
                        __m256 vsm_sum = v_zero, vmc_sum = v_zero;
                        for (; j + 8 <= i + 1; j += 8) {
                            __m256 sc = _mm256_load_ps(sc_mat[q] + j);
                            __m256 ex = fast_exp8_neg(_mm256_sub_ps(sc, vmax));
                            _mm256_storeu_ps(psm_row + j, ex);
                            vsm_sum = _mm256_add_ps(vsm_sum, ex);
                            __m256 rc = _mm256_max_ps(v_zero, _mm256_add_ps(sc, vmcsh));
                            _mm256_storeu_ps(rmc_row + j, rc);
                            __m256 raw_c = _mm256_mul_ps(rc, _mm256_fmadd_ps(v_aq, rc, v_omaq));
                            _mm256_store_ps(raw_mc_tmp + j, raw_c);
                            vmc_sum = _mm256_add_ps(vmc_sum, raw_c);
                        }
                        float sm_sum = hsum256(vsm_sum), mc_sum = hsum256(vmc_sum);
                        for (; j <= i; ++j) {
                            float sc = sc_mat[q][j];
                            float ex = fast_exp(sc - max_tok);
                            psm_row[j] = ex; sm_sum += ex;
                            float rc = sc + mc_shift; rc = rc > 0.0f ? rc : 0.0f;
                            rmc_row[j] = rc;
                            float raw_c = rc * (one_m_aq_h + aq_h * rc);
                            raw_mc_tmp[j] = raw_c; mc_sum += raw_c;
                        }
                        float inv_sm = 1.0f / sm_sum;
                        float inv_mc = 1.0f / (mc_sum + 1e-6f);
                        tp.mc_sum[h][i] = mc_sum;
                        tp.max_tok[h][i] = max_tok;
                        tp.arg_max[h][i] = static_cast<int16_t>(arg_max);

                        __m256 vism = _mm256_set1_ps(inv_sm);
                        __m256 vw0 = _mm256_set1_ps(w_sm), vw2s = _mm256_set1_ps(w_mc * inv_mc);
                        int jj = 0;
                        for (; jj + 8 <= i + 1; jj += 8) {
                            __m256 psm = _mm256_mul_ps(_mm256_loadu_ps(psm_row + jj), vism);
                            _mm256_storeu_ps(psm_row + jj, psm);
                            _mm256_store_ps(aw_mat[q] + jj, _mm256_fmadd_ps(vw0, psm, _mm256_mul_ps(vw2s, _mm256_load_ps(raw_mc_tmp + jj))));
                        }
                        for (; jj <= i; ++jj) {
                            float psm = psm_row[jj] * inv_sm;
                            psm_row[jj] = psm;
                            aw_mat[q][jj] = w_sm * psm + (w_mc * inv_mc) * raw_mc_tmp[jj];
                        }
                        for (int z = i + 1; z <= max_j; ++z) aw_mat[q][z] = 0.0f;
                    }

                    // 4-query tiled aw @ V (loads tp.v_mat[h][j] ONCE for 4 queries, 8 FMA chains!)
                    if (nb == 4) {
                        __m256 o00 = v_zero, o01 = v_zero, o10 = v_zero, o11 = v_zero;
                        __m256 o20 = v_zero, o21 = v_zero, o30 = v_zero, o31 = v_zero;
                        for (int jj = 0; jj <= max_j; ++jj) {
                            __m256 v0 = _mm256_loadu_ps(tp.v_mat[h][jj]);
                            __m256 v1 = _mm256_loadu_ps(tp.v_mat[h][jj] + 8);
                            __m256 a0 = _mm256_broadcast_ss(aw_mat[0] + jj);
                            __m256 a1 = _mm256_broadcast_ss(aw_mat[1] + jj);
                            __m256 a2 = _mm256_broadcast_ss(aw_mat[2] + jj);
                            __m256 a3 = _mm256_broadcast_ss(aw_mat[3] + jj);
                            o00 = _mm256_fmadd_ps(a0, v0, o00); o01 = _mm256_fmadd_ps(a0, v1, o01);
                            o10 = _mm256_fmadd_ps(a1, v0, o10); o11 = _mm256_fmadd_ps(a1, v1, o11);
                            o20 = _mm256_fmadd_ps(a2, v0, o20); o21 = _mm256_fmadd_ps(a2, v1, o21);
                            o30 = _mm256_fmadd_ps(a3, v0, o30); o31 = _mm256_fmadd_ps(a3, v1, o31);
                        }
                        _mm256_storeu_ps(tp.attn_v[i0 + 0] + h * DH, o00); _mm256_storeu_ps(tp.attn_v[i0 + 0] + h * DH + 8, o01);
                        _mm256_storeu_ps(tp.attn_v[i0 + 1] + h * DH, o10); _mm256_storeu_ps(tp.attn_v[i0 + 1] + h * DH + 8, o11);
                        _mm256_storeu_ps(tp.attn_v[i0 + 2] + h * DH, o20); _mm256_storeu_ps(tp.attn_v[i0 + 2] + h * DH + 8, o21);
                        _mm256_storeu_ps(tp.attn_v[i0 + 3] + h * DH, o30); _mm256_storeu_ps(tp.attn_v[i0 + 3] + h * DH + 8, o31);
                    } else {
                        for (int q = 0; q < nb; ++q) {
                            const int i = i0 + q;
                            __m256 v_acc0 = v_zero, v_acc1 = v_zero;
                            for (int jj = 0; jj <= i; ++jj) {
                                __m256 va = _mm256_broadcast_ss(aw_mat[q] + jj);
                                v_acc0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(tp.v_mat[h][jj]), v_acc0);
                                v_acc1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(tp.v_mat[h][jj] + 8), v_acc1);
                            }
                            _mm256_storeu_ps(tp.attn_v[i] + h * DH, v_acc0);
                            _mm256_storeu_ps(tp.attn_v[i] + h * DH + 8, v_acc1);
                        }
                    }
                }
            }

            // Per-head scalar val_gate + Per-loop/Per-input 32-ch proj modulation + 4-token SGEMM w_proj + residual
            const float* vg_w = P + Layout::val_gate_w + blk * (H * D);
            const float* vg_b = P + Layout::val_gate_b + blk * H;
            const float* pm_lb = P + Layout::proj_loop_mod + l * D;
            const float* pm_v  = P + Layout::proj_dyn_v + blk * (QKV_R * D);
            const float* w_proj = P + Layout::w_proj + blk * (D * D);
            for (int t = 0; t < T; ++t) {
                __m256 vmc0 = _mm256_set1_ps(tp.qkv_mc[t][0]);
                __m256 vmc1 = _mm256_set1_ps(tp.qkv_mc[t][1]);
                for (int h = 0; h < H; ++h) {
                    float vg = fast_sigmoid(dot32(vg_w + h * D, tp.n1_out[t]) + vg_b[h]);
                    tp.v_gate[t][h] = vg;
                    __m256 vvg = _mm256_set1_ps(vg);
                    for (int o = 0; o < DH; o += 8) {
                        int d = h * DH + o;
                        __m256 vrm = _mm256_fmadd_ps(vmc0, _mm256_loadu_ps(pm_v + 0 * D + d),
                                     _mm256_fmadd_ps(vmc1, _mm256_loadu_ps(pm_v + 1 * D + d),
                                     _mm256_loadu_ps(pm_lb + d)));
                        __m256 vpm = _mm256_mul_ps(v_two, fast_sigmoid8(vrm));
                        _mm256_storeu_ps(w.gated_buf[t] + d,
                            _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(tp.attn_v[t] + d), vvg), vpm));
                    }
                }
            }
            alignas(32) float proj_all[MAX_T][D];
            gemm_nt_stripe_d32<4>(&w.gated_buf[0][0], D, packed.w_proj_stripe[blk], &proj_all[0][0], D, T);
            __m256 vrs = _mm256_set1_ps(RES_SCALE);
            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < D; i += 8) {
                    _mm256_storeu_ps(tp.h_mid[t] + i,
                        _mm256_fmadd_ps(vrs, _mm256_loadu_ps(proj_all[t] + i), _mm256_loadu_ps(tp.h_in[t] + i)));
                }
                rmsnorm_fwd32(tp.h_mid[t], n2_w, tp.x_norm[t], tp.n2_inv[t]);
                rmsnorm_fwd32(tp.s1_in[t], n2_w, tp.s1_norm[t], tp.s1_inv[t]);
            }

            // ---- NeuroAttn v3.3 (Harvard Split-Bus): s0 = Compute/Control Bus, s1 = Persistent Memory/Data Bus (58,824 params!) ----
            const float* w1 = P + Layout::w1;
            const float* w2 = P + Layout::w2;
            const float* tau = P + Layout::sh_tau;
            const float* gam = P + Layout::sh_gamma;
            const float* omg = P + Layout::sh_omega;
            const float* ar_w = P + Layout::act_router;
            const float* ar_b = P + Layout::act_bias + l * P_ACT;
            const float* au_w = P + Layout::act_u;
            const float* av_w = P + Layout::act_v;
            const float* anb  = P + Layout::act_nb;
            const float* na_r_w = P + Layout::na_router;
            const float* na_r_b = P + Layout::na_bias + l * NA_ROLES;
            const float* na_v_w = P + Layout::na_v;
            const float* na_b_w = P + Layout::na_nb;
            const float* na_u_w = P + Layout::na_u;
            const float* na_s_w = P + Layout::na_s;
            const float* na_w_w = P + Layout::na_w;
            const float* na_gam = P + Layout::na_gamma;
            const float* na_ab_w = P + Layout::na_ab;
            const float* fw_k_w = P + Layout::fw_k;
            const float* fw_v_w = P + Layout::fw_v;
            const float* fw_q_w = P + Layout::fw_q;
            const float* fw_g_w = P + Layout::fw_gate_w;
            const float* fw_g_b = P + Layout::fw_gate_b + l * 2;
            const float* fw_rot_w = P + Layout::fw_rot;
            const float* fw_u_w = P + Layout::fw_u;
            const float* na_br_s = P + Layout::na_br_s;
            const float* na_br_w = P + Layout::na_br_w;
            const float* lemb = P + Layout::loop_emb + l * D;
            const float* er_w = P + Layout::exp_route_w;
            const float* er_a = P + Layout::exp_route_attn;
            const float* er_bd = P + Layout::exp_route_bind;
            const float* er_b = P + Layout::exp_route_bias + l * E;

            const __m256 v_one  = _mm256_set1_ps(1.0f);
            const __m256 v_two_f = _mm256_set1_ps(2.0f);
            const __m256 v_half_f = _mm256_set1_ps(0.5f);
            const __m256 v_four = _mm256_set1_ps(4.0f);
            const __m256 v_mhalf = _mm256_set1_ps(-0.5f);
            const __m256 v_inv_sqp = _mm256_set1_ps(INV_SQRT_P);
            const __m256 vms = _mm256_set1_ps(RES_SCALE * INV_SQRT_E);
            const float inv_kact = 1.0f / static_cast<float>(K_ACT);

            // Causal Delta-Rule Fast-Weight Working Memory state S_t in R^{8x16} (512 bytes, L1-resident!)
            alignas(32) float fw_S[FW_R][FW_D]{};

            alignas(32) float moe_out[MAX_T][D];
            alignas(32) float moe_d[MAX_T][D];
            alignas(32) float x_ffn_buf[MAX_T][D];
            alignas(32) float x_cond_all[MAX_T][D];
            alignas(32) float r_sf_all[MAX_T][E];
            alignas(32) float r_sa_all[MAX_T][E];
            float tc_buf[MAX_T][2];
            int16_t exp_tok[E][MAX_T];
            int8_t  exp_slot[E][MAX_T];
            int     exp_cnt_l[E]{};

            {
                __m256 vl0 = _mm256_loadu_ps(lemb),      vl1 = _mm256_loadu_ps(lemb + 8);
                __m256 vl2 = _mm256_loadu_ps(lemb + 16), vl3 = _mm256_loadu_ps(lemb + 24);
                for (int t = 0; t < T; ++t) {
                    _mm256_store_ps(x_cond_all[t],      _mm256_add_ps(_mm256_loadu_ps(tp.x_norm[t]),      vl0));
                    _mm256_store_ps(x_cond_all[t] + 8,  _mm256_add_ps(_mm256_loadu_ps(tp.x_norm[t] + 8),  vl1));
                    _mm256_store_ps(x_cond_all[t] + 16, _mm256_add_ps(_mm256_loadu_ps(tp.x_norm[t] + 16), vl2));
                    _mm256_store_ps(x_cond_all[t] + 24, _mm256_add_ps(_mm256_loadu_ps(tp.x_norm[t] + 24), vl3));
                }
            }
            // Batched zero-haddps vertical SIMD projections for Cartesian router & 16D NeuroAttn readout!
            gemm_nt_stripe_d32<3>(&x_cond_all[0][0], D, packed.er_w_stripe, &r_sf_all[0][0], E, T);
            gemm_nt_stripe_d32<3>(&tp.attn_v[0][0],  D, packed.er_a_stripe, &r_sa_all[0][0], E, T);
            gemm_nt_stripe_d32<2>(&tp.attn_v[0][0],  D, packed.na_u_stripe, &tp.na_a16[0][0], D_EXP, T);

            for (int t = 0; t < T; ++t) {
                const float* x_cond = x_cond_all[t];
                alignas(32) float x_mem[D];
                for (int i = 0; i < D; i += 8) {
                    _mm256_store_ps(x_mem + i, _mm256_add_ps(_mm256_loadu_ps(tp.s1_norm[t] + i), _mm256_loadu_ps(lemb + i)));
                }
                __m256 xm0 = _mm256_load_ps(x_mem),      xm1 = _mm256_load_ps(x_mem + 8);
                __m256 xm2 = _mm256_load_ps(x_mem + 16), xm3 = _mm256_load_ps(x_mem + 24);
                __m256 av0 = _mm256_loadu_ps(tp.attn_v[t]),      av1 = _mm256_loadu_ps(tp.attn_v[t] + 8);
                __m256 av2 = _mm256_loadu_ps(tp.attn_v[t] + 16), av3 = _mm256_loadu_ps(tp.attn_v[t] + 24);

                // ---- 1. Causal Delta-Rule Fast-Weight Working Memory Step (8x16, queried by Harvard Data Bus s1!) ----
                std::memcpy(tp.fw_S[t], fw_S, sizeof(fw_S));
                alignas(32) float k_raw[FW_R], v_fw[FW_D], q_fw[FW_R];
                for (int r = 0; r < FW_R; r += 4) dot32_4rows(fw_k_w + r * D, av0, av1, av2, av3, k_raw + r);
                float kn2 = 1e-6f;
                for (int r = 0; r < FW_R; ++r) kn2 += k_raw[r] * k_raw[r];
                float inv_k = 1.0f / std::sqrt(kn2);
                tp.fw_inv_k[t] = inv_k;
                for (int r = 0; r < FW_R; ++r) tp.fw_k_norm[t][r] = k_raw[r] * inv_k;
                for (int d = 0; d < FW_D; d += 4) dot32_4rows(fw_v_w + d * D, av0, av1, av2, av3, v_fw + d);
                for (int r = 0; r < FW_R; r += 4) dot32_4rows(fw_q_w + r * D, xm0, xm1, xm2, xm3, q_fw + r);
                for (int r = 0; r < FW_R; ++r) tp.fw_q_vec[t][r] = q_fw[r];
                float lam = fast_sigmoid(dot32(fw_g_w + 0 * D, x_mem) + fw_g_b[0]);
                float bet = fast_sigmoid(dot32(fw_g_w + 1 * D, x_mem) + fw_g_b[1]);
                tp.fw_lam[t] = lam;
                tp.fw_bet[t] = bet;

                __m256 v_pred0 = v_zero, v_pred1 = v_zero;
                for (int r = 0; r < FW_R; ++r) {
                    __m256 vkr = _mm256_set1_ps(tp.fw_k_norm[t][r]);
                    v_pred0 = _mm256_fmadd_ps(vkr, _mm256_loadu_ps(fw_S[r]),     v_pred0);
                    v_pred1 = _mm256_fmadd_ps(vkr, _mm256_loadu_ps(fw_S[r] + 8), v_pred1);
                }
                __m256 v_err0 = _mm256_sub_ps(_mm256_loadu_ps(v_fw),     v_pred0);
                __m256 v_err1 = _mm256_sub_ps(_mm256_loadu_ps(v_fw + 8), v_pred1);
                _mm256_storeu_ps(tp.fw_err[t],     v_err0);
                _mm256_storeu_ps(tp.fw_err[t] + 8, v_err1);

                __m256 vlam = _mm256_set1_ps(lam);
                __m256 vm0 = v_zero, vm1 = v_zero;
                for (int r = 0; r < FW_R; ++r) {
                    __m256 vbk = _mm256_set1_ps(bet * tp.fw_k_norm[t][r]);
                    __m256 vs0 = _mm256_fmadd_ps(vbk, v_err0, _mm256_mul_ps(vlam, _mm256_loadu_ps(fw_S[r])));
                    __m256 vs1 = _mm256_fmadd_ps(vbk, v_err1, _mm256_mul_ps(vlam, _mm256_loadu_ps(fw_S[r] + 8)));
                    _mm256_storeu_ps(fw_S[r],     vs0);
                    _mm256_storeu_ps(fw_S[r] + 8, vs1);
                    __m256 vqr = _mm256_set1_ps(q_fw[r]);
                    vm0 = _mm256_fmadd_ps(vqr, vs0, vm0);
                    vm1 = _mm256_fmadd_ps(vqr, vs1, vm1);
                }
                _mm256_storeu_ps(tp.fw_m_stm[t],     vm0);
                _mm256_storeu_ps(tp.fw_m_stm[t] + 8, vm1);
                // Full-rank 16x16 STM rotation + rank-2 global STM broadcast
                for (int d = 0; d < FW_D; ++d) {
                    tp.fw_m_rot[t][d] = hsum256(_mm256_fmadd_ps(vm0, _mm256_loadu_ps(fw_rot_w + d * FW_D),
                                                _mm256_mul_ps(vm1,   _mm256_loadu_ps(fw_rot_w + d * FW_D + 8))));
                }
                for (int r = 0; r < NA_R_LOW; ++r) {
                    tp.br_c[t][r] = hsum256(_mm256_fmadd_ps(vm0, _mm256_loadu_ps(fw_u_w + r * FW_D),
                                            _mm256_mul_ps(vm1,   _mm256_loadu_ps(fw_u_w + r * FW_D + 8))));
                }

                // ---- 2. Cartesian (Attention x FFN) Product-Key Expert Router (E0 shared + Top-2 of E1..E23) ----
                const float* r_sf = r_sf_all[t];
                const float* r_sa = r_sa_all[t];
                alignas(32) float r_sc[E];
                for (int e = 0; e < E; e += 8) {
                    __m256 vsf = _mm256_loadu_ps(r_sf + e);
                    __m256 vsa = _mm256_loadu_ps(r_sa + e);
                    __m256 vtf = fast_tanh8(vsf);
                    __m256 vta = fast_tanh8(vsa);
                    __m256 vsc = _mm256_fmadd_ps(_mm256_loadu_ps(er_bd + e), _mm256_mul_ps(vtf, vta),
                                 _mm256_add_ps(_mm256_add_ps(vsf, vsa), _mm256_loadu_ps(er_b + e)));
                    _mm256_storeu_ps(r_sc + e, vsc);
                }
                int top_e[K_TOP] = {0, 1, 2};
                float top_v1 = -1e30f, top_v2 = -1e30f;
                for (int e = 1; e < E; ++e) {
                    float sv = r_sc[e] + route_bal[l][e];
                    if (sv > top_v2) {
                        if (sv > top_v1) {
                            top_v2 = top_v1; top_e[2] = top_e[1];
                            top_v1 = sv;     top_e[1] = e;
                        } else {
                            top_v2 = sv;     top_e[2] = e;
                        }
                    }
                }
                for (int s_i = 0; s_i < K_TOP; ++s_i) {
                    int e = top_e[s_i];
                    tp.top_idx[t][s_i] = static_cast<int16_t>(e);
                    tp.er_sf[t][s_i] = r_sf[e];
                    tp.er_sa[t][s_i] = r_sa[e];
                    float g = 2.0f * fast_sigmoid(r_sc[e]);
                    tp.top_g[t][s_i] = g;
                    w.exp_cnt[l][e] += 1;
                    int pos = exp_cnt_l[e]++;
                    exp_tok[e][pos] = static_cast<int16_t>(t);
                    exp_slot[e][pos] = static_cast<int8_t>(s_i);
                    l1_acc += g;
                    af_acc += 1.0f;
                }

                for (int p = 0; p < P_ACT; ++p) tp.act_g[t][p] = dot32(ar_w + p * D, x_cond) + ar_b[p];
                for (int r = 0; r < ACT_R; ++r) tp.act_c[t][r] = dot32(au_w + r * D, x_cond);
                tp.na_s[t][0] = dot32(na_r_w + 0 * D, x_cond) + na_r_b[0];
                tp.na_s[t][1] = dot32(na_r_w + 1 * D, x_cond) + na_r_b[1];
                tc_buf[t][0] = std::tanh(tp.na_a16[t][0]);
                tc_buf[t][1] = std::tanh(tp.br_c[t][0]);

                __m256 xf0, xf1, xf2, xf3;
                harvard_ffn_mod_fwd(tp.x_norm[t], xm0, xm1, xm2, xm3, xf0, xf1, xf2, xf3);
                _mm256_storeu_ps(x_ffn_buf[t],      xf0);
                _mm256_storeu_ps(x_ffn_buf[t] + 8,  xf1);
                _mm256_storeu_ps(x_ffn_buf[t] + 16, xf2);
                _mm256_storeu_ps(x_ffn_buf[t] + 24, xf3);
                std::memset(tp.fb_c[t], 0, sizeof(float) * NA_R);
                std::memset(tp.fb_br_c[t], 0, sizeof(float) * NA_R);
            }

            // Expert-Grouped Zero-Copy Vertical SIMD Micro-GEMM + L1d-Contiguous AoSoA Neuron Evaluation
            {
                const float harv_alpha = fast_sigmoid(P[Layout::harv_s0_gate + l]);
                const __m256 v_ha = _mm256_set1_ps(harv_alpha);
                alignas(32) float z_pack[MAX_T][D_EXP];
                alignas(32) float w2_s0_pack[MAX_T][D_EXP];
                alignas(32) float w2_s1_pack[MAX_T][D_EXP];

                for (int e = 0; e < E; ++e) {
                    const int cnt = exp_cnt_l[e];
                    if (cnt == 0) continue;
                    const int base = e * D_EXP;
                    const ExpertNeuW& nw = packed.neu_w[e];

                    // Zero-copy TwinCore [2, D, 8] vertical SIMD SGEMM for w1[e] (ZERO haddps, ZERO memcpy!)
                    gemm_nt_stripe16_d32_idx(x_ffn_buf, exp_tok[e], packed.w1_stripe[e], z_pack, cnt);

                    for (int i = 0; i < cnt; ++i) {
                        const int t = exp_tok[e][i];
                        const int off = static_cast<int>(exp_slot[e][i]) * D_EXP;
                        const __m256 vg_exp = _mm256_set1_ps(tp.top_g[t][exp_slot[e][i]]);
                        const __m256 vg0 = _mm256_set1_ps(tp.act_g[t][0]), vg1 = _mm256_set1_ps(tp.act_g[t][1]);
                        const __m256 vg2 = _mm256_set1_ps(tp.act_g[t][2]), vg3 = _mm256_set1_ps(tp.act_g[t][3]);
                        const __m256 vg4 = _mm256_set1_ps(tp.act_g[t][4]);
                        const __m256 vc0 = _mm256_set1_ps(tp.act_c[t][0]), vc1 = _mm256_set1_ps(tp.act_c[t][1]);
                        const __m256 vgs0 = _mm256_set1_ps(tp.na_s[t][0]), vgs1 = _mm256_set1_ps(tp.na_s[t][1]);
                        const __m256 vnac0 = _mm256_set1_ps(tp.na_a16[t][0]), vnac1 = _mm256_set1_ps(tp.na_a16[t][1]);
                        const __m256 vbrc0 = _mm256_set1_ps(tp.br_c[t][0]),   vbrc1 = _mm256_set1_ps(tp.br_c[t][1]);
                        const __m256 vtc0  = _mm256_set1_ps(tc_buf[t][0]),    vtc1  = _mm256_set1_ps(tc_buf[t][1]);

                        __m256 vfb0 = v_zero, vfb1 = v_zero, vfb2 = v_zero, vfb3 = v_zero;
                        __m256 vbf0 = v_zero, vbf1 = v_zero, vbf2 = v_zero, vbf3 = v_zero;
                        for (int k = 0; k < D_EXP; k += 8) {
                            const int a = off + k;
                            __m256 vz_ffn = _mm256_load_ps(z_pack[i] + k);
                            store_f16_8(tp.z_ffn[t] + a, vz_ffn);
                            __m256 va16_k = _mm256_loadu_ps(tp.na_a16[t] + k);
                            __m256 vm16_k = _mm256_loadu_ps(tp.fw_m_rot[t] + k);
                            __m256 vpf, vpa, vpb, vnctx, vnstm;
                            tri_chunk(nw, k, vgs0, vgs1, vtc0, vtc1,
                                      va16_k, vnac0, vnac1, vm16_k, vbrc0, vbrc1,
                                      vpf, vpa, vpb, vnctx, vnstm);
                            store_f16_8(tp.na_pf[t] + a, vpf);
                            store_f16_8(tp.na_pa[t] + a, vpa);
                            store_f16_8(tp.na_pb[t] + a, vpb);
                            store_f16_8(tp.na_ctx[t] + a, vnctx);
                            store_f16_8(tp.na_stm[t] + a, vnstm);
                            __m256 vnm1 = _mm256_sub_ps(_mm256_fmadd_ps(v_two_f, vpb, vpa), v_half_f);

                            __m256 va0 = _mm256_fmadd_ps(vnm1, _mm256_load_ps(nw.na_ab_w[0] + k),
                                         _mm256_fmadd_ps(vc0, _mm256_load_ps(nw.av_w[0][0] + k),
                                         _mm256_fmadd_ps(vc1, _mm256_load_ps(nw.av_w[0][1] + k),
                                         _mm256_add_ps(vg0, _mm256_load_ps(nw.anb[0] + k)))));
                            __m256 va1 = _mm256_fmadd_ps(vnm1, _mm256_load_ps(nw.na_ab_w[1] + k),
                                         _mm256_fmadd_ps(vc0, _mm256_load_ps(nw.av_w[1][0] + k),
                                         _mm256_fmadd_ps(vc1, _mm256_load_ps(nw.av_w[1][1] + k),
                                         _mm256_add_ps(vg1, _mm256_load_ps(nw.anb[1] + k)))));
                            __m256 va2 = _mm256_fmadd_ps(vnm1, _mm256_load_ps(nw.na_ab_w[2] + k),
                                         _mm256_fmadd_ps(vc0, _mm256_load_ps(nw.av_w[2][0] + k),
                                         _mm256_fmadd_ps(vc1, _mm256_load_ps(nw.av_w[2][1] + k),
                                         _mm256_add_ps(vg2, _mm256_load_ps(nw.anb[2] + k)))));
                            __m256 va3 = _mm256_fmadd_ps(vnm1, _mm256_load_ps(nw.na_ab_w[3] + k),
                                         _mm256_fmadd_ps(vc0, _mm256_load_ps(nw.av_w[3][0] + k),
                                         _mm256_fmadd_ps(vc1, _mm256_load_ps(nw.av_w[3][1] + k),
                                         _mm256_add_ps(vg3, _mm256_load_ps(nw.anb[3] + k)))));
                            __m256 va4 = _mm256_fmadd_ps(vnm1, _mm256_load_ps(nw.na_ab_w[4] + k),
                                         _mm256_fmadd_ps(vc0, _mm256_load_ps(nw.av_w[4][0] + k),
                                         _mm256_fmadd_ps(vc1, _mm256_load_ps(nw.av_w[4][1] + k),
                                         _mm256_add_ps(vg4, _mm256_load_ps(nw.anb[4] + k)))));

                            __m256 vw0, vw1, vw2, vw3, vw4;
                            dynact5_softmax_fwd(va0, va1, va2, va3, va4, vw0, vw1, vw2, vw3, vw4);
                            store_f16_8(tp.act_w[0][t] + a, vw0);
                            store_f16_8(tp.act_w[1][t] + a, vw1);
                            store_f16_8(tp.act_w[2][t] + a, vw2);
                            store_f16_8(tp.act_w[3][t] + a, vw3);
                            store_f16_8(tp.act_w[4][t] + a, vw4);

                            __m256 vtf = fast_tanh8(vz_ffn);
                            __m256 vta = fast_tanh8(vnctx);
                            __m256 vz_br = _mm256_fmadd_ps(_mm256_load_ps(nw.na_gam + k), _mm256_mul_ps(vtf, vta), vnstm);
                            __m256 vz = _mm256_fmadd_ps(vpf, vz_ffn, _mm256_fmadd_ps(vpa, vnctx, _mm256_mul_ps(vpb, vz_br)));
                            store_f16_8(tp.z_pre[t] + a, vz);

                            __m256 vr = _mm256_max_ps(v_zero, _mm256_sub_ps(vz, _mm256_load_ps(nw.tau + k)));
                            __m256 vp0 = v_zero;
                            if (_mm256_movemask_ps(_mm256_cmp_ps(vr, v_zero, _CMP_GT_OQ)) != 0) {
                                __m256 vrc = _mm256_min_ps(vr, v_four);
                                __m256 vsn = fast_sin8(_mm256_mul_ps(_mm256_load_ps(nw.omg + k), vz));
                                __m256 vinner = _mm256_fmadd_ps(_mm256_load_ps(nw.gam + k), vsn,
                                                _mm256_fmadd_ps(_mm256_load_ps(nw.kap_sp + k), vrc, v_one));
                                vp0 = _mm256_mul_ps(vr, vinner);
                            }
                            __m256 vsig = fast_sigmoid8(vz);
                            store_f16_8(tp.sig_z[t] + a, vsig);
                            __m256 vp1 = _mm256_mul_ps(vz, vsig);
                            __m256 vp2 = _mm256_mul_ps(vz, _mm256_permute_ps(vp1, 0xB1));
                            __m256 vp3 = fast_tanh_from_sig8(vsig);
                            __m256 vp4 = fast_exp8_neg(_mm256_mul_ps(v_mhalf, _mm256_mul_ps(vz, vz)));

                            __m256 vza = _mm256_fmadd_ps(vw0, vp0,
                                         _mm256_fmadd_ps(vw1, vp1,
                                         _mm256_fmadd_ps(vw2, vp2,
                                         _mm256_fmadd_ps(vw3, vp3, _mm256_mul_ps(vw4, vp4)))));
                            store_f16_8(tp.z_act[t] + a, vza);
                            __m256 vzg = _mm256_mul_ps(vza, vg_exp);
                            store_f16_8(tp.z_gated[t] + a, vzg);

                            // Harvard w2 write coefficients
                            _mm256_store_ps(w2_s0_pack[i] + k, _mm256_mul_ps(vzg, _mm256_fnmadd_ps(v_ha, vpb, v_one)));
                            _mm256_store_ps(w2_s1_pack[i] + k, _mm256_mul_ps(vzg, vpb));

                            // Cross-loop Attention & Bridge feedback
                            __m256 vpaz = _mm256_mul_ps(vpa, vzg);
                            vfb0 = _mm256_fmadd_ps(vpaz, _mm256_load_ps(nw.na_w_w[0] + k), vfb0);
                            vfb1 = _mm256_fmadd_ps(vpaz, _mm256_load_ps(nw.na_w_w[1] + k), vfb1);
                            if (k == 0) vfb2 = _mm256_fmadd_ps(vpaz, _mm256_load_ps(nw.na_s_w + k), vfb2);
                            else        vfb3 = _mm256_fmadd_ps(vpaz, _mm256_load_ps(nw.na_s_w + k), vfb3);
                            __m256 vpbz = _mm256_mul_ps(vpb, vzg);
                            vbf0 = _mm256_fmadd_ps(vpbz, _mm256_load_ps(nw.na_br_w[0] + k), vbf0);
                            vbf1 = _mm256_fmadd_ps(vpbz, _mm256_load_ps(nw.na_br_w[1] + k), vbf1);
                            if (k == 0) vbf2 = _mm256_fmadd_ps(vpbz, _mm256_load_ps(nw.na_br_s + k), vbf2);
                            else        vbf3 = _mm256_fmadd_ps(vpbz, _mm256_load_ps(nw.na_br_s + k), vbf3);
                        }
                        tp.fb_c[t][0] += hsum256(vfb0);
                        tp.fb_c[t][1] += hsum256(vfb1);
                        tp.fb_c[t][2] += hsum256(vfb2);
                        tp.fb_c[t][3] += hsum256(vfb3);
                        tp.fb_br_c[t][0] += hsum256(vbf0);
                        tp.fb_br_c[t][1] += hsum256(vbf1);
                        tp.fb_br_c[t][2] += hsum256(vbf2);
                        tp.fb_br_c[t][3] += hsum256(vbf3);
                    }

                    // Single-pass fused dual-output w2 SGEMM (loads w2 ONCE, ZERO scatter buffers!)
                    if (e == 0) {
                        gemm_nn_d32_dual_idx<false>(w2_s0_pack, w2_s1_pack, w2 + base * D, moe_out, moe_d, exp_tok[e], cnt);
                    } else {
                        gemm_nn_d32_dual_idx<true>(w2_s0_pack, w2_s1_pack, w2 + base * D, moe_out, moe_d, exp_tok[e], cnt);
                    }
                }
                for (int t = 0; t < T; ++t) {
                    for (int r = 0; r < NA_R; ++r) {
                        tp.fb_c[t][r]    *= inv_kact;
                        tp.fb_br_c[t][r] *= inv_kact;
                    }
                }
            }

            float a_mix = fast_sigmoid(P[Layout::mhc_mix + l]);
            float g0_p  = 2.0f * fast_sigmoid(P[Layout::mhc_post + l * 2 + 0]);
            float g1_p  = 2.0f * fast_sigmoid(P[Layout::mhc_post + l * 2 + 1]);
            const float r_bias = P[Layout::mhc_read + l];
            const float* r_w   = P + Layout::mhc_read_w;
            __m256 vam = _mm256_set1_ps(a_mix), vom_a = _mm256_set1_ps(1.0f - a_mix);
            __m256 vg0_p = _mm256_set1_ps(g0_p), vg1_p = _mm256_set1_ps(g1_p);

            for (int t = 0; t < T; ++t) {
                float r_rd = fast_sigmoid(r_bias + dot32(r_w, tp.x_norm[t]));
                __m256 vrd = _mm256_set1_ps(r_rd), vom_r = _mm256_set1_ps(1.0f - r_rd);
                mhc_voltage_reg_fwd(tp.s0_in[t], tp.s1_in[t], tp.h_mid[t], tp.h_in[t],
                                    moe_out[t], moe_d[t],
                                    vms, vam, vom_a, vg0_p, vg1_p, vrd, vom_r,
                                    tp.s0_out[t], tp.s1_out[t], tp.h_cand[t],
                                    tp.blk_delta[t], tp.blk_delta_d[t],
                                    &tp.s0_reg_inv[t], &tp.s1_reg_inv[t]);
                std::memcpy(s0[t], tp.s0_out[t], sizeof(float) * D);
                std::memcpy(s1[t], tp.s1_out[t], sizeof(float) * D);
            }

            // Cross-loop skip mixing
            if (l == 0) {
                tp.mix_w[0] = 1.0f;
                for (int t = 0; t < T; ++t) std::memcpy(tp.h_out_l[t], tp.h_cand[t], sizeof(float) * D);
            } else {
                const float* lm = P + Layout::loop_mix + l * L;
                float mx = -1e30f;
                for (int j = 0; j <= l; ++j) if (lm[j] > mx) mx = lm[j];
                float sm = 0.0f;
                for (int j = 0; j <= l; ++j) { tp.mix_w[j] = fast_exp(lm[j] - mx); sm += tp.mix_w[j]; }
                for (int j = 0; j <= l; ++j) tp.mix_w[j] /= sm;
                for (int t = 0; t < T; ++t) {
                    __m256 o0 = v_zero, o1 = v_zero, o2 = v_zero, o3 = v_zero;
                    for (int j = 0; j <= l; ++j) {
                        __m256 mw = _mm256_set1_ps(tp.mix_w[j]);
                        const float* hc = w.tape[j].h_cand[t];
                        o0 = _mm256_fmadd_ps(mw, _mm256_loadu_ps(hc),      o0);
                        o1 = _mm256_fmadd_ps(mw, _mm256_loadu_ps(hc + 8),  o1);
                        o2 = _mm256_fmadd_ps(mw, _mm256_loadu_ps(hc + 16), o2);
                        o3 = _mm256_fmadd_ps(mw, _mm256_loadu_ps(hc + 24), o3);
                    }
                    _mm256_storeu_ps(tp.h_out_l[t],      o0);
                    _mm256_storeu_ps(tp.h_out_l[t] + 8,  o1);
                    _mm256_storeu_ps(tp.h_out_l[t] + 16, o2);
                    _mm256_storeu_ps(tp.h_out_l[t] + 24, o3);
                }
            }

            // Fixed-point state-delta halting
            float hb = P[Layout::halt_bias + l];
            float hs = fast_softplus(P[Layout::halt_delta_scale + l]);
            for (int t = 0; t < T; ++t) {
                tp.survival_before[t] = survival[t];
                float w_ex;
                if (l < L - 1) {
                    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(tp.h_out_l[t]),      _mm256_loadu_ps(tp.h_prev[t]));
                    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(tp.h_out_l[t] + 8),  _mm256_loadu_ps(tp.h_prev[t] + 8));
                    __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(tp.h_out_l[t] + 16), _mm256_loadu_ps(tp.h_prev[t] + 16));
                    __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(tp.h_out_l[t] + 24), _mm256_loadu_ps(tp.h_prev[t] + 24));
                    float d2s = hsum256(_mm256_add_ps(_mm256_fmadd_ps(d2, d2, _mm256_mul_ps(d0, d0)),
                                                      _mm256_fmadd_ps(d3, d3, _mm256_mul_ps(d1, d1))));
                    float sd = std::sqrt(d2s * (1.0f / 32.0f) + 1e-6f);
                    tp.state_delta[t] = sd;
                    float ph = fast_sigmoid(hb - hs * sd);
                    tp.p_halt[t] = ph;
                    w_ex = survival[t] * ph;
                    survival[t] *= (1.0f - ph);
                } else {
                    tp.state_delta[t] = 0.0f;
                    tp.p_halt[t] = 1.0f;
                    w_ex = survival[t];
                }
                tp.w_exit[t] = w_ex;
                axpy32(w.h_final[t], tp.h_out_l[t], w_ex);
                exp_depth[t] += static_cast<float>(l + 1) * w_ex;
                std::memcpy(h_cur[t], tp.h_out_l[t], sizeof(float) * D);
            }
        }

        // Final RMSNorm + Tied Output Logits (skip unmasked tokens during training/eval -> 70% speedup!)
        for (int t = 0; t < T; ++t) {
            if (mask != nullptr && !mask[t]) continue;
            rmsnorm_fwd32(w.h_final[t], P + Layout::norm_f, w.norm_f_out[t], w.nf_inv[t]);
            __m256 nf0 = _mm256_loadu_ps(w.norm_f_out[t]);
            __m256 nf1 = _mm256_loadu_ps(w.norm_f_out[t] + 8);
            __m256 nf2 = _mm256_loadu_ps(w.norm_f_out[t] + 16);
            __m256 nf3 = _mm256_loadu_ps(w.norm_f_out[t] + 24);
            int v = 0;
            for (; v + 4 <= V; v += 4) dot32_4rows(tok_emb + v * D, nf0, nf1, nf2, nf3, w.logits[t] + v);
            for (; v < V; ++v) w.logits[t][v] = dot32(tok_emb + v * D, w.norm_f_out[t]);
        }

        float denom = static_cast<float>(L * T * E);
        out_l1 = l1_acc / denom;
        out_af = af_acc / denom;
        float d_sum = 0.0f;
        for (int t = 0; t < T; ++t) d_sum += exp_depth[t];
        out_depth = d_sum / static_cast<float>(T);
    }

    // Exact Backward pass for ONE sample, accumulating into thread-local grad buffer G
    float backward_sample(const int32_t* x_ids, const int32_t* y_ids, const uint8_t* mask,
                          int T, float inv_batch_mask, float inv_B, SampleWorkspace& w, float* G) const {
        [[assume(T > 0 && T <= MAX_T)]];
        const float* P = params.data();
        const float* tok_emb = P + Layout::tok_emb;
        float* g_tok_emb = G + Layout::tok_emb;

        // 1. Cross-entropy loss + d_logits + token confidence (AVX2 register-blocked)
        float ce_sum = 0.0f;
        for (int t = 0; t < T; ++t) {
            std::memset(w.dh_out[t], 0, sizeof(float) * D);
            if (!mask[t]) {
                w.tok_conf[t] = 0.25f;
                continue;
            }
            float mx = -1e30f;
            for (int v = 0; v < V; ++v) if (w.logits[t][v] > mx) mx = w.logits[t][v];
            __m256 vmx = _mm256_set1_ps(mx), vsm = _mm256_setzero_ps();
            int v = 0;
            for (; v + 8 <= V; v += 8) {
                __m256 ex = fast_exp8(_mm256_sub_ps(_mm256_loadu_ps(w.logits[t] + v), vmx));
                _mm256_storeu_ps(w.probs[t] + v, ex);
                vsm = _mm256_add_ps(vsm, ex);
            }
            float sm = hsum256(vsm);
            for (; v < V; ++v) { w.probs[t][v] = fast_exp(w.logits[t][v] - mx); sm += w.probs[t][v]; }
            float inv_s = 1.0f / sm;
            int tgt = y_ids[t];
            float p_true = w.probs[t][tgt] * inv_s;
            w.tok_conf[t] = p_true;
            ce_sum -= std::log(std::max(p_true, 1e-9f));

            float lse = mx + std::log(std::max(sm, 1e-9f));
            float eff_w;
            float d_zloss = 0.0f;
            if (inv_batch_mask < 0.0f) {
                eff_w = inv_batch_mask * p_true;
            } else {
                // Label-Free Smooth Confidence-Capped CE: full 1.0x below 0.80, tapers smoothly to 0.0 at 0.95!
                float conf_w = (p_true <= 0.80f) ? 1.0f : ((p_true >= 0.95f) ? 0.0f : (0.95f - p_true) * (1.0f / 0.15f));
                eff_w = inv_batch_mask * conf_w;
                // Universal Z-Loss (1e-4 * lse^2): keeps tied tok_emb logit norms bounded & geometry crisp!
                d_zloss = 2.0e-4f * lse * inv_batch_mask;
            }
            __m256 nf0 = _mm256_loadu_ps(w.norm_f_out[t]);
            __m256 nf1 = _mm256_loadu_ps(w.norm_f_out[t] + 8);
            __m256 nf2 = _mm256_loadu_ps(w.norm_f_out[t] + 16);
            __m256 nf3 = _mm256_loadu_ps(w.norm_f_out[t] + 24);
            __m256 dn0 = _mm256_setzero_ps(), dn1 = _mm256_setzero_ps(), dn2 = _mm256_setzero_ps(), dn3 = _mm256_setzero_ps();
            for (int vv = 0; vv < V; ++vv) {
                float p = w.probs[t][vv] * inv_s;
                float dl = (p - (vv == tgt ? 1.0f : 0.0f)) * eff_w + d_zloss * p;
                __m256 vdl = _mm256_set1_ps(dl);
                const float* te = tok_emb + vv * D;
                dn0 = _mm256_fmadd_ps(_mm256_loadu_ps(te),      vdl, dn0);
                dn1 = _mm256_fmadd_ps(_mm256_loadu_ps(te + 8),  vdl, dn1);
                dn2 = _mm256_fmadd_ps(_mm256_loadu_ps(te + 16), vdl, dn2);
                dn3 = _mm256_fmadd_ps(_mm256_loadu_ps(te + 24), vdl, dn3);
                axpy32_pre(g_tok_emb + vv * D, nf0, nf1, nf2, nf3, dl);
            }
            alignas(32) float d_nf_out[D];
            _mm256_storeu_ps(d_nf_out, dn0); _mm256_storeu_ps(d_nf_out + 8, dn1);
            _mm256_storeu_ps(d_nf_out + 16, dn2); _mm256_storeu_ps(d_nf_out + 24, dn3);

            // ---- MTP-2: Gentle Multi-Token Prediction (y[t+1] & y[t+2] from nf_out[t], training-only!) ----
            if (inv_batch_mask > 0.0f) {
                constexpr float mtp_w[2] = {0.08f, 0.04f};
                constexpr int mtp_v_off[2] = {Layout::mtp1_v, Layout::mtp2_v};
                constexpr int mtp_u_off[2] = {Layout::mtp1_u, Layout::mtp2_u};
                for (int k = 0; k < 2; ++k) {
                    int tk = t + k + 1;
                    if (tk >= T || !mask[tk]) continue;
                    const float* mv = P + mtp_v_off[k];
                    const float* mu = P + mtp_u_off[k];
                    float* gmv = G + mtp_v_off[k];
                    float* gmu = G + mtp_u_off[k];

                    float z[MTP_R], s[MTP_R], a[MTP_R];
                    for (int r = 0; r < MTP_R; ++r) {
                        z[r] = dot32(mv + r * D, w.norm_f_out[t]);
                        s[r] = fast_sigmoid(z[r]);
                        a[r] = z[r] * s[r];
                    }
                    alignas(32) float h_m[D];
                    std::memcpy(h_m, w.norm_f_out[t], sizeof(float) * D);
                    for (int i = 0; i < D; ++i) {
                        float acc = 0.0f;
                        const float* ur = mu + i * MTP_R;
                        for (int r = 0; r < MTP_R; ++r) acc += ur[r] * a[r];
                        h_m[i] += acc;
                    }
                    __m256 hm0 = _mm256_loadu_ps(h_m),      hm1 = _mm256_loadu_ps(h_m + 8);
                    __m256 hm2 = _mm256_loadu_ps(h_m + 16), hm3 = _mm256_loadu_ps(h_m + 24);
                    alignas(32) float lg_m[V], pr_m[V];
                    int vv = 0;
                    for (; vv + 4 <= V; vv += 4) dot32_4rows(tok_emb + vv * D, hm0, hm1, hm2, hm3, lg_m + vv);
                    for (; vv < V; ++vv) lg_m[vv] = dot32(tok_emb + vv * D, h_m);

                    float mx_m = lg_m[0];
                    for (int j = 1; j < V; ++j) if (lg_m[j] > mx_m) mx_m = lg_m[j];
                    __m256 vmxm = _mm256_set1_ps(mx_m), vsmm = _mm256_setzero_ps();
                    int j = 0;
                    for (; j + 8 <= V; j += 8) {
                        __m256 ex = fast_exp8(_mm256_sub_ps(_mm256_loadu_ps(lg_m + j), vmxm));
                        _mm256_storeu_ps(pr_m + j, ex);
                        vsmm = _mm256_add_ps(vsmm, ex);
                    }
                    float sm_m = hsum256(vsmm);
                    for (; j < V; ++j) { pr_m[j] = fast_exp(lg_m[j] - mx_m); sm_m += pr_m[j]; }
                    float inv_sm = 1.0f / sm_m;
                    int tgt_k = y_ids[tk];
                    float wk = mtp_w[k] * inv_batch_mask;

                    __m256 dh0 = _mm256_setzero_ps(), dh1 = _mm256_setzero_ps(), dh2 = _mm256_setzero_ps(), dh3 = _mm256_setzero_ps();
                    for (int jv = 0; jv < V; ++jv) {
                        float dl = (pr_m[jv] * inv_sm - (jv == tgt_k ? 1.0f : 0.0f)) * wk;
                        __m256 vdl = _mm256_set1_ps(dl);
                        const float* te = tok_emb + jv * D;
                        dh0 = _mm256_fmadd_ps(_mm256_loadu_ps(te),      vdl, dh0);
                        dh1 = _mm256_fmadd_ps(_mm256_loadu_ps(te + 8),  vdl, dh1);
                        dh2 = _mm256_fmadd_ps(_mm256_loadu_ps(te + 16), vdl, dh2);
                        dh3 = _mm256_fmadd_ps(_mm256_loadu_ps(te + 24), vdl, dh3);
                        axpy32_pre(g_tok_emb + jv * D, hm0, hm1, hm2, hm3, dl);
                    }
                    alignas(32) float d_hm[D];
                    _mm256_storeu_ps(d_hm, dh0); _mm256_storeu_ps(d_hm + 8, dh1);
                    _mm256_storeu_ps(d_hm + 16, dh2); _mm256_storeu_ps(d_hm + 24, dh3);

                    // Residual path into d_nf_out + low-rank U_k, V_k backward
                    float da[MTP_R] = {};
                    for (int i = 0; i < D; ++i) {
                        float dhi = d_hm[i];
                        d_nf_out[i] += dhi;
                        const float* ur = mu + i * MTP_R;
                        float* gur = gmu + i * MTP_R;
                        for (int r = 0; r < MTP_R; ++r) {
                            da[r] += dhi * ur[r];
                            gur[r] += dhi * a[r];
                        }
                    }
                    for (int r = 0; r < MTP_R; ++r) {
                        float dz = da[r] * (s[r] * (1.0f + z[r] * (1.0f - s[r])));
                        axpy32(gmv + r * D, w.norm_f_out[t], dz);
                        axpy32(d_nf_out, mv + r * D, dz);
                    }
                }
            }

            rmsnorm_bwd32(w.h_final[t], P + Layout::norm_f, d_nf_out, w.nf_inv[t],
                          w.dh_out[t], G + Layout::norm_f);
        }

        // Precompute loop-invariant log_alpha & sigmoid [N_ATTN][H]
        float alpha_log[N_ATTN][H], la_sig[N_ATTN][H];
        for (int b = 0; b < N_ATTN; ++b) {
            for (int h = 0; h < H; ++h) {
                alpha_log[b][h] = fast_softplus(P[Layout::log_alpha + b * H + h]);
                la_sig[b][h] = fast_sigmoid(P[Layout::log_alpha + b * H + h]);
            }
        }

        for (int t = 0; t < T; ++t) {
            std::memset(w.dx0[t], 0, sizeof(float) * D);
            std::memset(w.d_h_cur[t], 0, sizeof(float) * D);
            std::memset(w.d_s0[t], 0, sizeof(float) * D);
            std::memset(w.d_s1[t], 0, sizeof(float) * D);
            std::memset(w.d_fb_c_next[t], 0, sizeof(float) * NA_R);
            std::memset(w.d_fb_br_next[t], 0, sizeof(float) * NA_R);
            w.dsurvival_next[t] = 0.0f;
            for (int l = 0; l < L; ++l) std::memset(w.dh_hist[l][t], 0, sizeof(float) * D);
        }
        for (int h = 0; h < H; ++h)
            for (int t = 0; t < T; ++t)
                std::memset(w.d_v0[h][t], 0, sizeof(float) * DH);

        const float d_l1_gate = (lambda_l1 * inv_B) / static_cast<float>(L * T * E);
        const float d_ponder = (ponder_coef * inv_B) / static_cast<float>(T);

        // 2. Backprop through loops l = L-1 .. 0
        for (int l = L - 1; l >= 0; --l) {
            const LoopTape& tp = w.tape[l];

            // ---- Confidence-Gated Halting & Exit weighting backward ----
            float hs = fast_softplus(P[Layout::halt_delta_scale + l]);
            float hs_sig = fast_sigmoid(P[Layout::halt_delta_scale + l]);

            alignas(32) float d_h_out_l[MAX_T][D];
            for (int t = 0; t < T; ++t) {
                float dw_exit = (d_ponder * w.tok_conf[t]) * static_cast<float>(l + 1)
                                + dot32(w.dh_out[t], tp.h_out_l[t]);
                __m256 vwe = _mm256_set1_ps(tp.w_exit[t]);
                for (int i = 0; i < D; i += 8) {
                    _mm256_storeu_ps(d_h_out_l[t] + i,
                        _mm256_fmadd_ps(_mm256_loadu_ps(w.dh_out[t] + i), vwe, _mm256_loadu_ps(w.d_h_cur[t] + i)));
                }
                std::memset(w.d_h_cur[t], 0, sizeof(float) * D);

                if (l < L - 1) {
                    float ph = tp.p_halt[t];
                    float d_surv = dw_exit * ph + w.dsurvival_next[t] * (1.0f - ph);
                    float d_ph = dw_exit * tp.survival_before[t] - w.dsurvival_next[t] * tp.survival_before[t];
                    w.dsurvival_next[t] = d_surv;

                    float d_logit = d_ph * ph * (1.0f - ph);
                    G[Layout::halt_bias + l] += d_logit;
                    G[Layout::halt_delta_scale + l] += -d_logit * tp.state_delta[t] * hs_sig;
                    float d_sd = -d_logit * hs;
                    float coeff = d_sd / (static_cast<float>(D) * tp.state_delta[t]);
                    __m256 vc = _mm256_set1_ps(coeff);
                    for (int i = 0; i < D; i += 8) {
                        __m256 gdiff = _mm256_mul_ps(vc, _mm256_sub_ps(_mm256_loadu_ps(tp.h_out_l[t] + i), _mm256_loadu_ps(tp.h_prev[t] + i)));
                        _mm256_storeu_ps(d_h_out_l[t] + i, _mm256_add_ps(_mm256_loadu_ps(d_h_out_l[t] + i), gdiff));
                        _mm256_storeu_ps(w.d_h_cur[t] + i, _mm256_sub_ps(_mm256_loadu_ps(w.d_h_cur[t] + i), gdiff));
                    }
                } else {
                    w.dsurvival_next[t] = dw_exit;
                }
            }

            // ---- Gentle Deep Loop Supervision at Loop 4 only (keeps Loop 4 alive while leaving Loops 0-2 free for BiMul!) ----
            if (l == 4 && inv_batch_mask > 0.0f) {
                const float w_aux = 0.05f * inv_batch_mask;
                for (int t = 0; t < T; ++t) {
                    if (!mask[t]) continue;
                    alignas(32) float anf[D], alg[V], apr[V];
                    float ainv;
                    rmsnorm_fwd32(tp.h_out_l[t], P + Layout::norm_f, anf, ainv);
                    __m256 a0 = _mm256_loadu_ps(anf),      a1 = _mm256_loadu_ps(anf + 8);
                    __m256 a2 = _mm256_loadu_ps(anf + 16), a3 = _mm256_loadu_ps(anf + 24);
                    int vv = 0;
                    for (; vv + 4 <= V; vv += 4) dot32_4rows(tok_emb + vv * D, a0, a1, a2, a3, alg + vv);
                    for (; vv < V; ++vv) alg[vv] = dot32(tok_emb + vv * D, anf);
                    float amx = alg[0];
                    for (int j = 1; j < V; ++j) if (alg[j] > amx) amx = alg[j];
                    __m256 vamx = _mm256_set1_ps(amx), vasm = _mm256_setzero_ps();
                    int j = 0;
                    for (; j + 8 <= V; j += 8) {
                        __m256 ex = fast_exp8(_mm256_sub_ps(_mm256_loadu_ps(alg + j), vamx));
                        _mm256_storeu_ps(apr + j, ex);
                        vasm = _mm256_add_ps(vasm, ex);
                    }
                    float asm_s = hsum256(vasm);
                    for (; j < V; ++j) { apr[j] = fast_exp(alg[j] - amx); asm_s += apr[j]; }
                    float inv_as = 1.0f / asm_s;
                    int tgt = y_ids[t];

                    __m256 da0 = _mm256_setzero_ps(), da1 = _mm256_setzero_ps(), da2 = _mm256_setzero_ps(), da3 = _mm256_setzero_ps();
                    for (int jv = 0; jv < V; ++jv) {
                        float dl = (apr[jv] * inv_as - (jv == tgt ? 1.0f : 0.0f)) * w_aux;
                        __m256 vdl = _mm256_set1_ps(dl);
                        const float* te = tok_emb + jv * D;
                        da0 = _mm256_fmadd_ps(_mm256_loadu_ps(te),      vdl, da0);
                        da1 = _mm256_fmadd_ps(_mm256_loadu_ps(te + 8),  vdl, da1);
                        da2 = _mm256_fmadd_ps(_mm256_loadu_ps(te + 16), vdl, da2);
                        da3 = _mm256_fmadd_ps(_mm256_loadu_ps(te + 24), vdl, da3);
                        axpy32_pre(g_tok_emb + jv * D, a0, a1, a2, a3, dl);
                    }
                    alignas(32) float d_anf[D];
                    _mm256_storeu_ps(d_anf, da0); _mm256_storeu_ps(d_anf + 8, da1);
                    _mm256_storeu_ps(d_anf + 16, da2); _mm256_storeu_ps(d_anf + 24, da3);
                    rmsnorm_bwd32(tp.h_out_l[t], P + Layout::norm_f, d_anf, ainv,
                                  d_h_out_l[t], G + Layout::norm_f);
                }
            }

            // ---- Cross-loop skip mixing backward ----
            if (l == 0) {
                for (int t = 0; t < T; ++t) {
                    for (int i = 0; i < D; i += 8) {
                        _mm256_storeu_ps(w.dh_hist[0][t] + i,
                            _mm256_add_ps(_mm256_loadu_ps(w.dh_hist[0][t] + i), _mm256_loadu_ps(d_h_out_l[t] + i)));
                    }
                }
            } else {
                float d_mix_w[L] = {};
                for (int t = 0; t < T; ++t) {
                    for (int j = 0; j <= l; ++j) {
                        d_mix_w[j] += dot32(d_h_out_l[t], w.tape[j].h_cand[t]);
                        axpy32(w.dh_hist[j][t], d_h_out_l[t], tp.mix_w[j]);
                    }
                }
                float dot_mw = 0.0f;
                for (int j = 0; j <= l; ++j) dot_mw += d_mix_w[j] * tp.mix_w[j];
                for (int j = 0; j <= l; ++j) {
                    G[Layout::loop_mix + l * L + j] += tp.mix_w[j] * (d_mix_w[j] - dot_mw);
                }
            }

            // ---- mHC (n=2) Readout, Soft Bus Voltage Regulator, Doubly-Stochastic Mix & Post-Write Backward ----
            float a_mix = fast_sigmoid(P[Layout::mhc_mix + l]);
            float g0_p  = 2.0f * fast_sigmoid(P[Layout::mhc_post + l * 2 + 0]);
            float g1_p  = 2.0f * fast_sigmoid(P[Layout::mhc_post + l * 2 + 1]);
            const float r_bias = P[Layout::mhc_read + l];
            const float* r_w   = P + Layout::mhc_read_w;
            float* g_r_w       = G + Layout::mhc_read_w;
            float dmhc_r = 0.0f, dmhc_m = 0.0f, dmhc_p0 = 0.0f, dmhc_p1 = 0.0f;
            alignas(32) float d_r_logit[MAX_T]{};
            __m256 vam = _mm256_set1_ps(a_mix), vom_a = _mm256_set1_ps(1.0f - a_mix);
            __m256 vg0 = _mm256_set1_ps(g0_p), vg1 = _mm256_set1_ps(g1_p);

            for (int t = 0; t < T; ++t) {
                float r_rd = fast_sigmoid(r_bias + dot32(r_w, tp.x_norm[t]));
                __m256 vrd = _mm256_set1_ps(r_rd), vom_r = _mm256_set1_ps(1.0f - r_rd);
                float dr_tok = 0.0f;
                mhc_voltage_reg_bwd(tp.s0_in[t], tp.s1_in[t], tp.s0_out[t], tp.s1_out[t],
                                    tp.blk_delta[t], tp.blk_delta_d[t],
                                    tp.s0_reg_inv[t], tp.s1_reg_inv[t],
                                    vrd, vom_r, vam, vom_a, vg0, vg1,
                                    w.dh_hist[l][t], w.d_moe_d[t], w.d_s0[t], w.d_s1[t],
                                    dr_tok, dmhc_m, dmhc_p0, dmhc_p1);
                float d_rl = dr_tok * r_rd * (1.0f - r_rd);
                d_r_logit[t] = d_rl;
                dmhc_r += d_rl;
                axpy32(g_r_w, tp.x_norm[t], d_rl);
            }
            G[Layout::mhc_read + l]         += dmhc_r;
            G[Layout::mhc_mix  + l]         += dmhc_m  * a_mix * (1.0f - a_mix);
            G[Layout::mhc_post + l * 2 + 0] += dmhc_p0 * g0_p  * (1.0f - 0.5f * g0_p);
            G[Layout::mhc_post + l * 2 + 1] += dmhc_p1 * g1_p  * (1.0f - 0.5f * g1_p);

            // ---- Sparse Top-3 Micro-MoE + DynAct5 + NeuroAttn v2 backward (only 48 active neurons/token!) ----
            const float* w1 = P + Layout::w1;
            const float* w2 = P + Layout::w2;
            float* gw1 = G + Layout::w1;
            float* gw2 = G + Layout::w2;
            const float* tau = P + Layout::sh_tau;
            const float* gam = P + Layout::sh_gamma;
            const float* omg = P + Layout::sh_omega;
            float* g_tau = G + Layout::sh_tau;
            float* g_gam = G + Layout::sh_gamma;
            float* g_omg = G + Layout::sh_omega;
            float* g_kap = G + Layout::sh_kappa;
            const float* ar_w = P + Layout::act_router;
            float* g_ar_w = G + Layout::act_router;
            float* g_ar_b = G + Layout::act_bias + l * P_ACT;
            const float* au_w = P + Layout::act_u;
            const float* av_w = P + Layout::act_v;
            const float* anb  = P + Layout::act_nb;
            float* g_au_w = G + Layout::act_u;
            float* g_av_w = G + Layout::act_v;
            float* g_anb  = G + Layout::act_nb;
            const float* na_r_w = P + Layout::na_router;
            const float* na_v_w = P + Layout::na_v;
            const float* na_b_w = P + Layout::na_nb;
            const float* na_u_w = P + Layout::na_u;
            const float* na_s_w = P + Layout::na_s;
            const float* na_w_w = P + Layout::na_w;
            const float* na_gam = P + Layout::na_gamma;
            const float* na_ab_w = P + Layout::na_ab;
            const float* fw_k_w = P + Layout::fw_k;
            const float* fw_v_w = P + Layout::fw_v;
            const float* fw_q_w = P + Layout::fw_q;
            const float* fw_g_w = P + Layout::fw_gate_w;
            const float* fw_rot_w = P + Layout::fw_rot;
            const float* fw_u_w = P + Layout::fw_u;
            const float* na_br_s = P + Layout::na_br_s;
            const float* na_br_w = P + Layout::na_br_w;
            float* g_na_r_w = G + Layout::na_router;
            float* g_na_r_b = G + Layout::na_bias + l * NA_ROLES;
            float* g_na_v_w = G + Layout::na_v;
            float* g_na_b_w = G + Layout::na_nb;
            float* g_na_u_w = G + Layout::na_u;
            float* g_na_s_w = G + Layout::na_s;
            float* g_na_w_w = G + Layout::na_w;
            float* g_na_gam = G + Layout::na_gamma;
            float* g_na_ab_w = G + Layout::na_ab;
            float* g_fw_k_w = G + Layout::fw_k;
            float* g_fw_v_w = G + Layout::fw_v;
            float* g_fw_q_w = G + Layout::fw_q;
            float* g_fw_g_w = G + Layout::fw_gate_w;
            float* g_fw_g_b = G + Layout::fw_gate_b + l * 2;
            float* g_fw_rot_w = G + Layout::fw_rot;
            float* g_fw_u_w = G + Layout::fw_u;
            float* g_na_br_s = G + Layout::na_br_s;
            float* g_na_br_w = G + Layout::na_br_w;
            const float* lemb = P + Layout::loop_emb + l * D;
            float* g_lemb = G + Layout::loop_emb + l * D;
            const float* er_w = P + Layout::exp_route_w;
            const float* er_a = P + Layout::exp_route_attn;
            const float* er_bd = P + Layout::exp_route_bind;
            float* g_er_w = G + Layout::exp_route_w;
            float* g_er_a = G + Layout::exp_route_attn;
            float* g_er_bd = G + Layout::exp_route_bind;
            float* g_er_b = G + Layout::exp_route_bias + l * E;

            const __m256 v_zero = _mm256_setzero_ps();
            const __m256 v_one  = _mm256_set1_ps(1.0f);
            const __m256 v_two_a = _mm256_set1_ps(2.0f);
            const __m256 v_sharp = _mm256_set1_ps(NA_SHARP);
            const __m256 v_mhalf_a = _mm256_set1_ps(-0.5f);
            const __m256 v_four = _mm256_set1_ps(4.0f);
            const __m256 v_inv_sqp = _mm256_set1_ps(INV_SQRT_P);
            const __m256 vms = _mm256_set1_ps(RES_SCALE * INV_SQRT_E);
            const __m256 v_half_a = _mm256_set1_ps(0.5f);
            const __m256 v_leak_c = _mm256_set1_ps(0.05f);
            const float inv_kact = 1.0f / static_cast<float>(K_ACT);

            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < D; i += 8) {
                    __m256 dh = _mm256_loadu_ps(w.dh_hist[l][t] + i);
                    _mm256_storeu_ps(w.d_moe_out[t] + i, _mm256_mul_ps(dh, vms));
                    _mm256_storeu_ps(w.d_moe_d[t] + i,   _mm256_mul_ps(_mm256_loadu_ps(w.d_moe_d[t] + i), vms));
                    _mm256_storeu_ps(w.d_h_mid[t] + i, dh);
                }
                std::memset(w.d_x_norm[t], 0, sizeof(float) * D);
                std::memset(w.d_s1_norm[t], 0, sizeof(float) * D);
                std::memset(w.d_attn_ffn[t], 0, sizeof(float) * D);
            }

            const float harv_alpha = fast_sigmoid(P[Layout::harv_s0_gate + l]);
            float d_harv_alpha_loop = 0.0f;
            alignas(32) float x_cond_buf[MAX_T][D];
            alignas(32) float x_ffn_buf[MAX_T][D];
            alignas(32) float gm_buf[MAX_T][D];
            alignas(32) float th_buf[MAX_T][D];
            alignas(32) float d_xf_buf[MAX_T][D];
            alignas(32) float da16_buf[MAX_T][D_EXP];
            float tc_buf[MAX_T][2];
            float dg_buf[MAX_T][P_ACT]{};
            float dc_buf[MAX_T][ACT_R]{};
            float dsn_buf[MAX_T][NA_ROLES]{};
            float dtc_buf[MAX_T][2]{};
            int16_t exp_tok[E][MAX_T];
            int8_t  exp_slot[E][MAX_T];
            int     exp_cnt_l[E]{};

            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < D; i += 8) {
                    __m256 vl = _mm256_loadu_ps(lemb + i);
                    __m256 xn = _mm256_loadu_ps(tp.x_norm[t] + i);
                    _mm256_storeu_ps(x_cond_buf[t] + i, _mm256_add_ps(xn, vl));
                    __m256 th = fast_tanh8(_mm256_add_ps(_mm256_loadu_ps(tp.s1_norm[t] + i), vl));
                    __m256 gm = _mm256_add_ps(v_one, th);
                    _mm256_storeu_ps(th_buf[t] + i, th);
                    _mm256_storeu_ps(gm_buf[t] + i, gm);
                    _mm256_storeu_ps(x_ffn_buf[t] + i, _mm256_mul_ps(xn, gm));
                }
                tc_buf[t][0] = std::tanh(tp.na_a16[t][0]);
                tc_buf[t][1] = std::tanh(tp.br_c[t][0]);
                std::memset(da16_buf[t], 0, sizeof(float) * D_EXP);
                std::memset(w.d_br_rot[t], 0, sizeof(float) * FW_D);
                w.d_br_c[t][0] = 0.0f; w.d_br_c[t][1] = 0.0f;
                for (int s_i = 0; s_i < K_TOP; ++s_i) {
                    const int e = tp.top_idx[t][s_i];
                    int pos = exp_cnt_l[e]++;
                    exp_tok[e][pos] = static_cast<int16_t>(t);
                    exp_slot[e][pos] = static_cast<int8_t>(s_i);
                }
            }

            // Expert-Grouped Zero-Copy Vertical SIMD Backward + L1d-Contiguous AoSoA Weights & Gradients
            {
                alignas(32) float dzgi_pack[MAX_T][D_EXP];
                alignas(32) float dzgd_pack[MAX_T][D_EXP];
                alignas(32) float s0_coef[MAX_T][D_EXP];
                alignas(32) float s1_coef[MAX_T][D_EXP];
                alignas(32) float dz_pack[MAX_T][D_EXP];
                ExpertNeuG gl;

                auto acc16 = [](float* __restrict dst, const float* __restrict src) noexcept {
                    _mm256_storeu_ps(dst,     _mm256_add_ps(_mm256_loadu_ps(dst),     _mm256_load_ps(src)));
                    _mm256_storeu_ps(dst + 8, _mm256_add_ps(_mm256_loadu_ps(dst + 8), _mm256_load_ps(src + 8)));
                };

                for (int e = 0; e < E; ++e) {
                    const int cnt = exp_cnt_l[e];
                    if (cnt == 0) continue;
                    const int base = e * D_EXP;
                    const ExpertNeuW& nw = packed.neu_w[e];
                    std::memset(&gl, 0, sizeof(gl));

                    // Single-pass fused dual-input TwinCore [2, D, 8] vertical SIMD SGEMM for w2^T dot [dm, dmd] (loads w2 ONCE!)
                    gemm_nt_stripe16_d32_dual_idx(w.d_moe_out, w.d_moe_d, exp_tok[e], packed.w2_stripe[e], dzgi_pack, dzgd_pack, cnt);

                    for (int i = 0; i < cnt; ++i) {
                        const int t = exp_tok[e][i];
                        const int s_i = exp_slot[e][i];
                        const int off = s_i * D_EXP;
                        const float g_exp = tp.top_g[t][s_i];
                        const __m256 vg_exp = _mm256_set1_ps(g_exp);
                        const __m256 vc0 = _mm256_set1_ps(tp.act_c[t][0]), vc1 = _mm256_set1_ps(tp.act_c[t][1]);
                        const __m256 vnac0b = _mm256_set1_ps(tp.na_a16[t][0]), vnac1b = _mm256_set1_ps(tp.na_a16[t][1]);
                        const __m256 vbrc0b = _mm256_set1_ps(tp.br_c[t][0]),   vbrc1b = _mm256_set1_ps(tp.br_c[t][1]);
                        const __m256 vtc0 = _mm256_set1_ps(tc_buf[t][0]), vtc1 = _mm256_set1_ps(tc_buf[t][1]);
                        const __m256 vdfb0 = _mm256_set1_ps(w.d_fb_c_next[t][0] * inv_kact);
                        const __m256 vdfb1 = _mm256_set1_ps(w.d_fb_c_next[t][1] * inv_kact);
                        const __m256 vdfb2 = _mm256_set1_ps(w.d_fb_c_next[t][2] * inv_kact);
                        const __m256 vdfb3 = _mm256_set1_ps(w.d_fb_c_next[t][3] * inv_kact);
                        const __m256 vdbf0 = _mm256_set1_ps(w.d_fb_br_next[t][0] * inv_kact);
                        const __m256 vdbf1 = _mm256_set1_ps(w.d_fb_br_next[t][1] * inv_kact);
                        const __m256 vdbf2 = _mm256_set1_ps(w.d_fb_br_next[t][2] * inv_kact);
                        const __m256 vdbf3 = _mm256_set1_ps(w.d_fb_br_next[t][3] * inv_kact);

                        const __m256 v_ha = _mm256_set1_ps(harv_alpha);
                        __m256 vdg_exp_acc = v_zero;
                        __m256 vdg0 = v_zero, vdg1 = v_zero, vdg2 = v_zero, vdg3 = v_zero, vdg4 = v_zero;
                        __m256 vdc0 = v_zero, vdc1 = v_zero, vdgs0 = v_zero, vdgs1 = v_zero;
                        __m256 vdtc0 = v_zero, vdtc1 = v_zero;
                        __m256 vdac0 = v_zero, vdac1 = v_zero, vdbc0 = v_zero, vdbc1 = v_zero;
                        __m256 vdha_acc = v_zero;
                        for (int k = 0; k < D_EXP; k += 8) {
                            const int a = off + k;
                            __m256 va16_k = _mm256_loadu_ps(tp.na_a16[t] + k);
                            __m256 vm16_k = _mm256_loadu_ps(tp.fw_m_rot[t] + k);
                            __m256 vpf   = load_f16_8(tp.na_pf[t] + a);
                            __m256 vpa   = load_f16_8(tp.na_pa[t] + a);
                            __m256 vpb   = load_f16_8(tp.na_pb[t] + a);
                            __m256 vnctx = load_f16_8(tp.na_ctx[t] + a);
                            __m256 vnstm = load_f16_8(tp.na_stm[t] + a);
                            __m256 vnm1  = _mm256_sub_ps(_mm256_fmadd_ps(v_two_a, vpb, vpa), v_half_a);
                            __m256 vzg   = load_f16_8(tp.z_gated[t] + a);
                            __m256 vza_f = load_f16_8(tp.z_act[t] + a);

                            // Vectorized Harvard w2 backward coefficients
                            __m256 vdzgi = _mm256_load_ps(dzgi_pack[i] + k);
                            __m256 vdzgd = _mm256_load_ps(dzgd_pack[i] + k);
                            __m256 vws0  = _mm256_fnmadd_ps(v_ha, vpb, v_one);
                            __m256 vdzg_raw  = _mm256_fmadd_ps(vws0, vdzgi, _mm256_mul_ps(vpb, vdzgd));
                            __m256 vdpb_harv = _mm256_mul_ps(vzg, _mm256_fnmadd_ps(v_ha, vdzgi, vdzgd));
                            vdha_acc = _mm256_fnmadd_ps(_mm256_mul_ps(vzg, vpb), vdzgi, vdha_acc);
                            _mm256_store_ps(s0_coef[i] + k, _mm256_mul_ps(vzg, vws0));
                            _mm256_store_ps(s1_coef[i] + k, _mm256_mul_ps(vzg, vpb));

                            __m256 vns  = _mm256_load_ps(nw.na_s_w + k);
                            __m256 vnw0 = _mm256_load_ps(nw.na_w_w[0] + k);
                            __m256 vnw1 = _mm256_load_ps(nw.na_w_w[1] + k);
                            __m256 vnbs = _mm256_load_ps(nw.na_br_s + k);
                            __m256 vbw0 = _mm256_load_ps(nw.na_br_w[0] + k);
                            __m256 vbw1 = _mm256_load_ps(nw.na_br_w[1] + k);

                            __m256 vdfb_s = (k == 0) ? vdfb2 : vdfb3;
                            __m256 vdbf_s = (k == 0) ? vdbf2 : vdbf3;
                            __m256 vfb_dot = _mm256_fmadd_ps(vdfb0, vnw0, _mm256_fmadd_ps(vdfb1, vnw1, _mm256_mul_ps(vdfb_s, vns)));
                            __m256 vbf_dot = _mm256_fmadd_ps(vdbf0, vbw0, _mm256_fmadd_ps(vdbf1, vbw1, _mm256_mul_ps(vdbf_s, vnbs)));
                            __m256 vdzg = _mm256_fmadd_ps(vpa, vfb_dot, _mm256_fmadd_ps(vpb, vbf_dot, vdzg_raw));
                            __m256 vdpa_fb = _mm256_mul_ps(vzg, vfb_dot);
                            __m256 vdpb_fb = _mm256_mul_ps(vzg, vbf_dot);
                            __m256 vpaz = _mm256_mul_ps(vpa, vzg);
                            __m256 vpbz = _mm256_mul_ps(vpb, vzg);

                            vdg_exp_acc = _mm256_fmadd_ps(vdzg, vza_f, vdg_exp_acc);
                            __m256 vdza = _mm256_mul_ps(vdzg, vg_exp);

                            // Load cached DynAct5 softmax weights directly from FP16 tape
                            __m256 vw0 = load_f16_8(tp.act_w[0][t] + a);
                            __m256 vw1 = load_f16_8(tp.act_w[1][t] + a);
                            __m256 vw2 = load_f16_8(tp.act_w[2][t] + a);
                            __m256 vw3 = load_f16_8(tp.act_w[3][t] + a);
                            __m256 vw4 = load_f16_8(tp.act_w[4][t] + a);

                            __m256 vz   = load_f16_8(tp.z_pre[t] + a);
                            __m256 vsig = load_f16_8(tp.sig_z[t] + a);
                            __m256 vp1  = _mm256_mul_ps(vz, vsig);
                            __m256 vp1_sw = _mm256_permute_ps(vp1, 0xB1);
                            __m256 vp2  = _mm256_mul_ps(vz, vp1_sw);
                            __m256 vp3  = fast_tanh_from_sig8(vsig);
                            __m256 vp4  = fast_exp8_neg(_mm256_mul_ps(v_mhalf_a, _mm256_mul_ps(vz, vz)));

                            __m256 dsilu = _mm256_mul_ps(vsig, _mm256_fmadd_ps(vz, _mm256_sub_ps(v_one, vsig), v_one));
                            __m256 vdz = _mm256_mul_ps(_mm256_mul_ps(vdza, vw1), dsilu);
                            vdz = _mm256_fmadd_ps(_mm256_mul_ps(vdza, vw3), _mm256_fnmadd_ps(vp3, vp3, v_one), vdz);
                            vdz = _mm256_fnmadd_ps(_mm256_mul_ps(vdza, vw4), _mm256_mul_ps(vz, vp4), vdz);
                            {
                                __m256 vdp2 = _mm256_mul_ps(vdza, vw2);
                                vdz = _mm256_fmadd_ps(vdp2, vp1_sw, vdz);
                                vdz = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_permute_ps(vdp2, 0xB1), _mm256_permute_ps(vz, 0xB1)), dsilu, vdz);
                            }

                            __m256 vp0 = v_zero;
                            {
                                __m256 vr = _mm256_max_ps(v_zero, _mm256_sub_ps(vz, _mm256_load_ps(nw.tau + k)));
                                __m256 mask_r = _mm256_cmp_ps(vr, v_zero, _CMP_GT_OQ);
                                __m256 vdp0_all = _mm256_mul_ps(vdza, vw0);
                                __m256 vleak = _mm256_mul_ps(_mm256_andnot_ps(mask_r, vdp0_all), v_leak_c);
                                vdz = _mm256_add_ps(vdz, vleak);
                                __m256 vdtau_acc = vleak;
                                if (_mm256_movemask_ps(mask_r) != 0) {
                                    __m256 vdp0 = _mm256_and_ps(vdp0_all, mask_r);
                                    __m256 vomg = _mm256_load_ps(nw.omg + k), vgam = _mm256_load_ps(nw.gam + k);
                                    __m256 vkap = _mm256_load_ps(nw.kap_sp + k), vksg = _mm256_load_ps(nw.kap_sig + k);
                                    __m256 vsn, vcs;
                                    fast_sincos8(_mm256_mul_ps(vomg, vz), vsn, vcs);
                                    __m256 vrc = _mm256_min_ps(vr, v_four);
                                    __m256 m_lt4 = _mm256_cmp_ps(vr, v_four, _CMP_LT_OQ);
                                    __m256 vgin = _mm256_fmadd_ps(vgam, vsn, _mm256_fmadd_ps(vkap, vrc, v_one));
                                    vp0 = _mm256_mul_ps(vr, vgin);
                                    __m256 vextra = _mm256_and_ps(_mm256_mul_ps(vr, vkap), m_lt4);
                                    __m256 vdr = _mm256_mul_ps(vdp0, _mm256_add_ps(vgin, vextra));
                                    __m256 vdp0_vr = _mm256_mul_ps(vdp0, vr);
                                    __m256 vdoz = _mm256_mul_ps(vdp0_vr, _mm256_mul_ps(vgam, vcs));
                                    vdz = _mm256_add_ps(vdz, _mm256_fmadd_ps(vdoz, vomg, vdr));
                                    vdtau_acc = _mm256_add_ps(vdtau_acc, vdr);
                                    _mm256_store_ps(gl.gam + k, _mm256_fmadd_ps(vdp0_vr, vsn, _mm256_load_ps(gl.gam + k)));
                                    _mm256_store_ps(gl.omg + k, _mm256_fmadd_ps(vdoz, vz, _mm256_load_ps(gl.omg + k)));
                                    _mm256_store_ps(gl.kap + k, _mm256_fmadd_ps(vdp0_vr, _mm256_mul_ps(vrc, vksg), _mm256_load_ps(gl.kap + k)));
                                }
                                _mm256_store_ps(gl.tau + k, _mm256_sub_ps(_mm256_load_ps(gl.tau + k), vdtau_acc));
                            }

                            __m256 vdap0_o, vdap1, vdap2, vdap3, vdap4;
                            dynact5_softmax_bwd(vw0, vw1, vw2, vw3, vw4,
                                                _mm256_mul_ps(vdza, vp0), _mm256_mul_ps(vdza, vp1),
                                                _mm256_mul_ps(vdza, vp2), _mm256_mul_ps(vdza, vp3),
                                                _mm256_mul_ps(vdza, vp4),
                                                vdap0_o, vdap1, vdap2, vdap3, vdap4);
                            vdg0 = _mm256_add_ps(vdg0, vdap0_o);
                            vdg1 = _mm256_add_ps(vdg1, vdap1); vdg2 = _mm256_add_ps(vdg2, vdap2);
                            vdg3 = _mm256_add_ps(vdg3, vdap3); vdg4 = _mm256_add_ps(vdg4, vdap4);
                            vdc0 = _mm256_fmadd_ps(vdap0_o, _mm256_load_ps(nw.av_w[0][0] + k),
                                   _mm256_fmadd_ps(vdap1,   _mm256_load_ps(nw.av_w[1][0] + k),
                                   _mm256_fmadd_ps(vdap2,   _mm256_load_ps(nw.av_w[2][0] + k),
                                   _mm256_fmadd_ps(vdap3,   _mm256_load_ps(nw.av_w[3][0] + k),
                                   _mm256_fmadd_ps(vdap4,   _mm256_load_ps(nw.av_w[4][0] + k), vdc0)))));
                            vdc1 = _mm256_fmadd_ps(vdap0_o, _mm256_load_ps(nw.av_w[0][1] + k),
                                   _mm256_fmadd_ps(vdap1,   _mm256_load_ps(nw.av_w[1][1] + k),
                                   _mm256_fmadd_ps(vdap2,   _mm256_load_ps(nw.av_w[2][1] + k),
                                   _mm256_fmadd_ps(vdap3,   _mm256_load_ps(nw.av_w[3][1] + k),
                                   _mm256_fmadd_ps(vdap4,   _mm256_load_ps(nw.av_w[4][1] + k), vdc1)))));
                            _mm256_store_ps(gl.anb[0] + k, _mm256_add_ps(_mm256_load_ps(gl.anb[0] + k), vdap0_o));
                            _mm256_store_ps(gl.anb[1] + k, _mm256_add_ps(_mm256_load_ps(gl.anb[1] + k), vdap1));
                            _mm256_store_ps(gl.anb[2] + k, _mm256_add_ps(_mm256_load_ps(gl.anb[2] + k), vdap2));
                            _mm256_store_ps(gl.anb[3] + k, _mm256_add_ps(_mm256_load_ps(gl.anb[3] + k), vdap3));
                            _mm256_store_ps(gl.anb[4] + k, _mm256_add_ps(_mm256_load_ps(gl.anb[4] + k), vdap4));
                            _mm256_store_ps(gl.av_w[0][0] + k, _mm256_fmadd_ps(vdap0_o, vc0, _mm256_load_ps(gl.av_w[0][0] + k)));
                            _mm256_store_ps(gl.av_w[0][1] + k, _mm256_fmadd_ps(vdap0_o, vc1, _mm256_load_ps(gl.av_w[0][1] + k)));
                            _mm256_store_ps(gl.av_w[1][0] + k, _mm256_fmadd_ps(vdap1,   vc0, _mm256_load_ps(gl.av_w[1][0] + k)));
                            _mm256_store_ps(gl.av_w[1][1] + k, _mm256_fmadd_ps(vdap1,   vc1, _mm256_load_ps(gl.av_w[1][1] + k)));
                            _mm256_store_ps(gl.av_w[2][0] + k, _mm256_fmadd_ps(vdap2,   vc0, _mm256_load_ps(gl.av_w[2][0] + k)));
                            _mm256_store_ps(gl.av_w[2][1] + k, _mm256_fmadd_ps(vdap2,   vc1, _mm256_load_ps(gl.av_w[2][1] + k)));
                            _mm256_store_ps(gl.av_w[3][0] + k, _mm256_fmadd_ps(vdap3,   vc0, _mm256_load_ps(gl.av_w[3][0] + k)));
                            _mm256_store_ps(gl.av_w[3][1] + k, _mm256_fmadd_ps(vdap3,   vc1, _mm256_load_ps(gl.av_w[3][1] + k)));
                            _mm256_store_ps(gl.av_w[4][0] + k, _mm256_fmadd_ps(vdap4,   vc0, _mm256_load_ps(gl.av_w[4][0] + k)));
                            _mm256_store_ps(gl.av_w[4][1] + k, _mm256_fmadd_ps(vdap4,   vc1, _mm256_load_ps(gl.av_w[4][1] + k)));

                            // NeuroAttn v3.1 Sharp Tri-Role backward
                            __m256 vgam_b = _mm256_load_ps(nw.na_gam + k);
                            __m256 vz_ffn = load_f16_8(tp.z_ffn[t] + a);
                            __m256 vtf = fast_tanh8(vz_ffn);
                            __m256 vta = fast_tanh8(vnctx);
                            __m256 vtfta = _mm256_mul_ps(vtf, vta);
                            __m256 vz_br = _mm256_fmadd_ps(vgam_b, vtfta, vnstm);

                            __m256 vdz_br = _mm256_mul_ps(vdz, vpb);
                            _mm256_store_ps(gl.na_gam + k, _mm256_fmadd_ps(vdz_br, vtfta, _mm256_load_ps(gl.na_gam + k)));
                            __m256 vdz_bg = _mm256_mul_ps(vdz_br, vgam_b);
                            __m256 vdtf = _mm256_mul_ps(_mm256_mul_ps(vdz_bg, vta), _mm256_fnmadd_ps(vtf, vtf, v_one));
                            __m256 vdta = _mm256_mul_ps(_mm256_mul_ps(vdz_bg, vtf), _mm256_fnmadd_ps(vta, vta, v_one));
                            __m256 vdz_ffn = _mm256_fmadd_ps(vdz, vpf, vdtf);
                            __m256 vdctx   = _mm256_fmadd_ps(vdz, vpa, vdta);
                            __m256 vdstm   = vdz_br;

                            __m256 vdnm1 = _mm256_mul_ps(vdap0_o, _mm256_load_ps(nw.na_ab_w[0] + k));
                            vdnm1 = _mm256_fmadd_ps(vdap1, _mm256_load_ps(nw.na_ab_w[1] + k), vdnm1);
                            vdnm1 = _mm256_fmadd_ps(vdap2, _mm256_load_ps(nw.na_ab_w[2] + k), vdnm1);
                            vdnm1 = _mm256_fmadd_ps(vdap3, _mm256_load_ps(nw.na_ab_w[3] + k), vdnm1);
                            vdnm1 = _mm256_fmadd_ps(vdap4, _mm256_load_ps(nw.na_ab_w[4] + k), vdnm1);
                            _mm256_store_ps(gl.na_ab_w[0] + k, _mm256_fmadd_ps(vdap0_o, vnm1, _mm256_load_ps(gl.na_ab_w[0] + k)));
                            _mm256_store_ps(gl.na_ab_w[1] + k, _mm256_fmadd_ps(vdap1,   vnm1, _mm256_load_ps(gl.na_ab_w[1] + k)));
                            _mm256_store_ps(gl.na_ab_w[2] + k, _mm256_fmadd_ps(vdap2,   vnm1, _mm256_load_ps(gl.na_ab_w[2] + k)));
                            _mm256_store_ps(gl.na_ab_w[3] + k, _mm256_fmadd_ps(vdap3,   vnm1, _mm256_load_ps(gl.na_ab_w[3] + k)));
                            _mm256_store_ps(gl.na_ab_w[4] + k, _mm256_fmadd_ps(vdap4,   vnm1, _mm256_load_ps(gl.na_ab_w[4] + k)));

                            __m256 vdpf = _mm256_mul_ps(vdz, vz_ffn);
                            __m256 vdpa = _mm256_add_ps(_mm256_fmadd_ps(vdz, vnctx, vdpa_fb), vdnm1);
                            __m256 vdpb = _mm256_add_ps(vdpb_harv,
                                          _mm256_fmadd_ps(v_two_a, vdnm1, _mm256_fmadd_ps(vdz, vz_br, vdpb_fb)));
                            __m256 vdot_p = _mm256_fmadd_ps(vpf, vdpf, _mm256_fmadd_ps(vpa, vdpa, _mm256_mul_ps(vpb, vdpb)));
                            __m256 vdla = _mm256_mul_ps(v_sharp, _mm256_mul_ps(vpa, _mm256_sub_ps(vdpa, vdot_p)));
                            __m256 vdlb = _mm256_mul_ps(v_sharp, _mm256_mul_ps(vpb, _mm256_sub_ps(vdpb, vdot_p)));

                            vdgs0 = _mm256_add_ps(vdgs0, vdla);
                            vdgs1 = _mm256_add_ps(vdgs1, vdlb);
                            vdtc0 = _mm256_fmadd_ps(vdla, _mm256_load_ps(nw.na_v_w[0][0] + k),
                                    _mm256_fmadd_ps(vdlb, _mm256_load_ps(nw.na_v_w[1][0] + k), vdtc0));
                            vdtc1 = _mm256_fmadd_ps(vdla, _mm256_load_ps(nw.na_v_w[0][1] + k),
                                    _mm256_fmadd_ps(vdlb, _mm256_load_ps(nw.na_v_w[1][1] + k), vdtc1));
                            _mm256_store_ps(gl.na_v_w[0][0] + k, _mm256_fmadd_ps(vdla, vtc0, _mm256_load_ps(gl.na_v_w[0][0] + k)));
                            _mm256_store_ps(gl.na_v_w[0][1] + k, _mm256_fmadd_ps(vdla, vtc1, _mm256_load_ps(gl.na_v_w[0][1] + k)));
                            _mm256_store_ps(gl.na_v_w[1][0] + k, _mm256_fmadd_ps(vdlb, vtc0, _mm256_load_ps(gl.na_v_w[1][0] + k)));
                            _mm256_store_ps(gl.na_v_w[1][1] + k, _mm256_fmadd_ps(vdlb, vtc1, _mm256_load_ps(gl.na_v_w[1][1] + k)));
                            _mm256_store_ps(gl.na_b_w[0] + k, _mm256_add_ps(_mm256_load_ps(gl.na_b_w[0] + k), vdla));
                            _mm256_store_ps(gl.na_b_w[1] + k, _mm256_add_ps(_mm256_load_ps(gl.na_b_w[1] + k), vdlb));

                            _mm256_store_ps(gl.na_s_w + k,    _mm256_fmadd_ps(vpaz, vdfb_s, _mm256_fmadd_ps(vdctx, va16_k, _mm256_load_ps(gl.na_s_w + k))));
                            _mm256_store_ps(gl.na_w_w[0] + k, _mm256_fmadd_ps(vpaz, vdfb0,  _mm256_fmadd_ps(vdctx, vnac0b, _mm256_load_ps(gl.na_w_w[0] + k))));
                            _mm256_store_ps(gl.na_w_w[1] + k, _mm256_fmadd_ps(vpaz, vdfb1,  _mm256_fmadd_ps(vdctx, vnac1b, _mm256_load_ps(gl.na_w_w[1] + k))));
                            _mm256_storeu_ps(da16_buf[t] + k, _mm256_fmadd_ps(vdctx, vns, _mm256_loadu_ps(da16_buf[t] + k)));
                            vdac0 = _mm256_fmadd_ps(vdctx, vnw0, vdac0);
                            vdac1 = _mm256_fmadd_ps(vdctx, vnw1, vdac1);

                            _mm256_store_ps(gl.na_br_s + k,    _mm256_fmadd_ps(vpbz, vdbf_s, _mm256_fmadd_ps(vdstm, vm16_k, _mm256_load_ps(gl.na_br_s + k))));
                            _mm256_store_ps(gl.na_br_w[0] + k, _mm256_fmadd_ps(vpbz, vdbf0,  _mm256_fmadd_ps(vdstm, vbrc0b, _mm256_load_ps(gl.na_br_w[0] + k))));
                            _mm256_store_ps(gl.na_br_w[1] + k, _mm256_fmadd_ps(vpbz, vdbf1,  _mm256_fmadd_ps(vdstm, vbrc1b, _mm256_load_ps(gl.na_br_w[1] + k))));
                            _mm256_storeu_ps(w.d_br_rot[t] + k, _mm256_fmadd_ps(vdstm, vnbs, _mm256_loadu_ps(w.d_br_rot[t] + k)));
                            vdbc0 = _mm256_fmadd_ps(vdstm, vbw0, vdbc0);
                            vdbc1 = _mm256_fmadd_ps(vdstm, vbw1, vdbc1);

                            _mm256_store_ps(dz_pack[i] + k, vdz_ffn);
                        }
                        d_harv_alpha_loop += hsum256(vdha_acc);

                        dg_buf[t][0] += hsum256(vdg0); dg_buf[t][1] += hsum256(vdg1);
                        dg_buf[t][2] += hsum256(vdg2); dg_buf[t][3] += hsum256(vdg3); dg_buf[t][4] += hsum256(vdg4);
                        dc_buf[t][0] += hsum256(vdc0); dc_buf[t][1] += hsum256(vdc1);
                        dsn_buf[t][0] += hsum256(vdgs0); dsn_buf[t][1] += hsum256(vdgs1);
                        dtc_buf[t][0] += hsum256(vdtc0); dtc_buf[t][1] += hsum256(vdtc1);
                        da16_buf[t][0] += hsum256(vdac0); da16_buf[t][1] += hsum256(vdac1);
                        w.d_br_c[t][0] += hsum256(vdbc0); w.d_br_c[t][1] += hsum256(vdbc1);

                        // Cartesian (Attention x FFN) Expert Router backward
                        float d_logit = hsum256(vdg_exp_acc) * g_exp * (1.0f - 0.5f * g_exp);
                        float sf_e = tp.er_sf[t][s_i], sa_e = tp.er_sa[t][s_i];
                        float sig_f = fast_sigmoid(sf_e), sig_a = fast_sigmoid(sa_e);
                        float tf_e = (2.0f * sig_f - 1.0f) / (1.0f - 2.0f * sig_f * (1.0f - sig_f));
                        float ta_e = (2.0f * sig_a - 1.0f) / (1.0f - 2.0f * sig_a * (1.0f - sig_a));
                        float bd_e = er_bd[e];
                        g_er_b[e] += d_logit;
                        g_er_bd[e] += d_logit * tf_e * ta_e;
                        float d_sf = d_logit * (1.0f + bd_e * ta_e * (1.0f - tf_e * tf_e));
                        float d_sa = d_logit * (1.0f + bd_e * tf_e * (1.0f - ta_e * ta_e));
                        axpy32(g_er_w + e * D, x_cond_buf[t], d_sf);
                        axpy32(g_lemb, er_w + e * D, d_sf);
                        axpy32(w.d_x_norm[t], er_w + e * D, d_sf);
                        axpy32(g_er_a + e * D, tp.attn_v[t], d_sa);
                        axpy32(w.d_attn_ffn[t], er_a + e * D, d_sa);
                    }

                    // Flush L1d-accumulated per-neuron gradients to G ONCE per expert!
                    acc16(g_tau + base, gl.tau);
                    acc16(g_gam + base, gl.gam);
                    acc16(g_omg + base, gl.omg);
                    acc16(g_kap + base, gl.kap);
                    for (int p = 0; p < P_ACT; ++p) {
                        acc16(g_anb     + p * M + base, gl.anb[p]);
                        acc16(g_na_ab_w + p * M + base, gl.na_ab_w[p]);
                        for (int r = 0; r < ACT_R; ++r) {
                            acc16(g_av_w + (p * ACT_R + r) * M + base, gl.av_w[p][r]);
                        }
                    }
                    acc16(g_na_gam + base, gl.na_gam);
                    for (int rl = 0; rl < NA_ROLES; ++rl) {
                        acc16(g_na_b_w + rl * M + base, gl.na_b_w[rl]);
                        for (int r = 0; r < ACT_R; ++r) {
                            acc16(g_na_v_w + (rl * ACT_R + r) * M + base, gl.na_v_w[rl][r]);
                        }
                    }
                    acc16(g_na_s_w  + base, gl.na_s_w);
                    acc16(g_na_br_s + base, gl.na_br_s);
                    for (int r = 0; r < NA_R_LOW; ++r) {
                        acc16(g_na_w_w  + r * M + base, gl.na_w_w[r]);
                        acc16(g_na_br_w + r * M + base, gl.na_br_w[r]);
                    }

                    // Zero-copy single-pass dual gw2, zero-copy gw1, and zero-copy indexed d_x_ffn!
                    gemm_tn_d32_acc_dual_idx(gw2 + base * D, s0_coef, w.d_moe_out, s1_coef, w.d_moe_d, exp_tok[e], cnt);
                    gemm_tn_d32_acc_idx(gw1 + base * D, dz_pack, x_ffn_buf, exp_tok[e], cnt);
                    if (e == 0) {
                        gemm_nn_d32_2t_idx<false>(dz_pack, w1 + base * D, d_xf_buf, exp_tok[e], cnt);
                    } else {
                        gemm_nn_d32_2t_idx<true>(dz_pack, w1 + base * D, d_xf_buf, exp_tok[e], cnt);
                    }
                }
            }

            // Per-token chain rule & batched na_u_w SGEMM
            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < D; i += 8) {
                    __m256 dxf = _mm256_loadu_ps(d_xf_buf[t] + i);
                    __m256 gm  = _mm256_loadu_ps(gm_buf[t] + i);
                    __m256 th  = _mm256_loadu_ps(th_buf[t] + i);
                    __m256 xn  = _mm256_loadu_ps(tp.x_norm[t] + i);
                    _mm256_storeu_ps(w.d_x_norm[t] + i, _mm256_fmadd_ps(dxf, gm, _mm256_loadu_ps(w.d_x_norm[t] + i)));
                    __m256 dxm = _mm256_mul_ps(_mm256_mul_ps(dxf, xn), _mm256_fnmadd_ps(th, th, v_one));
                    _mm256_storeu_ps(w.d_s1_norm[t] + i, dxm);
                    _mm256_storeu_ps(g_lemb + i, _mm256_add_ps(_mm256_loadu_ps(g_lemb + i), dxm));
                }
                for (int p = 0; p < P_ACT; ++p) {
                    if (dg_buf[t][p] == 0.0f) continue;
                    g_ar_b[p] += dg_buf[t][p];
                    axpy32(g_ar_w + p * D, x_cond_buf[t], dg_buf[t][p]);
                    axpy32(w.d_x_norm[t], ar_w + p * D, dg_buf[t][p]);
                    axpy32(g_lemb, ar_w + p * D, dg_buf[t][p]);
                }
                for (int rl = 0; rl < NA_ROLES; ++rl) {
                    if (dsn_buf[t][rl] == 0.0f) continue;
                    g_na_r_b[rl] += dsn_buf[t][rl];
                    axpy32(g_na_r_w + rl * D, x_cond_buf[t], dsn_buf[t][rl]);
                    axpy32(w.d_x_norm[t], na_r_w + rl * D, dsn_buf[t][rl]);
                    axpy32(g_lemb, na_r_w + rl * D, dsn_buf[t][rl]);
                }
                for (int r = 0; r < ACT_R; ++r) {
                    if (dc_buf[t][r] == 0.0f) continue;
                    axpy32(g_au_w + r * D, x_cond_buf[t], dc_buf[t][r]);
                    axpy32(w.d_x_norm[t], au_w + r * D, dc_buf[t][r]);
                    axpy32(g_lemb, au_w + r * D, dc_buf[t][r]);
                }
                if (d_r_logit[t] != 0.0f) {
                    axpy32(w.d_x_norm[t], r_w, d_r_logit[t]);
                }
                da16_buf[t][0] += dtc_buf[t][0] * (1.0f - tc_buf[t][0] * tc_buf[t][0]);
                w.d_br_c[t][0] += dtc_buf[t][1] * (1.0f - tc_buf[t][1] * tc_buf[t][1]);
            }
            gemm_tn_d32_acc(g_na_u_w, &da16_buf[0][0], D_EXP, &tp.attn_v[0][0], D, T, D_EXP);
            gemm_nn_d32_2t<true>(&da16_buf[0][0], D_EXP, na_u_w, &w.d_attn_ffn[0][0], D, T, D_EXP);
            G[Layout::harv_s0_gate + l] += d_harv_alpha_loop * harv_alpha * (1.0f - harv_alpha);

            // ---- Exact BPTT Backward for Causal 8x16 Delta-Rule Fast-Weight Working Memory (t = T-1 .. 0, Data Bus s1) ----
            {
                alignas(32) float dS[FW_R][FW_D]{};
                for (int t = T - 1; t >= 0; --t) {
                    alignas(32) float x_mem[D];
                    for (int i = 0; i < D; i += 8) {
                        _mm256_storeu_ps(x_mem + i,
                            _mm256_add_ps(_mm256_loadu_ps(tp.s1_norm[t] + i), _mm256_loadu_ps(lemb + i)));
                    }
                    __m256 vm0 = _mm256_loadu_ps(tp.fw_m_stm[t]), vm1 = _mm256_loadu_ps(tp.fw_m_stm[t] + 8);
                    __m256 vdm0 = v_zero, vdm1 = v_zero;
                    for (int d = 0; d < FW_D; ++d) {
                        __m256 vdr = _mm256_set1_ps(w.d_br_rot[t][d]);
                        _mm256_storeu_ps(g_fw_rot_w + d * FW_D,     _mm256_fmadd_ps(vdr, vm0, _mm256_loadu_ps(g_fw_rot_w + d * FW_D)));
                        _mm256_storeu_ps(g_fw_rot_w + d * FW_D + 8, _mm256_fmadd_ps(vdr, vm1, _mm256_loadu_ps(g_fw_rot_w + d * FW_D + 8)));
                        vdm0 = _mm256_fmadd_ps(vdr, _mm256_loadu_ps(fw_rot_w + d * FW_D),     vdm0);
                        vdm1 = _mm256_fmadd_ps(vdr, _mm256_loadu_ps(fw_rot_w + d * FW_D + 8), vdm1);
                    }
                    for (int r = 0; r < NA_R_LOW; ++r) {
                        __m256 vdb = _mm256_set1_ps(w.d_br_c[t][r]);
                        _mm256_storeu_ps(g_fw_u_w + r * FW_D,     _mm256_fmadd_ps(vdb, vm0, _mm256_loadu_ps(g_fw_u_w + r * FW_D)));
                        _mm256_storeu_ps(g_fw_u_w + r * FW_D + 8, _mm256_fmadd_ps(vdb, vm1, _mm256_loadu_ps(g_fw_u_w + r * FW_D + 8)));
                        vdm0 = _mm256_fmadd_ps(vdb, _mm256_loadu_ps(fw_u_w + r * FW_D),     vdm0);
                        vdm1 = _mm256_fmadd_ps(vdb, _mm256_loadu_ps(fw_u_w + r * FW_D + 8), vdm1);
                    }
                    const float lam = tp.fw_lam[t], bet = tp.fw_bet[t], inv_k = tp.fw_inv_k[t];
                    const __m256 vlam = _mm256_set1_ps(lam);
                    const __m256 verr0 = _mm256_loadu_ps(tp.fw_err[t]), verr1 = _mm256_loadu_ps(tp.fw_err[t] + 8);
                    __m256 vdlam_acc = v_zero;
                    float d_bet_acc = 0.0f;
                    __m256 vderr0 = v_zero, vderr1 = v_zero;
                    float d_q[FW_R], d_k[FW_R];
                    for (int r = 0; r < FW_R; ++r) {
                        float kr = tp.fw_k_norm[t][r], qr = tp.fw_q_vec[t][r];
                        __m256 vsp0 = _mm256_loadu_ps(tp.fw_S[t][r]), vsp1 = _mm256_loadu_ps(tp.fw_S[t][r] + 8);
                        __m256 vbk = _mm256_set1_ps(bet * kr);
                        __m256 vsn0 = _mm256_fmadd_ps(vbk, verr0, _mm256_mul_ps(vlam, vsp0));
                        __m256 vsn1 = _mm256_fmadd_ps(vbk, verr1, _mm256_mul_ps(vlam, vsp1));
                        d_q[r] = hsum256(_mm256_fmadd_ps(vsn0, vdm0, _mm256_mul_ps(vsn1, vdm1)));

                        __m256 vqr = _mm256_set1_ps(qr);
                        __m256 vds0 = _mm256_fmadd_ps(vqr, vdm0, _mm256_loadu_ps(dS[r]));
                        __m256 vds1 = _mm256_fmadd_ps(vqr, vdm1, _mm256_loadu_ps(dS[r] + 8));
                        _mm256_storeu_ps(dS[r],     vds0);
                        _mm256_storeu_ps(dS[r] + 8, vds1);

                        vdlam_acc = _mm256_fmadd_ps(vds0, vsp0, _mm256_fmadd_ps(vds1, vsp1, vdlam_acc));
                        float ds_err_s = hsum256(_mm256_fmadd_ps(vds0, verr0, _mm256_mul_ps(vds1, verr1)));
                        d_bet_acc += kr * ds_err_s;
                        d_k[r] = bet * ds_err_s;

                        __m256 vkr_b = _mm256_set1_ps(bet * kr);
                        vderr0 = _mm256_fmadd_ps(vkr_b, vds0, vderr0);
                        vderr1 = _mm256_fmadd_ps(vkr_b, vds1, vderr1);
                    }
                    alignas(32) float d_v[FW_D];
                    _mm256_storeu_ps(d_v,     vderr0);
                    _mm256_storeu_ps(d_v + 8, vderr1);
                    for (int r = 0; r < FW_R; ++r) {
                        __m256 vsp0 = _mm256_loadu_ps(tp.fw_S[t][r]), vsp1 = _mm256_loadu_ps(tp.fw_S[t][r] + 8);
                        d_k[r] -= hsum256(_mm256_fmadd_ps(vderr0, vsp0, _mm256_mul_ps(vderr1, vsp1)));
                        __m256 vkr = _mm256_set1_ps(tp.fw_k_norm[t][r]);
                        _mm256_storeu_ps(dS[r],     _mm256_fnmadd_ps(vkr, vderr0, _mm256_mul_ps(vlam, _mm256_loadu_ps(dS[r]))));
                        _mm256_storeu_ps(dS[r] + 8, _mm256_fnmadd_ps(vkr, vderr1, _mm256_mul_ps(vlam, _mm256_loadu_ps(dS[r] + 8))));
                    }
                    float k_dot_dk = 0.0f;
                    for (int r = 0; r < FW_R; ++r) k_dot_dk += tp.fw_k_norm[t][r] * d_k[r];
                    for (int r = 0; r < FW_R; ++r) {
                        float dk_raw = inv_k * (d_k[r] - tp.fw_k_norm[t][r] * k_dot_dk);
                        axpy32(g_fw_k_w + r * D, tp.attn_v[t], dk_raw);
                        axpy32(w.d_attn_ffn[t], fw_k_w + r * D, dk_raw);
                    }
                    for (int d = 0; d < FW_D; ++d) {
                        axpy32(g_fw_v_w + d * D, tp.attn_v[t], d_v[d]);
                        axpy32(w.d_attn_ffn[t], fw_v_w + d * D, d_v[d]);
                    }
                    for (int r = 0; r < FW_R; ++r) {
                        axpy32(g_fw_q_w + r * D, x_mem, d_q[r]);
                        axpy32(w.d_s1_norm[t], fw_q_w + r * D, d_q[r]);
                        axpy32(g_lemb, fw_q_w + r * D, d_q[r]);
                    }
                    float d_lam_l = hsum256(vdlam_acc) * lam * (1.0f - lam);
                    float d_bet_l = d_bet_acc * bet * (1.0f - bet);
                    g_fw_g_b[0] += d_lam_l;
                    g_fw_g_b[1] += d_bet_l;
                    axpy32(g_fw_g_w + 0 * D, x_mem, d_lam_l);
                    axpy32(w.d_s1_norm[t], fw_g_w + 0 * D, d_lam_l);
                    axpy32(g_lemb, fw_g_w + 0 * D, d_lam_l);
                    axpy32(g_fw_g_w + 1 * D, x_mem, d_bet_l);
                    axpy32(w.d_s1_norm[t], fw_g_w + 1 * D, d_bet_l);
                    axpy32(g_lemb, fw_g_w + 1 * D, d_bet_l);
                }
            }

            for (int t = 0; t < T; ++t) {
                rmsnorm_bwd32(tp.h_mid[t], P + Layout::norm2 + l * D, w.d_x_norm[t], tp.n2_inv[t],
                              w.d_h_mid[t], G + Layout::norm2 + l * D);
                rmsnorm_bwd32(tp.s1_in[t], P + Layout::norm2 + l * D, w.d_s1_norm[t], tp.s1_inv[t],
                              w.d_s1[t], G + Layout::norm2 + l * D);
            }

            // ---- LearnedKernelAttention backward (2 Alternating Blocks, DH=16) ----
            const int blk = l & 1;
            const float* w_proj = P + Layout::w_proj + blk * (D * D);
            float* gw_proj = G + Layout::w_proj + blk * (D * D);
            const float* vg_w = P + Layout::val_gate_w + blk * (H * D);
            float* g_vg_w = G + Layout::val_gate_w + blk * (H * D);
            float* g_vg_b = G + Layout::val_gate_b + blk * H;
            const float* pm_lb = P + Layout::proj_loop_mod + l * D;
            const float* pm_v  = P + Layout::proj_dyn_v + blk * (QKV_R * D);
            float* g_pm_lb = G + Layout::proj_loop_mod + l * D;
            float* g_pm_v  = G + Layout::proj_dyn_v + blk * (QKV_R * D);
            const float* qm_u_p = P + Layout::qkv_dyn_u + blk * (QKV_R * D);
            float* g_qm_u_p = G + Layout::qkv_dyn_u + blk * (QKV_R * D);
            const __m256 v_two_p = _mm256_set1_ps(2.0f);

            alignas(32) float d_n1_out[MAX_T][D];
            alignas(32) float d_gated_all[MAX_T][D];
            alignas(32) float pm_sig_buf[MAX_T][D];
            __m256 v_rs = _mm256_set1_ps(RES_SCALE);
            for (int t = 0; t < T; ++t) {
                std::memset(d_n1_out[t], 0, sizeof(float) * D);
                __m256 vmc0 = _mm256_set1_ps(tp.qkv_mc[t][0]);
                __m256 vmc1 = _mm256_set1_ps(tp.qkv_mc[t][1]);
                for (int h = 0; h < H; ++h) {
                    __m256 vvg = _mm256_set1_ps(tp.v_gate[t][h]);
                    for (int o = 0; o < DH; o += 8) {
                        int d = h * DH + o;
                        __m256 vrm = _mm256_fmadd_ps(vmc0, _mm256_loadu_ps(pm_v + 0 * D + d),
                                     _mm256_fmadd_ps(vmc1, _mm256_loadu_ps(pm_v + 1 * D + d),
                                     _mm256_loadu_ps(pm_lb + d)));
                        __m256 vsig = fast_sigmoid8(vrm);
                        _mm256_storeu_ps(pm_sig_buf[t] + d, vsig);
                        __m256 vpm = _mm256_mul_ps(v_two_p, vsig);
                        _mm256_storeu_ps(w.gated_buf[t] + d,
                            _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(tp.attn_v[t] + d), vvg), vpm));
                    }
                }
                for (int i = 0; i < D; i += 8) {
                    _mm256_storeu_ps(w.d_proj_scaled[t] + i, _mm256_mul_ps(_mm256_loadu_ps(w.d_h_mid[t] + i), v_rs));
                }
            }
            gemm_nn_d32_2t<false>(&w.d_proj_scaled[0][0], D, w_proj, &d_gated_all[0][0], D, T, D);
            gemm_tn_d32_acc(gw_proj, &w.d_proj_scaled[0][0], D, &w.gated_buf[0][0], D, T, D);

            for (int t = 0; t < T; ++t) {
                __m256 vmc0 = _mm256_set1_ps(tp.qkv_mc[t][0]);
                __m256 vmc1 = _mm256_set1_ps(tp.qkv_mc[t][1]);
                __m256 vdmc0 = v_zero, vdmc1 = v_zero;
                // Val-gate + 32-ch proj modulation backward (reuses cached pm_sig_buf!)
                for (int h = 0; h < H; ++h) {
                    float vg = tp.v_gate[t][h];
                    __m256 vvg = _mm256_set1_ps(vg);
                    __m256 vdvg_acc = v_zero;
                    for (int o = 0; o < DH; o += 8) {
                        int d = h * DH + o;
                        __m256 vpv0 = _mm256_loadu_ps(pm_v + 0 * D + d);
                        __m256 vpv1 = _mm256_loadu_ps(pm_v + 1 * D + d);
                        __m256 vsig = _mm256_loadu_ps(pm_sig_buf[t] + d);
                        __m256 vpm  = _mm256_mul_ps(v_two_p, vsig);
                        __m256 vdg  = _mm256_loadu_ps(d_gated_all[t] + d);
                        __m256 vav  = _mm256_loadu_ps(tp.attn_v[t] + d);
                        __m256 vdg_pre = _mm256_mul_ps(vdg, vpm);
                        vdvg_acc = _mm256_fmadd_ps(vdg_pre, vav, vdvg_acc);
                        _mm256_storeu_ps(w.d_attn_out[t] + d, _mm256_fmadd_ps(vdg_pre, vvg, _mm256_loadu_ps(w.d_attn_ffn[t] + d)));
                        __m256 vdrm = _mm256_mul_ps(_mm256_mul_ps(vdg, _mm256_mul_ps(vav, vvg)),
                                      _mm256_mul_ps(vpm, _mm256_sub_ps(v_one, vsig)));
                        _mm256_storeu_ps(g_pm_lb + d, _mm256_add_ps(_mm256_loadu_ps(g_pm_lb + d), vdrm));
                        _mm256_storeu_ps(g_pm_v + 0 * D + d, _mm256_fmadd_ps(vdrm, vmc0, _mm256_loadu_ps(g_pm_v + 0 * D + d)));
                        _mm256_storeu_ps(g_pm_v + 1 * D + d, _mm256_fmadd_ps(vdrm, vmc1, _mm256_loadu_ps(g_pm_v + 1 * D + d)));
                        vdmc0 = _mm256_fmadd_ps(vdrm, vpv0, vdmc0);
                        vdmc1 = _mm256_fmadd_ps(vdrm, vpv1, vdmc1);
                    }
                    float dvg_l = hsum256(vdvg_acc) * vg * (1.0f - vg);
                    g_vg_b[h] += dvg_l;
                    axpy32(g_vg_w + h * D, tp.n1_out[t], dvg_l);
                    axpy32(d_n1_out[t], vg_w + h * D, dvg_l);
                }
                float dmc0 = hsum256(vdmc0), dmc1 = hsum256(vdmc1);
                axpy32(g_qm_u_p + 0 * D, tp.n1_out[t], dmc0);
                axpy32(d_n1_out[t], qm_u_p + 0 * D, dmc0);
                axpy32(g_qm_u_p + 1 * D, tp.n1_out[t], dmc1);
                axpy32(d_n1_out[t], qm_u_p + 1 * D, dmc1);
            }

            // 2-Kernel Attention scores & Q/K/V backward (Softmax + MaxCenteredSparse)
            for (int h = 0; h < H; ++h) {
                for (int t = 0; t < T; ++t) {
                    std::memset(w.d_q_rot[h][t], 0, sizeof(float) * DH);
                    std::memset(w.d_k_rot[h][t], 0, sizeof(float) * DH);
                    std::memset(w.d_v[h][t], 0, sizeof(float) * DH);
                }
            }

            const float* dot_w  = P + Layout::dot_w + blk * (H * D);
            const float* dist_w = P + Layout::dist_w + blk * (H * D);
            const float* rho_w  = P + Layout::rho_w + blk * (H * D);
            const float* aa_w   = P + Layout::attn_act_w + blk * (H * 2 * D);

            for (int h = 0; h < H; ++h) {
                float g_la = 0.0f;
                float* g_rel_h = G + Layout::rel_bias + (blk * H + h) * MAX_T;
                const float* rw_h = rho_w + h * D;
                float* g_rw_h = G + Layout::rho_w + (blk * H + h) * D;
                const float* aaw_mg = aa_w + (h * 2 + 0) * D;
                const float* aaw_qd = aa_w + (h * 2 + 1) * D;
                float* g_aaw_mg = G + Layout::attn_act_w + ((blk * H + h) * 2 + 0) * D;
                float* g_aaw_qd = G + Layout::attn_act_w + ((blk * H + h) * 2 + 1) * D;
                alignas(32) float v_t[DH][MAX_T];
                for (int t = 0; t < T; ++t) {
                    const float* vr = tp.v_mat[h][t];
                    for (int d = 0; d < DH; ++d) v_t[d][t] = vr[d];
                }

                alignas(32) float da_mat[4][MAX_T];
                alignas(32) float aw_mat[4][MAX_T];
                alignas(32) float dsc_mat[4][MAX_T];
                alignas(32) float qs_mat[4][DH];

                for (int i0 = 0; i0 < T; i0 += 4) {
                    const int nb = std::min(4, T - i0);
                    const int max_j = i0 + nb - 1;
                    const int j_vec = (nb == 4) ? ((i0 + 1) & ~7) : 0;

                    // 1. 4-query tiled d_attn = d_out @ V^T over shared prefix j = 0 .. j_vec (4x fewer v_t loads!)
                    if (nb == 4 && j_vec > 0) {
                        const float* d0 = w.d_attn_out[i0 + 0] + h * DH;
                        const float* d1 = w.d_attn_out[i0 + 1] + h * DH;
                        const float* d2 = w.d_attn_out[i0 + 2] + h * DH;
                        const float* d3 = w.d_attn_out[i0 + 3] + h * DH;
                        for (int j = 0; j < j_vec; j += 8) {
                            __m256 vt = _mm256_loadu_ps(v_t[0] + j);
                            __m256 c0 = _mm256_mul_ps(_mm256_broadcast_ss(d0), vt);
                            __m256 c1 = _mm256_mul_ps(_mm256_broadcast_ss(d1), vt);
                            __m256 c2 = _mm256_mul_ps(_mm256_broadcast_ss(d2), vt);
                            __m256 c3 = _mm256_mul_ps(_mm256_broadcast_ss(d3), vt);
                            for (int d = 1; d < DH; ++d) {
                                vt = _mm256_loadu_ps(v_t[d] + j);
                                c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(d0 + d), vt, c0);
                                c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(d1 + d), vt, c1);
                                c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(d2 + d), vt, c2);
                                c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(d3 + d), vt, c3);
                            }
                            _mm256_store_ps(da_mat[0] + j, c0);
                            _mm256_store_ps(da_mat[1] + j, c1);
                            _mm256_store_ps(da_mat[2] + j, c2);
                            _mm256_store_ps(da_mat[3] + j, c3);
                        }
                    }

                    float aq_arr[4], omaq_arr[4], mgsig_arr[4], gaq_arr[4], gmg_arr[4];
                    float gw0_arr[4], gw2_arr[4], wmc_arr[4], wsm_arr[4], sumdsc_arr[4];
                    float dotc_arr[4], distb_arr[4], temp_arr[4], qks_arr[4], dssig_arr[4];

                    // 2. Per-query Softmax + MaxCenteredSparse backward + g_rel_h update
                    for (int q = 0; q < nb; ++q) {
                        const int i = i0 + q;
                        const float* dout_h = w.d_attn_out[i] + h * DH;
                        int j = j_vec;
                        if (nb < 4) {
                            for (; j + 8 <= i + 1; j += 8) {
                                __m256 da8 = _mm256_mul_ps(_mm256_broadcast_ss(dout_h), _mm256_loadu_ps(v_t[0] + j));
                                for (int d = 1; d < DH; ++d) da8 = _mm256_fmadd_ps(_mm256_broadcast_ss(dout_h + d), _mm256_loadu_ps(v_t[d] + j), da8);
                                _mm256_store_ps(da_mat[q] + j, da8);
                            }
                        }
                        for (; j <= i; ++j) da_mat[q][j] = dot16(dout_h, tp.v_mat[h][j]);

                        float aq_h = fast_sigmoid(tp.dyn_qd_pre[h][i]);
                        float one_m_aq_h = 1.0f - aq_h;
                        float mg_sig_h = fast_sigmoid(tp.dyn_mg_pre[h][i]);
                        float inv_mc = 1.0f / (tp.mc_sum[h][i] + 1e-6f);
                        float w_mc = tp.dyn_w_mc[h][i], w_sm = 1.0f - w_mc;
                        const float* psm_row = w.attn_psm(l, h, i, T);
                        const float* rmc_row = w.attn_rmc(l, h, i, T);

                        float g_w0 = 0.0f, g_w2 = 0.0f;
                        {
                            __m256 vw0 = _mm256_set1_ps(w_sm), vw2 = _mm256_set1_ps(w_mc);
                            __m256 vimc = _mm256_set1_ps(inv_mc), vaq = _mm256_set1_ps(aq_h), vomaq = _mm256_set1_ps(one_m_aq_h);
                            __m256 vgw0 = v_zero, vgw2 = v_zero;
                            int jj = 0;
                            for (; jj + 8 <= i + 1; jj += 8) {
                                __m256 vda = _mm256_load_ps(da_mat[q] + jj);
                                __m256 psm = _mm256_loadu_ps(psm_row + jj);
                                __m256 rc  = _mm256_loadu_ps(rmc_row + jj);
                                __m256 pmc = _mm256_mul_ps(_mm256_mul_ps(rc, _mm256_fmadd_ps(vaq, rc, vomaq)), vimc);
                                vgw0 = _mm256_fmadd_ps(vda, psm, vgw0);
                                vgw2 = _mm256_fmadd_ps(vda, pmc, vgw2);
                                _mm256_store_ps(aw_mat[q] + jj, _mm256_fmadd_ps(vw0, psm, _mm256_mul_ps(vw2, pmc)));
                            }
                            g_w0 = hsum256(vgw0); g_w2 = hsum256(vgw2);
                            for (; jj <= i; ++jj) {
                                float da = da_mat[q][jj], psm = psm_row[jj], rc = rmc_row[jj];
                                float pmc = rc * (one_m_aq_h + aq_h * rc) * inv_mc;
                                g_w0 += da * psm; g_w2 += da * pmc;
                                aw_mat[q][jj] = w_sm * psm + w_mc * pmc;
                            }
                            for (int z = i + 1; z <= max_j; ++z) aw_mat[q][z] = 0.0f;
                        }

                        float dot_sm = w_sm * g_w0, dot_mc = w_mc * g_w2;
                        float g_aq_i = 0.0f, g_sp_mg_i = 0.0f, g_max_tok = 0.0f, sum_dsc = 0.0f;
                        {
                            __m256 vw0 = _mm256_set1_ps(w_sm), vw2 = _mm256_set1_ps(w_mc);
                            __m256 vdsm = _mm256_set1_ps(dot_sm), vdmc = _mm256_set1_ps(dot_mc);
                            __m256 vimc = _mm256_set1_ps(inv_mc), vomaq = _mm256_set1_ps(one_m_aq_h), v2aq = _mm256_set1_ps(2.0f * aq_h);
                            __m256 vgaq = v_zero, vgmg = v_zero, vsdsc = v_zero;
                            int jj = 0;
                            for (; jj + 8 <= i + 1; jj += 8) {
                                __m256 vda = _mm256_load_ps(da_mat[q] + jj);
                                __m256 vdsc = _mm256_mul_ps(_mm256_loadu_ps(psm_row + jj), _mm256_fmsub_ps(vda, vw0, vdsm));
                                __m256 vrc = _mm256_loadu_ps(rmc_row + jj);
                                __m256 mrc = _mm256_cmp_ps(vrc, v_zero, _CMP_GT_OQ);
                                __m256 vdraw_mc = _mm256_and_ps(_mm256_mul_ps(_mm256_fmsub_ps(vda, vw2, vdmc), vimc), mrc);
                                vgaq = _mm256_fmadd_ps(vdraw_mc, _mm256_mul_ps(vrc, _mm256_sub_ps(vrc, v_one)), vgaq);
                                __m256 vdrc = _mm256_mul_ps(vdraw_mc, _mm256_fmadd_ps(v2aq, vrc, vomaq));
                                vdsc = _mm256_add_ps(vdsc, vdrc);
                                vgmg = _mm256_add_ps(vgmg, vdrc);
                                _mm256_store_ps(dsc_mat[q] + jj, vdsc);
                                vsdsc = _mm256_add_ps(vsdsc, vdsc);
                            }
                            float mg_add = hsum256(vgmg);
                            g_aq_i += hsum256(vgaq); g_sp_mg_i += mg_add; g_max_tok -= mg_add;
                            sum_dsc = hsum256(vsdsc);
                            for (; jj <= i; ++jj) {
                                float da = da_mat[q][jj];
                                float d_sc = psm_row[jj] * (da * w_sm - dot_sm);
                                float rc = rmc_row[jj];
                                if (rc > 0.0f) {
                                    float d_raw = (da * w_mc - dot_mc) * inv_mc;
                                    g_aq_i += d_raw * rc * (rc - 1.0f);
                                    float d_rc = d_raw * (one_m_aq_h + 2.0f * aq_h * rc);
                                    d_sc += d_rc; g_max_tok -= d_rc; g_sp_mg_i += d_rc;
                                }
                                dsc_mat[q][jj] = d_sc; sum_dsc += d_sc;
                            }
                            dsc_mat[q][tp.arg_max[h][i]] += g_max_tok;
                            sum_dsc += g_max_tok;
                            for (int z = i + 1; z <= max_j; ++z) dsc_mat[q][z] = 0.0f;

                            // Vectorized g_rel_h update (4-wide reverse shuffle)
                            int rj = 0;
                            for (; rj + 4 <= i + 1; rj += 4) {
                                __m128 ds4 = _mm_loadu_ps(dsc_mat[q] + rj);
                                __m128 ds4_rev = _mm_shuffle_ps(ds4, ds4, 0x1B);
                                float* gr = g_rel_h + i - rj - 3;
                                _mm_storeu_ps(gr, _mm_add_ps(_mm_loadu_ps(gr), ds4_rev));
                            }
                            for (; rj <= i; ++rj) g_rel_h[i - rj] += dsc_mat[q][rj];
                        }

                        float dist_p = tp.dyn_dist_pre[h][i];
                        float ds = fast_softplus(dist_p);
                        float ds_sig = fast_sigmoid(dist_p);
                        float dot_c = (tp.dyn_dot[h][i] + ds * (2.0f * INV_SQRT_DH)) * INV_SQRT_DH;
                        float dist_b = -2.0f * ds;
                        float temp = (1.0f + alpha_log[blk][h] * tables.log_pos[i]) * INV_SQRT_DH;
                        float qk_s = dot_c * temp;
                        __m256 vqks = _mm256_set1_ps(qk_s);
                        _mm256_store_ps(qs_mat[q],     _mm256_mul_ps(_mm256_loadu_ps(tp.q_rot[h][i]),     vqks));
                        _mm256_store_ps(qs_mat[q] + 8, _mm256_mul_ps(_mm256_loadu_ps(tp.q_rot[h][i] + 8), vqks));

                        aq_arr[q] = aq_h; omaq_arr[q] = one_m_aq_h; mgsig_arr[q] = mg_sig_h;
                        gaq_arr[q] = g_aq_i; gmg_arr[q] = g_sp_mg_i;
                        gw0_arr[q] = g_w0; gw2_arr[q] = g_w2; wmc_arr[q] = w_mc; wsm_arr[q] = w_sm;
                        sumdsc_arr[q] = sum_dsc; dotc_arr[q] = dot_c; distb_arr[q] = dist_b;
                        temp_arr[q] = temp; qks_arr[q] = qk_s; dssig_arr[q] = ds_sig;
                    }

                    // 3. 4-Query Tiled d_v, d_k_rot, and d_q_rot (4x fewer d_v, d_k_rot, and k_rot memory ops!)
                    __m256 vdq00 = v_zero, vdq01 = v_zero, vdq10 = v_zero, vdq11 = v_zero;
                    __m256 vdq20 = v_zero, vdq21 = v_zero, vdq30 = v_zero, vdq31 = v_zero;
                    if (nb == 4) {
                        const __m256 do00 = _mm256_loadu_ps(w.d_attn_out[i0 + 0] + h * DH),     do01 = _mm256_loadu_ps(w.d_attn_out[i0 + 0] + h * DH + 8);
                        const __m256 do10 = _mm256_loadu_ps(w.d_attn_out[i0 + 1] + h * DH),     do11 = _mm256_loadu_ps(w.d_attn_out[i0 + 1] + h * DH + 8);
                        const __m256 do20 = _mm256_loadu_ps(w.d_attn_out[i0 + 2] + h * DH),     do21 = _mm256_loadu_ps(w.d_attn_out[i0 + 2] + h * DH + 8);
                        const __m256 do30 = _mm256_loadu_ps(w.d_attn_out[i0 + 3] + h * DH),     do31 = _mm256_loadu_ps(w.d_attn_out[i0 + 3] + h * DH + 8);
                        for (int jj = 0; jj <= max_j; ++jj) {
                            __m256 a0 = _mm256_broadcast_ss(aw_mat[0] + jj);
                            __m256 a1 = _mm256_broadcast_ss(aw_mat[1] + jj);
                            __m256 a2 = _mm256_broadcast_ss(aw_mat[2] + jj);
                            __m256 a3 = _mm256_broadcast_ss(aw_mat[3] + jj);
                            __m256 dv0 = _mm256_loadu_ps(w.d_v[h][jj]);
                            __m256 dv1 = _mm256_loadu_ps(w.d_v[h][jj] + 8);
                            dv0 = _mm256_fmadd_ps(do00, a0, dv0); dv1 = _mm256_fmadd_ps(do01, a0, dv1);
                            dv0 = _mm256_fmadd_ps(do10, a1, dv0); dv1 = _mm256_fmadd_ps(do11, a1, dv1);
                            dv0 = _mm256_fmadd_ps(do20, a2, dv0); dv1 = _mm256_fmadd_ps(do21, a2, dv1);
                            dv0 = _mm256_fmadd_ps(do30, a3, dv0); dv1 = _mm256_fmadd_ps(do31, a3, dv1);
                            _mm256_storeu_ps(w.d_v[h][jj],     dv0);
                            _mm256_storeu_ps(w.d_v[h][jj] + 8, dv1);
                        }
                        // Loop A: d_q_rot (11 YMM regs -> ZERO register spills!)
                        for (int jj = 0; jj <= max_j; ++jj) {
                            __m256 k0 = _mm256_loadu_ps(tp.k_rot[h][jj]);
                            __m256 k1 = _mm256_loadu_ps(tp.k_rot[h][jj] + 8);
                            __m256 vs;
                            vs = _mm256_broadcast_ss(dsc_mat[0] + jj); vdq00 = _mm256_fmadd_ps(k0, vs, vdq00); vdq01 = _mm256_fmadd_ps(k1, vs, vdq01);
                            vs = _mm256_broadcast_ss(dsc_mat[1] + jj); vdq10 = _mm256_fmadd_ps(k0, vs, vdq10); vdq11 = _mm256_fmadd_ps(k1, vs, vdq11);
                            vs = _mm256_broadcast_ss(dsc_mat[2] + jj); vdq20 = _mm256_fmadd_ps(k0, vs, vdq20); vdq21 = _mm256_fmadd_ps(k1, vs, vdq21);
                            vs = _mm256_broadcast_ss(dsc_mat[3] + jj); vdq30 = _mm256_fmadd_ps(k0, vs, vdq30); vdq31 = _mm256_fmadd_ps(k1, vs, vdq31);
                        }
                        // Loop B: d_k_rot (11 YMM regs -> ZERO register spills!)
                        const __m256 qs00 = _mm256_load_ps(qs_mat[0]),     qs01 = _mm256_load_ps(qs_mat[0] + 8);
                        const __m256 qs10 = _mm256_load_ps(qs_mat[1]),     qs11 = _mm256_load_ps(qs_mat[1] + 8);
                        const __m256 qs20 = _mm256_load_ps(qs_mat[2]),     qs21 = _mm256_load_ps(qs_mat[2] + 8);
                        const __m256 qs30 = _mm256_load_ps(qs_mat[3]),     qs31 = _mm256_load_ps(qs_mat[3] + 8);
                        for (int jj = 0; jj <= max_j; ++jj) {
                            __m256 dk0 = _mm256_loadu_ps(w.d_k_rot[h][jj]);
                            __m256 dk1 = _mm256_loadu_ps(w.d_k_rot[h][jj] + 8);
                            __m256 vs;
                            vs = _mm256_broadcast_ss(dsc_mat[0] + jj); dk0 = _mm256_fmadd_ps(qs00, vs, dk0); dk1 = _mm256_fmadd_ps(qs01, vs, dk1);
                            vs = _mm256_broadcast_ss(dsc_mat[1] + jj); dk0 = _mm256_fmadd_ps(qs10, vs, dk0); dk1 = _mm256_fmadd_ps(qs11, vs, dk1);
                            vs = _mm256_broadcast_ss(dsc_mat[2] + jj); dk0 = _mm256_fmadd_ps(qs20, vs, dk0); dk1 = _mm256_fmadd_ps(qs21, vs, dk1);
                            vs = _mm256_broadcast_ss(dsc_mat[3] + jj); dk0 = _mm256_fmadd_ps(qs30, vs, dk0); dk1 = _mm256_fmadd_ps(qs31, vs, dk1);
                            _mm256_storeu_ps(w.d_k_rot[h][jj],     dk0);
                            _mm256_storeu_ps(w.d_k_rot[h][jj] + 8, dk1);
                        }
                    } else {
                        for (int q = 0; q < nb; ++q) {
                            const int i = i0 + q;
                            const __m256 do0 = _mm256_loadu_ps(w.d_attn_out[i] + h * DH);
                            const __m256 do1 = _mm256_loadu_ps(w.d_attn_out[i] + h * DH + 8);
                            const __m256 qs0 = _mm256_load_ps(qs_mat[q]);
                            const __m256 qs1 = _mm256_load_ps(qs_mat[q] + 8);
                            __m256 dq0 = v_zero, dq1 = v_zero;
                            for (int jj = 0; jj <= i; ++jj) {
                                __m256 va = _mm256_broadcast_ss(aw_mat[q] + jj);
                                _mm256_storeu_ps(w.d_v[h][jj],     _mm256_fmadd_ps(do0, va, _mm256_loadu_ps(w.d_v[h][jj])));
                                _mm256_storeu_ps(w.d_v[h][jj] + 8, _mm256_fmadd_ps(do1, va, _mm256_loadu_ps(w.d_v[h][jj] + 8)));
                                __m256 vs = _mm256_broadcast_ss(dsc_mat[q] + jj);
                                dq0 = _mm256_fmadd_ps(_mm256_loadu_ps(tp.k_rot[h][jj]),     vs, dq0);
                                dq1 = _mm256_fmadd_ps(_mm256_loadu_ps(tp.k_rot[h][jj] + 8), vs, dq1);
                                _mm256_storeu_ps(w.d_k_rot[h][jj],     _mm256_fmadd_ps(qs0, vs, _mm256_loadu_ps(w.d_k_rot[h][jj])));
                                _mm256_storeu_ps(w.d_k_rot[h][jj] + 8, _mm256_fmadd_ps(qs1, vs, _mm256_loadu_ps(w.d_k_rot[h][jj] + 8)));
                            }
                            if (q == 0) { vdq00 = dq0; vdq01 = dq1; }
                            else if (q == 1) { vdq10 = dq0; vdq11 = dq1; }
                            else if (q == 2) { vdq20 = dq0; vdq21 = dq1; }
                        }
                    }

                    // 4. Finalize d_q_rot + fused 5-in-1 d_n1_out[i] update (1 load+store instead of 5!)
                    for (int q = 0; q < nb; ++q) {
                        const int i = i0 + q;
                        __m256 vdqi_u0 = (q == 0) ? vdq00 : (q == 1) ? vdq10 : (q == 2) ? vdq20 : vdq30;
                        __m256 vdqi_u1 = (q == 0) ? vdq01 : (q == 1) ? vdq11 : (q == 2) ? vdq21 : vdq31;
                        __m256 vqks = _mm256_set1_ps(qks_arr[q]);
                        _mm256_storeu_ps(w.d_q_rot[h][i],     _mm256_fmadd_ps(vdqi_u0, vqks, _mm256_loadu_ps(w.d_q_rot[h][i])));
                        _mm256_storeu_ps(w.d_q_rot[h][i] + 8, _mm256_fmadd_ps(vdqi_u1, vqks, _mm256_loadu_ps(w.d_q_rot[h][i] + 8)));

                        __m256 vqi0 = _mm256_loadu_ps(tp.q_rot[h][i]);
                        __m256 vqi1 = _mm256_loadu_ps(tp.q_rot[h][i] + 8);
                        float sum_dsc_qk = hsum256(_mm256_fmadd_ps(vqi1, vdqi_u1, _mm256_mul_ps(vqi0, vdqi_u0)));
                        g_la += (dotc_arr[q] * sum_dsc_qk + distb_arr[q] * sumdsc_arr[q]) * INV_SQRT_DH * tables.log_pos[i];
                        float g_dot_i  = temp_arr[q] * INV_SQRT_DH * sum_dsc_qk;
                        float g_dist_i = temp_arr[q] * (2.0f * INV_SQRT_DH * INV_SQRT_DH * sum_dsc_qk - 2.0f * sumdsc_arr[q]);

                        float dz_mc    = (gw2_arr[q] - gw0_arr[q]) * wmc_arr[q] * wsm_arr[q];
                        float d_dist_p = g_dist_i * dssig_arr[q];
                        float d_mg     = gmg_arr[q] * mgsig_arr[q];
                        float d_qd     = gaq_arr[q] * aq_arr[q] * omaq_arr[q];

                        G[Layout::rho_loop_b + l * H + h]    += dz_mc;
                        G[Layout::dot_loop_b + l * H + h]    += g_dot_i;
                        G[Layout::dist_loop_b + l * H + h]   += d_dist_p;
                        G[Layout::sparse_margin + l * H + h] += d_mg;
                        G[Layout::sparse_quad + l * H + h]   += d_qd;

                        axpy32(g_rw_h, tp.n1_out[i], dz_mc);
                        axpy32(G + Layout::dot_w + (blk * H + h) * D, tp.n1_out[i], g_dot_i);
                        axpy32(G + Layout::dist_w + (blk * H + h) * D, tp.n1_out[i], d_dist_p);
                        axpy32(g_aaw_mg, tp.n1_out[i], d_mg);
                        axpy32(g_aaw_qd, tp.n1_out[i], d_qd);

                        // Fused 5-in-1 d_n1_out[i] update
                        const __m256 vdz = _mm256_set1_ps(dz_mc), vgd = _mm256_set1_ps(g_dot_i);
                        const __m256 vdp = _mm256_set1_ps(d_dist_p), vmg = _mm256_set1_ps(d_mg), vqd = _mm256_set1_ps(d_qd);
                        const float* dw_h = dot_w + h * D;
                        const float* dsw_h = dist_w + h * D;
                        for (int k = 0; k < D; k += 8) {
                            __m256 dn = _mm256_loadu_ps(d_n1_out[i] + k);
                            dn = _mm256_fmadd_ps(_mm256_loadu_ps(rw_h + k),   vdz, dn);
                            dn = _mm256_fmadd_ps(_mm256_loadu_ps(dw_h + k),   vgd, dn);
                            dn = _mm256_fmadd_ps(_mm256_loadu_ps(dsw_h + k),  vdp, dn);
                            dn = _mm256_fmadd_ps(_mm256_loadu_ps(aaw_mg + k), vmg, dn);
                            dn = _mm256_fmadd_ps(_mm256_loadu_ps(aaw_qd + k), vqd, dn);
                            _mm256_storeu_ps(d_n1_out[i] + k, dn);
                        }
                    }
                }

                G[Layout::log_alpha + blk * H + h]   += g_la * la_sig[blk][h];
            }

            // RoPE + QK-RMSNorm + Per-Head ResFormer Value Residual backward -> d_qkv
            for (int t = 0; t < T; ++t) std::memset(w.d_qkv[t], 0, sizeof(float) * 3 * D);
            const float* qn_w = P + Layout::q_norm + blk * DH;
            const float* kn_w = P + Layout::k_norm + blk * DH;
            float* g_qn_w = G + Layout::q_norm + blk * DH;
            float* g_kn_w = G + Layout::k_norm + blk * DH;
            for (int h = 0; h < H; ++h) {
                float vr = (l == 0) ? 0.0f : fast_sigmoid(P[Layout::v_res_logit + l * H + h]);
                float om_vr = 1.0f - vr;
                __m256 vvr = _mm256_set1_ps(vr), vom_vr = _mm256_set1_ps(om_vr);
                float g_vr_h = 0.0f;
                for (int t = 0; t < T; ++t) {
                    alignas(32) float dqn[DH], dkn[DH];
                    for (int p = 0; p < DH / 2; ++p) {
                        float cs = tables.rope_cos[t][p], sn = tables.rope_sin[t][p];
                        float dq0 = w.d_q_rot[h][t][2 * p], dq1 = w.d_q_rot[h][t][2 * p + 1];
                        dqn[2 * p]     = dq0 * cs + dq1 * sn;
                        dqn[2 * p + 1] = -dq0 * sn + dq1 * cs;
                        float dk0 = w.d_k_rot[h][t][2 * p], dk1 = w.d_k_rot[h][t][2 * p + 1];
                        dkn[2 * p]     = dk0 * cs + dk1 * sn;
                        dkn[2 * p + 1] = -dk0 * sn + dk1 * cs;
                    }
                    rmsnorm_bwd16(tp.q_raw[h][t], qn_w, dqn, tp.q_inv[h][t],
                                  w.d_qkv[t] + h * DH, g_qn_w);
                    rmsnorm_bwd16(tp.k_raw[h][t], kn_w, dkn, tp.k_inv[h][t],
                                  w.d_qkv[t] + D + h * DH, g_kn_w);
                    float* dv_dst = w.d_qkv[t] + 2 * D + h * DH;
                    for (int k = 0; k < DH; k += 8) {
                        __m256 vdv = _mm256_loadu_ps(w.d_v[h][t] + k);
                        if (l == 0) {
                            _mm256_storeu_ps(dv_dst + k, _mm256_add_ps(vdv, _mm256_loadu_ps(w.d_v0[h][t] + k)));
                        } else {
                            __m256 vdiff = _mm256_sub_ps(_mm256_loadu_ps(w.tape[0].v_mat[h][t] + k), _mm256_loadu_ps(tp.v_raw[h][t] + k));
                            g_vr_h += hsum256(_mm256_mul_ps(vdv, vdiff));
                            _mm256_storeu_ps(w.d_v0[h][t] + k, _mm256_fmadd_ps(vdv, vvr, _mm256_loadu_ps(w.d_v0[h][t] + k)));
                            _mm256_storeu_ps(dv_dst + k, _mm256_mul_ps(vdv, vom_vr));
                        }
                    }
                }
                if (l > 0) G[Layout::v_res_logit + l * H + h] += g_vr_h * vr * om_vr;
            }

            // AVX2 Gated 3-tap causal conv + Register-blocked SGEMM QKV projection backward
            const float* w_qkv = P + Layout::w_qkv + blk * (3 * D * D);
            float* gw_qkv = G + Layout::w_qkv + blk * (3 * D * D);
            const float* cw0 = P + Layout::conv_w0;
            const float* cw1 = P + Layout::conv_w1;
            const float* cw2 = P + Layout::conv_w2;
            float* gcw0 = G + Layout::conv_w0;
            float* gcw1 = G + Layout::conv_w1;
            float* gcw2 = G + Layout::conv_w2;
            const float* cg_w = P + Layout::conv_gate;
            float* g_cg_w = G + Layout::conv_gate;
            float& g_cg_b = G[Layout::conv_loop_bias + l];
            const float* qm_lb = P + Layout::qkv_loop_mod + l * (3 * D);
            const float* qm_u  = P + Layout::qkv_dyn_u + blk * (QKV_R * D);
            const float* qm_v  = P + Layout::qkv_dyn_v + blk * (QKV_R * 3 * D);
            float* g_qm_lb = G + Layout::qkv_loop_mod + l * (3 * D);
            float* g_qm_u  = G + Layout::qkv_dyn_u + blk * (QKV_R * D);
            float* g_qm_v  = G + Layout::qkv_dyn_v + blk * (QKV_R * 3 * D);
            const __m256 v_two = _mm256_set1_ps(2.0f);

            for (int t = 0; t < T; ++t) std::memset(w.d_qkv_raw[t], 0, sizeof(float) * 3 * D);
            for (int t = 0; t < T; ++t) {
                float cg = tp.c_gate[t];
                float om_cg = 1.0f - cg;
                __m256 vcg = _mm256_set1_ps(cg), vom = _mm256_set1_ps(om_cg);
                __m256 vmc0 = _mm256_set1_ps(tp.qkv_mc[t][0]);
                __m256 vmc1 = _mm256_set1_ps(tp.qkv_mc[t][1]);
                __m256 vdcg = v_zero;
                __m256 vdmc0 = v_zero, vdmc1 = v_zero;
                for (int r = 0; r < 3 * D; r += 8) {
                    __m256 vdq_out = _mm256_loadu_ps(w.d_qkv[t] + r);
                    __m256 vraw0 = _mm256_loadu_ps(tp.qkv_raw[t] + r);
                    __m256 vqcv  = _mm256_loadu_ps(tp.qkv_c[t] + r);
                    __m256 vpre  = _mm256_fmadd_ps(vcg, vqcv, _mm256_mul_ps(vom, vraw0));

                    __m256 vqv0 = _mm256_loadu_ps(qm_v + 0 * (3 * D) + r);
                    __m256 vqv1 = _mm256_loadu_ps(qm_v + 1 * (3 * D) + r);
                    __m256 vrm  = _mm256_fmadd_ps(vmc0, vqv0, _mm256_fmadd_ps(vmc1, vqv1, _mm256_loadu_ps(qm_lb + r)));
                    __m256 vsig = fast_sigmoid8(vrm);
                    __m256 vmod = _mm256_mul_ps(v_two, vsig);
                    __m256 vdq  = _mm256_mul_ps(vdq_out, vmod);

                    __m256 vdm  = _mm256_mul_ps(vdq_out, vpre);
                    __m256 vdrm = _mm256_mul_ps(vdm, _mm256_mul_ps(vmod, _mm256_sub_ps(v_one, vsig)));
                    _mm256_storeu_ps(g_qm_lb + r, _mm256_add_ps(_mm256_loadu_ps(g_qm_lb + r), vdrm));
                    _mm256_storeu_ps(g_qm_v + 0 * (3 * D) + r, _mm256_fmadd_ps(vdrm, vmc0, _mm256_loadu_ps(g_qm_v + 0 * (3 * D) + r)));
                    _mm256_storeu_ps(g_qm_v + 1 * (3 * D) + r, _mm256_fmadd_ps(vdrm, vmc1, _mm256_loadu_ps(g_qm_v + 1 * (3 * D) + r)));
                    vdmc0 = _mm256_fmadd_ps(vdrm, vqv0, vdmc0);
                    vdmc1 = _mm256_fmadd_ps(vdrm, vqv1, vdmc1);

                    vdcg = _mm256_fmadd_ps(vdq, _mm256_sub_ps(vqcv, vraw0), vdcg);
                    __m256 vdc = _mm256_mul_ps(vdq, vcg);
                    _mm256_storeu_ps(gcw2 + r, _mm256_fmadd_ps(vdc, vraw0, _mm256_loadu_ps(gcw2 + r)));
                    _mm256_storeu_ps(w.d_qkv_raw[t] + r,
                        _mm256_fmadd_ps(vdc, _mm256_loadu_ps(cw2 + r),
                            _mm256_fmadd_ps(vdq, vom, _mm256_loadu_ps(w.d_qkv_raw[t] + r))));
                    if (t >= 1) {
                        _mm256_storeu_ps(gcw1 + r, _mm256_fmadd_ps(vdc, _mm256_loadu_ps(tp.qkv_raw[t - 1] + r), _mm256_loadu_ps(gcw1 + r)));
                        _mm256_storeu_ps(w.d_qkv_raw[t - 1] + r, _mm256_fmadd_ps(vdc, _mm256_loadu_ps(cw1 + r), _mm256_loadu_ps(w.d_qkv_raw[t - 1] + r)));
                    }
                    if (t >= 2) {
                        _mm256_storeu_ps(gcw0 + r, _mm256_fmadd_ps(vdc, _mm256_loadu_ps(tp.qkv_raw[t - 2] + r), _mm256_loadu_ps(gcw0 + r)));
                        _mm256_storeu_ps(w.d_qkv_raw[t - 2] + r, _mm256_fmadd_ps(vdc, _mm256_loadu_ps(cw0 + r), _mm256_loadu_ps(w.d_qkv_raw[t - 2] + r)));
                    }
                }
                float d_cg_l = hsum256(vdcg) * cg * om_cg;
                g_cg_b += d_cg_l;
                axpy32(g_cg_w, tp.n1_out[t], d_cg_l);
                axpy32(d_n1_out[t], cg_w, d_cg_l);
                float dmc0 = hsum256(vdmc0);
                float dmc1 = hsum256(vdmc1);
                axpy32(g_qm_u + 0 * D, tp.n1_out[t], dmc0);
                axpy32(d_n1_out[t], qm_u + 0 * D, dmc0);
                axpy32(g_qm_u + 1 * D, tp.n1_out[t], dmc1);
                axpy32(d_n1_out[t], qm_u + 1 * D, dmc1);
            }

            // Batched QKV backward: 2-token SGEMM for d_n1_out + 2-row outer SGEMM for gw_qkv!
            gemm_nn_d32_2t<true>(&w.d_qkv_raw[0][0], 3 * D, w_qkv, &d_n1_out[0][0], D, T, 3 * D);
            gemm_tn_d32_acc(gw_qkv, &w.d_qkv_raw[0][0], 3 * D, &tp.n1_out[0][0], D, T, 3 * D);

            float ig = P[Layout::in_gate + l];
            float p_pre = fast_sigmoid(P[Layout::mhc_pre + l]);
            __m256 vig = _mm256_set1_ps(ig);
            __m256 vp0 = _mm256_set1_ps(p_pre), vp1 = _mm256_set1_ps(1.0f - p_pre);
            float dig_loop = 0.0f;
            float dmhc_pre = 0.0f;
            for (int t = 0; t < T; ++t) {
                // Per-loop FiLM RMSNorm1 + mHC pre-map + input re-injection backward
                // Note: blk_delta = h_blk - h_in -> subtract d_delta (stored in w.dh_hist[l][t]) from d_h_mid!
                alignas(32) float d_h_in[D];
                for (int i = 0; i < D; i += 8) {
                    _mm256_storeu_ps(d_h_in + i,
                        _mm256_sub_ps(_mm256_loadu_ps(w.d_h_mid[t] + i), _mm256_loadu_ps(w.dh_hist[l][t] + i)));
                }
                if (l > 0) {
                    const float* fb_v = P + Layout::na_fb_v;
                    float* g_fb_v = G + Layout::na_fb_v;
                    const float* fb_prev = w.tape[l - 1].fb_c[t];
                    const float* fb_br_v = P + Layout::na_fb_br_v;
                    float* g_fb_br_v = G + Layout::na_fb_br_v;
                    const float* fb_br_prev = w.tape[l - 1].fb_br_c[t];
                    for (int r = 0; r < NA_R; ++r) {
                        axpy32(g_fb_v + r * D, d_n1_out[t], fb_prev[r]);
                        w.d_fb_c_next[t][r] = dot32(d_n1_out[t], fb_v + r * D);
                        axpy32(g_fb_br_v + r * D, d_n1_out[t], fb_br_prev[r]);
                        w.d_fb_br_next[t][r] = dot32(d_n1_out[t], fb_br_v + r * D);
                    }
                }
                rmsnorm_bwd32(tp.h_in[t], P + Layout::norm1 + l * D, d_n1_out[t], tp.n1_inv[t],
                              d_h_in, G + Layout::norm1 + l * D);
                dig_loop += dot32(d_h_in, w.x0[t]);
                for (int i = 0; i < D; ++i) dmhc_pre += d_h_in[i] * (tp.s0_in[t][i] - tp.s1_in[t][i]);
                for (int i = 0; i < D; i += 8) {
                    __m256 vdhi = _mm256_loadu_ps(d_h_in + i);
                    _mm256_storeu_ps(w.d_s0[t] + i, _mm256_fmadd_ps(vp0, vdhi, _mm256_loadu_ps(w.d_s0[t] + i)));
                    _mm256_storeu_ps(w.d_s1[t] + i, _mm256_fmadd_ps(vp1, vdhi, _mm256_loadu_ps(w.d_s1[t] + i)));
                    _mm256_storeu_ps(w.dx0[t]  + i, _mm256_fmadd_ps(vdhi, vig, _mm256_loadu_ps(w.dx0[t] + i)));
                }
            }
            G[Layout::in_gate + l] += dig_loop;
            G[Layout::mhc_pre + l] += dmhc_pre * p_pre * (1.0f - p_pre);
        }

        // 3. Input embedding backward (s0 starts at x0, h_cur for halting starts at x0)
        for (int t = 0; t < T; ++t) {
            int id = x_ids[t];
            float* dst = g_tok_emb + id * D;
            for (int i = 0; i < D; ++i) dst[i] += w.dx0[t][i] + w.d_s0[t][i] + w.d_h_cur[t][i];
        }

        return ce_sum;
    }

    // OrthoGrok v3: Per-Neuron Local Cosine-Gated Grokfast + Every-step 4-step NS on split Q/K/V/Proj/W1/W2
    // + NorMuon per-row adaptivity + Cautious Weight Decay (CWD)
    void orthogrok_step(const float* G, float lr_muon, float lr_adam, float wd_circuit, float wd_emb) {
        opt_step++;
        constexpr float grok_b = 0.94f;
        constexpr float mu = 0.9f, b1 = 0.9f, b2 = 0.99f, b2_nm = 0.95f, eps = 1e-8f;
        const float bc1 = 1.0f - std::pow(b1, static_cast<float>(opt_step));
        const float bc2_sqrt = std::sqrt(1.0f - std::pow(b2, static_cast<float>(opt_step)));
        const float bc2_nm = 1.0f - std::pow(b2_nm, static_cast<float>(opt_step));

        // Global grad norm clipping at 1.0 (AVX2)
        __m256 vgn = _mm256_setzero_ps();
        int gi = 0;
        for (; gi + 8 <= N_PARAMS; gi += 8) {
            __m256 vg = _mm256_loadu_ps(G + gi);
            vgn = _mm256_fmadd_ps(vg, vg, vgn);
        }
        float gnorm2 = hsum256(vgn);
        for (; gi < N_PARAMS; ++gi) gnorm2 += G[gi] * G[gi];
        float clip = gnorm2 > 1.0f ? (1.0f / std::sqrt(gnorm2)) : 1.0f;

        // Flatten all 24 NorMuon slices (w_qkv:6, w_proj:2, w1:8, w2:8) and run in parallel across threads!
        struct SliceDesc { int base; int rows; int cols; float grok_a_max; };
        SliceDesc slices[N_ATTN * 4 + 2 * E];
        int n_sl = 0;
        for (int b = 0; b < N_ATTN; ++b) {
            for (int s = 0; s < 3; ++s) slices[n_sl++] = {Layout::w_qkv + (b * 3 + s) * D * D, D, D, 1.25f};
            slices[n_sl++]                             = {Layout::w_proj + b * D * D,          D, D, 1.25f};
        }
        for (int s = 0; s < E; ++s) slices[n_sl++] = {Layout::w1     + s * D_EXP * D, D_EXP, D, 1.25f};
        for (int s = 0; s < E; ++s) slices[n_sl++] = {Layout::w2     + s * D_EXP * D, D_EXP, D, 1.25f};

        struct AdamChunk { int base; int len; float wd; float grok_a_max; };
        AdamChunk achunks[160];
        int n_ac = 0;
        auto add_adam = [&](int off, int n_chunks, int chunk_sz, float wd, float grok_a_max) {
            for (int ch = 0; ch < n_chunks; ++ch) {
                achunks[n_ac++] = {off + ch * chunk_sz, chunk_sz, wd, grok_a_max};
            }
        };
        add_adam(Layout::tok_emb, V, D, wd_emb, 0.50f);
        add_adam(Layout::norm1, 2 * L + 1, D, 0.0f, 1.0f);
        add_adam(Layout::conv_w0, 1, Layout::q_norm - Layout::conv_w0, 0.0f, 1.0f);
        add_adam(Layout::q_norm, 1, Layout::rel_bias - Layout::q_norm, 0.0f, 1.0f);
        add_adam(Layout::rel_bias, N_ATTN * H, MAX_T, 0.0f, 0.75f);
        add_adam(Layout::rho_loop_b, 1, Layout::w1 - Layout::rho_loop_b, 0.0f, 1.0f);
        add_adam(Layout::sh_tau, 4, M, 0.0f, 1.0f);
        add_adam(Layout::act_router, 1, Layout::loop_emb - Layout::act_router, 0.0f, 1.0f);
        add_adam(Layout::loop_emb, L, D, 0.0f, 1.0f);
        add_adam(Layout::exp_route_w, 1, Layout::mhc_mix - Layout::exp_route_w, 0.0f, 1.0f);
        add_adam(Layout::mhc_mix, 1, Layout::mtp1_v - Layout::mhc_mix, 0.0f, 1.0f);
        add_adam(Layout::mtp1_v, 1, Layout::TOTAL - Layout::mtp1_v, 0.0f, 0.75f);

        constexpr float rms_match = 0.45f;
        const float inv_bc1 = 1.0f / bc1;
        const float inv_bc2_sqrt = 1.0f / bc2_sqrt;
        const float ema_d = std::min(0.995f, 1.0f - 1.0f / static_cast<float>(opt_step + 10));
        const float om_d = 1.0f - ema_d;

        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp for schedule(static) nowait
            for (int si = 0; si < n_sl; ++si) {
                const int base = slices[si].base;
                const int rows = slices[si].rows;
                const int cols = slices[si].cols;
                const float grok_a_max = slices[si].grok_a_max;
                alignas(32) float g_nes[32 * 32];
                alignas(32) float upd[32 * 32];

                for (int r = 0; r < rows; ++r) {
                    int row_off = base + r * cols;
                    float dot_ge = 0.0f, ng2 = 0.0f, ne2 = 0.0f;
                    for (int c = 0; c < cols; ++c) {
                        int idx = row_off + c;
                        float g = G[idx] * clip;
                        float e_prev = grok_ema[idx];
                        dot_ge += g * e_prev;
                        ng2 += g * g;
                        ne2 += e_prev * e_prev;
                    }
                    float cos_sim = dot_ge / (std::sqrt(ng2 * ne2) + 1e-8f);
                    float local_a = (cos_sim > 0.0f) ? (grok_a_max * cos_sim) : 0.0f;
                    for (int c = 0; c < cols; ++c) {
                        int idx = row_off + c;
                        float g = G[idx] * clip;
                        grok_ema[idx] = grok_b * grok_ema[idx] + (1.0f - grok_b) * g;
                        float gf = g + local_a * grok_ema[idx];
                        opt_m[idx] = mu * opt_m[idx] + gf;
                        g_nes[r * cols + c] = gf + mu * opt_m[idx];
                    }
                }
                newton_schulz_2d(upd, g_nes, rows, cols, 4);

                float inv_cols = 1.0f / static_cast<float>(cols);
                for (int r = 0; r < rows; ++r) {
                    float row_ms = 0.0f;
                    const float* ur = upd + r * cols;
                    for (int c = 0; c < cols; ++c) row_ms += ur[c] * ur[c];
                    row_ms *= inv_cols;

                    float vr = b2_nm * opt_v[base + r] + (1.0f - b2_nm) * row_ms;
                    opt_v[base + r] = vr;
                    float row_scale = rms_match / (std::sqrt(vr / bc2_nm) + 1e-7f);

                    int row_off = base + r * cols;
                    for (int c = 0; c < cols; ++c) {
                        int idx = row_off + c;
                        float u = ur[c] * row_scale;
                        float p = params[idx];
                        float wd_term = (u * p > 0.0f) ? (wd_circuit * p) : 0.0f;
                        params[idx] = p - lr_muon * (u + wd_term);
                    }
                }
            }

            // Parallel AVX2 per-chunk local cosine-gated Grokfast AdamW
            const __m256 vclip = _mm256_set1_ps(clip);
            const __m256 vgb   = _mm256_set1_ps(grok_b);
            const __m256 vomgb = _mm256_set1_ps(1.0f - grok_b);
            const __m256 vb1   = _mm256_set1_ps(b1);
            const __m256 vomb1 = _mm256_set1_ps(1.0f - b1);
            const __m256 vb2   = _mm256_set1_ps(b2);
            const __m256 vomb2 = _mm256_set1_ps(1.0f - b2);
            const __m256 vib1  = _mm256_set1_ps(inv_bc1);
            const __m256 vib2s = _mm256_set1_ps(inv_bc2_sqrt);
            const __m256 veps  = _mm256_set1_ps(eps);
            const __m256 vlra  = _mm256_set1_ps(lr_adam);
            const __m256 vzero = _mm256_setzero_ps();

            #pragma omp for schedule(dynamic, 2)
            for (int ci = 0; ci < n_ac; ++ci) {
                const int base = achunks[ci].base;
                const int len  = achunks[ci].len;
                const float wd = achunks[ci].wd;
                const float grok_a_max = achunks[ci].grok_a_max;
                const float* gp = G + base;
                float* ge = grok_ema.data() + base;
                float* om = opt_m.data() + base;
                float* ov = opt_v.data() + base;
                float* pp = params.data() + base;

                __m256 vdot = vzero, vng2 = vzero, vne2 = vzero;
                int i = 0;
                for (; i + 8 <= len; i += 8) {
                    __m256 vg = _mm256_mul_ps(_mm256_loadu_ps(gp + i), vclip);
                    __m256 ve = _mm256_loadu_ps(ge + i);
                    vdot = _mm256_fmadd_ps(vg, ve, vdot);
                    vng2 = _mm256_fmadd_ps(vg, vg, vng2);
                    vne2 = _mm256_fmadd_ps(ve, ve, vne2);
                }
                float dot_ge = hsum256(vdot), ng2 = hsum256(vng2), ne2 = hsum256(vne2);
                for (; i < len; ++i) {
                    float g = gp[i] * clip, e_prev = ge[i];
                    dot_ge += g * e_prev; ng2 += g * g; ne2 += e_prev * e_prev;
                }
                float cos_sim = dot_ge / (std::sqrt(ng2 * ne2) + 1e-8f);
                float local_a = (cos_sim > 0.0f) ? (grok_a_max * cos_sim) : 0.0f;
                __m256 vla = _mm256_set1_ps(local_a);
                __m256 vwd = _mm256_set1_ps(wd);

                i = 0;
                for (; i + 8 <= len; i += 8) {
                    __m256 vg  = _mm256_mul_ps(_mm256_loadu_ps(gp + i), vclip);
                    __m256 ve  = _mm256_fmadd_ps(vgb, _mm256_loadu_ps(ge + i), _mm256_mul_ps(vomgb, vg));
                    _mm256_storeu_ps(ge + i, ve);
                    __m256 vgf = _mm256_fmadd_ps(vla, ve, vg);
                    __m256 vm  = _mm256_fmadd_ps(vb1, _mm256_loadu_ps(om + i), _mm256_mul_ps(vomb1, vgf));
                    __m256 vv  = _mm256_fmadd_ps(vb2, _mm256_loadu_ps(ov + i), _mm256_mul_ps(vomb2, _mm256_mul_ps(vgf, vgf)));
                    _mm256_storeu_ps(om + i, vm);
                    _mm256_storeu_ps(ov + i, vv);
                    __m256 vu  = _mm256_div_ps(_mm256_mul_ps(vm, vib1), _mm256_fmadd_ps(_mm256_sqrt_ps(vv), vib2s, veps));
                    __m256 vp  = _mm256_loadu_ps(pp + i);
                    if (wd > 0.0f) {
                        __m256 m_wd = _mm256_cmp_ps(_mm256_mul_ps(vu, vp), vzero, _CMP_GT_OQ);
                        vu = _mm256_add_ps(vu, _mm256_and_ps(_mm256_mul_ps(vwd, vp), m_wd));
                    }
                    _mm256_storeu_ps(pp + i, _mm256_fnmadd_ps(vlra, vu, vp));
                }
                for (; i < len; ++i) {
                    float g = gp[i] * clip;
                    ge[i] = grok_b * ge[i] + (1.0f - grok_b) * g;
                    float gf = g + local_a * ge[i];
                    om[i] = b1 * om[i] + (1.0f - b1) * gf;
                    ov[i] = b2 * ov[i] + (1.0f - b2) * gf * gf;
                    float u = (om[i] * inv_bc1) / (std::sqrt(ov[i]) * inv_bc2_sqrt + eps);
                    float p = pp[i];
                    float wd_term = (wd > 0.0f && u * p > 0.0f) ? (wd * p) : 0.0f;
                    pp[i] = p - lr_adam * (u + wd_term);
                }
            }

            #pragma omp single
            {
                // Tiny unconditional decay on 2*sigmoid gate logits to prevent permanent boundary saturation (0.00 / 2.00)
                const float gate_keep = 1.0f - lr_adam * 0.01f;
                for (int i = Layout::qkv_loop_mod; i < Layout::q_norm; ++i) params[i] *= gate_keep;
                for (int i = Layout::proj_loop_mod; i < Layout::v_res_logit; ++i) params[i] *= gate_keep;
                // Allow Tri-Role logits to commit sharply (no decay toward uniform soup; gentle [-4,4] safety clamp)
                for (int i = Layout::na_router; i < Layout::na_u; ++i) params[i] = std::clamp(params[i], -4.0f, 4.0f);
                for (int m = 0; m < M; ++m) params[Layout::na_gamma + m] = std::clamp(params[Layout::na_gamma + m], -2.0f, 2.0f);

                // Block-specialized positional bounds: Block 0 (l=0,2,4) = free local/prev-tok [-2.5, +4.0], Block 1 (l=1,3,5) = global induction/copy [-0.5, +1.0]!
                for (int b = 0; b < N_ATTN; ++b) {
                    float lo = (b == 0) ? -2.5f : -0.5f;
                    float hi = (b == 0) ?  4.0f :  1.0f;
                    for (int h = 0; h < H; ++h) {
                        float* rbh = params.data() + Layout::rel_bias + (b * H + h) * MAX_T;
                        for (int d = 0; d < MAX_T; ++d) rbh[d] = std::clamp(rbh[d], lo, hi);
                    }
                }
                // Protect high-frequency RoPE channels in Q/K RMSNorm across both attention blocks
                for (int d = 0; d < N_ATTN * DH; ++d) {
                    params[Layout::q_norm + d] = std::clamp(params[Layout::q_norm + d], 0.65f, 2.0f);
                    params[Layout::k_norm + d] = std::clamp(params[Layout::k_norm + d], 0.65f, 2.0f);
                }
                // Keep 2-kernel attention balanced (MaxCenteredSparse logit + tight sparse_margin) & ResFormer copy highway alive!
                for (int i = 0; i < L * H; ++i) {
                    params[Layout::rho_loop_b + i]    = std::clamp(params[Layout::rho_loop_b + i], -2.0f, 2.5f);
                    params[Layout::sparse_margin + i] = std::clamp(params[Layout::sparse_margin + i], -2.0f, 2.0f);
                    params[Layout::v_res_logit + i]   = std::clamp(params[Layout::v_res_logit + i], -4.0f, 4.0f);
                }
                // Floor final-loop Head 0 ResFormer V0 skip (>= 0.15) so copy highway never collapses to 0.00
                params[Layout::v_res_logit + (L - 1) * H + 0] = std::max(params[Layout::v_res_logit + (L - 1) * H + 0], -1.7f);

                // Keep per-neuron SparseHarmonic & routing biases in healthy numerical range
                for (int m = 0; m < M; ++m) {
                    float t_val = params[Layout::sh_tau + m];
                    if (t_val > 0.0f) t_val -= lr_adam * 0.05f * t_val;
                    params[Layout::sh_tau + m]   = std::clamp(t_val, -1.0f, 0.75f);
                    params[Layout::sh_gamma + m] = std::clamp(params[Layout::sh_gamma + m], -3.0f, 3.0f);
                    params[Layout::sh_omega + m] = std::clamp(params[Layout::sh_omega + m],  0.1f, 5.0f);
                    params[Layout::sh_kappa + m] = std::clamp(params[Layout::sh_kappa + m], -2.0f, 2.5f);
                }
                for (int i = 0; i < L * P_ACT; ++i) {
                    params[Layout::act_bias + i] = std::clamp(params[Layout::act_bias + i], -3.0f, 3.0f);
                }
                for (int l = 0; l < L; ++l) {
                    params[Layout::halt_bias + l]    = std::min(params[Layout::halt_bias + l], -1.2f);
                    params[Layout::mhc_mix + l]      = std::clamp(params[Layout::mhc_mix + l], -2.2f, 2.2f);
                    params[Layout::harv_s0_gate + l] = std::clamp(params[Layout::harv_s0_gate + l], -4.0f, 4.0f);
                }
            }

            // Parallel AVX2 EMA shadow weights update
            __m256 vd = _mm256_set1_ps(ema_d), vom = _mm256_set1_ps(om_d);
            #pragma omp for schedule(static)
            for (int i = 0; i < N_PARAMS; i += 8) {
                if (i + 8 <= N_PARAMS) {
                    _mm256_storeu_ps(ema_params.data() + i,
                        _mm256_fmadd_ps(vd, _mm256_loadu_ps(ema_params.data() + i),
                                        _mm256_mul_ps(vom, _mm256_loadu_ps(params.data() + i))));
                } else {
                    for (int k = i; k < N_PARAMS; ++k) ema_params[k] = ema_d * ema_params[k] + om_d * params[k];
                }
            }
        }
    }

    void train_step(const int32_t* bx, const int32_t* by, const uint8_t* bm,
                    int B, int T, float lr_muon, float lr_adam, float wd_circuit, float wd_emb,
                    float* out_stats) {
        float inv_B = 1.0f / static_cast<float>(B);

        // Greedy LPT (Longest-Processing-Time) bin-packing by O(T^2)+O(T) cost across n_threads!
        int order[64];
        int t_effs[64];
        int n_ord = std::min(B, 64);
        for (int b = 0; b < n_ord; ++b) {
            const int32_t* x_row = bx + b * T;
            int te = T;
            while (te > 1 && x_row[te - 1] == 0) --te;
            t_effs[b] = te;
            order[b] = b;
        }
        std::sort(order, order + n_ord, [&](int a, int b) { return t_effs[a] > t_effs[b]; });
        const int nt = std::min(n_threads, 32);
        int t_bins[32][64];
        int t_cnt[32]{};
        int64_t t_load[32]{};
        for (int idx = 0; idx < n_ord; ++idx) {
            int b = order[idx];
            int best_th = 0;
            for (int th = 1; th < nt; ++th) {
                if (t_load[th] < t_load[best_th]) best_th = th;
            }
            t_bins[best_th][t_cnt[best_th]++] = b;
            int64_t te = t_effs[b];
            t_load[best_th] += te * (te + 180);
        }

        pack_weights(params.data());
        float ce_total = 0.0f, af_total = 0.0f, depth_total = 0.0f;
        float* G0 = t_grads[0].data();

        #pragma omp parallel num_threads(n_threads) reduction(+:ce_total, af_total, depth_total)
        {
            int tid = omp_get_thread_num();
            SampleWorkspace& w = ws[tid];
            float* G = t_grads[tid].data();
            std::memset(G, 0, sizeof(float) * N_PARAMS);
            std::memset(w.exp_cnt, 0, sizeof(w.exp_cnt));

            if (tid < nt) {
                for (int k = 0; k < t_cnt[tid]; ++k) {
                    int b = t_bins[tid][k];
                    const int32_t* x_row = bx + b * T;
                    const int32_t* y_row = by + b * T;
                    const uint8_t* m_row = bm + b * T;
                    int T_eff = t_effs[b];
                    int sample_mask = 0;
                    for (int t = 0; t < T_eff; ++t) sample_mask += m_row[t];
                    float inv_sm = inv_B / static_cast<float>(std::max(1, sample_mask));
                    float l1 = 0.0f, af = 0.0f, dp = 0.0f;
                    forward_sample(x_row, T_eff, w, l1, af, dp, nullptr, m_row);
                    float ce_b = backward_sample(x_row, y_row, m_row, T_eff, inv_sm, inv_B, w, G);
                    ce_total += ce_b / static_cast<float>(std::max(1, sample_mask));
                    af_total += af;
                    depth_total += dp;
                }
            }
            if (B > n_ord) {
                #pragma omp for schedule(static, 1)
                for (int b = n_ord; b < B; ++b) {
                    const int32_t* x_row = bx + b * T;
                    const int32_t* y_row = by + b * T;
                    const uint8_t* m_row = bm + b * T;
                    int T_eff = T;
                    while (T_eff > 1 && x_row[T_eff - 1] == 0) --T_eff;
                    int sample_mask = 0;
                    for (int t = 0; t < T_eff; ++t) sample_mask += m_row[t];
                    float inv_sm = inv_B / static_cast<float>(std::max(1, sample_mask));
                    float l1 = 0.0f, af = 0.0f, dp = 0.0f;
                    forward_sample(x_row, T_eff, w, l1, af, dp, nullptr, m_row);
                    float ce_b = backward_sample(x_row, y_row, m_row, T_eff, inv_sm, inv_B, w, G);
                    ce_total += ce_b / static_cast<float>(std::max(1, sample_mask));
                    af_total += af;
                    depth_total += dp;
                }
            }
            #pragma omp barrier

            // Parallel AVX2 thread-gradient reduction into t_grads[0]
            #pragma omp for schedule(static)
            for (int i = 0; i < N_PARAMS; i += 8) {
                if (i + 8 <= N_PARAMS) {
                    __m256 acc = _mm256_loadu_ps(G0 + i);
                    for (int th = 1; th < n_threads; ++th) {
                        acc = _mm256_add_ps(acc, _mm256_loadu_ps(t_grads[th].data() + i));
                    }
                    _mm256_storeu_ps(G0 + i, acc);
                } else {
                    for (int k = i; k < N_PARAMS; ++k) {
                        for (int th = 1; th < n_threads; ++th) G0[k] += t_grads[th][k];
                    }
                }
            }
        }

        float af_mean = af_total * inv_B;
        if (af_mean > target_active_frac) lambda_l1 = std::min(lambda_l1 * 1.005f, 0.15f);
        else                              lambda_l1 = std::max(lambda_l1 * 0.995f, 1e-4f);

        orthogrok_step(G0, lr_muon, lr_adam, wd_circuit, wd_emb);

        // DeepSeek-V3 auxiliary-loss-free load-balancing bias update for the 23 routed experts (E0 is shared!)
        if (lr_adam > 0.0f) {
            for (int l = 0; l < L; ++l) {
                route_bal[l][0] = 0.0f;
                uint64_t tot_e = 0;
                uint32_t cnt_e[E]{};
                for (int th = 0; th < n_threads; ++th) {
                    for (int e = 1; e < E; ++e) { cnt_e[e] += ws[th].exp_cnt[l][e]; tot_e += ws[th].exp_cnt[l][e]; }
                }
                if (tot_e > 0) {
                    float avg = static_cast<float>(tot_e) / static_cast<float>(E - 1);
                    for (int e = 1; e < E; ++e) {
                        float diff = static_cast<float>(cnt_e[e]) - avg;
                        route_bal[l][e] = std::clamp(route_bal[l][e] - (diff > 0.0f ? 0.002f : -0.002f), -1.5f, 1.5f);
                    }
                }
            }
        }
        float rho_m = 0.0f;
        for (int i = 0; i < L * H; ++i) rho_m += (1.0f - fast_sigmoid(params[Layout::rho_loop_b + i]));
        out_stats[0] = ce_total * inv_B;
        out_stats[1] = af_mean * static_cast<float>(E);
        out_stats[2] = depth_total * inv_B;
        out_stats[3] = rho_m / static_cast<float>(L * H);
    }

    void eval_diag(const int32_t* bx, const int32_t* by, const uint8_t* bm,
                   int B, int T, bool collect_diag, bool use_ema, DiagResult* out) {
        std::memset(out, 0, sizeof(DiagResult));
        const float* P_eval = use_ema ? ema_params.data() : params.data();
        pack_weights(P_eval);
        float ok_c = 0, tot_c = 0, ok_e = 0, tot_e = 0;
        float k_sum = 0, z_sum = 0, d_sum = 0, ent_sum = 0, az_sum = 0, rho_sum = 0, vg_sum = 0, cg_sum = 0, shd_sum = 0;
        double le[L][P_ACT] = {}, le_sq[L][P_ACT] = {};
        double lr[L] = {};
        double lkw[L][3] = {}, lkw_sq[L][3] = {};
        double lent[L] = {}, lent_sq[L] = {};
        float eu[E] = {};

        #pragma omp parallel num_threads(n_threads)
        {
            int tid = omp_get_thread_num();
            SampleWorkspace& w = ws[tid];

            float l_okc = 0, l_totc = 0, l_oke = 0, l_tote = 0;
            float l_k = 0, l_z = 0, l_d = 0, l_ent = 0, l_az = 0, l_rho = 0, l_vg = 0, l_cg = 0, l_shd = 0;
            double l_le[L][P_ACT] = {}, l_le_sq[L][P_ACT] = {};
            double l_lr[L] = {};
            double l_lkw[L][3] = {}, l_lkw_sq[L][3] = {};
            double l_lent[L] = {}, l_lent_sq[L] = {};
            float l_eu[E] = {};

            #pragma omp for schedule(static)
            for (int b = 0; b < B; ++b) {
                const int32_t* xr = bx + b * T;
                const int32_t* yr = by + b * T;
                const uint8_t* mr = bm + b * T;
                int T_eff = T;
                while (T_eff > 1 && xr[T_eff - 1] == 0) --T_eff;
                float l1, af, dp;
                forward_sample(xr, T_eff, w, l1, af, dp, P_eval, mr);

                bool all_ok = true;
                for (int t = 0; t < T_eff; ++t) {
                    if (!mr[t]) continue;
                    int pred = 0;
                    float best = w.logits[t][0];
                    for (int v = 1; v < V; ++v) {
                        if (w.logits[t][v] > best) { best = w.logits[t][v]; pred = v; }
                    }
                    l_totc += 1.0f;
                    if (pred == yr[t]) l_okc += 1.0f;
                    else all_ok = false;

                    if (collect_diag) {
                        float td = 0.0f;
                        for (int l = 0; l < L; ++l) td += static_cast<float>(l + 1) * w.tape[l].w_exit[t];
                        l_d += td;

                        for (int l = 0; l < L; ++l) {
                            const LoopTape& tp = w.tape[l];
                            int k_cnt = K_TOP;
                            for (int s_i = 0; s_i < K_TOP; ++s_i) l_eu[tp.top_idx[t][s_i]] += 1.0f;
                            l_k += static_cast<float>(k_cnt);

                            // 5-Primitive Per-Neuron Activation energy share over K_ACT=48 active neurons
                            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f, e4 = 0.0f;
                            int dead = 0;
                            float ag0 = tp.act_g[t][0], ag1 = tp.act_g[t][1], ag2 = tp.act_g[t][2];
                            float ag3 = tp.act_g[t][3], ag4 = tp.act_g[t][4];
                            float ac0 = tp.act_c[t][0], ac1 = tp.act_c[t][1];
                            const float* p_av  = P_eval + Layout::act_v;
                            const float* p_anb = P_eval + Layout::act_nb;
                            const float* p_nab = P_eval + Layout::na_ab;
                            const float* p_tau = P_eval + Layout::sh_tau;
                            const float* p_gam = P_eval + Layout::sh_gamma;
                            const float* p_omg = P_eval + Layout::sh_omega;
                            const float* p_kap = P_eval + Layout::sh_kappa;
                            for (int s_i = 0; s_i < K_TOP; ++s_i) {
                                int base = tp.top_idx[t][s_i] * D_EXP;
                                int off  = s_i * D_EXP;
                                for (int k = 0; k < D_EXP; ++k) {
                                    int m = base + k, a = off + k;
                                    float w0  = f16_to_f32(tp.act_w[0][t][a]);
                                    float w1a = f16_to_f32(tp.act_w[1][t][a]);
                                    float w2a = f16_to_f32(tp.act_w[2][t][a]);
                                    float w3a = f16_to_f32(tp.act_w[3][t][a]);
                                    float w4a = f16_to_f32(tp.act_w[4][t][a]);
                                    float zp = f16_to_f32(tp.z_pre[t][a]);
                                    float r = zp - p_tau[m];
                                    if (r <= 0.0f) { r = 0.0f; dead++; }
                                    float rc = r < 4.0f ? r : 4.0f;
                                    float p0 = r * (1.0f + p_gam[m] * std::sin(p_omg[m] * zp) + fast_softplus(p_kap[m]) * rc);
                                    float p1 = zp * f16_to_f32(tp.sig_z[t][a]);
                                    int pair_a = a ^ 1;
                                    float p2 = zp * (f16_to_f32(tp.z_pre[t][pair_a]) * f16_to_f32(tp.sig_z[t][pair_a]));
                                    float p3 = 2.0f * fast_sigmoid(2.0f * zp) - 1.0f;
                                    float p4 = fast_exp(-0.5f * zp * zp);
                                    float c0 = w0 * p0, c1 = w1a * p1, c2 = w2a * p2, c3 = w3a * p3, c4 = w4a * p4;
                                    e0 += c0 * c0; e1 += c1 * c1; e2 += c2 * c2; e3 += c3 * c3; e4 += c4 * c4;
                                }
                            }
                            float r0 = std::sqrt(e0 / K_ACT), r1 = std::sqrt(e1 / K_ACT), r2 = std::sqrt(e2 / K_ACT);
                            float r3 = std::sqrt(e3 / K_ACT), r4 = std::sqrt(e4 / K_ACT);
                            float rs = r0 + r1 + r2 + r3 + r4 + 1e-8f;
                            double s0 = static_cast<double>(r0 / rs), s1 = static_cast<double>(r1 / rs);
                            double s2 = static_cast<double>(r2 / rs), s3 = static_cast<double>(r3 / rs);
                            double s4 = static_cast<double>(r4 / rs);
                            l_le[l][0] += s0; l_le_sq[l][0] += s0 * s0;
                            l_le[l][1] += s1; l_le_sq[l][1] += s1 * s1;
                            l_le[l][2] += s2; l_le_sq[l][2] += s2 * s2;
                            l_le[l][3] += s3; l_le_sq[l][3] += s3 * s3;
                            l_le[l][4] += s4; l_le_sq[l][4] += s4 * s4;
                            l_shd += static_cast<float>(dead) / static_cast<float>(K_ACT);

                            // 2-Kernel Attention entropy, zero frac, dynamic weights, gates
                            float ent_h = 0.0f, az_h = 0.0f, vg_h = 0.0f;
                            float kw0_h = 0.0f, kw2_h = 0.0f;
                            for (int h = 0; h < H; ++h) {
                                int zc = 0;
                                float kw2 = tp.dyn_w_mc[h][t], kw0 = 1.0f - kw2;
                                const float* psm_r = w.attn_psm(l, h, t, T_eff);
                                const float* rmc_r = w.attn_rmc(l, h, t, T_eff);
                                float aq_e = fast_sigmoid(tp.dyn_qd_pre[h][t]), omaq_e = 1.0f - aq_e;
                                float imc_e = 1.0f / (tp.mc_sum[h][t] + 1e-6f);
                                for (int j = 0; j <= t; ++j) {
                                    float rc = rmc_r[j];
                                    float pmc_j = rc * (omaq_e + aq_e * rc) * imc_e;
                                    float a = kw0 * psm_r[j] + kw2 * pmc_j;
                                    if (a > 1e-7f) ent_h -= a * std::log2(a);
                                    if (a < 1e-4f) zc++;
                                }
                                az_h += static_cast<float>(zc) / static_cast<float>(t + 1);
                                kw0_h += kw0; kw2_h += kw2;
                                vg_h += tp.v_gate[t][h];
                            }
                            double ent_m = static_cast<double>(ent_h / H);
                            double kw0_m = static_cast<double>(kw0_h / H);
                            double kw2_m = static_cast<double>(kw2_h / H);
                            l_ent += static_cast<float>(ent_m);
                            l_az  += az_h / H;
                            l_rho += static_cast<float>(kw0_m);
                            l_lr[l] += kw0_m;
                            l_lkw[l][0] += kw0_m; l_lkw_sq[l][0] += kw0_m * kw0_m;
                            l_lkw[l][2] += kw2_m; l_lkw_sq[l][2] += kw2_m * kw2_m;
                            l_lent[l] += ent_m;   l_lent_sq[l] += ent_m * ent_m;
                            l_vg  += vg_h / H;
                            l_cg  += tp.c_gate[t];
                        }
                    }
                }
                l_tote += 1.0f;
                if (all_ok) l_oke += 1.0f;
            }

            #pragma omp critical
            {
                ok_c += l_okc; tot_c += l_totc; ok_e += l_oke; tot_e += l_tote;
                k_sum += l_k; z_sum += l_z; d_sum += l_d;
                ent_sum += l_ent; az_sum += l_az; rho_sum += l_rho; vg_sum += l_vg; cg_sum += l_cg; shd_sum += l_shd;
                for (int l = 0; l < L; ++l) {
                    lr[l] += l_lr[l];
                    lent[l] += l_lent[l]; lent_sq[l] += l_lent_sq[l];
                    for (int p = 0; p < P_ACT; ++p) {
                        le[l][p] += l_le[l][p];
                        le_sq[l][p] += l_le_sq[l][p];
                    }
                    for (int k = 0; k < 3; ++k) {
                        lkw[l][k] += l_lkw[l][k];
                        lkw_sq[l][k] += l_lkw_sq[l][k];
                    }
                }
                for (int e = 0; e < E; ++e) eu[e] += l_eu[e];
            }
        }

        out->ok_chars = ok_c;
        out->tot_chars = tot_c;
        out->ok_ex = ok_e;
        out->tot_ex = tot_e;
        if (collect_diag && tot_c > 0.0f) {
            float denom = tot_c * static_cast<float>(L);
            double tc = static_cast<double>(tot_c);
            out->k_mean = k_sum / denom;
            out->zero_exp_pct = (z_sum / denom) * 100.0f;
            out->depth_mean = d_sum / tot_c;
            out->attn_ent = ent_sum / denom;
            out->attn_zero_pct = (az_sum / denom) * 100.0f;
            out->attn_rho = rho_sum / denom;
            out->val_gate_pct = (vg_sum / denom) * 100.0f;
            out->conv_gate_pct = (cg_sum / denom) * 100.0f;
            out->sh_dead_pct = (shd_sum / denom) * 100.0f;
            for (int l = 0; l < L; ++l) {
                out->loop_rho[l] = static_cast<float>(lr[l] / tc);
                double em = lent[l] / tc;
                double ev = lent_sq[l] / tc - em * em;
                out->loop_ent[l] = static_cast<float>(em);
                out->loop_ent_std[l] = static_cast<float>(std::sqrt(ev > 0.0 ? ev : 0.0));
                for (int p = 0; p < P_ACT; ++p) {
                    double m = le[l][p] / tc;
                    double v = le_sq[l][p] / tc - m * m;
                    out->loop_energy[l][p] = static_cast<float>(m * 100.0);
                    out->loop_energy_std[l][p] = static_cast<float>(std::sqrt(v > 0.0 ? v : 0.0) * 100.0);
                    out->task_energy[p] += out->loop_energy[l][p] / L;
                }
                for (int k = 0; k < 3; ++k) {
                    double m = lkw[l][k] / tc;
                    double v = lkw_sq[l][k] / tc - m * m;
                    out->loop_kw[l][k] = static_cast<float>(m);
                    out->loop_kw_std[l][k] = static_cast<float>(std::sqrt(v > 0.0 ? v : 0.0));
                }
            }
            for (int e = 0; e < E; ++e) out->exp_usage[e] = (eu[e] / denom) * 100.0f;
        }
    }

    // Incremental single-token forward at position `t` (bit-exact with forward_sample, 30x-50x faster!)
    void forward_token_cached(int32_t tok_id, int t, KVCache& kv, const float* P,
                              float* out_logits, bool compute_logits) const {
        const float* tok_emb = P + Layout::tok_emb;
        alignas(32) float x0[D], s0[D], s1[D], h_cur[D], h_final[D];
        std::memcpy(x0, tok_emb + tok_id * D, sizeof(float) * D);
        std::memcpy(s0, x0, sizeof(float) * D);
        std::memset(s1, 0, sizeof(float) * D);
        std::memcpy(h_cur, x0, sizeof(float) * D);
        std::memset(h_final, 0, sizeof(float) * D);

        float survival = 1.0f;
        alignas(32) float h_cand_hist[L][D];
        alignas(32) float prev_energy[E] = {};
        alignas(32) float kap_sp[M];
        for (int m = 0; m < M; ++m) kap_sp[m] = fast_softplus(P[Layout::sh_kappa + m]);

        float alpha_log[N_ATTN][H];
        for (int b = 0; b < N_ATTN; ++b)
            for (int h = 0; h < H; ++h)
                alpha_log[b][h] = fast_softplus(P[Layout::log_alpha + b * H + h]);

        const __m256 v_zero = _mm256_setzero_ps();
        const __m256 v_one  = _mm256_set1_ps(1.0f);
        const __m256 v_four = _mm256_set1_ps(4.0f);
        const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));

        const float* cw0 = P + Layout::conv_w0;
        const float* cw1 = P + Layout::conv_w1;
        const float* cw2 = P + Layout::conv_w2;
        const float* cg_w = P + Layout::conv_gate;
        const float* w1 = P + Layout::w1;
        const float* w2 = P + Layout::w2;
        const float* tau = P + Layout::sh_tau;
        const float* gam = P + Layout::sh_gamma;
        const float* omg = P + Layout::sh_omega;
        const float* ar_w = P + Layout::act_router;
        const float* er_w = P + Layout::exp_route_w;
        const float* er_a = P + Layout::exp_route_attn;
        const float* er_bd = P + Layout::exp_route_bind;
        const float* fb_v_all = P + Layout::na_fb_v;
        const float* fb_br_v_all = P + Layout::na_fb_br_v;
        const float* na_u_all = P + Layout::na_u;
        const float* na_s_all = P + Layout::na_s;
        const float* na_v_all = P + Layout::na_v;
        const float* na_b_all = P + Layout::na_nb;
        const float* na_w_all = P + Layout::na_w;
        const float* na_gam_all = P + Layout::na_gamma;
        const float* na_ab_all = P + Layout::na_ab;
        const float* fw_k_all = P + Layout::fw_k;
        const float* fw_v_all = P + Layout::fw_v;
        const float* fw_q_all = P + Layout::fw_q;
        const float* fw_g_all = P + Layout::fw_gate_w;
        const float* fw_rot_all = P + Layout::fw_rot;
        const float* fw_u_all = P + Layout::fw_u;
        const float* na_br_s_all = P + Layout::na_br_s;
        const float* na_br_all = P + Layout::na_br_w;

        if (t == 0) std::memset(kv.fw_S, 0, sizeof(kv.fw_S));

        const float inv_kact = 1.0f / static_cast<float>(K_ACT);
        alignas(32) float h_hist[L][D];
        float prev_fb[NA_R]{};
        float prev_fb_br[NA_R]{};

        for (int l = 0; l < L; ++l) {
            const int blk = l & 1;
            const float* w_qkv = P + Layout::w_qkv + blk * (3 * D * D);
            const float* rel_b = P + Layout::rel_bias + blk * (H * MAX_T);
            const float* dot_w = P + Layout::dot_w + blk * (H * D);
            const float* dist_w = P + Layout::dist_w + blk * (H * D);
            const float* rho_w = P + Layout::rho_w + blk * (H * D);
            const float* vg_w = P + Layout::val_gate_w + blk * (H * D);
            const float* vg_b = P + Layout::val_gate_b + blk * H;
            const float* w_proj = P + Layout::w_proj + blk * (D * D);
            const float* qn_w = P + Layout::q_norm + blk * DH;
            const float* kn_w = P + Layout::k_norm + blk * DH;

            alignas(32) float h_prev[D], h_in[D], n1_out[D];
            std::memcpy(h_prev, h_cur, sizeof(float) * D);
            __m256 vig = _mm256_set1_ps(P[Layout::in_gate + l]);
            float p_pre = fast_sigmoid(P[Layout::mhc_pre + l]);
            __m256 vp0_m = _mm256_set1_ps(p_pre), vp1_m = _mm256_set1_ps(1.0f - p_pre);
            for (int i = 0; i < D; i += 8) {
                __m256 h_st = _mm256_fmadd_ps(vp0_m, _mm256_loadu_ps(s0 + i), _mm256_mul_ps(vp1_m, _mm256_loadu_ps(s1 + i)));
                _mm256_storeu_ps(h_in + i, _mm256_fmadd_ps(vig, _mm256_loadu_ps(x0 + i), h_st));
            }
            float n1_inv;
            rmsnorm_fwd32(h_in, P + Layout::norm1 + l * D, n1_out, n1_inv);
            if (l > 0) {
                __m256 f0 = _mm256_set1_ps(prev_fb[0]), f1 = _mm256_set1_ps(prev_fb[1]);
                __m256 f2 = _mm256_set1_ps(prev_fb[2]), f3 = _mm256_set1_ps(prev_fb[3]);
                __m256 b0 = _mm256_set1_ps(prev_fb_br[0]), b1 = _mm256_set1_ps(prev_fb_br[1]);
                __m256 b2 = _mm256_set1_ps(prev_fb_br[2]), b3 = _mm256_set1_ps(prev_fb_br[3]);
                for (int i = 0; i < D; i += 8) {
                    __m256 vfb = _mm256_fmadd_ps(f0, _mm256_loadu_ps(fb_v_all + 0 * D + i),
                                 _mm256_fmadd_ps(f1, _mm256_loadu_ps(fb_v_all + 1 * D + i),
                                 _mm256_fmadd_ps(f2, _mm256_loadu_ps(fb_v_all + 2 * D + i),
                                 _mm256_mul_ps(f3,   _mm256_loadu_ps(fb_v_all + 3 * D + i)))));
                    __m256 vbr = _mm256_fmadd_ps(b0, _mm256_loadu_ps(fb_br_v_all + 0 * D + i),
                                 _mm256_fmadd_ps(b1, _mm256_loadu_ps(fb_br_v_all + 1 * D + i),
                                 _mm256_fmadd_ps(b2, _mm256_loadu_ps(fb_br_v_all + 2 * D + i),
                                 _mm256_mul_ps(b3,   _mm256_loadu_ps(fb_br_v_all + 3 * D + i)))));
                    _mm256_storeu_ps(n1_out + i, _mm256_add_ps(_mm256_loadu_ps(n1_out + i), _mm256_add_ps(vfb, vbr)));
                }
            }

            // QKV projection + 3-tap causal conv
            __m256 x0v = _mm256_loadu_ps(n1_out),      x1v = _mm256_loadu_ps(n1_out + 8);
            __m256 x2v = _mm256_loadu_ps(n1_out + 16), x3v = _mm256_loadu_ps(n1_out + 24);
            alignas(32) float qr_t[3 * D];
            for (int r = 0; r < 3 * D; r += 4) dot32_4rows(w_qkv + r * D, x0v, x1v, x2v, x3v, qr_t + r);

            float cg = fast_sigmoid(dot32(cg_w, n1_out) + P[Layout::conv_loop_bias + l]);
            __m256 vcg = _mm256_set1_ps(cg), vom_cg = _mm256_set1_ps(1.0f - cg);
            const float* qm_lb = P + Layout::qkv_loop_mod + l * (3 * D);
            const float* qm_u  = P + Layout::qkv_dyn_u + blk * (QKV_R * D);
            const float* qm_v  = P + Layout::qkv_dyn_v + blk * (QKV_R * 3 * D);
            __m256 vmc0 = _mm256_set1_ps(dot32(qm_u + 0 * D, n1_out));
            __m256 vmc1 = _mm256_set1_ps(dot32(qm_u + 1 * D, n1_out));
            const __m256 v_two = _mm256_set1_ps(2.0f);
            alignas(32) float qkv_v[3 * D];
            const float* prev1 = kv.qkv_prev[l][(t - 1) & 1];
            const float* prev2 = kv.qkv_prev[l][t & 1];
            for (int r = 0; r < 3 * D; r += 8) {
                __m256 raw0 = _mm256_loadu_ps(qr_t + r);
                __m256 cv = _mm256_mul_ps(raw0, _mm256_loadu_ps(cw2 + r));
                if (t >= 1) cv = _mm256_fmadd_ps(_mm256_loadu_ps(prev1 + r), _mm256_loadu_ps(cw1 + r), cv);
                if (t >= 2) cv = _mm256_fmadd_ps(_mm256_loadu_ps(prev2 + r), _mm256_loadu_ps(cw0 + r), cv);
                __m256 vpre = _mm256_fmadd_ps(vcg, cv, _mm256_mul_ps(vom_cg, raw0));
                __m256 vrm  = _mm256_fmadd_ps(vmc0, _mm256_loadu_ps(qm_v + 0 * (3 * D) + r),
                              _mm256_fmadd_ps(vmc1, _mm256_loadu_ps(qm_v + 1 * (3 * D) + r),
                              _mm256_loadu_ps(qm_lb + r)));
                __m256 vmod = _mm256_mul_ps(v_two, fast_sigmoid8(vrm));
                _mm256_storeu_ps(qkv_v + r, _mm256_mul_ps(vpre, vmod));
            }
            std::memcpy(kv.qkv_prev[l][t & 1], qr_t, sizeof(float) * (3 * D));

            // 2-Kernel Dynamic Attention (Softmax + MaxCenteredSparse)
            const float* sp_mg = P + Layout::sparse_margin + l * H;
            const float* sp_qd = P + Layout::sparse_quad + l * H;
            const float* dot_lb = P + Layout::dot_loop_b + l * H;
            const float* dist_lb = P + Layout::dist_loop_b + l * H;
            const float* rho_lb = P + Layout::rho_loop_b + l * H;

            alignas(32) float attn_v[D], attn_v_raw[D];
            alignas(32) float sc_buf[MAX_T], psm_buf[MAX_T], pmc_buf[MAX_T];

            for (int h = 0; h < H; ++h) {
                float vr = (l == 0) ? 0.0f : fast_sigmoid(P[Layout::v_res_logit + l * H + h]);
                __m256 vvr = _mm256_set1_ps(vr), vom_vr = _mm256_set1_ps(1.0f - vr);

                alignas(32) float qn[DH], kn[DH], q_rot[DH];
                float qi_inv, ki_inv;
                rmsnorm_fwd16(qkv_v + h * DH,     qn_w, qn, qi_inv);
                rmsnorm_fwd16(qkv_v + D + h * DH, kn_w, kn, ki_inv);
                float* kr_t = kv.k_rot[l][h][t];
                for (int p = 0; p < DH / 2; ++p) {
                    float cs = tables.rope_cos[t][p], sn = tables.rope_sin[t][p];
                    q_rot[2 * p]     = qn[2 * p] * cs - qn[2 * p + 1] * sn;
                    q_rot[2 * p + 1] = qn[2 * p] * sn + qn[2 * p + 1] * cs;
                    kr_t[2 * p]      = kn[2 * p] * cs - kn[2 * p + 1] * sn;
                    kr_t[2 * p + 1]  = kn[2 * p] * sn + kn[2 * p + 1] * cs;
                }
                for (int k = 0; k < DH; k += 8) {
                    __m256 v_raw = _mm256_loadu_ps(qkv_v + 2 * D + h * DH + k);
                    if (l == 0) _mm256_storeu_ps(kv.v_mat[0][h][t] + k, v_raw);
                    else _mm256_storeu_ps(kv.v_mat[l][h][t] + k,
                            _mm256_fmadd_ps(vvr, _mm256_loadu_ps(kv.v_mat[0][h][t] + k), _mm256_mul_ps(vom_vr, v_raw)));
                }

                float dot_v = dot_lb[h] + dot32(dot_w + h * D, n1_out);
                float ds = fast_softplus(dist_lb[h] + dot32(dist_w + h * D, n1_out));
                float w_mc = fast_sigmoid(rho_lb[h] + dot32(rho_w + h * D, n1_out));
                float w_sm = 1.0f - w_mc;
                float dot_c = (dot_v + ds * (2.0f * INV_SQRT_DH)) * INV_SQRT_DH;
                float temp = (1.0f + alpha_log[blk][h] * tables.log_pos[t]) * INV_SQRT_DH;
                float qk_s = dot_c * temp;
                float db_t = (-2.0f * ds) * temp;
                const float* rbh = rel_b + h * MAX_T;

                float max_tok = -1e30f;
                for (int j = 0; j <= t; ++j) {
                    float sc = dot16(q_rot, kv.k_rot[l][h][j]) * qk_s + db_t + rbh[t - j];
                    sc_buf[j] = sc;
                    if (sc > max_tok) max_tok = sc;
                }
                const float* aa_w = P + Layout::attn_act_w + blk * (H * 2 * D);
                float mg_p = sp_mg[h] + dot32(aa_w + (h * 2 + 0) * D, n1_out);
                float qd_p = sp_qd[h] + dot32(aa_w + (h * 2 + 1) * D, n1_out);
                float aq_h = fast_sigmoid(qd_p), one_m_aq_h = 1.0f - aq_h;
                float mc_shift = (fast_softplus(mg_p) + 0.1f) - max_tok;

                __m256 vmax = _mm256_set1_ps(max_tok), vmcsh = _mm256_set1_ps(mc_shift);
                __m256 v_aq = _mm256_set1_ps(aq_h), v_omaq = _mm256_set1_ps(one_m_aq_h);
                __m256 vsm_sum = v_zero, vmc_sum = v_zero;
                int j = 0;
                for (; j + 8 <= t + 1; j += 8) {
                    __m256 sc = _mm256_loadu_ps(sc_buf + j);
                    __m256 ex = fast_exp8_neg(_mm256_sub_ps(sc, vmax));
                    _mm256_storeu_ps(psm_buf + j, ex);
                    vsm_sum = _mm256_add_ps(vsm_sum, ex);
                    __m256 rc = _mm256_max_ps(v_zero, _mm256_add_ps(sc, vmcsh));
                    __m256 raw_c = _mm256_mul_ps(rc, _mm256_fmadd_ps(v_aq, rc, v_omaq));
                    _mm256_storeu_ps(pmc_buf + j, raw_c);
                    vmc_sum = _mm256_add_ps(vmc_sum, raw_c);
                }
                float sm_sum = hsum256(vsm_sum), mc_sum = hsum256(vmc_sum);
                for (; j <= t; ++j) {
                    float sc = sc_buf[j];
                    float ex = fast_exp(sc - max_tok);
                    psm_buf[j] = ex; sm_sum += ex;
                    float rc = sc + mc_shift; rc = rc > 0.0f ? rc : 0.0f;
                    float raw_c = rc * (one_m_aq_h + aq_h * rc);
                    pmc_buf[j] = raw_c; mc_sum += raw_c;
                }
                float inv_sm = 1.0f / sm_sum, inv_mc = 1.0f / (mc_sum + 1e-6f);
                __m256 v_acc0 = v_zero, v_acc1 = v_zero;
                for (int jj = 0; jj <= t; ++jj) {
                    __m256 va = _mm256_set1_ps(w_sm * (psm_buf[jj] * inv_sm) + w_mc * (pmc_buf[jj] * inv_mc));
                    v_acc0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(kv.v_mat[l][h][jj]), v_acc0);
                    v_acc1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(kv.v_mat[l][h][jj] + 8), v_acc1);
                }
                __m256 vvg = _mm256_set1_ps(fast_sigmoid(dot32(vg_w + h * D, n1_out) + vg_b[h]));
                const float* pm_lb = P + Layout::proj_loop_mod + l * D;
                const float* pm_v  = P + Layout::proj_dyn_v + blk * (QKV_R * D);
                int d0 = h * DH, d1 = h * DH + 8;
                __m256 vpm0 = _mm256_mul_ps(v_two, fast_sigmoid8(
                    _mm256_fmadd_ps(vmc0, _mm256_loadu_ps(pm_v + 0 * D + d0),
                    _mm256_fmadd_ps(vmc1, _mm256_loadu_ps(pm_v + 1 * D + d0), _mm256_loadu_ps(pm_lb + d0)))));
                __m256 vpm1 = _mm256_mul_ps(v_two, fast_sigmoid8(
                    _mm256_fmadd_ps(vmc0, _mm256_loadu_ps(pm_v + 0 * D + d1),
                    _mm256_fmadd_ps(vmc1, _mm256_loadu_ps(pm_v + 1 * D + d1), _mm256_loadu_ps(pm_lb + d1)))));
                _mm256_storeu_ps(attn_v_raw + d0, v_acc0);
                _mm256_storeu_ps(attn_v_raw + d1, v_acc1);
                _mm256_storeu_ps(attn_v + d0, _mm256_mul_ps(_mm256_mul_ps(v_acc0, vvg), vpm0));
                _mm256_storeu_ps(attn_v + d1, _mm256_mul_ps(_mm256_mul_ps(v_acc1, vvg), vpm1));
            }

            // Proj + residual + RMSNorm2 (Harvard Split-Bus: x_norm from h_mid, s1_norm from s1!)
            __m256 g0 = _mm256_loadu_ps(attn_v),      g1 = _mm256_loadu_ps(attn_v + 8);
            __m256 g2 = _mm256_loadu_ps(attn_v + 16), g3 = _mm256_loadu_ps(attn_v + 24);
            alignas(32) float proj_o[D], h_mid[D], x_norm[D], s1_norm[D];
            for (int i = 0; i < D; i += 4) dot32_4rows(w_proj + i * D, g0, g1, g2, g3, proj_o + i);
            __m256 vrs = _mm256_set1_ps(RES_SCALE);
            for (int i = 0; i < D; i += 8) {
                _mm256_storeu_ps(h_mid + i, _mm256_fmadd_ps(vrs, _mm256_loadu_ps(proj_o + i), _mm256_loadu_ps(h_in + i)));
            }
            float n2_inv, s1_inv;
            rmsnorm_fwd32(h_mid, P + Layout::norm2 + l * D, x_norm,  n2_inv);
            rmsnorm_fwd32(s1,    P + Layout::norm2 + l * D, s1_norm, s1_inv);

            // NeuroAttn v3.3 (Harvard Split-Bus): s0 = Compute/Control Bus, s1 = Persistent Memory/Data Bus
            const float* ar_b = P + Layout::act_bias + l * P_ACT;
            const float* au_w = P + Layout::act_u;
            const float* av_w = P + Layout::act_v;
            const float* anb  = P + Layout::act_nb;
            const float* lemb = P + Layout::loop_emb + l * D;
            const float* er_b = P + Layout::exp_route_bias + l * E;
            const float* fw_g_b = P + Layout::fw_gate_b + l * 2;
            alignas(32) float x_cond[D], x_mem[D];
            for (int i = 0; i < D; i += 8) {
                __m256 vl = _mm256_loadu_ps(lemb + i);
                _mm256_storeu_ps(x_cond + i, _mm256_add_ps(_mm256_loadu_ps(x_norm + i),  vl));
                _mm256_storeu_ps(x_mem  + i, _mm256_add_ps(_mm256_loadu_ps(s1_norm + i), vl));
            }
            __m256 xc0 = _mm256_loadu_ps(x_cond),      xc1 = _mm256_loadu_ps(x_cond + 8);
            __m256 xc2 = _mm256_loadu_ps(x_cond + 16), xc3 = _mm256_loadu_ps(x_cond + 24);
            __m256 xm0 = _mm256_loadu_ps(x_mem),       xm1 = _mm256_loadu_ps(x_mem + 8);
            __m256 xm2 = _mm256_loadu_ps(x_mem + 16),  xm3 = _mm256_loadu_ps(x_mem + 24);
            __m256 av0 = _mm256_loadu_ps(attn_v_raw),      av1 = _mm256_loadu_ps(attn_v_raw + 8);
            __m256 av2 = _mm256_loadu_ps(attn_v_raw + 16), av3 = _mm256_loadu_ps(attn_v_raw + 24);

            // 1. Causal Delta-Rule Fast-Weight Working Memory step (8x16 in-place on kv.fw_S[l], queried by Harvard Data Bus s1!)
            alignas(32) float k_raw[FW_R], k_norm[FW_R], v_fw[FW_D], q_fw[FW_R];
            for (int r = 0; r < FW_R; r += 4) dot32_4rows(fw_k_all + r * D, av0, av1, av2, av3, k_raw + r);
            float kn2 = 1e-6f;
            for (int r = 0; r < FW_R; ++r) kn2 += k_raw[r] * k_raw[r];
            float inv_k = 1.0f / std::sqrt(kn2);
            for (int r = 0; r < FW_R; ++r) k_norm[r] = k_raw[r] * inv_k;
            for (int d = 0; d < FW_D; d += 4) dot32_4rows(fw_v_all + d * D, av0, av1, av2, av3, v_fw + d);
            for (int r = 0; r < FW_R; r += 4) dot32_4rows(fw_q_all + r * D, xm0, xm1, xm2, xm3, q_fw + r);
            float lam = fast_sigmoid(dot32(fw_g_all + 0 * D, x_mem) + fw_g_b[0]);
            float bet = fast_sigmoid(dot32(fw_g_all + 1 * D, x_mem) + fw_g_b[1]);

            __m256 v_pred0 = v_zero, v_pred1 = v_zero;
            for (int r = 0; r < FW_R; ++r) {
                __m256 vkr = _mm256_set1_ps(k_norm[r]);
                v_pred0 = _mm256_fmadd_ps(vkr, _mm256_loadu_ps(kv.fw_S[l][r]),     v_pred0);
                v_pred1 = _mm256_fmadd_ps(vkr, _mm256_loadu_ps(kv.fw_S[l][r] + 8), v_pred1);
            }
            __m256 v_err0 = _mm256_sub_ps(_mm256_loadu_ps(v_fw),     v_pred0);
            __m256 v_err1 = _mm256_sub_ps(_mm256_loadu_ps(v_fw + 8), v_pred1);
            __m256 vlam = _mm256_set1_ps(lam);
            __m256 vm0 = v_zero, vm1 = v_zero;
            for (int r = 0; r < FW_R; ++r) {
                __m256 vbk = _mm256_set1_ps(bet * k_norm[r]);
                __m256 vs0 = _mm256_fmadd_ps(vbk, v_err0, _mm256_mul_ps(vlam, _mm256_loadu_ps(kv.fw_S[l][r])));
                __m256 vs1 = _mm256_fmadd_ps(vbk, v_err1, _mm256_mul_ps(vlam, _mm256_loadu_ps(kv.fw_S[l][r] + 8)));
                _mm256_storeu_ps(kv.fw_S[l][r],     vs0);
                _mm256_storeu_ps(kv.fw_S[l][r] + 8, vs1);
                __m256 vqr = _mm256_set1_ps(q_fw[r]);
                vm0 = _mm256_fmadd_ps(vqr, vs0, vm0);
                vm1 = _mm256_fmadd_ps(vqr, vs1, vm1);
            }
            alignas(32) float m_rot[FW_D];
            for (int d = 0; d < FW_D; ++d) {
                m_rot[d] = hsum256(_mm256_fmadd_ps(vm0, _mm256_loadu_ps(fw_rot_all + d * FW_D),
                                   _mm256_mul_ps(vm1,   _mm256_loadu_ps(fw_rot_all + d * FW_D + 8))));
            }
            float br_c[NA_R_LOW];
            for (int r = 0; r < NA_R_LOW; ++r) {
                br_c[r] = hsum256(_mm256_fmadd_ps(vm0, _mm256_loadu_ps(fw_u_all + r * FW_D),
                                  _mm256_mul_ps(vm1,   _mm256_loadu_ps(fw_u_all + r * FW_D + 8))));
            }

            // 2. Cartesian (Attention x FFN) Product-Key Expert Router (E0 shared + Top-2 of E1..E23)
            alignas(32) float r_sf[E], r_sa[E], r_sc[E];
            for (int e = 0; e < E; e += 4) {
                dot32_4rows(er_w + e * D, xc0, xc1, xc2, xc3, r_sf + e);
                dot32_4rows(er_a + e * D, av0, av1, av2, av3, r_sa + e);
            }
            for (int e = 0; e < E; e += 8) {
                __m256 vsf = _mm256_loadu_ps(r_sf + e);
                __m256 vsa = _mm256_loadu_ps(r_sa + e);
                __m256 vtf = fast_tanh8(vsf);
                __m256 vta = fast_tanh8(vsa);
                __m256 vsc = _mm256_fmadd_ps(_mm256_loadu_ps(er_bd + e), _mm256_mul_ps(vtf, vta),
                             _mm256_add_ps(_mm256_add_ps(vsf, vsa), _mm256_loadu_ps(er_b + e)));
                _mm256_storeu_ps(r_sc + e, vsc);
            }
            int top_e[K_TOP] = {0, 1, 2};
            float top_v1 = -1e30f, top_v2 = -1e30f;
            for (int e = 1; e < E; ++e) {
                float sv = r_sc[e] + route_bal[l][e];
                if (sv > top_v2) {
                    if (sv > top_v1) { top_v2 = top_v1; top_e[2] = top_e[1]; top_v1 = sv; top_e[1] = e; }
                    else { top_v2 = sv; top_e[2] = e; }
                }
            }

            __m256 vag0 = _mm256_set1_ps(dot32(ar_w + 0 * D, x_cond) + ar_b[0]);
            __m256 vag1 = _mm256_set1_ps(dot32(ar_w + 1 * D, x_cond) + ar_b[1]);
            __m256 vag2 = _mm256_set1_ps(dot32(ar_w + 2 * D, x_cond) + ar_b[2]);
            __m256 vag3 = _mm256_set1_ps(dot32(ar_w + 3 * D, x_cond) + ar_b[3]);
            __m256 vag4 = _mm256_set1_ps(dot32(ar_w + 4 * D, x_cond) + ar_b[4]);
            __m256 vc0 = _mm256_set1_ps(dot32(au_w + 0 * D, x_cond));
            __m256 vc1 = _mm256_set1_ps(dot32(au_w + 1 * D, x_cond));
            const __m256 vgs0  = _mm256_set1_ps(dot32(P + Layout::na_router + 0 * D, x_cond) + P[Layout::na_bias + l * NA_ROLES + 0]);
            const __m256 vgs1  = _mm256_set1_ps(dot32(P + Layout::na_router + 1 * D, x_cond) + P[Layout::na_bias + l * NA_ROLES + 1]);
            alignas(32) float a16[D_EXP];
            for (int r = 0; r < D_EXP; r += 4) dot32_4rows(na_u_all + r * D, av0, av1, av2, av3, a16 + r);
            const __m256 vnac0 = _mm256_set1_ps(a16[0]), vnac1 = _mm256_set1_ps(a16[1]);
            const __m256 vbrc0 = _mm256_set1_ps(br_c[0]), vbrc1 = _mm256_set1_ps(br_c[1]);
            const __m256 vtc0  = _mm256_set1_ps(std::tanh(a16[0]));
            const __m256 vtc1  = _mm256_set1_ps(std::tanh(br_c[0]));
            const __m256 v_mhalf = _mm256_set1_ps(-0.5f);
            const __m256 v_two_c = _mm256_set1_ps(2.0f);
            const __m256 v_half_c = _mm256_set1_ps(0.5f);

            __m256 xf0, xf1, xf2, xf3;
            harvard_ffn_mod_fwd(x_norm, xm0, xm1, xm2, xm3, xf0, xf1, xf2, xf3);
            __m256 mo0 = v_zero, mo1 = v_zero, mo2 = v_zero, mo3 = v_zero;
            __m256 mo_d0 = v_zero, mo_d1 = v_zero, mo_d2 = v_zero, mo_d3 = v_zero;
            __m256 vfb0 = v_zero, vfb1 = v_zero, vfb2 = v_zero, vfb3 = v_zero;
            __m256 vbf0 = v_zero, vbf1 = v_zero, vbf2 = v_zero, vbf3 = v_zero;

            for (int s_i = 0; s_i < K_TOP; ++s_i) {
                const int e = top_e[s_i];
                const int base = e * D_EXP;
                const float g_exp = 2.0f * fast_sigmoid(r_sc[e]);
                const __m256 vg_exp = _mm256_set1_ps(g_exp);
                alignas(32) float zp[D_EXP], zg[D_EXP], pb_arr[D_EXP];
                for (int k = 0; k < D_EXP; k += 4) dot32_4rows(w1 + (base + k) * D, xf0, xf1, xf2, xf3, zp + k);
                for (int k = 0; k < D_EXP; k += 8) {
                    int m = base + k;
                    __m256 va16_k = _mm256_loadu_ps(a16 + k);
                    __m256 vm16_k = _mm256_loadu_ps(m_rot + k);
                    __m256 vpf, vpa, vpb, vnctx, vnstm;
                    tri_chunk(na_v_all, na_b_all, na_s_all, na_w_all, na_br_s_all, na_br_all, m, vgs0, vgs1, vtc0, vtc1,
                              va16_k, vnac0, vnac1, vm16_k, vbrc0, vbrc1,
                              vpf, vpa, vpb, vnctx, vnstm);
                    _mm256_storeu_ps(pb_arr + k, vpb);
                    __m256 vnm1 = _mm256_sub_ps(_mm256_fmadd_ps(v_two_c, vpb, vpa), v_half_c);
                    __m256 va0 = _mm256_fmadd_ps(vnm1, _mm256_loadu_ps(na_ab_all + 0 * M + m), _mm256_fmadd_ps(vc0, _mm256_loadu_ps(av_w + (0 * ACT_R + 0) * M + m), _mm256_fmadd_ps(vc1, _mm256_loadu_ps(av_w + (0 * ACT_R + 1) * M + m), _mm256_add_ps(vag0, _mm256_loadu_ps(anb + 0 * M + m)))));
                    __m256 va1 = _mm256_fmadd_ps(vnm1, _mm256_loadu_ps(na_ab_all + 1 * M + m), _mm256_fmadd_ps(vc0, _mm256_loadu_ps(av_w + (1 * ACT_R + 0) * M + m), _mm256_fmadd_ps(vc1, _mm256_loadu_ps(av_w + (1 * ACT_R + 1) * M + m), _mm256_add_ps(vag1, _mm256_loadu_ps(anb + 1 * M + m)))));
                    __m256 va2 = _mm256_fmadd_ps(vnm1, _mm256_loadu_ps(na_ab_all + 2 * M + m), _mm256_fmadd_ps(vc0, _mm256_loadu_ps(av_w + (2 * ACT_R + 0) * M + m), _mm256_fmadd_ps(vc1, _mm256_loadu_ps(av_w + (2 * ACT_R + 1) * M + m), _mm256_add_ps(vag2, _mm256_loadu_ps(anb + 2 * M + m)))));
                    __m256 va3 = _mm256_fmadd_ps(vnm1, _mm256_loadu_ps(na_ab_all + 3 * M + m), _mm256_fmadd_ps(vc0, _mm256_loadu_ps(av_w + (3 * ACT_R + 0) * M + m), _mm256_fmadd_ps(vc1, _mm256_loadu_ps(av_w + (3 * ACT_R + 1) * M + m), _mm256_add_ps(vag3, _mm256_loadu_ps(anb + 3 * M + m)))));
                    __m256 va4 = _mm256_fmadd_ps(vnm1, _mm256_loadu_ps(na_ab_all + 4 * M + m), _mm256_fmadd_ps(vc0, _mm256_loadu_ps(av_w + (4 * ACT_R + 0) * M + m), _mm256_fmadd_ps(vc1, _mm256_loadu_ps(av_w + (4 * ACT_R + 1) * M + m), _mm256_add_ps(vag4, _mm256_loadu_ps(anb + 4 * M + m)))));
                    __m256 vw0, vw1, vw2, vw3, vw4;
                    dynact5_softmax_fwd(va0, va1, va2, va3, va4, vw0, vw1, vw2, vw3, vw4);

                    __m256 vz_ffn = _mm256_loadu_ps(zp + k);
                    __m256 vtf = fast_tanh8(vz_ffn);
                    __m256 vta = fast_tanh8(vnctx);
                    __m256 vz_br = _mm256_fmadd_ps(_mm256_loadu_ps(na_gam_all + m), _mm256_mul_ps(vtf, vta), vnstm);
                    __m256 vz = _mm256_fmadd_ps(vpf, vz_ffn, _mm256_fmadd_ps(vpa, vnctx, _mm256_mul_ps(vpb, vz_br)));

                    __m256 vr = _mm256_max_ps(v_zero, _mm256_sub_ps(vz, _mm256_loadu_ps(tau + m)));
                    __m256 vp0 = v_zero;
                    if (_mm256_movemask_ps(_mm256_cmp_ps(vr, v_zero, _CMP_GT_OQ)) != 0) {
                        __m256 vrc = _mm256_min_ps(vr, v_four);
                        __m256 vsn = fast_sin8(_mm256_mul_ps(_mm256_loadu_ps(omg + m), vz));
                        __m256 vinner = _mm256_fmadd_ps(_mm256_loadu_ps(gam + m), vsn,
                                        _mm256_fmadd_ps(_mm256_loadu_ps(kap_sp + m), vrc, v_one));
                        vp0 = _mm256_mul_ps(vr, vinner);
                    }
                    __m256 vsig = fast_sigmoid8(vz);
                    __m256 vp1 = _mm256_mul_ps(vz, vsig);
                    __m256 vp2 = _mm256_mul_ps(vz, _mm256_permute_ps(vp1, 0xB1));
                    __m256 vp3 = fast_tanh_from_sig8(vsig);
                    __m256 vp4 = fast_exp8_neg(_mm256_mul_ps(v_mhalf, _mm256_mul_ps(vz, vz)));
                    __m256 vza = _mm256_fmadd_ps(vw0, vp0, _mm256_fmadd_ps(vw1, vp1,
                                 _mm256_fmadd_ps(vw2, vp2, _mm256_fmadd_ps(vw3, vp3, _mm256_mul_ps(vw4, vp4)))));
                    __m256 vzg = _mm256_mul_ps(vza, vg_exp);
                    _mm256_storeu_ps(zg + k, vzg);
                    __m256 vpaz = _mm256_mul_ps(vpa, vzg);
                    vfb0 = _mm256_fmadd_ps(vpaz, _mm256_loadu_ps(na_w_all + 0 * M + m), vfb0);
                    vfb1 = _mm256_fmadd_ps(vpaz, _mm256_loadu_ps(na_w_all + 1 * M + m), vfb1);
                    if (k == 0) vfb2 = _mm256_fmadd_ps(vpaz, _mm256_loadu_ps(na_s_all + m), vfb2);
                    else        vfb3 = _mm256_fmadd_ps(vpaz, _mm256_loadu_ps(na_s_all + m), vfb3);
                    __m256 vpbz = _mm256_mul_ps(vpb, vzg);
                    vbf0 = _mm256_fmadd_ps(vpbz, _mm256_loadu_ps(na_br_all + 0 * M + m), vbf0);
                    vbf1 = _mm256_fmadd_ps(vpbz, _mm256_loadu_ps(na_br_all + 1 * M + m), vbf1);
                    if (k == 0) vbf2 = _mm256_fmadd_ps(vpbz, _mm256_loadu_ps(na_br_s_all + m), vbf2);
                    else        vbf3 = _mm256_fmadd_ps(vpbz, _mm256_loadu_ps(na_br_s_all + m), vbf3);
                }
                const float harv_alpha = fast_sigmoid(P[Layout::harv_s0_gate + l]);
                harvard_w2_accum_fwd(w2 + base * D, zg, pb_arr, harv_alpha, mo0, mo1, mo2, mo3, mo_d0, mo_d1, mo_d2, mo_d3);
            }
            prev_fb[0] = hsum256(vfb0) * inv_kact;
            prev_fb[1] = hsum256(vfb1) * inv_kact;
            prev_fb[2] = hsum256(vfb2) * inv_kact;
            prev_fb[3] = hsum256(vfb3) * inv_kact;
            prev_fb_br[0] = hsum256(vbf0) * inv_kact;
            prev_fb_br[1] = hsum256(vbf1) * inv_kact;
            prev_fb_br[2] = hsum256(vbf2) * inv_kact;
            prev_fb_br[3] = hsum256(vbf3) * inv_kact;

            alignas(32) float moe_s0[D], moe_s1[D], h_cand[D];
            _mm256_storeu_ps(moe_s0,      mo0);   _mm256_storeu_ps(moe_s0 + 8,  mo1);
            _mm256_storeu_ps(moe_s0 + 16, mo2);   _mm256_storeu_ps(moe_s0 + 24, mo3);
            _mm256_storeu_ps(moe_s1,      mo_d0); _mm256_storeu_ps(moe_s1 + 8,  mo_d1);
            _mm256_storeu_ps(moe_s1 + 16, mo_d2); _mm256_storeu_ps(moe_s1 + 24, mo_d3);
            __m256 vms = _mm256_set1_ps(RES_SCALE * INV_SQRT_E);
            float a_mix = fast_sigmoid(P[Layout::mhc_mix + l]);
            float g0_p  = 2.0f * fast_sigmoid(P[Layout::mhc_post + l * 2 + 0]);
            float g1_p  = 2.0f * fast_sigmoid(P[Layout::mhc_post + l * 2 + 1]);
            float r_rd  = fast_sigmoid(P[Layout::mhc_read + l] + dot32(P + Layout::mhc_read_w, x_norm));
            __m256 vam = _mm256_set1_ps(a_mix), vom_a = _mm256_set1_ps(1.0f - a_mix);
            __m256 vg0_p = _mm256_set1_ps(g0_p), vg1_p = _mm256_set1_ps(g1_p);
            __m256 vrd = _mm256_set1_ps(r_rd),  vom_r = _mm256_set1_ps(1.0f - r_rd);
            mhc_voltage_reg_fwd(s0, s1, h_mid, h_in, moe_s0, moe_s1,
                                vms, vam, vom_a, vg0_p, vg1_p, vrd, vom_r,
                                s0, s1, h_cand, nullptr, nullptr, nullptr, nullptr);

            std::memcpy(h_cand_hist[l], h_cand, sizeof(float) * D);
            if (l == 0) {
                std::memcpy(h_cur, h_cand, sizeof(float) * D);
            } else {
                const float* lm = P + Layout::loop_mix + l * L;
                float mw[L], mx = lm[0];
                for (int j = 1; j <= l; ++j) if (lm[j] > mx) mx = lm[j];
                float se = 0.0f;
                for (int j = 0; j <= l; ++j) { mw[j] = fast_exp(lm[j] - mx); se += mw[j]; }
                float inv_se = 1.0f / se;
                for (int j = 0; j <= l; ++j) mw[j] *= inv_se;
                for (int i = 0; i < D; i += 8) {
                    __m256 acc = _mm256_mul_ps(_mm256_set1_ps(mw[0]), _mm256_loadu_ps(h_cand_hist[0] + i));
                    for (int j = 1; j <= l; ++j) acc = _mm256_fmadd_ps(_mm256_set1_ps(mw[j]), _mm256_loadu_ps(h_cand_hist[j] + i), acc);
                    _mm256_storeu_ps(h_cur + i, acc);
                }
            }

            __m256 vds = v_zero;
            for (int i = 0; i < D; i += 8) {
                __m256 d = _mm256_sub_ps(_mm256_loadu_ps(h_cur + i), _mm256_loadu_ps(h_prev + i));
                vds = _mm256_fmadd_ps(d, d, vds);
            }
            float delta = std::sqrt(hsum256(vds) * (1.0f / 32.0f) + 1e-6f);
            float hs = fast_softplus(P[Layout::halt_delta_scale + l]);
            float p_h = fast_sigmoid(P[Layout::halt_bias + l] - hs * delta);
            float w_ex = (l == L - 1) ? survival : (survival * p_h);
            survival *= (1.0f - p_h);
            __m256 vwe = _mm256_set1_ps(w_ex);
            for (int i = 0; i < D; i += 8) {
                _mm256_storeu_ps(h_final + i, _mm256_fmadd_ps(vwe, _mm256_loadu_ps(h_cur + i), _mm256_loadu_ps(h_final + i)));
            }
        }

        if (compute_logits) {
            alignas(32) float nf_out[D];
            float nf_inv;
            rmsnorm_fwd32(h_final, P + Layout::norm_f, nf_out, nf_inv);
            __m256 nf0 = _mm256_loadu_ps(nf_out),      nf1 = _mm256_loadu_ps(nf_out + 8);
            __m256 nf2 = _mm256_loadu_ps(nf_out + 16), nf3 = _mm256_loadu_ps(nf_out + 24);
            int v = 0;
            for (; v + 4 <= V; v += 4) dot32_4rows(tok_emb + v * D, nf0, nf1, nf2, nf3, out_logits + v);
            for (; v < V; ++v) out_logits[v] = dot32(tok_emb + v * D, nf_out);
        }
    }

    int generate(const int32_t* prompt, int p_len, int32_t* out_ids, int max_new, int eos_id, bool use_ema) {
        int plen = std::min(p_len, MAX_T - 1);
        const float* P_gen = use_ema ? ema_params.data() : params.data();
        KVCache& kv = kv_ws[0];
        alignas(32) float lg[V];
        for (int t = 0; t < plen; ++t) {
            forward_token_cached(prompt[t], t, kv, P_gen, lg, t == plen - 1);
        }
        int cur = plen;
        int gen = 0;
        for (int s = 0; s < max_new && cur < MAX_T; ++s) {
            int best = 0;
            float bv = lg[0];
            for (int v = 1; v < V; ++v) {
                if (lg[v] > bv) { bv = lg[v]; best = v; }
            }
            if (best == eos_id) break;
            out_ids[gen++] = best;
            if (s + 1 < max_new && cur < MAX_T) {
                forward_token_cached(best, cur, kv, P_gen, lg, true);
            }
            ++cur;
        }
        return gen;
    }

    // Snapshot current EMA weights as the frozen reference policy & sync live params to EMA
    void snapshot_ref(bool sync_params_to_ema) {
        if (sync_params_to_ema) {
            std::memcpy(params.data(), ema_params.data(), sizeof(float) * N_PARAMS);
        }
        std::memcpy(ref_params.data(), ema_params.data(), sizeof(float) * N_PARAMS);
        // Reset optimizer moments gently for clean post-training phase
        std::fill(grok_ema.begin(), grok_ema.end(), 0.0f);
        std::fill(opt_m.begin(), opt_m.end(), 0.0f);
    }

    // Fast OpenMP exact-match per-sample scanner (for online hard-example mining!)
    void eval_exact_mask(const int32_t* bx, const int32_t* by, const uint8_t* bm,
                         int B, int T, bool use_ema, uint8_t* out_ok) {
        const float* P_eval = use_ema ? ema_params.data() : params.data();
        pack_weights(P_eval);
        #pragma omp parallel num_threads(n_threads)
        {
            int tid = omp_get_thread_num();
            SampleWorkspace& w = ws[tid];
            #pragma omp for schedule(dynamic, 4)
            for (int b = 0; b < B; ++b) {
                const int32_t* xr = bx + b * T;
                const int32_t* yr = by + b * T;
                const uint8_t* mr = bm + b * T;
                int T_eff = T;
                while (T_eff > 1 && xr[T_eff - 1] == 0) --T_eff;
                float l1, af, dp;
                forward_sample(xr, T_eff, w, l1, af, dp, P_eval, mr);
                bool ok = true;
                for (int t = 0; t < T_eff; ++t) {
                    if (!mr[t]) continue;
                    int pred = 0;
                    float best = w.logits[t][0];
                    for (int v = 1; v < V; ++v) {
                        if (w.logits[t][v] > best) { best = w.logits[t][v]; pred = v; }
                    }
                    if (pred != yr[t]) { ok = false; break; }
                }
                out_ok[b] = ok ? 1 : 0;
            }
        }
    }

    // Ultra-fast KV-Cached OpenMP autoregressive temperature rollouts (prefill prompt ONCE per group!)
    void sample_rollouts(const int32_t* prompts, const int32_t* p_lens, int B, int p_stride,
                         int G, int max_new, int eos_id, float temp, uint32_t seed,
                         int32_t* out_ids, int32_t* out_lens) {
        const float inv_t = 1.0f / std::max(0.05f, temp);
        const float* P_pol = params.data();
        #pragma omp parallel num_threads(n_threads)
        {
            int tid = omp_get_thread_num();
            KVCache& kv_base = kv_base_ws[tid];
            KVCache& kv = kv_ws[tid];
            alignas(32) float base_lg[V];
            alignas(32) float lg[V];
            float probs[V];

            #pragma omp for schedule(dynamic, 1)
            for (int b = 0; b < B; ++b) {
                int plen = std::min(p_lens[b], MAX_T - 1);
                const int32_t* pr = prompts + b * p_stride;
                // Prefill shared prompt ONCE for all G rollouts!
                for (int t = 0; t < plen; ++t) {
                    forward_token_cached(pr[t], t, kv_base, P_pol, base_lg, t == plen - 1);
                }

                for (int g = 0; g < G; ++g) {
                    int idx = b * G + g;
                    // Copy 4.6 KB conv ring buffer + active KV prefix [0..plen-1]
                    std::memcpy(kv.qkv_prev, kv_base.qkv_prev, sizeof(kv.qkv_prev));
                    for (int l = 0; l < L; ++l) {
                        for (int h = 0; h < H; ++h) {
                            std::memcpy(kv.k_rot[l][h][0], kv_base.k_rot[l][h][0], sizeof(float) * plen * DH);
                            std::memcpy(kv.v_mat[l][h][0], kv_base.v_mat[l][h][0], sizeof(float) * plen * DH);
                        }
                    }
                    std::memcpy(lg, base_lg, sizeof(float) * V);

                    int cur = plen;
                    int gen = 0;
                    int32_t* dst = out_ids + idx * max_new;
                    std::mt19937 rng(seed + static_cast<uint32_t>(idx) * 2654435761u);
                    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

                    for (int s = 0; s < max_new && cur < MAX_T; ++s) {
                        float mx = lg[0];
                        for (int v = 1; v < V; ++v) if (lg[v] > mx) mx = lg[v];
                        float sm = 0.0f;
                        for (int v = 0; v < V; ++v) {
                            float e = fast_exp((lg[v] - mx) * inv_t);
                            probs[v] = e;
                            sm += e;
                        }
                        float r = u01(rng) * sm;
                        float acc = 0.0f;
                        int tok = V - 1;
                        for (int v = 0; v < V; ++v) {
                            acc += probs[v];
                            if (acc >= r) { tok = v; break; }
                        }
                        dst[gen++] = tok;
                        if (tok == eos_id) break;
                        if (s + 1 < max_new && cur < MAX_T) {
                            forward_token_cached(tok, cur, kv, P_pol, lg, true);
                        }
                        ++cur;
                    }
                    out_lens[idx] = gen;
                }
            }
        }
    }

    // Unified Post-Training Step: Per-Sample Signed Weights (SFT + GRPO RLVR) + L2 Reference Anchor
    void posttrain_step(const int32_t* bx, const int32_t* by, const uint8_t* bm,
                        const float* sample_weights, int B, int T,
                        float lr_muon, float lr_adam, float wd_circuit, float wd_emb, float beta_kl,
                        float* out_stats) {
        const float inv_B = 1.0f / static_cast<float>(std::max(1, B));
        for (int th = 0; th < n_threads; ++th) std::fill(t_grads[th].begin(), t_grads[th].end(), 0.0f);

        int t_effs[128];
        int order[128];
        const int n_ord = std::min(B, 128);
        for (int b = 0; b < n_ord; ++b) {
            const int32_t* x_row = bx + b * T;
            int te = T;
            while (te > 1 && x_row[te - 1] == 0) --te;
            t_effs[b] = te;
            order[b] = b;
        }
        std::sort(order, order + n_ord, [&](int a, int c) { return t_effs[a] > t_effs[c]; });

        pack_weights(params.data());
        float ce_total = 0.0f, af_total = 0.0f, depth_total = 0.0f;
        int pos_cnt = 0;
        #pragma omp parallel num_threads(n_threads) reduction(+:ce_total, af_total, depth_total, pos_cnt)
        {
            int tid = omp_get_thread_num();
            SampleWorkspace& w = ws[tid];
            float* G = t_grads[tid].data();

            #pragma omp for schedule(dynamic, 1)
            for (int idx = 0; idx < B; ++idx) {
                int b = (idx < n_ord) ? order[idx] : idx;
                float sw = sample_weights[b];
                if (std::fabs(sw) < 1e-6f) continue;
                const int32_t* x_row = bx + b * T;
                const int32_t* y_row = by + b * T;
                const uint8_t* m_row = bm + b * T;
                int T_eff = (idx < n_ord) ? t_effs[b] : T;
                if (idx >= n_ord) { while (T_eff > 1 && x_row[T_eff - 1] == 0) --T_eff; }
                int sample_mask = 0;
                for (int t = 0; t < T_eff; ++t) sample_mask += m_row[t];
                float inv_sm = sw / static_cast<float>(std::max(1, sample_mask));
                float reg_w = (sw > 0.0f) ? (inv_B * 0.5f) : 0.0f;
                float l1 = 0.0f, af = 0.0f, dp = 0.0f;
                forward_sample(x_row, T_eff, w, l1, af, dp, nullptr, m_row);
                float ce_b = backward_sample(x_row, y_row, m_row, T_eff, inv_sm, reg_w, w, G);
                if (sw > 0.0f) {
                    ce_total += ce_b / static_cast<float>(std::max(1, sample_mask));
                    pos_cnt += 1;
                }
                af_total += af;
                depth_total += dp;
            }
        }

        // AVX2 thread-gradient reduction into t_grads[0]
        float* G0 = t_grads[0].data();
        for (int th = 1; th < n_threads; ++th) {
            const float* Gt = t_grads[th].data();
            int i = 0;
            for (; i + 8 <= N_PARAMS; i += 8) {
                _mm256_storeu_ps(G0 + i, _mm256_add_ps(_mm256_loadu_ps(G0 + i), _mm256_loadu_ps(Gt + i)));
            }
            for (; i < N_PARAMS; ++i) G0[i] += Gt[i];
        }

        // Reference Policy KL/Anchor regularization: G0 += beta_kl * (params - ref_params)
        if (beta_kl > 0.0f) {
            __m256 vb = _mm256_set1_ps(beta_kl);
            int i = 0;
            for (; i + 8 <= N_PARAMS; i += 8) {
                __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(params.data() + i), _mm256_loadu_ps(ref_params.data() + i));
                _mm256_storeu_ps(G0 + i, _mm256_fmadd_ps(vb, diff, _mm256_loadu_ps(G0 + i)));
            }
            for (; i < N_PARAMS; ++i) G0[i] += beta_kl * (params[i] - ref_params[i]);
        }

        orthogrok_step(G0, lr_muon, lr_adam, wd_circuit, wd_emb);

        float rho_m = 0.0f;
        for (int i = 0; i < L * H; ++i) rho_m += (1.0f - fast_sigmoid(params[Layout::rho_loop_b + i]));
        out_stats[0] = (pos_cnt > 0) ? (ce_total / static_cast<float>(pos_cnt)) : 0.0f;
        out_stats[1] = (af_total * inv_B) * static_cast<float>(E);
        out_stats[2] = depth_total * inv_B;
        out_stats[3] = rho_m / static_cast<float>(L * H);
    }
};

} // namespace loom

// ---------------- C ABI Exports for Python ctypes ----------------
extern "C" {

void* loom_create(uint32_t seed, int threads) { return new loom::Engine(seed, threads); }
void loom_destroy(void* ptr) { delete static_cast<loom::Engine*>(ptr); }
int loom_n_params() { return loom::Layout::TOTAL; }

void loom_train_step(void* ptr, const int32_t* bx, const int32_t* by, const uint8_t* bm,
                     int B, int T, float lr_muon, float lr_adam, float wd_circuit, float wd_emb,
                     float* out_stats) {
    static_cast<loom::Engine*>(ptr)->train_step(bx, by, bm, B, T, lr_muon, lr_adam, wd_circuit, wd_emb, out_stats);
}

void loom_snapshot_ref(void* ptr, int sync_params_to_ema) {
    static_cast<loom::Engine*>(ptr)->snapshot_ref(sync_params_to_ema != 0);
}

void loom_eval_exact_mask(void* ptr, const int32_t* bx, const int32_t* by, const uint8_t* bm,
                          int B, int T, int use_ema, uint8_t* out_ok) {
    static_cast<loom::Engine*>(ptr)->eval_exact_mask(bx, by, bm, B, T, use_ema != 0, out_ok);
}

void loom_sample_rollouts(void* ptr, const int32_t* prompts, const int32_t* p_lens, int B, int p_stride,
                          int G, int max_new, int eos_id, float temp, uint32_t seed,
                          int32_t* out_ids, int32_t* out_lens) {
    static_cast<loom::Engine*>(ptr)->sample_rollouts(prompts, p_lens, B, p_stride, G, max_new, eos_id, temp, seed, out_ids, out_lens);
}

void loom_posttrain_step(void* ptr, const int32_t* bx, const int32_t* by, const uint8_t* bm,
                         const float* sample_weights, int B, int T,
                         float lr_muon, float lr_adam, float wd_circuit, float wd_emb, float beta_kl,
                         float* out_stats) {
    static_cast<loom::Engine*>(ptr)->posttrain_step(bx, by, bm, sample_weights, B, T, lr_muon, lr_adam, wd_circuit, wd_emb, beta_kl, out_stats);
}

void loom_eval_diag(void* ptr, const int32_t* bx, const int32_t* by, const uint8_t* bm,
                    int B, int T, int collect_diag, int use_ema, loom::DiagResult* out) {
    static_cast<loom::Engine*>(ptr)->eval_diag(bx, by, bm, B, T, collect_diag != 0, use_ema != 0, out);
}

int loom_generate(void* ptr, const int32_t* prompt, int p_len, int32_t* out_ids, int max_new, int eos_id, int use_ema) {
    return static_cast<loom::Engine*>(ptr)->generate(prompt, p_len, out_ids, max_new, eos_id, use_ema != 0);
}

float* loom_params_ptr(void* ptr)   { return static_cast<loom::Engine*>(ptr)->params.data(); }
float* loom_ema_ptr(void* ptr)      { return static_cast<loom::Engine*>(ptr)->ema_params.data(); }
float* loom_grok_ptr(void* ptr)     { return static_cast<loom::Engine*>(ptr)->grok_ema.data(); }
float* loom_opt_m_ptr(void* ptr)    { return static_cast<loom::Engine*>(ptr)->opt_m.data(); }
float* loom_opt_v_ptr(void* ptr)    { return static_cast<loom::Engine*>(ptr)->opt_v.data(); }
float* loom_route_bal_ptr(void* ptr){ return &static_cast<loom::Engine*>(ptr)->route_bal[0][0]; }
int    loom_get_step(void* ptr)     { return static_cast<loom::Engine*>(ptr)->opt_step; }
float  loom_get_lam(void* ptr)      { return static_cast<loom::Engine*>(ptr)->lambda_l1; }
void   loom_set_state(void* ptr, int step, float lam) {
    auto* e = static_cast<loom::Engine*>(ptr);
    e->opt_step = step;
    e->lambda_l1 = lam;
}

void loom_get_custom_stats(void* ptr, int use_ema, float* out_buf) {
    // Packs 66 floats: tau(3), gamma(3), omega(3), kappa(3), dot(4), dist(4), rho_sm(4), quad(4),
    // v_res(10 = L1..L5 x H0..H1), mhc_mix(6), mhc_read(6), rho_sp(4), rho_mc(4), margin(4), sink(4)
    auto* e = static_cast<loom::Engine*>(ptr);
    const float* P = use_ema ? e->ema_params.data() : e->params.data();
    auto stat3 = [&](int off, int n, bool sp, int dst) {
        float mn = 1e30f, mx = -1e30f, sm = 0.0f;
        for (int i = 0; i < n; ++i) {
            float v = sp ? loom::fast_softplus(P[off + i]) : P[off + i];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            sm += v;
        }
        out_buf[dst] = mn; out_buf[dst + 1] = sm / n; out_buf[dst + 2] = mx;
    };
    stat3(loom::Layout::sh_tau,   loom::M, false, 0);
    stat3(loom::Layout::sh_gamma, loom::M, false, 3);
    stat3(loom::Layout::sh_omega, loom::M, false, 6);
    stat3(loom::Layout::sh_kappa, loom::M, true,  9);
    for (int blk = 0; blk < loom::N_ATTN; ++blk) {
        for (int h = 0; h < loom::H; ++h) {
            float ds = 0, dists = 0, r_sm = 0, r_sp = 0, r_mc = 0, qd = 0, mg = 0;
            int cnt = 0;
            for (int l = blk; l < loom::L; l += loom::N_ATTN) {
                ds    += P[loom::Layout::dot_loop_b + l * loom::H + h];
                dists += loom::fast_softplus(P[loom::Layout::dist_loop_b + l * loom::H + h]);
                float w_mc = loom::fast_sigmoid(P[loom::Layout::rho_loop_b + l * loom::H + h]);
                r_sm += (1.0f - w_mc);
                r_sp += 0.0f;
                r_mc += w_mc;
                qd   += loom::fast_sigmoid(P[loom::Layout::sparse_quad + l * loom::H + h]);
                mg   += loom::fast_softplus(P[loom::Layout::sparse_margin + l * loom::H + h]) + 0.1f;
                cnt++;
            }
            int slot = blk * loom::H + h;
            out_buf[12 + slot] = ds / cnt;
            out_buf[16 + slot] = dists / cnt;
            out_buf[20 + slot] = r_sm / cnt;
            out_buf[24 + slot] = qd / cnt;
            out_buf[50 + slot] = r_sp / cnt;
            out_buf[54 + slot] = r_mc / cnt;
            out_buf[58 + slot] = mg / cnt;
        }
    }
    for (int l = 1; l < loom::L; ++l) {
        for (int h = 0; h < loom::H; ++h) {
            out_buf[28 + (l - 1) * loom::H + h] = loom::fast_sigmoid(P[loom::Layout::v_res_logit + l * loom::H + h]);
        }
    }
    for (int l = 0; l < loom::L; ++l) {
        out_buf[38 + l] = loom::fast_sigmoid(P[loom::Layout::mhc_mix + l]);
        out_buf[44 + l] = loom::fast_sigmoid(P[loom::Layout::mhc_read + l]);
    }
}

void loom_probe_sample(void* h, const int32_t* x_ids, int T, int use_ema,
                       float* out_s0, float* out_s1, float* out_hcand,
                       float* out_stm, float* out_roles, float* out_fw,
                       int32_t* out_exp) {
    auto* e = static_cast<loom::Engine*>(h);
    if (T <= 0 || T > loom::MAX_T) return;
    const float* P = use_ema ? e->ema_params.data() : e->params.data();
    auto& w = e->ws[0];
    std::memset(w.exp_cnt, 0, sizeof(w.exp_cnt));
    float l1 = 0.0f, af = 0.0f, depth = 0.0f;
    e->pack_weights(P);
    e->forward_sample(x_ids, T, w, l1, af, depth, P, nullptr);
    for (int l = 0; l < loom::L; ++l) {
        const auto& tp = w.tape[l];
        double pf_s = 0.0, pa_s = 0.0, pb_s = 0.0, ent_s = 0.0;
        int n70 = 0, n90 = 0, ntot = T * loom::K_ACT;
        double lam_s = 0.0, bet_s = 0.0;
        for (int t = 0; t < T; ++t) {
            if (out_s0)    std::memcpy(out_s0    + (l * T + t) * loom::D,    tp.s0_out[t],   sizeof(float) * loom::D);
            if (out_s1)    std::memcpy(out_s1    + (l * T + t) * loom::D,    tp.s1_out[t],   sizeof(float) * loom::D);
            if (out_hcand) std::memcpy(out_hcand + (l * T + t) * loom::D,    tp.h_cand[t],   sizeof(float) * loom::D);
            if (out_stm)   std::memcpy(out_stm   + (l * T + t) * loom::FW_D, tp.fw_m_stm[t], sizeof(float) * loom::FW_D);
            lam_s += tp.fw_lam[t];
            bet_s += tp.fw_bet[t];
            for (int a = 0; a < loom::K_ACT; ++a) {
                float pf = loom::f16_to_f32(tp.na_pf[t][a]), pa = loom::f16_to_f32(tp.na_pa[t][a]), pb = loom::f16_to_f32(tp.na_pb[t][a]);
                pf_s += pf; pa_s += pa; pb_s += pb;
                float mx = std::max(pf, std::max(pa, pb));
                if (mx > 0.7f) n70++;
                if (mx > 0.9f) n90++;
                auto hbit = [](float p) { return (p > 1e-7f) ? -p * std::log2(p) : 0.0; };
                ent_s += hbit(pf) + hbit(pa) + hbit(pb);
            }
        }
        if (out_roles) {
            out_roles[l * 6 + 0] = static_cast<float>(pf_s / ntot);
            out_roles[l * 6 + 1] = static_cast<float>(pa_s / ntot);
            out_roles[l * 6 + 2] = static_cast<float>(pb_s / ntot);
            out_roles[l * 6 + 3] = static_cast<float>(n70) / ntot;
            out_roles[l * 6 + 4] = static_cast<float>(n90) / ntot;
            out_roles[l * 6 + 5] = static_cast<float>(ent_s / ntot);
        }
        if (out_fw) {
            out_fw[l * 2 + 0] = static_cast<float>(lam_s / T);
            out_fw[l * 2 + 1] = static_cast<float>(bet_s / T);
        }
        if (out_exp) {
            for (int ex = 0; ex < loom::E; ++ex) out_exp[l * loom::E + ex] = w.exp_cnt[l][ex];
        }
    }
}

void loom_grid_probe(void* h, const int32_t* x_ids, int T, int use_ema,
                     float* out_h_loop,   // [L, T, D] tp.h_out_l
                     float* out_h_final,  // [T, D]    w.h_final
                     float* out_power,    // [L, 7]: ||h_in||, ||attn_d||, ||ffn_s0||, ||ffn_s1||, ||in_gate*x0||, ||s0_out||, ||s1_out||
                     float* out_wexit,    // [L]       mean w_exit
                     float* out_mixw,     // [L, L]    tp.mix_w
                     int32_t* out_top_e)  // [L, T, K_TOP]
{
    auto* e = static_cast<loom::Engine*>(h);
    if (T <= 0 || T > loom::MAX_T) return;
    const float* P = use_ema ? e->ema_params.data() : e->params.data();
    auto& w = e->ws[0];
    std::memset(w.exp_cnt, 0, sizeof(w.exp_cnt));
    float l1 = 0.0f, af = 0.0f, depth = 0.0f;
    e->pack_weights(P);
    e->forward_sample(x_ids, T, w, l1, af, depth, P, nullptr);
    if (out_h_final) {
        for (int t = 0; t < T; ++t) std::memcpy(out_h_final + t * loom::D, w.h_final[t], sizeof(float) * loom::D);
    }
    auto l2 = [](const float* v) {
        float s = 0.0f;
        for (int i = 0; i < loom::D; ++i) s += v[i] * v[i];
        return std::sqrt(s + 1e-12f);
    };
    for (int l = 0; l < loom::L; ++l) {
        const auto& tp = w.tape[l];
        double p_hin = 0, p_attn = 0, p_ffn0 = 0, p_ffn1 = 0, p_ig = 0, p_s0 = 0, p_s1 = 0, we_s = 0;
        float ig = std::abs(P[loom::Layout::in_gate + l]);
        for (int t = 0; t < T; ++t) {
            if (out_h_loop) std::memcpy(out_h_loop + (l * T + t) * loom::D, tp.h_out_l[t], sizeof(float) * loom::D);
            if (out_top_e) {
                for (int s = 0; s < loom::K_TOP; ++s) out_top_e[(l * T + t) * loom::K_TOP + s] = tp.top_idx[t][s];
            }
            float attn_d[loom::D], ffn0_d[loom::D];
            for (int i = 0; i < loom::D; ++i) {
                attn_d[i] = tp.h_mid[t][i] - tp.h_in[t][i];
                ffn0_d[i] = tp.blk_delta[t][i] - attn_d[i];
            }
            p_hin  += l2(tp.h_in[t]);
            p_attn += l2(attn_d);
            p_ffn0 += l2(ffn0_d);
            p_ffn1 += l2(tp.blk_delta_d[t]);
            p_ig   += ig * l2(w.x0[t]);
            p_s0   += l2(tp.s0_out[t]);
            p_s1   += l2(tp.s1_out[t]);
            we_s   += tp.w_exit[t];
        }
        if (out_power) {
            out_power[l * 7 + 0] = static_cast<float>(p_hin  / T);
            out_power[l * 7 + 1] = static_cast<float>(p_attn / T);
            out_power[l * 7 + 2] = static_cast<float>(p_ffn0 / T);
            out_power[l * 7 + 3] = static_cast<float>(p_ffn1 / T);
            out_power[l * 7 + 4] = static_cast<float>(p_ig   / T);
            out_power[l * 7 + 5] = static_cast<float>(p_s0   / T);
            out_power[l * 7 + 6] = static_cast<float>(p_s1   / T);
        }
        if (out_wexit) out_wexit[l] = static_cast<float>(we_s / T);
        if (out_mixw) {
            for (int j = 0; j < loom::L; ++j) out_mixw[l * loom::L + j] = (j <= l) ? tp.mix_w[j] : 0.0f;
        }
    }
}

void loom_attn_probe(void* h, const int32_t* x_ids, int T, int use_ema,
                     float* out_aw,      // [L, H, T, T] blended causal attention weights
                     float* out_h_mid,   // [L, T, D]    post-Attention, pre-FFN state
                     float* out_h_out)   // [L, T, D]    post-FFN loop output tp.h_out_l
{
    auto* e = static_cast<loom::Engine*>(h);
    if (T <= 0 || T > loom::MAX_T) return;
    const float* P = use_ema ? e->ema_params.data() : e->params.data();
    auto& w = e->ws[0];
    std::memset(w.exp_cnt, 0, sizeof(w.exp_cnt));
    float l1 = 0.0f, af = 0.0f, depth = 0.0f;
    e->pack_weights(P);
    e->forward_sample(x_ids, T, w, l1, af, depth, P, nullptr);
    for (int l = 0; l < loom::L; ++l) {
        const auto& tp = w.tape[l];
        if (out_aw) {
            for (int hh = 0; hh < loom::H; ++hh) {
                for (int i = 0; i < T; ++i) {
                    float w_mc = tp.dyn_w_mc[hh][i];
                    float w_sm = 1.0f - w_mc;
                    float inv_mc = 1.0f / (tp.mc_sum[hh][i] + 1e-8f);
                    const float* psm = w.attn_psm(l, hh, i, T);
                    const float* rmc = w.attn_rmc(l, hh, i, T);
                    float* dst = out_aw + ((l * loom::H + hh) * T + i) * T;
                    for (int j = 0; j <= i; ++j) dst[j] = w_sm * psm[j] + (w_mc * inv_mc) * rmc[j];
                    for (int j = i + 1; j < T; ++j) dst[j] = 0.0f;
                }
            }
        }
        if (out_h_mid) {
            for (int t = 0; t < T; ++t) std::memcpy(out_h_mid + (l * T + t) * loom::D, tp.h_mid[t], sizeof(float) * loom::D);
        }
        if (out_h_out) {
            for (int t = 0; t < T; ++t) std::memcpy(out_h_out + (l * T + t) * loom::D, tp.h_out_l[t], sizeof(float) * loom::D);
        }
    }
}

} // extern "C"
