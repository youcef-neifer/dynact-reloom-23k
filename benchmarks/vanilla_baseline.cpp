// Fair Apples-to-Apples 23,424-param Vanilla Llama-Style Transformer Baseline (C++26 AVX2/FMA + OpenMP)
// Architecture: 2 layers, D=32, H=2 (DH=16), RoPE, Pre-RMSNorm, Standard Causal Softmax Attn, SwiGLU (D_FF=64), Tied Emb, AdamW + EMA
// Compile: g++-14 -std=c++26 -O3 -march=native -ffast-math -fopenmp -shared -fPIC vanilla_baseline.cpp -o _vanilla_backend.so

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace van {

inline constexpr int V = 87;
inline constexpr int D = 32;
inline constexpr int H = 2;
inline constexpr int DH = D / H;   // 16
inline constexpr int NL = 2;       // 2 independent layers -> 23,424 params (144 MORE than custom 23,280!)
inline constexpr int DFF = 64;     // Standard 2*D SwiGLU
inline constexpr int MAX_T = 128;
inline constexpr float INV_SQRT_DH = 0.25f;
inline constexpr float RMS_EPS = 1e-6f;

struct Layout {
    static constexpr int tok_emb = 0;
    static constexpr int norm_f  = tok_emb + V * D;
    // Per layer: norm1(D), w_qkv(3*D*D), w_o(D*D), norm2(D), w_gate(DFF*D), w_up(DFF*D), w_down(D*DFF)
    static constexpr int L_NORM1 = 0;
    static constexpr int L_WQKV  = L_NORM1 + D;
    static constexpr int L_WO    = L_WQKV + 3 * D * D;
    static constexpr int L_NORM2 = L_WO + D * D;
    static constexpr int L_WGATE = L_NORM2 + D;
    static constexpr int L_WUP   = L_WGATE + DFF * D;
    static constexpr int L_WDOWN = L_WUP + DFF * D;
    static constexpr int L_STRIDE = L_WDOWN + D * DFF;
    static constexpr int layers  = norm_f + D;
    static constexpr int TOTAL   = layers + NL * L_STRIDE;
};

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

inline float dot32(const float* __restrict a, const float* __restrict b) noexcept {
    __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b));
    __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(a + 8), _mm256_loadu_ps(b + 8));
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 16), _mm256_loadu_ps(b + 16), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 24), _mm256_loadu_ps(b + 24), s1);
    return hsum256(_mm256_add_ps(s0, s1));
}

inline float dot16(const float* __restrict a, const float* __restrict b) noexcept {
    __m256 s = _mm256_mul_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b));
    s = _mm256_fmadd_ps(_mm256_loadu_ps(a + 8), _mm256_loadu_ps(b + 8), s);
    return hsum256(s);
}

inline float dot64(const float* __restrict a, const float* __restrict b) noexcept {
    __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b));
    __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(a + 8), _mm256_loadu_ps(b + 8));
    for (int k = 16; k < 64; k += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), s1);
    }
    return hsum256(_mm256_add_ps(s0, s1));
}

inline void axpy32(float* __restrict y, const float* __restrict x, float s) noexcept {
    __m256 vs = _mm256_set1_ps(s);
    for (int k = 0; k < 32; k += 8)
        _mm256_storeu_ps(y + k, _mm256_fmadd_ps(_mm256_loadu_ps(x + k), vs, _mm256_loadu_ps(y + k)));
}

inline void axpy64(float* __restrict y, const float* __restrict x, float s) noexcept {
    __m256 vs = _mm256_set1_ps(s);
    for (int k = 0; k < 64; k += 8)
        _mm256_storeu_ps(y + k, _mm256_fmadd_ps(_mm256_loadu_ps(x + k), vs, _mm256_loadu_ps(y + k)));
}

inline void rmsnorm_fwd32(const float* __restrict x, const float* __restrict w,
                          float* __restrict out, float& inv_rms) noexcept {
    float ms = dot32(x, x) * (1.0f / 32.0f);
    inv_rms = 1.0f / std::sqrt(ms + RMS_EPS);
    __m256 vi = _mm256_set1_ps(inv_rms);
    for (int k = 0; k < 32; k += 8) {
        __m256 vx = _mm256_loadu_ps(x + k);
        __m256 vw = _mm256_loadu_ps(w + k);
        _mm256_storeu_ps(out + k, _mm256_mul_ps(_mm256_mul_ps(vx, vi), vw));
    }
}

inline void rmsnorm_bwd32(const float* __restrict x, const float* __restrict w,
                          const float* __restrict dout, float inv_rms,
                          float* __restrict dx, float* __restrict dw) noexcept {
    float c = 0.0f;
    for (int k = 0; k < 32; ++k) {
        float xn = x[k] * inv_rms;
        dw[k] += dout[k] * xn;
        c += dout[k] * w[k] * xn;
    }
    c *= (1.0f / 32.0f);
    for (int k = 0; k < 32; ++k) {
        float xn = x[k] * inv_rms;
        dx[k] += inv_rms * (dout[k] * w[k] - xn * c);
    }
}

inline float sigmoid_f(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }

struct LayerTape {
    alignas(32) float h_in[MAX_T][D];
    alignas(32) float n1[MAX_T][D];
    float n1_inv[MAX_T];
    alignas(32) float q_rot[H][MAX_T][DH];
    alignas(32) float k_rot[H][MAX_T][DH];
    alignas(32) float v_mat[H][MAX_T][DH];
    alignas(32) float psm[H][MAX_T][MAX_T];
    alignas(32) float attn_v[MAX_T][D];
    alignas(32) float h_mid[MAX_T][D];
    alignas(32) float n2[MAX_T][D];
    float n2_inv[MAX_T];
    alignas(32) float gate_pre[MAX_T][DFF];
    alignas(32) float gate_sig[MAX_T][DFF];
    alignas(32) float up_val[MAX_T][DFF];
    alignas(32) float ff_hid[MAX_T][DFF];
};

struct Workspace {
    LayerTape tape[NL];
    alignas(32) float h_final[MAX_T][D];
    alignas(32) float nf_out[MAX_T][D];
    float nf_inv[MAX_T];
    alignas(32) float logits[MAX_T][V];
    alignas(32) float probs[MAX_T][V];

    // Backward buffers
    alignas(32) float dh[MAX_T][D];
    alignas(32) float dn2[MAX_T][D];
    alignas(32) float d_attn[MAX_T][D];
    alignas(32) float dq_rot[H][MAX_T][DH];
    alignas(32) float dk_rot[H][MAX_T][DH];
    alignas(32) float dv_mat[H][MAX_T][DH];
    alignas(32) float dn1[MAX_T][D];
};

struct Engine {
    static constexpr int N_PARAMS = Layout::TOTAL;
    int n_threads;
    int opt_step = 0;
    float rope_cos[MAX_T][DH / 2];
    float rope_sin[MAX_T][DH / 2];

    std::vector<float> params, ema_params, opt_m, opt_v;
    std::vector<Workspace> ws;
    std::vector<std::vector<float>> t_grads;

    Engine(uint32_t seed, int threads) : n_threads(std::max(1, threads)) {
        for (int t = 0; t < MAX_T; ++t) {
            for (int p = 0; p < DH / 2; ++p) {
                float freq = std::pow(10000.0f, -2.0f * p / static_cast<float>(DH));
                float ang = t * freq;
                rope_cos[t][p] = std::cos(ang);
                rope_sin[t][p] = std::sin(ang);
            }
        }
        params.assign(N_PARAMS, 0.0f);
        ema_params.assign(N_PARAMS, 0.0f);
        opt_m.assign(N_PARAMS, 0.0f);
        opt_v.assign(N_PARAMS, 0.0f);
        ws.resize(n_threads);
        t_grads.resize(n_threads, std::vector<float>(N_PARAMS, 0.0f));

        std::mt19937 rng(seed);
        auto randn = [&](int off, int n, float stdv) {
            std::normal_distribution<float> dist(0.0f, stdv);
            for (int i = 0; i < n; ++i) params[off + i] = dist(rng);
        };
        auto fill = [&](int off, int n, float v) {
            for (int i = 0; i < n; ++i) params[off + i] = v;
        };

        randn(Layout::tok_emb, V * D, 0.04f);
        fill(Layout::norm_f, D, 1.0f);
        float s_in = 1.0f / std::sqrt(static_cast<float>(D));
        float s_out = s_in / std::sqrt(2.0f * NL);
        float s_ff_out = (1.0f / std::sqrt(static_cast<float>(DFF))) / std::sqrt(2.0f * NL);
        for (int l = 0; l < NL; ++l) {
            int base = Layout::layers + l * Layout::L_STRIDE;
            fill(base + Layout::L_NORM1, D, 1.0f);
            randn(base + Layout::L_WQKV, 3 * D * D, s_in);
            randn(base + Layout::L_WO, D * D, s_out);
            fill(base + Layout::L_NORM2, D, 1.0f);
            randn(base + Layout::L_WGATE, DFF * D, s_in);
            randn(base + Layout::L_WUP, DFF * D, s_in);
            randn(base + Layout::L_WDOWN, D * DFF, s_ff_out);
        }
        ema_params = params;
    }

    void forward_sample(const int32_t* x, int T, Workspace& w, const float* P) const {
        alignas(32) float h_cur[MAX_T][D];
        const float* emb = P + Layout::tok_emb;
        for (int t = 0; t < T; ++t) {
            std::memcpy(h_cur[t], emb + x[t] * D, sizeof(float) * D);
        }

        for (int l = 0; l < NL; ++l) {
            int base = Layout::layers + l * Layout::L_STRIDE;
            LayerTape& tp = w.tape[l];
            const float* n1_w = P + base + Layout::L_NORM1;
            const float* w_qkv = P + base + Layout::L_WQKV;
            const float* w_o = P + base + Layout::L_WO;
            const float* n2_w = P + base + Layout::L_NORM2;
            const float* w_gate = P + base + Layout::L_WGATE;
            const float* w_up = P + base + Layout::L_WUP;
            const float* w_down = P + base + Layout::L_WDOWN;

            for (int t = 0; t < T; ++t) {
                std::memcpy(tp.h_in[t], h_cur[t], sizeof(float) * D);
                rmsnorm_fwd32(h_cur[t], n1_w, tp.n1[t], tp.n1_inv[t]);

                alignas(32) float qkv[3 * D];
                for (int r = 0; r < 3 * D; ++r) qkv[r] = dot32(w_qkv + r * D, tp.n1[t]);
                for (int h = 0; h < H; ++h) {
                    const float* q = qkv + h * DH;
                    const float* k = qkv + D + h * DH;
                    const float* v = qkv + 2 * D + h * DH;
                    for (int p = 0; p < DH / 2; ++p) {
                        float cs = rope_cos[t][p], sn = rope_sin[t][p];
                        tp.q_rot[h][t][2 * p]     = q[2 * p] * cs - q[2 * p + 1] * sn;
                        tp.q_rot[h][t][2 * p + 1] = q[2 * p] * sn + q[2 * p + 1] * cs;
                        tp.k_rot[h][t][2 * p]     = k[2 * p] * cs - k[2 * p + 1] * sn;
                        tp.k_rot[h][t][2 * p + 1] = k[2 * p] * sn + k[2 * p + 1] * cs;
                    }
                    std::memcpy(tp.v_mat[h][t], v, sizeof(float) * DH);
                }
            }

            // Standard Causal Softmax Attention
            for (int h = 0; h < H; ++h) {
                for (int i = 0; i < T; ++i) {
                    float sc[MAX_T];
                    float mx = -1e30f;
                    for (int j = 0; j <= i; ++j) {
                        float s = dot16(tp.q_rot[h][i], tp.k_rot[h][j]) * INV_SQRT_DH;
                        sc[j] = s;
                        if (s > mx) mx = s;
                    }
                    float sm = 0.0f;
                    for (int j = 0; j <= i; ++j) {
                        float e = std::exp(sc[j] - mx);
                        tp.psm[h][i][j] = e;
                        sm += e;
                    }
                    float inv = 1.0f / sm;
                    alignas(32) float acc[DH] = {};
                    for (int j = 0; j <= i; ++j) {
                        float p = tp.psm[h][i][j] * inv;
                        tp.psm[h][i][j] = p;
                        for (int k = 0; k < DH; ++k) acc[k] += p * tp.v_mat[h][j][k];
                    }
                    std::memcpy(tp.attn_v[i] + h * DH, acc, sizeof(float) * DH);
                }
            }

            // Output proj + Residual + Pre-RMSNorm2 + SwiGLU MLP + Residual
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < D; ++r) {
                    tp.h_mid[t][r] = tp.h_in[t][r] + dot32(w_o + r * D, tp.attn_v[t]);
                }
                rmsnorm_fwd32(tp.h_mid[t], n2_w, tp.n2[t], tp.n2_inv[t]);
                for (int m = 0; m < DFF; ++m) {
                    float g = dot32(w_gate + m * D, tp.n2[t]);
                    float u = dot32(w_up + m * D, tp.n2[t]);
                    float sg = sigmoid_f(g);
                    tp.gate_pre[t][m] = g;
                    tp.gate_sig[t][m] = sg;
                    tp.up_val[t][m] = u;
                    tp.ff_hid[t][m] = (g * sg) * u;
                }
                for (int r = 0; r < D; ++r) {
                    h_cur[t][r] = tp.h_mid[t][r] + dot64(w_down + r * DFF, tp.ff_hid[t]);
                }
            }
        }

        const float* nf_w = P + Layout::norm_f;
        for (int t = 0; t < T; ++t) {
            std::memcpy(w.h_final[t], h_cur[t], sizeof(float) * D);
            rmsnorm_fwd32(h_cur[t], nf_w, w.nf_out[t], w.nf_inv[t]);
            float mx = -1e30f;
            for (int v = 0; v < V; ++v) {
                float lg = dot32(emb + v * D, w.nf_out[t]);
                w.logits[t][v] = lg;
                if (lg > mx) mx = lg;
            }
            float sm = 0.0f;
            for (int v = 0; v < V; ++v) {
                float e = std::exp(w.logits[t][v] - mx);
                w.probs[t][v] = e;
                sm += e;
            }
            float inv = 1.0f / sm;
            for (int v = 0; v < V; ++v) w.probs[t][v] *= inv;
        }
    }

    float backward_sample(const int32_t* x, const int32_t* y, const uint8_t* m,
                          int T, float inv_sm, Workspace& w, float* G) const {
        const float* P = params.data();
        const float* emb = P + Layout::tok_emb;
        float* g_emb = G + Layout::tok_emb;
        float ce = 0.0f;

        for (int t = 0; t < T; ++t) std::memset(w.dh[t], 0, sizeof(float) * D);
        for (int t = 0; t < T; ++t) {
            if (!m[t]) continue;
            int yt = y[t];
            ce -= std::log(std::max(w.probs[t][yt], 1e-12f));
            alignas(32) float dnf[D] = {};
            for (int v = 0; v < V; ++v) {
                float dl = (w.probs[t][v] - (v == yt ? 1.0f : 0.0f)) * inv_sm;
                axpy32(g_emb + v * D, w.nf_out[t], dl);
                axpy32(dnf, emb + v * D, dl);
            }
            rmsnorm_bwd32(w.h_final[t], P + Layout::norm_f, dnf, w.nf_inv[t], w.dh[t], G + Layout::norm_f);
        }

        for (int l = NL - 1; l >= 0; --l) {
            int base = Layout::layers + l * Layout::L_STRIDE;
            const LayerTape& tp = w.tape[l];
            const float* n1_w = P + base + Layout::L_NORM1;
            const float* w_qkv = P + base + Layout::L_WQKV;
            const float* w_o = P + base + Layout::L_WO;
            const float* n2_w = P + base + Layout::L_NORM2;
            const float* w_gate = P + base + Layout::L_WGATE;
            const float* w_up = P + base + Layout::L_WUP;
            const float* w_down = P + base + Layout::L_WDOWN;

            float* gn1_w = G + base + Layout::L_NORM1;
            float* gw_qkv = G + base + Layout::L_WQKV;
            float* gw_o = G + base + Layout::L_WO;
            float* gn2_w = G + base + Layout::L_NORM2;
            float* gw_gate = G + base + Layout::L_WGATE;
            float* gw_up = G + base + Layout::L_WUP;
            float* gw_down = G + base + Layout::L_WDOWN;

            // SwiGLU MLP backward
            for (int t = 0; t < T; ++t) {
                alignas(32) float d_ff[DFF] = {};
                for (int r = 0; r < D; ++r) {
                    float dhr = w.dh[t][r];
                    axpy64(gw_down + r * DFF, tp.ff_hid[t], dhr);
                    axpy64(d_ff, w_down + r * DFF, dhr);
                }
                std::memset(w.dn2[t], 0, sizeof(float) * D);
                for (int m_i = 0; m_i < DFF; ++m_i) {
                    float df = d_ff[m_i];
                    float g = tp.gate_pre[t][m_i];
                    float sg = tp.gate_sig[t][m_i];
                    float u = tp.up_val[t][m_i];
                    float du = df * (g * sg);
                    float dg = df * u * sg * (1.0f + g * (1.0f - sg));
                    axpy32(gw_up + m_i * D, tp.n2[t], du);
                    axpy32(gw_gate + m_i * D, tp.n2[t], dg);
                    axpy32(w.dn2[t], w_up + m_i * D, du);
                    axpy32(w.dn2[t], w_gate + m_i * D, dg);
                }
                rmsnorm_bwd32(tp.h_mid[t], n2_w, w.dn2[t], tp.n2_inv[t], w.dh[t], gn2_w);

                // Output proj backward
                std::memset(w.d_attn[t], 0, sizeof(float) * D);
                for (int r = 0; r < D; ++r) {
                    float dhr = w.dh[t][r];
                    axpy32(gw_o + r * D, tp.attn_v[t], dhr);
                    axpy32(w.d_attn[t], w_o + r * D, dhr);
                }
            }

            // Softmax Attention backward
            for (int h = 0; h < H; ++h) {
                for (int t = 0; t < T; ++t) {
                    std::memset(w.dq_rot[h][t], 0, sizeof(float) * DH);
                    std::memset(w.dk_rot[h][t], 0, sizeof(float) * DH);
                    std::memset(w.dv_mat[h][t], 0, sizeof(float) * DH);
                }
            }
            for (int h = 0; h < H; ++h) {
                for (int i = 0; i < T; ++i) {
                    const float* dout = w.d_attn[i] + h * DH;
                    float da[MAX_T];
                    float dot_p = 0.0f;
                    for (int j = 0; j <= i; ++j) {
                        float d = dot16(dout, tp.v_mat[h][j]);
                        da[j] = d;
                        float p = tp.psm[h][i][j];
                        dot_p += d * p;
                        for (int k = 0; k < DH; ++k) w.dv_mat[h][j][k] += p * dout[k];
                    }
                    for (int j = 0; j <= i; ++j) {
                        float d_sc = tp.psm[h][i][j] * (da[j] - dot_p) * INV_SQRT_DH;
                        for (int k = 0; k < DH; ++k) {
                            w.dq_rot[h][i][k] += d_sc * tp.k_rot[h][j][k];
                            w.dk_rot[h][j][k] += d_sc * tp.q_rot[h][i][k];
                        }
                    }
                }
            }

            // RoPE + QKV + RMSNorm1 backward
            for (int t = 0; t < T; ++t) {
                alignas(32) float dqkv[3 * D];
                for (int h = 0; h < H; ++h) {
                    for (int p = 0; p < DH / 2; ++p) {
                        float cs = rope_cos[t][p], sn = rope_sin[t][p];
                        float dq0 = w.dq_rot[h][t][2 * p], dq1 = w.dq_rot[h][t][2 * p + 1];
                        dqkv[h * DH + 2 * p]     = dq0 * cs + dq1 * sn;
                        dqkv[h * DH + 2 * p + 1] = -dq0 * sn + dq1 * cs;
                        float dk0 = w.dk_rot[h][t][2 * p], dk1 = w.dk_rot[h][t][2 * p + 1];
                        dqkv[D + h * DH + 2 * p]     = dk0 * cs + dk1 * sn;
                        dqkv[D + h * DH + 2 * p + 1] = -dk0 * sn + dk1 * cs;
                    }
                    std::memcpy(dqkv + 2 * D + h * DH, w.dv_mat[h][t], sizeof(float) * DH);
                }
                std::memset(w.dn1[t], 0, sizeof(float) * D);
                for (int r = 0; r < 3 * D; ++r) {
                    float dr = dqkv[r];
                    axpy32(gw_qkv + r * D, tp.n1[t], dr);
                    axpy32(w.dn1[t], w_qkv + r * D, dr);
                }
                rmsnorm_bwd32(tp.h_in[t], n1_w, w.dn1[t], tp.n1_inv[t], w.dh[t], gn1_w);
            }
        }

        for (int t = 0; t < T; ++t) {
            axpy32(g_emb + x[t] * D, w.dh[t], 1.0f);
        }
        return ce;
    }

    float train_step(const int32_t* bx, const int32_t* by, const uint8_t* bm,
                     int B, int T, float lr, float wd) {
        float inv_B = 1.0f / static_cast<float>(B);
        float ce_tot = 0.0f;

        #pragma omp parallel num_threads(n_threads) reduction(+:ce_tot)
        {
            int tid = omp_get_thread_num();
            Workspace& w = ws[tid];
            float* G = t_grads[tid].data();
            std::memset(G, 0, sizeof(float) * N_PARAMS);

            #pragma omp for schedule(dynamic, 1)
            for (int b = 0; b < B; ++b) {
                const int32_t* xr = bx + b * T;
                const int32_t* yr = by + b * T;
                const uint8_t* mr = bm + b * T;
                int te = T;
                while (te > 1 && xr[te - 1] == 0) --te;
                int sm = 0;
                for (int t = 0; t < te; ++t) sm += mr[t];
                float inv_sm = inv_B / static_cast<float>(std::max(1, sm));
                forward_sample(xr, te, w, params.data());
                float ce_b = backward_sample(xr, yr, mr, te, inv_sm, w, G);
                ce_tot += ce_b / static_cast<float>(std::max(1, sm));
            }
        }

        float* G0 = t_grads[0].data();
        for (int th = 1; th < n_threads; ++th) {
            const float* Gt = t_grads[th].data();
            for (int i = 0; i < N_PARAMS; ++i) G0[i] += Gt[i];
        }

        // Standard AdamW with global grad-norm clip 1.0 + EMA
        double gn2 = 0.0;
        for (int i = 0; i < N_PARAMS; ++i) gn2 += static_cast<double>(G0[i]) * G0[i];
        float gn = std::sqrt(static_cast<float>(gn2));
        float clip = (gn > 1.0f) ? (1.0f / gn) : 1.0f;

        opt_step++;
        constexpr float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        float bc1 = 1.0f - std::pow(b1, static_cast<float>(opt_step));
        float bc2 = std::sqrt(1.0f - std::pow(b2, static_cast<float>(opt_step)));
        float ema_d = std::min(0.995f, 1.0f - 1.0f / static_cast<float>(opt_step + 10));
        float om_d = 1.0f - ema_d;

        for (int i = 0; i < N_PARAMS; ++i) {
            float g = G0[i] * clip;
            opt_m[i] = b1 * opt_m[i] + (1.0f - b1) * g;
            opt_v[i] = b2 * opt_v[i] + (1.0f - b2) * g * g;
            float u = (opt_m[i] / bc1) / (std::sqrt(opt_v[i]) / bc2 + eps);
            float w_decay = (i >= Layout::layers) ? (wd * params[i]) : (0.1f * wd * params[i]);
            params[i] -= lr * (u + w_decay);
            ema_params[i] = ema_d * ema_params[i] + om_d * params[i];
        }
        return ce_tot * inv_B;
    }

    void eval_batch(const int32_t* bx, const int32_t* by, const uint8_t* bm,
                    int B, int T, float* out_4) {
        float ok_c = 0, tot_c = 0, ok_e = 0, tot_e = 0;
        const float* P = ema_params.data();
        #pragma omp parallel num_threads(n_threads) reduction(+:ok_c, tot_c, ok_e, tot_e)
        {
            int tid = omp_get_thread_num();
            Workspace& w = ws[tid];
            #pragma omp for schedule(static)
            for (int b = 0; b < B; ++b) {
                const int32_t* xr = bx + b * T;
                const int32_t* yr = by + b * T;
                const uint8_t* mr = bm + b * T;
                int te = T;
                while (te > 1 && xr[te - 1] == 0) --te;
                forward_sample(xr, te, w, P);
                bool all_ok = true;
                for (int t = 0; t < te; ++t) {
                    if (!mr[t]) continue;
                    int pred = 0;
                    float best = w.logits[t][0];
                    for (int v = 1; v < V; ++v) {
                        if (w.logits[t][v] > best) { best = w.logits[t][v]; pred = v; }
                    }
                    tot_c += 1.0f;
                    if (pred == yr[t]) ok_c += 1.0f;
                    else all_ok = false;
                }
                tot_e += 1.0f;
                if (all_ok) ok_e += 1.0f;
            }
        }
        out_4[0] = ok_c; out_4[1] = tot_c; out_4[2] = ok_e; out_4[3] = tot_e;
    }
};

} // namespace van

extern "C" {
void* van_create(uint32_t seed, int threads) { return new van::Engine(seed, threads); }
void  van_destroy(void* p) { delete static_cast<van::Engine*>(p); }
int   van_n_params() { return van::Layout::TOTAL; }
float van_train_step(void* p, const int32_t* bx, const int32_t* by, const uint8_t* bm,
                     int B, int T, float lr, float wd) {
    return static_cast<van::Engine*>(p)->train_step(bx, by, bm, B, T, lr, wd);
}
void  van_eval_batch(void* p, const int32_t* bx, const int32_t* by, const uint8_t* bm,
                     int B, int T, float* out_4) {
    static_cast<van::Engine*>(p)->eval_batch(bx, by, bm, B, T, out_4);
}
}
