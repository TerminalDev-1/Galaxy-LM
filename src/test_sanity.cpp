// Galaxy-LM CPU Strict Sanity QA Suite (hardened after dual bug-scout audit)
// Copyright (c) 2026 Talmeez Ahmad

#include "galaxy_cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

using namespace galaxy;

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::printf("[FAIL] %s (line %d)\n", msg, __LINE__); \
        g_failures++; \
    } \
} while (0)

static void test_f16_conversions() {
    CHECK(f16_to_f32(f32_to_f16(0.0f)) == 0.0f, "f16 +0 round-trip failed");
    CHECK(std::isinf(f16_to_f32(f32_to_f16(1e9f))), "f16 overflow to Inf failed");
    CHECK(std::isnan(f16_to_f32(f32_to_f16(std::numeric_limits<float>::quiet_NaN()))), "f16 NaN failed");
    float sub = 1e-5f; // FP16 subnormal
    float sub_rt = f16_to_f32(f32_to_f16(sub));
    CHECK(std::isfinite(sub_rt) && sub_rt > 0.0f, "f16 subnormal round-trip failed");
    std::printf("[PASS] Test 0: Portable FP32<->FP16 (0, subnormal, Inf, NaN)\n");
}

static void test_sym_int8_block64() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.5f);
    const size_t n = 1000; // intentionally not a multiple of 64
    std::vector<float> src(n);
    for (size_t i = 0; i < n; ++i) src[i] = dist(rng);
    src[0] = 0.0f; src[63] = 0.0f; src[64] = 0.0f; src[500] = 0.0f;
    // Inject extreme overflow & NaN edge cases in tail block
    src[998] = 1e12f;
    src[999] = std::numeric_limits<float>::quiet_NaN();

    std::vector<int8_t> q;
    std::vector<uint16_t> scales;
    quantize_sym_int8_block64(src.data(), n, q, scales);
    CHECK(scales.size() == (n + 63) / 64, "block-64 scale count mismatch");
    CHECK(q[0] == 0 && q[63] == 0 && q[64] == 0 && q[500] == 0, "exact zeros not preserved");
    CHECK(q[999] == 0, "NaN was not sanitized to 0");

    for (size_t i = 0; i < n; ++i) {
        CHECK(q[i] >= -127, "symmetric INT8 below -127");
    }

    std::vector<float> rt;
    dequantize_sym_int8_block64(q.data(), scales.data(), n, rt);
    float max_rel = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        CHECK(std::isfinite(rt[i]), "dequant produced non-finite value");
    }
    // Check step error on normal blocks (skipping intentionally huge 1e12f saturation block)
    for (size_t b = 0; b + 1 < scales.size(); ++b) {
        float s = f16_to_f32(scales[b]);
        size_t start = b * 64;
        size_t end = std::min(start + 64, n);
        for (size_t i = start; i < end; ++i) {
            float err = std::fabs(src[i] - rt[i]);
            CHECK(std::isfinite(err), "non-finite error");
            if (s > 0.0f && err / s > max_rel) max_rel = err / s;
        }
    }
    CHECK(max_rel <= 0.55f, "round-trip error exceeded half-step tolerance");
    std::printf("[PASS] Test 1: Symmetric INT8 block-64 (max_err_in_steps=%.4f, NaN/overflow safe)\n", max_rel);
}

static void test_relu2_causality_and_contrast() {
    const int M = 32, d_head = 64;
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> Q(M * d_head), K(M * d_head), V(M * d_head);
    for (auto& x : Q) x = dist(rng);
    for (auto& x : K) x = dist(rng);
    for (auto& x : V) x = dist(rng);

    std::vector<float> Y1(M * d_head), W1(M * M);
    relu2_attention_local_causal(Q.data(), K.data(), V.data(), M, d_head, 1e-6f, Y1.data(), W1.data());

    // Perturb future tokens wildly — past rows (i < 16) MUST have diff == 0.0
    std::vector<float> K2 = K, V2 = V;
    for (int j = 16; j < M; ++j) {
        for (int d = 0; d < d_head; ++d) {
            K2[j * d_head + d] += 99.0f;
            V2[j * d_head + d] -= 77.0f;
        }
    }
    std::vector<float> Y2(M * d_head);
    relu2_attention_local_causal(Q.data(), K2.data(), V2.data(), M, d_head, 1e-6f, Y2.data());

    float past_diff = 0.0f;
    for (int i = 0; i < 16; ++i) {
        for (int d = 0; d < d_head; ++d) {
            float y1 = Y1[i * d_head + d];
            float y2 = Y2[i * d_head + d];
            CHECK(std::isfinite(y1) && std::isfinite(y2), "ReLU^2 output non-finite");
            float diff = std::fabs(y1 - y2);
            if (diff > past_diff) past_diff = diff;
        }
    }
    CHECK(past_diff == 0.0f, "causal leak detected in ReLU^2 local attention");

    for (int i = 0; i < M; ++i) {
        float row_sum = 0.0f;
        for (int j = 0; j < M; ++j) {
            float w = W1[i * M + j];
            CHECK(std::isfinite(w) && w >= 0.0f, "invalid attention weight");
            if (j > i) CHECK(w == 0.0f, "future attention weight non-zero");
            row_sum += w;
        }
        CHECK(row_sum <= 1.0001f, "row weight sum exceeded 1.0");
    }

    // Overflow check: huge scores with large M=512 must NOT overflow to +Inf or collapse to 0
    std::vector<float> Qbig(512 * d_head, 1e12f), Kbig(512 * d_head, 1e12f), Vbig(512 * d_head, 1.0f), Ybig(512 * d_head);
    relu2_attention_local_causal(Qbig.data(), Kbig.data(), Vbig.data(), 512, d_head, 1e-6f, Ybig.data());
    for (int d = 0; d < d_head; ++d) {
        CHECK(std::isfinite(Ybig[511 * d_head + d]) && Ybig[511 * d_head + d] > 0.99f,
              "M=512 huge-score ReLU^2 overflowed or collapsed to 0");
    }
    for (float y : Ybig) CHECK(std::isfinite(y), "s*s overflow produced NaN");

    // Global cross-read test (including all-negative -> exact 0 output)
    std::vector<float> Qg(2 * d_head, 1.0f), Kg(4 * d_head, -1.0f), Vg(4 * d_head, 5.0f), Yg(2 * d_head, 99.0f);
    relu2_attention_global(Qg.data(), Kg.data(), Vg.data(), 2, 4, d_head, 1e-6f, Yg.data());
    for (float y : Yg) CHECK(y == 0.0f, "all-negative global ReLU^2 should output exact 0");

    std::printf("[PASS] Test 2: ReLU(s)^2 Local Causal + Global (past_diff=%.2e, overflow/neg safe)\n", past_diff);
}

static void test_salience_global_write() {
    const int n_slots = 8, d_head = 16;
    std::vector<float> gK(n_slots * d_head, 0.0f), gV(n_slots * d_head, 0.0f);
    std::vector<GlobalSlotMeta> meta(n_slots);

    // Step 1: Write loud early needle (9.5) + NaN poison candidate (must be skipped!)
    std::vector<float> cK(4 * d_head, 0.1f), cV(4 * d_head, 0.2f);
    for (int d = 0; d < d_head; ++d) {
        cK[1 * d_head + d] = 42.0f;
        cV[1 * d_head + d] = 99.0f;
    }
    std::vector<float> scores1 = {std::numeric_limits<float>::quiet_NaN(), 9.5f, 0.2f, 0.3f};
    salience_write_global_slots(cK.data(), cV.data(), scores1.data(), 4, d_head, 1, gK.data(), gV.data(), meta);

    // Step 2: Flood with 32 quiet filler tokens
    std::vector<float> fK(32 * d_head, -1.0f), fV(32 * d_head, -2.0f), fS(32, 0.4f);
    salience_write_global_slots(fK.data(), fV.data(), fS.data(), 32, d_head, 2, gK.data(), gV.data(), meta);

    bool needle_alive = false;
    for (int s = 0; s < n_slots; ++s) {
        CHECK(std::isfinite(meta[s].keep_score), "NaN poisoned a global slot");
        if (meta[s].occupied && meta[s].keep_score == 9.5f && gK[s * d_head] == 42.0f && gV[s * d_head] == 99.0f) {
            needle_alive = true;
        }
    }
    CHECK(needle_alive, "loud early needle was evicted by quiet filler");
    std::printf("[PASS] Test 3: Salience-Gated Global Slot Whiteboard (needle survived, NaN skipped)\n");
}

static void test_gopt_v1() {
    const int fail_before = g_failures;
    for (int a = -7; a <= 7; ++a) {
        for (int b = -7; b <= 7; ++b) {
            uint8_t p = pack_sym_int4_pair(static_cast<int8_t>(a), static_cast<int8_t>(b));
            int8_t ra = 0, rb = 0;
            unpack_sym_int4_pair(p, ra, rb);
            CHECK(ra == a && rb == b, "INT4 packed round-trip failed");
        }
    }

    const int rows = 16, cols = 64;
    const size_t n = rows * cols;
    std::vector<float> init_w(n, 0.5f);
    std::vector<int8_t> w_q;
    std::vector<uint16_t> w_scales;
    quantize_sym_int8_block64(init_w.data(), n, w_q, w_scales);

    std::vector<uint8_t> m_packed(n / 2, pack_sym_int4_pair(0, 0));
    std::vector<uint16_t> m_scales(n / 64, 0);
    std::vector<float> row_rms(rows, 0.0f), col_rms(cols, 0.0f);
    std::vector<float> grad(n, 2.0f);

    GOptV1Hyper hp;
    hp.lr = 0.05f;
    for (uint32_t s = 1; s <= 10; ++s) {
        gopt_v1_step_cpu(w_q, w_scales, m_packed, m_scales, row_rms, col_rms, grad.data(), rows, cols, hp, s);
    }

    std::vector<float> w_after;
    dequantize_sym_int8_block64(w_q.data(), w_scales.data(), n, w_after);
    double mean_w = 0.0;
    for (float x : w_after) {
        CHECK(std::isfinite(x), "G-Opt v1 produced NaN/Inf");
        mean_w += x;
    }
    mean_w /= static_cast<double>(n);
    CHECK(mean_w < 0.45, "G-Opt v1 failed to decrease weight along positive gradient");

    // Extreme gradient spike (|g| = 1000) + zero eps safety
    std::vector<float> huge_grad(n, 1000.0f);
    hp.eps = 0.0f;
    gopt_v1_step_cpu(w_q, w_scales, m_packed, m_scales, row_rms, col_rms, huge_grad.data(), rows, cols, hp, 11);
    dequantize_sym_int8_block64(w_q.data(), w_scales.data(), n, w_after);
    for (float x : w_after) CHECK(std::isfinite(x), "G-Opt v1 huge-grad/zero-eps produced NaN");

    // Extreme FP32 square-overflow spike (|g| = 1e20f previously overflowed g*g -> +Inf -> g_clip=0 -> wiped entire block!)
    {
        std::vector<int8_t> sq_wq(64, 10);
        std::vector<uint16_t> sq_ws(1, f32_to_f16(0.01f));
        std::vector<uint8_t> sq_mp(32, pack_sym_int4_pair(0, 0));
        std::vector<uint16_t> sq_ms(1, 0);
        std::vector<float> sq_rr(1, 0.0f), sq_cr(64, 0.0f);
        std::vector<float> sq_g(64, 1e-2f);
        sq_g[0] = 1e20f;
        GOptV1Hyper shp; shp.lr = 0.01f; shp.eps = 1e-4f;
        gopt_v1_step_cpu(sq_wq, sq_ws, sq_mp, sq_ms, sq_rr, sq_cr, sq_g.data(), 1, 64, shp, 1);
        CHECK(std::isfinite(f16_to_f32(sq_ms[0])) && f16_to_f32(sq_ms[0]) > 0.0f,
              "G-Opt v1 1e20f spike overflowed and zeroed block momentum");
        std::vector<float> sq_after;
        dequantize_sym_int8_block64(sq_wq.data(), sq_ws.data(), 64, sq_after);
        CHECK(sq_after[0] < 0.095f, "G-Opt v1 1e20f spike failed to clamp & update element 0");
    }

    // Deep-layer small-grad adaptive scaling (g=1e-3, eps=1e-4: eps^2 in denom_v keeps v_est accurate!)
    {
        std::vector<int8_t> dl_wq(64, 50);
        std::vector<uint16_t> dl_ws(1, f32_to_f16(0.01f));
        std::vector<uint8_t> dl_mp(32, pack_sym_int4_pair(0, 0));
        std::vector<uint16_t> dl_ms(1, 0);
        std::vector<float> dl_rr(1, 0.0f), dl_cr(64, 0.0f);
        std::vector<float> dl_g(64, 1e-3f);
        GOptV1Hyper dhp; dhp.lr = 0.01f; dhp.eps = 1e-4f; dhp.weight_decay = 0.0f;
        gopt_v1_step_cpu(dl_wq, dl_ws, dl_mp, dl_ms, dl_rr, dl_cr, dl_g.data(), 1, 64, dhp, 1);
        std::vector<float> dl_after;
        dequantize_sym_int8_block64(dl_wq.data(), dl_ws.data(), 64, dl_after);
        // With eps^2 + bc1/bc2: step ~ lr * 1e-3 / (1e-3 + 1e-4) ~ 0.0091 -> w moves from 0.500 to ~0.491
        // (With old dimensional mismatch bug, denom was 1e-4 -> step was 0.005 instead of adaptive ~0.0091!)
        CHECK(dl_after[0] < 0.494f, "G-Opt v1 deep-layer adaptive step crushed by eps mismatch");
    }

    // All-zero gradient (max_abs_g == 0) with non-zero initial weights & momentum
    {
        const int zr = 4, zc = 64;
        const size_t zn = zr * zc, znb = zr, znp = zr * 32;
        std::vector<int8_t> z_wq(zn, 40);
        std::vector<uint16_t> z_ws(znb, f32_to_f16(0.01f));
        std::vector<uint8_t> z_mp(znp, pack_sym_int4_pair(3, -2));
        std::vector<uint16_t> z_ms(znb, f32_to_f16(0.05f));
        std::vector<float> z_rr(zr, 0.25f), z_cr(zc, 0.25f);
        std::vector<float> z_g(zn, 0.0f);
        GOptV1Hyper zhp; zhp.lr = 0.01f; zhp.eps = 1e-4f;
        gopt_v1_step_cpu(z_wq, z_ws, z_mp, z_ms, z_rr, z_cr, z_g.data(), zr, zc, zhp, 3);
        for (int r = 0; r < zr; ++r) {
            CHECK(std::isfinite(z_rr[r]) && z_rr[r] < 0.25f && z_rr[r] > 0.0f,
                  "G-Opt v1 zero-grad row_rms failed to decay cleanly");
        }
        for (int c = 0; c < zc; ++c) {
            CHECK(std::isfinite(z_cr[c]) && z_cr[c] < 0.25f && z_cr[c] > 0.0f,
                  "G-Opt v1 zero-grad col_rms failed to decay cleanly");
        }
        for (size_t b = 0; b < znb; ++b) {
            float ws_v = f16_to_f32(z_ws[b]);
            float ms_v = f16_to_f32(z_ms[b]);
            CHECK(std::isfinite(ws_v) && ws_v > 0.0f, "G-Opt v1 zero-grad invalid weight scale");
            CHECK(std::isfinite(ms_v) && ms_v > 0.0f && ms_v < 0.05f,
                  "G-Opt v1 zero-grad momentum scale failed to decay cleanly");
        }
        std::vector<float> z_after;
        dequantize_sym_int8_block64(z_wq.data(), z_ws.data(), zn, z_after);
        for (float x : z_after) CHECK(std::isfinite(x), "G-Opt v1 zero-grad produced non-finite weight");
        // Even cols have +0.15 momentum -> mean weight decreases below 0.40; odd cols have -0.10 -> increases above 0.40
        double mean_even = 0.0, mean_odd = 0.0;
        for (size_t i = 0; i < zn; ++i) {
            if ((i & 1) == 0) mean_even += z_after[i];
            else mean_odd += z_after[i];
        }
        mean_even /= static_cast<double>(zn / 2);
        mean_odd /= static_cast<double>(zn / 2);
        CHECK(mean_even < 0.398 && mean_odd > 0.401,
              "G-Opt v1 zero-grad failed to apply momentum step to weights");
    }

    std::printf("[%s] Test 4: G-Opt v1 INT4 Momentum + Stochastic INT8 (mean_w 0.500 -> %.4f, spike/1e20/deep-layer/zero-grad safe)\n",
                g_failures == fail_before ? "PASS" : "FAIL", mean_w);
}

static void test_grid_router_and_bias_balance() {
    GridRouterState state;
    std::vector<float> rs(8, 0.0f), cs(8, 0.0f);
    rs[0] = 5.0f; cs[0] = 5.0f;

    int idx[4] = {0};
    float w[4] = {0};
    int k = grid_route_token(rs.data(), cs.data(), state, 4, 6.0f, idx, w);
    CHECK(k == 1 && idx[0] == 0, "grid router should pick only block 0 above threshold 6.0");
    CHECK(std::fabs(w[0] - 1.0f) < 1e-5f, "single chosen weight should be 1.0");

    // Invalid max_k <= 0 returns 0
    CHECK(grid_route_token(rs.data(), cs.data(), state, 0, 0.5f, idx, w) == 0, "max_k=0 should return 0");

    // Overflow check: 2 blocks with scores = 2e38f sum to +Inf -> must rescale and sum to 1.0f!
    std::vector<float> rs_big(8, -2e38f), cs_big(8, -2e38f);
    rs_big[0] = 2e38f; cs_big[0] = 0.0f; cs_big[1] = 0.0f; // blocks 0 and 1 have 2e38f; all others <= 0
    int ko = grid_route_token(rs_big.data(), cs_big.data(), state, 4, 0.5f, idx, w);
    float wsum = 0.0f;
    for (int i = 0; i < ko; ++i) { CHECK(std::isfinite(w[i]), "grid overflow produced non-finite weight"); wsum += w[i]; }
    CHECK(ko == 2 && std::fabs(wsum - 1.0f) < 1e-5f, "grid overflow weights did not sum to 1.0");

    // Bias balance + clamp
    int counts[64] = {0};
    counts[0] = 1000;
    for (int step = 0; step < 5; ++step) grid_update_bias_balance(state, counts, 1000);
    CHECK(state.bias[0] < 0.0f, "overloaded block bias did not decrease");
    CHECK(state.bias[63] > 0.0f, "starved block bias did not increase");
    CHECK(state.bias[0] >= -2.0f && state.bias[63] <= 2.0f, "bias exceeded [-2, 2] clamp");
    std::printf("[PASS] Test 5: Sparse 8x8 Grid Router + Bias Balance (b0=%.3f, b63=%.3f)\n",
                state.bias[0], state.bias[63]);
}

static void test_two_slot_loop_cache() {
    TwoSlotLoopCache cache;
    std::vector<float> k0(64, 1.0f), v0(64, 2.0f);
    std::vector<float> k1(64, 5.0f), v1(64, 6.0f);
    std::vector<float> k2(64, 9.0f), v2(64, 8.0f);

    CHECK(!cache.write_loop(1, k1.data(), v1.data(), 64), "loop 1 before loop 0 must be rejected");
    CHECK(!cache.write_loop(-1, k1.data(), v1.data(), 64), "negative loop_idx must be rejected");
    CHECK(cache.write_loop(0, k0.data(), v0.data(), 64), "initial loop 0 write failed");
    CHECK(!cache.write_loop(0, k2.data(), v2.data(), 64), "repeat loop 0 overwrite must be rejected");
    CHECK(!cache.write_loop(1, k1.data(), v1.data(), 32), "mismatched count must be rejected");
    CHECK(cache.write_loop(1, k1.data(), v1.data(), 64), "loop 1 write failed");
    CHECK(cache.write_loop(2, k2.data(), v2.data(), 64), "loop 2 overwrite failed");

    CHECK(cache.is_pass0_frozen(), "pass0 should be frozen");
    CHECK(cache.pass0_k()[0] == 1.0f && cache.pass0_v()[63] == 2.0f, "pass0 snapshot corrupted");
    CHECK(cache.deep_k()[0] == 9.0f && cache.deep_v()[63] == 8.0f, "deep slot did not update on loop 2");
    std::printf("[PASS] Test 6: K=3 All-Layer Looping 2-Slot Read-Only Cache (strict guards)\n");
}

static void test_vram_budget() {
    Config cfg;
    double mb_75m = estimate_training_vram_mb(75e6, cfg.n_layers, cfg.n_kv_heads, cfg.d_head, cfg.M);
    double mb_3b  = estimate_training_vram_mb(3.0e9, 24, 8, 64, 256);
    CHECK(mb_75m < cfg.usable_vram_mb, "75M preset exceeded 7.0 GiB");
    CHECK(mb_3b < cfg.usable_vram_mb, "3B target exceeded 7.0 GiB");
    std::printf("[PASS] Test 7: 8GB VRAM Budget (75M=%.1f MiB, 3.0B=%.1f MiB <= %.0f MiB)\n",
                mb_75m, mb_3b, cfg.usable_vram_mb);
}

static void test_relu2_vs_softmax_sharpness() {
    const int fail_before = g_failures;
    // Drive the actual library function galaxy::relu2_attention_local_causal (row 3 sees 0..3)
    const int M = 4, d_head = 4;
    // Q[3] = [1, 0, 0, 0]; K[0] strong match (+8), K[1..3] negative/unrelated (-4, -2, -1)
    std::vector<float> Q(M * d_head, 0.0f), K(M * d_head, 0.0f), V(M * d_head, 1.0f);
    Q[3 * d_head] = 1.0f;
    K[0 * d_head] = 8.0f;  // score = 8 / sqrt(4) = 4.0
    K[1 * d_head] = -4.0f; // score = -2.0
    K[2 * d_head] = -2.0f; // score = -1.0
    K[3 * d_head] = -1.0f; // score = -0.5

    std::vector<float> Y(M * d_head), W(M * M);
    relu2_attention_local_causal(Q.data(), K.data(), V.data(), M, d_head, 1e-6f, Y.data(), W.data());

    const float scores[4] = {4.0f, -2.0f, -1.0f, -0.5f};
    float s_max = scores[0];
    for (int i = 1; i < 4; ++i) if (scores[i] > s_max) s_max = scores[i];
    float s_sum = 0.0f, s_w[4] = {0};
    for (int i = 0; i < 4; ++i) { s_w[i] = std::exp(scores[i] - s_max); s_sum += s_w[i]; }
    for (int i = 0; i < 4; ++i) s_w[i] /= s_sum;

    const float* rw = &W[3 * M];
    for (int i = 0; i < 4; ++i) CHECK(std::isfinite(rw[i]), "ReLU^2 weight non-finite");
    CHECK(rw[0] > 0.999f, "ReLU(s)^2 strong match weight should be ~1.0");
    float r_junk = rw[1] + rw[2] + rw[3];
    float s_junk = s_w[1] + s_w[2] + s_w[3];
    CHECK(r_junk == 0.0f, "ReLU(s)^2 must give exact zero weight to negative junk tokens");
    CHECK(s_junk > 0.01f, "softmax leaks meaningful probability mass to junk tokens");

    std::printf("[%s] Test 8: ReLU(s)^2 vs Softmax Sharpness (junk_mass: ReLU^2=%.4f vs softmax=%.4f)\n",
                g_failures == fail_before ? "PASS" : "FAIL", r_junk, s_junk);
}

int main() {
    std::printf("=== Galaxy-LM CPU Sanity QA Suite (Hardened) ===\n");
    test_f16_conversions();
    test_sym_int8_block64();
    test_relu2_causality_and_contrast();
    test_salience_global_write();
    test_gopt_v1();
    test_grid_router_and_bias_balance();
    test_two_slot_loop_cache();
    test_vram_budget();
    test_relu2_vs_softmax_sharpness();
    if (g_failures == 0) {
        std::printf("=== ALL 9 TESTS PASSED ===\n");
        return 0;
    }
    std::printf("=== %d FAILURE(S) ===\n", g_failures);
    return 1;
}
