// Checks MUL_MAT and MUL_MAT_ID with the weights placed in each CPU extra buffer type
// (AMX, CPU_REPACK, KleidiAI, ...) against the same weights in the plain CPU buffer.
//
// test-backend-ops never allocates weights in an extra buffer type, so the kernels behind
// them are not covered there. Cases an extra buffer type does not support are skipped.
//
// usage: test-cpu-extra-bufts [-b <buft name>] [-t <n_threads>] [-v] [--bench]
// --bench times MUL_MAT_ID decode (one token) with Qwen3-30B-A3B-like expert shapes instead

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <random>
#include <string>
#include <vector>

static int n_failed  = 0;
static int n_passed  = 0;
static int n_skipped = 0;
static bool verbose  = false;

static void cpu_set_use_ref(ggml_backend_t backend, bool use_ref) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto * set_use_ref = (void (*)(ggml_backend_t, bool)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_use_ref");
    if (!set_use_ref) {
        fprintf(stderr, "ggml_backend_cpu_set_use_ref not available\n");
        exit(1);
    }
    set_use_ref(backend, use_ref);
}

static void cpu_set_n_threads(ggml_backend_t backend, int n_threads) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto * set_n_threads = (void (*)(ggml_backend_t, int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (!set_n_threads) {
        fprintf(stderr, "ggml_backend_set_n_threads not available\n");
        exit(1);
    }
    set_n_threads(backend, n_threads);
}

static std::vector<ggml_backend_buffer_type_t> get_extra_bufts(ggml_backend_dev_t dev) {
    std::vector<ggml_backend_buffer_type_t> res;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (!get_extra) {
        return res;
    }
    for (ggml_backend_buffer_type_t * p = get_extra(dev); p && *p; ++p) {
        res.push_back(*p);
    }
    return res;
}

static std::vector<float> rand_f32(std::mt19937 & rng, int64_t n) {
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    std::vector<float> v(n);
    for (auto & x : v) {
        x = dist(rng);
    }
    return v;
}

// quantizes rows x cols floats into the layout of type
static std::vector<uint8_t> quantize(ggml_type type, const std::vector<float> & src, int64_t rows, int64_t cols) {
    std::vector<uint8_t> q(ggml_row_size(type, cols) * rows);
    std::vector<float> imatrix;
    if (ggml_quantize_requires_imatrix(type)) {
        imatrix.assign(cols, 1.0f);
    }
    ggml_quantize_chunk(type, src.data(), q.data(), 0, rows, cols, imatrix.empty() ? nullptr : imatrix.data());
    return q;
}

// places t in its own buffer of type buft; the buffer is returned so the caller can free it
static ggml_backend_buffer_t alloc_in_buft(ggml_backend_buffer_type_t buft, ggml_tensor * t) {
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, t));
    if (!buf) {
        return nullptr;
    }
    t->buffer = buf;
    t->data   = ggml_backend_buffer_get_base(buf);
    if (ggml_backend_buffer_init_tensor(buf, t) != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        t->buffer = nullptr;
        t->data   = nullptr;
        return nullptr;
    }
    return buf;
}

// normalized max error: max |ref - out| / max |ref|; the kernels quantize the activations the
// same way as the reference, so only the accumulation order differs
static double nmax_err(const std::vector<float> & ref, const std::vector<float> & out) {
    double max_err = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(out[i])) {
            return INFINITY;
        }
        max_err = std::max(max_err, (double) fabsf(ref[i] - out[i]));
        max_ref = std::max(max_ref, (double) fabsf(ref[i]));
    }
    return max_err / std::max(max_ref, 1e-6);
}

static constexpr double max_nerr = 1e-3;

enum routing {
    ROUTING_BALANCED, // every expert gets about the same number of rows
    ROUTING_SKEWED,   // a few experts get most rows, many get none
    ROUTING_HOLES,    // balanced, with some slots set to -1 (skipped, zeroed in the result)
};

static const char * routing_name(routing r) {
    switch (r) {
        case ROUTING_BALANCED: return "balanced";
        case ROUTING_SKEWED:   return "skewed";
        case ROUTING_HOLES:    return "holes";
    }
    return "?";
}

// fills ids [n_used, n_tokens] with distinct experts per token
static std::vector<int32_t> make_ids(std::mt19937 & rng, int64_t n_expert, int64_t n_used, int64_t n_tokens, routing r) {
    std::vector<int32_t> ids(n_used * n_tokens);
    std::vector<int32_t> perm(n_expert);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t e = 0; e < n_expert; ++e) {
            perm[e] = (int32_t) e;
        }
        if (r == ROUTING_SKEWED) {
            // the lowest experts are much more likely to be picked first
            for (int64_t e = 0; e < n_used; ++e) {
                std::uniform_int_distribution<int64_t> dist(e, std::min<int64_t>(n_expert - 1, e + 2));
                std::swap(perm[e], perm[dist(rng)]);
            }
        } else {
            std::shuffle(perm.begin(), perm.end(), rng);
        }
        for (int64_t e = 0; e < n_used; ++e) {
            ids[t*n_used + e] = perm[e];
        }
        if (r == ROUTING_HOLES && (t % 3) == 1) {
            ids[t*n_used + (t % n_used)] = -1;
        }
    }
    return ids;
}

static void report(const char * buft_name, const std::string & desc, int status, double err) {
    // status: 0 = pass, 1 = fail, 2 = skip
    if (status == 2) {
        n_skipped++;
        if (verbose) {
            printf("  [%s] %s: SKIP\n", buft_name, desc.c_str());
        }
        return;
    }
    if (status == 0) {
        n_passed++;
        if (verbose) {
            printf("  [%s] %s: OK (nerr %.2e)\n", buft_name, desc.c_str(), err);
        }
        return;
    }
    n_failed++;
    printf("  [%s] %s: FAIL (nerr %.2e)\n", buft_name, desc.c_str(), err);
}

// dst = mul_mat(as, b) with as [K, N, ne02, ne03] and b [K, M, ne12, ne13]
static void test_mul_mat(ggml_backend_t backend, ggml_backend_buffer_type_t buft, ggml_type type,
                         int64_t K, int64_t N, int64_t M, int64_t ne02 = 1, int64_t ne12 = 1) {
    char desc[256];
    snprintf(desc, sizeof(desc), "MUL_MAT(type=%s, K=%lld, N=%lld, M=%lld, ne02=%lld, ne12=%lld)",
             ggml_type_name(type), (long long) K, (long long) N, (long long) M, (long long) ne02, (long long) ne12);

    std::mt19937 rng(42);
    ggml_init_params ip = { 16*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * a_ref = ggml_new_tensor_3d(ctx, type, K, N, ne02);
    ggml_tensor * a_ext = ggml_new_tensor_3d(ctx, type, K, N, ne02);
    ggml_tensor * b     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, M, ne12);

    ggml_tensor * out_ref = ggml_mul_mat(ctx, a_ref, b);
    ggml_tensor * out_ext = ggml_mul_mat(ctx, a_ext, b);

    ggml_backend_buffer_t buf_ext = alloc_in_buft(buft, a_ext);
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (!buf_ext || !ggml_backend_dev_supports_op(dev, out_ext)) {
        report(ggml_backend_buft_name(buft), desc, 2, 0.0);
        ggml_backend_buffer_free(buf_ext);
        ggml_free(ctx);
        return;
    }

    ggml_cgraph * gf_ref = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf_ref, out_ref);
    ggml_cgraph * gf_ext = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf_ext, out_ext);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    const std::vector<uint8_t> aq = quantize(type, rand_f32(rng, K*N*ne02), N*ne02, K);
    ggml_backend_tensor_set(a_ref, aq.data(), 0, aq.size());
    ggml_backend_tensor_set(a_ext, aq.data(), 0, aq.size());
    const std::vector<float> bv = rand_f32(rng, K*M*ne12);
    ggml_backend_tensor_set(b, bv.data(), 0, bv.size()*sizeof(float));

    std::vector<float> ref(ggml_nelements(out_ref)), out(ggml_nelements(out_ext));
    cpu_set_use_ref(backend, true);
    ggml_backend_graph_compute(backend, gf_ref);
    cpu_set_use_ref(backend, false);
    ggml_backend_graph_compute(backend, gf_ext);
    ggml_backend_tensor_get(out_ref, ref.data(), 0, ggml_nbytes(out_ref));
    ggml_backend_tensor_get(out_ext, out.data(), 0, ggml_nbytes(out_ext));

    const double err = nmax_err(ref, out);
    report(ggml_backend_buft_name(buft), desc, err <= max_nerr ? 0 : 1, err);

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_ext);
    ggml_free(ctx);
}

// dst = mul_mat_id(as, b, ids) with as [K, N, n_expert], b [K, n_b, n_tokens], ids [n_used, n_tokens]
// n_b is 1 when every selected expert reads the same input row (gate/up), n_used otherwise (down)
static void test_mul_mat_id(ggml_backend_t backend, ggml_backend_buffer_type_t buft, ggml_type type,
                            int64_t K, int64_t N, int64_t n_expert, int64_t n_used, int64_t n_b, int64_t n_tokens,
                            routing r) {
    char desc[256];
    snprintf(desc, sizeof(desc), "MUL_MAT_ID(type=%s, K=%lld, N=%lld, n_expert=%lld, n_used=%lld, n_b=%lld, n_tokens=%lld, %s)",
             ggml_type_name(type), (long long) K, (long long) N, (long long) n_expert, (long long) n_used,
             (long long) n_b, (long long) n_tokens, routing_name(r));

    std::mt19937 rng(42);
    ggml_init_params ip = { 16*ggml_tensor_overhead() + 2*ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * as_ref = ggml_new_tensor_3d(ctx, type, K, N, n_expert);
    ggml_tensor * as_ext = ggml_new_tensor_3d(ctx, type, K, N, n_expert);
    ggml_tensor * b      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n_b, n_tokens);
    ggml_tensor * ids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);

    ggml_tensor * out_ref = ggml_mul_mat_id(ctx, as_ref, b, ids);
    ggml_tensor * out_ext = ggml_mul_mat_id(ctx, as_ext, b, ids);

    ggml_backend_buffer_t buf_ext = alloc_in_buft(buft, as_ext);
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (!buf_ext || !ggml_backend_dev_supports_op(dev, out_ext)) {
        report(ggml_backend_buft_name(buft), desc, 2, 0.0);
        ggml_backend_buffer_free(buf_ext);
        ggml_free(ctx);
        return;
    }

    ggml_cgraph * gf_ref = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf_ref, out_ref);
    ggml_cgraph * gf_ext = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf_ext, out_ext);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    const std::vector<uint8_t> aq = quantize(type, rand_f32(rng, K*N*n_expert), N*n_expert, K);
    ggml_backend_tensor_set(as_ref, aq.data(), 0, aq.size());
    ggml_backend_tensor_set(as_ext, aq.data(), 0, aq.size());
    const std::vector<float> bv = rand_f32(rng, K*n_b*n_tokens);
    ggml_backend_tensor_set(b, bv.data(), 0, bv.size()*sizeof(float));
    const std::vector<int32_t> idv = make_ids(rng, n_expert, n_used, n_tokens, r);
    ggml_backend_tensor_set(ids, idv.data(), 0, idv.size()*sizeof(int32_t));

    // poison both results so rows that are never written are caught
    std::vector<float> nan_fill(ggml_nelements(out_ref), NAN);
    ggml_backend_tensor_set(out_ref, nan_fill.data(), 0, ggml_nbytes(out_ref));
    ggml_backend_tensor_set(out_ext, nan_fill.data(), 0, ggml_nbytes(out_ext));

    std::vector<float> ref(ggml_nelements(out_ref)), out(ggml_nelements(out_ext));
    cpu_set_use_ref(backend, true);
    ggml_backend_graph_compute(backend, gf_ref);
    cpu_set_use_ref(backend, false);
    ggml_backend_graph_compute(backend, gf_ext);
    ggml_backend_tensor_get(out_ref, ref.data(), 0, ggml_nbytes(out_ref));
    ggml_backend_tensor_get(out_ext, out.data(), 0, ggml_nbytes(out_ext));

    const double err = nmax_err(ref, out);
    report(ggml_backend_buft_name(buft), desc, err <= max_nerr ? 0 : 1, err);

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_ext);
    ggml_free(ctx);
}

// MUL_MAT_ID decode timing: one token, n_layers independent expert weights and fresh routing at
// every iteration, so that the experts are read from memory, not from the LLC, as in a model
static void bench_mul_mat_id_decode(ggml_backend_t backend, ggml_backend_buffer_type_t buft, ggml_type type,
                                    int64_t K, int64_t N, int64_t n_expert, int64_t n_used, int64_t n_b,
                                    int n_layers, int n_iter) {
    std::mt19937 rng(42);
    ggml_init_params ip = { (4*n_layers + 4)*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    std::vector<ggml_tensor *> as(n_layers), ids(n_layers);
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n_b, 1);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    std::vector<ggml_backend_buffer_t> bufs;
    for (int l = 0; l < n_layers; ++l) {
        as[l]  = ggml_new_tensor_3d(ctx, type, K, N, n_expert);
        ids[l] = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
        ggml_tensor * out = ggml_mul_mat_id(ctx, as[l], b, ids[l]);
        ggml_build_forward_expand(gf, out);
        bufs.push_back(alloc_in_buft(buft, as[l]));
        if (!bufs.back() || !ggml_backend_dev_supports_op(ggml_backend_get_device(backend), out)) {
            printf("  %s: not supported\n", ggml_type_name(type));
            for (auto * bb : bufs) ggml_backend_buffer_free(bb);
            ggml_free(ctx);
            return;
        }
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    // the same weights in every layer, quantized once
    const std::vector<uint8_t> aq = quantize(type, rand_f32(rng, K*N*n_expert), N*n_expert, K);
    for (int l = 0; l < n_layers; ++l) {
        ggml_backend_tensor_set(as[l], aq.data(), 0, aq.size());
    }
    std::vector<std::vector<int32_t>> id_sets((n_iter + 1) * n_layers);
    for (auto & idv : id_sets) {
        idv = make_ids(rng, n_expert, n_used, 1, ROUTING_BALANCED);
    }
    auto set_ids = [&](int iter) {
        for (int l = 0; l < n_layers; ++l) {
            const auto & idv = id_sets[iter * n_layers + l];
            ggml_backend_tensor_set(ids[l], idv.data(), 0, idv.size()*sizeof(int32_t));
        }
    };
    const std::vector<float> bv = rand_f32(rng, K*n_b);
    ggml_backend_tensor_set(b, bv.data(), 0, bv.size()*sizeof(float));

    cpu_set_use_ref(backend, false);
    set_ids(n_iter);
    ggml_backend_graph_compute(backend, gf); // warm-up
    const int64_t t0 = ggml_time_us();
    for (int i = 0; i < n_iter; ++i) {
        set_ids(i);
        ggml_backend_graph_compute(backend, gf);
    }
    const double us = (double) (ggml_time_us() - t0) / ((double) n_iter * n_layers);
    const double gbs = (double) n_used * N * ggml_row_size(type, K) / (us * 1e3);
    printf("  %-6s K=%5lld N=%5lld n_used=%lld: %8.2f us/op  %7.1f GB/s (expert weights)\n",
           ggml_type_name(type), (long long) K, (long long) N, (long long) n_used, us, gbs);

    ggml_backend_buffer_free(buf);
    for (auto * bb : bufs) ggml_backend_buffer_free(bb);
    ggml_free(ctx);
}

static void test_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    printf("Testing %s\n", ggml_backend_buft_name(buft));

    const int n_failed0 = n_failed, n_passed0 = n_passed, n_skipped0 = n_skipped;

    const ggml_type types[] = {
        GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0,
        GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
        GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4,
    };

    for (ggml_type type : types) {
        // dense: decode, a partial row block, full row blocks, prefill
        for (int64_t M : { 1, 2, 17, 32, 33, 512 }) {
            test_mul_mat(backend, buft, type, 256, 128, M);
        }
        test_mul_mat(backend, buft, type, 2048, 768, 64);
        // batched 3D weight
        test_mul_mat(backend, buft, type, 256, 128, 16, 2, 2);

        // MoE: gate/up (b broadcast over the selected experts) and down (one b row per slot)
        for (int64_t n_tokens : { 1, 2, 7, 33, 256 }) {
            test_mul_mat_id(backend, buft, type, 256, 128, 16, 4, 1, n_tokens, ROUTING_BALANCED);
            test_mul_mat_id(backend, buft, type, 256, 128, 16, 4, 4, n_tokens, ROUTING_BALANCED);
        }
        // decode with N not a multiple of the column blocks of single row experts
        test_mul_mat_id(backend, buft, type, 256, 160, 16, 4, 1, 1, ROUTING_BALANCED);
        test_mul_mat_id(backend, buft, type, 256, 128, 16, 4, 1, 64, ROUTING_SKEWED);
        test_mul_mat_id(backend, buft, type, 256, 128, 16, 4, 4, 64, ROUTING_HOLES);
        // Qwen3-30B-A3B-like expert shapes: 128 experts, 8 used, ffn 768, embd 2048
        test_mul_mat_id(backend, buft, type, 2048, 768, 128, 8, 1, 128, ROUTING_BALANCED);
        test_mul_mat_id(backend, buft, type,  768, 2048, 128, 8, 8, 128, ROUTING_BALANCED);
    }

    printf("  %d passed, %d failed, %d skipped\n",
           n_passed - n_passed0, n_failed - n_failed0, n_skipped - n_skipped0);
}

int main(int argc, char ** argv) {
    const char * buft_filter = nullptr;
    int n_threads = 4;
    bool bench = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-b") == 0 && i + 1 < argc) {
            buft_filter = argv[++i];
        } else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
            n_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            verbose = true;
        } else if (strcmp(argv[i], "--bench") == 0) {
            bench = true;
        } else {
            fprintf(stderr, "usage: %s [-b <buft name>] [-t <n_threads>] [-v] [--bench]\n", argv[0]);
            return 1;
        }
    }

    // the extra buffer types log every tensor they repack at debug level
    ggml_log_set([](ggml_log_level level, const char * text, void *) {
        if (level != GGML_LOG_LEVEL_DEBUG || verbose) {
            fputs(text, stderr);
        }
    }, nullptr);

    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    if (!backend) {
        fprintf(stderr, "failed to initialize the CPU backend\n");
        return 1;
    }
    cpu_set_n_threads(backend, n_threads);

    const auto bufts = get_extra_bufts(ggml_backend_get_device(backend));
    if (bufts.empty()) {
        printf("no CPU extra buffer types, nothing to test\n");
    }
    for (auto * buft : bufts) {
        if (buft_filter && strcmp(buft_filter, ggml_backend_buft_name(buft)) != 0) {
            continue;
        }
        if (bench) {
            printf("Bench %s, %d threads\n", ggml_backend_buft_name(buft), n_threads);
            for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
                bench_mul_mat_id_decode(backend, buft, type, 2048,  768, 128, 8, 1, 16, 200); // gate / up
                bench_mul_mat_id_decode(backend, buft, type,  768, 2048, 128, 8, 8, 16, 200); // down
            }
            continue;
        }
        test_buft(backend, buft);
    }

    printf("%d passed, %d failed, %d skipped\n", n_passed, n_failed, n_skipped);

    ggml_backend_free(backend);
    return n_failed == 0 ? 0 : 1;
}
