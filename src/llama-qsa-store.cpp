#include "llama-qsa-store.h"

#include "llama-batch.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

// Orthonormal Walsh-Hadamard rotation matrix (H^2 == I), identical to llama_kv_cache::ggml_gen_hadamard
static std::vector<float> qsa_gen_hadamard(int64_t n) {
    GGML_ASSERT(n > 0 && (n & (n - 1)) == 0);
    std::vector<float> data((size_t) n * n, 0.0f);
    data[0] = 1.0f / sqrtf((float) n);
    for (int64_t s = 1; s < n; s *= 2) {
        for (int64_t i = 0; i < s; ++i) {
            for (int64_t j = 0; j < s; ++j) {
                const float val = data[(size_t) i * n + j];
                data[(size_t) (i + s) * n + (j    )] =  val;
                data[(size_t) (i    ) * n + (j + s)] =  val;
                data[(size_t) (i + s) * n + (j + s)] = -val;
            }
        }
    }
    return data;
}

static ggml_backend_t qsa_sched_backend(ggml_backend_sched_t sched, ggml_backend_dev_t dev) {
    ggml_backend_t backend = nullptr;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(b) == dev) {
            backend = b;
        }
    }
    GGML_ASSERT(backend != nullptr);
    return backend;
}

static ggml_tensor * qsa_build_trigger(
        ggml_context *       ctx,
        ggml_cgraph *        gf,
        ggml_backend_sched_t sched,
        ggml_backend_dev_t   dev,
        ggml_tensor *        dep,
        ggml_tensor *        trig_host,
        int                  k,
        int32_t              il) {
    ggml_tensor * t = ggml_add(ctx, ggml_view_1d(ctx, dep, 1, 0), trig_host);
    ggml_format_name(t, "qsa_trig%d-%d", k, il);
    ggml_backend_sched_set_tensor_backend(sched, t, qsa_sched_backend(sched, dev));
    ggml_build_forward_expand(gf, t);
    return t;
}

llama_qsa_store::llama_qsa_store(
        const llama_model & model,
        uint32_t            n_ctx_seq,
        uint32_t            n_seq_max,
        uint32_t            n_ubatch,
        ggml_type           idx_type,
        uint32_t            resident_cap,
        bool                no_alloc) :
    no_alloc_(no_alloc) {

    const auto & hparams = model.hparams;

    if (model.arch != LLM_ARCH_QWEN4EXP) {
        throw std::runtime_error("qsa-offload is only supported for Qwen4 (qwen4exp) models");
    }
    if (hparams.indexer_head_size == 0 || hparams.indexer_kpool == 0 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("qsa-offload requires QSA indexer metadata in the model GGUF");
    }
    if (idx_type != GGML_TYPE_Q8_0 && idx_type != GGML_TYPE_Q4_0 && idx_type != GGML_TYPE_F16) {
        throw std::runtime_error("qsa-offload supports idx_type F16, Q8_0, or Q4_0 only");
    }

    D          = hparams.n_embd_head_k();
    G          = hparams.n_head_kv();
    ROW        = ggml_row_size(GGML_TYPE_Q8_0, D);
    IDX_D      = hparams.indexer_head_size;
    KPOOL      = hparams.indexer_kpool;
    N_TOP_POOL = hparams.indexer_top_k / KPOOL;
    idx_type_  = idx_type;

    GGML_ASSERT(D == hparams.n_embd_head_v());
    GGML_ASSERT(ROW % sizeof(float) == 0);
    GGML_ASSERT(KPOOL == 4 && "qsa-offload expects compress_ratio = 4");
    GGML_ASSERT(TAIL_CAP % KPOOL == 0 && SCR_TAIL_CAP % KPOOL == 0);

    n_rows_        = (int32_t) n_ctx_seq;
    n_pool_max_    = (int32_t) GGML_PAD((n_rows_ + KPOOL - 1) / KPOOL + 1, 64);
    n_pages_max_   = (n_rows_ + PAGE_ROWS - 1) / PAGE_ROWS;
    n_ubatch_max_  = (int32_t) std::max<uint32_t>(n_ubatch, MAX_DEC_TOKENS);
    max_pf_chunks_ = (n_ubatch_max_ + PREFILL_CHUNK - 1) / PREFILL_CHUNK;

    const uint32_t req_cap = resident_cap > 0 ? resident_cap : 8192u;
    cap_          = (int32_t) GGML_PAD(std::max<uint32_t>(req_cap, (uint32_t) hparams.indexer_top_k), 256);
    cap_blocks_   = cap_ / (int32_t) KPOOL;
    n_slot_tot_   = TAIL_CAP + cap_;
    n_scr_sparse_ = SCR_TAIL_CAP + SCR_SPARSE_BLKS * (int32_t) KPOOL; // 256 + 32768 = 33024

    // collect full-attention trunk layers
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.is_recr(il)) {
            layer_state l;
            l.il = (int32_t) il;
            l.li = (int32_t) layers.size();
            l.active_ids.assign(std::max<int32_t>(1, max_pf_chunks_), nullptr);
            l.active_vals.assign(std::max<int32_t>(1, max_pf_chunks_), nullptr);
            layer_of_il[l.il] = l.li;
            layers.push_back(std::move(l));
        }
    }
    if (layers.empty()) {
        throw std::runtime_error("qsa-offload found no full-attention layers");
    }

    // determine GPU device from the first attention layer's weight
    dev_ = model.dev_layer(layers[0].il);
    if (dev_ == nullptr || ggml_backend_dev_type(dev_) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        throw std::runtime_error("qsa-offload requires the full-attention layers on a GPU device");
    }
    buft_dev_  = ggml_backend_dev_buffer_type(dev_);
    buft_host_ = ggml_backend_dev_host_buffer_type(dev_);
    if (buft_host_ == nullptr) {
        buft_host_ = ggml_backend_cpu_buffer_type();
    }

    const int32_t n_att = (int32_t) layers.size();

    auto init_ctx = [](size_t n_tensors) {
        ggml_init_params ip = { n_tensors * ggml_tensor_overhead() + 4096, nullptr, true };
        ggml_context_ptr res(ggml_init(ip));
        if (!res) {
            throw std::runtime_error("failed to create ggml_context for qsa_store");
        }
        return res;
    };

    // 1. Permanent GPU pooled indexer key buffer (+ optional Walsh-Hadamard rotation matrices matching llama_kv_cache)
    const char * env_rot_disable = getenv("LLAMA_ATTN_ROT_DISABLE");
    const bool   attn_rot_disable = !model.attn_rot || (env_rot_disable != nullptr && atoi(env_rot_disable) != 0);
    int64_t n_rot_k = 0;
    int64_t n_rot_v = 0;
    if (!attn_rot_disable && D > 0 && D % 64 == 0) {
        n_rot_k = 64;
        while (D % (2 * n_rot_k) == 0) {
            n_rot_k *= 2;
        }
        n_rot_v = 64;
    }

    ctx_idx_ = init_ctx((size_t) n_att * 2 + 4);
    for (auto & l : layers) {
        l.idx_k        = ggml_new_tensor_2d(ctx_idx_.get(), idx_type_, IDX_D, n_pool_max_);
        l.idx_prev_raw = ggml_new_tensor_2d(ctx_idx_.get(), GGML_TYPE_F32, IDX_D, KPOOL - 1);
        ggml_format_name(l.idx_k,        "qsa_idx_k-%d",    l.il);
        ggml_format_name(l.idx_prev_raw, "qsa_idx_prev-%d", l.il);
    }
    dummy_f32_ = ggml_new_tensor_1d(ctx_idx_.get(), GGML_TYPE_F32, 1);
    ggml_set_name(dummy_f32_, "qsa_dummy");
    if (n_rot_k > 0) {
        k_rot_ = ggml_new_tensor_2d(ctx_idx_.get(), GGML_TYPE_F32, n_rot_k, n_rot_k);
        ggml_set_name(k_rot_, "qsa_k_rot");
    }
    if (n_rot_v > 0) {
        v_rot_ = ggml_new_tensor_2d(ctx_idx_.get(), GGML_TYPE_F32, n_rot_v, n_rot_v);
        ggml_set_name(v_rot_, "qsa_v_rot");
    }

    // 2. Shared GPU buffer (aliased between sparse prefill working set and decode LRU working set)
    ctx_scr_       = init_ctx(8);
    ctx_scr_alias_ = init_ctx(2);
    ctx_dec_       = init_ctx((size_t) n_att + 4);
    ctx_dec_alias_ = init_ctx((size_t) n_att + 1);

    const int64_t blk_f32_w = (int64_t) (KPOOL * ROW / sizeof(float));

    // Prefill layout
    const int64_t scr_blk_rows = 2 * G * (n_scr_sparse_ / KPOOL) + N_TRASH_BLKS;
    scr_blk_f32_   = ggml_new_tensor_2d(ctx_scr_.get(), GGML_TYPE_F32, blk_f32_w, scr_blk_rows);
    scr_stage_blk_ = ggml_new_tensor_2d(ctx_scr_.get(), GGML_TYPE_F32, blk_f32_w, 2 * G * SCR_SPARSE_BLKS);
    scr_slots_blk_ = ggml_new_tensor_1d(ctx_scr_.get(), GGML_TYPE_I32, 2 * G * SCR_SPARSE_BLKS);
    scr_cur_       = ggml_new_tensor_4d(ctx_scr_.get(), GGML_TYPE_Q8_0, D, n_ubatch_max_, G, 2);
    scr_mask_      = ggml_new_tensor_2d(ctx_scr_.get(), GGML_TYPE_F16, n_scr_sparse_, PREFILL_CHUNK);
    scr_pool_mask_ = ggml_new_tensor_2d(ctx_scr_.get(), GGML_TYPE_F16, n_pool_max_, PREFILL_CHUNK);
    ggml_set_name(scr_blk_f32_,   "qsa_scr_blk");
    ggml_set_name(scr_stage_blk_, "qsa_scr_stage");
    ggml_set_name(scr_slots_blk_, "qsa_scr_slots");
    ggml_set_name(scr_cur_,       "qsa_scr_cur");
    ggml_set_name(scr_mask_,      "qsa_scr_mask");
    ggml_set_name(scr_pool_mask_, "qsa_scr_pmask");

    scr_ = ggml_new_tensor_4d(ctx_scr_alias_.get(), GGML_TYPE_Q8_0, D, n_scr_sparse_, G, 2);
    ggml_set_name(scr_, "qsa_scr");
    GGML_ASSERT(ggml_nbytes(scr_) <= ggml_nbytes(scr_blk_f32_));

    // Decode layout
    const int64_t dec_blk_rows = 2 * G * (n_slot_tot_ / KPOOL) + N_TRASH_BLKS;
    for (auto & l : layers) {
        l.rkv_blk_f32 = ggml_new_tensor_2d(ctx_dec_.get(), GGML_TYPE_F32, blk_f32_w, dec_blk_rows);
        ggml_format_name(l.rkv_blk_f32, "qsa_rkv_blk-%d", l.il);
    }
    stage_blk_ = ggml_new_tensor_2d(ctx_dec_.get(), GGML_TYPE_F32, blk_f32_w, 2 * G * cap_blocks_);
    slots_blk_ = ggml_new_tensor_1d(ctx_dec_.get(), GGML_TYPE_I32, 2 * G * cap_blocks_);
    qsa_mask_  = ggml_new_tensor_2d(ctx_dec_.get(), GGML_TYPE_F16, n_slot_tot_, MAX_DEC_TOKENS);
    ggml_set_name(stage_blk_, "qsa_stage_blk");
    ggml_set_name(slots_blk_, "qsa_slots_blk");
    ggml_set_name(qsa_mask_,  "qsa_mask");

    for (auto & l : layers) {
        l.rkv = ggml_new_tensor_4d(ctx_dec_alias_.get(), GGML_TYPE_Q8_0, D, n_slot_tot_, G, 2);
        ggml_format_name(l.rkv, "qsa_rkv-%d", l.il);
        GGML_ASSERT(ggml_nbytes(l.rkv) <= ggml_nbytes(l.rkv_blk_f32));
    }

    // compute shared buffer size and placements
    const size_t align = ggml_backend_buft_get_alignment(buft_dev_);
    std::vector<std::pair<ggml_tensor *, size_t>> scr_place;
    size_t sz_scr = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx_scr_.get()); t != nullptr; t = ggml_get_next_tensor(ctx_scr_.get(), t)) {
        scr_place.emplace_back(t, sz_scr);
        sz_scr += GGML_PAD(ggml_backend_buft_get_alloc_size(buft_dev_, t), align);
    }

    std::vector<std::pair<ggml_tensor *, size_t>> dec_place;
    size_t sz_dec = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx_dec_.get()); t != nullptr; t = ggml_get_next_tensor(ctx_dec_.get(), t)) {
        dec_place.emplace_back(t, sz_dec);
        sz_dec += GGML_PAD(ggml_backend_buft_get_alloc_size(buft_dev_, t), align);
    }
    const size_t sz_shared = std::max(sz_scr, sz_dec);

    // 3. Host trigger tensors
    ctx_host_ = init_ctx((size_t) n_att * (KIND_COUNT + (size_t) max_pf_chunks_) + 4);
    for (auto & l : layers) {
        for (int k = 0; k < KIND_COUNT; ++k) {
            l.trig[k] = ggml_new_tensor_1d(ctx_host_.get(), GGML_TYPE_F32, 1);
            ggml_format_name(l.trig[k], "qsa_htrig%d-%d", k, l.il);
            trig_of[l.trig[k]] = { l.li, k };
        }
        l.trig_pf.resize(max_pf_chunks_, nullptr);
        for (int32_t ci = 0; ci < max_pf_chunks_; ++ci) {
            l.trig_pf[ci] = ggml_new_tensor_1d(ctx_host_.get(), GGML_TYPE_F32, 1);
            ggml_format_name(l.trig_pf[ci], "qsa_htrig_pf%d-%d", ci, l.il);
            trig_of[l.trig_pf[ci]] = { l.li, KIND_COUNT + ci };
        }
    }

    // host page layout
    page_kv_bytes_  = GGML_PAD((size_t) n_att * 2 * (size_t) G * (size_t) PAGE_ROWS * ROW, 64);
    page_idx_bytes_ = GGML_PAD((size_t) n_att * (size_t) PAGE_ROWS * (size_t) IDX_D * sizeof(ggml_fp16_t), 64);
    page_bytes_     = page_kv_bytes_ + page_idx_bytes_;

    seqs.resize(std::max<uint32_t>(1, n_seq_max));
    for (auto & q : seqs) {
        q.pages.resize(n_pages_max_);
        q.lru.resize(n_att);
        for (auto & lru : q.lru) {
            lru.reset(n_pool_max_, cap_blocks_);
        }
    }
    scr_lru_.reset(n_pool_max_, SCR_SPARSE_BLKS);

    tmp_blk_max_score_.assign(n_pool_max_, -INFINITY);
    tmp_blk_seen_.assign(n_pool_max_, 0);
    tmp_slot_pinned_.assign(std::max(cap_blocks_, SCR_SPARSE_BLKS), 0);
    tmp_unique_blks_.reserve((size_t) std::max(cap_blocks_, SCR_SPARSE_BLKS) * 2);
    tmp_evict_slots_.reserve((size_t) std::max(cap_blocks_, SCR_SPARSE_BLKS));

    if (no_alloc_) {
        auto attach_dummy = [](ggml_context * ctx, ggml_backend_buffer_t buf) {
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                t->buffer = buf;
            }
        };
        buf_idx_.reset(ggml_backend_buft_alloc_buffer(buft_dev_, 0));
        buf_shared_.reset(ggml_backend_buft_alloc_buffer(buft_dev_, 0));
        buf_host_trig_.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 0));
        if (!buf_idx_ || !buf_shared_ || !buf_host_trig_) {
            throw std::runtime_error("qsa-offload: failed to create no_alloc dummy buffers");
        }
        ggml_backend_buffer_set_usage(buf_idx_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_set_usage(buf_shared_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_set_usage(buf_host_trig_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        attach_dummy(ctx_idx_.get(),       buf_idx_.get());
        attach_dummy(ctx_scr_.get(),       buf_shared_.get());
        attach_dummy(ctx_scr_alias_.get(), buf_shared_.get());
        attach_dummy(ctx_dec_.get(),       buf_shared_.get());
        attach_dummy(ctx_dec_alias_.get(), buf_shared_.get());
        attach_dummy(ctx_host_.get(),      buf_host_trig_.get());
        return;
    }

    // Allocate real GPU buffers
    buf_idx_.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_idx_.get(), buft_dev_));
    if (!buf_idx_) {
        throw std::runtime_error("qsa-offload: failed to allocate GPU pooled indexer buffer");
    }
    ggml_backend_buffer_clear(buf_idx_.get(), 0);
    ggml_backend_buffer_set_usage(buf_idx_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (k_rot_ != nullptr) {
        const auto hk = qsa_gen_hadamard(k_rot_->ne[0]);
        ggml_backend_tensor_set(k_rot_, hk.data(), 0, ggml_nbytes(k_rot_));
    }
    if (v_rot_ != nullptr) {
        const auto hv = qsa_gen_hadamard(v_rot_->ne[0]);
        ggml_backend_tensor_set(v_rot_, hv.data(), 0, ggml_nbytes(v_rot_));
    }

    buf_shared_.reset(ggml_backend_buft_alloc_buffer(buft_dev_, sz_shared));
    if (!buf_shared_) {
        throw std::runtime_error("qsa-offload: failed to allocate GPU shared QSA working buffer");
    }
    ggml_backend_buffer_clear(buf_shared_.get(), 0);
    ggml_backend_buffer_set_usage(buf_shared_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    uint8_t * shared_base = (uint8_t *) ggml_backend_buffer_get_base(buf_shared_.get());
    for (const auto & kv : scr_place) {
        ggml_backend_tensor_alloc(buf_shared_.get(), kv.first, shared_base + kv.second);
    }
    ggml_backend_tensor_alloc(buf_shared_.get(), scr_, scr_blk_f32_->data);

    for (const auto & kv : dec_place) {
        ggml_backend_tensor_alloc(buf_shared_.get(), kv.first, shared_base + kv.second);
    }
    for (auto & l : layers) {
        ggml_backend_tensor_alloc(buf_shared_.get(), l.rkv, l.rkv_blk_f32->data);
    }

    // Allocate host trigger buffer as CPU weights so ggml_backend_sched splits at their readers and invokes sched_copy
    buf_host_trig_.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_host_.get(), ggml_backend_cpu_buffer_type()));
    if (!buf_host_trig_) {
        throw std::runtime_error("qsa-offload: failed to allocate host trigger buffer");
    }
    ggml_backend_buffer_clear(buf_host_trig_.get(), 0);
    ggml_backend_buffer_set_usage(buf_host_trig_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // Allocate pinned host staging buffer
    const int32_t max_q_tok    = std::max(MAX_DEC_TOKENS, PREFILL_CHUNK);
    const int32_t max_pm_patch = (n_ubatch_max_ + (int32_t) KPOOL - 1) / (int32_t) KPOOL + 4;
    const size_t sz_h_stage    = GGML_PAD(std::max(ggml_nbytes(stage_blk_), ggml_nbytes(scr_stage_blk_)), 64);
    const size_t sz_h_slots    = GGML_PAD(std::max(ggml_nbytes(slots_blk_), ggml_nbytes(scr_slots_blk_)), 64);
    const size_t sz_h_mask     = GGML_PAD(std::max(ggml_nbytes(qsa_mask_),  ggml_nbytes(scr_mask_)),      64);
    const size_t sz_h_pm       = GGML_PAD(ggml_nbytes(scr_pool_mask_), 64);
    const size_t sz_h_pm_patch = GGML_PAD((size_t) max_pm_patch * PREFILL_CHUNK * sizeof(ggml_fp16_t), 64);
    const size_t sz_h_ids      = GGML_PAD((size_t) N_TOP_POOL * max_q_tok * sizeof(int32_t), 64);
    const size_t sz_h_vals     = GGML_PAD((size_t) N_TOP_POOL * max_q_tok * sizeof(float), 64);
    const size_t sz_h_kraw_scr = GGML_PAD((size_t) IDX_D * n_ubatch_max_ * sizeof(float), 64);
    const size_t sz_h_kraw_dec = GGML_PAD((size_t) n_att * IDX_D * MAX_DEC_TOKENS * sizeof(float), 64);
    const size_t sz_h_tmp      = sz_h_stage + sz_h_slots + sz_h_mask + sz_h_pm + sz_h_pm_patch + sz_h_ids + sz_h_vals + sz_h_kraw_scr + sz_h_kraw_dec;

    buf_host_tmp_.reset(ggml_backend_buft_alloc_buffer(buft_host_, sz_h_tmp));
    if (!buf_host_tmp_) {
        throw std::runtime_error("qsa-offload: failed to allocate pinned host staging buffer");
    }
    ggml_backend_buffer_clear(buf_host_tmp_.get(), 0);
    uint8_t * hptr = (uint8_t *) ggml_backend_buffer_get_base(buf_host_tmp_.get());
    h_stage_blk_     = hptr;                        hptr += sz_h_stage;
    h_slots_blk_     = (int32_t *) hptr;            hptr += sz_h_slots;
    h_qsa_mask_      = (ggml_fp16_t *) hptr;        hptr += sz_h_mask;
    h_scr_pool_mask_ = (ggml_fp16_t *) hptr;        hptr += sz_h_pm;
    h_scr_pm_patch_  = (ggml_fp16_t *) hptr;        hptr += sz_h_pm_patch;
    h_ids_           = (int32_t *) hptr;            hptr += sz_h_ids;
    h_vals_          = (float *) hptr;              hptr += sz_h_vals;
    h_kraw_scr_      = (float *) hptr;              hptr += sz_h_kraw_scr;
    h_kraw_dec_      = (float *) hptr;              hptr += sz_h_kraw_dec;

    // Create dedicated copy stream and CUDA events
    backend_cp_.reset(ggml_backend_dev_init(dev_, nullptr));
    if (!backend_cp_) {
        throw std::runtime_error("qsa-offload: failed to initialize async copy stream backend");
    }
    for (auto & l : layers) {
        l.ev_sel.reset(ggml_backend_event_new(dev_));
        l.ev_up.reset(ggml_backend_event_new(dev_));
        l.ev_rb.reset(ggml_backend_event_new(dev_));
    }

    LLAMA_LOG_INFO("%s: Qwen4 native QSA host-RAM offload ready: n_ctx=%d, %d attn layers, GPU idx_k (%s) = %.2f MiB, GPU shared workset (dec_cap=%d, pf_blks=%d) = %.2f MiB, Host page = %.1f MiB / %d tok\n",
            __func__, n_rows_, n_att, ggml_type_name(idx_type_),
            ggml_backend_buffer_get_size(buf_idx_.get()) / 1048576.0,
            cap_, SCR_SPARSE_BLKS,
            ggml_backend_buffer_get_size(buf_shared_.get()) / 1048576.0,
            page_bytes_ / 1048576.0, PAGE_ROWS);
}

llama_qsa_store::~llama_qsa_store() {
    // backend_main_ is owned by llama_context and may already be destroyed during ~llama_context()
    if (backend_cp_) {
        ggml_backend_synchronize(backend_cp_.get());
    }
}

void llama_qsa_store::set_backends(const std::vector<ggml_backend_t> & backends) {
    backend_main_ = nullptr;
    for (auto * b : backends) {
        if (ggml_backend_get_device(b) == dev_) {
            backend_main_ = b;
            break;
        }
    }
}

void llama_qsa_store::commit_kraw_rb(layer_state & l) {
    if (!l.rb_pending) {
        return;
    }
    const float * src = h_kraw_dec_ + (size_t) l.li * IDX_D * MAX_DEC_TOKENS;
    page_runs(l.rb_p0, l.rb_p0 + l.rb_n, [&](int32_t p, int32_t n) {
        ggml_fp16_t * dst = host_idx_raw_ptr(l.rb_seq, l.li, p);
        const int32_t off = p - l.rb_p0;
        ggml_fp32_to_fp16_row(src + (size_t) off * IDX_D, dst, (int64_t) n * IDX_D);
    });
    l.rb_pending = false;
}

void llama_qsa_store::finish_rb() {
    bool any = false;
    for (const auto & l : layers) {
        if (l.rb_pending) {
            any = true;
            break;
        }
    }
    if (any && backend_cp_) {
        ggml_backend_synchronize(backend_cp_.get());
        for (auto & l : layers) {
            commit_kraw_rb(l);
        }
    }
}

void llama_qsa_store::synchronize() {
    if (backend_main_) {
        ggml_backend_synchronize(backend_main_);
    }
    if (backend_cp_) {
        ggml_backend_synchronize(backend_cp_.get());
    }
    for (auto & l : layers) {
        commit_kraw_rb(l);
    }
}

bool llama_qsa_store::reserve(llama_seq_id seq, int32_t n_pos) {
    if (no_alloc_ || n_pos <= 0) {
        return true;
    }
    if (seq < 0 || seq >= (int32_t) seqs.size() || n_pos > n_rows_) {
        return false;
    }
    auto & q = seqs[seq];
    const int32_t need_pages = (n_pos + PAGE_ROWS - 1) / PAGE_ROWS;
    for (int32_t pi = 0; pi < need_pages; ++pi) {
        if (q.pages[pi].base != nullptr) {
            continue;
        }
        q.pages[pi].buf.reset(ggml_backend_buft_alloc_buffer(buft_host_, page_bytes_));
        if (!q.pages[pi].buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate pinned host page %d (%.1f MiB)\n",
                    __func__, pi, page_bytes_ / 1048576.0);
            return false;
        }
        q.pages[pi].base    = (uint8_t *) ggml_backend_buffer_get_base(q.pages[pi].buf.get());
        q.pages[pi].off_idx = page_kv_bytes_;
        memset(q.pages[pi].base, 0, page_bytes_);
    }
    return true;
}

uint8_t * llama_qsa_store::host_kv_ptr(int32_t seq, int32_t li, int32_t kv, int32_t g, int32_t pos) const {
    const int32_t pi  = pos / PAGE_ROWS;
    const int32_t off = pos - pi * PAGE_ROWS;
    const auto & hp   = seqs[seq].pages[pi];
    GGML_ASSERT(hp.base != nullptr);
    const size_t stride_g  = (size_t) PAGE_ROWS * ROW;
    const size_t stride_kv = (size_t) G * stride_g;
    const size_t stride_l  = (size_t) 2 * stride_kv;
    return hp.base + (size_t) li * stride_l + (size_t) kv * stride_kv + (size_t) g * stride_g + (size_t) off * ROW;
}

ggml_fp16_t * llama_qsa_store::host_idx_raw_ptr(int32_t seq, int32_t li, int32_t pos) const {
    const int32_t pi  = pos / PAGE_ROWS;
    const int32_t off = pos - pi * PAGE_ROWS;
    const auto & hp   = seqs[seq].pages[pi];
    GGML_ASSERT(hp.base != nullptr);
    const size_t stride_l = (size_t) PAGE_ROWS * (size_t) IDX_D;
    ggml_fp16_t * base    = (ggml_fp16_t *) (hp.base + hp.off_idx);
    return base + (size_t) li * stride_l + (size_t) off * (size_t) IDX_D;
}

void llama_qsa_store::clear() {
    synchronize();
    for (auto & q : seqs) {
        q.n_host = 0;
        for (auto & lru : q.lru) {
            lru.reset(n_pool_max_, cap_blocks_);
        }
    }
    scr_lru_.reset(n_pool_max_, SCR_SPARSE_BLKS);
    if (!no_alloc_ && buf_idx_) {
        ggml_backend_buffer_clear(buf_idx_.get(), 0);
    }
    scr_mode_ = 0;
}

void llama_qsa_store::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    finish_rb();
    const int32_t s_lo = seq_id < 0 ? 0 : (int32_t) seq_id;
    const int32_t s_hi = seq_id < 0 ? (int32_t) seqs.size() : (int32_t) seq_id + 1;
    for (int32_t s = s_lo; s < s_hi; ++s) {
        auto & q = seqs[s];
        const int32_t rm0 = std::max<int32_t>(0, (int32_t) p0);
        const int32_t rm1 = p1 < 0 ? q.n_host : std::min<int32_t>(q.n_host, (int32_t) p1);
        if (rm0 >= rm1) {
            continue;
        }
        const int32_t b0 = rm0 / (int32_t) KPOOL;
        const int32_t b1 = (rm1 + (int32_t) KPOOL - 1) / (int32_t) KPOOL;
        for (auto & lru : q.lru) {
            for (int32_t b = b0; b < std::min(b1, n_pool_max_); ++b) {
                const int16_t sl = lru.blk_to_slot[b];
                if (sl >= 0) {
                    lru.slot_to_blk[sl] = -1;
                    lru.slot_stamp[sl]  = 0;
                    lru.blk_to_slot[b]  = -1;
                }
            }
        }
        if (rm1 >= q.n_host) {
            q.n_host = rm0;
        }
    }
}

void llama_qsa_store::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst) {
    finish_rb();
    if (seq_id_src == seq_id_dst) {
        return;
    }
    const auto & src = seqs[seq_id_src];
    auto &       dst = seqs[seq_id_dst];
    GGML_ASSERT(reserve(seq_id_dst, src.n_host));
    const int32_t n_pages = (src.n_host + PAGE_ROWS - 1) / PAGE_ROWS;
    for (int32_t pi = 0; pi < n_pages; ++pi) {
        if (src.pages[pi].base != nullptr) {
            memcpy(dst.pages[pi].base, src.pages[pi].base, page_bytes_);
        }
    }
    dst.n_host = src.n_host;
    for (auto & lru : dst.lru) {
        lru.reset(n_pool_max_, cap_blocks_);
    }
}

void llama_qsa_store::seq_keep(llama_seq_id seq_id) {
    for (int32_t s = 0; s < (int32_t) seqs.size(); ++s) {
        if (s != seq_id) {
            seq_rm(s, 0, -1);
        }
    }
}

bool llama_qsa_store::scr_alloc() {
    if (no_alloc_ || scr_mode_ == 1) {
        return true;
    }
    synchronize();
    // zero scr_blk_f32_ so aliased -inf bytes from decode qsa_mask_ can never become Q8_0 d=-inf -> NaN
    ggml_backend_tensor_memset(scr_blk_f32_, 0, 0, ggml_nbytes(scr_blk_f32_));
    // decode rkv will be overwritten by scr, so invalidate decode LRU
    for (auto & q : seqs) {
        for (auto & lru : q.lru) {
            lru.reset(n_pool_max_, cap_blocks_);
        }
    }
    scr_lru_.reset(n_pool_max_, SCR_SPARSE_BLKS);
    scr_mode_ = 1;
    return true;
}

bool llama_qsa_store::dec_alloc() {
    if (no_alloc_ || scr_mode_ == 2) {
        return true;
    }
    synchronize();
    // zero rkv_blk_f32 so aliased -inf bytes from prefill scr_mask_/scr_pool_mask_ can never become Q8_0 d=-inf -> NaN
    for (auto & l : layers) {
        ggml_backend_tensor_memset(l.rkv_blk_f32, 0, 0, ggml_nbytes(l.rkv_blk_f32));
    }
    for (auto & q : seqs) {
        for (auto & lru : q.lru) {
            lru.reset(n_pool_max_, cap_blocks_);
        }
    }
    scr_mode_ = 2;
    return true;
}

void llama_qsa_store::clear_active_graph_tensors() {
    for (auto & l : layers) {
        l.active_kraw = nullptr;
        std::fill(l.active_ids.begin(),  l.active_ids.end(),  nullptr);
        std::fill(l.active_vals.begin(), l.active_vals.end(), nullptr);
    }
}

void llama_qsa_store::set_active_graph_kraw(int32_t il, ggml_tensor * kraw) {
    layers.at(layer_of_il.at(il)).active_kraw = kraw;
}

void llama_qsa_store::set_active_graph_sel(int32_t il, int32_t ci, ggml_tensor * ids, ggml_tensor * vals) {
    auto & l = layers.at(layer_of_il.at(il));
    GGML_ASSERT(ci >= 0 && ci < (int32_t) l.active_ids.size());
    l.active_ids[ci]  = ids;
    l.active_vals[ci] = vals;
}

void llama_qsa_store::upload_idx_prev_raw(llama_seq_id seq, int32_t p_blk_start, int32_t n_prev) {
    if (no_alloc_ || n_prev <= 0) {
        return;
    }
    GGML_ASSERT(n_prev < KPOOL);
    finish_rb();
    std::vector<float> tmp((size_t) n_prev * IDX_D);
    for (const auto & l : layers) {
        for (int32_t k = 0; k < n_prev; ++k) {
            const ggml_fp16_t * src = host_idx_raw_ptr(seq, l.li, p_blk_start + k);
            ggml_fp16_to_fp32_row(src, tmp.data() + (size_t) k * IDX_D, IDX_D);
        }
        ggml_backend_tensor_set(l.idx_prev_raw, tmp.data(), 0, tmp.size() * sizeof(float));
    }
}

void llama_qsa_store::begin_prefill(const llama_ubatch & ub, bool sparse, int32_t n_pool_view) {
    finish_rb();
    scr_alloc();

    GGML_ASSERT(ub.n_seqs_unq == 1);
    ub_seq_         = (int32_t) ub.seq_id_unq[0];
    ub_n_tok_       = (int32_t) ub.n_tokens;
    ub_p0_          = ub.pos[0];
    ub_p1_          = ub_p0_ + ub_n_tok_;
    for (int32_t i = 0; i < ub_n_tok_; ++i) {
        GGML_ASSERT(ub.pos[i] == ub_p0_ + i && "qsa-offload requires contiguous positions in ubatch");
    }
    ub_pf_sparse_   = sparse;
    ub_pf_n_chunks_ = (ub_n_tok_ + PREFILL_CHUNK - 1) / PREFILL_CHUNK;
    ub_pf_n_pv_     = n_pool_view;

    GGML_ASSERT(reserve(ub_seq_, ub_p1_));
    seqs[ub_seq_].n_host = std::max(seqs[ub_seq_].n_host, ub_p1_);

    // For sparse QSA prefill, initialize the base [0..p0/4) = 0.0, [p0/4..n_pool_view) = -inf
    // in scr_pool_mask_ ONCE per ubatch; per-chunk updates only patch the <= 129 causal columns [p0/4..p1/4).
    if (sparse && !no_alloc_) {
        const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t f16_ninf = ggml_fp32_to_fp16(-INFINITY);
        const int32_t blk_lo = ub_p0_ / (int32_t) KPOOL;
        GGML_ASSERT(n_pool_view > 0 && n_pool_view <= n_pool_max_);
        for (int32_t r = 0; r < PREFILL_CHUNK; ++r) {
            ggml_fp16_t * row = h_scr_pool_mask_ + (size_t) r * n_pool_max_;
            std::fill(row, row + std::min(blk_lo, n_pool_view), f16_zero);
            if (blk_lo < n_pool_view) {
                std::fill(row + blk_lo, row + n_pool_view, f16_ninf);
            }
        }
        ggml_backend_t cp = backend_cp_.get();
        for (int32_t r = 0; r < PREFILL_CHUNK; ++r) {
            const size_t off = (size_t) r * scr_pool_mask_->nb[1];
            ggml_backend_tensor_set_async(cp, scr_pool_mask_, h_scr_pool_mask_ + (size_t) r * n_pool_max_, off, (size_t) n_pool_view * sizeof(ggml_fp16_t));
        }
        ggml_backend_synchronize(cp);
    }
}

void llama_qsa_store::begin_decode(const llama_ubatch & ub, int32_t n_slot_view) {
    finish_rb();
    dec_alloc();

    GGML_ASSERT(ub.n_seqs_unq == 1);
    GGML_ASSERT(ub.n_tokens <= (uint32_t) MAX_DEC_TOKENS);
    ub_seq_      = (int32_t) ub.seq_id_unq[0];
    ub_n_tok_    = (int32_t) ub.n_tokens;
    ub_p0_       = ub.pos[0];
    ub_p1_       = ub_p0_ + ub_n_tok_;
    ub_dec_n_sv_ = n_slot_view;
    for (int32_t i = 0; i < ub_n_tok_; ++i) {
        GGML_ASSERT(ub.pos[i] == ub_p0_ + i && "qsa-offload requires contiguous positions in ubatch");
    }
    GGML_ASSERT(reserve(ub_seq_, ub_p1_));
    seqs[ub_seq_].n_host = std::max(seqs[ub_seq_].n_host, ub_p1_);
}

ggml_tensor * llama_qsa_store::get_idx_k_2d(int32_t il) const {
    return layers.at(layer_of_il.at(il)).idx_k;
}

ggml_tensor * llama_qsa_store::get_idx_k_view(ggml_context * ctx, int32_t il, int64_t n_pool_view) const {
    ggml_tensor * k = layers.at(layer_of_il.at(il)).idx_k;
    GGML_ASSERT(n_pool_view > 0 && n_pool_view <= n_pool_max_);
    return ggml_view_3d(ctx, k, IDX_D, 1, n_pool_view, k->nb[1], k->nb[1], 0);
}

ggml_tensor * llama_qsa_store::get_idx_prev(ggml_context * ctx, int32_t il, int64_t n_prev) const {
    ggml_tensor * p = layers.at(layer_of_il.at(il)).idx_prev_raw;
    GGML_ASSERT(n_prev > 0 && n_prev < KPOOL);
    return ggml_view_2d(ctx, p, IDX_D, n_prev, p->nb[1], 0);
}

ggml_tensor * llama_qsa_store::get_scr_view(ggml_context * ctx, bool is_v, int64_t n, int64_t r0) const {
    GGML_ASSERT(r0 >= 0 && r0 + n <= n_scr_sparse_);
    return ggml_view_3d(ctx, scr_, D, n, G, scr_->nb[1], scr_->nb[2], (is_v ? scr_->nb[3] : 0) + (size_t) r0 * scr_->nb[1]);
}

ggml_tensor * llama_qsa_store::build_scr_set(ggml_context * ctx, bool is_v, ggml_tensor * cur, ggml_tensor * pos) const {
    ggml_tensor * dst = ggml_view_3d(ctx, scr_, D, n_scr_sparse_, G, scr_->nb[1], scr_->nb[2], is_v ? scr_->nb[3] : 0);
    return ggml_set_rows(ctx, dst, ggml_permute(ctx, cur, 0, 2, 1, 3), pos);
}

ggml_tensor * llama_qsa_store::build_scr_cur_set(ggml_context * ctx, bool is_v, ggml_tensor * cur, ggml_tensor * pos) const {
    ggml_tensor * dst = ggml_view_3d(ctx, scr_cur_, D, n_ubatch_max_, G, scr_cur_->nb[1], scr_cur_->nb[2], is_v ? scr_cur_->nb[3] : 0);
    return ggml_set_rows(ctx, dst, ggml_permute(ctx, cur, 0, 2, 1, 3), pos);
}

ggml_tensor * llama_qsa_store::get_scr_mask_view(ggml_context * ctx, int64_t n_mask_rows) const {
    GGML_ASSERT(n_mask_rows > 0 && n_mask_rows <= PREFILL_CHUNK);
    return ggml_view_2d(ctx, scr_mask_, n_scr_sparse_, n_mask_rows, scr_mask_->nb[1], 0);
}

ggml_tensor * llama_qsa_store::get_scr_pool_mask_view(ggml_context * ctx, int64_t n_pool_view, int64_t c_len) const {
    GGML_ASSERT(n_pool_view > 0 && n_pool_view <= n_pool_max_);
    GGML_ASSERT(c_len > 0 && c_len <= PREFILL_CHUNK);
    return ggml_view_2d(ctx, scr_pool_mask_, n_pool_view, c_len, scr_pool_mask_->nb[1], 0);
}

ggml_tensor * llama_qsa_store::get_rkv_view(ggml_context * ctx, int32_t il, bool is_v, int64_t n_slot_view) const {
    ggml_tensor * rkv = layers.at(layer_of_il.at(il)).rkv;
    GGML_ASSERT(n_slot_view > 0 && n_slot_view <= n_slot_tot_);
    return ggml_view_3d(ctx, rkv, D, n_slot_view, G, rkv->nb[1], rkv->nb[2], is_v ? rkv->nb[3] : 0);
}

ggml_tensor * llama_qsa_store::build_rkv_tail_set(ggml_context * ctx, int32_t il, bool is_v, ggml_tensor * cur, ggml_tensor * idxs) const {
    ggml_tensor * dst = get_rkv_view(ctx, il, is_v, n_slot_tot_);
    return ggml_set_rows(ctx, dst, ggml_permute(ctx, cur, 0, 2, 1, 3), idxs);
}

ggml_tensor * llama_qsa_store::get_qsa_mask_view(ggml_context * ctx, int64_t n_slot_view, int64_t n_mask_rows) const {
    GGML_ASSERT(n_slot_view > 0 && n_slot_view <= n_slot_tot_);
    GGML_ASSERT(n_mask_rows > 0 && n_mask_rows <= MAX_DEC_TOKENS);
    // contiguous row stride = n_slot_view * sizeof(fp16) so fattn_vec / fattn_mma see a compact mask
    return ggml_view_2d(ctx, qsa_mask_, n_slot_view, n_mask_rows, (size_t) n_slot_view * sizeof(ggml_fp16_t), 0);
}

ggml_tensor * llama_qsa_store::build_prefill_short_up(ggml_context * ctx, ggml_cgraph * gf, ggml_backend_sched_t sched, int32_t il, ggml_tensor * dep) const {
    const auto & l = layers.at(layer_of_il.at(il));
    return qsa_build_trigger(ctx, gf, sched, dev_, dep ? dep : dummy_f32_, l.trig[KIND_PREFILL_SHORT_UP], KIND_PREFILL_SHORT_UP, il);
}

ggml_tensor * llama_qsa_store::build_prefill_short_rb(ggml_context * ctx, ggml_cgraph * gf, ggml_backend_sched_t sched, int32_t il, ggml_tensor * dep) const {
    const auto & l = layers.at(layer_of_il.at(il));
    return qsa_build_trigger(ctx, gf, sched, dev_, dep ? dep : dummy_f32_, l.trig[KIND_PREFILL_SHORT_RB], KIND_PREFILL_SHORT_RB, il);
}

ggml_tensor * llama_qsa_store::build_prefill_commit(ggml_context * ctx, ggml_cgraph * gf, ggml_backend_sched_t sched, int32_t il, ggml_tensor * dep) const {
    const auto & l = layers.at(layer_of_il.at(il));
    return qsa_build_trigger(ctx, gf, sched, dev_, dep ? dep : dummy_f32_, l.trig[KIND_PREFILL_COMMIT], KIND_PREFILL_COMMIT, il);
}

ggml_tensor * llama_qsa_store::build_prefill_fetch_and_scatter(
        ggml_context *       ctx,
        ggml_cgraph *        gf,
        ggml_backend_sched_t sched,
        int32_t              il,
        int32_t              ci,
        ggml_tensor *        dep,
        int64_t              max_scatter_blocks) const {
    const auto & l = layers.at(layer_of_il.at(il));
    GGML_ASSERT(ci >= 0 && ci < (int32_t) l.trig_pf.size());
    ggml_tensor * trig = qsa_build_trigger(ctx, gf, sched, dev_, dep ? dep : dummy_f32_, l.trig_pf[ci], KIND_COUNT + ci, il);

    const int64_t n_rows_scatter = 2 * G * std::min<int64_t>(max_scatter_blocks, SCR_SPARSE_BLKS);
    if (n_rows_scatter > 0) {
        ggml_tensor * src = ggml_view_2d(ctx, scr_stage_blk_, scr_stage_blk_->ne[0], n_rows_scatter, scr_stage_blk_->nb[1], 0);
        ggml_tensor * idx = ggml_view_1d(ctx, scr_slots_blk_, n_rows_scatter, 0);
        ggml_tensor * sc  = ggml_set_rows(ctx, scr_blk_f32_, src, idx);
        ggml_format_name(sc, "qsa_pf_scatter_%d-%d", ci, il);
        ggml_build_forward_expand(gf, sc);
    }
    return trig;
}

ggml_tensor * llama_qsa_store::build_qsa_fetch_and_scatter(
        ggml_context *       ctx,
        ggml_cgraph *        gf,
        ggml_backend_sched_t sched,
        int32_t              il,
        ggml_tensor *        dep,
        int64_t              max_scatter_blocks) const {
    const auto & l = layers.at(layer_of_il.at(il));
    ggml_tensor * trig = qsa_build_trigger(ctx, gf, sched, dev_, dep ? dep : dummy_f32_, l.trig[KIND_QSA_FETCH], KIND_QSA_FETCH, il);

    const int64_t n_rows_scatter = 2 * G * std::min<int64_t>(max_scatter_blocks, cap_blocks_);
    if (n_rows_scatter > 0) {
        ggml_tensor * src = ggml_view_2d(ctx, stage_blk_, stage_blk_->ne[0], n_rows_scatter, stage_blk_->nb[1], 0);
        ggml_tensor * idx = ggml_view_1d(ctx, slots_blk_, n_rows_scatter, 0);
        ggml_tensor * sc  = ggml_set_rows(ctx, l.rkv_blk_f32, src, idx);
        ggml_format_name(sc, "qsa_scatter-%d", il);
        ggml_build_forward_expand(gf, sc);
    }
    return trig;
}

ggml_tensor * llama_qsa_store::build_qsa_rb(
        ggml_context *       ctx,
        ggml_cgraph *        gf,
        ggml_backend_sched_t sched,
        int32_t              il,
        ggml_tensor *        dep) const {
    const auto & l = layers.at(layer_of_il.at(il));
    return qsa_build_trigger(ctx, gf, sched, dev_, dep ? dep : dummy_f32_, l.trig[KIND_QSA_RB], KIND_QSA_RB, il);
}

void llama_qsa_store::patch_scr_pool_mask(ggml_backend_t cp, int32_t next_ci) {
    const int32_t blk_lo = ub_p0_ / (int32_t) KPOOL;
    const int32_t blk_hi = std::min<int32_t>(ub_pf_n_pv_, ub_p1_ / (int32_t) KPOOL);
    const int32_t n_cols = blk_hi - blk_lo;
    if (n_cols <= 0) {
        return;
    }
    const int32_t next_t0    = next_ci * PREFILL_CHUNK;
    const int32_t next_c_len = std::min(PREFILL_CHUNK, ub_n_tok_ - next_t0);
    const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t f16_ninf = ggml_fp32_to_fp16(-INFINITY);

    for (int32_t t = 0; t < next_c_len; ++t) {
        // Matches native llama_memory_hybrid_idx::set_input_kpool: pool b is visible iff it ends at or before pos
        const int32_t nv    = (ub_p0_ + next_t0 + t + 1) / (int32_t) KPOOL;
        ggml_fp16_t * patch = h_scr_pm_patch_ + (size_t) t * n_cols;
        const int32_t n_vis = std::clamp(nv - blk_lo, 0, n_cols);
        std::fill(patch, patch + n_vis, f16_zero);
        if (n_vis < n_cols) {
            std::fill(patch + n_vis, patch + n_cols, f16_ninf);
        }
        const size_t dst_off = (size_t) t * scr_pool_mask_->nb[1] + (size_t) blk_lo * sizeof(ggml_fp16_t);
        ggml_backend_tensor_set_async(cp, scr_pool_mask_, patch, dst_off, (size_t) n_cols * sizeof(ggml_fp16_t));
    }
}

void llama_qsa_store::handle_prefill_short_up(layer_state & l, ggml_backend_t main_be) {
    if (ub_p0_ <= 0) {
        return;
    }
    ggml_backend_t cp = backend_cp_.get();
    ggml_backend_event_record(l.ev_sel.get(), main_be);
    ggml_backend_event_wait(cp, l.ev_sel.get());

    for (int32_t kv = 0; kv < 2; ++kv) {
        for (int32_t g = 0; g < G; ++g) {
            page_runs(0, ub_p0_, [&](int32_t p, int32_t n) {
                const uint8_t * src = host_kv_ptr(ub_seq_, l.li, kv, g, p);
                const size_t dst_off = (size_t) kv * scr_->nb[3] + (size_t) g * scr_->nb[2] + (size_t) p * scr_->nb[1];
                ggml_backend_tensor_set_async(cp, scr_, src, dst_off, (size_t) n * ROW);
            });
        }
    }
    ggml_backend_event_record(l.ev_up.get(), cp);
    ggml_backend_event_wait(main_be, l.ev_up.get());
}

void llama_qsa_store::handle_prefill_short_rb(layer_state & l, ggml_backend_t main_be) {
    ggml_backend_t cp = backend_cp_.get();
    ggml_backend_event_record(l.ev_rb.get(), main_be);
    ggml_backend_event_wait(cp, l.ev_rb.get());

    for (int32_t kv = 0; kv < 2; ++kv) {
        for (int32_t g = 0; g < G; ++g) {
            page_runs(ub_p0_, ub_p1_, [&](int32_t p, int32_t n) {
                uint8_t * dst = host_kv_ptr(ub_seq_, l.li, kv, g, p);
                const size_t src_off = (size_t) kv * scr_->nb[3] + (size_t) g * scr_->nb[2] + (size_t) p * scr_->nb[1];
                ggml_backend_tensor_get_async(cp, scr_, dst, src_off, (size_t) n * ROW);
            });
        }
    }

    ggml_tensor * t_kraw = l.active_kraw;
    if (t_kraw != nullptr) {
        GGML_ASSERT(t_kraw->ne[0] == IDX_D && t_kraw->ne[1] == ub_n_tok_);
        ggml_backend_tensor_get_async(cp, t_kraw, h_kraw_scr_, 0, (size_t) IDX_D * ub_n_tok_ * sizeof(float));
    }

    ggml_backend_synchronize(cp);

    if (t_kraw != nullptr) {
        page_runs(ub_p0_, ub_p1_, [&](int32_t p, int32_t n) {
            ggml_fp16_t * dst = host_idx_raw_ptr(ub_seq_, l.li, p);
            const int32_t off = p - ub_p0_;
            ggml_fp32_to_fp16_row(h_kraw_scr_ + (size_t) off * IDX_D, dst, (int64_t) n * IDX_D);
        });
    }
}

void llama_qsa_store::handle_prefill_commit(layer_state & l, ggml_backend_t main_be) {
    ggml_backend_t cp = backend_cp_.get();
    ggml_backend_event_record(l.ev_rb.get(), main_be);
    ggml_backend_event_wait(cp, l.ev_rb.get());

    // Readback current ubatch K/V from scr_cur_[0..ub_n_tok_) + k_raw into pinned Host RAM
    // so blocks newly completed inside this ubatch are immediately available to later chunks of this same ubatch
    for (int32_t kv = 0; kv < 2; ++kv) {
        for (int32_t g = 0; g < G; ++g) {
            page_runs(ub_p0_, ub_p1_, [&](int32_t p, int32_t n) {
                uint8_t * dst = host_kv_ptr(ub_seq_, l.li, kv, g, p);
                const size_t src_off = (size_t) kv * scr_cur_->nb[3] + (size_t) g * scr_cur_->nb[2] + (size_t) (p - ub_p0_) * scr_cur_->nb[1];
                ggml_backend_tensor_get_async(cp, scr_cur_, dst, src_off, (size_t) n * ROW);
            });
        }
    }

    ggml_tensor * t_kraw = l.active_kraw;
    if (t_kraw != nullptr) {
        GGML_ASSERT(t_kraw->ne[0] == IDX_D && t_kraw->ne[1] == ub_n_tok_);
        ggml_backend_tensor_get_async(cp, t_kraw, h_kraw_scr_, 0, (size_t) IDX_D * ub_n_tok_ * sizeof(float));
    }

    ggml_backend_synchronize(cp);

    if (t_kraw != nullptr) {
        page_runs(ub_p0_, ub_p1_, [&](int32_t p, int32_t n) {
            ggml_fp16_t * dst = host_idx_raw_ptr(ub_seq_, l.li, p);
            const int32_t off = p - ub_p0_;
            ggml_fp32_to_fp16_row(h_kraw_scr_ + (size_t) off * IDX_D, dst, (int64_t) n * IDX_D);
        });
    }

    // Reset per-layer sparse prefill Block-LRU and patch scr_pool_mask_ for chunk 0
    scr_lru_.reset(n_pool_max_, SCR_SPARSE_BLKS);
    patch_scr_pool_mask(cp, 0);

    ggml_backend_event_record(l.ev_up.get(), cp);
    ggml_backend_event_wait(main_be, l.ev_up.get());
}

void llama_qsa_store::handle_prefill_fetch(layer_state & l, int32_t ci, ggml_backend_t main_be) {
    ggml_backend_t cp = backend_cp_.get();

    const int32_t t0    = ci * PREFILL_CHUNK;
    const int32_t c_len = std::min(PREFILL_CHUNK, ub_n_tok_ - t0);
    GGML_ASSERT(c_len > 0 && c_len <= PREFILL_CHUNK);

    ggml_tensor * t_ids  = l.active_ids[ci];
    ggml_tensor * t_vals = l.active_vals[ci];
    GGML_ASSERT(t_ids != nullptr && t_vals != nullptr);
    GGML_ASSERT(t_ids->ne[0] == N_TOP_POOL && t_ids->ne[1] == c_len);

    ggml_backend_event_record(l.ev_sel.get(), main_be);
    ggml_backend_event_wait(cp, l.ev_sel.get());

    ggml_backend_tensor_get_async(cp, t_ids,  h_ids_,  0, (size_t) N_TOP_POOL * c_len * sizeof(int32_t));
    ggml_backend_tensor_get_async(cp, t_vals, h_vals_, 0, (size_t) N_TOP_POOL * c_len * sizeof(float));
    ggml_backend_synchronize(cp);

    // 1. Collect unique valid complete blocks across all tokens in this chunk
    tmp_unique_blks_.clear();
    for (int32_t t = 0; t < c_len; ++t) {
        const int32_t nv       = (ub_p0_ + t0 + t + 1) / (int32_t) KPOOL;
        const int32_t * ids_t  = h_ids_  + (size_t) t * N_TOP_POOL;
        const float   * vals_t = h_vals_ + (size_t) t * N_TOP_POOL;
        for (int32_t k = 0; k < N_TOP_POOL; ++k) {
            const int32_t b = ids_t[k];
            const float   v = vals_t[k];
            if (b < 0 || b >= nv || !std::isfinite(v)) {
                continue;
            }
            if (!tmp_blk_seen_[b]) {
                tmp_blk_seen_[b]      = 1;
                tmp_blk_max_score_[b] = v;
                tmp_unique_blks_.push_back(b);
            } else if (v > tmp_blk_max_score_[b]) {
                tmp_blk_max_score_[b] = v;
            }
        }
    }
    if ((int32_t) tmp_unique_blks_.size() > SCR_SPARSE_BLKS) {
        total_truncations_++;
        std::nth_element(
            tmp_unique_blks_.begin(),
            tmp_unique_blks_.begin() + SCR_SPARSE_BLKS,
            tmp_unique_blks_.end(),
            [&](int32_t a, int32_t b) { return tmp_blk_max_score_[a] > tmp_blk_max_score_[b]; });
        for (size_t i = SCR_SPARSE_BLKS; i < tmp_unique_blks_.size(); ++i) {
            tmp_blk_seen_[tmp_unique_blks_[i]] = 0;
        }
        tmp_unique_blks_.resize(SCR_SPARSE_BLKS);
    }
    for (int32_t b : tmp_unique_blks_) {
        tmp_blk_seen_[b] = 0;
    }

    // 2. Per-layer prefill Block-LRU update (reuses blocks across adjacent 32-token chunks)
    scr_lru_.stamp++;
    std::fill(tmp_slot_pinned_.begin(), tmp_slot_pinned_.begin() + SCR_SPARSE_BLKS, 0);

    std::vector<int32_t> miss_blks;
    miss_blks.reserve(tmp_unique_blks_.size());
    for (int32_t b : tmp_unique_blks_) {
        const int16_t sl = scr_lru_.blk_to_slot[b];
        if (sl >= 0) {
            tmp_slot_pinned_[sl]    = 1;
            scr_lru_.slot_stamp[sl] = scr_lru_.stamp;
            total_hits_++;
        } else {
            miss_blks.push_back(b);
            total_misses_++;
        }
    }

    const int64_t max_scatter_blks = std::min<int64_t>(SCR_SPARSE_BLKS, (int64_t) c_len * N_TOP_POOL);
    const int64_t n_scatter_rows   = 2 * G * max_scatter_blks;
    const int32_t scr_tail_blks    = SCR_TAIL_CAP / (int32_t) KPOOL;
    const int32_t blk_per_head     = n_scr_sparse_ / (int32_t) KPOOL;
    const int32_t trash_base       = (int32_t) (2 * G * blk_per_head);
    const size_t  blk_bytes        = (size_t) KPOOL * ROW;

    // O(SCR_SPARSE_BLKS) single-pass victim selection (empty slots first, then oldest stamp via nth_element)
    const size_t n_miss = miss_blks.size();
    tmp_evict_slots_.clear();
    if (n_miss > 0) {
        for (int32_t sl = 0; sl < SCR_SPARSE_BLKS && tmp_evict_slots_.size() < n_miss; ++sl) {
            if (!tmp_slot_pinned_[sl] && scr_lru_.slot_to_blk[sl] < 0) {
                tmp_evict_slots_.push_back(sl);
            }
        }
        const size_t n_empty = tmp_evict_slots_.size();
        if (n_empty < n_miss) {
            for (int32_t sl = 0; sl < SCR_SPARSE_BLKS; ++sl) {
                if (!tmp_slot_pinned_[sl] && scr_lru_.slot_to_blk[sl] >= 0) {
                    tmp_evict_slots_.push_back(sl);
                }
            }
            GGML_ASSERT(tmp_evict_slots_.size() >= n_miss && "qsa_store: no unpinned prefill LRU slot available");
            if (tmp_evict_slots_.size() > n_miss) {
                std::nth_element(
                    tmp_evict_slots_.begin() + (ptrdiff_t) n_empty,
                    tmp_evict_slots_.begin() + (ptrdiff_t) n_miss,
                    tmp_evict_slots_.end(),
                    [&](int32_t a, int32_t b) { return scr_lru_.slot_stamp[a] < scr_lru_.slot_stamp[b]; });
            }
        }
    }

    int64_t miss_row = 0;
    for (size_t mi = 0; mi < n_miss; ++mi) {
        const int32_t b    = miss_blks[mi];
        const int32_t pick = tmp_evict_slots_[mi];
        const int32_t old_b = scr_lru_.slot_to_blk[pick];
        if (old_b >= 0) {
            scr_lru_.blk_to_slot[old_b] = -1;
        }
        scr_lru_.blk_to_slot[b]     = (int16_t) pick;
        scr_lru_.slot_to_blk[pick]  = b;
        scr_lru_.slot_stamp[pick]   = scr_lru_.stamp;
        tmp_slot_pinned_[pick]      = 1;

        const int32_t pos0 = b * (int32_t) KPOOL;
        for (int32_t kv = 0; kv < 2; ++kv) {
            for (int32_t g = 0; g < G; ++g) {
                const uint8_t * src = host_kv_ptr(ub_seq_, l.li, kv, g, pos0);
                memcpy(h_stage_blk_ + (size_t) miss_row * blk_bytes, src, blk_bytes);
                h_slots_blk_[miss_row] = (kv * (int32_t) G + g) * blk_per_head + (scr_tail_blks + pick);
                miss_row++;
            }
        }
    }
    GGML_ASSERT(miss_row <= n_scatter_rows);
    for (int64_t r = miss_row; r < n_scatter_rows; ++r) {
        h_slots_blk_[r] = trash_base + (int32_t) (r & (N_TRASH_BLKS - 1));
    }

    // 3. Build exact QSA F16 mask [n_scr_sparse_, n_mask_rows]:
    //    - complete blocks b < blk_t: exact top-512 selected by lightning_indexer in [SCR_TAIL_CAP .. n_scr_sparse_)
    //    - token's own incomplete block [4*blk_t .. pos] ONLY in [0 .. SCR_TAIL_CAP) (zero double-counting!)
    const int64_t n_mask_rows = GGML_PAD(c_len, 16);
    const ggml_fp16_t f16_ninf = ggml_fp32_to_fp16(-INFINITY);
    const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
    std::fill(h_qsa_mask_, h_qsa_mask_ + (size_t) n_scr_sparse_ * n_mask_rows, f16_ninf);

    const int32_t p_base = ((ub_p0_ + t0) / (int32_t) KPOOL) * (int32_t) KPOOL;
    const int32_t p_end  = ub_p0_ + t0 + c_len;
    GGML_ASSERT(p_end - p_base <= SCR_TAIL_CAP);

    for (int32_t t = 0; t < c_len; ++t) {
        ggml_fp16_t * row      = h_qsa_mask_ + (size_t) t * n_scr_sparse_;
        const int32_t pos      = ub_p0_ + t0 + t;
        const int32_t nv       = (pos + 1) / (int32_t) KPOOL;
        const int32_t n_tail   = (pos + 1) % (int32_t) KPOOL; // 0..3 (0 when pos completes a block)
        const int32_t * ids_t  = h_ids_  + (size_t) t * N_TOP_POOL;
        const float   * vals_t = h_vals_ + (size_t) t * N_TOP_POOL;

        for (int32_t k = 0; k < N_TOP_POOL; ++k) {
            const int32_t b = ids_t[k];
            if (b < 0 || b >= nv || !std::isfinite(vals_t[k])) {
                continue;
            }
            const int16_t sl = scr_lru_.blk_to_slot[b];
            if (sl >= 0) {
                const int32_t s0 = SCR_TAIL_CAP + (int32_t) sl * (int32_t) KPOOL;
                row[s0 + 0] = f16_zero;
                row[s0 + 1] = f16_zero;
                row[s0 + 2] = f16_zero;
                row[s0 + 3] = f16_zero;
            }
        }
        // own incomplete tail [pos - n_tail + 1 .. pos] ONLY (matches native QSA set_input_kpool)
        if (n_tail > 0) {
            const int32_t j0 = (pos - (n_tail - 1)) - p_base;
            const int32_t j1 = pos - p_base;
            for (int32_t j = j0; j <= j1; ++j) {
                row[j] = f16_zero;
            }
        }
    }

    // 4. Async H2D uploads on copy stream
    for (int32_t kv = 0; kv < 2; ++kv) {
        for (int32_t g = 0; g < G; ++g) {
            page_runs(p_base, p_end, [&](int32_t p, int32_t n) {
                const uint8_t * src = host_kv_ptr(ub_seq_, l.li, kv, g, p);
                const size_t dst_off = (size_t) kv * scr_->nb[3] + (size_t) g * scr_->nb[2] + (size_t) (p - p_base) * scr_->nb[1];
                ggml_backend_tensor_set_async(cp, scr_, src, dst_off, (size_t) n * ROW);
            });
        }
    }
    if (miss_row > 0) {
        ggml_backend_tensor_set_async(cp, scr_stage_blk_, h_stage_blk_, 0, (size_t) miss_row * blk_bytes);
    }
    if (n_scatter_rows > 0) {
        ggml_backend_tensor_set_async(cp, scr_slots_blk_, h_slots_blk_, 0, (size_t) n_scatter_rows * sizeof(int32_t));
    }
    ggml_backend_tensor_set_async(cp, scr_mask_, h_qsa_mask_, 0, (size_t) n_scr_sparse_ * n_mask_rows * sizeof(ggml_fp16_t));

    // Patch scr_pool_mask_ for next chunk while GPU hasn't started next chunk's indexer yet
    if (ci + 1 < ub_pf_n_chunks_) {
        patch_scr_pool_mask(cp, ci + 1);
    }

    ggml_backend_event_record(l.ev_up.get(), cp);
    ggml_backend_event_wait(main_be, l.ev_up.get());
}

void llama_qsa_store::handle_qsa_fetch(layer_state & l, ggml_backend_t main_be) {
    ggml_backend_t cp = backend_cp_.get();

    const int32_t n_pool_hist    = ub_p0_ / (int32_t) KPOOL;
    const int32_t n_pool_max_vis = ub_p1_ / (int32_t) KPOOL;
    const int32_t p_blk_start    = n_pool_hist * (int32_t) KPOOL;
    const int32_t n_tail_prev    = ub_p0_ - p_blk_start; // 0..3
    const bool    use_indexer    = n_pool_max_vis > N_TOP_POOL;
    const int32_t n_sv           = ub_dec_n_sv_;

    ggml_backend_event_record(l.ev_sel.get(), main_be);
    ggml_backend_event_wait(cp, l.ev_sel.get());

    if (use_indexer) {
        ggml_tensor * t_ids  = l.active_ids[0];
        ggml_tensor * t_vals = l.active_vals[0];
        GGML_ASSERT(t_ids != nullptr && t_vals != nullptr);
        GGML_ASSERT(t_ids->ne[0] == N_TOP_POOL && t_ids->ne[1] == ub_n_tok_);

        ggml_backend_tensor_get_async(cp, t_ids,  h_ids_,  0, (size_t) N_TOP_POOL * ub_n_tok_ * sizeof(int32_t));
        ggml_backend_tensor_get_async(cp, t_vals, h_vals_, 0, (size_t) N_TOP_POOL * ub_n_tok_ * sizeof(float));
        ggml_backend_synchronize(cp);
    } else {
        ggml_backend_synchronize(cp);
    }

    // 1. Collect unique valid historical blocks across all tokens in this ubatch
    tmp_unique_blks_.clear();
    if (!use_indexer) {
        for (int32_t b = 0; b < n_pool_hist; ++b) {
            tmp_unique_blks_.push_back(b);
        }
    } else {
        for (int32_t t = 0; t < ub_n_tok_; ++t) {
            const int32_t * ids_t  = h_ids_  + (size_t) t * N_TOP_POOL;
            const float   * vals_t = h_vals_ + (size_t) t * N_TOP_POOL;
            for (int32_t k = 0; k < N_TOP_POOL; ++k) {
                const int32_t b = ids_t[k];
                const float   v = vals_t[k];
                if (b < 0 || b >= n_pool_hist || !std::isfinite(v)) {
                    continue;
                }
                if (!tmp_blk_seen_[b]) {
                    tmp_blk_seen_[b]      = 1;
                    tmp_blk_max_score_[b] = v;
                    tmp_unique_blks_.push_back(b);
                } else if (v > tmp_blk_max_score_[b]) {
                    tmp_blk_max_score_[b] = v;
                }
            }
        }
        if ((int32_t) tmp_unique_blks_.size() > cap_blocks_) {
            total_truncations_++;
            std::nth_element(
                tmp_unique_blks_.begin(),
                tmp_unique_blks_.begin() + cap_blocks_,
                tmp_unique_blks_.end(),
                [&](int32_t a, int32_t b) { return tmp_blk_max_score_[a] > tmp_blk_max_score_[b]; });
            for (size_t i = cap_blocks_; i < tmp_unique_blks_.size(); ++i) {
                tmp_blk_seen_[tmp_unique_blks_[i]] = 0;
            }
            tmp_unique_blks_.resize(cap_blocks_);
        }
        for (int32_t b : tmp_unique_blks_) {
            tmp_blk_seen_[b] = 0;
        }
    }

    // 2. Block-LRU update (when !use_indexer, map b -> slot b so all active rows stay in [0 .. n_sv))
    layer_lru & lru = seqs[ub_seq_].lru[l.li];
    lru.stamp++;
    std::fill(tmp_slot_pinned_.begin(), tmp_slot_pinned_.begin() + cap_blocks_, 0);

    std::vector<int32_t> miss_blks;
    miss_blks.reserve(tmp_unique_blks_.size());
    for (int32_t b : tmp_unique_blks_) {
        const int16_t sl = lru.blk_to_slot[b];
        if (sl >= 0 && (use_indexer || sl == b)) {
            tmp_slot_pinned_[sl] = 1;
            lru.slot_stamp[sl]   = lru.stamp;
            total_hits_++;
        } else {
            miss_blks.push_back(b);
            total_misses_++;
        }
    }

    const int64_t max_scatter_blks = std::min<int64_t>(cap_blocks_, (int64_t) ub_n_tok_ * N_TOP_POOL);
    const int64_t n_scatter_rows   = 2 * G * max_scatter_blks;
    const int32_t tail_blks        = TAIL_CAP / (int32_t) KPOOL;
    const int32_t blk_per_head     = n_slot_tot_ / (int32_t) KPOOL;
    const int32_t trash_base       = (int32_t) (2 * G * blk_per_head);
    const size_t  blk_bytes        = (size_t) KPOOL * ROW;

    // O(cap_blocks) single-pass victim selection when use_indexer
    const size_t n_miss = miss_blks.size();
    tmp_evict_slots_.clear();
    if (use_indexer && n_miss > 0) {
        for (int32_t sl = 0; sl < cap_blocks_ && tmp_evict_slots_.size() < n_miss; ++sl) {
            if (!tmp_slot_pinned_[sl] && lru.slot_to_blk[sl] < 0) {
                tmp_evict_slots_.push_back(sl);
            }
        }
        const size_t n_empty = tmp_evict_slots_.size();
        if (n_empty < n_miss) {
            for (int32_t sl = 0; sl < cap_blocks_; ++sl) {
                if (!tmp_slot_pinned_[sl] && lru.slot_to_blk[sl] >= 0) {
                    tmp_evict_slots_.push_back(sl);
                }
            }
            GGML_ASSERT(tmp_evict_slots_.size() >= n_miss && "qsa_store: no unpinned LRU slot available");
            if (tmp_evict_slots_.size() > n_miss) {
                std::nth_element(
                    tmp_evict_slots_.begin() + (ptrdiff_t) n_empty,
                    tmp_evict_slots_.begin() + (ptrdiff_t) n_miss,
                    tmp_evict_slots_.end(),
                    [&](int32_t a, int32_t b) { return lru.slot_stamp[a] < lru.slot_stamp[b]; });
            }
        }
    }

    int64_t miss_row = 0;
    for (size_t mi = 0; mi < n_miss; ++mi) {
        const int32_t b = miss_blks[mi];
        int32_t pick = -1;
        if (!use_indexer) {
            pick = b;
            GGML_ASSERT(pick < cap_blocks_);
            if (lru.blk_to_slot[b] >= 0 && lru.blk_to_slot[b] != pick) {
                lru.slot_to_blk[lru.blk_to_slot[b]] = -1;
            }
        } else {
            pick = tmp_evict_slots_[mi];
        }
        const int32_t old_b = lru.slot_to_blk[pick];
        if (old_b >= 0 && old_b != b) {
            lru.blk_to_slot[old_b] = -1;
        }
        lru.blk_to_slot[b]     = (int16_t) pick;
        lru.slot_to_blk[pick]  = b;
        lru.slot_stamp[pick]   = lru.stamp;
        tmp_slot_pinned_[pick] = 1;

        const int32_t pos0 = b * (int32_t) KPOOL;
        for (int32_t kv = 0; kv < 2; ++kv) {
            for (int32_t g = 0; g < G; ++g) {
                const uint8_t * src = host_kv_ptr(ub_seq_, l.li, kv, g, pos0);
                memcpy(h_stage_blk_ + (size_t) miss_row * blk_bytes, src, blk_bytes);
                h_slots_blk_[miss_row] = (kv * (int32_t) G + g) * blk_per_head + (tail_blks + pick);
                miss_row++;
            }
        }
    }
    GGML_ASSERT(miss_row <= n_scatter_rows);
    for (int64_t r = miss_row; r < n_scatter_rows; ++r) {
        h_slots_blk_[r] = trash_base + (int32_t) (r & (N_TRASH_BLKS - 1));
    }

    // 3. Build exact per-token F16 FlashAttention mask [n_sv, n_mask_rows]
    //    Tail sits at [0 .. TAIL_CAP), LRU slots sit at [TAIL_CAP .. n_sv)
    const int64_t n_mask_rows = GGML_PAD(ub_n_tok_, 16);
    const ggml_fp16_t f16_ninf = ggml_fp32_to_fp16(-INFINITY);
    const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
    std::fill(h_qsa_mask_, h_qsa_mask_ + (size_t) n_sv * n_mask_rows, f16_ninf);

    for (int32_t t = 0; t < ub_n_tok_; ++t) {
        ggml_fp16_t * row = h_qsa_mask_ + (size_t) t * n_sv;
        if (!use_indexer) {
            for (int32_t b = 0; b < n_pool_hist; ++b) {
                const int16_t sl = lru.blk_to_slot[b];
                if (sl >= 0) {
                    const int32_t s0 = TAIL_CAP + (int32_t) sl * (int32_t) KPOOL;
                    GGML_ASSERT(s0 + 3 < n_sv);
                    row[s0 + 0] = f16_zero;
                    row[s0 + 1] = f16_zero;
                    row[s0 + 2] = f16_zero;
                    row[s0 + 3] = f16_zero;
                }
            }
            for (int32_t j = 0; j <= n_tail_prev + t; ++j) {
                row[j] = f16_zero;
            }
        } else {
            const int32_t pos    = ub_p0_ + t;
            const int32_t nv     = (pos + 1) / (int32_t) KPOOL;
            const int32_t n_tail = (pos + 1) % (int32_t) KPOOL; // 0..3
            const int32_t * ids_t  = h_ids_  + (size_t) t * N_TOP_POOL;
            const float   * vals_t = h_vals_ + (size_t) t * N_TOP_POOL;
            for (int32_t k = 0; k < N_TOP_POOL; ++k) {
                const int32_t b = ids_t[k];
                if (b < 0 || b >= nv || !std::isfinite(vals_t[k])) {
                    continue;
                }
                if (b < n_pool_hist) {
                    const int16_t sl = lru.blk_to_slot[b];
                    if (sl >= 0) {
                        const int32_t s0 = TAIL_CAP + (int32_t) sl * (int32_t) KPOOL;
                        GGML_ASSERT(s0 + 3 < n_sv);
                        row[s0 + 0] = f16_zero;
                        row[s0 + 1] = f16_zero;
                        row[s0 + 2] = f16_zero;
                        row[s0 + 3] = f16_zero;
                    }
                } else {
                    // block completed inside this decode ubatch lives in tail [0 .. TAIL_CAP)
                    const int32_t j0 = (b - n_pool_hist) * (int32_t) KPOOL;
                    GGML_ASSERT(j0 + 3 < TAIL_CAP);
                    row[j0 + 0] = f16_zero;
                    row[j0 + 1] = f16_zero;
                    row[j0 + 2] = f16_zero;
                    row[j0 + 3] = f16_zero;
                }
            }
            // own incomplete tail [pos - n_tail + 1 .. pos] ONLY (matches native QSA set_input_kpool)
            if (n_tail > 0) {
                const int32_t j1 = n_tail_prev + t;
                const int32_t j0 = j1 - (n_tail - 1);
                for (int32_t j = j0; j <= j1; ++j) {
                    row[j] = f16_zero;
                }
            }
        }
    }

    // 4. Async H2D uploads on copy stream
    if (n_tail_prev > 0) {
        for (int32_t kv = 0; kv < 2; ++kv) {
            for (int32_t g = 0; g < G; ++g) {
                const uint8_t * src = host_kv_ptr(ub_seq_, l.li, kv, g, p_blk_start);
                const size_t dst_off = (size_t) kv * l.rkv->nb[3] + (size_t) g * l.rkv->nb[2];
                ggml_backend_tensor_set_async(cp, l.rkv, src, dst_off, (size_t) n_tail_prev * ROW);
            }
        }
    }
    if (miss_row > 0) {
        ggml_backend_tensor_set_async(cp, stage_blk_, h_stage_blk_, 0, (size_t) miss_row * blk_bytes);
    }
    if (n_scatter_rows > 0) {
        ggml_backend_tensor_set_async(cp, slots_blk_, h_slots_blk_, 0, (size_t) n_scatter_rows * sizeof(int32_t));
    }
    ggml_backend_tensor_set_async(cp, qsa_mask_, h_qsa_mask_, 0, (size_t) n_sv * n_mask_rows * sizeof(ggml_fp16_t));

    ggml_backend_event_record(l.ev_up.get(), cp);
    ggml_backend_event_wait(main_be, l.ev_up.get());
}

void llama_qsa_store::handle_qsa_rb(layer_state & l, ggml_backend_t main_be) {
    ggml_backend_t cp = backend_cp_.get();
    const int32_t n_tail_prev = ub_p0_ % (int32_t) KPOOL;

    ggml_backend_event_record(l.ev_rb.get(), main_be);
    ggml_backend_event_wait(cp, l.ev_rb.get());

    // non-blocking async D2H of newly written K/V rows from rkv[n_tail_prev .. n_tail_prev + ub_n_tok_)
    for (int32_t kv = 0; kv < 2; ++kv) {
        for (int32_t g = 0; g < G; ++g) {
            page_runs(ub_p0_, ub_p1_, [&](int32_t p, int32_t n) {
                uint8_t * dst = host_kv_ptr(ub_seq_, l.li, kv, g, p);
                const size_t src_off = (size_t) kv * l.rkv->nb[3] + (size_t) g * l.rkv->nb[2] + (size_t) (n_tail_prev + (p - ub_p0_)) * l.rkv->nb[1];
                ggml_backend_tensor_get_async(cp, l.rkv, dst, src_off, (size_t) n * ROW);
            });
        }
    }

    ggml_tensor * t_kraw = l.active_kraw;
    if (t_kraw != nullptr) {
        GGML_ASSERT(t_kraw->ne[0] == IDX_D && t_kraw->ne[1] == ub_n_tok_);
        float * dst = h_kraw_dec_ + (size_t) l.li * IDX_D * MAX_DEC_TOKENS;
        ggml_backend_tensor_get_async(cp, t_kraw, dst, 0, (size_t) IDX_D * ub_n_tok_ * sizeof(float));
        l.rb_pending = true;
        l.rb_seq     = ub_seq_;
        l.rb_p0      = ub_p0_;
        l.rb_n       = ub_n_tok_;
    }
}

bool llama_qsa_store::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    GGML_UNUSED(dst);
    GGML_UNUSED(graph);
    auto it = trig_of.find(src);
    if (it == trig_of.end()) {
        return false;
    }

    layer_state & l = layers[it->second.first];
    const int32_t k = it->second.second;

    if (k == KIND_PREFILL_SHORT_UP) {
        handle_prefill_short_up(l, backend);
        return true;
    }
    if (k == KIND_PREFILL_SHORT_RB) {
        handle_prefill_short_rb(l, backend);
        return true;
    }
    if (k == KIND_PREFILL_COMMIT) {
        handle_prefill_commit(l, backend);
        return true;
    }
    if (k >= KIND_COUNT) {
        handle_prefill_fetch(l, k - KIND_COUNT, backend);
        return true;
    }
    if (k == KIND_QSA_FETCH) {
        handle_qsa_fetch(l, backend);
        return true;
    }
    if (k == KIND_QSA_RB) {
        handle_qsa_rb(l, backend);
        return true;
    }

    return false;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_qsa_store::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb;
    if (no_alloc_) {
        const size_t align = ggml_backend_buft_get_alignment(buft_dev_);
        size_t sz_idx = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_idx_.get()); t != nullptr; t = ggml_get_next_tensor(ctx_idx_.get(), t)) {
            sz_idx += GGML_PAD(ggml_backend_buft_get_alloc_size(buft_dev_, t), align);
        }
        size_t sz_scr = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_scr_.get()); t != nullptr; t = ggml_get_next_tensor(ctx_scr_.get(), t)) {
            sz_scr += GGML_PAD(ggml_backend_buft_get_alloc_size(buft_dev_, t), align);
        }
        size_t sz_dec = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_dec_.get()); t != nullptr; t = ggml_get_next_tensor(ctx_dec_.get(), t)) {
            sz_dec += GGML_PAD(ggml_backend_buft_get_alloc_size(buft_dev_, t), align);
        }
        mb[buft_dev_] += sz_idx + std::max(sz_scr, sz_dec);
        return mb;
    }
    if (buf_idx_) {
        mb[buft_dev_] += ggml_backend_buffer_get_size(buf_idx_.get());
    }
    if (buf_shared_) {
        mb[buft_dev_] += ggml_backend_buffer_get_size(buf_shared_.get());
    }
    if (buf_host_trig_) {
        mb[buft_host_] += ggml_backend_buffer_get_size(buf_host_trig_.get());
    }
    if (buf_host_tmp_) {
        mb[buft_host_] += ggml_backend_buffer_get_size(buf_host_tmp_.get());
    }
    for (const auto & q : seqs) {
        for (const auto & hp : q.pages) {
            if (hp.buf) {
                mb[buft_host_] += ggml_backend_buffer_get_size(hp.buf.get());
            }
        }
    }
    return mb;
}
