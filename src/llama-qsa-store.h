#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama.h"

#include <cstdint>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

struct llama_model;
struct llama_ubatch;

// Qwen4 native QSA host-RAM KV offload store:
//   - Permanent GPU buffer: pooled QSAIndexer keys idx_k[10] (F16 / Q8_0 / Q4_0) + 3-row boundary raw key buffer
//   - Shared GPU buffer (aliased between prefill and decode, zero extra VRAM):
//       * Prefill mode: 33,024-row Q8_0 sparse working set (256 tail + 8,192 4-token LRU blocks) + scatter staging + masks
//       * Decode mode:  per-layer rkv[10] (256 tail + cap evictable 4-token LRU blocks) + scatter staging + F16 mask
//   - Lazy-allocated Pinned Host RAM pages (8,192 tokens/page):
//       * Exact Q8_0 K/V for all 10 full-attention layers + F16 raw indexer keys
class llama_qsa_store {
public:
    static constexpr int32_t PAGE_ROWS       = 8192; // tokens per lazy pinned host page (~105 MiB/page)
    static constexpr int32_t MAX_DEC_TOKENS  = 16;   // max tokens in decode/DMTP-verify path
    static constexpr int32_t TAIL_CAP        = 256;  // decode tail slots [0 .. TAIL_CAP)
    static constexpr int32_t PREFILL_CHUNK   = 64;   // query tokens per sparse QSA prefill sub-chunk
    static constexpr int32_t SCR_TAIL_CAP    = 256;  // prefill tail slots [0 .. SCR_TAIL_CAP)
    static constexpr int32_t SCR_SPARSE_BLKS = 8192; // prefill LRU block slots (32,768 rows -> 33,024 total, triggers wide sparse MMA_F16)
    static constexpr int32_t N_TRASH_BLKS    = 32;   // power-of-2 dump block rows at end of blk_f32 for no-op scatter

    enum trig_kind : int32_t {
        KIND_PREFILL_SHORT_UP = 0, // short dense prefill (p0 + nt <= 2052): upload [0..p0) into scr_
        KIND_PREFILL_SHORT_RB = 1, // short dense prefill: readback [p0..p1) + k_raw into h_pages
        KIND_PREFILL_COMMIT   = 2, // sparse prefill: readback scr_cur_ + k_raw into h_pages, init scr_lru_ & chunk-0 pool_mask
        KIND_QSA_FETCH        = 3, // decode: read top-512 ids/vals, Block-LRU update, upload misses + tail + qsa_mask
        KIND_QSA_RB           = 4, // decode: async non-blocking D2H of newly written K/V rows + k_raw into h_pages
        KIND_COUNT            = 5,
        // sparse prefill per-chunk fetch triggers start at KIND_COUNT + ci (ci = 0 .. max_prefill_chunks - 1)
    };

    llama_qsa_store(
            const llama_model & model,
            uint32_t            n_ctx_seq,
            uint32_t            n_seq_max,
            uint32_t            n_ubatch,
            ggml_type           idx_type,
            uint32_t            resident_cap,
            bool                no_alloc);
    ~llama_qsa_store();

    llama_qsa_store(const llama_qsa_store &) = delete;
    llama_qsa_store & operator=(const llama_qsa_store &) = delete;

    // geometry queries
    int64_t head_dim()        const { return D; }
    int64_t n_head_kv()       const { return G; }
    int64_t idx_dim()         const { return IDX_D; }
    int64_t kpool()           const { return KPOOL; }
    int64_t n_top_pool()      const { return N_TOP_POOL; }
    int32_t n_rows()          const { return n_rows_; }
    int32_t n_pool_max()      const { return n_pool_max_; }
    int32_t cap_slots()       const { return cap_; }
    int32_t cap_blocks()      const { return cap_blocks_; }
    int32_t n_slot_tot()      const { return n_slot_tot_; }
    int32_t n_scr_sparse()    const { return n_scr_sparse_; }
    int32_t max_pf_chunks()   const { return max_pf_chunks_; }
    int32_t n_att_layers()    const { return (int32_t) layers.size(); }
    bool    has_layer(int32_t il) const { return layer_of_il.count(il) > 0; }
    int32_t first_att_il()    const { return layers.empty() ? -1 : layers.front().il; }
    ggml_type idx_type()      const { return idx_type_; }

    // bind main compute backend (from llama_context::sched_new)
    void set_backends(const std::vector<ggml_backend_t> & backends);

    // ensure lazy pinned host pages exist for [0, n_pos) of seq
    bool reserve(llama_seq_id seq, int32_t n_pos);

    // synchronize copy stream & finalize pending async k_raw readbacks
    void synchronize();
    void finish_rb();

    // sequence management
    void clear();
    void seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1);
    void seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst);
    void seq_keep(llama_seq_id seq_id);

    // mode switch (prefill vs decode share buf_shared_)
    bool scr_alloc();
    bool dec_alloc();

    // per-ubatch setup (called in llm_graph_input_qsa_offload::set_input)
    void begin_prefill(const llama_ubatch & ub, bool sparse, int32_t n_pool_view);
    void begin_decode (const llama_ubatch & ub, int32_t n_slot_view);

    // sched_copy callback invoked by ggml_backend_sched on trigger tensor copy
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // tensor accessors for graph building
    ggml_tensor * get_idx_k_2d   (int32_t il) const; // [IDX_D, n_pool_max] (F16/Q8_0/Q4_0)
    ggml_tensor * get_idx_k_view (ggml_context * ctx, int32_t il, int64_t n_pool_view) const; // [IDX_D, 1, n_pool_view]
    ggml_tensor * get_idx_prev   (ggml_context * ctx, int32_t il, int64_t n_prev) const;      // [IDX_D, n_prev] F32
    ggml_tensor * get_k_rot      () const { return k_rot_; } // [n_rot_k, n_rot_k] F32 Walsh-Hadamard (nullable)
    ggml_tensor * get_v_rot      () const { return v_rot_; } // [n_rot_v, n_rot_v] F32 Walsh-Hadamard (nullable)

    // prefill tensors
    ggml_tensor * get_scr_view           (ggml_context * ctx, bool is_v, int64_t n, int64_t r0 = 0) const; // [D, n, G] Q8_0
    ggml_tensor * build_scr_set          (ggml_context * ctx, bool is_v, ggml_tensor * cur, ggml_tensor * pos) const;
    ggml_tensor * build_scr_cur_set      (ggml_context * ctx, bool is_v, ggml_tensor * cur, ggml_tensor * pos) const;
    ggml_tensor * get_scr_mask_view      (ggml_context * ctx, int64_t n_mask_rows) const; // [n_scr_sparse, n_mask_rows] F16
    ggml_tensor * get_scr_pool_mask_view (ggml_context * ctx, int64_t n_pool_view, int64_t c_len) const; // [n_pool_view, c_len] F16

    // decode tensors
    ggml_tensor * get_rkv_view      (ggml_context * ctx, int32_t il, bool is_v, int64_t n_slot_view) const; // [D, n_slot_view, G] Q8_0
    ggml_tensor * build_rkv_tail_set(ggml_context * ctx, int32_t il, bool is_v, ggml_tensor * cur, ggml_tensor * idxs) const;
    ggml_tensor * get_qsa_mask_view (ggml_context * ctx, int64_t n_slot_view, int64_t n_mask_rows) const; // [n_slot_view, n_mask_rows] F16

    // prefill triggers & scatter (return trigger tensor so downstream ops can add an explicit DAG edge)
    ggml_tensor * build_prefill_short_up (ggml_context * ctx, ggml_cgraph * gf, ggml_backend_sched_t sched, int32_t il, ggml_tensor * dep) const;
    ggml_tensor * build_prefill_short_rb (ggml_context * ctx, ggml_cgraph * gf, ggml_backend_sched_t sched, int32_t il, ggml_tensor * dep) const;
    ggml_tensor * build_prefill_commit   (ggml_context * ctx, ggml_cgraph * gf, ggml_backend_sched_t sched, int32_t il, ggml_tensor * dep) const;
    ggml_tensor * build_prefill_fetch_and_scatter(
            ggml_context *       ctx,
            ggml_cgraph *        gf,
            ggml_backend_sched_t sched,
            int32_t              il,
            int32_t              ci,
            ggml_tensor *        dep,
            int64_t              max_scatter_blocks) const;

    // decode triggers & scatter
    ggml_tensor * build_qsa_fetch_and_scatter(
            ggml_context *       ctx,
            ggml_cgraph *        gf,
            ggml_backend_sched_t sched,
            int32_t              il,
            ggml_tensor *        dep,
            int64_t              max_scatter_blocks) const;

    ggml_tensor * build_qsa_rb(
            ggml_context *       ctx,
            ggml_cgraph *        gf,
            ggml_backend_sched_t sched,
            int32_t              il,
            ggml_tensor *        dep) const;

    // upload the 0..3 previous raw indexer keys for all attention layers (called in set_input before graph eval)
    void upload_idx_prev_raw(llama_seq_id seq, int32_t p_blk_start, int32_t n_prev);

    // bind active graph's per-layer output tensor pointers before graph_compute
    void clear_active_graph_tensors();
    void set_active_graph_kraw(int32_t il, ggml_tensor * kraw);
    void set_active_graph_sel (int32_t il, int32_t ci, ggml_tensor * ids, ggml_tensor * vals);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // diagnostic counters
    int64_t stat_hits()        const { return total_hits_; }
    int64_t stat_misses()      const { return total_misses_; }
    int64_t stat_truncations() const { return total_truncations_; }

private:
    struct host_page {
        ggml_backend_buffer_ptr buf;
        uint8_t * base    = nullptr;
        size_t    off_idx = 0; // offset of F16 raw indexer keys after Q8_0 K/V section
    };

    struct layer_lru {
        std::vector<int16_t>  blk_to_slot; // [n_pool_max], -1 if not resident
        std::vector<int32_t>  slot_to_blk; // [cap_blocks], -1 if empty
        std::vector<uint64_t> slot_stamp;  // [cap_blocks]
        uint64_t              stamp = 0;

        void reset(int32_t n_pool_max, int32_t cap_blks) {
            blk_to_slot.assign(n_pool_max, -1);
            slot_to_blk.assign(cap_blks, -1);
            slot_stamp.assign(cap_blks, 0);
            stamp = 0;
        }
    };

    struct layer_state {
        int32_t il = -1;
        int32_t li = -1;

        ggml_tensor * idx_k        = nullptr; // [IDX_D, n_pool_max] (idx_type)
        ggml_tensor * idx_prev_raw = nullptr; // [IDX_D, KPOOL - 1] F32
        ggml_tensor * rkv_blk_f32  = nullptr; // [KPOOL*ROW/4, 2*G*(n_slot_tot/KPOOL) + N_TRASH_BLKS] F32
        ggml_tensor * rkv          = nullptr; // [D, n_slot_tot, G, 2] Q8_0 (alias of rkv_blk_f32)

        ggml_tensor * trig[KIND_COUNT] = {};
        std::vector<ggml_tensor *> trig_pf; // [max_pf_chunks_]

        ggml_backend_event_ptr ev_sel;
        ggml_backend_event_ptr ev_up;
        ggml_backend_event_ptr ev_rb;

        // pending async k_raw readback range for finish_rb()
        bool    rb_pending = false;
        int32_t rb_seq     = 0;
        int32_t rb_p0      = 0;
        int32_t rb_n       = 0;

        // active graph output tensors bound by llm_graph_input_qsa_offload::set_input()
        ggml_tensor * active_kraw = nullptr;
        std::vector<ggml_tensor *> active_ids;  // [1] for decode, [max_pf_chunks_] for sparse prefill
        std::vector<ggml_tensor *> active_vals;
    };

    struct seq_state {
        int32_t n_host = 0;
        std::vector<host_page> pages; // [n_pages_max], allocated lazily
        std::vector<layer_lru> lru;   // [n_att]
    };

    // layout helpers
    uint8_t * host_kv_ptr (int32_t seq, int32_t li, int32_t kv, int32_t g, int32_t pos) const;
    ggml_fp16_t * host_idx_raw_ptr(int32_t seq, int32_t li, int32_t pos) const;

    template <typename F>
    static void page_runs(int32_t p0, int32_t p1, F && fn) {
        for (int32_t p = p0; p < p1; ) {
            const int32_t n = std::min(p1, (p / PAGE_ROWS + 1) * PAGE_ROWS) - p;
            fn(p, n);
            p += n;
        }
    }

    void patch_scr_pool_mask(ggml_backend_t cp, int32_t next_ci);
    void handle_prefill_short_up (layer_state & l, ggml_backend_t main_be);
    void handle_prefill_short_rb (layer_state & l, ggml_backend_t main_be);
    void handle_prefill_commit   (layer_state & l, ggml_backend_t main_be);
    void handle_prefill_fetch    (layer_state & l, int32_t ci, ggml_backend_t main_be);
    void handle_qsa_fetch        (layer_state & l, ggml_backend_t main_be);
    void handle_qsa_rb           (layer_state & l, ggml_backend_t main_be);
    void commit_kraw_rb          (layer_state & l);

    // geometry
    int64_t   D          = 0;
    int64_t   G          = 0;
    size_t    ROW        = 0;
    int64_t   IDX_D      = 0;
    int64_t   KPOOL      = 4;
    int64_t   N_TOP_POOL = 512;
    ggml_type idx_type_  = GGML_TYPE_F16;

    int32_t n_rows_        = 0;
    int32_t n_pool_max_    = 0;
    int32_t n_pages_max_   = 0;
    int32_t n_ubatch_max_  = 0;
    int32_t cap_           = 0;
    int32_t cap_blocks_    = 0;
    int32_t n_slot_tot_    = 0;
    int32_t n_scr_sparse_  = 0;
    int32_t max_pf_chunks_ = 0;
    bool    no_alloc_      = false;

    size_t page_kv_bytes_  = 0;
    size_t page_idx_bytes_ = 0;
    size_t page_bytes_     = 0;

    // device & host buffer types / backends
    ggml_backend_dev_t         dev_          = nullptr;
    ggml_backend_buffer_type_t buft_dev_     = nullptr;
    ggml_backend_buffer_type_t buft_host_    = nullptr;
    ggml_backend_t             backend_main_ = nullptr; // non-owning
    ggml_backend_ptr           backend_cp_;             // dedicated async copy stream

    // GPU contexts & buffers
    ggml_context_ptr        ctx_idx_;
    ggml_backend_buffer_ptr buf_idx_;    // permanent GPU: idx_k[10] + idx_prev_raw[10] + dummy_f32_

    ggml_context_ptr        ctx_scr_;
    ggml_context_ptr        ctx_scr_alias_;
    ggml_context_ptr        ctx_dec_;
    ggml_context_ptr        ctx_dec_alias_;
    ggml_backend_buffer_ptr buf_shared_; // aliased between prefill sparse scratch & decode LRU working set

    ggml_context_ptr        ctx_host_;
    ggml_backend_buffer_ptr buf_host_trig_; // CPU trigger weights (triggers sched_copy)

    ggml_backend_buffer_ptr buf_host_tmp_;  // pinned host staging buffers

    ggml_tensor * dummy_f32_ = nullptr;
    ggml_tensor * k_rot_     = nullptr; // [n_rot_k, n_rot_k] F32 Hadamard rotation (matches llama_kv_cache)
    ggml_tensor * v_rot_     = nullptr; // [n_rot_v, n_rot_v] F32 Hadamard rotation (matches llama_kv_cache)

    // prefill GPU tensors (in buf_shared_)
    ggml_tensor * scr_blk_f32_   = nullptr; // [KPOOL*ROW/4, 2*G*(n_scr_sparse_/KPOOL) + N_TRASH_BLKS] F32
    ggml_tensor * scr_           = nullptr; // [D, n_scr_sparse_, G, 2] Q8_0 (alias of scr_blk_f32_)
    ggml_tensor * scr_stage_blk_ = nullptr; // [KPOOL*ROW/4, 2*G*SCR_SPARSE_BLKS] F32
    ggml_tensor * scr_slots_blk_ = nullptr; // [2*G*SCR_SPARSE_BLKS] I32
    ggml_tensor * scr_cur_       = nullptr; // [D, n_ubatch_max_, G, 2] Q8_0
    ggml_tensor * scr_mask_      = nullptr; // [n_scr_sparse_, PREFILL_CHUNK] F16
    ggml_tensor * scr_pool_mask_ = nullptr; // [n_pool_max_, PREFILL_CHUNK] F16

    // decode GPU tensors (in buf_shared_)
    ggml_tensor * stage_blk_ = nullptr; // [KPOOL*ROW/4, 2*G*cap_blocks_] F32
    ggml_tensor * slots_blk_ = nullptr; // [2*G*cap_blocks_] I32
    ggml_tensor * qsa_mask_  = nullptr; // [n_slot_tot_, MAX_DEC_TOKENS] F16

    // pinned host staging pointers (slices inside buf_host_tmp_)
    uint8_t *     h_stage_blk_     = nullptr; // shared between decode & sparse prefill (max size)
    int32_t *     h_slots_blk_     = nullptr;
    ggml_fp16_t * h_qsa_mask_      = nullptr; // shared between decode & sparse prefill mask
    ggml_fp16_t * h_scr_pool_mask_ = nullptr; // [n_pool_max_, PREFILL_CHUNK] F16
    ggml_fp16_t * h_scr_pm_patch_  = nullptr; // [max_patch_cols, PREFILL_CHUNK] F16
    int32_t *     h_ids_           = nullptr; // [N_TOP_POOL * max(MAX_DEC_TOKENS, PREFILL_CHUNK)]
    float *       h_vals_          = nullptr;
    float *       h_kraw_scr_      = nullptr; // [IDX_D * n_ubatch_max_]
    float *       h_kraw_dec_      = nullptr; // [n_att * IDX_D * MAX_DEC_TOKENS]

    std::vector<layer_state>              layers;
    std::unordered_map<int32_t, int32_t>  layer_of_il;
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, int32_t>> trig_of; // trig -> (li, kind)

    std::vector<seq_state> seqs;
    layer_lru              scr_lru_; // reused per-layer across sparse prefill sub-chunks

    int32_t scr_mode_ = 0; // 0 = uninitialized, 1 = prefill, 2 = decode

    // current ubatch state
    int32_t ub_seq_         = 0;
    int32_t ub_p0_          = 0;
    int32_t ub_p1_          = 0;
    int32_t ub_n_tok_       = 0;
    bool    ub_pf_sparse_   = false;
    int32_t ub_pf_n_chunks_ = 0;
    int32_t ub_pf_n_pv_     = 0;
    int32_t ub_dec_n_sv_    = 0;

    // scratch work vectors (avoid per-step heap alloc)
    std::vector<float>   tmp_blk_max_score_;
    std::vector<uint8_t> tmp_blk_seen_;
    std::vector<int32_t> tmp_unique_blks_;
    std::vector<uint8_t> tmp_slot_pinned_;
    std::vector<int32_t> tmp_evict_slots_;

    int64_t total_hits_        = 0;
    int64_t total_misses_      = 0;
    int64_t total_truncations_ = 0;
};
