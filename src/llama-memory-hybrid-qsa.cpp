#include "llama-memory-hybrid-qsa.h"

#include "llama-batch.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"

#include <stdexcept>

llama_memory_hybrid_qsa::llama_memory_hybrid_qsa(
        const llama_model & model,
        bool                no_alloc,
        ggml_type           type_k,
        ggml_type           type_v,
        bool                v_trans,
        uint32_t            kv_size,
        ggml_type           type_r,
        ggml_type           type_s,
        uint32_t            rs_size,
        uint32_t            n_seq_max,
        uint32_t            n_rs_seq,
        bool                rs_replay,
        bool                offload,
        uint32_t            n_ubatch,
        ggml_type           idx_type,
        uint32_t            resident_cap,
        const layer_filter_cb & filter_recr) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size,
        0u, LLAMA_SWA_TYPE_NONE,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload,
        /* unified = */ false,
        /* filter_attn = */ [](int32_t) { return false; }, // 0 GPU bytes for base mem_attn; cells still track pos/PLE tokens
        filter_recr),
    store(std::make_unique<llama_qsa_store>(model, kv_size, n_seq_max, n_ubatch, idx_type, resident_cap, no_alloc)) {
}

llama_memory_context_ptr llama_memory_hybrid_qsa::init_batch(
        llama_batch_allocr & balloc,
        uint32_t             n_ubatch,
        bool                 embd_all) {
    std::vector<llama_ubatch> ubatches;
    slot_info_vec_t heads_attn;

    // split with at most 1 sequence per ubatch
    if (!prepare_batch(balloc, n_ubatch, embd_all, ubatches, heads_attn, /* n_seqs_max = */ 1)) {
        return std::make_unique<llama_memory_hybrid_qsa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    // pre-reserve lazy host pages for all positions in the batch
    for (const auto & ub : ubatches) {
        if (ub.n_tokens == 0) {
            continue;
        }
        const llama_seq_id seq = ub.seq_id_unq[0];
        llama_pos p_max = ub.pos[0];
        for (uint32_t i = 1; i < ub.n_tokens; ++i) {
            p_max = std::max(p_max, ub.pos[i]);
        }
        if (!store->reserve(seq, (int32_t) p_max + 1)) {
            return std::make_unique<llama_memory_hybrid_qsa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }
    }

    return std::make_unique<llama_memory_hybrid_qsa_context>(this, std::move(heads_attn), std::move(ubatches));
}

llama_memory_context_ptr llama_memory_hybrid_qsa::init_full() {
    return std::make_unique<llama_memory_hybrid_qsa_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_qsa::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_qsa_context>(this, lctx, optimize);
}

void llama_memory_hybrid_qsa::clear(bool data) {
    llama_memory_hybrid::clear(data);
    if (store) {
        store->clear();
    }
}

bool llama_memory_hybrid_qsa::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }
    if (store) {
        store->seq_rm(seq_id, p0, p1);
    }
    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_qsa::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported in qsa-offload");
    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);
    if (store) {
        store->seq_cp(seq_id_src, seq_id_dst);
    }
}

void llama_memory_hybrid_qsa::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);
    if (store) {
        store->seq_keep(seq_id);
    }
}

void llama_memory_hybrid_qsa::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    GGML_UNUSED(seq_id);
    GGML_UNUSED(p0);
    GGML_UNUSED(p1);
    GGML_UNUSED(shift);
    throw std::runtime_error("seq_add (context shift) is not supported with --qsa-offload");
}

void llama_memory_hybrid_qsa::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    GGML_UNUSED(seq_id);
    GGML_UNUSED(p0);
    GGML_UNUSED(p1);
    GGML_UNUSED(d);
    throw std::runtime_error("seq_div is not supported with --qsa-offload");
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_qsa::memory_breakdown() const {
    auto mb = llama_memory_hybrid::memory_breakdown();
    if (store) {
        for (const auto & kv : store->memory_breakdown()) {
            mb[kv.first] += kv.second;
        }
    }
    return mb;
}

void llama_memory_hybrid_qsa::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    if (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) {
        llama_memory_hybrid::state_write(io, seq_id, flags);
        return;
    }
    throw std::runtime_error("full state_write is not supported with --qsa-offload");
}

void llama_memory_hybrid_qsa::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) {
        llama_memory_hybrid::state_read(io, seq_id, flags);
        return;
    }
    throw std::runtime_error("full state_read is not supported with --qsa-offload");
}

void llama_memory_hybrid_qsa::set_backends(const std::vector<ggml_backend_t> & backends) {
    if (store) {
        store->set_backends(backends);
    }
}

bool llama_memory_hybrid_qsa::sched_copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return store && store->copy(backend, src, dst, graph);
}

//
// llama_memory_hybrid_qsa_context
//

llama_memory_hybrid_qsa_context::llama_memory_hybrid_qsa_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_qsa_context::llama_memory_hybrid_qsa_context(llama_memory_hybrid_qsa * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    full_(true) {}

llama_memory_hybrid_qsa_context::llama_memory_hybrid_qsa_context(
        llama_memory_hybrid_qsa * mem,
        llama_context *           lctx,
        bool                      optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem) {}

llama_memory_hybrid_qsa_context::llama_memory_hybrid_qsa_context(
        llama_memory_hybrid_qsa * mem,
        slot_info_vec_t           sinfos_attn,
        std::vector<llama_ubatch> ubatches) :
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), std::move(ubatches)),
    mem(mem) {}
