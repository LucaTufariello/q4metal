#include "q4metal/kv_cache.hpp"
#include "q4metal/quant.hpp"

#include <cstring>

namespace q4metal {

HybridStateCache::~HybridStateCache() {
    release();
}

bool HybridStateCache::init(MetalContext& ctx,
                            const Qwen4ExpConfig& cfg,
                            int32_t max_ctx,
                            int32_t num_state_slots,
                            std::string* err_out) {
    release();

    ctx_ = &ctx;
    max_ctx_ = max_ctx;
    num_state_slots_ = num_state_slots;
    seq_len_ = 0;
    active_slot_ = 0;
    invalidate_checkpoints();
    hc_hidden_dim_ = static_cast<size_t>(cfg.hc_count) * static_cast<size_t>(cfg.embedding_length);

    const int32_t n_layers = cfg.block_count;
    layer_to_dn_.assign(static_cast<size_t>(n_layers), -1);
    layer_to_qsa_.assign(static_cast<size_t>(n_layers), -1);
    num_deltanet_ = 0;
    num_qsa_ = 0;

    for (int32_t l = 0; l < n_layers; ++l) {
        bool is_rec = (static_cast<size_t>(l) < cfg.recurrent_layers.size())
                          ? cfg.recurrent_layers[static_cast<size_t>(l)]
                          : (l < cfg.backbone_layers() && (l % cfg.full_attention_interval != cfg.full_attention_interval - 1));
        if (is_rec) {
            layer_to_dn_[static_cast<size_t>(l)] = num_deltanet_++;
        } else {
            layer_to_qsa_[static_cast<size_t>(l)] = num_qsa_++;
        }
    }

    // 1. Gated DeltaNet recurrent states: [time_step_rank (32), state_size (128), state_size (128)] FP32
    dn_state_per_layer_ = static_cast<size_t>(cfg.ssm_time_step_rank) *
                          static_cast<size_t>(cfg.ssm_state_size) *
                          static_cast<size_t>(cfg.ssm_state_size) * sizeof(float);
    // Conv1D history: (conv_kernel - 1) * (q_dim + k_dim + v_dim = 8192) FP32
    const size_t ssm_conv_channels = static_cast<size_t>(cfg.ssm_group_count * cfg.ssm_state_size) * 2 +
                                     static_cast<size_t>(cfg.ssm_inner_size);
    dn_conv_per_layer_ = static_cast<size_t>(cfg.ssm_conv_kernel - 1) * ssm_conv_channels * sizeof(float);

    // 2. PLE dilated conv1d history at blk.1: (ple_conv_kernel - 1) * ple_ngram_size (= 9) * (hc_count * hidden = 8192) FP32
    const size_t ple_hist = static_cast<size_t>(cfg.ple_conv_kernel - 1) * static_cast<size_t>(cfg.ple_ngram_size);
    ple_conv_per_slot_ = ple_hist *
                         static_cast<size_t>(cfg.hc_count * cfg.embedding_length) * sizeof(float);

    // 3. QSA Q8_0 K & V caches: [max_ctx, head_count_kv * key_length (512)] in Q8_0 (544 B/tok/layer)
    const size_t kv_dim = static_cast<size_t>(cfg.head_count_kv) * static_cast<size_t>(cfg.key_length);
    const size_t kv_row_bytes = ggml_row_bytes(GgmlType::Q8_0, kv_dim);
    qsa_kv_per_layer_ = static_cast<size_t>(max_ctx_) * kv_row_bytes;

    // 4. QSA 4-token compressed indexer keys: [max_ctx / 4, indexer_key_length (128)] FP16
    const int32_t compress_ratio = 4;
    const size_t max_blocks = static_cast<size_t>((max_ctx_ + compress_ratio - 1) / compress_ratio);
    qsa_idx_k_per_layer_ = max_blocks * static_cast<size_t>(cfg.indexer_key_length) * sizeof(uint16_t);
    // Trailing incomplete micro-block accumulator (FP32 sum + count): [128] FP32
    qsa_idx_tail_per_layer_ = static_cast<size_t>(cfg.indexer_key_length) * sizeof(float);

    footprint_.deltanet_state_bytes = static_cast<size_t>(num_state_slots_) *
                                      static_cast<size_t>(num_deltanet_) * dn_state_per_layer_;
    footprint_.deltanet_conv_bytes = static_cast<size_t>(num_state_slots_) *
                                     static_cast<size_t>(num_deltanet_) * dn_conv_per_layer_;
    footprint_.ple_conv_bytes = static_cast<size_t>(num_state_slots_) * ple_conv_per_slot_;
    footprint_.qsa_kv_bytes = 2ULL * static_cast<size_t>(num_qsa_) * qsa_kv_per_layer_;
    footprint_.qsa_indexer_bytes = static_cast<size_t>(num_qsa_) * qsa_idx_k_per_layer_ +
                                   static_cast<size_t>(num_state_slots_) * static_cast<size_t>(num_qsa_) * qsa_idx_tail_per_layer_;

    deltanet_state_ = ctx_->alloc_shared(footprint_.deltanet_state_bytes, "q4m_deltanet_state");
    deltanet_conv_  = ctx_->alloc_shared(footprint_.deltanet_conv_bytes,  "q4m_deltanet_conv");
    ple_conv_       = ctx_->alloc_shared(footprint_.ple_conv_bytes,       "q4m_ple_conv");
    qsa_k_          = ctx_->alloc_shared(static_cast<size_t>(num_qsa_) * qsa_kv_per_layer_, "q4m_qsa_k_q8");
    qsa_v_          = ctx_->alloc_shared(static_cast<size_t>(num_qsa_) * qsa_kv_per_layer_, "q4m_qsa_v_q8");
    qsa_idx_k_      = ctx_->alloc_shared(static_cast<size_t>(num_qsa_) * qsa_idx_k_per_layer_, "q4m_qsa_idx_k");
    qsa_idx_tail_   = ctx_->alloc_shared(static_cast<size_t>(num_state_slots_) * static_cast<size_t>(num_qsa_) * qsa_idx_tail_per_layer_, "q4m_qsa_idx_tail");

    if (!deltanet_state_.handle || !deltanet_conv_.handle || !ple_conv_.handle ||
        !qsa_k_.handle || !qsa_v_.handle || !qsa_idx_k_.handle || !qsa_idx_tail_.handle) {
        if (err_out) *err_out = "Failed to allocate HybridStateCache Metal buffers";
        release();
        return false;
    }

    reset();
    return true;
}

void HybridStateCache::release() {
    if (ctx_) {
        ctx_->free_buffer(deltanet_state_);
        ctx_->free_buffer(deltanet_conv_);
        ctx_->free_buffer(ple_conv_);
        ctx_->free_buffer(qsa_k_);
        ctx_->free_buffer(qsa_v_);
        ctx_->free_buffer(qsa_idx_k_);
        ctx_->free_buffer(qsa_idx_tail_);
    }
    invalidate_checkpoints();
    seq_len_ = 0;
    active_slot_ = 0;
}

void HybridStateCache::reset() {
    seq_len_ = 0;
    active_slot_ = 0;
    if (deltanet_state_.contents) std::memset(deltanet_state_.contents, 0, deltanet_state_.size);
    if (deltanet_conv_.contents)  std::memset(deltanet_conv_.contents,  0, deltanet_conv_.size);
    if (ple_conv_.contents)       std::memset(ple_conv_.contents,       0, ple_conv_.size);
    if (qsa_idx_tail_.contents)   std::memset(qsa_idx_tail_.contents,   0, qsa_idx_tail_.size);
}

void HybridStateCache::commit_speculative(int32_t committed_slot, int32_t new_seq_len) {
    active_slot_ = committed_slot % num_state_slots_;
    seq_len_ = new_seq_len;
}

void HybridStateCache::invalidate_checkpoints() {
    for (auto& ck : checkpoints_) {
        ck.dn_state.clear();
        ck.dn_conv.clear();
        ck.ple_conv.clear();
        ck.idx_tail.clear();
        ck.last_h.clear();
        ck.pos = -1;
    }
}

int32_t HybridStateCache::checkpoint_pos(int32_t ckpt_idx) const {
    if (ckpt_idx < 0 || ckpt_idx >= 2) return -1;
    return checkpoints_[ckpt_idx].pos;
}

const float* HybridStateCache::checkpoint_last_h(int32_t ckpt_idx) const {
    if (ckpt_idx < 0 || ckpt_idx >= 2 || checkpoints_[ckpt_idx].last_h.empty()) return nullptr;
    return checkpoints_[ckpt_idx].last_h.data();
}

bool HybridStateCache::save_checkpoint(int32_t token_pos, const float* last_h, int32_t ckpt_idx) {
    if (ckpt_idx < 0 || ckpt_idx >= 2) return false;
    if (!deltanet_state_.contents || active_slot_ < 0 || active_slot_ >= num_state_slots_) return false;
    const size_t dn_slot_bytes = static_cast<size_t>(num_deltanet_) * dn_state_per_layer_;
    const size_t conv_slot_bytes = static_cast<size_t>(num_deltanet_) * dn_conv_per_layer_;
    const size_t tail_slot_bytes = static_cast<size_t>(num_qsa_) * qsa_idx_tail_per_layer_;

    StateCheckpoint& ck = checkpoints_[ckpt_idx];
    ck.dn_state.resize(dn_slot_bytes);
    ck.dn_conv.resize(conv_slot_bytes);
    ck.ple_conv.resize(ple_conv_per_slot_);
    ck.idx_tail.resize(tail_slot_bytes);

    std::memcpy(ck.dn_state.data(),
                static_cast<const uint8_t*>(deltanet_state_.contents) + static_cast<size_t>(active_slot_) * dn_slot_bytes,
                dn_slot_bytes);
    std::memcpy(ck.dn_conv.data(),
                static_cast<const uint8_t*>(deltanet_conv_.contents) + static_cast<size_t>(active_slot_) * conv_slot_bytes,
                conv_slot_bytes);
    std::memcpy(ck.ple_conv.data(),
                static_cast<const uint8_t*>(ple_conv_.contents) + static_cast<size_t>(active_slot_) * ple_conv_per_slot_,
                ple_conv_per_slot_);

    // Backbone QSA layers live in active_slot_, while blk.40 MTP always uses slot 0!
    if (num_qsa_ > 0) {
        const uint8_t* tail_base = static_cast<const uint8_t*>(qsa_idx_tail_.contents);
        const size_t backbone_tail_bytes = (num_qsa_ > 1)
                                               ? static_cast<size_t>(num_qsa_ - 1) * qsa_idx_tail_per_layer_
                                               : 0;
        if (backbone_tail_bytes > 0) {
            std::memcpy(ck.idx_tail.data(),
                        tail_base + static_cast<size_t>(active_slot_) * tail_slot_bytes,
                        backbone_tail_bytes);
        }
        std::memcpy(ck.idx_tail.data() + backbone_tail_bytes,
                    tail_base + backbone_tail_bytes,  // slot 0, last QSA layer (blk.40 MTP)
                    qsa_idx_tail_per_layer_);
    }

    if (last_h && hc_hidden_dim_ > 0) {
        ck.last_h.assign(last_h, last_h + hc_hidden_dim_);
    } else {
        ck.last_h.clear();
    }
    ck.pos = token_pos;
    return true;
}

bool HybridStateCache::restore_checkpoint(int32_t expected_token_pos, int32_t ckpt_idx) {
    if (ckpt_idx < 0 || ckpt_idx >= 2) return false;
    const StateCheckpoint& ck = checkpoints_[ckpt_idx];
    if (ck.pos != expected_token_pos || ck.dn_state.empty()) return false;
    active_slot_ = 0;
    seq_len_ = expected_token_pos;

    std::memcpy(deltanet_state_.contents, ck.dn_state.data(), ck.dn_state.size());
    std::memcpy(deltanet_conv_.contents,  ck.dn_conv.data(),  ck.dn_conv.size());
    std::memcpy(ple_conv_.contents,       ck.ple_conv.data(), ck.ple_conv.size());
    std::memcpy(qsa_idx_tail_.contents,   ck.idx_tail.data(), ck.idx_tail.size());
    return true;
}

int32_t HybridStateCache::deltanet_index(int32_t layer_idx) const {
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= layer_to_dn_.size()) return -1;
    return layer_to_dn_[static_cast<size_t>(layer_idx)];
}

int32_t HybridStateCache::qsa_index(int32_t layer_idx) const {
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= layer_to_qsa_.size()) return -1;
    return layer_to_qsa_[static_cast<size_t>(layer_idx)];
}

size_t HybridStateCache::deltanet_state_offset(int32_t slot, int32_t dn_idx) const {
    return (static_cast<size_t>(slot) * static_cast<size_t>(num_deltanet_) + static_cast<size_t>(dn_idx)) *
           dn_state_per_layer_;
}

size_t HybridStateCache::deltanet_conv_offset(int32_t slot, int32_t dn_idx) const {
    return (static_cast<size_t>(slot) * static_cast<size_t>(num_deltanet_) + static_cast<size_t>(dn_idx)) *
           dn_conv_per_layer_;
}

size_t HybridStateCache::ple_conv_offset(int32_t slot) const {
    return static_cast<size_t>(slot) * ple_conv_per_slot_;
}

size_t HybridStateCache::qsa_k_layer_offset(int32_t qsa_idx) const {
    return static_cast<size_t>(qsa_idx) * qsa_kv_per_layer_;
}

size_t HybridStateCache::qsa_v_layer_offset(int32_t qsa_idx) const {
    return static_cast<size_t>(qsa_idx) * qsa_kv_per_layer_;
}

size_t HybridStateCache::qsa_idx_k_layer_offset(int32_t qsa_idx) const {
    return static_cast<size_t>(qsa_idx) * qsa_idx_k_per_layer_;
}

size_t HybridStateCache::qsa_idx_tail_layer_offset(int32_t qsa_idx) const {
    return (static_cast<size_t>(active_slot_) * static_cast<size_t>(num_qsa_) + static_cast<size_t>(qsa_idx)) *
           qsa_idx_tail_per_layer_;
}

}  // namespace q4metal
