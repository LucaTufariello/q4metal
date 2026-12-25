#pragma once

#include "q4metal/config.hpp"
#include "q4metal/metal_context.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace q4metal {

struct HybridStateFootprint {
    size_t deltanet_state_bytes = 0;   // All slots of 30× DeltaNet recurrent states
    size_t deltanet_conv_bytes = 0;    // All slots of 30× DeltaNet conv1d buffers
    size_t ple_conv_bytes = 0;         // All slots of 1× PLE conv1d buffer
    size_t qsa_kv_bytes = 0;           // 11× QSA Q8_0 K + V cache
    size_t qsa_indexer_bytes = 0;      // 11× QSA FP16 compressed block keys + tail accum
    size_t total_bytes() const {
        return deltanet_state_bytes + deltanet_conv_bytes + ple_conv_bytes +
               qsa_kv_bytes + qsa_indexer_bytes;
    }
};

// Manages all recurrent + sparse KV states for Qwen4-35B-A3B:
// - 30 Gated DeltaNet layers (recurrent state S [32, 128, 128] FP32 + conv1d [3, 8192] FP32)
// - 1 PLE conv1d state at blk.1 ([3, 8192] FP32)
// - 11 QSA layers (10 backbone + blk.40 MTP): Q8_0 K/V cache + FP16 4-token compressed indexer keys
// - Zero-copy multi-slot ring buffer for O(1) MTP speculative rollback!
class HybridStateCache {
public:
    HybridStateCache() = default;
    ~HybridStateCache();

    HybridStateCache(const HybridStateCache&) = delete;
    HybridStateCache& operator=(const HybridStateCache&) = delete;

    // Allocates all GPU state buffers on ctx.
    // max_ctx: maximum QSA context length (e.g., 65536).
    // num_state_slots: recurrent state slots for zero-copy MTP rollback (default 4 -> supports K<=3).
    bool init(MetalContext& ctx,
              const Qwen4ExpConfig& cfg,
              int32_t max_ctx = 65536,
              int32_t num_state_slots = 4,
              std::string* err_out = nullptr);

    void release();

    // Resets sequence position to 0 and zeroes all recurrent/conv states.
    void reset();

    // O(1) commit after MTP speculative verification:
    // Promotes `committed_slot` to be the active recurrent state slot and sets `seq_len = new_seq_len`.
    // QSA KV entries beyond `new_seq_len` are logically discarded at zero cost.
    void commit_speculative(int32_t committed_slot, int32_t new_seq_len);

    // Saves a turn-boundary checkpoint (ckpt_idx: 0 = turn-end, 1 = prompt-end for
    // --no-reasoning-preserve prefix reuse). Optionally records last_h [hc * hidden]
    // for exact blk.40 MTP KV sync on resume.
    bool save_checkpoint(int32_t token_pos, const float* last_h = nullptr, int32_t ckpt_idx = 0);
    // Restores the saved checkpoint if token_pos matches.
    bool restore_checkpoint(int32_t expected_token_pos, int32_t ckpt_idx = 0);
    void invalidate_checkpoints();
    int32_t checkpoint_pos(int32_t ckpt_idx = 0) const;
    const float* checkpoint_last_h(int32_t ckpt_idx = 0) const;

    // Layer index mapping helpers (layer_idx in [0..40])
    int32_t deltanet_index(int32_t layer_idx) const;  // returns [0..29] or -1
    int32_t qsa_index(int32_t layer_idx) const;       // returns [0..10] or -1

    int32_t max_ctx() const { return max_ctx_; }
    int32_t seq_len() const { return seq_len_; }
    void set_seq_len(int32_t len) { seq_len_ = len; }

    int32_t num_state_slots() const { return num_state_slots_; }
    int32_t active_slot() const { return active_slot_; }
    void set_active_slot(int32_t slot) { active_slot_ = slot; }

    // Byte offsets for a given (slot, layer) inside the unified state buffers
    size_t deltanet_state_offset(int32_t slot, int32_t dn_idx) const;
    size_t deltanet_conv_offset(int32_t slot, int32_t dn_idx) const;
    size_t ple_conv_offset(int32_t slot) const;
    size_t qsa_k_layer_offset(int32_t qsa_idx) const;
    size_t qsa_v_layer_offset(int32_t qsa_idx) const;
    size_t qsa_idx_k_layer_offset(int32_t qsa_idx) const;
    size_t qsa_idx_tail_layer_offset(int32_t qsa_idx) const;

    const MetalBuffer& deltanet_state_buf() const { return deltanet_state_; }
    const MetalBuffer& deltanet_conv_buf() const { return deltanet_conv_; }
    const MetalBuffer& ple_conv_buf() const { return ple_conv_; }
    const MetalBuffer& qsa_k_buf() const { return qsa_k_; }
    const MetalBuffer& qsa_v_buf() const { return qsa_v_; }
    const MetalBuffer& qsa_idx_k_buf() const { return qsa_idx_k_; }
    const MetalBuffer& qsa_idx_tail_buf() const { return qsa_idx_tail_; }

    HybridStateFootprint footprint() const { return footprint_; }

private:
    MetalContext* ctx_ = nullptr;
    int32_t max_ctx_ = 0;
    int32_t seq_len_ = 0;
    int32_t num_state_slots_ = 4;
    int32_t active_slot_ = 0;

    int32_t num_deltanet_ = 0;
    int32_t num_qsa_ = 0;
    std::vector<int32_t> layer_to_dn_;
    std::vector<int32_t> layer_to_qsa_;

    size_t dn_state_per_layer_ = 0;
    size_t dn_conv_per_layer_ = 0;
    size_t ple_conv_per_slot_ = 0;
    size_t qsa_kv_per_layer_ = 0;
    size_t qsa_idx_k_per_layer_ = 0;
    size_t qsa_idx_tail_per_layer_ = 0;

    MetalBuffer deltanet_state_;
    MetalBuffer deltanet_conv_;
    MetalBuffer ple_conv_;
    MetalBuffer qsa_k_;
    MetalBuffer qsa_v_;
    MetalBuffer qsa_idx_k_;
    MetalBuffer qsa_idx_tail_;

    // Turn-boundary checkpoints (CPU host copy for OpenCode multi-turn reuse, ~66 MB/slot).
    // Slot 0: turn-end; Slot 1: prompt-end (used when --no-reasoning-preserve strips <think>).
    struct StateCheckpoint {
        std::vector<uint8_t> dn_state;
        std::vector<uint8_t> dn_conv;
        std::vector<uint8_t> ple_conv;
        std::vector<uint8_t> idx_tail;
        std::vector<float> last_h;
        int32_t pos = -1;
    };
    StateCheckpoint checkpoints_[2];
    size_t hc_hidden_dim_ = 0;

    HybridStateFootprint footprint_{};
};

}  // namespace q4metal
