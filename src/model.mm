#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "q4metal/model.hpp"
#include "q4metal/quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace q4metal {

namespace {

struct GemvParams {
    uint32_t ne0;
    uint32_t ne1;
    uint32_t n_tok;
    float scale;
};

struct MoeParams {
    uint32_t hidden;
    uint32_t ffn_dim;
    uint32_t n_experts;
    uint32_t top_k;
    uint32_t n_tok;
};

struct HcParams {
    uint32_t hidden;
    uint32_t hc;
    uint32_t low_rank;
    uint32_t n_tok;
    float eps;
};

struct DeltaNetParams {
    uint32_t n_tok;
    uint32_t head_dim;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t conv_channels;
    uint32_t qkvz_stride;
    uint32_t conv_kernel;
    uint32_t save_all_slots;
    uint32_t out_slots[4];
    uint32_t slot_conv_stride_floats;
    uint32_t slot_state_stride_floats;
    float eps;
};

struct QsaParams {
    uint32_t n_tok;
    uint32_t pos0;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    uint32_t idx_heads;
    uint32_t idx_dim;
    uint32_t kpool;
    uint32_t max_sel_blocks;
    uint32_t save_all_slots;
    uint32_t out_slots[4];
    uint32_t slot_tail_stride_floats;
    float rope_freq_base;
    float eps;
};

struct PleParams {
    uint32_t n_tok;
    uint32_t hidden;
    uint32_t hc;
    uint32_t ple_dim;
    uint32_t n_heads;
    uint32_t conv_kernel;
    uint32_t conv_dil;
    uint32_t hist_frames;
    uint32_t save_all_slots;
    uint32_t out_slots[4];
    uint32_t slot_conv_stride_floats;
    float eps;
};

struct MtpParams {
    uint32_t n_tok;
    uint32_t hidden;
    uint32_t hc;
    float eps;
};

struct LayerViews {
    bool is_recurrent = false;
    bool is_ple = false;
    int32_t dn_idx = -1;
    int32_t qsa_idx = -1;

    // Hyper-Connections
    TensorView hc_attn_norm, hc_attn_down_inject, hc_attn_up;
    TensorView hc_ffn_norm,  hc_ffn_down_inject,  hc_ffn_up;

    // DeltaNet (recurrent layers)
    TensorView attn_qkv_gate, ssm_beta_alpha, ssm_conv1d, ssm_a, ssm_dt, ssm_norm, ssm_out;

    // QSA (full attention layers + blk.40)
    TensorView attn_q, attn_k, attn_v, attn_output, attn_q_norm, attn_k_norm;
    TensorView idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;

    // PLE (blk.1)
    TensorView ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;

    // MoE + Shared Expert
    TensorView ffn_gate_inp, ffn_gate_exps, ffn_up_exps, ffn_down_exps;
    TensorView ffn_gate_inp_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    id<MTLComputePipelineState> pso_exps_gu = nil;
    id<MTLComputePipelineState> pso_exps_gu_r32 = nil;
    id<MTLComputePipelineState> pso_exps_gu_dedup = nil;
    id<MTLComputePipelineState> pso_exps_gu_dedup_b34 = nil;
    id<MTLComputePipelineState> pso_exps_down = nil;
    id<MTLComputePipelineState> pso_exps_down_r16 = nil;
    id<MTLComputePipelineState> pso_exps_down_dedup_b2 = nil;
    id<MTLComputePipelineState> pso_exps_down_dedup_b34 = nil;
    id<MTLComputePipelineState> pso_grouped_gu = nil;
    id<MTLComputePipelineState> pso_grouped_gu_32 = nil;
    id<MTLComputePipelineState> pso_grouped_down = nil;

    // MTP NextN (blk.40)
    TensorView nextn_enorm, nextn_hnorm, nextn_eh_proj;
    TensorView nextn_hc_head_norm, nextn_hc_head_down, nextn_hc_head_up;
};

}  // namespace

struct Qwen4ExpModel::Impl {
    int32_t max_batch = 256;

    // CPU-only token_embd.weight view
    const TensorInfo* tok_embd_info = nullptr;
    const uint8_t* tok_embd_ptr = nullptr;
    size_t tok_embd_row_bytes = 0;

    // Output head views
    TensorView output_w, output_hc_norm, output_hc_down, output_hc_up;
    std::vector<LayerViews> layers;

    // Cached Metal compute pipeline states
    id<MTLComputePipelineState> p_gemv_q8_0 = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_r2 = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_r2_b1 = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_r2_b2 = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_r2_b3 = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_r2_b4 = nil;
    id<MTLComputePipelineState> p_gemv_q4_0_r2_b1 = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_hc_down = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_hc_down_b1 = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_hc_down_b2 = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_hc_down_b3 = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_hc_down_b4 = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_hc_up_pre_b1 = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_hc_up_pre_b2 = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_hc_up_pre_b3 = nil;
    id<MTLComputePipelineState> p_gemv_q8_0_hc_up_pre_b4 = nil;
    id<MTLComputePipelineState> p_gemm_q8_0_sg = nil;
    id<MTLComputePipelineState> p_gemm_q8_0_sg_64x64 = nil;
    id<MTLComputePipelineState> p_gemm_bf16_sg = nil;
    id<MTLComputePipelineState> p_gemm_q8_0_hc_down_sg = nil;
    id<MTLComputePipelineState> p_gemm_f32_router_sg = nil;
    id<MTLComputePipelineState> p_gemm_q8_0_shexp_gu_sg = nil;
    id<MTLComputePipelineState> p_gemv_bf16 = nil;
    id<MTLComputePipelineState> p_gemv_f32 = nil;
    id<MTLComputePipelineState> p_moe_router_logits = nil;
    id<MTLComputePipelineState> p_moe_router_b1 = nil;
    id<MTLComputePipelineState> p_moe_router_b2 = nil;
    id<MTLComputePipelineState> p_moe_router_b3 = nil;
    id<MTLComputePipelineState> p_moe_router_b4 = nil;
    id<MTLComputePipelineState> p_moe_softmax_top8 = nil;
    id<MTLComputePipelineState> p_moe_bucket_sort = nil;
    id<MTLComputePipelineState> p_moe_bucket_sort_dual = nil;
    id<MTLComputePipelineState> p_moe_reduce_8 = nil;
    id<MTLComputePipelineState> p_moe_shexp_gu = nil;
    id<MTLComputePipelineState> p_moe_shexp_gu_b1 = nil;
    id<MTLComputePipelineState> p_moe_shexp_gu_b2 = nil;
    id<MTLComputePipelineState> p_moe_shexp_gu_b3 = nil;
    id<MTLComputePipelineState> p_moe_shexp_gu_b4 = nil;
    id<MTLComputePipelineState> p_moe_down_sh_b2 = nil;
    id<MTLComputePipelineState> p_moe_down_sh_b3 = nil;
    id<MTLComputePipelineState> p_moe_down_sh_b4 = nil;
    id<MTLComputePipelineState> p_hc_init = nil;
    id<MTLComputePipelineState> p_hc_norm = nil;
    id<MTLComputePipelineState> p_hc_split = nil;
    id<MTLComputePipelineState> p_hc_pre = nil;
    id<MTLComputePipelineState> p_hc_post = nil;
    id<MTLComputePipelineState> p_hc_post_norm = nil;
    id<MTLComputePipelineState> p_dn_conv = nil;
    id<MTLComputePipelineState> p_dn_l2 = nil;
    id<MTLComputePipelineState> p_dn_bg = nil;
    id<MTLComputePipelineState> p_dn_rec = nil;
    id<MTLComputePipelineState> p_dn_rec_prefill = nil;
    id<MTLComputePipelineState> p_dn_cprep = nil;
    id<MTLComputePipelineState> p_dn_crecur = nil;
    id<MTLComputePipelineState> p_dn_norm = nil;
    id<MTLComputePipelineState> p_qsa_q = nil;
    id<MTLComputePipelineState> p_qsa_kv = nil;
    id<MTLComputePipelineState> p_qsa_idx_q = nil;
    id<MTLComputePipelineState> p_qsa_idx_k = nil;
    id<MTLComputePipelineState> p_qsa_idx_sc = nil;
    id<MTLComputePipelineState> p_qsa_top512 = nil;
    id<MTLComputePipelineState> p_qsa_attn = nil;
    id<MTLComputePipelineState> p_qsa_attn_gqa8 = nil;
    id<MTLComputePipelineState> p_qsa_attn_splitk = nil;
    id<MTLComputePipelineState> p_qsa_attn_merge = nil;
    id<MTLComputePipelineState> p_ple_deq = nil;
    id<MTLComputePipelineState> p_ple_gate = nil;
    id<MTLComputePipelineState> p_ple_conv = nil;
    id<MTLComputePipelineState> p_mtp_prep = nil;

    // Pre-allocated unified GPU scratch arena (zero per-token allocations!)
    MetalBuffer embd_buf, res_hc_buf, hc_xn_buf, hc_lo_inj_buf, hc_lo_buf, hc_inject_buf, hc_gate_buf;
    MetalBuffer cur_buf, block_out_buf;
    MetalBuffer qkvz_buf, qkv_conv_buf, ba_buf, beta_buf, gate_dn_buf, dn_attn_out_buf, dn_norm_out_buf;
    MetalBuffer dn_U_buf, dn_W_buf, dn_Ks_buf, dn_Qs_buf, dn_P_buf, dn_gend_buf;
    MetalBuffer q_full_buf, q_buf, q_gate_buf, k_buf, v_buf, qsa_out_buf;
    MetalBuffer qsa_split_out_buf, qsa_split_ml_buf;
    MetalBuffer idx_q_buf, idx_k_raw_buf, idx_scores_buf, idx_sel_blocks_buf, idx_sel_counts_buf;
    MetalBuffer ple_staged_buf[2], ple_emb_buf, ple_key_buf, ple_val_buf, ple_gated_buf, ple_norm_buf;
    MetalBuffer moe_router_logits_buf, moe_ids_buf, moe_weights_buf, moe_shg_buf, moe_hexp_buf, moe_hsh_buf;
    MetalBuffer moe_exp_offsets_buf, moe_sorted_idx_buf, moe_tile_work_buf, moe_tile_count_buf, moe_tile_work_32_buf, moe_tile_count_32_buf, moe_y_exp_buf, moe_y_shexp_buf;
    MetalBuffer mtp_h_in_buf, mtp_eh_in_buf, mtp_res_hc_buf;
    MetalBuffer logits_buf;
    MetalBuffer output_draft_q4_0_buf;  // 286 MB Q4_0 shadow copy of output.weight for 2x faster MTP drafting!

    // Helper: encode GEMV dispatching appropriate kernel for Q8_0 / BF16 / F32
    void encode_gemv(id<MTLComputeCommandEncoder> enc,
                     const TensorView& w,
                     id<MTLBuffer> x_buf, size_t x_off,
                     id<MTLBuffer> y_buf, size_t y_off,
                     uint32_t n_tok,
                     float scale = 1.0f,
                     bool use_r2 = false) const {
        const uint32_t ne0 = static_cast<uint32_t>(w.info->dims[0]);
        const uint32_t ne1 = static_cast<uint32_t>(w.info->dims[1]);
        GemvParams gp{ne0, ne1, n_tok, scale};

        if (w.info->type == GgmlType::Q8_0 && n_tok >= 64) {
            [enc setComputePipelineState:p_gemm_q8_0_sg_64x64];
            [enc setBuffer:(id<MTLBuffer>)w.mtl_buffer offset:w.offset atIndex:0];
            [enc setBuffer:x_buf offset:x_off atIndex:1];
            [enc setBuffer:y_buf offset:y_off atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((ne1 + 63) / 64, (n_tok + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            return;
        }
        if (w.info->type == GgmlType::Q8_0 && n_tok >= 8) {
            [enc setComputePipelineState:p_gemm_q8_0_sg];
            [enc setBuffer:(id<MTLBuffer>)w.mtl_buffer offset:w.offset atIndex:0];
            [enc setBuffer:x_buf offset:x_off atIndex:1];
            [enc setBuffer:y_buf offset:y_off atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((ne1 + 63) / 64, (n_tok + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            return;
        }
        if (w.info->type == GgmlType::BF16 && n_tok >= 8) {
            [enc setComputePipelineState:p_gemm_bf16_sg];
            [enc setBuffer:(id<MTLBuffer>)w.mtl_buffer offset:w.offset atIndex:0];
            [enc setBuffer:x_buf offset:x_off atIndex:1];
            [enc setBuffer:y_buf offset:y_off atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((ne1 + 63) / 64, (n_tok + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            return;
        }

        id<MTLComputePipelineState> pso = p_gemv_q8_0;
        uint32_t rows_per_tg = 4u;
        if (w.info->type == GgmlType::Q8_0) {
            if (n_tok == 1) {
                pso = p_gemv_q8_0_r2_b1;
                rows_per_tg = 8u;
            } else if (n_tok == 2) {
                pso = p_gemv_q8_0_r2_b2;
                rows_per_tg = 8u;
            } else if (n_tok == 3) {
                pso = p_gemv_q8_0_r2_b3;
                rows_per_tg = 8u;
            } else if (n_tok == 4) {
                pso = p_gemv_q8_0_r2_b4;
                rows_per_tg = 8u;
            } else if (use_r2 && ne1 >= 512) {
                pso = p_gemv_q8_0_r2;
                rows_per_tg = 8u;
            }
        } else if (w.info->type == GgmlType::BF16) {
            pso = p_gemv_bf16;
        } else {
            pso = p_gemv_f32;
        }

        [enc setComputePipelineState:pso];
        [enc setBuffer:(id<MTLBuffer>)w.mtl_buffer offset:w.offset atIndex:0];
        [enc setBuffer:x_buf offset:x_off atIndex:1];
        [enc setBuffer:y_buf offset:y_off atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((ne1 + rows_per_tg - 1) / rows_per_tg, (n_tok + 3) / 4, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }

    void encode_hc_mix(id<MTLComputeCommandEncoder> enc,
                       const Qwen4ExpConfig& cfg,
                       id<MTLBuffer> res_hc,
                       const TensorView& w_norm,
                       const TensorView& w_down_or_di,
                       const TensorView& w_up,
                       bool has_inject,
                       uint32_t n_tok,
                       bool skip_norm = false) const {
        (void)has_inject;
        HcParams hp{
            static_cast<uint32_t>(cfg.embedding_length),
            static_cast<uint32_t>(cfg.hc_count),
            static_cast<uint32_t>(cfg.hc_low_rank),
            n_tok,
            cfg.rms_norm_eps,
        };
        // 1. Grouped RMSNorm -> hc_xn_buf (skipped when fused into preceding hc_post_combine_norm!)
        if (!skip_norm) {
            [enc setComputePipelineState:p_hc_norm];
            [enc setBuffer:res_hc offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)w_norm.mtl_buffer offset:w_norm.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)hc_xn_buf.handle offset:0 atIndex:2];
            [enc setBytes:&hp length:sizeof(hp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(hp.hc, n_tok, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 2. Fused hc_down_inject + 1/hc scale + SiLU + inject split
        {
            const uint32_t ne0 = static_cast<uint32_t>(w_down_or_di.info->dims[0]);
            const uint32_t ne1 = static_cast<uint32_t>(w_down_or_di.info->dims[1]);
            GemvParams gp{ne0, ne1, n_tok, 1.0f / float(hp.hc)};
            uint32_t lr = hp.low_rank;
            if (n_tok >= 16) {
                [enc setComputePipelineState:p_gemm_q8_0_hc_down_sg];
                [enc setBuffer:(id<MTLBuffer>)w_down_or_di.mtl_buffer offset:w_down_or_di.offset atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)hc_xn_buf.handle offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)hc_lo_buf.handle offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)hc_inject_buf.handle offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc setBytes:&lr length:sizeof(lr) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((ne1 + 63) / 64, (n_tok + 31) / 32, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else if (n_tok <= 4) {
                id<MTLComputePipelineState> pso_hcd = (n_tok == 1) ? p_gemv_q8_0_hc_down_b1
                                                    : (n_tok == 2) ? p_gemv_q8_0_hc_down_b2
                                                    : (n_tok == 3) ? p_gemv_q8_0_hc_down_b3
                                                                   : p_gemv_q8_0_hc_down_b4;
                [enc setComputePipelineState:pso_hcd];
                [enc setBuffer:(id<MTLBuffer>)w_down_or_di.mtl_buffer offset:w_down_or_di.offset atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)hc_xn_buf.handle offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)hc_lo_buf.handle offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)hc_inject_buf.handle offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc setBytes:&lr length:sizeof(lr) atIndex:5];
                // B=1,2: cooperative 4-SG 1-row/TG (260 TGs); B=3,4: staged-sX 4-rows/TG (65 TGs, 4x fewer X reads!)
                const uint32_t hcd_grid = (n_tok <= 2) ? ne1 : ((ne1 + 3) / 4);
                [enc dispatchThreadgroups:MTLSizeMake(hcd_grid, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else {
                [enc setComputePipelineState:p_gemv_q8_0_hc_down];
                [enc setBuffer:(id<MTLBuffer>)w_down_or_di.mtl_buffer offset:w_down_or_di.offset atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)hc_xn_buf.handle offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)hc_lo_buf.handle offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)hc_inject_buf.handle offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc setBytes:&lr length:sizeof(lr) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((ne1 + 3) / 4, (n_tok + 3) / 4, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
        }

        // 4+5. Fused hc_up + hc_pre_gated_mean for decode (B=1..4), or MMA + hc_pre for prefill!
        if (n_tok <= 4 && w_up.info->type == GgmlType::Q8_0 && hp.low_rank == 256 && hp.hc == 4) {
            id<MTLComputePipelineState> pso_up = (n_tok == 1) ? p_gemv_q8_0_hc_up_pre_b1
                                               : (n_tok == 2) ? p_gemv_q8_0_hc_up_pre_b2
                                               : (n_tok == 3) ? p_gemv_q8_0_hc_up_pre_b3
                                                              : p_gemv_q8_0_hc_up_pre_b4;
            uint32_t h_dim = hp.hidden;
            [enc setComputePipelineState:pso_up];
            [enc setBuffer:(id<MTLBuffer>)w_up.mtl_buffer offset:w_up.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)hc_lo_buf.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)hc_xn_buf.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)cur_buf.handle offset:0 atIndex:3];
            [enc setBytes:&h_dim length:sizeof(h_dim) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((h_dim + 3) / 4, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else {
            encode_gemv(enc, w_up,
                        (id<MTLBuffer>)hc_lo_buf.handle, 0,
                        (id<MTLBuffer>)hc_gate_buf.handle, 0,
                        n_tok, 1.0f, true);

            [enc setComputePipelineState:p_hc_pre];
            [enc setBuffer:(id<MTLBuffer>)hc_xn_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)hc_gate_buf.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)cur_buf.handle offset:0 atIndex:2];
            [enc setBytes:&hp length:sizeof(hp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(hp.hidden / 4, n_tok, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_hc_combine(id<MTLComputeCommandEncoder> enc,
                           const Qwen4ExpConfig& cfg,
                           id<MTLBuffer> res_hc,
                           id<MTLBuffer> blk_out,
                           uint32_t n_tok) const {
        HcParams hp{
            static_cast<uint32_t>(cfg.embedding_length),
            static_cast<uint32_t>(cfg.hc_count),
            static_cast<uint32_t>(cfg.hc_low_rank),
            n_tok,
            cfg.rms_norm_eps,
        };
        [enc setComputePipelineState:p_hc_post];
        [enc setBuffer:res_hc offset:0 atIndex:0];
        [enc setBuffer:blk_out offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)hc_inject_buf.handle offset:0 atIndex:2];
        [enc setBytes:&hp length:sizeof(hp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(hp.hidden / 4, n_tok, 1)
       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Fused hc_post_combine + next block's hc_grouped_rmsnorm (eliminates 78 dispatches & res_hc re-reads!)
    void encode_hc_combine_and_norm(id<MTLComputeCommandEncoder> enc,
                                    const Qwen4ExpConfig& cfg,
                                    id<MTLBuffer> res_hc,
                                    id<MTLBuffer> blk_out,
                                    const TensorView& next_w_norm,
                                    uint32_t n_tok) const {
        HcParams hp{
            static_cast<uint32_t>(cfg.embedding_length),
            static_cast<uint32_t>(cfg.hc_count),
            static_cast<uint32_t>(cfg.hc_low_rank),
            n_tok,
            cfg.rms_norm_eps,
        };
        [enc setComputePipelineState:p_hc_post_norm];
        [enc setBuffer:res_hc offset:0 atIndex:0];
        [enc setBuffer:blk_out offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)hc_inject_buf.handle offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)next_w_norm.mtl_buffer offset:next_w_norm.offset atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)hc_xn_buf.handle offset:0 atIndex:4];
        [enc setBytes:&hp length:sizeof(hp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(hp.hc, n_tok, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_ple_layer(id<MTLComputeCommandEncoder> enc,
                          const Qwen4ExpConfig& cfg,
                          const HybridStateCache& kv,
                          const LayerViews& lv,
                          id<MTLBuffer> res_hc,
                          id<MTLBuffer> ple_staged_mtl,
                          uint32_t n_tok,
                          int32_t active_slot,
                          bool save_all_slots,
                          const uint32_t out_slots[4]) const {
        PleParams pp{};
        pp.n_tok = n_tok;
        pp.hidden = static_cast<uint32_t>(cfg.embedding_length);
        pp.hc = static_cast<uint32_t>(cfg.hc_count);
        pp.ple_dim = static_cast<uint32_t>(cfg.ple_embd_dim);
        pp.n_heads = static_cast<uint32_t>(cfg.ple_total_heads());
        pp.conv_kernel = static_cast<uint32_t>(cfg.ple_conv_kernel);
        pp.conv_dil = static_cast<uint32_t>(cfg.ple_ngram_size);
        pp.hist_frames = (pp.conv_kernel - 1) * pp.conv_dil;
        pp.save_all_slots = save_all_slots ? 1u : 0u;
        for (int i = 0; i < 4; ++i) pp.out_slots[i] = out_slots[i];
        pp.slot_conv_stride_floats = pp.hist_frames * pp.hc * pp.hidden;
        pp.eps = cfg.rms_norm_eps;

        // 1. Dequantize staged Q4_0 PLE rows (16 x 128 = 2048 floats/tok)
        const uint32_t blocks_per_tok = (pp.n_heads * pp.ple_dim) / QK4_0;
        [enc setComputePipelineState:p_ple_deq];
        [enc setBuffer:ple_staged_mtl offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)ple_emb_buf.handle offset:0 atIndex:1];
        [enc setBytes:&pp length:sizeof(pp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(blocks_per_tok, n_tok, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // 2. ple_key [2048 -> 8192] & ple_value [2048 -> 2048]
        encode_gemv(enc, lv.ple_key,
                    (id<MTLBuffer>)ple_emb_buf.handle, 0,
                    (id<MTLBuffer>)ple_key_buf.handle, 0,
                    n_tok, 1.0f, true);
        encode_gemv(enc, lv.ple_value,
                    (id<MTLBuffer>)ple_emb_buf.handle, 0,
                    (id<MTLBuffer>)ple_val_buf.handle, 0,
                    n_tok, 1.0f, true);

        // 3. Fused grouped norm + signed-sqrt gate + gated value + conv norm
        [enc setComputePipelineState:p_ple_gate];
        [enc setBuffer:(id<MTLBuffer>)ple_key_buf.handle offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)ple_val_buf.handle offset:0 atIndex:1];
        [enc setBuffer:res_hc offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)lv.ple_norm_key.mtl_buffer offset:lv.ple_norm_key.offset atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)lv.ple_norm_query.mtl_buffer offset:lv.ple_norm_query.offset atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)lv.ple_norm_conv.mtl_buffer offset:lv.ple_norm_conv.offset atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)ple_gated_buf.handle offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)ple_norm_buf.handle offset:0 atIndex:7];
        [enc setBytes:&pp length:sizeof(pp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(pp.hc, n_tok, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 4. Dilated depthwise causal Conv1D (k=4, d=3, hist=9) + SiLU + res_hc += gated + conv
        const uint32_t hc_dim = pp.hc * pp.hidden;
        [enc setComputePipelineState:p_ple_conv];
        [enc setBuffer:(id<MTLBuffer>)ple_norm_buf.handle offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)ple_gated_buf.handle offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lv.ple_conv1d.mtl_buffer offset:lv.ple_conv1d.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)kv.ple_conv_buf().handle offset:kv.ple_conv_offset(active_slot) atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)kv.ple_conv_buf().handle offset:0 atIndex:4];
        [enc setBuffer:res_hc offset:0 atIndex:5];
        [enc setBytes:&pp length:sizeof(pp) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(hc_dim, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_deltanet_layer(id<MTLComputeCommandEncoder> enc,
                               const Qwen4ExpConfig& cfg,
                               const HybridStateCache& kv,
                               const LayerViews& lv,
                               uint32_t n_tok,
                               int32_t active_slot,
                               bool save_all_slots,
                               const uint32_t out_slots[4]) const {
        const uint32_t head_dim = static_cast<uint32_t>(cfg.ssm_state_size);
        const uint32_t hk = static_cast<uint32_t>(cfg.ssm_group_count);
        const uint32_t hv = static_cast<uint32_t>(cfg.ssm_time_step_rank);
        const uint32_t conv_ch = hk * head_dim * 2 + hv * head_dim;  // 8192
        const uint32_t qkvz_stride = conv_ch + hv * head_dim;        // 12288

        // Strides between ring slots inside the shared layer buffers (in floats)
        const size_t conv_slot_stride_bytes = kv.deltanet_conv_offset(1, lv.dn_idx) - kv.deltanet_conv_offset(0, lv.dn_idx);
        const size_t state_slot_stride_bytes = kv.deltanet_state_offset(1, lv.dn_idx) - kv.deltanet_state_offset(0, lv.dn_idx);

        DeltaNetParams dp{};
        dp.n_tok = n_tok;
        dp.head_dim = head_dim;
        dp.num_k_heads = hk;
        dp.num_v_heads = hv;
        dp.conv_channels = conv_ch;
        dp.qkvz_stride = qkvz_stride;
        dp.conv_kernel = static_cast<uint32_t>(cfg.ssm_conv_kernel);
        dp.save_all_slots = save_all_slots ? 1u : 0u;
        for (int i = 0; i < 4; ++i) dp.out_slots[i] = out_slots[i];
        dp.slot_conv_stride_floats = static_cast<uint32_t>(conv_slot_stride_bytes / sizeof(float));
        dp.slot_state_stride_floats = static_cast<uint32_t>(state_slot_stride_bytes / sizeof(float));
        dp.eps = cfg.rms_norm_eps;

        // 1. QKV+Gate projection [2048 -> 12288] & beta+alpha projection [2048 -> 64]
        encode_gemv(enc, lv.attn_qkv_gate,
                    (id<MTLBuffer>)cur_buf.handle, 0,
                    (id<MTLBuffer>)qkvz_buf.handle, 0,
                    n_tok, 1.0f, true);
        encode_gemv(enc, lv.ssm_beta_alpha,
                    (id<MTLBuffer>)cur_buf.handle, 0,
                    (id<MTLBuffer>)ba_buf.handle, 0,
                    n_tok, 1.0f, false);

        // 2. Causal Conv1D + SiLU
        [enc setComputePipelineState:p_dn_conv];
        [enc setBuffer:(id<MTLBuffer>)qkvz_buf.handle offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lv.ssm_conv1d.mtl_buffer offset:lv.ssm_conv1d.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)kv.deltanet_conv_buf().handle offset:kv.deltanet_conv_offset(active_slot, lv.dn_idx) atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)kv.deltanet_conv_buf().handle offset:kv.deltanet_conv_offset(0, lv.dn_idx) atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)qkv_conv_buf.handle offset:0 atIndex:4];
        [enc setBytes:&dp length:sizeof(dp) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(conv_ch, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 3. Per-head L2 norm on Q & K
        [enc setComputePipelineState:p_dn_l2];
        [enc setBuffer:(id<MTLBuffer>)qkv_conv_buf.handle offset:0 atIndex:0];
        [enc setBytes:&dp length:sizeof(dp) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(2 * hk, n_tok, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // 4. Beta & Decay gate
        [enc setComputePipelineState:p_dn_bg];
        [enc setBuffer:(id<MTLBuffer>)ba_buf.handle offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lv.ssm_a.mtl_buffer offset:lv.ssm_a.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lv.ssm_dt.mtl_buffer offset:lv.ssm_dt.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)beta_buf.handle offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)gate_dn_buf.handle offset:0 atIndex:4];
        [enc setBytes:&dp length:sizeof(dp) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(hv, n_tok, 1)
       threadsPerThreadgroup:MTLSizeMake(hv, 1, 1)];

        // 5. DeltaNet recurrence: 8-row/SG for prefill, 2-row/SG for decode/MTP
        if (n_tok >= 16 && !save_all_slots) {
            [enc setComputePipelineState:p_dn_rec_prefill];
            [enc setBuffer:(id<MTLBuffer>)qkv_conv_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)beta_buf.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)gate_dn_buf.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)kv.deltanet_state_buf().handle offset:kv.deltanet_state_offset(active_slot, lv.dn_idx) atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)kv.deltanet_state_buf().handle offset:kv.deltanet_state_offset(0, lv.dn_idx) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)dn_attn_out_buf.handle offset:0 atIndex:5];
            [enc setBytes:&dp length:sizeof(dp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(head_dim / 32, hv, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else {
            [enc setComputePipelineState:p_dn_rec];
            [enc setBuffer:(id<MTLBuffer>)qkv_conv_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)beta_buf.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)gate_dn_buf.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)kv.deltanet_state_buf().handle offset:kv.deltanet_state_offset(active_slot, lv.dn_idx) atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)kv.deltanet_state_buf().handle offset:kv.deltanet_state_offset(0, lv.dn_idx) atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)dn_attn_out_buf.handle offset:0 atIndex:5];
            [enc setBytes:&dp length:sizeof(dp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(head_dim / 8, hv, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }

        // 6. Per-head RMSNorm * sigmoid(z)
        [enc setComputePipelineState:p_dn_norm];
        [enc setBuffer:(id<MTLBuffer>)dn_attn_out_buf.handle offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)qkvz_buf.handle offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lv.ssm_norm.mtl_buffer offset:lv.ssm_norm.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)dn_norm_out_buf.handle offset:0 atIndex:3];
        [enc setBytes:&dp length:sizeof(dp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(hv, n_tok, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // 7. ssm_out [4096 -> 2048] -> block_out_buf
        encode_gemv(enc, lv.ssm_out,
                    (id<MTLBuffer>)dn_norm_out_buf.handle, 0,
                    (id<MTLBuffer>)block_out_buf.handle, 0,
                    n_tok, 1.0f, true);
    }

    void encode_qsa_layer(id<MTLComputeCommandEncoder> enc,
                          const Qwen4ExpConfig& cfg,
                          const HybridStateCache& kv,
                          const LayerViews& lv,
                          uint32_t n_tok,
                          uint32_t pos0,
                          int32_t active_slot,
                          bool save_all_slots,
                          const uint32_t out_slots[4]) const {
        const uint32_t kpool = 4;
        const uint32_t max_sel_blocks = static_cast<uint32_t>(cfg.indexer_top_k / kpool);  // 512
        const uint32_t total_blocks_after = (pos0 + n_tok) / kpool;

        // Compute stride between slots in idx_tail buffer (in floats)
        // idx_tail layout: [slot, num_qsa (11), 128]
        const size_t idx_tail_per_layer_bytes = static_cast<size_t>(cfg.indexer_key_length) * sizeof(float);
        const size_t num_qsa_layers = 11;
        const size_t idx_tail_slot_bytes = num_qsa_layers * idx_tail_per_layer_bytes;
        const size_t idx_tail_active_off = static_cast<size_t>(active_slot) * idx_tail_slot_bytes +
                                           static_cast<size_t>(lv.qsa_idx) * idx_tail_per_layer_bytes;
        const size_t idx_tail_layer0_off = static_cast<size_t>(lv.qsa_idx) * idx_tail_per_layer_bytes;

        QsaParams qp{};
        qp.n_tok = n_tok;
        qp.pos0 = pos0;
        qp.n_heads = static_cast<uint32_t>(cfg.head_count);
        qp.n_kv_heads = static_cast<uint32_t>(cfg.head_count_kv);
        qp.head_dim = static_cast<uint32_t>(cfg.key_length);
        qp.rope_dim = static_cast<uint32_t>(cfg.rope_dim_count);
        qp.idx_heads = static_cast<uint32_t>(cfg.indexer_head_count);
        qp.idx_dim = static_cast<uint32_t>(cfg.indexer_key_length);
        qp.kpool = kpool;
        qp.max_sel_blocks = max_sel_blocks;
        qp.save_all_slots = save_all_slots ? 1u : 0u;
        for (int i = 0; i < 4; ++i) qp.out_slots[i] = out_slots[i];
        qp.slot_tail_stride_floats = static_cast<uint32_t>(idx_tail_slot_bytes / sizeof(float));
        qp.rope_freq_base = cfg.rope_freq_base;
        qp.eps = cfg.rms_norm_eps;

        // 1+2. Always update Indexer K micro-block pool so idx_k_blocks is ready if ctx grows > 2048.
        //      ONLY run idx_q_proj + idx_q_norm + block scoring + top512 when total_blocks_after > 512!
        encode_gemv(enc, lv.idx_k_proj, (id<MTLBuffer>)cur_buf.handle, 0, (id<MTLBuffer>)idx_k_raw_buf.handle, 0, n_tok);

        [enc setComputePipelineState:p_qsa_idx_k];
        [enc setBuffer:(id<MTLBuffer>)idx_k_raw_buf.handle offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lv.idx_k_norm.mtl_buffer offset:lv.idx_k_norm.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)kv.qsa_idx_tail_buf().handle offset:idx_tail_active_off atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)kv.qsa_idx_tail_buf().handle offset:idx_tail_layer0_off atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)kv.qsa_idx_k_buf().handle offset:kv.qsa_idx_k_layer_offset(lv.qsa_idx) atIndex:4];
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // 3+4. Indexer Q + Block Scoring + Top-512 Selection (ONLY needed when > 512 blocks exist!)
        if (total_blocks_after > max_sel_blocks) {
            encode_gemv(enc, lv.idx_q_proj, (id<MTLBuffer>)cur_buf.handle, 0, (id<MTLBuffer>)idx_q_buf.handle, 0, n_tok);

            [enc setComputePipelineState:p_qsa_idx_q];
            [enc setBuffer:(id<MTLBuffer>)idx_q_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lv.idx_q_norm.mtl_buffer offset:lv.idx_q_norm.offset atIndex:1];
            [enc setBytes:&qp length:sizeof(qp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(qp.idx_heads, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:p_qsa_idx_sc];
            [enc setBuffer:(id<MTLBuffer>)idx_q_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)kv.qsa_idx_k_buf().handle offset:kv.qsa_idx_k_layer_offset(lv.qsa_idx) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)idx_scores_buf.handle offset:0 atIndex:2];
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc setBytes:&total_blocks_after length:sizeof(total_blocks_after) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((total_blocks_after + 3) / 4, n_tok, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            [enc setComputePipelineState:p_qsa_top512];
            [enc setBuffer:(id<MTLBuffer>)idx_scores_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)idx_sel_blocks_buf.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)idx_sel_counts_buf.handle offset:0 atIndex:2];
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc setBytes:&total_blocks_after length:sizeof(total_blocks_after) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 5. Q (with interleaved gate), K, V projections
        encode_gemv(enc, lv.attn_q, (id<MTLBuffer>)cur_buf.handle, 0, (id<MTLBuffer>)q_full_buf.handle, 0, n_tok, 1.0f, true);
        encode_gemv(enc, lv.attn_k, (id<MTLBuffer>)cur_buf.handle, 0, (id<MTLBuffer>)k_buf.handle, 0, n_tok);
        encode_gemv(enc, lv.attn_v, (id<MTLBuffer>)cur_buf.handle, 0, (id<MTLBuffer>)v_buf.handle, 0, n_tok);

        // 6. Q+gate split + Q norm + RoPE
        [enc setComputePipelineState:p_qsa_q];
        [enc setBuffer:(id<MTLBuffer>)q_full_buf.handle offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lv.attn_q_norm.mtl_buffer offset:lv.attn_q_norm.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)q_buf.handle offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)q_gate_buf.handle offset:0 atIndex:3];
        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(qp.n_heads, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // 7. K norm + RoPE + Q8_0 KV store
        [enc setComputePipelineState:p_qsa_kv];
        [enc setBuffer:(id<MTLBuffer>)k_buf.handle offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)v_buf.handle offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lv.attn_k_norm.mtl_buffer offset:lv.attn_k_norm.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)kv.qsa_k_buf().handle offset:kv.qsa_k_layer_offset(lv.qsa_idx) atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)kv.qsa_v_buf().handle offset:kv.qsa_v_layer_offset(lv.qsa_idx) atIndex:4];
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(qp.n_kv_heads, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // 8. Fused GQA-8 Shared-KV Sparse Q8_0 FlashAttention + Sigmoid Gate!
        //    - Prefill (n_tok > 4): Hardware simdgroup_matrix GQA-8 (4 SGs, 5.56x faster!)
        //    - Decode (n_tok <= 4, seq >= 128): GQA-8 Split-K (8x less BW + 16-core saturation!)
        //    - Tiny ctx (< 128): single-pass qsa_sparse_flash_attn_q8_0
        const uint32_t seq_after = pos0 + n_tok;
        if (n_tok > 4) {
            [enc setComputePipelineState:p_qsa_attn_gqa8];
            [enc setBuffer:(id<MTLBuffer>)q_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)q_gate_buf.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)kv.qsa_k_buf().handle offset:kv.qsa_k_layer_offset(lv.qsa_idx) atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)kv.qsa_v_buf().handle offset:kv.qsa_v_layer_offset(lv.qsa_idx) atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)idx_sel_blocks_buf.handle offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)idx_sel_counts_buf.handle offset:0 atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)qsa_out_buf.handle offset:0 atIndex:6];
            [enc setBytes:&qp length:sizeof(qp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(qp.n_kv_heads, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else if (seq_after >= 128) {
            const uint32_t split_k = (seq_after >= 512) ? 16u : 8u;
            [enc setComputePipelineState:p_qsa_attn_splitk];
            [enc setBuffer:(id<MTLBuffer>)q_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)kv.qsa_k_buf().handle offset:kv.qsa_k_layer_offset(lv.qsa_idx) atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)kv.qsa_v_buf().handle offset:kv.qsa_v_layer_offset(lv.qsa_idx) atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)idx_sel_blocks_buf.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)idx_sel_counts_buf.handle offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)qsa_split_out_buf.handle offset:0 atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)qsa_split_ml_buf.handle offset:0 atIndex:6];
            [enc setBytes:&qp length:sizeof(qp) atIndex:7];
            [enc setBytes:&split_k length:sizeof(split_k) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(qp.n_kv_heads, split_k, n_tok) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            [enc setComputePipelineState:p_qsa_attn_merge];
            [enc setBuffer:(id<MTLBuffer>)qsa_split_out_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)qsa_split_ml_buf.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)q_gate_buf.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)qsa_out_buf.handle offset:0 atIndex:3];
            [enc setBytes:&qp length:sizeof(qp) atIndex:4];
            [enc setBytes:&split_k length:sizeof(split_k) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(qp.n_heads, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            [enc setComputePipelineState:p_qsa_attn];
            [enc setBuffer:(id<MTLBuffer>)q_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)q_gate_buf.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)kv.qsa_k_buf().handle offset:kv.qsa_k_layer_offset(lv.qsa_idx) atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)kv.qsa_v_buf().handle offset:kv.qsa_v_layer_offset(lv.qsa_idx) atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)idx_sel_blocks_buf.handle offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)idx_sel_counts_buf.handle offset:0 atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)qsa_out_buf.handle offset:0 atIndex:6];
            [enc setBytes:&qp length:sizeof(qp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(qp.n_heads, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        // 9. attn_output [4096 -> 2048] -> block_out_buf
        encode_gemv(enc, lv.attn_output,
                    (id<MTLBuffer>)qsa_out_buf.handle, 0,
                    (id<MTLBuffer>)block_out_buf.handle, 0,
                    n_tok, 1.0f, true);
    }

    void encode_moe_layer(id<MTLComputeCommandEncoder> enc,
                          const Qwen4ExpConfig& cfg,
                          const LayerViews& lv,
                          uint32_t n_tok) const {
        MoeParams mp{
            static_cast<uint32_t>(cfg.embedding_length),
            static_cast<uint32_t>(cfg.expert_ffn_length),
            static_cast<uint32_t>(cfg.expert_count),
            static_cast<uint32_t>(cfg.expert_used_count),
            n_tok,
        };

        // 1a. Router Logits + Shared Expert Gate (hardware FP32 MMA for prefill, cooperative 4-SG for decode B=1..4!)
        if (n_tok >= 16) {
            [enc setComputePipelineState:p_gemm_f32_router_sg];
            [enc setBuffer:(id<MTLBuffer>)cur_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lv.ffn_gate_inp.mtl_buffer offset:lv.ffn_gate_inp.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)lv.ffn_gate_inp_shexp.mtl_buffer offset:lv.ffn_gate_inp_shexp.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)moe_router_logits_buf.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)moe_shg_buf.handle offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((mp.n_experts + 1 + 31) / 32, (n_tok + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else if (n_tok <= 4) {
            id<MTLComputePipelineState> pso_r = (n_tok == 1) ? p_moe_router_b1
                                              : (n_tok == 2) ? p_moe_router_b2
                                              : (n_tok == 3) ? p_moe_router_b3
                                                             : p_moe_router_b4;
            [enc setComputePipelineState:pso_r];
            [enc setBuffer:(id<MTLBuffer>)cur_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lv.ffn_gate_inp.mtl_buffer offset:lv.ffn_gate_inp.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)lv.ffn_gate_inp_shexp.mtl_buffer offset:lv.ffn_gate_inp_shexp.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)moe_router_logits_buf.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)moe_shg_buf.handle offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(mp.n_experts + 1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else {
            [enc setComputePipelineState:p_moe_router_logits];
            [enc setBuffer:(id<MTLBuffer>)cur_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lv.ffn_gate_inp.mtl_buffer offset:lv.ffn_gate_inp.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)lv.ffn_gate_inp_shexp.mtl_buffer offset:lv.ffn_gate_inp_shexp.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)moe_router_logits_buf.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)moe_shg_buf.handle offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((mp.n_experts + 1 + 3) / 4, (n_tok + 3) / 4, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }

        // 1b. Parallel Softmax + Top-8 Selection + Renormalization
        [enc setComputePipelineState:p_moe_softmax_top8];
        [enc setBuffer:(id<MTLBuffer>)moe_router_logits_buf.handle offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)moe_ids_buf.handle offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)moe_weights_buf.handle offset:0 atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 2. Shared Expert Gate+Up+SwiGLU (Q8_0: hardware GEMM for prefill, specialized B=1..4 for decode)
        if (n_tok >= 16) {
            [enc setComputePipelineState:p_gemm_q8_0_shexp_gu_sg];
            [enc setBuffer:(id<MTLBuffer>)lv.ffn_gate_shexp.mtl_buffer offset:lv.ffn_gate_shexp.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lv.ffn_up_shexp.mtl_buffer offset:lv.ffn_up_shexp.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)cur_buf.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)moe_hsh_buf.handle offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((mp.ffn_dim + 31) / 32, (n_tok + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else {
            id<MTLComputePipelineState> pso_sh = (n_tok == 1) ? p_moe_shexp_gu_b1
                                               : (n_tok == 2) ? p_moe_shexp_gu_b2
                                               : (n_tok == 3) ? p_moe_shexp_gu_b3
                                               : (n_tok == 4) ? p_moe_shexp_gu_b4
                                                              : p_moe_shexp_gu;
            [enc setComputePipelineState:pso_sh];
            [enc setBuffer:(id<MTLBuffer>)lv.ffn_gate_shexp.mtl_buffer offset:lv.ffn_gate_shexp.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lv.ffn_up_shexp.mtl_buffer offset:lv.ffn_up_shexp.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)cur_buf.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)moe_hsh_buf.handle offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((mp.ffn_dim + 3) / 4, (n_tok + 3) / 4, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }

        if (n_tok >= 16) {
            // PREFILL FAST PATH: Dual-granularity GPU Bucket Sort (BN=32 for GU, BN=16 for Down!)
            const uint32_t max_tiles_16 = std::min(n_tok * mp.top_k, mp.n_experts + (n_tok * mp.top_k) / 16u);
            const uint32_t max_tiles_32 = std::min(n_tok * mp.top_k, mp.n_experts + (n_tok * mp.top_k) / 32u);
            [enc setComputePipelineState:p_moe_bucket_sort_dual];
            [enc setBuffer:(id<MTLBuffer>)moe_ids_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)moe_exp_offsets_buf.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)moe_sorted_idx_buf.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)moe_tile_work_buf.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)moe_tile_count_buf.handle offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)moe_tile_work_32_buf.handle offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)moe_tile_count_32_buf.handle offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:lv.pso_grouped_gu_32];
            [enc setBuffer:(id<MTLBuffer>)lv.ffn_gate_exps.mtl_buffer offset:lv.ffn_gate_exps.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lv.ffn_up_exps.mtl_buffer offset:lv.ffn_up_exps.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)cur_buf.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)moe_exp_offsets_buf.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)moe_sorted_idx_buf.handle offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)moe_hexp_buf.handle offset:0 atIndex:5];
            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)moe_tile_work_32_buf.handle offset:0 atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)moe_tile_count_32_buf.handle offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((mp.ffn_dim + 63) / 64, max_tiles_32, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            [enc setComputePipelineState:lv.pso_grouped_down];
            [enc setBuffer:(id<MTLBuffer>)lv.ffn_down_exps.mtl_buffer offset:lv.ffn_down_exps.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)moe_hexp_buf.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)moe_weights_buf.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)moe_exp_offsets_buf.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)moe_sorted_idx_buf.handle offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)moe_y_exp_buf.handle offset:0 atIndex:5];
            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)moe_tile_work_buf.handle offset:0 atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)moe_tile_count_buf.handle offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((mp.hidden + 63) / 64, max_tiles_16, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            // Shared expert down via hardware simdgroup_matrix GEMM
            encode_gemv(enc, lv.ffn_down_shexp,
                        (id<MTLBuffer>)moe_hsh_buf.handle, 0,
                        (id<MTLBuffer>)moe_y_shexp_buf.handle, 0,
                        n_tok, 1.0f, true);

            [enc setComputePipelineState:p_moe_reduce_8];
            [enc setBuffer:(id<MTLBuffer>)moe_y_exp_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)moe_y_shexp_buf.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)moe_shg_buf.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)block_out_buf.handle offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(mp.hidden / 4, n_tok, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }

        // DECODE / MTP VERIFY FAST PATH (n_tok < 16):
        // 3. 32-rows/TG Gate+Up+SwiGLU for B=1..4 (amortizes sGridH[512]+sX[512] across 32 rows!)
        // 4. For B=2..4: 16-rows/TG MoE Down staging all 8 experts + shexp in 9 KB TG SRAM!
        //    For B=1: direct 4-rows/TG moe_down_reduce (highest occupancy for single token).
        if (n_tok <= 4) {
            [enc setComputePipelineState:lv.pso_exps_gu_r32];
            [enc setBuffer:(id<MTLBuffer>)lv.ffn_gate_exps.mtl_buffer offset:lv.ffn_gate_exps.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)lv.ffn_up_exps.mtl_buffer offset:lv.ffn_up_exps.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)cur_buf.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)moe_ids_buf.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)moe_hexp_buf.handle offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((mp.ffn_dim + 31) / 32, mp.top_k, n_tok)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            if (n_tok >= 2 && mp.ffn_dim == 512 && mp.top_k == 8) {
                [enc setComputePipelineState:lv.pso_exps_down_r16];
                [enc setBuffer:(id<MTLBuffer>)lv.ffn_down_exps.mtl_buffer offset:lv.ffn_down_exps.offset atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lv.ffn_down_shexp.mtl_buffer offset:lv.ffn_down_shexp.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)moe_hexp_buf.handle offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)moe_hsh_buf.handle offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)moe_ids_buf.handle offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)moe_weights_buf.handle offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)moe_shg_buf.handle offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)block_out_buf.handle offset:0 atIndex:7];
                [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((mp.hidden + 15) / 16, n_tok, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else {
                [enc setComputePipelineState:lv.pso_exps_down];
                [enc setBuffer:(id<MTLBuffer>)lv.ffn_down_exps.mtl_buffer offset:lv.ffn_down_exps.offset atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)lv.ffn_down_shexp.mtl_buffer offset:lv.ffn_down_shexp.offset atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)moe_hexp_buf.handle offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)moe_hsh_buf.handle offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)moe_ids_buf.handle offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)moe_weights_buf.handle offset:0 atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)moe_shg_buf.handle offset:0 atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)block_out_buf.handle offset:0 atIndex:7];
                [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((mp.hidden + 3) / 4, n_tok, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            return;
        }

        // B=1 (or rare 5..15) direct 8-expert GU + Down Reduce
        [enc setComputePipelineState:lv.pso_exps_gu];
        [enc setBuffer:(id<MTLBuffer>)lv.ffn_gate_exps.mtl_buffer offset:lv.ffn_gate_exps.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lv.ffn_up_exps.mtl_buffer offset:lv.ffn_up_exps.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)cur_buf.handle offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)moe_ids_buf.handle offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)moe_hexp_buf.handle offset:0 atIndex:4];
        [enc setBytes:&mp length:sizeof(mp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((mp.ffn_dim + 3) / 4, mp.top_k, n_tok)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        [enc setComputePipelineState:lv.pso_exps_down];
        [enc setBuffer:(id<MTLBuffer>)lv.ffn_down_exps.mtl_buffer offset:lv.ffn_down_exps.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)lv.ffn_down_shexp.mtl_buffer offset:lv.ffn_down_shexp.offset atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)moe_hexp_buf.handle offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)moe_hsh_buf.handle offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)moe_ids_buf.handle offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)moe_weights_buf.handle offset:0 atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)moe_shg_buf.handle offset:0 atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)block_out_buf.handle offset:0 atIndex:7];
        [enc setBytes:&mp length:sizeof(mp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((mp.hidden + 3) / 4, n_tok, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }

    void free_all(MetalContext& ctx) {
        MetalBuffer* bufs[] = {
            &embd_buf, &res_hc_buf, &hc_xn_buf, &hc_lo_inj_buf, &hc_lo_buf, &hc_inject_buf, &hc_gate_buf,
            &cur_buf, &block_out_buf,
            &qkvz_buf, &qkv_conv_buf, &ba_buf, &beta_buf, &gate_dn_buf, &dn_attn_out_buf, &dn_norm_out_buf,
            &dn_U_buf, &dn_W_buf, &dn_Ks_buf, &dn_Qs_buf, &dn_P_buf, &dn_gend_buf,
            &q_full_buf, &q_buf, &q_gate_buf, &k_buf, &v_buf, &qsa_out_buf,
            &qsa_split_out_buf, &qsa_split_ml_buf,
            &idx_q_buf, &idx_k_raw_buf, &idx_scores_buf, &idx_sel_blocks_buf, &idx_sel_counts_buf,
            &ple_staged_buf[0], &ple_staged_buf[1], &ple_emb_buf, &ple_key_buf, &ple_val_buf, &ple_gated_buf, &ple_norm_buf,
            &moe_router_logits_buf, &moe_ids_buf, &moe_weights_buf, &moe_shg_buf, &moe_hexp_buf, &moe_hsh_buf,
            &moe_exp_offsets_buf, &moe_sorted_idx_buf, &moe_tile_work_buf, &moe_tile_count_buf, &moe_tile_work_32_buf, &moe_tile_count_32_buf, &moe_y_exp_buf, &moe_y_shexp_buf,
            &mtp_h_in_buf, &mtp_eh_in_buf, &mtp_res_hc_buf, &logits_buf, &output_draft_q4_0_buf,
        };
        for (auto* b : bufs) ctx.free_buffer(*b);
    }
};

Qwen4ExpModel::Qwen4ExpModel() : impl_(std::make_unique<Impl>()) {}
Qwen4ExpModel::~Qwen4ExpModel() {
    if (impl_) impl_->free_all(metal_);
    kv_.release();
    ple_.shutdown();
}

bool Qwen4ExpModel::load(const std::string& first_shard_path,
                         const ModelLoadOptions& opts,
                         std::string* err_out) {
    if (!gguf_.load(first_shard_path, err_out)) return false;
    cfg_ = gguf_.parse_qwen4_config();

    if (!metal_.init(err_out)) return false;
    if (!metal_.load_library(opts.metallib_path, "", err_out)) return false;
    if (!metal_.bind_model_weights(gguf_, err_out)) return false;
    if (!kv_.init(metal_, cfg_, opts.max_ctx, opts.num_state_slots, err_out)) return false;
    if (!ple_.init(gguf_, cfg_, opts.ple_cache_mb, opts.ple_io_threads, err_out)) return false;

    // CPU-only token_embd.weight
    impl_->tok_embd_info = gguf_.find_tensor("token_embd.weight");
    if (!impl_->tok_embd_info) {
        if (err_out) *err_out = "Missing token_embd.weight";
        return false;
    }
    impl_->tok_embd_ptr = static_cast<const uint8_t*>(gguf_.tensor_data(*impl_->tok_embd_info));
    impl_->tok_embd_row_bytes = ggml_row_bytes(impl_->tok_embd_info->type, impl_->tok_embd_info->dims[0]);

    auto req_pso = [&](const char* name, id<MTLComputePipelineState>& dst) -> bool {
        void* p = metal_.get_pipeline(name, err_out);
        if (!p) return false;
        dst = (id<MTLComputePipelineState>)p;
        return true;
    };
    if (!req_pso("gemv_q8_0", impl_->p_gemv_q8_0) ||
        !req_pso("gemv_q8_0_r2", impl_->p_gemv_q8_0_r2) ||
        !req_pso("gemv_q8_0_r2_b1", impl_->p_gemv_q8_0_r2_b1) ||
        !req_pso("gemv_q8_0_r2_b2", impl_->p_gemv_q8_0_r2_b2) ||
        !req_pso("gemv_q8_0_r2_b3", impl_->p_gemv_q8_0_r2_b3) ||
        !req_pso("gemv_q8_0_r2_b4", impl_->p_gemv_q8_0_r2_b4) ||
        !req_pso("gemv_q4_0_r2_b1", impl_->p_gemv_q4_0_r2_b1) ||
        !req_pso("gemv_q8_0_hc_down", impl_->p_gemv_q8_0_hc_down) ||
        !req_pso("gemv_q8_0_hc_down_b1", impl_->p_gemv_q8_0_hc_down_b1) ||
        !req_pso("gemv_q8_0_hc_down_b2", impl_->p_gemv_q8_0_hc_down_b2) ||
        !req_pso("gemv_q8_0_hc_down_b3", impl_->p_gemv_q8_0_hc_down_b3) ||
        !req_pso("gemv_q8_0_hc_down_b4", impl_->p_gemv_q8_0_hc_down_b4) ||
        !req_pso("gemv_q8_0_hc_up_pre_b1", impl_->p_gemv_q8_0_hc_up_pre_b1) ||
        !req_pso("gemv_q8_0_hc_up_pre_b2", impl_->p_gemv_q8_0_hc_up_pre_b2) ||
        !req_pso("gemv_q8_0_hc_up_pre_b3", impl_->p_gemv_q8_0_hc_up_pre_b3) ||
        !req_pso("gemv_q8_0_hc_up_pre_b4", impl_->p_gemv_q8_0_hc_up_pre_b4) ||
        !req_pso("gemm_q8_0_sg", impl_->p_gemm_q8_0_sg) ||
        !req_pso("gemm_q8_0_sg_64x64", impl_->p_gemm_q8_0_sg_64x64) ||
        !req_pso("gemm_bf16_sg", impl_->p_gemm_bf16_sg) ||
        !req_pso("gemm_q8_0_hc_down_sg", impl_->p_gemm_q8_0_hc_down_sg) ||
        !req_pso("gemm_f32_router_sg", impl_->p_gemm_f32_router_sg) ||
        !req_pso("gemm_q8_0_shexp_gu_sg", impl_->p_gemm_q8_0_shexp_gu_sg) ||
        !req_pso("gemv_bf16", impl_->p_gemv_bf16) ||
        !req_pso("gemv_f32", impl_->p_gemv_f32) ||
        !req_pso("moe_router_logits", impl_->p_moe_router_logits) ||
        !req_pso("moe_router_logits_b1", impl_->p_moe_router_b1) ||
        !req_pso("moe_router_logits_b2", impl_->p_moe_router_b2) ||
        !req_pso("moe_router_logits_b3", impl_->p_moe_router_b3) ||
        !req_pso("moe_router_logits_b4", impl_->p_moe_router_b4) ||
        !req_pso("moe_softmax_top8", impl_->p_moe_softmax_top8) ||
        !req_pso("moe_bucket_sort", impl_->p_moe_bucket_sort) ||
        !req_pso("moe_bucket_sort_dual", impl_->p_moe_bucket_sort_dual) ||
        !req_pso("moe_reduce_8_plus_shexp", impl_->p_moe_reduce_8) ||
        !req_pso("moe_shexp_gate_up_swiglu_q8_0", impl_->p_moe_shexp_gu) ||
        !req_pso("moe_shexp_gu_q8_0_b1", impl_->p_moe_shexp_gu_b1) ||
        !req_pso("moe_shexp_gu_q8_0_b2", impl_->p_moe_shexp_gu_b2) ||
        !req_pso("moe_shexp_gu_q8_0_b3", impl_->p_moe_shexp_gu_b3) ||
        !req_pso("moe_shexp_gu_q8_0_b4", impl_->p_moe_shexp_gu_b4) ||
        !req_pso("moe_down_shexp_reduce_b2", impl_->p_moe_down_sh_b2) ||
        !req_pso("moe_down_shexp_reduce_b3", impl_->p_moe_down_sh_b3) ||
        !req_pso("moe_down_shexp_reduce_b4", impl_->p_moe_down_sh_b4) ||
        !req_pso("hc_init_broadcast", impl_->p_hc_init) ||
        !req_pso("hc_grouped_rmsnorm", impl_->p_hc_norm) ||
        !req_pso("hc_down_silu_split", impl_->p_hc_split) ||
        !req_pso("hc_pre_gated_mean", impl_->p_hc_pre) ||
        !req_pso("hc_post_combine", impl_->p_hc_post) ||
        !req_pso("hc_post_combine_norm", impl_->p_hc_post_norm) ||
        !req_pso("deltanet_conv1d_silu", impl_->p_dn_conv) ||
        !req_pso("deltanet_qk_l2norm", impl_->p_dn_l2) ||
        !req_pso("deltanet_beta_gate", impl_->p_dn_bg) ||
        !req_pso("deltanet_recurrence_fused", impl_->p_dn_rec) ||
        !req_pso("deltanet_recurrence_prefill", impl_->p_dn_rec_prefill) ||
        !req_pso("deltanet_chunk_prep", impl_->p_dn_cprep) ||
        !req_pso("deltanet_chunk_recur", impl_->p_dn_crecur) ||
        !req_pso("deltanet_norm_sigmoid_gate", impl_->p_dn_norm) ||
        !req_pso("qsa_q_norm_rope_split", impl_->p_qsa_q) ||
        !req_pso("qsa_kv_norm_rope_store_q8_0", impl_->p_qsa_kv) ||
        !req_pso("qsa_indexer_q_norm_rope", impl_->p_qsa_idx_q) ||
        !req_pso("qsa_indexer_k_pool_update", impl_->p_qsa_idx_k) ||
        !req_pso("qsa_indexer_score_blocks", impl_->p_qsa_idx_sc) ||
        !req_pso("qsa_select_top512_blocks", impl_->p_qsa_top512) ||
        !req_pso("qsa_sparse_flash_attn_q8_0", impl_->p_qsa_attn) ||
        !req_pso("qsa_sparse_flash_attn_gqa8_q8_0", impl_->p_qsa_attn_gqa8) ||
        !req_pso("qsa_sparse_flash_attn_splitk_q8_0", impl_->p_qsa_attn_splitk) ||
        !req_pso("qsa_sparse_flash_attn_merge", impl_->p_qsa_attn_merge) ||
        !req_pso("ple_dequant_q4_0", impl_->p_ple_deq) ||
        !req_pso("ple_gate_value_norm", impl_->p_ple_gate) ||
        !req_pso("ple_dilated_conv1d_silu_add", impl_->p_ple_conv) ||
        !req_pso("mtp_prepare_eh_input", impl_->p_mtp_prep)) {
        return false;
    }

    auto req_tv = [&](const std::string& name, TensorView& dst) -> bool {
        if (!metal_.get_tensor_view(name, dst)) {
            if (err_out) *err_out = "Missing GPU tensor view: " + name;
            return false;
        }
        return true;
    };

    if (!req_tv("output.weight", impl_->output_w) ||
        !req_tv("output_hc_norm.weight", impl_->output_hc_norm) ||
        !req_tv("output_hc_down.weight", impl_->output_hc_down) ||
        !req_tv("output_hc_up.weight", impl_->output_hc_up)) {
        return false;
    }

    // Resolve all 41 layer views once at load time
    impl_->layers.resize(static_cast<size_t>(cfg_.block_count));
    for (int32_t l = 0; l < cfg_.block_count; ++l) {
        auto& lv = impl_->layers[static_cast<size_t>(l)];
        const std::string p = "blk." + std::to_string(l) + ".";
        lv.dn_idx = kv_.deltanet_index(l);
        lv.qsa_idx = kv_.qsa_index(l);
        lv.is_recurrent = (lv.dn_idx >= 0);
        lv.is_ple = cfg_.is_ple_layer(l);

        if (!req_tv(p + "hc_attn_norm.weight", lv.hc_attn_norm) ||
            !req_tv(p + "hc_attn_down_inject.weight", lv.hc_attn_down_inject) ||
            !req_tv(p + "hc_attn_up.weight", lv.hc_attn_up) ||
            !req_tv(p + "hc_ffn_norm.weight", lv.hc_ffn_norm) ||
            !req_tv(p + "hc_ffn_down_inject.weight", lv.hc_ffn_down_inject) ||
            !req_tv(p + "hc_ffn_up.weight", lv.hc_ffn_up)) {
            return false;
        }

        if (lv.is_recurrent) {
            if (!req_tv(p + "attn_qkv_gate.weight", lv.attn_qkv_gate) ||
                !req_tv(p + "ssm_beta_alpha.weight", lv.ssm_beta_alpha) ||
                !req_tv(p + "ssm_conv1d.weight", lv.ssm_conv1d) ||
                !req_tv(p + "ssm_a", lv.ssm_a) ||
                !req_tv(p + "ssm_dt.bias", lv.ssm_dt) ||
                !req_tv(p + "ssm_norm.weight", lv.ssm_norm) ||
                !req_tv(p + "ssm_out.weight", lv.ssm_out)) {
                return false;
            }
        } else {
            if (!req_tv(p + "attn_q.weight", lv.attn_q) ||
                !req_tv(p + "attn_k.weight", lv.attn_k) ||
                !req_tv(p + "attn_v.weight", lv.attn_v) ||
                !req_tv(p + "attn_output.weight", lv.attn_output) ||
                !req_tv(p + "attn_q_norm.weight", lv.attn_q_norm) ||
                !req_tv(p + "attn_k_norm.weight", lv.attn_k_norm) ||
                !req_tv(p + "indexer.q_proj.weight", lv.idx_q_proj) ||
                !req_tv(p + "indexer.k_proj.weight", lv.idx_k_proj) ||
                !req_tv(p + "indexer.q_norm.weight", lv.idx_q_norm) ||
                !req_tv(p + "indexer.k_norm.weight", lv.idx_k_norm)) {
                return false;
            }
        }

        if (lv.is_ple) {
            if (!req_tv(p + "ple_key.weight", lv.ple_key) ||
                !req_tv(p + "ple_value.weight", lv.ple_value) ||
                !req_tv(p + "ple_norm_key.weight", lv.ple_norm_key) ||
                !req_tv(p + "ple_norm_query.weight", lv.ple_norm_query) ||
                !req_tv(p + "ple_norm_conv.weight", lv.ple_norm_conv) ||
                !req_tv(p + "ple_conv1d.weight", lv.ple_conv1d)) {
                return false;
            }
        }

        if (!req_tv(p + "ffn_gate_inp.weight", lv.ffn_gate_inp) ||
            !req_tv(p + "ffn_gate_exps.weight", lv.ffn_gate_exps) ||
            !req_tv(p + "ffn_up_exps.weight", lv.ffn_up_exps) ||
            !req_tv(p + "ffn_down_exps.weight", lv.ffn_down_exps) ||
            !req_tv(p + "ffn_gate_inp_shexp.weight", lv.ffn_gate_inp_shexp) ||
            !req_tv(p + "ffn_gate_shexp.weight", lv.ffn_gate_shexp) ||
            !req_tv(p + "ffn_up_shexp.weight", lv.ffn_up_shexp) ||
            !req_tv(p + "ffn_down_shexp.weight", lv.ffn_down_shexp)) {
            return false;
        }

        // Bind exact MoE kernels based on this layer's quantization types
        const char* gu_kn = nullptr;
        const char* gu_r32_kn = nullptr;
        const char* gu_dedup_kn = nullptr;
        const char* gu_dedup34_kn = nullptr;
        const char* grp_gu_kn = nullptr;
        const char* grp_gu_32_kn = nullptr;
        switch (lv.ffn_gate_exps.info->type) {
            case GgmlType::IQ3_S:  gu_kn = "moe_exps_gate_up_swiglu_iq3_s";  gu_r32_kn = "moe_exps_gu_r32_iq3_s";  gu_dedup_kn = "moe_exps_gu_dedup_b2_iq3_s";  gu_dedup34_kn = "moe_exps_gu_dedup_b34_iq3_s";  grp_gu_kn = "moe_grouped_gu_iq3_s";  grp_gu_32_kn = "moe_grouped_gu_bn32_iq3_s";  break;
            case GgmlType::IQ4_XS: gu_kn = "moe_exps_gate_up_swiglu_iq4_xs"; gu_r32_kn = "moe_exps_gu_r32_iq4_xs"; gu_dedup_kn = "moe_exps_gu_dedup_b2_iq4_xs"; gu_dedup34_kn = "moe_exps_gu_dedup_b34_iq4_xs"; grp_gu_kn = "moe_grouped_gu_iq4_xs"; grp_gu_32_kn = "moe_grouped_gu_bn32_iq4_xs"; break;
            case GgmlType::Q8_0:   gu_kn = "moe_exps_gate_up_swiglu_q8_0";   gu_r32_kn = "moe_exps_gu_r32_q8_0";   gu_dedup_kn = "moe_exps_gu_dedup_b2_q8_0";   gu_dedup34_kn = "moe_exps_gu_dedup_b34_q8_0";   grp_gu_kn = "moe_grouped_gu_q8_0";   grp_gu_32_kn = "moe_grouped_gu_bn32_q8_0";   break;
            default:
                if (err_out) *err_out = "Unsupported MoE gate/up quant type at blk." + std::to_string(l);
                return false;
        }
        const char* dn_kn = nullptr;
        const char* dn_r16_kn = nullptr;
        const char* dn_dedup2_kn = nullptr;
        const char* dn_dedup34_kn = nullptr;
        const char* grp_dn_kn = nullptr;
        switch (lv.ffn_down_exps.info->type) {
            case GgmlType::IQ4_XS: dn_kn = "moe_down_reduce_iq4_xs"; dn_r16_kn = "moe_down_r16_iq4_xs"; dn_dedup2_kn = "moe_exps_down_dedup_b2_iq4_xs"; dn_dedup34_kn = "moe_exps_down_dedup_b34_iq4_xs"; grp_dn_kn = "moe_grouped_down_iq4_xs"; break;
            case GgmlType::Q4_K:   dn_kn = "moe_down_reduce_q4_K";   dn_r16_kn = "moe_down_r16_q4_K";   dn_dedup2_kn = "moe_exps_down_dedup_b2_q4_K";   dn_dedup34_kn = "moe_exps_down_dedup_b34_q4_K";   grp_dn_kn = "moe_grouped_down_q4_K";   break;
            case GgmlType::Q8_0:   dn_kn = "moe_down_reduce_q8_0";   dn_r16_kn = "moe_down_r16_q8_0";   dn_dedup2_kn = "moe_exps_down_dedup_b2_q8_0";   dn_dedup34_kn = "moe_exps_down_dedup_b34_q8_0";   grp_dn_kn = "moe_grouped_down_q8_0";   break;
            default:
                if (err_out) *err_out = "Unsupported MoE down quant type at blk." + std::to_string(l);
                return false;
        }
        if (!req_pso(gu_kn, lv.pso_exps_gu) || !req_pso(gu_r32_kn, lv.pso_exps_gu_r32) ||
            !req_pso(gu_dedup_kn, lv.pso_exps_gu_dedup) ||
            !req_pso(gu_dedup34_kn, lv.pso_exps_gu_dedup_b34) ||
            !req_pso(dn_kn, lv.pso_exps_down) || !req_pso(dn_r16_kn, lv.pso_exps_down_r16) ||
            !req_pso(dn_dedup2_kn, lv.pso_exps_down_dedup_b2) ||
            !req_pso(dn_dedup34_kn, lv.pso_exps_down_dedup_b34) ||
            !req_pso(grp_gu_kn, lv.pso_grouped_gu) || !req_pso(grp_gu_32_kn, lv.pso_grouped_gu_32) ||
            !req_pso(grp_dn_kn, lv.pso_grouped_down)) return false;

        if (l >= cfg_.backbone_layers()) {
            if (!req_tv(p + "nextn.enorm.weight", lv.nextn_enorm) ||
                !req_tv(p + "nextn.hnorm.weight", lv.nextn_hnorm) ||
                !req_tv(p + "nextn.eh_proj.weight", lv.nextn_eh_proj) ||
                !req_tv(p + "nextn.hc_head_norm.weight", lv.nextn_hc_head_norm) ||
                !req_tv(p + "nextn.hc_head_down.weight", lv.nextn_hc_head_down) ||
                !req_tv(p + "nextn.hc_head_up.weight", lv.nextn_hc_head_up)) {
                return false;
            }
        }
    }

    // Allocate static scratch arena
    impl_->max_batch = std::max(4, opts.max_batch_tokens);
    const size_t B = static_cast<size_t>(impl_->max_batch);
    const size_t H = static_cast<size_t>(cfg_.embedding_length);
    const size_t HC = static_cast<size_t>(cfg_.hc_count);
    const size_t HCD = HC * H;
    const size_t F = static_cast<size_t>(cfg_.expert_ffn_length);
    const size_t max_blocks = static_cast<size_t>((opts.max_ctx + 3) / 4);

    impl_->embd_buf       = metal_.alloc_shared(B * H * sizeof(float), "s_embd");
    impl_->res_hc_buf     = metal_.alloc_shared(B * HCD * sizeof(float), "s_res_hc");
    impl_->hc_xn_buf      = metal_.alloc_shared(B * HCD * sizeof(float), "s_hc_xn");
    impl_->hc_lo_inj_buf  = metal_.alloc_shared(4096, "s_hc_li");
    impl_->hc_lo_buf      = metal_.alloc_shared(B * cfg_.hc_low_rank * sizeof(float), "s_hc_lo");
    impl_->hc_inject_buf  = metal_.alloc_shared(B * HC * sizeof(float), "s_hc_inj");
    impl_->hc_gate_buf    = metal_.alloc_shared(B * HCD * sizeof(float), "s_hc_gate");
    impl_->cur_buf        = metal_.alloc_shared(B * H * sizeof(float), "s_cur");
    impl_->block_out_buf  = metal_.alloc_shared(B * H * sizeof(float), "s_blk_out");

    impl_->qkvz_buf       = metal_.alloc_shared(B * 12288 * sizeof(float), "s_qkvz");
    impl_->qkv_conv_buf   = metal_.alloc_shared(B * 8192 * sizeof(float), "s_qkv_conv");
    impl_->ba_buf         = metal_.alloc_shared(B * 64 * sizeof(float), "s_ba");
    impl_->beta_buf       = metal_.alloc_shared(B * 32 * sizeof(float), "s_beta");
    impl_->gate_dn_buf    = metal_.alloc_shared(B * 32 * sizeof(float), "s_gdn");
    impl_->dn_attn_out_buf= metal_.alloc_shared(B * 4096 * sizeof(float), "s_dn_ao");
    impl_->dn_norm_out_buf= metal_.alloc_shared(B * 4096 * sizeof(float), "s_dn_no");
    impl_->dn_U_buf       = metal_.alloc_shared(4096, "s_dn_U");
    impl_->dn_W_buf       = metal_.alloc_shared(4096, "s_dn_W");
    impl_->dn_Ks_buf      = metal_.alloc_shared(4096, "s_dn_Ks");
    impl_->dn_Qs_buf      = metal_.alloc_shared(4096, "s_dn_Qs");
    impl_->dn_P_buf       = metal_.alloc_shared(4096, "s_dn_P");
    impl_->dn_gend_buf    = metal_.alloc_shared(4096, "s_dn_ge");

    impl_->q_full_buf     = metal_.alloc_shared(B * 8192 * sizeof(float), "s_qfull");
    impl_->q_buf          = metal_.alloc_shared(B * 4096 * sizeof(float), "s_q");
    impl_->q_gate_buf     = metal_.alloc_shared(B * 4096 * sizeof(float), "s_qgate");
    impl_->k_buf          = metal_.alloc_shared(B * 512 * sizeof(float), "s_k");
    impl_->v_buf          = metal_.alloc_shared(B * 512 * sizeof(float), "s_v");
    impl_->qsa_out_buf    = metal_.alloc_shared(B * 4096 * sizeof(float), "s_qsa_out");
    impl_->qsa_split_out_buf = metal_.alloc_shared(4ULL * 16ULL * 16ULL * 256ULL * sizeof(float), "s_qsa_spo");
    impl_->qsa_split_ml_buf  = metal_.alloc_shared(4ULL * 16ULL * 16ULL * 2ULL * sizeof(float), "s_qsa_spml");
    impl_->idx_q_buf      = metal_.alloc_shared(B * 512 * sizeof(float), "s_idx_q");
    impl_->idx_k_raw_buf  = metal_.alloc_shared(B * 128 * sizeof(float), "s_idx_kraw");
    impl_->idx_scores_buf = metal_.alloc_shared(B * max_blocks * sizeof(float), "s_idx_sc");
    impl_->idx_sel_blocks_buf = metal_.alloc_shared(B * 512 * sizeof(int32_t), "s_idx_sb");
    impl_->idx_sel_counts_buf = metal_.alloc_shared(B * sizeof(uint32_t), "s_idx_cnt");

    impl_->ple_staged_buf[0] = metal_.alloc_shared(B * ple_.bytes_per_token(), "s_ple_q4_0");
    impl_->ple_staged_buf[1] = metal_.alloc_shared(B * ple_.bytes_per_token(), "s_ple_q4_1");
    impl_->ple_emb_buf    = metal_.alloc_shared(B * H * sizeof(float), "s_ple_emb");
    impl_->ple_key_buf    = metal_.alloc_shared(B * HCD * sizeof(float), "s_ple_key");
    impl_->ple_val_buf    = metal_.alloc_shared(B * H * sizeof(float), "s_ple_val");
    impl_->ple_gated_buf  = metal_.alloc_shared(B * HCD * sizeof(float), "s_ple_gated");
    impl_->ple_norm_buf   = metal_.alloc_shared(B * HCD * sizeof(float), "s_ple_norm");

    impl_->moe_router_logits_buf = metal_.alloc_shared(B * cfg_.expert_count * sizeof(float), "s_moe_rlog");
    impl_->moe_ids_buf           = metal_.alloc_shared(B * cfg_.expert_used_count * sizeof(int32_t), "s_moe_ids");
    impl_->moe_weights_buf       = metal_.alloc_shared(B * cfg_.expert_used_count * sizeof(float), "s_moe_w");
    impl_->moe_shg_buf           = metal_.alloc_shared(B * sizeof(float), "s_moe_shg");
    impl_->moe_hexp_buf          = metal_.alloc_shared(B * cfg_.expert_used_count * F * sizeof(float), "s_moe_hexp");
    impl_->moe_hsh_buf           = metal_.alloc_shared(B * F * sizeof(float), "s_moe_hsh");
    impl_->moe_exp_offsets_buf   = metal_.alloc_shared((cfg_.expert_count + 1) * sizeof(uint32_t), "s_moe_eoff");
    impl_->moe_sorted_idx_buf    = metal_.alloc_shared(B * cfg_.expert_used_count * sizeof(uint32_t), "s_moe_sidx");
    impl_->moe_tile_work_buf     = metal_.alloc_shared((cfg_.expert_count + (B * cfg_.expert_used_count) / 16 + 16) * sizeof(uint32_t), "s_moe_tw");
    impl_->moe_tile_count_buf    = metal_.alloc_shared(sizeof(uint32_t), "s_moe_tc");
    impl_->moe_tile_work_32_buf  = metal_.alloc_shared((cfg_.expert_count + (B * cfg_.expert_used_count) / 32 + 16) * sizeof(uint32_t), "s_moe_tw32");
    impl_->moe_tile_count_32_buf = metal_.alloc_shared(sizeof(uint32_t), "s_moe_tc32");
    impl_->moe_y_exp_buf         = metal_.alloc_shared(B * cfg_.expert_used_count * H * sizeof(float), "s_moe_yexp");
    impl_->moe_y_shexp_buf       = metal_.alloc_shared(B * H * sizeof(float), "s_moe_ysh");

    impl_->mtp_h_in_buf   = metal_.alloc_shared(B * HCD * sizeof(float), "s_mtp_hin");
    impl_->mtp_eh_in_buf  = metal_.alloc_shared(B * HC * (2 * H) * sizeof(float), "s_mtp_ehin");
    impl_->mtp_res_hc_buf = metal_.alloc_shared(B * HCD * sizeof(float), "s_mtp_reshc");

    impl_->logits_buf     = metal_.alloc_shared(4ULL * static_cast<size_t>(cfg_.vocab_size) * sizeof(float), "s_logits");

    // Build fast Q4_0 shadow copy of output.weight (286 MB) for 2x faster MTP drafting!
    // Verification ALWAYS uses the exact Q8_0 output.weight, so output distribution is 100% lossless.
    if (cfg_.nextn_predict_layers >= 1 && impl_->output_w.info->type == GgmlType::Q8_0) {
        const size_t ne0 = static_cast<size_t>(impl_->output_w.info->dims[0]);
        const size_t ne1 = static_cast<size_t>(impl_->output_w.info->dims[1]);
        const size_t n_blocks = ne0 / QK8_0;
        const size_t total_blocks = ne1 * n_blocks;
        impl_->output_draft_q4_0_buf = metal_.alloc_shared(total_blocks * sizeof(BlockQ4_0), "w_out_draft_q4");
        if (impl_->output_draft_q4_0_buf.contents) {
            const auto* src_q8 = static_cast<const BlockQ8_0*>(gguf_.tensor_data(*impl_->output_w.info));
            auto* dst_q4 = static_cast<BlockQ4_0*>(impl_->output_draft_q4_0_buf.contents);
            const unsigned n_threads = 8;
            std::vector<std::thread> workers;
            workers.reserve(n_threads);
            for (unsigned t = 0; t < n_threads; ++t) {
                const size_t b0 = (total_blocks * t) / n_threads;
                const size_t b1 = (total_blocks * (t + 1)) / n_threads;
                workers.emplace_back([src_q8, dst_q4, b0, b1]() {
                    for (size_t i = b0; i < b1; ++i) {
                        const BlockQ8_0& s = src_q8[i];
                        int8_t qmax = 0;
                        int amax = 0;
                        for (int k = 0; k < 32; ++k) {
                            int v = s.qs[k];
                            int av = v < 0 ? -v : v;
                            if (av > amax) { amax = av; qmax = static_cast<int8_t>(v); }
                        }
                        const float d4 = (fp16_to_fp32(s.d) * static_cast<float>(qmax)) / -8.0f;
                        const float inv_q = (qmax != 0) ? (-8.0f / static_cast<float>(qmax)) : 0.0f;
                        BlockQ4_0& d = dst_q4[i];
                        d.d = fp32_to_fp16(d4);
                        for (int j = 0; j < 16; ++j) {
                            int q0 = static_cast<int>(static_cast<float>(s.qs[j]) * inv_q + 8.5f);
                            int q1 = static_cast<int>(static_cast<float>(s.qs[j + 16]) * inv_q + 8.5f);
                            q0 = (q0 < 0) ? 0 : (q0 > 15 ? 15 : q0);
                            q1 = (q1 < 0) ? 0 : (q1 > 15 ? 15 : q1);
                            d.qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
                        }
                    }
                });
            }
            for (auto& w : workers) w.join();
        }
    }

    reset_state();
    return true;
}

void Qwen4ExpModel::reset_state() {
    kv_.reset();
    prev_m2_ = -1;
    prev_m1_ = -1;
}

void Qwen4ExpModel::commit_speculative(int32_t committed_slot,
                                       int32_t new_seq_len,
                                       int32_t prev_m2,
                                       int32_t prev_m1) {
    kv_.commit_speculative(committed_slot, new_seq_len);
    prev_m2_ = prev_m2;
    prev_m1_ = prev_m1;
}

bool Qwen4ExpModel::forward_backbone(const int32_t* tokens,
                                     int32_t n_tok,
                                     bool save_all_slots,
                                     bool logits_last_only,
                                     ForwardResult& out,
                                     std::string* err_out) {
    return forward_backbone_impl(tokens, n_tok, save_all_slots,
                                 logits_last_only ? 1 : 2, out, err_out);
}

bool Qwen4ExpModel::forward_backbone_impl(const int32_t* tokens,
                                          int32_t n_tok,
                                          bool save_all_slots,
                                          int32_t logits_mode,
                                          ForwardResult& out,
                                          std::string* err_out,
                                          bool ple_preloaded,
                                          int ple_buf_idx,
                                          const int32_t* next_ple_tokens,
                                          int32_t next_ple_cnt,
                                          int32_t next_ple_m2,
                                          int32_t next_ple_m1) {
    if (n_tok <= 0 || n_tok > impl_->max_batch) {
        if (err_out) *err_out = "Invalid n_tok in forward_backbone";
        return false;
    }
    if (save_all_slots && n_tok > kv_.num_state_slots()) {
        if (err_out) *err_out = "save_all_slots requires n_tok <= num_state_slots";
        return false;
    }
    if (logits_mode == 2 && n_tok > 4) {
        if (err_out) *err_out = "Full logits output only allocated for n_tok <= 4";
        return false;
    }
    if (kv_.seq_len() + n_tok > kv_.max_ctx()) {
        if (err_out) *err_out = "Context length exceeded max_ctx";
        return false;
    }

    // 1. Async F_NOCACHE NVMe PLE fetch (or wait on already-completed ping-pong prefetch!)
    bool single_cb = false;
    if (ple_preloaded) {
        ple_.wait_ready();
        single_cb = true;
    } else {
        ple_.prefetch_batch_async(tokens, n_tok, prev_m2_, prev_m1_, impl_->ple_staged_buf[ple_buf_idx].contents);
        single_cb = !ple_.has_pending_io();
    }

    // 2. CPU-only token_embd row lookup (Q8_0 -> FP32 directly into unified embd_buf)
    float* emb_dst = static_cast<float*>(impl_->embd_buf.contents);
    for (int32_t i = 0; i < n_tok; ++i) {
        int32_t tid = std::clamp(tokens[i], 0, cfg_.vocab_size - 1);
        const uint8_t* src = impl_->tok_embd_ptr + static_cast<size_t>(tid) * impl_->tok_embd_row_bytes;
        dequantize_row(impl_->tok_embd_info->type, src, emb_dst + static_cast<size_t>(i) * cfg_.embedding_length,
                       cfg_.embedding_length);
    }

    // Determine active slot & destination ring slots (zero-copy rollback!)
    const int32_t active_slot = kv_.active_slot();
    const int32_t n_slots = kv_.num_state_slots();
    uint32_t out_slots[4] = {0, 0, 0, 0};
    if (save_all_slots) {
        for (int32_t t = 0; t < n_tok; ++t) {
            out_slots[t] = static_cast<uint32_t>((active_slot + 1 + t) % n_slots);
            out.out_slots[t] = static_cast<int32_t>(out_slots[t]);
        }
    } else {
        out_slots[0] = static_cast<uint32_t>(active_slot);
        out.out_slots[0] = active_slot;
    }

    const uint32_t pos0 = static_cast<uint32_t>(kv_.seq_len());
    const uint32_t u_ntok = static_cast<uint32_t>(n_tok);
    id<MTLCommandQueue> queue = (id<MTLCommandQueue>)metal_.raw_queue();
    id<MTLBuffer> res_hc = (id<MTLBuffer>)impl_->res_hc_buf.handle;
    id<MTLBuffer> blk_out = (id<MTLBuffer>)impl_->block_out_buf.handle;
    const int32_t n_backbone = cfg_.backbone_layers();

    @autoreleasepool {
        // When PLE is 100% cached in LRU (single_cb == true), encode blk.0..output.weight
        // into ONE single MTLCommandBuffer! Otherwise commit blk.0 early to overlap NVMe I/O.
        id<MTLCommandBuffer> cb0 = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc0 = [cb0 computeCommandEncoder];

        HcParams hp{
            static_cast<uint32_t>(cfg_.embedding_length),
            static_cast<uint32_t>(cfg_.hc_count),
            static_cast<uint32_t>(cfg_.hc_low_rank),
            u_ntok,
            cfg_.rms_norm_eps,
        };
        [enc0 setComputePipelineState:impl_->p_hc_init];
        [enc0 setBuffer:(id<MTLBuffer>)impl_->embd_buf.handle offset:0 atIndex:0];
        [enc0 setBuffer:res_hc offset:0 atIndex:1];
        [enc0 setBytes:&hp length:sizeof(hp) atIndex:2];
        [enc0 dispatchThreads:MTLSizeMake(hp.hidden, u_ntok, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        bool next_norm_fused = false;
        {
            const auto& lv0 = impl_->layers[0];
            impl_->encode_hc_mix(enc0, cfg_, res_hc, lv0.hc_attn_norm, lv0.hc_attn_down_inject, lv0.hc_attn_up, true, u_ntok, false);
            impl_->encode_deltanet_layer(enc0, cfg_, kv_, lv0, u_ntok, active_slot, save_all_slots, out_slots);
            impl_->encode_hc_combine_and_norm(enc0, cfg_, res_hc, blk_out, lv0.hc_ffn_norm, u_ntok);
            impl_->encode_hc_mix(enc0, cfg_, res_hc, lv0.hc_ffn_norm, lv0.hc_ffn_down_inject, lv0.hc_ffn_up, true, u_ntok, true);
            impl_->encode_moe_layer(enc0, cfg_, lv0, u_ntok);
            if (n_backbone > 1 && !impl_->layers[1].is_ple) {
                impl_->encode_hc_combine_and_norm(enc0, cfg_, res_hc, blk_out, impl_->layers[1].hc_attn_norm, u_ntok);
                next_norm_fused = true;
            } else {
                impl_->encode_hc_combine(enc0, cfg_, res_hc, blk_out, u_ntok);
                next_norm_fused = false;
            }
        }

        id<MTLCommandBuffer> cb1 = cb0;
        id<MTLComputeCommandEncoder> enc1 = enc0;
        if (!single_cb) {
            [enc0 endEncoding];
            [cb0 commit];  // GPU starts blk.0 RIGHT NOW while NVMe fetches PLE for blk.1!
            cb1 = [queue commandBuffer];
            enc1 = [cb1 computeCommandEncoder];
        }

        for (int32_t l = 1; l < n_backbone; ++l) {
            const auto& lv = impl_->layers[static_cast<size_t>(l)];
            if (lv.is_ple) {
                impl_->encode_ple_layer(enc1, cfg_, kv_, lv, res_hc,
                                        (id<MTLBuffer>)impl_->ple_staged_buf[ple_buf_idx].handle,
                                        u_ntok, active_slot, save_all_slots, out_slots);
            }
            impl_->encode_hc_mix(enc1, cfg_, res_hc, lv.hc_attn_norm, lv.hc_attn_down_inject, lv.hc_attn_up, true, u_ntok, next_norm_fused);
            if (lv.is_recurrent) {
                impl_->encode_deltanet_layer(enc1, cfg_, kv_, lv, u_ntok, active_slot, save_all_slots, out_slots);
            } else {
                impl_->encode_qsa_layer(enc1, cfg_, kv_, lv, u_ntok, pos0, active_slot, save_all_slots, out_slots);
            }
            impl_->encode_hc_combine_and_norm(enc1, cfg_, res_hc, blk_out, lv.hc_ffn_norm, u_ntok);

            impl_->encode_hc_mix(enc1, cfg_, res_hc, lv.hc_ffn_norm, lv.hc_ffn_down_inject, lv.hc_ffn_up, true, u_ntok, true);
            impl_->encode_moe_layer(enc1, cfg_, lv, u_ntok);

            if (l + 1 < n_backbone) {
                if (!impl_->layers[static_cast<size_t>(l + 1)].is_ple) {
                    impl_->encode_hc_combine_and_norm(enc1, cfg_, res_hc, blk_out, impl_->layers[static_cast<size_t>(l + 1)].hc_attn_norm, u_ntok);
                    next_norm_fused = true;
                } else {
                    impl_->encode_hc_combine(enc1, cfg_, res_hc, blk_out, u_ntok);
                    next_norm_fused = false;
                }
            } else if (logits_mode > 0) {
                impl_->encode_hc_combine_and_norm(enc1, cfg_, res_hc, blk_out, impl_->output_hc_norm, u_ntok);
                next_norm_fused = true;
            } else {
                impl_->encode_hc_combine(enc1, cfg_, res_hc, blk_out, u_ntok);
                next_norm_fused = false;
            }
        }

        // Final output_hc mixer + LM head (skipped on non-final prefill chunks!)
        if (logits_mode > 0) {
            impl_->encode_hc_mix(enc1, cfg_, res_hc,
                                 impl_->output_hc_norm, impl_->output_hc_down, impl_->output_hc_up,
                                 false, u_ntok, next_norm_fused);

            if (logits_mode == 1) {
                size_t last_off = static_cast<size_t>(n_tok - 1) * cfg_.embedding_length * sizeof(float);
                impl_->encode_gemv(enc1, impl_->output_w,
                                   (id<MTLBuffer>)impl_->cur_buf.handle, last_off,
                                   (id<MTLBuffer>)impl_->logits_buf.handle, 0,
                                   1, 1.0f, true);
                out.n_logits_out = 1;
            } else {
                impl_->encode_gemv(enc1, impl_->output_w,
                                   (id<MTLBuffer>)impl_->cur_buf.handle, 0,
                                   (id<MTLBuffer>)impl_->logits_buf.handle, 0,
                                   u_ntok, 1.0f, true);
                out.n_logits_out = n_tok;
            }
        } else {
            out.n_logits_out = 0;
        }

        [enc1 endEncoding];

        if (!single_cb) {
            ple_.wait_ready();
        }

        [cb1 commit];

        // While GPU runs blk.1..blk.39 (~2,400 ms!), overlap NVMe PLE prefetch of the NEXT prefill chunk
        // into the ping-pong buffer ple_staged_buf[ple_buf_idx ^ 1] -> 0.00 ms NVMe wait on chunks 1+!
        if (next_ple_tokens && next_ple_cnt > 0) {
            ple_.prefetch_batch_async(next_ple_tokens, next_ple_cnt, next_ple_m2, next_ple_m1,
                                      impl_->ple_staged_buf[ple_buf_idx ^ 1].contents);
        }

        [cb1 waitUntilCompleted];
        if (cb1.status != MTLCommandBufferStatusCompleted) {
            if (err_out) *err_out = "Metal command buffer cb1 failed";
            return false;
        }
    }

    if (!save_all_slots) {
        kv_.set_seq_len(kv_.seq_len() + n_tok);
        if (n_tok >= 2) {
            prev_m2_ = tokens[n_tok - 2];
            prev_m1_ = tokens[n_tok - 1];
        } else {
            prev_m2_ = prev_m1_;
            prev_m1_ = tokens[0];
        }
    }

    out.logits = (logits_mode > 0) ? static_cast<const float*>(impl_->logits_buf.contents) : nullptr;
    out.h_nextn = static_cast<const float*>(impl_->res_hc_buf.contents);
    return true;
}

bool Qwen4ExpModel::forward_mtp(const int32_t* tokens,
                                const float* h_in,
                                int32_t n_tok,
                                int32_t mtp_pos0,
                                bool compute_logits,
                                ForwardResult& out,
                                std::string* err_out) {
    if (n_tok <= 0 || n_tok > impl_->max_batch) {
        if (err_out) *err_out = "Invalid n_tok in forward_mtp";
        return false;
    }
    if (cfg_.nextn_predict_layers < 1) {
        if (err_out) *err_out = "Model has no MTP layer";
        return false;
    }

    const int32_t mtp_l = cfg_.backbone_layers();  // blk.40
    const auto& lv = impl_->layers[static_cast<size_t>(mtp_l)];
    const size_t H = static_cast<size_t>(cfg_.embedding_length);
    const size_t HC = static_cast<size_t>(cfg_.hc_count);
    const size_t HCD = HC * H;

    // 1. CPU lookup of token_embd for candidate tokens
    float* emb_dst = static_cast<float*>(impl_->embd_buf.contents);
    for (int32_t i = 0; i < n_tok; ++i) {
        int32_t tid = std::clamp(tokens[i], 0, cfg_.vocab_size - 1);
        const uint8_t* src = impl_->tok_embd_ptr + static_cast<size_t>(tid) * impl_->tok_embd_row_bytes;
        dequantize_row(impl_->tok_embd_info->type, src, emb_dst + static_cast<size_t>(i) * H,
                       static_cast<int64_t>(H));
    }

    // Copy h_in into mtp_h_in_buf if not already pointing to it
    if (h_in != impl_->mtp_h_in_buf.contents) {
        std::memcpy(impl_->mtp_h_in_buf.contents, h_in, static_cast<size_t>(n_tok) * HCD * sizeof(float));
    }

    const uint32_t u_ntok = static_cast<uint32_t>(n_tok);
    const uint32_t u_pos0 = static_cast<uint32_t>(mtp_pos0);
    const uint32_t out_slots[4] = {0, 0, 0, 0};  // MTP QSA uses slot 0 for idx_tail

    id<MTLCommandQueue> queue = (id<MTLCommandQueue>)metal_.raw_queue();
    id<MTLBuffer> mtp_res_hc = (id<MTLBuffer>)impl_->mtp_res_hc_buf.handle;
    id<MTLBuffer> blk_out = (id<MTLBuffer>)impl_->block_out_buf.handle;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. NextN input prep: enorm(e) + single 8192-wide hnorm(h) -> mtp_eh_in_buf [n_tok*4, 4096]
        MtpParams mp{u_ntok, static_cast<uint32_t>(H), static_cast<uint32_t>(HC), cfg_.rms_norm_eps};
        [enc setComputePipelineState:impl_->p_mtp_prep];
        [enc setBuffer:(id<MTLBuffer>)impl_->embd_buf.handle offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)impl_->mtp_h_in_buf.handle offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)lv.nextn_enorm.mtl_buffer offset:lv.nextn_enorm.offset atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)lv.nextn_hnorm.mtl_buffer offset:lv.nextn_hnorm.offset atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)impl_->mtp_eh_in_buf.handle offset:0 atIndex:4];
        [enc setBytes:&mp length:sizeof(mp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(u_ntok, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 2. eh_proj [4096 -> 2048] across all n_tok * 4 streams -> mtp_res_hc_buf [n_tok, 4, 2048]
        impl_->encode_gemv(enc, lv.nextn_eh_proj,
                           (id<MTLBuffer>)impl_->mtp_eh_in_buf.handle, 0,
                           mtp_res_hc, 0,
                           u_ntok * static_cast<uint32_t>(HC), 1.0f, true);

        // 3. Full QSA + MoE block (blk.40) with fused hc_post_combine_norm!
        impl_->encode_hc_mix(enc, cfg_, mtp_res_hc, lv.hc_attn_norm, lv.hc_attn_down_inject, lv.hc_attn_up, true, u_ntok, false);
        impl_->encode_qsa_layer(enc, cfg_, kv_, lv, u_ntok, u_pos0, 0, false, out_slots);
        impl_->encode_hc_combine_and_norm(enc, cfg_, mtp_res_hc, blk_out, lv.hc_ffn_norm, u_ntok);

        impl_->encode_hc_mix(enc, cfg_, mtp_res_hc, lv.hc_ffn_norm, lv.hc_ffn_down_inject, lv.hc_ffn_up, true, u_ntok, true);
        impl_->encode_moe_layer(enc, cfg_, lv, u_ntok);

        // 4. Optional logits via nextn.hc_head_* + fast Q4_0 draft LM head (100% lossless via exact Q8_0 verify!)
        if (compute_logits) {
            impl_->encode_hc_combine_and_norm(enc, cfg_, mtp_res_hc, blk_out, lv.nextn_hc_head_norm, u_ntok);
            impl_->encode_hc_mix(enc, cfg_, mtp_res_hc,
                                 lv.nextn_hc_head_norm, lv.nextn_hc_head_down, lv.nextn_hc_head_up,
                                 false, u_ntok, true);
            size_t last_off = static_cast<size_t>(n_tok - 1) * H * sizeof(float);
            if (impl_->output_draft_q4_0_buf.handle) {
                GemvParams gp{
                    static_cast<uint32_t>(impl_->output_w.info->dims[0]),
                    static_cast<uint32_t>(impl_->output_w.info->dims[1]),
                    1u,
                    1.0f,
                };
                [enc setComputePipelineState:impl_->p_gemv_q4_0_r2_b1];
                [enc setBuffer:(id<MTLBuffer>)impl_->output_draft_q4_0_buf.handle offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)impl_->cur_buf.handle offset:last_off atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)impl_->logits_buf.handle offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((gp.ne1 + 7) / 8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else {
                impl_->encode_gemv(enc, impl_->output_w,
                                   (id<MTLBuffer>)impl_->cur_buf.handle, last_off,
                                   (id<MTLBuffer>)impl_->logits_buf.handle, 0,
                                   1, 1.0f, true);
            }
            out.n_logits_out = 1;
        } else {
            impl_->encode_hc_combine(enc, cfg_, mtp_res_hc, blk_out, u_ntok);
            out.n_logits_out = 0;
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            if (err_out) *err_out = "Metal command buffer (MTP) failed";
            return false;
        }
    }

    out.logits = compute_logits ? static_cast<const float*>(impl_->logits_buf.contents) : nullptr;
    out.h_nextn = static_cast<const float*>(impl_->mtp_res_hc_buf.contents);
    return true;
}

bool Qwen4ExpModel::prefill(const std::vector<int32_t>& tokens,
                            bool sync_mtp_kv,
                            ForwardResult& out,
                            std::string* err_out) {
    if (tokens.empty()) {
        if (err_out) *err_out = "Cannot prefill empty prompt";
        return false;
    }

    const int32_t n_total = static_cast<int32_t>(tokens.size());
    const int32_t chunk_sz = impl_->max_batch;
    const size_t HCD = static_cast<size_t>(cfg_.hc_count * cfg_.embedding_length);

    // For syncing blk.40 MTP KV cache during prefill:
    // Position p of blk.40 (for p = 0 .. n_total - 2) sees (tok[p+1], h_trunk[p]).
    std::vector<float> saved_prev_h;
    std::vector<int32_t> mtp_toks;
    mtp_toks.reserve(static_cast<size_t>(chunk_sz));
    int32_t pos_cursor = kv_.seq_len();
    int ple_idx = 0;
    bool ple_preloaded = false;

    for (int32_t off = 0; off < n_total; off += chunk_sz) {
        int32_t cnt = std::min(chunk_sz, n_total - off);
        bool is_last = (off + cnt == n_total);

        // Compute ping-pong async NVMe prefetch arguments for the NEXT chunk (if any)
        const int32_t* next_ptr = nullptr;
        int32_t next_cnt = 0, next_m2 = -1, next_m1 = -1;
        if (!is_last) {
            int32_t next_off = off + cnt;
            next_ptr = tokens.data() + next_off;
            next_cnt = std::min(chunk_sz, n_total - next_off);
            if (cnt >= 2) {
                next_m2 = tokens[off + cnt - 2];
                next_m1 = tokens[off + cnt - 1];
            } else {
                next_m2 = prev_m1_;
                next_m1 = tokens[off];
            }
        }

        if (!forward_backbone_impl(tokens.data() + off, cnt, false, /*logits_mode=*/is_last ? 1 : 0, out, err_out,
                                   ple_preloaded, ple_idx, next_ptr, next_cnt, next_m2, next_m1)) {
            if (next_ptr) ple_.wait_ready();
            return false;
        }
        ple_preloaded = (next_ptr != nullptr);
        ple_idx ^= 1;

        if (sync_mtp_kv && cfg_.nextn_predict_layers >= 1) {
            // Zero-allocation MTP hidden-state feed directly into mtp_h_in_buf!
            mtp_toks.clear();
            float* mtp_h_dst = static_cast<float*>(impl_->mtp_h_in_buf.contents);
            int32_t mtp_pos0 = pos_cursor;
            size_t dst_row = 0;
            if (!saved_prev_h.empty()) {
                mtp_pos0 = pos_cursor - 1;
                mtp_toks.push_back(tokens[off]);
                std::memcpy(mtp_h_dst, saved_prev_h.data(), HCD * sizeof(float));
                dst_row = 1;
            }
            if (cnt > 1) {
                for (int32_t i = 0; i + 1 < cnt; ++i) mtp_toks.push_back(tokens[off + i + 1]);
                std::memcpy(mtp_h_dst + dst_row * HCD, out.h_nextn, static_cast<size_t>(cnt - 1) * HCD * sizeof(float));
            }
            if (!is_last) {
                saved_prev_h.assign(
                    out.h_nextn + static_cast<size_t>(cnt - 1) * HCD,
                    out.h_nextn + static_cast<size_t>(cnt) * HCD);
            }
            if (!mtp_toks.empty()) {
                ForwardResult mtp_dummy{};
                if (!forward_mtp(mtp_toks.data(), mtp_h_dst, static_cast<int32_t>(mtp_toks.size()),
                                 mtp_pos0, /*compute_logits=*/false, mtp_dummy, err_out)) {
                    if (ple_preloaded) ple_.wait_ready();
                    return false;
                }
            }
        }
        pos_cursor += cnt;
    }

    // Point out.h_nextn directly to the final prompt token's hidden state [8192]
    int32_t last_chunk_cnt = (n_total - 1) % chunk_sz + 1;
    out.h_nextn = static_cast<const float*>(impl_->res_hc_buf.contents) +
                  static_cast<size_t>(last_chunk_cnt - 1) * HCD;
    return true;
}

}  // namespace q4metal
