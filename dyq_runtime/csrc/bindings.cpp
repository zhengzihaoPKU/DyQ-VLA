#include <torch/extension.h>

#include "dyq/graph_dispatcher.h"

#include <tuple>
#include <vector>

namespace dyq {
std::vector<int> graph_dispatcher_self_test_cuda(int prefix_bits, int flow_bits);
std::vector<int> graph_dispatcher_sequence_test_cuda(
    const std::vector<int>& prefix_bits, const std::vector<int>& flow_bits);
}

torch::Tensor pack_int4_cuda(torch::Tensor values);
torch::Tensor unpack_int4_cuda(torch::Tensor packed, std::int64_t logical_k);
torch::Tensor pack_int2_cuda(torch::Tensor values);
torch::Tensor unpack_int2_cuda(torch::Tensor packed, std::int64_t logical_k);
void expand_int2_to_int4_out_cuda(torch::Tensor packed2,
                                  torch::Tensor packed4,
                                  std::int64_t logical_k);
void gpu_keepalive_cycles_cuda(torch::Tensor device_anchor,
                               std::int64_t cycles);
void gpu_keepalive_until_stopped_cuda(torch::Tensor stop_flag,
                                      std::int64_t max_cycles);
torch::Tensor make_mapped_keepalive_flag_cuda(
    torch::Tensor device_anchor);
void gpu_keepalive_until_host_stopped_cuda(
    torch::Tensor device_anchor, torch::Tensor host_stop_flag,
    std::int64_t max_cycles);
std::vector<std::int64_t> l2_persisting_capabilities_cuda(
    torch::Tensor device_anchor);
void set_l2_persisting_limit_cuda(
    torch::Tensor device_anchor, std::int64_t bytes);
void set_current_stream_l2_access_policy_cuda(
    torch::Tensor allocation, std::int64_t bytes, double hit_ratio);
void clear_current_stream_l2_access_policy_cuda(torch::Tensor device_anchor);
void reset_l2_persisting_cache_cuda(torch::Tensor device_anchor);
void prefetch_l2_cache_lines_cuda(
    torch::Tensor allocation, std::int64_t byte_offset,
    std::int64_t bytes);
void unpack_int4_signed_out_cuda(
    torch::Tensor packed, torch::Tensor expanded);
std::tuple<torch::Tensor, torch::Tensor> quantize_activation_cuda(
    torch::Tensor input, std::int64_t bits);
void quantize_int8_qserve_out_cuda(torch::Tensor input,
                                   torch::Tensor qinput,
                                   torch::Tensor float_scale_workspace,
                                   torch::Tensor half_scale,
                                   torch::Tensor scaled_sum);
void quantize_int8_signed_out_cuda(
    torch::Tensor input, torch::Tensor qinput, torch::Tensor scale);
void quantize_int8_dual_int4_out_cuda(
    torch::Tensor input, torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor scale);
void quantize_pow2_int8_dual_int4_out_cuda(
    torch::Tensor input, torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor scale);
void cutlass_w4a8_dual_int4_scaled_out_cuda(
    torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor input_scale, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k, bool mainloop_only, bool disable_scales,
    std::int64_t pipeline_stages);
void cutlass_w4a8_dual_int4_scaled_residual_out_cuda(
    torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor input_scale, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor residual,
    torch::Tensor output, std::int64_t logical_k,
    std::int64_t pipeline_stages, bool warp_m32);
void cutlass_w4a8_dual_int4_splitk_residual_out_cuda(
    torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor input_scale, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor residual,
    torch::Tensor workspace, torch::Tensor output,
    std::int64_t logical_k, std::int64_t splits,
    std::int64_t pipeline_stages);
void cutlass_w4a8_dual_int4_gate_up_product_out_cuda(
    torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor input_scale, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor product,
    torch::Tensor tile_max, std::int64_t logical_k,
    std::int64_t pipeline_stages, bool approximate_gelu);
void quantize_signed_warp_out_cuda(
    torch::Tensor input, torch::Tensor output, torch::Tensor scale,
    std::int64_t bits, std::int64_t threads);
void quantize_pow2_signed_warp_out_cuda(
    torch::Tensor input, torch::Tensor output, torch::Tensor scale,
    std::int64_t bits, std::int64_t threads);
void smooth_divide_bf16_out_cuda(
    torch::Tensor input, torch::Tensor smooth, torch::Tensor output);
void permute_bf16_i32_out_cuda(
    torch::Tensor input, torch::Tensor permutation, torch::Tensor output);
void rotate64_bf16_out_cuda(
    torch::Tensor input, torch::Tensor rotation, torch::Tensor output);
void smooth_rotate64_bf16_out_cuda(
    torch::Tensor input, torch::Tensor smooth, torch::Tensor rotation,
    torch::Tensor output);
void structured_spreading_rotation64_bf16_out_cuda(
    torch::Tensor input, torch::Tensor spreading_base,
    torch::Tensor sequence, torch::Tensor output);
void permute_structured_spreading32_quantize_pow2_dual_int4_out_cuda(
    torch::Tensor input, torch::Tensor permutation,
    torch::Tensor spreading_base, torch::Tensor sequence,
    torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor scale);
void permute_rotate32_bf16_out_cuda(
    torch::Tensor input, torch::Tensor permutation,
    torch::Tensor rotation, torch::Tensor output);
void permute_rotate32_quantize_pow2_int4_out_cuda(
    torch::Tensor input, torch::Tensor permutation,
    torch::Tensor rotation, torch::Tensor packed, torch::Tensor scale);
void permute_rotate32_quantize_sparse_int2_out_cuda(
    torch::Tensor input, torch::Tensor permutation,
    torch::Tensor rotation, torch::Tensor packed, torch::Tensor scale,
    torch::Tensor metadata);
void rotate32_quantize_pow2_int4_out_cuda(
    torch::Tensor input, torch::Tensor rotation,
    torch::Tensor packed, torch::Tensor scale);
void rotate32_quantize_pow2_int4_project_out_cuda(
    torch::Tensor input, torch::Tensor rotation,
    torch::Tensor packed, torch::Tensor scale,
    torch::Tensor projection, torch::Tensor residual_output);
void rotate32_quantize_pow2_int4_register_out_cuda(
    torch::Tensor input, torch::Tensor rotation,
    torch::Tensor packed, torch::Tensor scale);
void permute_rotate32_quantize_pow2_int8_out_cuda(
    torch::Tensor input, torch::Tensor permutation,
    torch::Tensor rotation, torch::Tensor qinput, torch::Tensor scale);
void permute_rotate32_quantize_pow2_dual_int4_out_cuda(
    torch::Tensor input, torch::Tensor permutation,
    torch::Tensor rotation, torch::Tensor low_plane,
    torch::Tensor high_plane, torch::Tensor scale);
void permute_rotate32_quantize_pow2_dual_int4_variant_out_cuda(
    torch::Tensor input, torch::Tensor permutation,
    torch::Tensor rotation, torch::Tensor low_plane,
    torch::Tensor high_plane, torch::Tensor scale, std::int64_t threads);
void permute_rotate32_quantize_pow2_dual_int4_tiled_out_cuda(
    torch::Tensor input, torch::Tensor permutation,
    torch::Tensor rotation, torch::Tensor workspace,
    torch::Tensor tile_maxima, torch::Tensor low_plane,
    torch::Tensor high_plane, torch::Tensor scale,
    std::int64_t splits, std::int64_t threads);
void gate_up_product_smooth_r1_permute_r2_quantize_pow2_int4_out_cuda(
    torch::Tensor gate_up, torch::Tensor smooth, torch::Tensor rotation1,
    torch::Tensor inverse_permutation, torch::Tensor rotation2,
    torch::Tensor workspace, torch::Tensor packed, torch::Tensor scale);
void rotate32_bf16_out_cuda(
    torch::Tensor input, torch::Tensor rotation, torch::Tensor output);
void gate_up_product_smooth_rotate32_bf16_out_cuda(
    torch::Tensor gate_up, torch::Tensor smooth,
    torch::Tensor rotation, torch::Tensor output);
void rmsnorm_smooth_rotate32_bf16_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor smooth,
    torch::Tensor rotation, double epsilon, torch::Tensor inverse_rms,
    torch::Tensor output);
void gate_up_product_smooth_rotate32_permute_bf16_out_cuda(
    torch::Tensor gate_up, torch::Tensor smooth,
    torch::Tensor rotation, torch::Tensor inverse_permutation,
    torch::Tensor output);
void gate_up_quantize_out_cuda(
    torch::Tensor gate_up, torch::Tensor output, torch::Tensor scale,
    std::int64_t bits, bool interleaved, std::int64_t threads);
void gate_up_quantize_dual_int4_out_cuda(
    torch::Tensor gate_up, torch::Tensor low_plane,
    torch::Tensor high_plane, torch::Tensor scale,
    bool interleaved, std::int64_t threads);
void gate_up_quantize_pow2_dual_int4_out_cuda(
    torch::Tensor gate_up, torch::Tensor low_plane,
    torch::Tensor high_plane, torch::Tensor scale,
    std::int64_t threads);
void gate_up_quantize_dual_int4_register_out_cuda(
    torch::Tensor gate_up, torch::Tensor low_plane,
    torch::Tensor high_plane, torch::Tensor scale, std::int64_t threads,
    bool approximate_gelu, bool hybrid_exact_gelu,
    bool immediate_hybrid_exact_gelu);
void gelu_tanh_bf16_exact_approx_out_cuda(
    torch::Tensor input, torch::Tensor exact, torch::Tensor approximate);
void gate_up_quantize_pow2_dual_int4_register_out_cuda(
    torch::Tensor gate_up, torch::Tensor low_plane,
    torch::Tensor high_plane, torch::Tensor scale, std::int64_t threads);
void gate_up_quantize_lut_out_cuda(
    torch::Tensor gate_up, torch::Tensor output, torch::Tensor scale,
    std::int64_t bits, bool interleaved, std::int64_t threads);
void gate_up_quantize_approx_out_cuda(
    torch::Tensor gate_up, torch::Tensor output, torch::Tensor scale,
    std::int64_t bits, bool interleaved, std::int64_t threads);
void gate_up_quantize_interleaved_a8_unroll_out_cuda(
    torch::Tensor gate_up, torch::Tensor output, torch::Tensor scale,
    std::int64_t threads, std::int64_t unroll);
void gate_up_transposed_quantize_int8_out_cuda(
    torch::Tensor transposed_gate_up, torch::Tensor product,
    torch::Tensor tile_max, torch::Tensor output, torch::Tensor scale,
    std::int64_t tile_channels);
void gate_up_product_tile_max_quantize_dual_int4_out_cuda(
    torch::Tensor product, torch::Tensor tile_max,
    torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor scale);
void gate_up_product_tile_max_quantize_dual_int4_register_out_cuda(
    torch::Tensor product, torch::Tensor tile_max,
    torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor scale, std::int64_t threads);
void gate_up_product_tile_max_quantize_dual_int4_reciprocal_register_out_cuda(
    torch::Tensor product, torch::Tensor tile_max,
    torch::Tensor low_plane, torch::Tensor high_plane,
    torch::Tensor scale, std::int64_t threads);
void gate_up_quantize_interleaved_a4_ilp4_out_cuda(
    torch::Tensor gate_up, torch::Tensor output, torch::Tensor scale);
void gate_up_quantize_interleaved_a4_flow_ilp_out_cuda(
    torch::Tensor gate_up, torch::Tensor output, torch::Tensor scale,
    std::int64_t threads, std::int64_t unroll);
void gate_up_quantize_interleaved_a4_flow_register_prefetch_out_cuda(
    torch::Tensor gate_up, torch::Tensor output, torch::Tensor scale,
    torch::Tensor down_weight);
void gate_up_quantize_interleaved_a4_tiled_out_cuda(
    torch::Tensor gate_up, torch::Tensor product, torch::Tensor tile_max,
    torch::Tensor output, torch::Tensor scale, std::int64_t tiles);
void gate_up_product_bf16_out_cuda(
    torch::Tensor gate_up, torch::Tensor output, bool interleaved);
void gate_up_product_separate_bf16_out_cuda(
    torch::Tensor gate, torch::Tensor up, torch::Tensor output);
void gate_up_product_smooth_bf16_out_cuda(
    torch::Tensor gate_up, torch::Tensor smooth, torch::Tensor output,
    bool interleaved);
void gelu_tanh_bf16_inplace_out_cuda(
    torch::Tensor input, torch::Tensor output, std::int64_t variant);
void gate_up_product_given_max_quantize_out_cuda(
    torch::Tensor product, torch::Tensor row_max, torch::Tensor output,
    torch::Tensor scale, std::int64_t bits);
void siglip_residual_layernorm_bf16_out_cuda(
    torch::Tensor input, torch::Tensor residual, torch::Tensor weight,
    torch::Tensor bias, double epsilon, torch::Tensor residual_output,
    torch::Tensor normalized_output);
void siglip_residual_layernorm_bf16_fast_merge_out_cuda(
    torch::Tensor input, torch::Tensor residual, torch::Tensor weight,
    torch::Tensor bias, double epsilon, torch::Tensor residual_output,
    torch::Tensor normalized_output);
void siglip_grouped_qkv_bf16_out_cuda(
    torch::Tensor input, torch::Tensor q_weight, torch::Tensor q_bias,
    torch::Tensor k_weight, torch::Tensor k_bias, torch::Tensor v_weight,
    torch::Tensor v_bias, torch::Tensor q_output, torch::Tensor k_output,
    torch::Tensor v_output, torch::Tensor pointer_workspace);
void cutlass_w4a4_flow_adarms_cta_local_scaled_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor input_scale,
    torch::Tensor packed_scratch, torch::Tensor scale_scratch,
    torch::Tensor inverse_scratch, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output);
void siglip_dual_linear_bf16_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor output, std::int64_t variant);
void concat_repeat_kv_bf16_out_cuda(
    torch::Tensor prefix, torch::Tensor suffix, torch::Tensor output,
    std::int64_t groups);
void dual_suffix_cache_update_bf16_out_cuda(
    torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor key_suffix, torch::Tensor value_suffix,
    std::int64_t start);
void cutlass_flow_qk_bf16_variant_out_cuda(
    torch::Tensor query, torch::Tensor key, torch::Tensor output,
    std::int64_t variant);
void cutlass_flow_o_bf16_variant_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor output,
    std::int64_t variant);
void cutlass_flow_down_bf16_variant_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor output,
    std::int64_t variant);
void cutlass_flow_o_bf16_gated_residual_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor gate,
    torch::Tensor residual, torch::Tensor output, std::int64_t variant);
void cutlass_flow_kv_bf16_variant_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor output,
    std::int64_t variant);
void cutlass_flow_q_bf16_variant_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor output,
    std::int64_t variant);
void cutlass_flow_projection_bf16_splitk_variant_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor workspace,
    torch::Tensor output, std::int64_t split_count, std::int64_t variant);
void cutlass_flow_qk_softmax_exact_cooperative_bf16_out_cuda(
    torch::Tensor query, torch::Tensor key, torch::Tensor mask,
    double scaling, torch::Tensor scores, torch::Tensor probabilities);
void flow_attention_splitkv_cooperative_bf16_out_cuda(
    torch::Tensor query, torch::Tensor key, torch::Tensor value,
    torch::Tensor mask, double scaling, torch::Tensor probabilities,
    torch::Tensor partial_output, torch::Tensor output);
void cutlass_flow_av_bf16_variant_out_cuda(
    torch::Tensor probabilities, torch::Tensor value, torch::Tensor output,
    std::int64_t variant);
void flow_av_skip_zero_tiles_bf16_out_cuda(
    torch::Tensor probabilities, torch::Tensor value, torch::Tensor output);
void flow_av_skip_zero_mma_exact_bf16_out_cuda(
    torch::Tensor probabilities, torch::Tensor value, torch::Tensor output);
void flow_av_skip_zero_mma_exact_variant_bf16_out_cuda(
    torch::Tensor probabilities, torch::Tensor value, torch::Tensor output,
    std::int64_t variant);
void flow_av_segmented_active_exact_bf16_out_cuda(
    torch::Tensor probabilities, torch::Tensor value, torch::Tensor output);
void flow_av_gather_zero_tiles_bf16_out_cuda(
    torch::Tensor probabilities, torch::Tensor value,
    torch::Tensor gather_indices, torch::Tensor compact_probabilities,
    torch::Tensor output);
void flow_av_compact_active_tiles_prepacked_bf16_out_cuda(
    torch::Tensor compact_probabilities, torch::Tensor compact_value,
    torch::Tensor output, std::int64_t variant);
void flow_av_compact_active_tiles_bf16_out_cuda(
    torch::Tensor probabilities, torch::Tensor value,
    torch::Tensor compact_probabilities, torch::Tensor compact_value,
    torch::Tensor output, std::int64_t variant);
void flow_av_compact_tiled626_bf16_out_cuda(
    torch::Tensor probabilities, torch::Tensor value,
    torch::Tensor compact_probabilities, torch::Tensor compact_value,
    torch::Tensor output, std::int64_t variant);
std::tuple<torch::Tensor, torch::Tensor> quantize_pack_int4_cuda(
    torch::Tensor input);
void quantize_pack_int4_out_cuda(torch::Tensor input,
                                 torch::Tensor packed,
                                 torch::Tensor scales);
std::tuple<torch::Tensor, torch::Tensor> quantize_pack_int2_cuda(
    torch::Tensor input);
void quantize_pack_int2_out_cuda(torch::Tensor input,
                                 torch::Tensor packed,
                                 torch::Tensor scales);
torch::Tensor w4a_int_linear_cuda(torch::Tensor qinput,
                                  torch::Tensor input_scale,
                                  torch::Tensor packed_weight,
                                  torch::Tensor weight_scale,
                                  std::int64_t logical_k,
                                  c10::ScalarType output_dtype);
torch::Tensor w4a16_linear_cuda(torch::Tensor input,
                                torch::Tensor packed_weight,
                                torch::Tensor weight_scale,
                                std::int64_t logical_k);
torch::Tensor cutlass_w4a4_gemm_cuda(torch::Tensor packed_input,
                                     torch::Tensor packed_weight,
                                     std::int64_t logical_k);
void cutlass_w4a4_splitk_gated_residual_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor workspace,
    torch::Tensor accumulator, torch::Tensor output,
    std::int64_t logical_k, std::int64_t split_count);
void cutlass_w4a4_splitk_fused_gated_residual_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor workspace,
    torch::Tensor output, std::int64_t logical_k,
    std::int64_t split_count);
void cutlass_w4a4_splitk_fused_gated_residual_variant_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor workspace,
    torch::Tensor output, std::int64_t logical_k,
    std::int64_t split_count, std::int64_t kernel_variant);
void cutlass_w4a4_splitk_gated_residual_next_adarms_variant_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor workspace,
    torch::Tensor next_modulation_scale,
    torch::Tensor next_modulation_shift, torch::Tensor output,
    torch::Tensor next_normalized, double epsilon, std::int64_t logical_k,
    std::int64_t split_count, std::int64_t kernel_variant,
    std::int64_t adarms_threads);
void cutlass_w4a4_blockscale_gated_residual_out_cuda(
    torch::Tensor packed_input, torch::Tensor block_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor workspace,
    torch::Tensor output, std::int64_t logical_k,
    std::int64_t group_size, std::int64_t kernel_variant);
void cutlass_w4a4_blockscale_scaled_out_cuda(
    torch::Tensor packed_input, torch::Tensor block_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor workspace, torch::Tensor output,
    std::int64_t logical_k, std::int64_t group_size,
    std::int64_t kernel_variant);
torch::Tensor cutlass_w4a4_scaled_cuda(torch::Tensor packed_input,
                                       torch::Tensor input_scale,
                                       torch::Tensor packed_weight,
                                       torch::Tensor weight_scale,
                                       std::int64_t logical_k);
void cutlass_w4a4_scaled_out_cuda(torch::Tensor packed_input,
                                 torch::Tensor input_scale,
                                 torch::Tensor packed_weight,
                                 torch::Tensor weight_scale,
                                 torch::Tensor output,
                                 std::int64_t logical_k);
void cutlass_w4a2_scaled_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k);
std::vector<torch::Tensor> quantize_pack_sparse_int2_cuda(
    torch::Tensor input);
void quantize_pack_sparse_int2_out_cuda(
    torch::Tensor input, torch::Tensor packed_input,
    torch::Tensor input_scale, torch::Tensor reordered_metadata);
void quantize_pack_sparse_int2_m16_out_cuda(
    torch::Tensor input, torch::Tensor packed_input,
    torch::Tensor input_scale, torch::Tensor reordered_metadata);
torch::Tensor unpack_sparse_int2_cuda(
    torch::Tensor packed_input, torch::Tensor reordered_metadata,
    std::int64_t logical_m, std::int64_t logical_k);
torch::Tensor unpack_sparse_int2_m16_cuda(
    torch::Tensor packed_input, torch::Tensor reordered_metadata,
    std::int64_t logical_m, std::int64_t logical_k);
void cutlass_sparse_w4a2_scaled_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor reordered_metadata, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k);
void cutlass_sparse_w4a2_scaled_variant_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor reordered_metadata, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k, std::int64_t variant);
void warp_w4a2_m16_scaled_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor reordered_metadata, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_rows, std::int64_t logical_k);
void cutlass_w4a4_scaled_variant_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k, std::int64_t variant);
void cutlass_w4a4_flow_adarms_scaled_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor packed_input,
    torch::Tensor input_scale, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output);
void cutlass_w4a4_flow_attention_o_quant_gated_residual_out_cuda(
    torch::Tensor input, torch::Tensor packed_input,
    torch::Tensor input_scale, torch::Tensor partial_max,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor output);
void cutlass_w4a4_flow_qkv_rope_cache_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor cosine, torch::Tensor sine, torch::Tensor query_output,
    torch::Tensor key_cache, torch::Tensor value_cache,
    std::int64_t cache_start);
void cutlass_w4a4_flow_product_quant_on_load_gated_residual_out_cuda(
    torch::Tensor product, torch::Tensor product_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor output);
void cutlass_w4a4_flow_gate_up_product_only_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor product, std::int64_t logical_k);
void cutlass_w4a4_quantvla_flow_gate_up_smooth_r1_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor smooth, torch::Tensor rotation,
    torch::Tensor inverse_permutation, torch::Tensor output,
    bool permute_output, std::int64_t variant);
void cutlass_w4a4_quantvla_flow_gate_up_r1_r2_a4_cooperative_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor smooth, torch::Tensor rotation_1,
    torch::Tensor inverse_permutation, torch::Tensor rotation_2,
    torch::Tensor r1_workspace, torch::Tensor block_max,
    torch::Tensor packed, torch::Tensor scale);
void cutlass_w4a4_flow_gate_up_quantize_cooperative_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor product, torch::Tensor packed_output,
    torch::Tensor output_scale, std::int64_t logical_k);
void cutlass_w4a4_flow_mlp_cooperative_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor gate_up_weight, torch::Tensor gate_up_weight_scale,
    torch::Tensor down_weight, torch::Tensor down_weight_scale,
    torch::Tensor gate, torch::Tensor residual,
    torch::Tensor product, torch::Tensor packed_product,
    torch::Tensor product_scale, torch::Tensor output);
void cutlass_w4a4_flow_mlp_cooperative_variant_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor gate_up_weight, torch::Tensor gate_up_weight_scale,
    torch::Tensor down_weight, torch::Tensor down_weight_scale,
    torch::Tensor gate, torch::Tensor residual,
    torch::Tensor product, torch::Tensor packed_product,
    torch::Tensor product_scale, torch::Tensor output,
    std::int64_t variant);
void cutlass_w4a4_flow_mlp_producer_consumer_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor gate_up_weight, torch::Tensor gate_up_weight_scale,
    torch::Tensor down_weight, torch::Tensor down_weight_scale,
    torch::Tensor gate, torch::Tensor residual,
    torch::Tensor product, torch::Tensor packed_product,
    torch::Tensor product_scale, torch::Tensor stage_counters,
    torch::Tensor output);
#if 0   
void cutlass_congruous_w4a4_scaled_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k);
#endif
void cutlass_w4a8_signed_scaled_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k);
void cutlass_w4a8_prefix_quant_on_load_gated_residual_out_cuda(
    torch::Tensor product, torch::Tensor product_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor output);
void cutlass_w4a8_signed_gate_up_product_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor product, torch::Tensor row_max,
    std::int64_t logical_k);
void cutlass_w4a8_signed_gate_up_product_only_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor product, std::int64_t logical_k);
void cutlass_w4a8_signed_gate_up_product_only_variant_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor product, std::int64_t logical_k, std::int64_t variant);
#if 0   
void cutlass_congruous_w4a8_signed_scaled_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k);
#endif
void cutlass_w4a8_signed_scaled_variant_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k, std::int64_t variant);
void cutlass_w4a8_signed_scaled_residual_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor residual, torch::Tensor output, std::int64_t logical_k);
void cutlass_w4a8_signed_scaled_residual_variant_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor residual, torch::Tensor output, std::int64_t logical_k,
    std::int64_t variant);
void cutlass_w4a8_signed_scaled_gated_residual_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual,
    torch::Tensor output, std::int64_t logical_k);
void cutlass_w4a8_signed_scaled_gated_residual_variant_out_cuda(
    torch::Tensor qinput, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual,
    torch::Tensor output, std::int64_t logical_k, std::int64_t variant);
void cutlass_w4a16_scaled_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k);
void canonical_w4a16_pc_scaled_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k);
void canonical_w4a16_pc_qdq_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k);
void fragment_w4a16_scaled_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_n, std::int64_t logical_k);
void cutlass_w4a4_scaled_residual_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor residual, torch::Tensor output, std::int64_t logical_k);
void cutlass_w4a2_scaled_residual_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor residual, torch::Tensor output, std::int64_t logical_k);
void cutlass_w4a4_scaled_residual_variant_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor residual, torch::Tensor output, std::int64_t logical_k,
    std::int64_t variant);
void cutlass_w4a4_scaled_gated_residual_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual,
    torch::Tensor output, std::int64_t logical_k);
void cutlass_w4a2_scaled_gated_residual_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual,
    torch::Tensor output, std::int64_t logical_k);
void cutlass_w4a4_scaled_gated_residual_variant_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor gate, torch::Tensor residual,
    torch::Tensor output, std::int64_t logical_k, std::int64_t variant);
torch::Tensor dequantize_int32_cuda(torch::Tensor accumulator,
                                    torch::Tensor input_scale,
                                    torch::Tensor weight_scale,
                                    c10::ScalarType output_dtype);
void gemm_forward_cuda(torch::Tensor input, torch::Tensor packed_weight,
                       torch::Tensor weight_scale, torch::Tensor input_scale,
                       torch::Tensor scaled_weight_zero,
                       torch::Tensor input_sum, torch::Tensor output);
torch::Tensor marlin_w4a16_oracle_cuda(torch::Tensor input,
                                       torch::Tensor packed_weight,
                                       torch::Tensor packed_scale,
                                       torch::Tensor workspace,
                                       std::int64_t thread_k,
                                       std::int64_t thread_n,
                                       std::int64_t max_parallel);
void marlin_w4a16_oracle_out_cuda(torch::Tensor input,
                                  torch::Tensor packed_weight,
                                  torch::Tensor packed_scale,
                                  torch::Tensor workspace,
                                  torch::Tensor output,
                                  std::int64_t thread_k,
                                  std::int64_t thread_n,
                                  std::int64_t max_parallel);
void marlin_w4bf16_out_cuda(torch::Tensor input,
                            torch::Tensor packed_weight,
                            torch::Tensor packed_scale,
                            torch::Tensor workspace,
                            torch::Tensor output,
                            std::int64_t thread_k,
                            std::int64_t thread_n,
                            std::int64_t max_parallel);
void marlin_canonical_w4bf16_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor packed_scale, torch::Tensor workspace,
    torch::Tensor output, std::int64_t thread_k,
    std::int64_t thread_n, std::int64_t max_parallel,
    std::int64_t sms);
void marlin_canonical_w4bf16_qdq_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor packed_scale, torch::Tensor workspace,
    torch::Tensor output, std::int64_t thread_k,
    std::int64_t thread_n, std::int64_t max_parallel,
    std::int64_t sms);
void marlin_canonical_w4bf16_gate_up_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor packed_scale, torch::Tensor workspace,
    torch::Tensor scratch, torch::Tensor output);
void marlin_canonical_w4bf16_residual_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor packed_scale, torch::Tensor workspace,
    torch::Tensor residual, torch::Tensor output,
    std::int64_t thread_k, std::int64_t thread_n,
    std::int64_t max_parallel);
void marlin_canonical_w4bf16_gated_residual_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor packed_scale, torch::Tensor workspace,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor output,
    std::int64_t thread_k, std::int64_t thread_n,
    std::int64_t max_parallel);
void marlin_w4a8_tile_int32_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight, torch::Tensor output);
void marlin_w4a8_scaled_out_cuda(
    torch::Tensor input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output);
void marlin_w4a8_scaled_variant_out_cuda(
    torch::Tensor input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t variant);
void marlin_w4a4_tile_int32_out_cuda(
    torch::Tensor packed_input, torch::Tensor packed_weight,
    torch::Tensor output);
void marlin_w4a4_scaled_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k);
void marlin_w4a4_scaled_variant_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k, std::int64_t variant);
void mma_native_w4a4_m16_int32_out_cuda(
    torch::Tensor packed_input, torch::Tensor packed_weight,
    torch::Tensor output, std::int64_t logical_k);
void mma_native_w4a8_m16_int32_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor output, std::int64_t logical_k);
void mma_native_w4bf16_m16_float_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor output, std::int64_t logical_k);
void mma_native_w4a4_scaled_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k);
void mma_native_w4a8_scaled_out_cuda(
    torch::Tensor input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k);
void mma_native_w4a8_scaled_variant_out_cuda(
    torch::Tensor input, torch::Tensor input_scale,
    torch::Tensor packed_weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t logical_k, std::int64_t variant);
void cutlass_w8a8_signed_scaled_oracle_out_cuda(
    torch::Tensor input, torch::Tensor input_scale,
    torch::Tensor weight, torch::Tensor weight_scale,
    torch::Tensor output, std::int64_t variant);
void canonical_w4bf16_compact_scaled_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k);
void canonical_w4bf16_qdq_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k, std::int64_t accumulator_groups);
void canonical_w4bf16_compact_narrow_variant_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k, std::int64_t variant);
void canonical_w4bf16_compact_small_m_variant_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k, std::int64_t variant);
void canonical_w4bf16_qdq_small_m_variant_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_k, std::int64_t variant);
void canonical_w4bf16_compact_splitk_scaled_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor workspace,
    torch::Tensor output, std::int64_t logical_k,
    std::int64_t split_count);
void rmsnorm_quantize_pack_int4_out_cuda(
    torch::Tensor input, torch::Tensor weight, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor scale, torch::Tensor packed,
    std::int64_t threads);
void rmsnorm_quantize_pack_sparse_int2_out_cuda(
    torch::Tensor input, torch::Tensor weight, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor packed_input,
    torch::Tensor input_scale, torch::Tensor reordered_metadata);
void rmsnorm_given_inverse_quantize_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor inverse_rms,
    torch::Tensor scale, torch::Tensor output, std::int64_t bits);
void rmsnorm_given_inverse_bf16_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor inverse_rms,
    torch::Tensor output);
void rmsnorm_quantize_int8_qserve_out_cuda(
    torch::Tensor input, torch::Tensor weight, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor float_scale,
    torch::Tensor qinput, torch::Tensor half_scale, torch::Tensor scaled_sum);
void rmsnorm_quantize_int8_signed_out_cuda(
    torch::Tensor input, torch::Tensor weight, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor scale, torch::Tensor qinput,
    std::int64_t threads);
void rmsnorm_quantize_int8_signed_register_out_cuda(
    torch::Tensor input, torch::Tensor weight, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor scale, torch::Tensor qinput);
void rmsnorm_quantize_dual_int4_register_out_cuda(
    torch::Tensor input, torch::Tensor weight, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor scale,
    torch::Tensor low_plane, torch::Tensor high_plane);
void rmsnorm_quantize_dual_int4_out_cuda(
    torch::Tensor input, torch::Tensor weight, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor scale,
    torch::Tensor low_plane, torch::Tensor high_plane,
    std::int64_t threads);
void rmsnorm_bf16_out_cuda(
    torch::Tensor input, torch::Tensor weight, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor output);
void rmsnorm_smooth_bf16_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor smooth,
    double epsilon, torch::Tensor inverse_rms, torch::Tensor output);
void adarms_quantize_pack_int4_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor scale, torch::Tensor packed,
    std::int64_t threads);
void adarms_quantize_pack_int4_flow_prefetch_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor scale, torch::Tensor packed,
    torch::Tensor gate_up_weight);
void adarms_given_inverse_quantize_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, torch::Tensor inverse_rms,
    torch::Tensor scale, torch::Tensor output, std::int64_t bits);
void adarms_given_inverse_bf16_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, torch::Tensor inverse_rms,
    torch::Tensor output);
void adarms_quantize_int8_qserve_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor float_scale,
    torch::Tensor qinput, torch::Tensor half_scale, torch::Tensor scaled_sum);
void adarms_quantize_int8_signed_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor scale, torch::Tensor qinput,
    std::int64_t threads);
void adarms_bf16_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor output);
void adarms_bf16_variant_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor output,
    std::int64_t threads);
void adarms_smooth_bf16_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, torch::Tensor smooth, double epsilon,
    torch::Tensor inverse_rms, torch::Tensor output);
void adarms_smooth_rotate32_bf16_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, torch::Tensor smooth,
    torch::Tensor rotation, double epsilon, torch::Tensor inverse_rms,
    torch::Tensor output);
void adarms_smooth_rotate32_permute_bf16_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, torch::Tensor smooth,
    torch::Tensor rotation, torch::Tensor inverse_permutation,
    double epsilon, torch::Tensor inverse_rms, torch::Tensor output);
void adarms_smooth_r1_permute_r2_quantize_int4_k1024_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, torch::Tensor smooth,
    torch::Tensor rotation_1, torch::Tensor inverse_permutation,
    torch::Tensor rotation_2, double epsilon, torch::Tensor inverse_rms,
    torch::Tensor packed, torch::Tensor scale, std::int64_t threads,
    std::int64_t r1_groups, bool warp_private_tiles);
void adarms_smooth_rotate32_permute_bf16_variant_out_cuda(
    torch::Tensor input, torch::Tensor modulation_scale,
    torch::Tensor modulation_shift, torch::Tensor smooth,
    torch::Tensor rotation, torch::Tensor inverse_permutation,
    double epsilon, torch::Tensor inverse_rms, torch::Tensor output,
    std::int64_t blocks_per_cta, std::int64_t threads);
void rms_inverse_out_cuda(
    torch::Tensor input, double epsilon, torch::Tensor inverse_rms);
void rms_mean_out_cuda(torch::Tensor input, torch::Tensor mean);
void rope_bf16_exact_out_cuda(
    torch::Tensor input, torch::Tensor cosine, torch::Tensor sine,
    torch::Tensor output);
void dual_rope_bf16_exact_out_cuda(
    torch::Tensor query, torch::Tensor key,
    torch::Tensor cosine, torch::Tensor sine,
    torch::Tensor query_output, torch::Tensor key_output);
void rope_static_cache_update_bf16_exact_out_cuda(
    torch::Tensor query, torch::Tensor key, torch::Tensor value,
    torch::Tensor cosine, torch::Tensor sine, torch::Tensor query_output,
    torch::Tensor key_cache, torch::Tensor value_cache, std::int64_t start);
void rope_static_cache_kv_update_bf16_exact_out_cuda(
    torch::Tensor key, torch::Tensor value, torch::Tensor cosine,
    torch::Tensor sine, torch::Tensor key_cache, torch::Tensor value_cache,
    std::int64_t start);
void euler_update_fp32_out_cuda(
    torch::Tensor state, torch::Tensor velocity, torch::Tensor dt,
    torch::Tensor output);
void action_projection_euler_bf16_fp32_out_cuda(
    torch::Tensor hidden, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor state, torch::Tensor dt, torch::Tensor output);
void attention_scale_mask_bf16_fp32_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output);
void attention_scale_mask_softmax_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output);
void attention_scale_mask_softmax_block_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output);
void attention_scale_mask_softmax_exact_block_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output, std::int64_t threads);
void attention_scale_mask_softmax_exact_flow_vec2_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output, bool compact_mask, std::int64_t threads,
    bool skip_masked);
void attention_scale_mask_softmax_exact_flow_tiled626_pack_value_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor value, torch::Tensor compact_probabilities,
    torch::Tensor compact_value, std::int64_t threads,
    bool skip_static_masked_scores);
void attention_scale_mask_softmax_exact_flow_tiled626_pack_suffix_value_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor value, torch::Tensor compact_probabilities,
    torch::Tensor compact_value);
void flow_value_compact_tiled626_prefix_bf16_out_cuda(
    torch::Tensor value, torch::Tensor compact_value);
void attention_scale_mask_softmax_exact_compact_emulated978_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output);
void attention_scale_mask_softmax_exact_compact554_to_dense978_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output);
void attention_scale_mask_softmax_exact_compact_aligned562_emulated978_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output);
void attention_scale_mask_softmax_exact_compact_tiled626_emulated978_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output);
void attention_scale_mask_softmax_exact_compact_padded576_emulated978_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output);
void attention_scale_mask_softmax_av_exact_flow_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor value, torch::Tensor probabilities, torch::Tensor output);
void attention_scale_mask_softmax_av_exact_flow_query_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor value, torch::Tensor probabilities, torch::Tensor output);
void attention_scale_mask_softmax_av_exact_flow_grouped_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor value, torch::Tensor probabilities, torch::Tensor output);
void attention_scale_mask_softmax_av_exact_flow_cooperative_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor value, torch::Tensor probabilities, torch::Tensor output);
void attention_scale_mask_softmax_exact_prefix_vec2_bf16_out_cuda(
    torch::Tensor scores, torch::Tensor mask, double scaling,
    torch::Tensor output, std::int64_t threads);
void siglip_qkv_transpose_bf16_out_cuda(
    torch::Tensor query, torch::Tensor key, torch::Tensor value,
    torch::Tensor query_output, torch::Tensor key_output,
    torch::Tensor value_output);
void bf16_residual_out_cuda(
    torch::Tensor projected, torch::Tensor residual, torch::Tensor output);
void bf16_gated_residual_out_cuda(
    torch::Tensor projected, torch::Tensor residual, torch::Tensor gate,
    torch::Tensor output);
void softmax_fp32_to_bf16_out_cuda(
    torch::Tensor input, torch::Tensor output);
void libero_images_u8_hwc_to_f32_chw_out_cuda(
    torch::Tensor input, torch::Tensor normalization_lut, torch::Tensor output);
void libero_raw_images_pillow_exact_to_f32_chw_out_cuda(
    torch::Tensor input, torch::Tensor normalization_lut,
    torch::Tensor output);
void libero_raw_images_pillow_exact_separable_to_f32_chw_out_cuda(
    torch::Tensor input, torch::Tensor normalization_lut,
    torch::Tensor horizontal, torch::Tensor output);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("l2_persisting_capabilities",
             &l2_persisting_capabilities_cuda);
  module.def("set_l2_persisting_limit",
             &set_l2_persisting_limit_cuda);
  module.def("set_current_stream_l2_access_policy",
             &set_current_stream_l2_access_policy_cuda);
  module.def("clear_current_stream_l2_access_policy",
             &clear_current_stream_l2_access_policy_cuda);
  module.def("reset_l2_persisting_cache",
             &reset_l2_persisting_cache_cuda);
  module.def("prefetch_l2_cache_lines",
             &prefetch_l2_cache_lines_cuda);
  module.def(
      "unpack_int4_signed_out", &unpack_int4_signed_out_cuda);
  module.def("libero_images_u8_hwc_to_f32_chw_out",
             &libero_images_u8_hwc_to_f32_chw_out_cuda);
  module.def(
      "libero_raw_images_pillow_exact_to_f32_chw_out",
      &libero_raw_images_pillow_exact_to_f32_chw_out_cuda);
  module.def(
      "libero_raw_images_pillow_exact_separable_to_f32_chw_out",
      &libero_raw_images_pillow_exact_separable_to_f32_chw_out_cuda);
  module.def(
      "siglip_grouped_qkv_bf16_out", &siglip_grouped_qkv_bf16_out_cuda);
  module.def(
      "siglip_dual_linear_bf16_out", &siglip_dual_linear_bf16_out_cuda);
  pybind11::class_<dyq::RecurrentCUDAGraph>(module, "RecurrentCUDAGraph")
      .def(pybind11::init<>())
      .def("capture_begin_shared", &dyq::RecurrentCUDAGraph::capture_begin_shared,
           pybind11::arg("pool_first"), pybind11::arg("pool_second"))
      .def("capture_end", &dyq::RecurrentCUDAGraph::capture_end)
      .def("replay", &dyq::RecurrentCUDAGraph::replay)
      .def("replay_n", &dyq::RecurrentCUDAGraph::replay_n,
           pybind11::arg("count"))
      .def("reset", &dyq::RecurrentCUDAGraph::reset);
  module.def("pack_int4", &pack_int4_cuda);
  module.def("unpack_int4", &unpack_int4_cuda);
  module.def("quantize_activation", &quantize_activation_cuda);
  module.def("quantize_int8_qserve_out", &quantize_int8_qserve_out_cuda);
  module.def("quantize_int8_signed_out", &quantize_int8_signed_out_cuda);
  module.def(
      "quantize_int8_dual_int4_out",
      &quantize_int8_dual_int4_out_cuda);
  module.def(
      "quantize_pow2_int8_dual_int4_out",
      &quantize_pow2_int8_dual_int4_out_cuda);
  module.def(
      "cutlass_w4a8_dual_int4_scaled_out",
      &cutlass_w4a8_dual_int4_scaled_out_cuda,
      pybind11::arg("low_plane"), pybind11::arg("high_plane"),
      pybind11::arg("input_scale"), pybind11::arg("packed_weight"),
      pybind11::arg("weight_scale"), pybind11::arg("output"),
      pybind11::arg("logical_k"),
      pybind11::arg("mainloop_only") = false,
      pybind11::arg("disable_scales") = false,
      pybind11::arg("pipeline_stages") = 4);
  module.def(
      "cutlass_w4a8_dual_int4_scaled_residual_out",
      &cutlass_w4a8_dual_int4_scaled_residual_out_cuda,
      pybind11::arg("low_plane"), pybind11::arg("high_plane"),
      pybind11::arg("input_scale"), pybind11::arg("packed_weight"),
      pybind11::arg("weight_scale"), pybind11::arg("residual"),
      pybind11::arg("output"), pybind11::arg("logical_k"),
      pybind11::arg("pipeline_stages") = 3,
      pybind11::arg("warp_m32") = false);
  module.def(
      "cutlass_w4a8_dual_int4_splitk_residual_out",
      &cutlass_w4a8_dual_int4_splitk_residual_out_cuda,
      pybind11::arg("low_plane"), pybind11::arg("high_plane"),
      pybind11::arg("input_scale"), pybind11::arg("packed_weight"),
      pybind11::arg("weight_scale"), pybind11::arg("residual"),
      pybind11::arg("workspace"), pybind11::arg("output"),
      pybind11::arg("logical_k"), pybind11::arg("splits") = 2,
      pybind11::arg("pipeline_stages") = 3);
  module.def(
      "cutlass_w4a8_dual_int4_gate_up_product_out",
      &cutlass_w4a8_dual_int4_gate_up_product_out_cuda,
      pybind11::arg("low_plane"), pybind11::arg("high_plane"),
      pybind11::arg("input_scale"), pybind11::arg("packed_weight"),
      pybind11::arg("weight_scale"), pybind11::arg("product"),
      pybind11::arg("tile_max"), pybind11::arg("logical_k") = 2048,
      pybind11::arg("pipeline_stages") = 3,
      pybind11::arg("approximate_gelu") = false);
  module.def("quantize_signed_warp_out", &quantize_signed_warp_out_cuda);
  module.def(
      "quantize_pow2_signed_warp_out", &quantize_pow2_signed_warp_out_cuda,
      pybind11::arg("input"), pybind11::arg("output"),
      pybind11::arg("scale"), pybind11::arg("bits"),
      pybind11::arg("threads"));
  module.def(
      "smooth_divide_bf16_out", &smooth_divide_bf16_out_cuda,
      pybind11::arg("input"), pybind11::arg("smooth"),
      pybind11::arg("output"));
  module.def(
      "permute_bf16_i32_out", &permute_bf16_i32_out_cuda,
      pybind11::arg("input"), pybind11::arg("permutation"),
      pybind11::arg("output"));
  module.def(
      "rotate64_bf16_out", &rotate64_bf16_out_cuda,
      pybind11::arg("input"), pybind11::arg("rotation"),
      pybind11::arg("output"));
  module.def(
      "smooth_rotate64_bf16_out", &smooth_rotate64_bf16_out_cuda,
      pybind11::arg("input"), pybind11::arg("smooth"),
      pybind11::arg("rotation"), pybind11::arg("output"));
  module.def(
      "structured_spreading_rotation64_bf16_out",
      &structured_spreading_rotation64_bf16_out_cuda,
      pybind11::arg("input"), pybind11::arg("spreading_base"),
      pybind11::arg("sequence"), pybind11::arg("output"));
  module.def(
      "permute_structured_spreading32_quantize_pow2_dual_int4_out",
      &permute_structured_spreading32_quantize_pow2_dual_int4_out_cuda,
      pybind11::arg("input"), pybind11::arg("permutation"),
      pybind11::arg("spreading_base"), pybind11::arg("sequence"),
      pybind11::arg("low_plane"), pybind11::arg("high_plane"),
      pybind11::arg("scale"));
  module.def(
      "permute_rotate32_bf16_out", &permute_rotate32_bf16_out_cuda,
      pybind11::arg("input"), pybind11::arg("permutation"),
      pybind11::arg("rotation"), pybind11::arg("output"));
  module.def(
      "permute_rotate32_quantize_pow2_int4_out",
      &permute_rotate32_quantize_pow2_int4_out_cuda,
      pybind11::arg("input"), pybind11::arg("permutation"),
      pybind11::arg("rotation"), pybind11::arg("packed"),
      pybind11::arg("scale"));
  module.def(
      "permute_rotate32_quantize_sparse_int2_out",
      &permute_rotate32_quantize_sparse_int2_out_cuda,
      pybind11::arg("input"), pybind11::arg("permutation"),
      pybind11::arg("rotation"), pybind11::arg("packed"),
      pybind11::arg("scale"), pybind11::arg("metadata"));
  module.def(
      "rotate32_quantize_pow2_int4_out",
      &rotate32_quantize_pow2_int4_out_cuda,
      pybind11::arg("input"), pybind11::arg("rotation"),
      pybind11::arg("packed"), pybind11::arg("scale"));
  module.def(
      "rotate32_quantize_pow2_int4_project_out",
      &rotate32_quantize_pow2_int4_project_out_cuda,
      pybind11::arg("input"), pybind11::arg("rotation"),
      pybind11::arg("packed"), pybind11::arg("scale"),
      pybind11::arg("projection"), pybind11::arg("residual_output"));
  module.def(
      "rotate32_quantize_pow2_int4_register_out",
      &rotate32_quantize_pow2_int4_register_out_cuda,
      pybind11::arg("input"), pybind11::arg("rotation"),
      pybind11::arg("packed"), pybind11::arg("scale"));
  module.def(
      "permute_rotate32_quantize_pow2_int8_out",
      &permute_rotate32_quantize_pow2_int8_out_cuda,
      pybind11::arg("input"), pybind11::arg("permutation"),
      pybind11::arg("rotation"), pybind11::arg("qinput"),
      pybind11::arg("scale"));
  module.def(
      "permute_rotate32_quantize_pow2_dual_int4_out",
      &permute_rotate32_quantize_pow2_dual_int4_out_cuda,
      pybind11::arg("input"), pybind11::arg("permutation"),
      pybind11::arg("rotation"), pybind11::arg("low_plane"),
      pybind11::arg("high_plane"), pybind11::arg("scale"));
  module.def(
      "permute_rotate32_quantize_pow2_dual_int4_variant_out",
      &permute_rotate32_quantize_pow2_dual_int4_variant_out_cuda,
      pybind11::arg("input"), pybind11::arg("permutation"),
      pybind11::arg("rotation"), pybind11::arg("low_plane"),
      pybind11::arg("high_plane"), pybind11::arg("scale"),
      pybind11::arg("threads"));
  module.def(
      "permute_rotate32_quantize_pow2_dual_int4_tiled_out",
      &permute_rotate32_quantize_pow2_dual_int4_tiled_out_cuda,
      pybind11::arg("input"), pybind11::arg("permutation"),
      pybind11::arg("rotation"), pybind11::arg("workspace"),
      pybind11::arg("tile_maxima"), pybind11::arg("low_plane"),
      pybind11::arg("high_plane"), pybind11::arg("scale"),
      pybind11::arg("splits"), pybind11::arg("threads"));
  module.def(
      "gate_up_product_smooth_r1_permute_r2_quantize_pow2_int4_out",
      &gate_up_product_smooth_r1_permute_r2_quantize_pow2_int4_out_cuda,
      pybind11::arg("gate_up"), pybind11::arg("smooth"),
      pybind11::arg("rotation1"), pybind11::arg("inverse_permutation"),
      pybind11::arg("rotation2"), pybind11::arg("workspace"),
      pybind11::arg("packed"), pybind11::arg("scale"));
  module.def(
      "rotate32_bf16_out", &rotate32_bf16_out_cuda,
      pybind11::arg("input"), pybind11::arg("rotation"),
      pybind11::arg("output"));
  module.def(
      "gate_up_product_smooth_rotate32_bf16_out",
      &gate_up_product_smooth_rotate32_bf16_out_cuda,
      pybind11::arg("gate_up"), pybind11::arg("smooth"),
      pybind11::arg("rotation"), pybind11::arg("output"));
  module.def(
      "rmsnorm_smooth_rotate32_bf16_out",
      &rmsnorm_smooth_rotate32_bf16_out_cuda,
      pybind11::arg("input"), pybind11::arg("weight"),
      pybind11::arg("smooth"), pybind11::arg("rotation"),
      pybind11::arg("epsilon"), pybind11::arg("inverse_rms"),
      pybind11::arg("output"));
  module.def(
      "gate_up_product_smooth_rotate32_permute_bf16_out",
      &gate_up_product_smooth_rotate32_permute_bf16_out_cuda,
      pybind11::arg("gate_up"), pybind11::arg("smooth"),
      pybind11::arg("rotation"), pybind11::arg("inverse_permutation"),
      pybind11::arg("output"));
  module.def("gate_up_quantize_out", &gate_up_quantize_out_cuda,
             pybind11::arg("gate_up"), pybind11::arg("output"),
             pybind11::arg("scale"), pybind11::arg("bits"),
             pybind11::arg("interleaved") = false,
             pybind11::arg("threads") = 0);
  module.def(
      "gate_up_quantize_dual_int4_out",
      &gate_up_quantize_dual_int4_out_cuda,
      pybind11::arg("gate_up"), pybind11::arg("low_plane"),
      pybind11::arg("high_plane"), pybind11::arg("scale"),
      pybind11::arg("interleaved") = true,
      pybind11::arg("threads") = 1024);
  module.def(
      "gate_up_quantize_pow2_dual_int4_out",
      &gate_up_quantize_pow2_dual_int4_out_cuda,
      pybind11::arg("gate_up"), pybind11::arg("low_plane"),
      pybind11::arg("high_plane"), pybind11::arg("scale"),
      pybind11::arg("threads") = 512);
  module.def(
      "gate_up_quantize_dual_int4_register_out",
      &gate_up_quantize_dual_int4_register_out_cuda,
      pybind11::arg("gate_up"), pybind11::arg("low_plane"),
      pybind11::arg("high_plane"), pybind11::arg("scale"),
      pybind11::arg("threads") = 1024,
      pybind11::arg("approximate_gelu") = false,
      pybind11::arg("hybrid_exact_gelu") = false,
      pybind11::arg("immediate_hybrid_exact_gelu") = false);
  module.def(
      "gelu_tanh_bf16_exact_approx_out",
      &gelu_tanh_bf16_exact_approx_out_cuda);
  module.def(
      "gate_up_quantize_pow2_dual_int4_register_out",
      &gate_up_quantize_pow2_dual_int4_register_out_cuda,
      pybind11::arg("gate_up"), pybind11::arg("low_plane"),
      pybind11::arg("high_plane"), pybind11::arg("scale"),
      pybind11::arg("threads") = 512);
  module.def(
      "gate_up_product_tile_max_quantize_dual_int4_out",
      &gate_up_product_tile_max_quantize_dual_int4_out_cuda,
      pybind11::arg("product"), pybind11::arg("tile_max"),
      pybind11::arg("low_plane"), pybind11::arg("high_plane"),
      pybind11::arg("scale"));
  module.def(
      "gate_up_product_tile_max_quantize_dual_int4_register_out",
      &gate_up_product_tile_max_quantize_dual_int4_register_out_cuda,
      pybind11::arg("product"), pybind11::arg("tile_max"),
      pybind11::arg("low_plane"), pybind11::arg("high_plane"),
      pybind11::arg("scale"), pybind11::arg("threads") = 1024);
  module.def(
      "gate_up_product_tile_max_quantize_dual_int4_reciprocal_register_out",
      &gate_up_product_tile_max_quantize_dual_int4_reciprocal_register_out_cuda,
      pybind11::arg("product"), pybind11::arg("tile_max"),
      pybind11::arg("low_plane"), pybind11::arg("high_plane"),
      pybind11::arg("scale"), pybind11::arg("threads") = 512);
  module.def(
      "gate_up_quantize_lut_out", &gate_up_quantize_lut_out_cuda,
      pybind11::arg("gate_up"), pybind11::arg("output"),
      pybind11::arg("scale"), pybind11::arg("bits"),
      pybind11::arg("interleaved") = false,
      pybind11::arg("threads") = 0);
  module.def(
      "gate_up_quantize_approx_out", &gate_up_quantize_approx_out_cuda,
      pybind11::arg("gate_up"), pybind11::arg("output"),
      pybind11::arg("scale"), pybind11::arg("bits") = 4,
      pybind11::arg("interleaved") = true,
      pybind11::arg("threads") = 1024);
  module.def("gate_up_quantize_interleaved_a8_unroll_out",
             &gate_up_quantize_interleaved_a8_unroll_out_cuda,
             pybind11::arg("gate_up"), pybind11::arg("output"),
             pybind11::arg("scale"), pybind11::arg("threads") = 512,
             pybind11::arg("unroll") = 1);
  module.def(
      "gate_up_transposed_quantize_int8_out",
      &gate_up_transposed_quantize_int8_out_cuda,
      pybind11::arg("transposed_gate_up"), pybind11::arg("product"),
      pybind11::arg("tile_max"), pybind11::arg("output"),
      pybind11::arg("scale"), pybind11::arg("tile_channels") = 32);
  module.def("gate_up_quantize_interleaved_a4_ilp4_out",
             &gate_up_quantize_interleaved_a4_ilp4_out_cuda);
  module.def(
      "gate_up_quantize_interleaved_a4_flow_ilp_out",
      &gate_up_quantize_interleaved_a4_flow_ilp_out_cuda,
      pybind11::arg("gate_up"), pybind11::arg("output"),
      pybind11::arg("scale"), pybind11::arg("threads") = 1024,
      pybind11::arg("unroll") = 4);
  module.def(
      "gate_up_quantize_interleaved_a4_flow_register_prefetch_out",
      &gate_up_quantize_interleaved_a4_flow_register_prefetch_out_cuda,
      pybind11::arg("gate_up"), pybind11::arg("output"),
      pybind11::arg("scale"), pybind11::arg("down_weight"));
  module.def(
      "gate_up_quantize_interleaved_a4_tiled_out",
      &gate_up_quantize_interleaved_a4_tiled_out_cuda);
  module.def("gate_up_product_bf16_out", &gate_up_product_bf16_out_cuda,
             pybind11::arg("gate_up"), pybind11::arg("output"),
             pybind11::arg("interleaved") = false);
  module.def(
      "gate_up_product_separate_bf16_out",
      &gate_up_product_separate_bf16_out_cuda,
      pybind11::arg("gate"), pybind11::arg("up"), pybind11::arg("output"));
  module.def(
      "gate_up_product_smooth_bf16_out",
      &gate_up_product_smooth_bf16_out_cuda,
      pybind11::arg("gate_up"), pybind11::arg("smooth"),
      pybind11::arg("output"), pybind11::arg("interleaved") = false);
  module.def("gelu_tanh_bf16_inplace_out",
             &gelu_tanh_bf16_inplace_out_cuda,
             pybind11::arg("input"), pybind11::arg("output"),
             pybind11::arg("variant") = 2);
  module.def("gate_up_product_given_max_quantize_out",
             &gate_up_product_given_max_quantize_out_cuda);
  module.def(
      "siglip_residual_layernorm_bf16_out",
      &siglip_residual_layernorm_bf16_out_cuda,
      pybind11::arg("input"), pybind11::arg("residual"),
      pybind11::arg("weight"), pybind11::arg("bias"),
      pybind11::arg("epsilon"), pybind11::arg("residual_output"),
      pybind11::arg("normalized_output"));
  module.def(
      "siglip_residual_layernorm_bf16_fast_merge_out",
      &siglip_residual_layernorm_bf16_fast_merge_out_cuda,
      pybind11::arg("input"), pybind11::arg("residual"),
      pybind11::arg("weight"), pybind11::arg("bias"),
      pybind11::arg("epsilon"), pybind11::arg("residual_output"),
      pybind11::arg("normalized_output"));
  module.def("concat_repeat_kv_bf16_out", &concat_repeat_kv_bf16_out_cuda,
             pybind11::arg("prefix"), pybind11::arg("suffix"),
             pybind11::arg("output"), pybind11::arg("groups"));
  module.def("dual_suffix_cache_update_bf16_out",
             &dual_suffix_cache_update_bf16_out_cuda,
             pybind11::arg("key_cache"), pybind11::arg("value_cache"),
             pybind11::arg("key_suffix"), pybind11::arg("value_suffix"),
             pybind11::arg("start"));
  module.def("cutlass_flow_qk_bf16_variant_out",
             &cutlass_flow_qk_bf16_variant_out_cuda);
  module.def("cutlass_flow_o_bf16_variant_out",
             &cutlass_flow_o_bf16_variant_out_cuda);
  module.def("cutlass_flow_down_bf16_variant_out",
             &cutlass_flow_down_bf16_variant_out_cuda);
  module.def(
      "cutlass_flow_o_bf16_gated_residual_out",
      &cutlass_flow_o_bf16_gated_residual_out_cuda);
  module.def("cutlass_flow_kv_bf16_variant_out",
             &cutlass_flow_kv_bf16_variant_out_cuda);
  module.def("cutlass_flow_q_bf16_variant_out",
             &cutlass_flow_q_bf16_variant_out_cuda);
  module.def(
      "cutlass_flow_projection_bf16_splitk_variant_out",
      &cutlass_flow_projection_bf16_splitk_variant_out_cuda);
  module.def(
      "cutlass_flow_qk_softmax_exact_cooperative_bf16_out",
      &cutlass_flow_qk_softmax_exact_cooperative_bf16_out_cuda);
  module.def(
      "flow_attention_splitkv_cooperative_bf16_out",
      &flow_attention_splitkv_cooperative_bf16_out_cuda);
  module.def("quantize_pack_int4", &quantize_pack_int4_cuda);
  module.def("quantize_pack_int4_out", &quantize_pack_int4_out_cuda);
  module.def("pack_int2", &pack_int2_cuda);
  module.def("unpack_int2", &unpack_int2_cuda);
  module.def("expand_int2_to_int4_out", &expand_int2_to_int4_out_cuda);
  module.def("quantize_pack_int2", &quantize_pack_int2_cuda);
  module.def("quantize_pack_int2_out", &quantize_pack_int2_out_cuda);
  module.def("w4a_int_linear", &w4a_int_linear_cuda);
  module.def("w4a16_linear", &w4a16_linear_cuda);
  module.def("cutlass_w4a4_gemm", &cutlass_w4a4_gemm_cuda);
  module.def(
      "cutlass_w4a4_splitk_gated_residual_out",
      &cutlass_w4a4_splitk_gated_residual_out_cuda);
  module.def(
      "cutlass_w4a4_splitk_fused_gated_residual_out",
      &cutlass_w4a4_splitk_fused_gated_residual_out_cuda);
  module.def(
      "cutlass_w4a4_splitk_fused_gated_residual_variant_out",
      &cutlass_w4a4_splitk_fused_gated_residual_variant_out_cuda);
  module.def(
      "cutlass_w4a4_splitk_gated_residual_next_adarms_variant_out",
      &cutlass_w4a4_splitk_gated_residual_next_adarms_variant_out_cuda,
      pybind11::arg("packed_input"), pybind11::arg("input_scale"),
      pybind11::arg("packed_weight"), pybind11::arg("weight_scale"),
      pybind11::arg("gate"), pybind11::arg("residual"),
      pybind11::arg("workspace"), pybind11::arg("next_modulation_scale"),
      pybind11::arg("next_modulation_shift"), pybind11::arg("output"),
      pybind11::arg("next_normalized"), pybind11::arg("epsilon"),
      pybind11::arg("logical_k"), pybind11::arg("split_count"),
      pybind11::arg("kernel_variant"),
      pybind11::arg("adarms_threads") = 256);
  module.def(
      "cutlass_w4a4_blockscale_gated_residual_out",
      &cutlass_w4a4_blockscale_gated_residual_out_cuda);
  module.def(
      "cutlass_w4a4_blockscale_scaled_out",
      &cutlass_w4a4_blockscale_scaled_out_cuda);
  module.def("cutlass_w4a4_scaled", &cutlass_w4a4_scaled_cuda);
  module.def("cutlass_w4a4_scaled_out", &cutlass_w4a4_scaled_out_cuda);
  module.def(
      "cutlass_w4a2_scaled_out", &cutlass_w4a2_scaled_out_cuda);
  module.def(
      "quantize_pack_sparse_int2", &quantize_pack_sparse_int2_cuda);
  module.def(
      "quantize_pack_sparse_int2_out", &quantize_pack_sparse_int2_out_cuda);
  module.def(
      "quantize_pack_sparse_int2_m16_out",
      &quantize_pack_sparse_int2_m16_out_cuda);
  module.def(
      "unpack_sparse_int2", &unpack_sparse_int2_cuda);
  module.def(
      "unpack_sparse_int2_m16", &unpack_sparse_int2_m16_cuda);
  module.def(
      "cutlass_sparse_w4a2_scaled_out",
      &cutlass_sparse_w4a2_scaled_out_cuda);
  module.def(
      "cutlass_sparse_w4a2_scaled_variant_out",
      &cutlass_sparse_w4a2_scaled_variant_out_cuda);
  module.def(
      "warp_w4a2_m16_scaled_out", &warp_w4a2_m16_scaled_out_cuda);
  module.def("cutlass_w4a4_scaled_variant_out",
             &cutlass_w4a4_scaled_variant_out_cuda);
  module.def(
      "cutlass_w4a4_flow_adarms_scaled_out",
      &cutlass_w4a4_flow_adarms_scaled_out_cuda);
  module.def(
      "cutlass_w4a4_flow_adarms_cta_local_scaled_out",
      &cutlass_w4a4_flow_adarms_cta_local_scaled_out_cuda);
  module.def(
      "cutlass_w4a4_flow_attention_o_quant_gated_residual_out",
      &cutlass_w4a4_flow_attention_o_quant_gated_residual_out_cuda);
  module.def(
      "cutlass_w4a4_flow_qkv_rope_cache_out",
      &cutlass_w4a4_flow_qkv_rope_cache_out_cuda);
  module.def(
      "cutlass_w4a4_flow_product_quant_on_load_gated_residual_out",
      &cutlass_w4a4_flow_product_quant_on_load_gated_residual_out_cuda);
  module.def(
      "cutlass_w4a4_flow_gate_up_product_only_out",
      &cutlass_w4a4_flow_gate_up_product_only_out_cuda);
  module.def(
      "cutlass_w4a4_quantvla_flow_gate_up_smooth_r1_out",
      &cutlass_w4a4_quantvla_flow_gate_up_smooth_r1_out_cuda);
  module.def(
      "cutlass_w4a4_quantvla_flow_gate_up_r1_r2_a4_cooperative_out",
      &cutlass_w4a4_quantvla_flow_gate_up_r1_r2_a4_cooperative_out_cuda);
  module.def(
      "cutlass_w4a4_flow_gate_up_quantize_cooperative_out",
      &cutlass_w4a4_flow_gate_up_quantize_cooperative_out_cuda);
  module.def(
      "cutlass_w4a4_flow_mlp_cooperative_out",
      &cutlass_w4a4_flow_mlp_cooperative_out_cuda);
  module.def(
      "cutlass_w4a4_flow_mlp_cooperative_variant_out",
      &cutlass_w4a4_flow_mlp_cooperative_variant_out_cuda);
  module.def(
      "cutlass_w4a4_flow_mlp_producer_consumer_out",
      &cutlass_w4a4_flow_mlp_producer_consumer_out_cuda);
#if 0   
  module.def("cutlass_congruous_w4a4_scaled_out",
             &cutlass_congruous_w4a4_scaled_out_cuda);
#endif
  module.def("cutlass_w4a8_signed_scaled_out", &cutlass_w4a8_signed_scaled_out_cuda);
  module.def(
      "cutlass_w4a8_prefix_quant_on_load_gated_residual_out",
      &cutlass_w4a8_prefix_quant_on_load_gated_residual_out_cuda);
  module.def("cutlass_w4a8_signed_gate_up_product_out",
             &cutlass_w4a8_signed_gate_up_product_out_cuda);
  module.def("cutlass_w4a8_signed_gate_up_product_only_out",
             &cutlass_w4a8_signed_gate_up_product_only_out_cuda);
  module.def("cutlass_w4a8_signed_gate_up_product_only_variant_out",
             &cutlass_w4a8_signed_gate_up_product_only_variant_out_cuda);
#if 0   
  module.def("cutlass_congruous_w4a8_signed_scaled_out",
             &cutlass_congruous_w4a8_signed_scaled_out_cuda);
#endif
  module.def("cutlass_w4a8_signed_scaled_variant_out", &cutlass_w4a8_signed_scaled_variant_out_cuda);
  module.def("cutlass_w4a8_signed_scaled_residual_out", &cutlass_w4a8_signed_scaled_residual_out_cuda);
  module.def("cutlass_w4a8_signed_scaled_residual_variant_out",
             &cutlass_w4a8_signed_scaled_residual_variant_out_cuda);
  module.def("cutlass_w4a8_signed_scaled_gated_residual_out", &cutlass_w4a8_signed_scaled_gated_residual_out_cuda);
  module.def("cutlass_w4a8_signed_scaled_gated_residual_variant_out",
             &cutlass_w4a8_signed_scaled_gated_residual_variant_out_cuda);
  module.def("cutlass_w4a16_scaled_out", &cutlass_w4a16_scaled_out_cuda);
  module.def("canonical_w4a16_pc_scaled_out",
             &canonical_w4a16_pc_scaled_out_cuda);
  module.def("canonical_w4a16_pc_qdq_out",
             &canonical_w4a16_pc_qdq_out_cuda);
  module.def("fragment_w4a16_scaled_out", &fragment_w4a16_scaled_out_cuda);
  module.def("cutlass_w4a4_scaled_residual_out", &cutlass_w4a4_scaled_residual_out_cuda);
  module.def(
      "cutlass_w4a2_scaled_residual_out",
      &cutlass_w4a2_scaled_residual_out_cuda);
  module.def("cutlass_w4a4_scaled_residual_variant_out",
             &cutlass_w4a4_scaled_residual_variant_out_cuda);
  module.def("cutlass_w4a4_scaled_gated_residual_out", &cutlass_w4a4_scaled_gated_residual_out_cuda);
  module.def(
      "cutlass_w4a2_scaled_gated_residual_out",
      &cutlass_w4a2_scaled_gated_residual_out_cuda);
  module.def("cutlass_w4a4_scaled_gated_residual_variant_out",
             &cutlass_w4a4_scaled_gated_residual_variant_out_cuda);
  module.def("dequantize_int32", &dequantize_int32_cuda);
  module.def("qserve_w4a8_oracle", &gemm_forward_cuda);
  module.def("marlin_w4a16_oracle", &marlin_w4a16_oracle_cuda,
             pybind11::arg("input"), pybind11::arg("packed_weight"),
             pybind11::arg("packed_scale"), pybind11::arg("workspace"),
             pybind11::arg("thread_k") = -1, pybind11::arg("thread_n") = -1,
             pybind11::arg("max_parallel") = 16);
  module.def("marlin_w4a16_oracle_out", &marlin_w4a16_oracle_out_cuda,
             pybind11::arg("input"), pybind11::arg("packed_weight"),
             pybind11::arg("packed_scale"), pybind11::arg("workspace"),
             pybind11::arg("output"), pybind11::arg("thread_k") = -1,
             pybind11::arg("thread_n") = -1, pybind11::arg("max_parallel") = 16);
  module.def("marlin_w4bf16_out", &marlin_w4bf16_out_cuda,
             pybind11::arg("input"), pybind11::arg("packed_weight"),
             pybind11::arg("packed_scale"), pybind11::arg("workspace"),
             pybind11::arg("output"), pybind11::arg("thread_k") = -1,
             pybind11::arg("thread_n") = -1,
             pybind11::arg("max_parallel") = 16);
  module.def("marlin_canonical_w4bf16_out",
             &marlin_canonical_w4bf16_out_cuda,
             pybind11::arg("input"), pybind11::arg("packed_weight"),
             pybind11::arg("packed_scale"), pybind11::arg("workspace"),
             pybind11::arg("output"), pybind11::arg("thread_k") = -1,
             pybind11::arg("thread_n") = -1,
             pybind11::arg("max_parallel") = 16,
             pybind11::arg("sms") = -1);
  module.def("marlin_canonical_w4bf16_qdq_out",
             &marlin_canonical_w4bf16_qdq_out_cuda,
             pybind11::arg("input"), pybind11::arg("packed_weight"),
             pybind11::arg("packed_scale"), pybind11::arg("workspace"),
             pybind11::arg("output"), pybind11::arg("thread_k") = -1,
             pybind11::arg("thread_n") = -1,
             pybind11::arg("max_parallel") = 16,
             pybind11::arg("sms") = -1);
  module.def("marlin_canonical_w4bf16_gate_up_out",
             &marlin_canonical_w4bf16_gate_up_out_cuda,
             pybind11::arg("input"), pybind11::arg("packed_weight"),
             pybind11::arg("packed_scale"), pybind11::arg("workspace"),
             pybind11::arg("scratch"), pybind11::arg("output"));
  module.def("marlin_canonical_w4bf16_residual_out",
             &marlin_canonical_w4bf16_residual_out_cuda,
             pybind11::arg("input"), pybind11::arg("packed_weight"),
             pybind11::arg("packed_scale"), pybind11::arg("workspace"),
             pybind11::arg("residual"), pybind11::arg("output"),
             pybind11::arg("thread_k") = -1,
             pybind11::arg("thread_n") = -1,
             pybind11::arg("max_parallel") = 16);
  module.def("marlin_canonical_w4bf16_gated_residual_out",
             &marlin_canonical_w4bf16_gated_residual_out_cuda,
             pybind11::arg("input"), pybind11::arg("packed_weight"),
             pybind11::arg("packed_scale"), pybind11::arg("workspace"),
             pybind11::arg("gate"), pybind11::arg("residual"),
             pybind11::arg("output"), pybind11::arg("thread_k") = -1,
             pybind11::arg("thread_n") = -1,
             pybind11::arg("max_parallel") = 16);
  module.def("marlin_w4a8_tile_int32_out", &marlin_w4a8_tile_int32_out_cuda);
  module.def("marlin_w4a8_scaled_out", &marlin_w4a8_scaled_out_cuda);
  module.def("marlin_w4a8_scaled_variant_out",
             &marlin_w4a8_scaled_variant_out_cuda,
             pybind11::arg("input"), pybind11::arg("input_scale"),
             pybind11::arg("packed_weight"), pybind11::arg("weight_scale"),
             pybind11::arg("output"), pybind11::arg("variant"));
  module.def("marlin_w4a4_tile_int32_out", &marlin_w4a4_tile_int32_out_cuda);
  module.def("marlin_w4a4_scaled_out", &marlin_w4a4_scaled_out_cuda,
             pybind11::arg("packed_input"), pybind11::arg("input_scale"),
             pybind11::arg("packed_weight"), pybind11::arg("weight_scale"),
             pybind11::arg("output"), pybind11::arg("logical_k"));
  module.def("marlin_w4a4_scaled_variant_out",
             &marlin_w4a4_scaled_variant_out_cuda,
             pybind11::arg("packed_input"), pybind11::arg("input_scale"),
             pybind11::arg("packed_weight"), pybind11::arg("weight_scale"),
             pybind11::arg("output"), pybind11::arg("logical_k"),
             pybind11::arg("variant"));
  module.def("mma_native_w4a4_m16_int32_out",
             &mma_native_w4a4_m16_int32_out_cuda,
             pybind11::arg("packed_input"), pybind11::arg("packed_weight"),
             pybind11::arg("output"), pybind11::arg("logical_k"));
  module.def("mma_native_w4a8_m16_int32_out",
             &mma_native_w4a8_m16_int32_out_cuda,
             pybind11::arg("input"), pybind11::arg("packed_weight"),
             pybind11::arg("output"), pybind11::arg("logical_k"));
  module.def("mma_native_w4bf16_m16_float_out",
             &mma_native_w4bf16_m16_float_out_cuda,
             pybind11::arg("input"), pybind11::arg("packed_weight"),
             pybind11::arg("output"), pybind11::arg("logical_k"));
  module.def("mma_native_w4a4_scaled_out",
             &mma_native_w4a4_scaled_out_cuda,
             pybind11::arg("packed_input"), pybind11::arg("input_scale"),
             pybind11::arg("packed_weight"), pybind11::arg("weight_scale"),
             pybind11::arg("output"), pybind11::arg("logical_k"));
  module.def("mma_native_w4a8_scaled_out",
             &mma_native_w4a8_scaled_out_cuda,
             pybind11::arg("input"), pybind11::arg("input_scale"),
             pybind11::arg("packed_weight"), pybind11::arg("weight_scale"),
             pybind11::arg("output"), pybind11::arg("logical_k"));
  module.def("mma_native_w4a8_scaled_variant_out",
             &mma_native_w4a8_scaled_variant_out_cuda,
             pybind11::arg("input"), pybind11::arg("input_scale"),
             pybind11::arg("packed_weight"), pybind11::arg("weight_scale"),
             pybind11::arg("output"), pybind11::arg("logical_k"),
             pybind11::arg("variant"));
  module.def(
      "cutlass_w8a8_signed_scaled_oracle_out",
      &cutlass_w8a8_signed_scaled_oracle_out_cuda,
      pybind11::arg("input"), pybind11::arg("input_scale"),
      pybind11::arg("weight"), pybind11::arg("weight_scale"),
      pybind11::arg("output"), pybind11::arg("variant") = 0);
  module.def("canonical_w4bf16_compact_scaled_out",
             &canonical_w4bf16_compact_scaled_out_cuda,
             pybind11::arg("input"), pybind11::arg("packed_weight"),
             pybind11::arg("weight_scale"), pybind11::arg("output"),
             pybind11::arg("logical_k"));
  module.def("canonical_w4bf16_qdq_out",
             &canonical_w4bf16_qdq_out_cuda,
             pybind11::arg("input"), pybind11::arg("packed_weight"),
             pybind11::arg("weight_scale"), pybind11::arg("output"),
             pybind11::arg("logical_k"),
             pybind11::arg("accumulator_groups") = 1);
  module.def("canonical_w4bf16_compact_narrow_variant_out",
             &canonical_w4bf16_compact_narrow_variant_out_cuda,
             pybind11::arg("input"), pybind11::arg("packed_weight"),
             pybind11::arg("weight_scale"), pybind11::arg("output"),
             pybind11::arg("logical_k"), pybind11::arg("variant"));
  module.def("canonical_w4bf16_compact_small_m_variant_out",
             &canonical_w4bf16_compact_small_m_variant_out_cuda,
             pybind11::arg("input"), pybind11::arg("packed_weight"),
             pybind11::arg("weight_scale"), pybind11::arg("output"),
             pybind11::arg("logical_k"), pybind11::arg("variant"));
  module.def("canonical_w4bf16_qdq_small_m_variant_out",
             &canonical_w4bf16_qdq_small_m_variant_out_cuda,
             pybind11::arg("input"), pybind11::arg("packed_weight"),
             pybind11::arg("weight_scale"), pybind11::arg("output"),
             pybind11::arg("logical_k"), pybind11::arg("variant"));
  module.def("canonical_w4bf16_compact_splitk_scaled_out",
             &canonical_w4bf16_compact_splitk_scaled_out_cuda,
             pybind11::arg("input"), pybind11::arg("packed_weight"),
             pybind11::arg("weight_scale"), pybind11::arg("workspace"),
             pybind11::arg("output"), pybind11::arg("logical_k"),
             pybind11::arg("split_count"));
  module.def("rmsnorm_quantize_pack_int4_out", &rmsnorm_quantize_pack_int4_out_cuda,
             pybind11::arg("input"), pybind11::arg("weight"),
             pybind11::arg("epsilon"), pybind11::arg("inverse_rms"),
             pybind11::arg("scale"), pybind11::arg("packed"),
             pybind11::arg("threads") = 256);
  module.def(
      "rmsnorm_quantize_pack_sparse_int2_out",
      &rmsnorm_quantize_pack_sparse_int2_out_cuda,
      pybind11::arg("input"), pybind11::arg("weight"),
      pybind11::arg("epsilon"), pybind11::arg("inverse_rms"),
      pybind11::arg("packed"), pybind11::arg("scale"),
      pybind11::arg("metadata"));
  module.def("rms_inverse_out", &rms_inverse_out_cuda);
  module.def("rms_mean_out", &rms_mean_out_cuda);
  module.def("rope_bf16_exact_out", &rope_bf16_exact_out_cuda);
  module.def("dual_rope_bf16_exact_out", &dual_rope_bf16_exact_out_cuda,
             pybind11::arg("query"), pybind11::arg("key"),
             pybind11::arg("cosine"), pybind11::arg("sine"),
             pybind11::arg("query_output"), pybind11::arg("key_output"));
  module.def("rope_static_cache_update_bf16_exact_out",
             &rope_static_cache_update_bf16_exact_out_cuda,
             pybind11::arg("query"), pybind11::arg("key"),
             pybind11::arg("value"), pybind11::arg("cosine"),
             pybind11::arg("sine"), pybind11::arg("query_output"),
             pybind11::arg("key_cache"), pybind11::arg("value_cache"),
             pybind11::arg("start"));
  module.def("rope_static_cache_kv_update_bf16_exact_out",
             &rope_static_cache_kv_update_bf16_exact_out_cuda,
             pybind11::arg("key"), pybind11::arg("value"),
             pybind11::arg("cosine"), pybind11::arg("sine"),
             pybind11::arg("key_cache"), pybind11::arg("value_cache"),
             pybind11::arg("start"));
  module.def("euler_update_fp32_out", &euler_update_fp32_out_cuda,
             pybind11::arg("state"), pybind11::arg("velocity"),
             pybind11::arg("dt"), pybind11::arg("output"));
  module.def(
      "action_projection_euler_bf16_fp32_out",
      &action_projection_euler_bf16_fp32_out_cuda,
      pybind11::arg("hidden"), pybind11::arg("weight"),
      pybind11::arg("bias"), pybind11::arg("state"),
      pybind11::arg("dt"), pybind11::arg("output"));
  module.def("gpu_keepalive_cycles", &gpu_keepalive_cycles_cuda,
             pybind11::arg("device_anchor"), pybind11::arg("cycles"));
  module.def(
      "gpu_keepalive_until_stopped", &gpu_keepalive_until_stopped_cuda,
      pybind11::arg("stop_flag"), pybind11::arg("max_cycles"));
  module.def(
      "make_mapped_keepalive_flag", &make_mapped_keepalive_flag_cuda,
      pybind11::arg("device_anchor"));
  module.def(
      "gpu_keepalive_until_host_stopped",
      &gpu_keepalive_until_host_stopped_cuda,
      pybind11::arg("device_anchor"), pybind11::arg("host_stop_flag"),
      pybind11::arg("max_cycles"));
  module.def("attention_scale_mask_bf16_fp32_out",
             &attention_scale_mask_bf16_fp32_out_cuda);
  module.def("attention_scale_mask_softmax_bf16_out",
             &attention_scale_mask_softmax_bf16_out_cuda);
  module.def("attention_scale_mask_softmax_block_bf16_out",
             &attention_scale_mask_softmax_block_bf16_out_cuda);
  module.def("attention_scale_mask_softmax_exact_block_bf16_out",
             &attention_scale_mask_softmax_exact_block_bf16_out_cuda,
             pybind11::arg("scores"), pybind11::arg("mask"),
             pybind11::arg("scaling"), pybind11::arg("output"),
             pybind11::arg("threads") = 256);
  module.def("attention_scale_mask_softmax_exact_flow_vec2_bf16_out",
             &attention_scale_mask_softmax_exact_flow_vec2_bf16_out_cuda,
             pybind11::arg("scores"), pybind11::arg("mask"),
             pybind11::arg("scaling"), pybind11::arg("output"),
             pybind11::arg("compact_mask") = false,
             pybind11::arg("threads") = 512,
             pybind11::arg("skip_masked") = false);
  module.def(
      "attention_scale_mask_softmax_exact_flow_tiled626_pack_value_bf16_out",
      &attention_scale_mask_softmax_exact_flow_tiled626_pack_value_bf16_out_cuda,
      pybind11::arg("scores"), pybind11::arg("mask"),
      pybind11::arg("scaling"), pybind11::arg("value"),
      pybind11::arg("compact_probabilities"),
      pybind11::arg("compact_value"), pybind11::arg("threads") = 512,
      pybind11::arg("skip_static_masked_scores") = false);
  module.def(
      "attention_scale_mask_softmax_exact_flow_tiled626_pack_suffix_value_bf16_out",
      &attention_scale_mask_softmax_exact_flow_tiled626_pack_suffix_value_bf16_out_cuda,
      pybind11::arg("scores"), pybind11::arg("mask"),
      pybind11::arg("scaling"), pybind11::arg("value"),
      pybind11::arg("compact_probabilities"),
      pybind11::arg("compact_value"));
  module.def(
      "flow_value_compact_tiled626_prefix_bf16_out",
      &flow_value_compact_tiled626_prefix_bf16_out_cuda,
      pybind11::arg("value"), pybind11::arg("compact_value"));
  module.def(
      "attention_scale_mask_softmax_exact_compact_emulated978_bf16_out",
      &attention_scale_mask_softmax_exact_compact_emulated978_bf16_out_cuda,
      pybind11::arg("scores"), pybind11::arg("mask"),
      pybind11::arg("scaling"), pybind11::arg("output"));
  module.def(
      "attention_scale_mask_softmax_exact_compact554_to_dense978_bf16_out",
      &attention_scale_mask_softmax_exact_compact554_to_dense978_bf16_out_cuda,
      pybind11::arg("scores"), pybind11::arg("mask"),
      pybind11::arg("scaling"), pybind11::arg("output"));
  module.def(
      "attention_scale_mask_softmax_exact_compact_aligned562_emulated978_bf16_out",
      &attention_scale_mask_softmax_exact_compact_aligned562_emulated978_bf16_out_cuda,
      pybind11::arg("scores"), pybind11::arg("mask"),
      pybind11::arg("scaling"), pybind11::arg("output"));
  module.def(
      "attention_scale_mask_softmax_exact_compact_tiled626_emulated978_bf16_out",
      &attention_scale_mask_softmax_exact_compact_tiled626_emulated978_bf16_out_cuda,
      pybind11::arg("scores"), pybind11::arg("mask"),
      pybind11::arg("scaling"), pybind11::arg("output"));
  module.def(
      "attention_scale_mask_softmax_exact_compact_padded576_emulated978_bf16_out",
      &attention_scale_mask_softmax_exact_compact_padded576_emulated978_bf16_out_cuda,
      pybind11::arg("scores"), pybind11::arg("mask"),
      pybind11::arg("scaling"), pybind11::arg("output"));
  module.def("attention_scale_mask_softmax_av_exact_flow_bf16_out",
             &attention_scale_mask_softmax_av_exact_flow_bf16_out_cuda,
             pybind11::arg("scores"), pybind11::arg("mask"),
             pybind11::arg("scaling"), pybind11::arg("value"),
             pybind11::arg("probabilities"), pybind11::arg("output"));
  module.def(
      "attention_scale_mask_softmax_av_exact_flow_query_bf16_out",
      &attention_scale_mask_softmax_av_exact_flow_query_bf16_out_cuda,
      pybind11::arg("scores"), pybind11::arg("mask"),
      pybind11::arg("scaling"), pybind11::arg("value"),
      pybind11::arg("probabilities"), pybind11::arg("output"));
  module.def(
      "attention_scale_mask_softmax_av_exact_flow_grouped_bf16_out",
      &attention_scale_mask_softmax_av_exact_flow_grouped_bf16_out_cuda,
      pybind11::arg("scores"), pybind11::arg("mask"),
      pybind11::arg("scaling"), pybind11::arg("value"),
      pybind11::arg("probabilities"), pybind11::arg("output"));
  module.def(
      "attention_scale_mask_softmax_av_exact_flow_cooperative_bf16_out",
      &attention_scale_mask_softmax_av_exact_flow_cooperative_bf16_out_cuda,
      pybind11::arg("scores"), pybind11::arg("mask"),
      pybind11::arg("scaling"), pybind11::arg("value"),
      pybind11::arg("probabilities"), pybind11::arg("output"));
  module.def("attention_scale_mask_softmax_exact_prefix_vec2_bf16_out",
             &attention_scale_mask_softmax_exact_prefix_vec2_bf16_out_cuda,
             pybind11::arg("scores"), pybind11::arg("mask"),
             pybind11::arg("scaling"), pybind11::arg("output"),
             pybind11::arg("threads") = 128);
  module.def("cutlass_flow_av_bf16_variant_out",
             &cutlass_flow_av_bf16_variant_out_cuda,
             pybind11::arg("probabilities"), pybind11::arg("value"),
             pybind11::arg("output"), pybind11::arg("variant"));
  module.def(
      "flow_av_skip_zero_tiles_bf16_out",
      &flow_av_skip_zero_tiles_bf16_out_cuda,
      pybind11::arg("probabilities"), pybind11::arg("value"),
      pybind11::arg("output"));
  module.def(
      "flow_av_skip_zero_mma_exact_bf16_out",
      &flow_av_skip_zero_mma_exact_bf16_out_cuda,
      pybind11::arg("probabilities"), pybind11::arg("value"),
      pybind11::arg("output"));
  module.def(
      "flow_av_skip_zero_mma_exact_variant_bf16_out",
      &flow_av_skip_zero_mma_exact_variant_bf16_out_cuda,
      pybind11::arg("probabilities"), pybind11::arg("value"),
      pybind11::arg("output"), pybind11::arg("variant"));
  module.def(
      "flow_av_segmented_active_exact_bf16_out",
      &flow_av_segmented_active_exact_bf16_out_cuda,
      pybind11::arg("probabilities"), pybind11::arg("value"),
      pybind11::arg("output"));
  module.def(
      "flow_av_gather_zero_tiles_bf16_out",
      &flow_av_gather_zero_tiles_bf16_out_cuda,
      pybind11::arg("probabilities"), pybind11::arg("value"),
      pybind11::arg("gather_indices"),
      pybind11::arg("compact_probabilities"), pybind11::arg("output"));
  module.def(
      "flow_av_compact_active_tiles_prepacked_bf16_out",
      &flow_av_compact_active_tiles_prepacked_bf16_out_cuda,
      pybind11::arg("compact_probabilities"),
      pybind11::arg("compact_value"), pybind11::arg("output"),
      pybind11::arg("variant") = 0);
  module.def(
      "flow_av_compact_active_tiles_bf16_out",
      &flow_av_compact_active_tiles_bf16_out_cuda,
      pybind11::arg("probabilities"), pybind11::arg("value"),
      pybind11::arg("compact_probabilities"),
      pybind11::arg("compact_value"), pybind11::arg("output"),
      pybind11::arg("variant") = 0);
  module.def(
      "flow_av_compact_tiled626_bf16_out",
      &flow_av_compact_tiled626_bf16_out_cuda,
      pybind11::arg("probabilities"), pybind11::arg("value"),
      pybind11::arg("compact_probabilities"),
      pybind11::arg("compact_value"), pybind11::arg("output"),
      pybind11::arg("variant") = 0);
  module.def("siglip_qkv_transpose_bf16_out",
             &siglip_qkv_transpose_bf16_out_cuda);
  module.def("bf16_residual_out", &bf16_residual_out_cuda);
  module.def("bf16_gated_residual_out", &bf16_gated_residual_out_cuda);
  module.def("softmax_fp32_to_bf16_out", &softmax_fp32_to_bf16_out_cuda);
  module.def("rmsnorm_given_inverse_quantize_out",
             &rmsnorm_given_inverse_quantize_out_cuda);
  module.def("rmsnorm_given_inverse_bf16_out",
             &rmsnorm_given_inverse_bf16_out_cuda);
  module.def("rmsnorm_quantize_int8_qserve_out", &rmsnorm_quantize_int8_qserve_out_cuda);
  module.def("rmsnorm_quantize_int8_signed_out", &rmsnorm_quantize_int8_signed_out_cuda,
             pybind11::arg("input"), pybind11::arg("weight"),
             pybind11::arg("epsilon"), pybind11::arg("inverse_rms"),
             pybind11::arg("scale"), pybind11::arg("qinput"),
             pybind11::arg("threads") = 256);
  module.def(
      "rmsnorm_quantize_int8_signed_register_out",
      &rmsnorm_quantize_int8_signed_register_out_cuda,
      pybind11::arg("input"), pybind11::arg("weight"),
      pybind11::arg("epsilon"), pybind11::arg("inverse_rms"),
      pybind11::arg("scale"), pybind11::arg("qinput"));
  module.def(
      "rmsnorm_quantize_dual_int4_register_out",
      &rmsnorm_quantize_dual_int4_register_out_cuda,
      pybind11::arg("input"), pybind11::arg("weight"),
      pybind11::arg("epsilon"), pybind11::arg("inverse_rms"),
      pybind11::arg("scale"), pybind11::arg("low_plane"),
      pybind11::arg("high_plane"));
  module.def("rmsnorm_quantize_dual_int4_out",
             &rmsnorm_quantize_dual_int4_out_cuda,
             pybind11::arg("input"), pybind11::arg("weight"),
             pybind11::arg("epsilon"), pybind11::arg("inverse_rms"),
             pybind11::arg("scale"), pybind11::arg("low_plane"),
             pybind11::arg("high_plane"), pybind11::arg("threads") = 256);
  module.def("rmsnorm_bf16_out", &rmsnorm_bf16_out_cuda);
  module.def(
      "rmsnorm_smooth_bf16_out", &rmsnorm_smooth_bf16_out_cuda);
  module.def("adarms_quantize_pack_int4_out", &adarms_quantize_pack_int4_out_cuda,
             pybind11::arg("input"), pybind11::arg("modulation_scale"),
             pybind11::arg("modulation_shift"), pybind11::arg("epsilon"),
             pybind11::arg("inverse_rms"), pybind11::arg("scale"),
             pybind11::arg("packed"), pybind11::arg("threads") = 256);
  module.def(
      "adarms_quantize_pack_int4_flow_prefetch_out",
      &adarms_quantize_pack_int4_flow_prefetch_out_cuda,
      pybind11::arg("input"), pybind11::arg("modulation_scale"),
      pybind11::arg("modulation_shift"), pybind11::arg("epsilon"),
      pybind11::arg("inverse_rms"), pybind11::arg("scale"),
      pybind11::arg("packed"), pybind11::arg("gate_up_weight"));
  module.def("adarms_given_inverse_quantize_out",
             &adarms_given_inverse_quantize_out_cuda);
  module.def("adarms_given_inverse_bf16_out",
             &adarms_given_inverse_bf16_out_cuda);
  module.def("adarms_quantize_int8_qserve_out", &adarms_quantize_int8_qserve_out_cuda);
  module.def("adarms_quantize_int8_signed_out", &adarms_quantize_int8_signed_out_cuda,
             pybind11::arg("input"), pybind11::arg("modulation_scale"),
             pybind11::arg("modulation_shift"), pybind11::arg("epsilon"),
             pybind11::arg("inverse_rms"), pybind11::arg("scale"),
             pybind11::arg("qinput"), pybind11::arg("threads") = 256);
  module.def("adarms_bf16_out", &adarms_bf16_out_cuda);
  module.def(
      "adarms_bf16_variant_out", &adarms_bf16_variant_out_cuda,
      pybind11::arg("input"), pybind11::arg("modulation_scale"),
      pybind11::arg("modulation_shift"), pybind11::arg("epsilon"),
      pybind11::arg("inverse_rms"), pybind11::arg("output"),
      pybind11::arg("threads"));
  module.def(
      "adarms_smooth_bf16_out", &adarms_smooth_bf16_out_cuda);
  module.def(
      "adarms_smooth_rotate32_bf16_out",
      &adarms_smooth_rotate32_bf16_out_cuda);
  module.def(
      "adarms_smooth_rotate32_permute_bf16_out",
      &adarms_smooth_rotate32_permute_bf16_out_cuda);
  module.def(
      "adarms_smooth_r1_permute_r2_quantize_int4_k1024_out",
      &adarms_smooth_r1_permute_r2_quantize_int4_k1024_out_cuda,
      pybind11::arg("input"), pybind11::arg("modulation_scale"),
      pybind11::arg("modulation_shift"), pybind11::arg("smooth"),
      pybind11::arg("rotation_1"), pybind11::arg("inverse_permutation"),
      pybind11::arg("rotation_2"), pybind11::arg("epsilon"),
      pybind11::arg("inverse_rms"), pybind11::arg("packed"),
      pybind11::arg("scale"), pybind11::arg("threads"),
      pybind11::arg("r1_groups") = 4,
      pybind11::arg("warp_private_tiles") = false);
  module.def(
      "adarms_smooth_rotate32_permute_bf16_variant_out",
      &adarms_smooth_rotate32_permute_bf16_variant_out_cuda,
      pybind11::arg("input"), pybind11::arg("modulation_scale"),
      pybind11::arg("modulation_shift"), pybind11::arg("smooth"),
      pybind11::arg("rotation"), pybind11::arg("inverse_permutation"),
      pybind11::arg("epsilon"), pybind11::arg("inverse_rms"),
      pybind11::arg("output"), pybind11::arg("blocks_per_cta"),
      pybind11::arg("threads"));
  module.def("graph_dispatcher_self_test", &dyq::graph_dispatcher_self_test_cuda);
  module.def("graph_dispatcher_sequence_test", &dyq::graph_dispatcher_sequence_test_cuda);
}
