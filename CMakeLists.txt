cmake_minimum_required(VERSION 3.24)
set(CMAKE_CUDA_ARCHITECTURES 86)
project(q4 LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
find_package(CUDAToolkit REQUIRED)
enable_testing()
add_executable(probe tests/probe.cu)
add_test(NAME probe COMMAND probe)
add_executable(qwen src/main.cu)
target_compile_options(qwen PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;-Xcompiler=/utf-8>)
add_executable(verify tests/verify.cpp)
add_test(NAME verify COMMAND verify)
add_executable(proposal_replay EXCLUDE_FROM_ALL tests/proposal_replay.cpp)
add_executable(draw_policy tests/draw_policy.cpp)
add_test(NAME draw_policy COMMAND draw_policy)
add_executable(selector_test tests/selector.cpp)
add_test(NAME selector_test COMMAND selector_test)
set_tests_properties(selector_test PROPERTIES SKIP_RETURN_CODE 77)
add_executable(host_budget tests/host_budget.cpp)
add_test(NAME host_budget COMMAND host_budget)
add_executable(host_stage EXCLUDE_FROM_ALL tests/host_stage.cu)
target_compile_options(host_stage PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(host_workers tests/host_workers.cpp)
add_test(NAME host_workers COMMAND host_workers)
add_executable(sparse tests/sparse.cu)
add_test(NAME sparse COMMAND sparse)
add_executable(roof tests/roof.cu)
target_link_libraries(roof PRIVATE CUDA::cublasLt)
add_executable(reader tests/reader.cpp)
add_test(NAME reader COMMAND reader)
add_executable(fast tests/fast.cu)
add_test(NAME fast COMMAND fast)
add_executable(blockcost EXCLUDE_FROM_ALL tests/block.cu)
add_executable(proposal EXCLUDE_FROM_ALL tests/proposal.cu)
target_link_libraries(proposal PRIVATE CUDA::cublas)
add_executable(mixer EXCLUDE_FROM_ALL tests/mixer.cu)
add_executable(experts EXCLUDE_FROM_ALL tests/experts.cu)
target_compile_options(experts PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(relocate EXCLUDE_FROM_ALL tests/relocate.cu)
add_executable(batches EXCLUDE_FROM_ALL tests/batches.cu)
add_executable(edge_attention EXCLUDE_FROM_ALL tests/edge_attention.cu)
target_compile_options(edge_attention PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(full_heads EXCLUDE_FROM_ALL tests/full_heads.cu)
target_compile_options(full_heads PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(attention EXCLUDE_FROM_ALL tests/attention.cu)
target_compile_options(mixer PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
target_compile_options(batches PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(kvfifo tests/kvfifo.cu)
add_test(NAME kvfifo COMMAND kvfifo)

add_executable(router tests/router.cu)
add_test(NAME router COMMAND router)
add_executable(sweep EXCLUDE_FROM_ALL tests/sweep.cu)
target_compile_options(sweep PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(panel EXCLUDE_FROM_ALL tests/panel.cu)
target_compile_options(panel PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(verify_matrix EXCLUDE_FROM_ALL tests/verify_matrix.cu)
target_compile_options(verify_matrix PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)


add_executable(spec150 EXCLUDE_FROM_ALL tests/spec150.cu)
target_link_libraries(spec150 PRIVATE CUDA::cublas)
target_compile_options(spec150 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;-Xcompiler=/utf-8>)
add_executable(hc_vectors EXCLUDE_FROM_ALL tests/hc_vectors.cu)
target_compile_options(hc_vectors PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(mix_rows EXCLUDE_FROM_ALL tests/mix_rows.cu)
target_compile_options(mix_rows PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(ple_rows EXCLUDE_FROM_ALL tests/ple_rows.cu)
target_compile_options(ple_rows PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(float_panel EXCLUDE_FROM_ALL tests/float_panel.cu)
target_compile_options(float_panel PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(q8_batch EXCLUDE_FROM_ALL tests/q8_batch.cu)
target_compile_options(q8_batch PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(draft_gqa EXCLUDE_FROM_ALL tests/draft_gqa.cu)
target_link_libraries(draft_gqa PRIVATE CUDA::cublas)
target_compile_options(draft_gqa PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(six EXCLUDE_FROM_ALL tests/six.cu)
target_compile_options(six PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(gate_tiles EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_options(gate_tiles PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(down_tiles EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(down_tiles PRIVATE Q4_DOWN_TILES)
target_compile_options(down_tiles PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(joint_panel EXCLUDE_FROM_ALL tests/joint_panel.cu)
target_compile_options(joint_panel PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(window_down EXCLUDE_FROM_ALL tests/window_down.cu)
target_compile_options(window_down PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(prompt_span EXCLUDE_FROM_ALL tests/prompt_zip.cu)
target_compile_definitions(prompt_span PRIVATE PROMPT_SPAN)
target_compile_options(prompt_span PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(fusion_window EXCLUDE_FROM_ALL tests/fusion_window.cu)
target_compile_options(fusion_window PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(joint_window EXCLUDE_FROM_ALL tests/route_window.cu)
target_compile_definitions(joint_window PRIVATE FOUR_CHUNKS JOINT_WINDOW)
target_compile_options(joint_window PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(super_window EXCLUDE_FROM_ALL tests/route_window.cu)
target_compile_definitions(super_window PRIVATE FOUR_CHUNKS)
target_compile_options(super_window PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(large_down EXCLUDE_FROM_ALL tests/window_down.cu)
target_compile_definitions(large_down PRIVATE FOUR_CHUNKS)
target_compile_options(large_down PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(warp_gate EXCLUDE_FROM_ALL tests/route_window.cu)
target_compile_definitions(warp_gate PRIVATE WARP_GATE)
target_compile_options(warp_gate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(route_window EXCLUDE_FROM_ALL tests/route_window.cu)
target_compile_options(route_window PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(route_down EXCLUDE_FROM_ALL tests/route_pairs.cu)
target_compile_definitions(route_down PRIVATE ROUTE_DOWN)
target_compile_options(route_down PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(route_pairs EXCLUDE_FROM_ALL tests/route_pairs.cu)
target_compile_options(route_pairs PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(input_q8 EXCLUDE_FROM_ALL tests/input_q8.cu)
target_compile_options(input_q8 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(narrow_input EXCLUDE_FROM_ALL tests/narrow_input.cu)
target_compile_options(narrow_input PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(prompt_down EXCLUDE_FROM_ALL tests/prompt_down.cu)
target_compile_options(prompt_down PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(residual_q8 EXCLUDE_FROM_ALL tests/prompt_zip.cu)
target_compile_definitions(residual_q8 PRIVATE RESIDUAL_Q8)
target_compile_options(residual_q8 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(history65 EXCLUDE_FROM_ALL tests/history65.cpp)

add_executable(delta_group EXCLUDE_FROM_ALL tests/delta_group.cu)
target_compile_options(delta_group PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(pair_words EXCLUDE_FROM_ALL tests/prompt_zip.cu)
target_compile_definitions(pair_words PRIVATE PAIR_WORDS)
target_compile_options(pair_words PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(shared_input EXCLUDE_FROM_ALL tests/prompt_zip.cu)
target_compile_definitions(shared_input PRIVATE SHARED_INPUT)
target_compile_options(shared_input PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(prompt_zip EXCLUDE_FROM_ALL tests/prompt_zip.cu)
target_compile_options(prompt_zip PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(prompt_shapes EXCLUDE_FROM_ALL tests/prompt_shapes.cu)
target_compile_options(prompt_shapes PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(static_q8 EXCLUDE_FROM_ALL tests/static_q8.cu)
target_compile_options(static_q8 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(single_tiles EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(single_tiles PRIVATE Q4_SINGLE_TILES)
target_compile_options(single_tiles PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(page_filter EXCLUDE_FROM_ALL tests/page_filter.cu)
target_compile_options(page_filter PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

foreach(branch IN ITEMS gate down)
    add_executable(shared_${branch} EXCLUDE_FROM_ALL tests/gate_tiles.cu)
    target_compile_definitions(shared_${branch} PRIVATE Q4_SHARED_BENCH)
    target_compile_options(shared_${branch} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endforeach()
target_compile_definitions(shared_down PRIVATE Q4_DOWN_TILES)

add_executable(affine_gate EXCLUDE_FROM_ALL tests/prompt_experts.cu)
target_compile_definitions(affine_gate PRIVATE ROUTED_TILES AFFINE_GATE)
target_compile_options(affine_gate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(routed_tiles EXCLUDE_FROM_ALL tests/prompt_experts.cu)
target_compile_definitions(routed_tiles PRIVATE ROUTED_TILES)
target_compile_options(routed_tiles PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(prompt_experts EXCLUDE_FROM_ALL tests/prompt_experts.cu)
target_compile_options(prompt_experts PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(row_down EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(row_down PRIVATE Q4_DOWN_TILES Q4_ROW_BENCH)
target_compile_options(row_down PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(row_tune EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(row_tune PRIVATE Q4_DOWN_TILES Q4_ROW_BENCH Q4_ROW_TUNE)
target_compile_options(row_tune PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(hc_groups EXCLUDE_FROM_ALL tests/hc_vectors.cu)
target_compile_definitions(hc_groups PRIVATE HC_GROUPS)
target_compile_options(hc_groups PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(row_gate EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(row_gate PRIVATE Q4_MORE_GATE)
target_compile_options(row_gate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(subset_head EXCLUDE_FROM_ALL tests/subset_head.cu)
target_compile_options(subset_head PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(lane_hc EXCLUDE_FROM_ALL tests/lane_hc.cu)
target_compile_options(lane_hc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(lane_panel EXCLUDE_FROM_ALL tests/lane_panel.cu)
target_compile_options(lane_panel PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(inject_tile EXCLUDE_FROM_ALL tests/lane_group.cu)
target_compile_definitions(inject_tile PRIVATE Q4_INJECT_TILE)
target_compile_options(inject_tile PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(lane_group EXCLUDE_FROM_ALL tests/lane_group.cu)
target_compile_options(lane_group PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(bias_gate EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(bias_gate PRIVATE Q4_BIAS_GATE)
target_compile_options(bias_gate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(draft_edges EXCLUDE_FROM_ALL tests/draft_edges.cu)
target_link_libraries(draft_edges PRIVATE CUDA::cublas)

add_executable(bias_single EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(bias_single PRIVATE Q4_SINGLE_TILES Q4_BIAS_SINGLE)
target_compile_options(bias_single PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(draft_mma EXCLUDE_FROM_ALL tests/draft_mma.cu)
target_link_libraries(draft_mma PRIVATE CUDA::cublas)
target_compile_options(draft_mma PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(draft_table EXCLUDE_FROM_ALL tests/draft_table.cu)
target_link_libraries(draft_table PRIVATE CUDA::cublas)
target_compile_options(draft_table PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(draft_compare EXCLUDE_FROM_ALL tests/draft_compare.cu)
target_link_libraries(draft_compare PRIVATE CUDA::cublas)
target_compile_options(draft_compare PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(prompt_lane EXCLUDE_FROM_ALL tests/prompt_lane.cu)
target_compile_options(prompt_lane PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(signed_head EXCLUDE_FROM_ALL tests/signed_head.cu)
target_compile_options(signed_head PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(six_down EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(six_down PRIVATE Q4_DOWN_TILES Q4_ROW_BENCH Q4_SIX_TUNE)
target_compile_options(six_down PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(wide_six EXCLUDE_FROM_ALL tests/signed_head.cu)
target_compile_definitions(wide_six PRIVATE Q4_WIDE_SIX)
target_compile_options(wide_six PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(relax_six EXCLUDE_FROM_ALL tests/signed_head.cu)
target_compile_definitions(relax_six PRIVATE Q4_WIDE_SIX Q4_SIX_RELAXED)
target_compile_options(relax_six PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(packed_prompt EXCLUDE_FROM_ALL tests/packed_prompt.cu)
target_compile_options(packed_prompt PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(planar_gate EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(planar_gate PRIVATE Q4_PLANAR)
target_compile_options(planar_gate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(finish_down EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(finish_down PRIVATE Q4_DOWN_TILES Q4_ROW_BENCH Q4_FINISH)
target_compile_options(finish_down PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(draft_window EXCLUDE_FROM_ALL tests/draft_window.cu)
target_link_libraries(draft_window PRIVATE CUDA::cublas)
target_compile_options(draft_window PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(reduce_gate EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(reduce_gate PRIVATE Q4_REDUCE_GATE)
target_compile_options(reduce_gate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(finish_panel EXCLUDE_FROM_ALL tests/joint_panel.cu)
target_compile_definitions(finish_panel PRIVATE Q4_PANEL_FINISH)
target_compile_options(finish_panel PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(token_ranks EXCLUDE_FROM_ALL tests/token_ranks.cpp)

add_executable(short_gate EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(short_gate PRIVATE Q4_SHORT_GATE)
target_compile_options(short_gate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(vector_gate EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(vector_gate PRIVATE Q4_WIDE_GATE Q4_INPUT_GATE Q4_FORCE_INPUT)
target_compile_options(vector_gate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(input_gate EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(input_gate PRIVATE Q4_WIDE_GATE Q4_INPUT_GATE)
target_compile_options(input_gate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
add_executable(lane_scale EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(lane_scale PRIVATE Q4_WIDE_GATE Q4_LANE_SCALE)
target_compile_options(lane_scale PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(paired_gate EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(paired_gate PRIVATE Q4_WIDE_GATE Q4_PAIRED_GATE)
target_compile_options(paired_gate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(perm_gate EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(perm_gate PRIVATE Q4_WIDE_GATE Q4_PERM_GATE)
target_compile_options(perm_gate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(wide_gate EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(wide_gate PRIVATE Q4_WIDE_GATE)
target_compile_options(wide_gate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(triples EXCLUDE_FROM_ALL tests/triples.cu)
target_compile_options(triples PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(tile_head EXCLUDE_FROM_ALL tests/signed_head.cu)
target_compile_definitions(tile_head PRIVATE Q4_TILE_HEAD)
target_compile_options(tile_head PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(fast_head EXCLUDE_FROM_ALL tests/signed_head.cu)
target_compile_definitions(fast_head PRIVATE Q4_TILE_HEAD Q4_MORE_HEAD)
target_compile_options(fast_head PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(split_output EXCLUDE_FROM_ALL tests/split_output.cu)
target_compile_options(split_output PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(row_panel EXCLUDE_FROM_ALL tests/joint_panel.cu)
target_compile_definitions(row_panel PRIVATE Q4_ROW_PANEL)
target_compile_options(row_panel PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(index_panel EXCLUDE_FROM_ALL tests/index_panel.cu)
target_compile_options(index_panel PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(lean_down EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(lean_down PRIVATE Q4_DOWN_TILES Q4_ROW_BENCH Q4_PANEL_DOWN Q4_LEAN_DOWN)
target_compile_options(lean_down PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(packed_down EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(packed_down PRIVATE Q4_DOWN_TILES Q4_ROW_BENCH Q4_PANEL_DOWN Q4_PACKED_DOWN)
target_compile_options(packed_down PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(panel_down EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(panel_down PRIVATE Q4_DOWN_TILES Q4_ROW_BENCH Q4_PANEL_DOWN)
target_compile_options(panel_down PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(route_panel EXCLUDE_FROM_ALL tests/route_panel.cu)
target_compile_options(route_panel PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(panel_tune EXCLUDE_FROM_ALL tests/gate_tiles.cu)
target_compile_definitions(panel_tune PRIVATE Q4_DOWN_TILES Q4_ROW_BENCH Q4_PANEL_DOWN Q4_PANEL_TUNE)
target_compile_options(panel_tune PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(cold_gate EXCLUDE_FROM_ALL tests/cold_gate.cu)
target_compile_options(cold_gate PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(packed_producers EXCLUDE_FROM_ALL tests/packed_producers.cu)
add_executable(branch_pairs EXCLUDE_FROM_ALL tests/branch_pairs.cu)
target_compile_options(branch_pairs PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(coverage55 EXCLUDE_FROM_ALL tests/coverage55.cpp)

add_executable(order55 EXCLUDE_FROM_ALL tests/order55.cpp)
