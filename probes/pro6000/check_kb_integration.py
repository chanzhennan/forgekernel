"""CPU-only validation using the repository's original loader/lint functions."""
from pathlib import Path
from types import SimpleNamespace
import sys

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "src"))
from forgekernel.loop import lang_mode
from forgekernel.loop.cli import _resolve_kb_arch, _kb_arch_problem
from forgekernel.loop.driver import kb_read_dir
from forgekernel.loop.kb_lint import lint_kb_dir

assert lang_mode.kb_root_name("cuda-sol") == "hw_kb/cuda"
arch = _resolve_kb_arch(None, {"loop": {"kb_arch": "sm120"}})
assert arch == "sm120"
kb = root / lang_mode.kb_root_name("cuda-sol")
assert _kb_arch_problem(kb, arch) is None
ctx = SimpleNamespace(kb_dir=kb, kb_arch=arch)
selected = kb_read_dir(ctx)
assert selected == root / "hw_kb/cuda/sm120"
files = sorted(p.name for p in selected.glob("*.md"))
expected_files = ['branch_free_select_mask.md', 'cluster_launch_control_work_queue.md', 'cp_async_bulk_1d_mbarrier_gather.md', 'cp_async_full_tile.md', 'elect_one.md', 'gmem_256bit_ldg_stg.md', 'gpu_probe_ladder.md', 'index.md', 'ldg_prologue_mov_cctl.md', 'mbarrier_ring_rolled_loop.md', 'mbarrier_ring_unrolled_const_addr.md', 'mbarrier_wait_encoding.md', 'merge_face_lds128_read_map.md', 'mma_sync_fp8_fp4_blockscaled.md', 'mma_sync_hmma_run_register_feed.md', 'mufu_f2fp_ffma2_issue_overlap.md', 'pdl_griddepcontrol_launch.md', 'reg_chain_latency_vs_issue.md', 'rmem_array_runtime_index_local_frame.md', 'rmem_bf16_widen_transient.md', 'shared_exchange_barrier.md', 'smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128.md', 'smem_shared_window_lds_addressing.md', 'smem_sw64_row_face_store_width.md', 'smem_traffic_triage.md', 'softmax_segment_ilp.md', 'tma_flat_restage_box_rank.md', 'tma_gather4_indexed_rows.md', 'tma_param_desc_inline_ptx.md', 'vectorized_global_copy.md', 'warp_shuffle_full_mask.md', 'warp_specialization.md', 'wmma_fp16_fp32.md']
assert files == expected_files, files
assert not (selected / "umma_raw_desc_issue.md").exists()
assert _kb_arch_problem(root / "hw_kb/cutedsl", "sm120") is not None
issues = lint_kb_dir(selected)
assert issues == [], issues
print("Python", sys.version.split()[0])
print("CUDA root / config resolution / original kb_read_dir: PASS", selected)
print("Selected files:", files)
print("SM100 recipe absent from selected tree; CuTe DSL SM120 missing-tree gate: PASS")
print("Original lint_kb_dir: PASS, issues=0")
print("CPU_ONLY: no GPU kernel, no agent generation, no full loop execution")
