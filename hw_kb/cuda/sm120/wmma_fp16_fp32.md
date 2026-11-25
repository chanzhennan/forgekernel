# wmma_fp16_fp32 — public WMMA FP16 operands and FP32 accumulation

## Purpose

Issue one warp-wide 16×16×16 matrix multiply-accumulate through the public CUDA WMMA API, with FP16 A/B operands and FP32 C/D accumulators.

## When needed (trigger)

Use when a full warp needs a minimal certified Tensor Core operation without constructing inline-PTX operand fragments. The public WMMA API owns the fragment lane mapping; the emitted HMMA shape does not certify hand-written PTX fragments.

## Minimal runnable example

The complete certified source is [wmma_fp16.cu](../../../probes/pro6000/wmma_fp16.cu), including host FP16 conversion, B column-major packing, guarded output and a single full-warp launch. [run_wmma_fp16.py](../../../probes/pro6000/run_wmma_fp16.py) contains all 23 fixed inputs and independent CPU checks. The kernel below is copied verbatim:

```cpp
// fk-cuda-cflags: -arch=sm_120 -lineinfo
__global__ void wmma_fp16(const half* a,const half* b,const float* c,float* d){
 using namespace nvcuda;
 wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> af;
 wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> bf;
 wmma::fragment<wmma::accumulator,16,16,16,float> cf,df;
 wmma::load_matrix_sync(af,a,16);wmma::load_matrix_sync(bf,b,16);
 wmma::load_matrix_sync(cf,c,16,wmma::mem_row_major);
 wmma::mma_sync(df,af,bf,cf);
 wmma::store_matrix_sync(d,df,16,wmma::mem_row_major);
}
```

Reproduce from the repository root with CUDA 13.0.88 / PyTorch 2.14.1+cu130 / Python 3.12.15:

```sh
work=$(mktemp -d /tmp/fk-sm120-wmma-fp16.XXXXXXXX)
mkdir "$work/builder"
cp probes/pro6000/wmma_fp16.cu probes/pro6000/run_wmma_fp16.py "$work/"
cp src/forgekernel/card_template/eval/leaderboard.py "$work/builder/"
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$work/build" \
  python -u "$work/run_wmma_fp16.py"
```

The original builder compiles with `-O3 --use_fast_math -arch=sm_120 -lineinfo`. Separate compile/run processes are limited to 180/30 seconds; execution loads that same binary. Use a fresh directory for exclusive-created logs.

## Certification and scope

- Probe 006, compute capability 12.0, GPU UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`, CUDA 13.0.88 / PyTorch 2.14.1+cu130.
- Single block of 32 threads; every lane reaches all WMMA calls. A is FP16 row-major, B FP16 column-major, C/D FP32 row-major; all leading dimensions are 16. Allocations are aligned, and D's eight-float guard prefix preserves 32-byte alignment.
- 23 tiles / 5888 output elements: identity-left, identity-right with nonzero C, zero-product with nonzero C, 16 single-coordinate basis cases spanning k=0..15, and four signed integer patterns with nonzero C.
- These bounded integer inputs are exactly representable. Independent CPU coordinate sums plus C match every output with maximum absolute/relative error zero; output guards unchanged and all values finite.
- `PROBE PASS max_diff=0.0 # wmma-fp16 samples=23 output_elements=5888`; original parser audit passed, compile/run exited 0.
- SM120 SASS contains two `HMMA.16816.F32` instructions. This confirms Tensor Core lowering of this public API, not an inline-PTX fragment mapping or performance result.

## Gotchas

- B's public-API layout is column-major even though the Python input list is logically row-major: the tested host wrapper repacks B by coordinates before upload. Do not silently drop that conversion.
- Keep the tested full 32-thread warp, uniform WMMA calls, 16×16×16 tile, ldm=16 and 32-byte aligned pointers. Other layouts, leading dimensions, tails or divergent participation are not certified here.
- C is loaded, not implicitly assumed zero. Nonzero C cases validate the accumulation input as well as the product; they do not establish numerical error bounds for arbitrary floating-point data.
- Fragment storage and lane mapping remain owned by WMMA. `HMMA.16816.F32` in SASS does not certify user-constructed m16n8k16 PTX operands.
- This entry does not certify BF16, FP8, FP4, `tcgen05`, arbitrary shapes/dtypes/strides, rounding behavior or a full optimized GEMM. No timing, throughput or speedup was measured.
- Probe 007 subsequently ran memcheck and synccheck on the same 23 cases and existing binary: both exit 0 with `ERROR SUMMARY: 0 errors` and numerical PASS. Racecheck/initcheck were not run for this entry; fixed-case dynamic coverage does not prove arbitrary memory/synchronization safety. The wrapper bounds inputs to one tile and small finite integers; the tested 23 cases are narrower than all values the wrapper accepts.
- Explicit device buffers total 3136 bytes; CUDA context/driver memory is additional. No production kernel was replaced.

## Sources

- Probe 007: [memcheck](../../../probes/pro6000/logs-007/006-memcheck.log), [synccheck](../../../probes/pro6000/logs-007/006-synccheck.log), [commands/results](../../../probes/pro6000/logs-007/results.json), [source/binary bindings](../../../probes/pro6000/logs-007/bindings.json).

- Certified probe: [CUDA source](../../../probes/pro6000/wmma_fp16.cu), [driver](../../../probes/pro6000/run_wmma_fp16.py), [run log](../../../probes/pro6000/logs-006/execution.log): `PROBE PASS max_diff=0.0`.
- [SM120 SASS](../../../probes/pro6000/logs-006/sass.log), [original verdict audit](../../../probes/pro6000/logs-006/parser-audit.log), [source and public-header hashes](../../../probes/pro6000/logs-006/local-hashes.log).
- Public CUDA API symbols: `nvcuda::wmma::fragment`, `load_matrix_sync`, `mma_sync`, `store_matrix_sync`, `matrix_a`, `matrix_b`, `accumulator`, `row_major`, `col_major`, `mem_row_major`.
- CUDA 13.0.88 API used by this probe: `nvcuda::wmma::load_matrix_sync`, `mma_sync` (FP16 A-row/B-col, FP32 accumulator overload), and `store_matrix_sync` (FP32 row-major overload). The inspected SDK files are retained locally, not redistributed; their original SHA256 values remain in the [probe hash record](../../../probes/pro6000/logs-006/local-hashes.log). This documents the tested API, not a complete hardware capability matrix.
