# paged-attn-triton

A paged-KV attention **decode** kernel written in Triton, validated against PyTorch SDPA, and profiled with Nsight Compute.

> **Status: design.** No kernel yet. This repo documents the plan and will fill in as it's built.

---

## Why write a kernel

vLLM and SGLang page the KV cache in fixed-size blocks to avoid fragmentation. That design is the reason 100 concurrent sessions fit on one GPU at all. Reading about it is easy; writing the kernel is the fastest way to understand *why decode is memory-bandwidth-bound* and where the bytes actually go.

## Three steps, in order

1. **Correct first.** A naive Triton attention kernel, no paging. Validated against `torch.nn.functional.scaled_dot_product_attention` (fp16, `allclose`).
2. **Add paging.** Block-table indirection over a paged KV cache, block size `<16>`.
3. **Add split-K.** Split the KV dimension across programs and combine partial results — this is where the speed shows up at long context.

## Validation

- `allclose` vs SDPA, fp16, `atol <1e-2>`
- **Edge cases that actually bite:** partial final blocks, GQA (32 query heads / 8 KV heads), batch > 1, and a block table that isn't contiguous.

## Benchmark

| Axis | Values |
|---|---|
| Context | 1K, 4K, 8K |
| Batch | 1, 16 |
| Baseline | `<SGLang default>` / `<naive Triton>` |
| Metrics | decode latency, memory footprint, kernel time |

**Profiling:** one `ncu` run reporting achieved HBM bandwidth as a percentage of peak. "We hit `<X>%` of HBM peak" is the sentence that tells a GPU team you can be trusted with their hardware.

## What this proves

That I understand the memory hierarchy well enough to improve on a baseline, can validate numerical correctness rather than trusting a speedup, and can attribute a win to a mechanism (shared-memory staging, occupancy) instead of guessing.

## Reproduce

```bash
git clone https://github.com/Shridhar2104/paged-attn-triton.git
cd paged-attn-triton
python -m pytest tests/ -q          # correctness vs SDPA
python bench/bench_decode.py        # latency vs context length
```

## Roadmap

- [ ] Naive Triton attention, `allclose` vs SDPA
- [ ] Paged KV + block table
- [ ] Split-K
- [ ] GQA + partial-block edge cases
- [ ] Nsight Compute bandwidth report
- [ ] `RESULTS.md` with the benchmark table

MIT licensed.
