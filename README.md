# FlashAttention for Llama Inference in Triton

![FlashAttention](flashattn_banner.jpg)

A hand-written Triton attention kernel inside a Llama decoder block. In our benchmarks it ran **about 300 to 2,900 times faster** than a simple baseline that loops over tokens one at a time.

By Pratyush Kerhalkar and Anjali Kaushik, for CSE 524 (Machine Learning Acceleration) at Arizona State University.

[Final report](CSE_524_Final_Report.pdf) · [Presentation video](CSE524_Project_Group_9.mp4) · [FlashAttention-2 paper](FlashAttention2.pdf)

<video src="https://github.com/anjalikaushik20/FlashAttention-llama/raw/main/CSE524_Project_Group_9.mp4" controls width="600"></video>

## The problem: attention is memory-bound, not compute-bound

A GPU's compute throughput has grown much faster than its memory bandwidth, and the gap between them is stark at every level of the memory hierarchy: on-chip SRAM runs at ~19 TB/s, off-chip HBM at ~1.5 TB/s, and host DRAM at ~12.8 GB/s. A naive attention implementation ignores this hierarchy — it computes `S = QKᵀ`, writes the full `N×N` score matrix back out to HBM, reloads it to apply softmax, writes the result back out again, and reloads it once more for the `softmax(S)·V` matmul. For every attention layer, Q/K/V and intermediate tensors are shipped back and forth between HBM and on-chip memory far more times than the arithmetic actually requires — so the GPU sits idle waiting on memory rather than computing.

## What FlashAttention does about it

[FlashAttention](https://arxiv.org/abs/2205.14135) restructures the computation to be **IO-aware**: it tiles Q, K, and V into blocks small enough to fit in fast on-chip SRAM, and fuses the entire matmul → softmax → matmul pipeline into a single kernel so intermediate results never round-trip through HBM. The catch is that softmax is a reduction over the *whole* row — you can't normalize a block until you've seen every block. FlashAttention solves this with the **online (streaming) softmax** algorithm: it keeps a running max `m` and a running normalizer `l` per query row, and rescales the accumulated output every time a new block shifts the running max, so the final result is mathematically identical to standard softmax attention despite only ever looking at one tile at a time.

```
softmax(z)_i = exp(z_i − m) / Σ_j exp(z_j − m),   m = max_j z_j
```

The result (per the original paper) is ~3x faster attention than a standard PyTorch/HuggingFace implementation, entirely from cutting memory traffic — no approximation, no lost accuracy.

## Applying it to Llama

Llama's decoder block isn't vanilla multi-head attention — it adds **Grouped Multi-Query Attention** (several query heads share one K/V projection, shrinking the KV cache) and a **KV cache** (previously computed keys/values are stored and reused instead of recomputed at every autoregressive step), plus RMSNorm and RoPE positional encoding around a SwiGLU feed-forward block. This project swaps the attention sub-block inside that Llama decoder for a hand-written flash-attention kernel, keeping RMSNorm/RoPE/KV-cache/SwiGLU untouched, as a Triton kernel:

- **Triton** (`Codebase/llama2_triton_flash.py`) — a `@triton.jit` kernel (`flash_attention_kernel`) that, per attention head, streams over cached K/V one token at a time, maintaining the running max/normalizer and rescaling the weighted-value accumulator on the fly — the online-softmax algorithm above, applied at the block level.

This is benchmarked against a naive baseline attention implementation that materializes the full attention matrix, using a 15M-parameter Llama2-architecture model (`stories15M`, dim=288, hidden_dim=768, 6 heads, 6 transformer blocks) trained on the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset.

## Results

The Triton flash-attention implementation ran **about 300 to 2,900 times faster** than the naive baseline, which loops over tokens one at a time, and the gap grew with sequence length. Bandwidth use improved by about 5 to 60 times (numbers in `Codebase/benchmark_results/benchmark_results.csv`, methodology in the [final report](CSE_524_Final_Report.pdf)). The benchmark harness (`Codebase/benchmark.py`) reproduces these measurements across sequence lengths and head dimensions, and `Codebase/benchmark_results/` contains the generated plots:

- `time_ms_comparison.png`, `memory_mb_comparison.png`, `bandwidth_gbps_comparison.png` — flash vs. standard attention, per metric
- `arithmetic_intensity_comparison.png`, `improvement_factors.png` — how much more work flash attention does per byte moved
- `roofline_model.png` — where each implementation sits relative to the GPU's compute/bandwidth ceiling

## Repository layout

- `Codebase/` — implementation and benchmarks.
  - `llama2_triton.py` — baseline Triton attention implementation.
  - `llama2_triton_flash.py` — Triton Flash Attention implementation.
  - `flash_attention.cu`, `llama3.cu` — CUDA baseline/Flash Attention implementation.
  - `benchmark.py` — benchmark harness comparing `llama2_triton_flash.py`'s flash attention against a naive baseline; results and plots in `benchmark_results/`.
  - `Makefile` — builds the CUDA baseline (`make && ./runcuda`).
  - `stories15M.bin`, `tokenizer.bin` — Llama2 (stories15M) model and tokenizer weights used for benchmarking.
  - `README.md` — run commands.
- `CSE_524_Final_Report.pdf` — final project report.
- `CSE524_Project_Group_9.mp4` — project presentation/demo recording.
- `FlashAttention2.pdf` — reference paper (Dao et al., FlashAttention-2).
- `flashattn_banner.jpg` — banner image used in the report/presentation.

Triton is used as a regular pip dependency (`pip install triton`), not vendored in this repo.

## Running the benchmarks

```bash
module load cuda-12.6.1-gcc-12.1.0   # or an equivalent local CUDA toolchain
cd Codebase

# Triton baseline
python llama2_triton.py stories15M.bin

# Triton Flash Attention
python llama2_triton_flash.py stories15M.bin

# CUDA baseline
make
./runcuda

# Benchmark harness (flash vs. naive attention, plots + CSV in benchmark_results/)
python benchmark.py --save-csv
```

Tested on ASU's Sol cluster (Nvidia A100) and locally on an RTX 4060 (Ada Lovelace).
