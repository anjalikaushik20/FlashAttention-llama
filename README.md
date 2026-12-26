# FlashAttention for Llama Inference in Triton

![FlashAttention](flashattn_banner.jpg)

A hand-written Triton attention kernel inside a Llama decoder block. In our benchmarks it ran **about 300 to 2,900 times faster** than a simple baseline that loops over tokens one at a time.

By Pratyush Kerhalkar and Anjali Kaushik, for CSE 524 (Machine Learning Acceleration) at Arizona State University.

[Final report](CSE_524_Final_Report.pdf) · [Presentation video](CSE524_Project_Group_9.mp4) · [FlashAttention-2 paper](FlashAttention2.pdf)

## Background

Attention is often limited by memory traffic rather than arithmetic. A naive implementation computes `S = QKᵀ`, writes the full score matrix to GPU memory (HBM), reads it back for the softmax, writes it again, and reads it once more to multiply by `V`.

[FlashAttention](https://arxiv.org/abs/2205.14135) fuses these steps into one kernel and keeps intermediate results in fast on-chip memory. The difficulty is that softmax normalizes over a whole row. FlashAttention handles this with an online softmax: it keeps a running maximum `m` and a running normalizer `l` for each query, and rescales the accumulated output whenever the maximum changes. The result is mathematically identical to standard softmax attention.

```
softmax(z)_i = exp(z_i − m) / Σ_j exp(z_j − m),   m = max_j z_j
```

## What we built

`flash_attention_kernel` in [`Codebase/llama2_triton_flash.py`](Codebase/llama2_triton_flash.py) replaces the attention step of a Llama decoder. Each kernel instance handles one attention head. It streams over the cached keys and values one token at a time, computes the score, updates the running maximum and normalizer, and accumulates the weighted values without storing a score matrix.

Grouped-query attention, the KV cache, RMSNorm, RoPE and the SwiGLU feed-forward block keep their usual form. The model is `stories15M`, a 15M-parameter Llama 2 style network (dimension 288, hidden dimension 768, 6 heads, 6 blocks) trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories).

## Results

Attention step alone, one query token with 32 heads and 8 key/value heads, averaged over 3 trials:

| Cached tokens | Head dim | Loop baseline (ms) | Triton kernel (ms) | Speedup |
|---:|---:|---:|---:|---:|
| 32 | 64 | 100.5 | 0.33 | 309x |
| 512 | 64 | 1,619.6 | 0.76 | 2,131x |
| 2,048 | 64 | 6,595.0 | 2.28 | 2,894x |
| 32 | 128 | 101.2 | 0.28 | 365x |
| 512 | 128 | 1,624.0 | 0.90 | 1,805x |
| 2,048 | 128 | 6,613.5 | 2.81 | 2,352x |

All 14 configurations are in [`benchmark_results.csv`](Codebase/benchmark_results/benchmark_results.csv).

![Execution time against sequence length](Codebase/benchmark_results/time_ms_comparison.png)

For whole-model text generation the gain is smaller: the [report](CSE_524_Final_Report.pdf) measured 26.74 tokens per second with the FlashAttention kernel and 7.12 with the Triton baseline, about 4 times faster.

### How to read these numbers

- The baseline is a Python loop that starts separate GPU operations for every head and token, so most of the speedup comes from replacing that loop with one kernel. It is not a comparison with an optimized attention library.
- Peak memory is nearly the same for both versions (3 to 6% lower with the kernel).
- Bandwidth and arithmetic intensity are estimates from formulas in `benchmark.py`, not hardware counters. The CSV's `bandwidth_improvement` column divides by a floor of 0.1 GB/s, so it is not the ratio of the two bandwidth columns.
- The CUDA FlashAttention version is unoptimized. In the report it was slower than the CUDA baseline (142 against 1,846 tokens per second).
- The sample text that the report shows for both Triton versions is repetitive rather than coherent. Improving output quality was left as future work.

## Repository layout

| Path | Contents |
|---|---|
| `Codebase/llama2_triton_flash.py` | Llama inference with the Triton FlashAttention kernel |
| `Codebase/llama2_triton.py` | Llama inference with the Triton baseline attention |
| `Codebase/llama3.cu`, `Codebase/flash_attention.cu` | CUDA baseline and CUDA FlashAttention versions |
| `Codebase/benchmark.py` | Benchmark of the kernel against the loop baseline |
| `Codebase/benchmark_results/` | CSV and plots |
| `Codebase/Makefile` | Builds the CUDA baseline |
| `Codebase/stories15M.bin`, `Codebase/tokenizer.bin` | Model and tokenizer weights |
| `CSE_524_Final_Report.pdf`, `CSE524_Project_Group_9.mp4` | Course report and presentation |
| `FlashAttention2.pdf` | Reference paper by Tri Dao |

## Running the code

You need an NVIDIA GPU, and the CUDA toolkit for the CUDA version.

```bash
pip install torch triton numpy pandas matplotlib seaborn tqdm
cd Codebase

python llama2_triton.py stories15M.bin          # Triton baseline
python llama2_triton_flash.py stories15M.bin    # Triton FlashAttention
make && ./runcuda                               # CUDA baseline
python benchmark.py --save-csv                  # overwrites benchmark_results/
```

Add `-i "Once upon a time"` to set the prompt and `-n 100` to set the number of steps in the Triton scripts. On ASU's Sol cluster, load CUDA first with `module load cuda-12.6.1-gcc-12.1.0`.

Tested on Sol (NVIDIA A100) and on an RTX 4060.

## Credits

The CUDA code is based on [llama3.cuda](https://github.com/likejazz/llama3.cuda). FlashAttention is by [Dao et al., 2022](https://arxiv.org/abs/2205.14135), and FlashAttention-2 by [Dao, 2023](https://arxiv.org/abs/2307.08691).
