# Optimizing Llama Inference with Flash Attention in Triton/CUDA

CSE 524 final project — Pratyush Kerhalkar, Anjali Kaushik (School of Computing and Augmented Intelligence, Arizona State University).

Traditional attention implementations are memory-bandwidth bound: the softmax reduction forces repeated reloads of Q/K/V between HBM and shared memory. This project implements [FlashAttention](FlashAttention2.pdf)'s tiling/kernel-fusion approach on top of Llama inference, in both Triton and CUDA, and benchmarks it against a naive baseline. The Triton implementation shows ~4x inference speedup and >10x improvement on other metrics (memory traffic, arithmetic intensity, bandwidth) over the baseline.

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
