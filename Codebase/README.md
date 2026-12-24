# Running the code

Tested on ASU's Sol cluster. Load CUDA first:

```bash
module load cuda-12.6.1-gcc-12.1.0
```

| Version | Command |
|---|---|
| Triton baseline | `python llama2_triton.py stories15M.bin` |
| Triton FlashAttention | `python llama2_triton_flash.py stories15M.bin` |
| CUDA baseline | `make && ./runcuda` |
| Benchmarks | `python benchmark.py --save-csv` |

See the [main README](../README.md) for background and results.
