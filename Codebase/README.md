Commands to run the codebase:
`module load cuda-12.6.1-gcc-12.1.0`


### Triton Implementation of Baseline
`python llama2_triton.py stories15M.bin`

### Triton Implementation of Flash Attention
`python llama2_triton_flash.py stories15M.bin`

### CUDA Baseline
`make`
`./runcuda`


NOTE: These have been tested on Sol.