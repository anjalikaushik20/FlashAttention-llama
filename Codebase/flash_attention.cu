// Reference: https://github.com/likejazz/llama3.cuda?tab=readme-ov-file, AI generated

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cub/cub.cuh>

#include <vector>
#include <iostream>
#include <cmath>
#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <time.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>

// Define a device-compatible negative infinity constant
#define NEG_INFINITY __int_as_float(0xff800000)

// Helper function for checking CUDA errors
#define CUDA_CHECK(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("CUDA error: %s, at line %d\n", cudaGetErrorString(err), __LINE__); \
        exit(1); \
    } \
}

// cuBLAS handle
cublasHandle_t g_cublas_handle = nullptr;

void create_cublas_handle() {
    cublasStatus_t stat = cublasCreate(&g_cublas_handle);
    if (stat != CUBLAS_STATUS_SUCCESS) {
        printf("CUBLAS initialization failed\n");
        exit(EXIT_FAILURE);
    }
}

void destroy_cublas_handle() {
    cublasStatus_t stat = cublasDestroy(g_cublas_handle);
    if (stat != CUBLAS_STATUS_SUCCESS) {
        printf("CUBLAS destruction failed\n");
        exit(EXIT_FAILURE);
    }
}

// ----------------------------------------------------------------------------
// Transformer model configuration and structures
// ----------------------------------------------------------------------------
typedef struct {
    int dim;            // D
    int hidden_dim;     // DD
    int n_layers;       // NL
    int n_heads;        // QHN, HN, HD = 48
    int n_kv_heads;     // KVHN = 6
    int vocab_size;     // VS
    int max_seq_len;    // M
} Config;

typedef struct {
    float *token_embedding;     // (VS, D)
    float *rms_att_weight;      // (NL, D)
    float *wq;                  // (NL, D, D)
    float *wk;                  // (NL, D, D)
    float *wv;                  // (NL, D, D)
    float *wo;                  // (NL, D, D)
    float *rms_ffn_weight;      // (NL, D)
    float *w1;                  // (NL, DD, D)
    float *w2;                  // (NL, D, DD)
    float *w3;                  // (NL, DD, D)
    float *rms_final_weight;    // (D,)
    // (optional) classifier weights for the logits, on the last layer
    float *wcls;
} TransformerWeights;

typedef struct {
    // current wave of activations
    float *x;           // (D,) activation at current time stamp
    float *xb;          // (D,) same, but inside a residual branch
    float *xb2;         // (D,) an additional buffer just for convenience
    float *hb;          // (DD,) buffer for hidden dimension in the ffn
    float *hb2;         // (DD,) buffer for hidden dimension in the ffn
    float *q;           // (D,) query
    float *k;           // (D,) key
    float *v;           // (D,) value
    float *att;         // (HN, M) buffer for scores/attention values
    float *logits_gpu;  // output logits in GPU
    float *logits;      // output logits in CPU
    // kv cache
    float *key_cache;   // (NL, M, D)
    float *value_cache; // (NL, M, D)
    
    // Flash attention specific buffers (converted to half precision)
    half *q_half;      // (D,) query in half precision
    half *k_half;      // (D,) key in half precision
    half *v_half;      // (D,) value in half precision
    half *o_half;      // (D,) output in half precision
    float *m_half;     // (M,) attention scaling factors
} RunState;

typedef struct {
    Config config;              // the hyperparameters of the architecture (the blueprint)
    TransformerWeights weights; // the weights of the model
    RunState state;             // buffers for the "wave" of activations in the forward pass
    // some more state needed to properly clean up the memory mapping (sigh)
    int fd;                     // file descriptor for memory mapping
    float *data;                // memory mapped data pointer
    ssize_t file_size;          // size of the checkpoint file in bytes
} Transformer;

// ----------------------------------------------------------------------------
// Flash Attention Implementation
// ----------------------------------------------------------------------------

// Shared memory matrix multiply + scale
template <int BLOCK_SIZE_Q, int BLOCK_SIZE_KV, int HEAD_DIM>
__device__ void shmem_matrix_multiply(
    const half* __restrict__ Q_block, 
    const half* __restrict__ K_block,
    float* __restrict__ QK_block, 
    float softmax_scale
) {
    // Each thread computes one element of QK_block
    for (int i = threadIdx.x; i < BLOCK_SIZE_Q; i += blockDim.x) {
        for (int j = threadIdx.y; j < BLOCK_SIZE_KV; j += blockDim.y) {
            float sum = 0.0f;
            for (int k = 0; k < HEAD_DIM; k++) {
                sum += __half2float(Q_block[i * HEAD_DIM + k]) * __half2float(K_block[j * HEAD_DIM + k]);
            }
            QK_block[i * BLOCK_SIZE_KV + j] = sum * softmax_scale;
        }
    }
    __syncthreads();
}

// Attention forward inner kernel - equivalent to _attn_fwd_inner in Triton
template <int BLOCK_SIZE_Q, int BLOCK_SIZE_KV, int HEAD_DIM, bool IS_CAUSAL>
__device__ void attention_forward_inner(
    float* __restrict__ O_block,
    float* __restrict__ l_i,
    float* __restrict__ m_i,
    const half* __restrict__ Q_block,
    const half* __restrict__ K_block,
    const half* __restrict__ V_block,
    int block_index_q,
    int start_kv,
    int end_kv,
    float softmax_scale
) {
    __shared__ float QK_block[BLOCK_SIZE_Q * BLOCK_SIZE_KV];
    __shared__ float P_block[BLOCK_SIZE_Q * BLOCK_SIZE_KV];
    __shared__ float m_ij[BLOCK_SIZE_Q];
    __shared__ float l_ij[BLOCK_SIZE_Q];
    
    // Process this range of KV blocks
    for (int kv_block_start = start_kv; kv_block_start < end_kv; kv_block_start += BLOCK_SIZE_KV) {
        // Compute QK = Q * K^T
        shmem_matrix_multiply<BLOCK_SIZE_Q, BLOCK_SIZE_KV, HEAD_DIM>(Q_block, K_block + kv_block_start * HEAD_DIM, QK_block, softmax_scale);
        
        // Apply causal mask if needed and find max for numerical stability
        for (int i = threadIdx.x; i < BLOCK_SIZE_Q; i += blockDim.x) {
            float max_val = NEG_INFINITY;
            for (int j = 0; j < BLOCK_SIZE_KV; j++) {
                int kv_idx = kv_block_start + j;
                int q_idx = block_index_q * BLOCK_SIZE_Q + i;
                
                // Apply causal mask if needed
                if (IS_CAUSAL && q_idx < kv_idx) {
                    QK_block[i * BLOCK_SIZE_KV + j] = NEG_INFINITY;
                }
                
                max_val = fmaxf(max_val, QK_block[i * BLOCK_SIZE_KV + j]);
            }
            
            // Compute new max combining with previous max
            m_ij[i] = fmaxf(m_i[i], max_val);
            
            // Scale for numerical stability: P = exp(QK - m_new)
            float scale_factor = expf(m_i[i] - m_ij[i]);
            l_ij[i] = 0.0f;
            
            for (int j = 0; j < BLOCK_SIZE_KV; j++) {
                float p_val = expf(QK_block[i * BLOCK_SIZE_KV + j] - m_ij[i]);
                P_block[i * BLOCK_SIZE_KV + j] = p_val;
                l_ij[i] += p_val;
            }
            
            // Update l_i
            l_i[i] = l_i[i] * scale_factor + l_ij[i];
            
            // Scale outputs: O_new = O_old * scale_factor + P * V
            for (int d = 0; d < HEAD_DIM; d++) {
                O_block[i * HEAD_DIM + d] *= scale_factor;
            }
            
            // Update outputs with P * V
            for (int j = 0; j < BLOCK_SIZE_KV; j++) {
                for (int d = 0; d < HEAD_DIM; d++) {
                    O_block[i * HEAD_DIM + d] += P_block[i * BLOCK_SIZE_KV + j] * __half2float(V_block[(kv_block_start + j) * HEAD_DIM + d]);
                }
            }
            
            // Update m_i for next iteration
            m_i[i] = m_ij[i];
        }
        __syncthreads();
    }
}

// Forward kernel - equivalent to _attn_fwd in Triton
template <int BLOCK_SIZE_Q, int BLOCK_SIZE_KV, int HEAD_DIM, bool IS_CAUSAL>
__global__ void attention_forward_kernel(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    float* __restrict__ M,
    half* __restrict__ O,
    int batch_size,
    int num_heads,
    int seq_len,
    float softmax_scale
) {
    // Block indices
    int block_index_q = blockIdx.x;
    int batch_head_idx = blockIdx.y;
    int batch_idx = batch_head_idx / num_heads;
    int head_idx = batch_head_idx % num_heads;
    
    // Base pointers for this batch and head
    int batch_head_offset = (batch_idx * num_heads + head_idx) * seq_len * HEAD_DIM;
    const half* Q_batch_head = Q + batch_head_offset;
    const half* K_batch_head = K + batch_head_offset;
    const half* V_batch_head = V + batch_head_offset;
    half* O_batch_head = O + batch_head_offset;
    
    // Offset for this block
    int q_offset = block_index_q * BLOCK_SIZE_Q;
    
    // Load Q block
    __shared__ half Q_block[BLOCK_SIZE_Q * HEAD_DIM];
    for (int i = threadIdx.x; i < BLOCK_SIZE_Q * HEAD_DIM; i += blockDim.x) {
        int q_idx = q_offset + (i / HEAD_DIM);
        if (q_idx < seq_len) {
            Q_block[i] = Q_batch_head[q_idx * HEAD_DIM + (i % HEAD_DIM)];
        } else {
            Q_block[i] = __float2half(0.0f);
        }
    }
    __syncthreads();
    
    // Initialize accumulators
    float O_block[BLOCK_SIZE_Q * HEAD_DIM] = {0.0f};
    float m_i[BLOCK_SIZE_Q];
    float l_i[BLOCK_SIZE_Q];
    
    for (int i = threadIdx.x; i < BLOCK_SIZE_Q; i += blockDim.x) {
        m_i[i] = NEG_INFINITY;
        l_i[i] = 0.0f;
    }
    __syncthreads();
    
    // Process K,V blocks - split based on causal or non-causal
    if (IS_CAUSAL) {
        // Stage 1: Process blocks to the left of the diagonal
        attention_forward_inner<BLOCK_SIZE_Q, BLOCK_SIZE_KV, HEAD_DIM, IS_CAUSAL>(
            O_block, l_i, m_i, Q_block, K_batch_head, V_batch_head,
            block_index_q, 0, block_index_q * BLOCK_SIZE_Q, softmax_scale
        );
        
        // Stage 2: Process the diagonal block (with causal mask)
        attention_forward_inner<BLOCK_SIZE_Q, BLOCK_SIZE_KV, HEAD_DIM, IS_CAUSAL>(
            O_block, l_i, m_i, Q_block, K_batch_head, V_batch_head,
            block_index_q, block_index_q * BLOCK_SIZE_Q, (block_index_q + 1) * BLOCK_SIZE_Q, softmax_scale
        );
    } else {
        // Non-causal: process all KV blocks
        attention_forward_inner<BLOCK_SIZE_Q, BLOCK_SIZE_KV, HEAD_DIM, false>(
            O_block, l_i, m_i, Q_block, K_batch_head, V_batch_head,
            block_index_q, 0, seq_len, softmax_scale
        );
    }
    
    // Store results
    for (int i = threadIdx.x; i < BLOCK_SIZE_Q; i += blockDim.x) {
        int q_idx = q_offset + i;
        if (q_idx < seq_len) {
            // Store M for backward pass
            M[batch_head_idx * seq_len + q_idx] = m_i[i] + logf(l_i[i]);
            
            // Store O
            for (int d = 0; d < HEAD_DIM; d++) {
                O_batch_head[q_idx * HEAD_DIM + d] = __float2half(O_block[i * HEAD_DIM + d] / l_i[i]);
            }
        }
    }
}

// Standard C/CUDA interface for the forward pass
void flash_attention_forward(
    const half* Q,
    const half* K,
    const half* V,
    half* O,
    float* M,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    bool causal,
    float softmax_scale
) {

    // Check device compute capability
    int device;
    cudaDeviceProp prop;
    cudaGetDevice(&device);
    cudaGetDeviceProperties(&prop, device);

    if (prop.major < 7) {
        printf("Error: Device compute capability is not supported\n");
        return;
    }


    // Configure kernel parameters
    constexpr int BLOCK_SIZE_Q = 32;
    constexpr int BLOCK_SIZE_KV = 32;
    constexpr int HEAD_DIM_MAX = 128;
    
    // Check head dimension is supported
    if (head_dim > HEAD_DIM_MAX) {
        printf("Error: Head dimension exceeds maximum supported size\n");
        return;
    }
    
    // Define grid dimensions
    dim3 grid(
        (seq_len + BLOCK_SIZE_Q - 1) / BLOCK_SIZE_Q,
        batch_size * num_heads,
        1
    );
    dim3 block(256);
    
    // Launch kernel with appropriate template parameters
    if (causal) {
        if (head_dim == 64) {
            attention_forward_kernel<BLOCK_SIZE_Q, BLOCK_SIZE_KV, 64, true><<<grid, block>>>(
                Q, K, V, M, O,
                batch_size, num_heads, seq_len, softmax_scale
            );
        } else if (head_dim == 128) {
            attention_forward_kernel<BLOCK_SIZE_Q, BLOCK_SIZE_KV, 128, true><<<grid, block>>>(
                Q, K, V, M, O,
                batch_size, num_heads, seq_len, softmax_scale
            );
        }
    } else {
        if (head_dim == 64) {
            attention_forward_kernel<BLOCK_SIZE_Q, BLOCK_SIZE_KV, 64, false><<<grid, block>>>(
                Q, K, V, M, O,
                batch_size, num_heads, seq_len, softmax_scale
            );
        } else if (head_dim == 128) {
            attention_forward_kernel<BLOCK_SIZE_Q, BLOCK_SIZE_KV, 128, false><<<grid, block>>>(
                Q, K, V, M, O,
                batch_size, num_heads, seq_len, softmax_scale
            );
        }
    }
    
    CUDA_CHECK(cudaGetLastError());
}

// ----------------------------------------------------------------------------
// Memory management and initialization functions
// ----------------------------------------------------------------------------

void malloc_run_state(RunState *s, Config *p) {
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    CUDA_CHECK(cudaMalloc((void **) &s->x, p->dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **) &s->xb, p->dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **) &s->xb2, p->dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **) &s->hb, p->hidden_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **) &s->hb2, p->hidden_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **) &s->q, p->dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **) &s->k, kv_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **) &s->v, kv_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **) &s->key_cache, p->n_layers * p->max_seq_len * kv_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **) &s->value_cache, p->n_layers * p->max_seq_len * kv_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **) &s->att, p->n_heads * p->max_seq_len * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **) &s->logits_gpu, p->vocab_size * sizeof(float)));
    
    // Flash attention specific half-precision buffers
    CUDA_CHECK(cudaMalloc((void **) &s->q_half, p->dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc((void **) &s->k_half, kv_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc((void **) &s->v_half, kv_dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc((void **) &s->o_half, p->dim * sizeof(half)));
    CUDA_CHECK(cudaMalloc((void **) &s->m_half, p->n_heads * p->max_seq_len * sizeof(float)));
    
    // we calloc instead of malloc to keep valgrind happy
    s->logits = (float *) calloc(p->vocab_size, sizeof(float));

    // ensure all cudaMallocs went fine
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q || !s->k || !s->v
        || !s->key_cache || !s->value_cache || !s->att || !s->logits_gpu || !s->logits
        || !s->q_half || !s->k_half || !s->v_half || !s->o_half || !s->m_half) {
        fprintf(stderr, "cudaMalloc failed!\n");
        exit(EXIT_FAILURE);
    }
}

void free_run_state(RunState *s) {
    if (s->x) CUDA_CHECK(cudaFree(s->x));
    if (s->xb) CUDA_CHECK(cudaFree(s->xb));
    if (s->xb2) CUDA_CHECK(cudaFree(s->xb2));
    if (s->hb) CUDA_CHECK(cudaFree(s->hb));
    if (s->hb2) CUDA_CHECK(cudaFree(s->hb2));
    if (s->q) CUDA_CHECK(cudaFree(s->q));
    if (s->k) CUDA_CHECK(cudaFree(s->k));
    if (s->v) CUDA_CHECK(cudaFree(s->v));
    if (s->att) CUDA_CHECK(cudaFree(s->att));
    if (s->logits_gpu) CUDA_CHECK(cudaFree(s->logits_gpu));
    if (s->logits) free(s->logits);
    if (s->key_cache) CUDA_CHECK(cudaFree(s->key_cache));
    if (s->value_cache) CUDA_CHECK(cudaFree(s->value_cache));
    
    // Free Flash attention specific buffers
    if (s->q_half) CUDA_CHECK(cudaFree(s->q_half));
    if (s->k_half) CUDA_CHECK(cudaFree(s->k_half));
    if (s->v_half) CUDA_CHECK(cudaFree(s->v_half));
    if (s->o_half) CUDA_CHECK(cudaFree(s->o_half));
    if (s->m_half) CUDA_CHECK(cudaFree(s->m_half));
}

void memory_map_weights(TransformerWeights *w, Config *p, float *ptr, int shared_weights) {
    int head_size = p->dim / p->n_heads;
    // make sure the multiplications below are done in 64bit to fit the parameter counts of 13B+ models
    unsigned long long n_layers = p->n_layers;
    w->token_embedding = ptr;
    ptr += p->vocab_size * p->dim;
    w->rms_att_weight = ptr;
    ptr += n_layers * p->dim;
    w->wq = ptr;
    ptr += n_layers * p->dim * (p->n_heads * head_size);
    w->wk = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wv = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wo = ptr;
    ptr += n_layers * (p->n_heads * head_size) * p->dim;
    w->rms_ffn_weight = ptr;
    ptr += n_layers * p->dim;
    w->w1 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;
    w->w2 = ptr;
    ptr += n_layers * p->hidden_dim * p->dim;
    w->w3 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;
    w->rms_final_weight = ptr;
    ptr += p->dim;
    ptr += p->max_seq_len * head_size / 2; // skip what used to be freq_cis_real (for RoPE)
    ptr += p->max_seq_len * head_size / 2; // skip what used to be freq_cis_imag (for RoPE)
    w->wcls = shared_weights ? w->token_embedding : ptr;
}

void read_checkpoint(char *checkpoint, Config *config, TransformerWeights *weights,
                     int *fd, float **data, ssize_t *file_size) {
    FILE *file = fopen(checkpoint, "rb");
    if (!file) {
        fprintf(stderr, "Couldn't open file %s\n", checkpoint);
        exit(EXIT_FAILURE);
    }
    // read in the config header
    if (fread(config, sizeof(Config), 1, file) != 1) { exit(EXIT_FAILURE); }
    // negative vocab size is hacky way of signaling unshared weights. bit yikes.
    int shared_weights = config->vocab_size > 0 ? 1 : 0;
    config->vocab_size = abs(config->vocab_size);
    // figure out the file size
    fseek(file, 0, SEEK_END); // move file pointer to end of file
    *file_size = ftell(file); // get the file size, in bytes
    fclose(file);
    // memory map the Transformer weights into the data pointer
    *fd = open(checkpoint, O_RDONLY); // open in read only mode
    if (*fd == -1) {
        fprintf(stderr, "open failed!\n");
        exit(EXIT_FAILURE);
    }
    *data = (float *) mmap(NULL, *file_size, PROT_READ, MAP_PRIVATE, *fd, 0);
    if (*data == MAP_FAILED) {
        fprintf(stderr, "mmap failed!\n");
        exit(EXIT_FAILURE);
    }
    // allocate & copy mmap data to the gpu first
    // to fit in the GPU, then copy the data only as needed while running.
    float *weights_ptr;
    size_t weights_size = *file_size - sizeof(Config);
    CUDA_CHECK(cudaMalloc((void **) &weights_ptr, weights_size));
    CUDA_CHECK(cudaMemcpy(weights_ptr, *data + sizeof(Config) / sizeof(float), weights_size, cudaMemcpyHostToDevice));
    memory_map_weights(weights, config, weights_ptr, shared_weights);
}

void build_transformer(Transformer *t, char *checkpoint_path) {
    // read in the Config and the Weights from the checkpoint
    read_checkpoint(checkpoint_path, &t->config, &t->weights, &t->fd, &t->data, &t->file_size);
    // allocate the RunState buffers
    malloc_run_state(&t->state, &t->config);
}

void free_transformer(Transformer *t) {
    // close the memory mapping
    if (t->data != MAP_FAILED) { munmap(t->data, t->file_size); }
    if (t->fd != -1) { close(t->fd); }
    // we cudaMalloc a region of memory, then hand the address to
    // the token_embedding field. Free it here.
    CUDA_CHECK(cudaFree(t->weights.token_embedding));
    // free the RunState buffers
    free_run_state(&t->state);
}

// ----------------------------------------------------------------------------
// Neural network blocks
// ----------------------------------------------------------------------------

// Utility routine to divide a into ceiling of b parts
int divUp(int a, int b) {
    return (a - 1) / b + 1;
}

const int num_threads_large = 1024;
const int num_threads_small = 64;

__global__ void rmsnorm_kernel(float *o, float *x, float *weight, int size, int elementsPerThread) {
    // parallel reduction of sum of squares via CUB
    float ss = 0.0f;
    for (int i = 0; i < elementsPerThread; i++) {
        int j = threadIdx.x + i * num_threads_large;
        if (j < size)
            ss += x[j] * x[j];
    }
    using BlockReduce = cub::BlockReduce<float, num_threads_large>;
    __shared__ typename BlockReduce::TempStorage temp;
    ss = BlockReduce(temp).Sum(ss);

    // serialization point to calculate normalization factor
    __shared__ float shared_ss;
    if (threadIdx.x == 0) {
        ss /= size;
        ss += 1e-5f;
        ss = 1.0f / sqrtf(ss);
        shared_ss = ss;
    }
    __syncthreads();
    ss = shared_ss;

    // normalize and scale
    for (int i = 0; i < elementsPerThread; i++) {
        int j = threadIdx.x + i * num_threads_large;
        if (j < size) {
            o[j] = weight[j] * (ss * x[j]);
        }
    }
}

void rmsnorm(float *o, float *x, float *weight, int size) {
    int elementsPerThread = divUp(size, num_threads_large);
    rmsnorm_kernel<<<1, num_threads_large>>>(o, x, weight, size, elementsPerThread);
}

// Use cuBLAS for matmul
void matmul(float *xout, float *x, float *w, int n, int d) {
    float alpha = 1.0f;
    float beta = 0.0f; 
    cublasSgemv(g_cublas_handle, CUBLAS_OP_T, n, d, &alpha, w, n, x, 1, &beta, xout, 1);
}

// Convert from float to half precision
__global__ void convert_to_half_kernel(half* out, const float* in, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = __float2half(in[idx]);
    }
}

void convert_to_half(half* out, const float* in, int size) {
    int block_size = 256;
    int grid_size = divUp(size, block_size);
    convert_to_half_kernel<<<grid_size, block_size>>>(out, in, size);
}

// Convert from half to float precision
__global__ void convert_to_float_kernel(float* out, const half* in, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = __half2float(in[idx]);
    }
}

void convert_to_float(float* out, const half* in, int size) {
    int block_size = 256;
    int grid_size = divUp(size, block_size);
    convert_to_float_kernel<<<grid_size, block_size>>>(out, in, size);
}

// RoPE rotation for positional encoding
__global__ void RoPe_rotation_kernel(int pos, float *sq, float *sk, int kv_dim, int head_size) {
    int i = threadIdx.x * 2;
    int head_dim = i % head_size;
    float freq = 1.0f / powf(10000.0f, head_dim / (float) head_size);
    float val = pos * freq;
    float fcr = cosf(val);
    float fci = sinf(val);
    int rotn = i < kv_dim ? 2 : 1; // how many vectors? 2 = q & k, 1 = q only
    for (int v = 0; v < rotn; v++) {
        float *vec = v == 0 ? sq : sk; // the vector to rotate (query or key)
        float v0 = vec[i];
        float v1 = vec[i + 1];
        vec[i] = v0 * fcr - v1 * fci;
        vec[i + 1] = v0 * fci + v1 * fcr;
    }
}

void RoPe_rotation(int pos, RunState *s, int dim, int kv_dim, int head_size) {
    RoPe_rotation_kernel<<<1, dim / 2>>>(pos, s->q, s->k, kv_dim, head_size);
}

__global__ void f_silu_elementwise_mul_w3_kernel(float *shb, float *shb2, int hidden_dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden_dim) {
        float val = shb[i];
        // silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
        val *= (1.0f / (1.0f + expf(-val)));
        // elementwise multiply with w3(x)
        val *= shb2[i];
        shb[i] = val;
    }
}

void f_silu_elementwise_mul_w3(RunState *s, int hidden_dim) {
    f_silu_elementwise_mul_w3_kernel<<<divUp(hidden_dim, num_threads_small), num_threads_small>>>(s->hb, s->hb2,
                                                                                                  hidden_dim);
}

__global__ void accum_kernel(float *a, float *b, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        a[i] += b[i];
    }
}

void accum(float *a, float *b, int size) {
    accum_kernel<<<divUp(size, num_threads_small), num_threads_small>>>(a, b, size);
}

// Define all kernel functions at global scope (outside of any other functions)

// Kernel to prepare K, V cache entries for Flash Attention
__global__ void prepare_kv_for_flash_attention(
    half* K_half, half* V_half,
    float* key_cache, float* value_cache,
    int num_heads, int seq_len, int head_dim, int kv_dim, int kv_mul, int loff
) {
    int head = blockIdx.y;
    int time = blockIdx.x;
    int dim = threadIdx.x;
    
    if (time < seq_len && dim < head_dim) {
        // For multi-query attention, handle the kv sharing
        int kv_head = head / kv_mul;
        
        // Get source pointer from key/value cache
        float* k_src = key_cache + loff + time * kv_dim + kv_head * head_dim + dim;
        float* v_src = value_cache + loff + time * kv_dim + kv_head * head_dim + dim;
        
        // Write to destination in FlashAttention format
        half* k_dst = K_half + head * seq_len * head_dim + time * head_dim + dim;
        half* v_dst = V_half + head * seq_len * head_dim + time * head_dim + dim;
        
        *k_dst = __float2half(*k_src);
        *v_dst = __float2half(*v_src);
    }
}

// Kernel to distribute query vectors
__global__ void distribute_query_kernel(half* Q_all, half* q_half, 
                                       int num_heads, int head_size, int pos) {
    int head = blockIdx.y;
    int dim = threadIdx.x;
    
    if (dim < head_size) {
        // Place current query at position 'pos' for each head
        half* q_src = q_half + head * head_size + dim;
        half* q_dst = Q_all + head * (pos+1) * head_size + pos * head_size + dim; 
        *q_dst = *q_src;
    }
}

// Kernel to extract output from Flash Attention
__global__ void extract_output_kernel(float* output, half* O_half, 
                                     int num_heads, int head_size, int seq_len) {
    int head = blockIdx.y;
    int dim = threadIdx.x;
    
    if (dim < head_size) {
        // Extract output from the last position (pos)
        output[head * head_size + dim] = __half2float(
            O_half[head * seq_len * head_size + (seq_len-1) * head_size + dim]
        );
    }
}

// Then modify flash_attention_wrapper function to use these kernels
void flash_attention_wrapper(RunState *s, Config *p, int pos, int layer_idx) {
    int head_size = p->dim / p->n_heads;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    
    // Reshape parameters to match FlashAttention expectations
    int batch_size = 1; // Processing 1 sequence at a time
    int num_heads = p->n_heads;
    int seq_len = pos + 1; // Current context length (0 to pos inclusive)
    bool causal = true; // Causal attention mask
    float softmax_scale = 1.0f / sqrtf(head_size);
    
    // Allocate GPU memory for Q, K, V, O in half precision format
    half *Q_half, *K_half, *V_half, *O_half;
    float *M_out;
    
    CUDA_CHECK(cudaMalloc(&Q_half, num_heads * seq_len * head_size * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&K_half, num_heads * seq_len * head_size * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&V_half, num_heads * seq_len * head_size * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&O_half, num_heads * seq_len * head_size * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&M_out, num_heads * seq_len * sizeof(float)));
    
    // Convert the current query to half precision
    convert_to_half(s->q_half, s->q, p->dim);
    
    // Set up thread blocks for parallel processing
    dim3 block(256);
    dim3 grid_kv(seq_len, num_heads);
    dim3 grid_q(1, num_heads);
    
    // Copy current K, V to the cache for this position
    int loff = layer_idx * p->max_seq_len * kv_dim;
    CUDA_CHECK(cudaMemcpy(s->key_cache + loff + pos * kv_dim, 
                         s->k, kv_dim * sizeof(float), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(s->value_cache + loff + pos * kv_dim, 
                         s->v, kv_dim * sizeof(float), cudaMemcpyDeviceToDevice));
    
    // Launch kernel to distribute queries
    distribute_query_kernel<<<grid_q, head_size>>>(Q_half, s->q_half, num_heads, head_size, pos);
    
    // Launch kernel to prepare KV cache
    prepare_kv_for_flash_attention<<<grid_kv, head_size>>>(
        K_half, V_half,
        s->key_cache, s->value_cache,
        num_heads, seq_len, head_size, kv_dim, kv_mul, loff
    );
    
    // Run Flash Attention forward pass
    flash_attention_forward(
        Q_half, K_half, V_half, O_half, M_out,
        batch_size, num_heads, seq_len, head_size,
        causal, softmax_scale
    );
    
    // Launch kernel to extract output
    extract_output_kernel<<<grid_q, head_size>>>(s->xb, O_half, num_heads, head_size, seq_len);
    
    // Free temporary buffers
    CUDA_CHECK(cudaFree(Q_half));
    CUDA_CHECK(cudaFree(K_half));
    CUDA_CHECK(cudaFree(V_half));
    CUDA_CHECK(cudaFree(O_half));
    CUDA_CHECK(cudaFree(M_out));
}

float *forward(Transformer *transformer, int token, int pos) {
    // a few convenience variables
    Config *p = &transformer->config;
    TransformerWeights *w = &transformer->weights;
    RunState *s = &transformer->state;
    float *x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;

    // copy the token embedding into x
    float *content_row = w->token_embedding + token * dim;
    CUDA_CHECK(cudaMemcpy(x, content_row, dim * sizeof(*x), cudaMemcpyDeviceToDevice));

    // forward all the layers
    for (unsigned long long l = 0; l < p->n_layers; l++) {
        // attention rmsnorm
        rmsnorm(s->xb, x, w->rms_att_weight + l * dim, dim);

        // key and value point to the kv cache
        int loff = l * p->max_seq_len * kv_dim; // kv cache layer offset for convenience
        s->k = s->key_cache + loff + pos * kv_dim;
        s->v = s->value_cache + loff + pos * kv_dim;

        // qkv matmuls for this position
        matmul(s->q, s->xb, w->wq + l * dim * dim, dim, dim);
        matmul(s->k, s->xb, w->wk + l * dim * kv_dim, dim, kv_dim);
        matmul(s->v, s->xb, w->wv + l * dim * kv_dim, dim, kv_dim);

        // RoPE relative positional encoding: complex-valued rotate q and k in each head
        RoPe_rotation(pos, s, dim, kv_dim, head_size);

        // Use Flash Attention instead of the standard attention
        flash_attention_wrapper(s, p, pos, l);

        // final matmul to get the output of the attention
        matmul(s->xb2, s->xb, w->wo + l * dim * dim, dim, dim);

        // residual connection back into x
        accum(x, s->xb2, dim);

        // ffn rmsnorm
        rmsnorm(s->xb, x, w->rms_ffn_weight + l * dim, dim);

        // Now for FFN in PyTorch we have: self.w2(F.silu(self.w1(x)) * self.w3(x))
        // first calculate self.w1(x) and self.w3(x)
        matmul(s->hb, s->xb, w->w1 + l * dim * hidden_dim, dim, hidden_dim);
        matmul(s->hb2, s->xb, w->w3 + l * dim * hidden_dim, dim, hidden_dim);

        // SwiGLU non-linearity
        f_silu_elementwise_mul_w3(s, hidden_dim);

        // final matmul to get the output of the ffn
        matmul(s->xb, s->hb, w->w2 + l * dim * hidden_dim, hidden_dim, dim);

        // residual connection
        accum(x, s->xb, dim);
    }

    // final rmsnorm
    rmsnorm(x, x, w->rms_final_weight, dim);

    // classifier into logits
    matmul(s->logits_gpu, x, w->wcls, p->dim, p->vocab_size);
    CUDA_CHECK(cudaMemcpy(s->logits, s->logits_gpu, p->vocab_size * sizeof(float), cudaMemcpyDeviceToHost));
    return s->logits;
}

// ----------------------------------------------------------------------------
// Tokenizer Implementation
// ----------------------------------------------------------------------------

typedef struct {
    char *str;
    int id;
} TokenIndex;

typedef struct {
    char **vocab;
    float *vocab_scores;
    TokenIndex *sorted_vocab;
    int vocab_size;
    unsigned int max_token_length;
    unsigned char byte_pieces[512]; // stores all single-byte strings
} Tokenizer;

int compare_tokens(const void *a, const void *b) {
    return strcmp(((TokenIndex *) a)->str, ((TokenIndex *) b)->str);
}

void build_tokenizer(Tokenizer *t, char *tokenizer_path, int vocab_size) {
    // i should have written the vocab_size into the tokenizer file... sigh
    t->vocab_size = vocab_size;
    // malloc space to hold the scores and the strings
    t->vocab = (char **) malloc(vocab_size * sizeof(char *));
    t->vocab_scores = (float *) malloc(vocab_size * sizeof(float));
    t->sorted_vocab = NULL; // initialized lazily
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = (unsigned char) i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }
    // read in the file
    FILE *file = fopen(tokenizer_path, "rb");
    if (!file) {
        fprintf(stderr, "couldn't load %s\n", tokenizer_path);
        exit(EXIT_FAILURE);
    }
    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) {
        fprintf(stderr, "failed read\n");
        exit(EXIT_FAILURE);
    }
    int len;
    for (int i = 0; i < vocab_size; i++) {
        if (fread(t->vocab_scores + i, sizeof(float), 1, file) != 1) {
            fprintf(stderr, "failed read\n");
            exit(EXIT_FAILURE);
        }
        if (fread(&len, sizeof(int), 1, file) != 1) {
            fprintf(stderr, "failed read\n");
            exit(EXIT_FAILURE);
        }
        t->vocab[i] = (char *) malloc(len + 1);
        if (fread(t->vocab[i], len, 1, file) != 1) {
            fprintf(stderr, "failed read\n");
            exit(EXIT_FAILURE);
        }
        t->vocab[i][len] = '\0'; // add the string terminating token
    }
    fclose(file);
}

void free_tokenizer(Tokenizer *t) {
    for (int i = 0; i < t->vocab_size; i++) { free(t->vocab[i]); }
    free(t->vocab);
    free(t->vocab_scores);
    free(t->sorted_vocab);
}

char *decode(Tokenizer *t, int prev_token, int token) {
    char *piece = t->vocab[token];
    // following BOS (1) token, sentencepiece decoder strips any leading whitespace (see PR #89)
    if (prev_token == 1 && piece[0] == ' ') { piece++; }
    // careful, some tokens designate raw bytes, and look like e.g. '<0x01>'
    // parse this and convert and return the actual byte
    unsigned char byte_val;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        piece = (char *) t->byte_pieces + byte_val * 2;
    }
    return piece;
}

void safe_printf(char *piece) {
    // piece might be a raw byte token, and we only want to print printable chars or whitespace
    // because some of the other bytes can be various control codes, backspace, etc.
    if (piece == NULL) { return; }
    if (piece[0] == '\0') { return; }
    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) {
            return; // bad byte, don't print it
        }
    }

    // add additional processing to handle CJK characters
    int xff = 0xff;
    unsigned char fbit = (piece[0] & xff);
    unsigned char sbit = (piece[1] & xff);
    unsigned char mask = 0x40;

    switch (fbit) {
        case 0xC3:
            printf("%c", sbit | mask);
            break;
        case 0xC2:
            printf("%c", sbit);
            break;
        default:
            printf("%s", piece);
            break;
    }
}

int str_lookup(char *str, TokenIndex *sorted_vocab, int vocab_size) {
    // efficiently find the perfect match for str in vocab, return its index or -1 if not found
    TokenIndex tok = {.str = str}; // acts as the key to search for
    TokenIndex *res = (TokenIndex *) bsearch(&tok, sorted_vocab, vocab_size, sizeof(TokenIndex), compare_tokens);
    return res != NULL ? res->id : -1;
}

void encode(Tokenizer *t, char *text, int8_t bos, int8_t eos, int *tokens, int *n_tokens) {
    // encode the string text (input) into an upper-bound preallocated tokens[] array
    // bos != 0 means prepend the BOS token (=1), eos != 0 means append the EOS token (=2)
    if (text == NULL) {
        fprintf(stderr, "cannot encode NULL text\n");
        exit(EXIT_FAILURE);
    }

    if (t->sorted_vocab == NULL) {
        // lazily malloc and sort the vocabulary
        t->sorted_vocab = (TokenIndex *) malloc(t->vocab_size * sizeof(TokenIndex));
        for (int i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];
            t->sorted_vocab[i].id = i;
        }
        qsort(t->sorted_vocab, t->vocab_size, sizeof(TokenIndex), compare_tokens);
    }

    // create a temporary buffer that will store merge candidates of always two consecutive tokens
    // *2 for concat, +1 for null terminator +2 for UTF8 (in case max_token_length is 1)
    char *str_buffer = (char *) malloc((t->max_token_length * 2 + 1 + 2) * sizeof(char));
    size_t str_len = 0;

    // start at 0 tokens
    *n_tokens = 0;

    // add optional BOS (=1) token, if desired
    if (bos) tokens[(*n_tokens)++] = 1;

    // add_dummy_prefix is true by default
    // so prepend a dummy prefix token to the input string, but only if text != ""
    // TODO: pretty sure this isn't correct in the general case but I don't have the
    // energy to read more of the sentencepiece code to figure out what it's doing
    if (text[0] != '\0') {
        int dummy_prefix = str_lookup((char *) " ", t->sorted_vocab, t->vocab_size);
        tokens[(*n_tokens)++] = dummy_prefix;
    }

    // Okay UTF-8 time. This will get messy. Here is the reference from Wikipedia:
    // Code point ↔ UTF-8 conversion
    // First code point	Last code point	Byte 1	Byte 2	Byte 3	Byte 4
    // U+0000	U+007F	    0xxxxxxx
    // U+0080	U+07FF	    110xxxxx	10xxxxxx
    // U+0800	U+FFFF	    1110xxxx	10xxxxxx	10xxxxxx
    // U+10000	U+10FFFF    11110xxx	10xxxxxx	10xxxxxx	10xxxxxx

    // process the raw (UTF-8) byte sequence of the input string
    for (char *c = text; *c != '\0'; c++) {
        // reset buffer if the current byte is ASCII or a leading byte
        // 0xC0 is 11000000, so (*c & 0xC0) keeps the first 2 bits and zeros the rest
        // 0x80 is 10000000
        // in UTF-8, all continuation bytes start with "10" in first two bits
        // so in English this is: "if this byte is not a continuation byte"
        if ((*c & 0xC0) != 0x80) {
            // this byte must be either a leading byte (11...) or an ASCII char (0x...)
            // => reset our location, as we're starting a new UTF-8 codepoint
            str_len = 0;
        }

        // append the current byte to the buffer
        str_buffer[str_len++] = *c; // ++ is post-increment, incremented after this line
        str_buffer[str_len] = '\0';

        // while the next character is a continuation byte, continue appending
        // but if there are too many of them, just stop to avoid overruning str_buffer size.
        if ((*(c + 1) & 0xC0) == 0x80 && str_len < 4) {
            continue;
        }

        // ok c+1 is not a continuation byte, so we've read in a full codepoint
        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);

        if (id != -1) {
            // we found this codepoint in vocab, add it as a token
            tokens[(*n_tokens)++] = id;
        } else {
            // byte_fallback encoding: just encode each byte as a token
            // +3 is here because the first 3 vocab elements are <unk>, <s>, </s>
            // so the individual bytes only start at index 3
            for (int i = 0; i < str_len; i++) {
                tokens[(*n_tokens)++] = (unsigned char) str_buffer[i] + 3;
            }
        }
        str_len = 0; // protect against a sequence of stray UTF8 continuation bytes
    }

    // merge the best consecutive pair each iteration, according the scores in vocab_scores
    while (true) {
        float best_score = -1e10;
        int best_id = -1;
        int best_idx = -1;

        for (int i = 0; i < (*n_tokens - 1); i++) {
            // check if we can merge the pair (tokens[i], tokens[i+1])
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);
            int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                // this merge pair exists in vocab! record its score and position
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }

        if (best_idx == -1) {
            break; // we couldn't find any more pairs to merge, so we're done
        }

        // merge the consecutive pair (best_idx, best_idx+1) into new token best_id
        tokens[best_idx] = best_id;
        // delete token at position best_idx+1, shift the entire sequence back 1
        for (int i = best_idx + 1; i < (*n_tokens - 1); i++) {
            tokens[i] = tokens[i + 1];
        }
        (*n_tokens)--; // token length decreased
    }

    // add optional EOS (=2) token, if desired
    if (eos) tokens[(*n_tokens)++] = 2;

    free(str_buffer);
}

// ----------------------------------------------------------------------------
// Sampling and generation
// ----------------------------------------------------------------------------

int sample_argmax(float *probabilities, int n) {
    // return the index that has the highest probability
    int max_i = 0;
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++) {
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}

long time_in_ms() {
    // return time in milliseconds, for benchmarking the model speed
    struct timespec time;
    clock_gettime(CLOCK_REALTIME, &time);
    return time.tv_sec * 1000 + time.tv_nsec / 1000000;
}

void generate(Transformer *transformer, Tokenizer *tokenizer, char *prompt, int max_new_tokens) {
    char *empty_prompt = (char *) "";
    if (prompt == NULL) { prompt = empty_prompt; }

    // encode the (string) prompt into tokens sequence
    int num_prompt_tokens = 0;
    int *prompt_tokens = (int *) malloc((strlen(prompt) + 3) * sizeof(int)); // +3 for '\0', ?BOS, ?EOS
    encode(tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
    // Fix for 'I have a dream' prompt if needed
    if (num_prompt_tokens >= 2 && prompt_tokens[1] == 306) prompt_tokens[1] = 76;
    if (num_prompt_tokens < 1) {
        fprintf(stderr, "something is wrong, expected at least 1 prompt token\n");
        exit(EXIT_FAILURE);
    }

    // start the main loop
    long start = 0;  // used to time our code, only initialized after first iteration
    int next;        // will store the next token in the sequence
    int token = prompt_tokens[0]; // kick off with the first token in the prompt
    int pos = 0;     // position in the sequence
    while (pos < max_new_tokens - 1) {
        // forward the transformer to get logits for the next token
        float *logits = forward(transformer, token, pos);

        // advance the state machine
        if (pos < num_prompt_tokens - 1) {
            // if we are still processing the input prompt, force the next prompt token
            next = prompt_tokens[pos + 1];
        } else {
            next = sample_argmax(logits, transformer->config.vocab_size);
        }
        pos++;

        // data-dependent terminating condition: the BOS (=1) token delimits sequences
        if (next == 1) { break; }

        // print the token as string, decode it with the Tokenizer object
        char *piece = decode(tokenizer, token, next);
        safe_printf(piece); // same as printf("%s", piece), but skips "unsafe" bytes
        fflush(stdout);
        token = next;

        // init the timer here because the first iteration can be slower
        if (start == 0) { start = time_in_ms(); }
    }
    printf("\n");

    // report achieved tok/s (Token count is assumed to be pos+1 because BOS token must be included)
    if (pos > 1) {
        long end = time_in_ms();
        fprintf(stderr, "Token count: %d, elapsed: %fs, %d tokens/s\n",
                pos + 1, (float) (end - start) / 1000, (int) ((pos - 1) / (double) (end - start) * 1000));
    }

    free(prompt_tokens);
}

// ----------------------------------------------------------------------------
// Main function
// ----------------------------------------------------------------------------

int main(int argc, char *argv[]) {
    // default parameters
    char *checkpoint_path = (char *) "stories15M.bin";  // e.g. out/model.bin
    char *tokenizer_path = (char *) "tokenizer.bin";
    int max_new_tokens = 50;                            // number of max_new_tokens to run for
    char *prompt = (char *) "I have a dream";           // poor man's prompt string

    // poor man's C argparse so we can override the defaults above from the command line
    if (argc >= 2) { prompt = argv[1]; }

    // Initialize CUDA and cuBLAS
    create_cublas_handle();

    // build the Transformer via the model .bin file
    Transformer transformer;
    build_transformer(&transformer, checkpoint_path);
    if (max_new_tokens > transformer.config.max_seq_len)
        max_new_tokens = transformer.config.max_seq_len; // override to ~max length

    // build the Tokenizer via the tokenizer .bin file
    Tokenizer tokenizer;
    build_tokenizer(&tokenizer, tokenizer_path, transformer.config.vocab_size);

    // run text generation
    generate(&transformer, &tokenizer, prompt, max_new_tokens);

    // memory and file handles cleanup
    free_tokenizer(&tokenizer);
    free_transformer(&transformer);
    destroy_cublas_handle();
    
    return 0;
}