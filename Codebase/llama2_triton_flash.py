# PARTLY AI GENERATED, Flash attention kernels and related parts are handwritten

import os
import time
import struct
import argparse
import math
import numpy as np
import torch
import triton
import triton.language as tl
from collections import defaultdict
from functools import wraps

# Global registry to track bandwidth measurements
bandwidth_stats = defaultdict(list)

def bandwidth_profiler(func_name=None, estimate_method="auto"):
    """
    Decorator to track bandwidth usage of functions
    
    Args:
        func_name: Name of the function for reporting (defaults to function name)
        estimate_method: How to estimate memory traffic ("auto", "tensor_size", "manual")
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Use function name if not specified
            name = func_name if func_name else func.__name__
            
            # Reset CUDA stats and synchronize before measurement
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            
            # Create CUDA events for precise timing
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            
            start_event.record()
            result = func(*args, **kwargs)
            end_event.record()
            
            # Make sure all operations are completed
            torch.cuda.synchronize()
            
            # Calculate elapsed time in seconds
            elapsed_ms = start_event.elapsed_time(end_event)
            elapsed_sec = elapsed_ms / 1000.0
            
            # Estimate memory traffic based on the function
            if name == "flash_attention":
                # For flash attention we know the memory access pattern
                q, key_cache, value_cache, pos, n_heads, n_kv_heads, head_size, seq_len = args
                bytes_per_elem = 4  # float32
                
                # Memory traffic: read Q + read KV + write output
                mem_traffic = bytes_per_elem * (
                    n_heads * head_size +                 # Q tensor
                    (pos+1) * n_kv_heads * head_size * 2 + # K and V tensors up to current pos
                    n_heads * head_size                   # Output tensor
                )
            elif name == "matmul":
                # For matmul we know the dimensions
                x, w, out_dim, in_dim = args
                bytes_per_elem = 4  # float32
                
                # Memory traffic: read matrices + write output
                mem_traffic = bytes_per_elem * (in_dim + in_dim * out_dim + out_dim)
            elif name == "rmsnorm" or name == "softmax":
                # For element-wise operations
                x = args[0]
                if isinstance(x, np.ndarray):
                    mem_traffic = 4 * (x.size * 2)  # read + write
                elif torch.is_tensor(x):
                    mem_traffic = 4 * (x.numel() * 2)
                else:
                    mem_traffic = 0
            else:
                # Generic estimate based on peak memory
                mem_traffic = torch.cuda.max_memory_allocated()
            
            # Calculate bandwidth in GB/s
            if elapsed_sec > 0:
                bandwidth = mem_traffic / (elapsed_sec * 1e9)  # GB/s
                bandwidth_stats[name].append(bandwidth)
                
                # Print current measurement
                print(f"{name} - Time: {elapsed_ms:.2f} ms, Est. Bandwidth: {bandwidth:.2f} GB/s")
            
            return result
        return wrapper
    return decorator

def print_bandwidth_summary():
    """Print summary statistics for all tracked bandwidths"""
    if not bandwidth_stats:
        print("No bandwidth measurements collected")
        return
    
    print("\n===== BANDWIDTH USAGE SUMMARY =====")
    print(f"{'Function':<20} {'Mean (GB/s)':<15} {'Min (GB/s)':<15} {'Max (GB/s)':<15} {'Calls':<10}")
    print("-" * 75)
    
    total_bw = 0
    total_count = 0
    
    for name, measurements in bandwidth_stats.items():
        if measurements:
            mean_bw = sum(measurements) / len(measurements)
            min_bw = min(measurements)
            max_bw = max(measurements)
            calls = len(measurements)
            
            print(f"{name:<20} {mean_bw:<15.2f} {min_bw:<15.2f} {max_bw:<15.2f} {calls:<10}")
            
            total_bw += mean_bw * calls
            total_count += calls
    
    if total_count > 0:
        overall_mean = total_bw / total_count
        print("-" * 75)
        print(f"Overall mean bandwidth: {overall_mean:.2f} GB/s\n")


# ----------------------------------------------------------------------------
# Triton kernels for core operations
# ----------------------------------------------------------------------------

@triton.jit
def softmax_kernel(
    output_ptr, input_ptr, n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Softmax kernel implementation"""
    # Compute block ID and offsets
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    
    # Load input values
    mask = tl.arange(0, BLOCK_SIZE) < n_elements - offset
    x = tl.load(input_ptr + offset + tl.arange(0, BLOCK_SIZE), mask=mask, other=-float('inf'))
    
    # Compute max for numerical stability
    max_x = tl.max(x, axis=0)
    
    # Apply exp and compute sum
    z = tl.exp(x - max_x)
    sum_z = tl.sum(z, axis=0)
    
    # Normalize
    output = z / sum_z
    
    # Store results
    tl.store(output_ptr + offset + tl.arange(0, BLOCK_SIZE), output, mask=mask)


@triton.jit
def rmsnorm_kernel(
    output_ptr, input_ptr, weight_ptr, size,
    BLOCK_SIZE: tl.constexpr,
):
    """RMSNorm kernel implementation"""
    # Compute block ID and offsets
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE
    
    # Load input values
    mask = tl.arange(0, BLOCK_SIZE) < size - offset
    x = tl.load(input_ptr + offset + tl.arange(0, BLOCK_SIZE), mask=mask)
    weight = tl.load(weight_ptr + offset + tl.arange(0, BLOCK_SIZE), mask=mask)
    
    # Compute sum of squares
    x_sq = x * x
    ss = tl.sum(x_sq, axis=0) / size
    ss = ss + 1e-5
    ss = 1.0 / tl.sqrt(ss)
    
    # Normalize and scale
    output = weight * (ss * x)
    
    # Store results
    tl.store(output_ptr + offset + tl.arange(0, BLOCK_SIZE), output, mask=mask)


@triton.jit
def matmul_kernel(
    output_ptr, a_ptr, b_ptr, M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Matrix multiplication kernel"""
    # Program ID
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    
    # Offsets
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    
    # Initialize accumulator
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    
    # Loop over k dimension
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
        
        # Load blocks from A and B
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        b_mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)
        
        a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :], mask=a_mask, other=0.0)
        b = tl.load(b_ptr + offs_k[:, None] * N + offs_n[None, :], mask=b_mask, other=0.0)
        
        # Accumulate
        acc += tl.dot(a, b)
    
    # Store the result
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(output_ptr + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask)


# Handwritten, AI help taken for index calculation
@triton.jit
def flash_attention_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr, out_ptr,
    pos, head_dim, n_heads, n_kv_heads, seq_len,
    BLOCK_SIZE: tl.constexpr,
):
    head_idx = tl.program_id(0)
    
    kv_head_idx = head_idx // (n_heads // n_kv_heads)
    
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < head_dim

    #query
    q = tl.load(q_ptr + head_idx * head_dim + offs, mask=mask, other=0.0)

    max_score = -float('inf')
    exp_sum = 0.0
    weighted_value_sum = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    for t in range(pos + 1):
        k = tl.load(k_cache_ptr + t * n_kv_heads * head_dim + kv_head_idx * head_dim + offs, 
                   mask=mask, other=0.0)
        score = tl.sum(q * k * mask.to(tl.float32)) / tl.sqrt(1.0 * head_dim)

        old_max = max_score
        max_score = tl.maximum(max_score, score)
        scale_factor = tl.exp(old_max - max_score)
        
        v = tl.load(v_cache_ptr + t * n_kv_heads * head_dim + kv_head_idx * head_dim + offs,
                   mask=mask, other=0.0)

        exp_sum = exp_sum * scale_factor + tl.exp(score - max_score)
        weighted_value_sum = weighted_value_sum * scale_factor + v * tl.exp(score - max_score)

    output = weighted_value_sum / exp_sum
    tl.store(out_ptr + head_idx * head_dim + offs, output, mask=mask)

# ----------------------------------------------------------------------------
# Helper functions to invoke the Triton kernels
# ----------------------------------------------------------------------------

@bandwidth_profiler("softmax")
def softmax(x):
    """Apply softmax operation on input tensor x"""
    x_tensor = torch.tensor(x, dtype=torch.float32, device='cuda')
    output = torch.empty_like(x_tensor)
    n_elements = x_tensor.numel()
    
    # Launch kernel with appropriate grid
    grid = (triton.cdiv(n_elements, 512),)
    softmax_kernel[grid](output, x_tensor, n_elements, BLOCK_SIZE=512)
    
    return output.cpu().numpy()


@bandwidth_profiler("rmsnorm")
def rmsnorm(x, weight):
    """Apply RMSNorm operation on input tensor x with given weights"""
    x_tensor = torch.tensor(x, dtype=torch.float32, device='cuda')
    weight_tensor = torch.tensor(weight, dtype=torch.float32, device='cuda')
    output = torch.empty_like(x_tensor)
    size = x_tensor.numel()

    grid = (triton.cdiv(size, 512),)
    rmsnorm_kernel[grid](output, x_tensor, weight_tensor, size, BLOCK_SIZE=512)
    
    return output.cpu().numpy()

@bandwidth_profiler("matmul")
def matmul(x, w, out_dim, in_dim):
    """Matrix multiplication: W (out_dim, in_dim) @ x (in_dim,) -> output (out_dim,)"""
    x_tensor = torch.tensor(x, dtype=torch.float32, device='cuda').reshape(1, in_dim)
    w_tensor = torch.tensor(w, dtype=torch.float32, device='cuda').reshape(out_dim, in_dim)
    output = torch.empty((1, out_dim), dtype=torch.float32, device='cuda')
    
    # Determine optimal block sizes based on dimensions
    BLOCK_M, BLOCK_N, BLOCK_K = 16, 16, 16
    grid = (triton.cdiv(1, BLOCK_M), triton.cdiv(out_dim, BLOCK_N))
    matmul_kernel[grid](output, x_tensor, w_tensor, 1, out_dim, in_dim, BLOCK_M, BLOCK_N, BLOCK_K)
    
    return output.cpu().numpy().reshape(out_dim)


@bandwidth_profiler("flash_attention")
def flash_attention(q, key_cache, value_cache, pos, n_heads, n_kv_heads, head_size, seq_len):
    # Convert to CUDA tensors
    q_tensor = torch.tensor(q, dtype=torch.float32, device='cuda')
    k_tensor = torch.tensor(key_cache[:pos+1], dtype=torch.float32, device='cuda')
    v_tensor = torch.tensor(value_cache[:pos+1], dtype=torch.float32, device='cuda')
    
    # Calculate theoretical memory access
    bytes_per_element = 4  # float32
    input_elements = q_tensor.numel() + k_tensor.numel() + v_tensor.numel()
    output_elements = q_tensor.numel()
    theoretical_bytes = (input_elements + output_elements) * bytes_per_element
    
    # Allocate output tensor
    output = torch.empty_like(q_tensor)
    
    # Find the next power of 2
    block_size = 1
    while block_size < head_size:
        block_size *= 2
    BLOCK_SIZE = min(256, block_size)
    
    # Launch kernel
    grid = (n_heads,)
    flash_attention_kernel[grid](
        q_tensor, k_tensor, v_tensor, output,
        pos, head_size, n_heads, n_kv_heads, seq_len,
        BLOCK_SIZE=BLOCK_SIZE
    )
    
    result = output.cpu().numpy()
    
    return result
# ----------------------------------------------------------------------------
# Transformer model
# ----------------------------------------------------------------------------

class Config:
    def __init__(self):
        self.dim = 0
        self.hidden_dim = 0
        self.n_layers = 0
        self.n_heads = 0
        self.n_kv_heads = 0
        self.vocab_size = 0
        self.seq_len = 0


class TransformerWeights:
    def __init__(self):
        self.token_embedding_table = None
        self.rms_att_weight = None
        self.rms_ffn_weight = None
        self.wq = None
        self.wk = None
        self.wv = None
        self.wo = None
        self.w1 = None
        self.w2 = None
        self.w3 = None
        self.rms_final_weight = None
        self.wcls = None


class RunState:
    def __init__(self, config):
        self.x = np.zeros(config.dim, dtype=np.float32)
        self.xb = np.zeros(config.dim, dtype=np.float32)
        self.xb2 = np.zeros(config.dim, dtype=np.float32)
        self.hb = np.zeros(config.hidden_dim, dtype=np.float32)
        self.hb2 = np.zeros(config.hidden_dim, dtype=np.float32)
        self.q = np.zeros(config.dim, dtype=np.float32)
        self.k = None
        self.v = None

        # Compute dimensions for KV cache
        kv_dim = (config.dim * config.n_kv_heads) // config.n_heads
        self.key_cache = np.zeros((config.n_layers, config.seq_len, kv_dim), dtype=np.float32)
        self.value_cache = np.zeros((config.n_layers, config.seq_len, kv_dim), dtype=np.float32)
        self.att = np.zeros((config.n_heads, config.seq_len), dtype=np.float32)
        self.logits = np.zeros(config.vocab_size, dtype=np.float32)


class Transformer:
    def __init__(self, checkpoint_path):
        self.config = Config()
        self.weights = TransformerWeights()
        self.state = None
        self.data = None
        self.file_size = 0
        self.build_transformer(checkpoint_path)
    
    def build_transformer(self, checkpoint_path):
        self.read_checkpoint(checkpoint_path)
        self.state = RunState(self.config)

    def read_checkpoint(self, checkpoint_path):
        with open(checkpoint_path, 'rb') as f:
            config_data = f.read(struct.calcsize('iiiiiii'))
            dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = struct.unpack('iiiiiii', config_data)
            
            self.config.dim = dim
            self.config.hidden_dim = hidden_dim
            self.config.n_layers = n_layers
            self.config.n_heads = n_heads
            self.config.n_kv_heads = n_kv_heads
            self.config.vocab_size = abs(vocab_size)
            self.config.seq_len = seq_len
            
            shared_weights = vocab_size > 0

            f.seek(0, os.SEEK_END)
            self.file_size = f.tell()
            f.seek(struct.calcsize('iiiiiii'), os.SEEK_SET)

            data_size = (self.file_size - struct.calcsize('iiiiiii')) // 4  # 4 bytes per float
            self.data = np.fromfile(f, dtype=np.float32, count=data_size)
            self.memory_map_weights(shared_weights)
    
    def memory_map_weights(self, shared_weights):
        p = self.config
        head_size = p.dim // p.n_heads
        
        ptr = 0
        
        # Token embedding table
        self.weights.token_embedding_table = self.data[ptr:ptr + p.vocab_size * p.dim].reshape(p.vocab_size, p.dim)
        ptr += p.vocab_size * p.dim
        
        # RMS attention weight
        self.weights.rms_att_weight = self.data[ptr:ptr + p.n_layers * p.dim].reshape(p.n_layers, p.dim)
        ptr += p.n_layers * p.dim
        
        # Query weights
        self.weights.wq = self.data[ptr:ptr + p.n_layers * p.dim * (p.n_heads * head_size)].reshape(p.n_layers, p.dim, p.n_heads * head_size)
        ptr += p.n_layers * p.dim * (p.n_heads * head_size)
        
        # Key weights
        self.weights.wk = self.data[ptr:ptr + p.n_layers * p.dim * (p.n_kv_heads * head_size)].reshape(p.n_layers, p.dim, p.n_kv_heads * head_size)
        ptr += p.n_layers * p.dim * (p.n_kv_heads * head_size)
        
        # Value weights
        self.weights.wv = self.data[ptr:ptr + p.n_layers * p.dim * (p.n_kv_heads * head_size)].reshape(p.n_layers, p.dim, p.n_kv_heads * head_size)
        ptr += p.n_layers * p.dim * (p.n_kv_heads * head_size)
        
        # Output weights
        self.weights.wo = self.data[ptr:ptr + p.n_layers * (p.n_heads * head_size) * p.dim].reshape(p.n_layers, p.n_heads * head_size, p.dim)
        ptr += p.n_layers * (p.n_heads * head_size) * p.dim
        
        # RMS FFN weight
        self.weights.rms_ffn_weight = self.data[ptr:ptr + p.n_layers * p.dim].reshape(p.n_layers, p.dim)
        ptr += p.n_layers * p.dim
        
        # FFN weights
        self.weights.w1 = self.data[ptr:ptr + p.n_layers * p.dim * p.hidden_dim].reshape(p.n_layers, p.dim, p.hidden_dim)
        ptr += p.n_layers * p.dim * p.hidden_dim
        
        self.weights.w2 = self.data[ptr:ptr + p.n_layers * p.hidden_dim * p.dim].reshape(p.n_layers, p.hidden_dim, p.dim)
        ptr += p.n_layers * p.hidden_dim * p.dim
        
        self.weights.w3 = self.data[ptr:ptr + p.n_layers * p.dim * p.hidden_dim].reshape(p.n_layers, p.dim, p.hidden_dim)
        ptr += p.n_layers * p.dim * p.hidden_dim
        
        # Final RMS norm weight
        self.weights.rms_final_weight = self.data[ptr:ptr + p.dim]
        ptr += p.dim
        
        # Skip frequency tables used for RoPE
        ptr += p.seq_len * head_size
        
        # Classifier weight (may be shared with token embeddings)
        if shared_weights:
            self.weights.wcls = self.weights.token_embedding_table
        else:
            self.weights.wcls = self.data[ptr:]
    
    def forward(self, token, pos):
        # Convenience variables
        p = self.config
        w = self.weights
        s = self.state
        dim = p.dim
        kv_dim = (p.dim * p.n_kv_heads) // p.n_heads
        hidden_dim = p.hidden_dim
        head_size = dim // p.n_heads
        
        # Copy token embedding into x
        s.x = w.token_embedding_table[token].copy()
        
        # Forward all layers
        for l in range(p.n_layers):
            # Attention rmsnorm
            s.xb = rmsnorm(s.x, w.rms_att_weight[l])
            
            # Set up key and value pointers to the KV cache
            loff = l * p.seq_len * kv_dim
            s.k = s.key_cache[l, pos, :]
            s.v = s.value_cache[l, pos, :]
            
            # QKV matmuls
            s.q = matmul(s.xb, w.wq[l].reshape(-1), dim, dim)
            s.k = matmul(s.xb, w.wk[l].reshape(-1), kv_dim, dim)
            s.v = matmul(s.xb, w.wv[l].reshape(-1), kv_dim, dim)
            
            # Store key and value in the cache
            s.key_cache[l, pos, :] = s.k
            s.value_cache[l, pos, :] = s.v
            
            # RoPE relative positional encoding
            for i in range(0, dim, 2):
                head_dim = i % head_size
                freq = 1.0 / (10000.0 ** (head_dim / head_size))
                val = pos * freq
                fcr = math.cos(val)
                fci = math.sin(val)
                
                # Determine if we rotate q and k or just q
                rotn = 2 if i < kv_dim else 1
                
                for v in range(rotn):
                    vec = s.q if v == 0 else s.k
                    v0 = vec[i]
                    v1 = vec[i+1]
                    vec[i] = v0 * fcr - v1 * fci
                    vec[i+1] = v0 * fci + v1 * fcr
                        
            s.xb = flash_attention(s.q, s.key_cache[l, :, :], s.value_cache[l, :, :], 
                        pos, p.n_heads, p.n_kv_heads, head_size, p.seq_len)
            
            # Final matmul for attention output
            s.xb2 = matmul(s.xb, w.wo[l].reshape(-1), dim, dim)
            
            # Residual connection
            s.x += s.xb2
            
            # FFN rmsnorm
            s.xb = rmsnorm(s.x, w.rms_ffn_weight[l])
            
            # FFN
            s.hb = matmul(s.xb, w.w1[l].reshape(-1), hidden_dim, dim)
            s.hb2 = matmul(s.xb, w.w3[l].reshape(-1), hidden_dim, dim)
            
            # SwiGLU non-linearity
            for i in range(hidden_dim):
                val = s.hb[i]
                # silu(x) = x * sigmoid(x)
                val *= (1.0 / (1.0 + math.exp(-val)))
                # Multiply with w3 output
                val *= s.hb2[i]
                s.hb[i] = val
            
            # Final matmul for FFN output
            s.xb = matmul(s.hb, w.w2[l].reshape(-1), dim, hidden_dim)
            
            # Residual connection
            s.x += s.xb
        
        # Final rmsnorm
        s.x = rmsnorm(s.x, w.rms_final_weight)
        
        # Classifier into logits
        s.logits = matmul(s.x, w.wcls.reshape(-1), p.vocab_size, dim)
        
        return s.logits


# ----------------------------------------------------------------------------
# Tokenizer
# ----------------------------------------------------------------------------

class TokenIndex:
    def __init__(self, str_val="", id_val=0):
        self.str = str_val
        self.id = id_val


class Tokenizer:
    def __init__(self, tokenizer_path, vocab_size):
        self.vocab = [""] * vocab_size
        self.vocab_scores = np.zeros(vocab_size, dtype=np.float32)
        self.sorted_vocab = None
        self.vocab_size = vocab_size
        self.max_token_length = 0
        self.byte_pieces = [bytes([i]).decode('latin1', errors='ignore') for i in range(256)]
        self.build_tokenizer(tokenizer_path)
    
    def build_tokenizer(self, tokenizer_path):
        with open(tokenizer_path, 'rb') as file:
            # Read max token length
            self.max_token_length = struct.unpack('i', file.read(4))[0]
            
            # Read vocabulary
            for i in range(self.vocab_size):
                score = struct.unpack('f', file.read(4))[0]
                self.vocab_scores[i] = score
                
                str_len = struct.unpack('i', file.read(4))[0]
                str_bytes = file.read(str_len)
                self.vocab[i] = str_bytes.decode('utf-8', errors='ignore')
    
    def decode(self, prev_token, token):
        piece = self.vocab[token]
        
        # Strip leading whitespace after BOS token
        if prev_token == 1 and piece[0] == ' ':
            piece = piece[1:]
        
        # Handle raw byte tokens
        import re
        byte_match = re.match(r'<0x([0-9A-F]{2})>', piece)
        if byte_match:
            byte_val = int(byte_match.group(1), 16)
            piece = self.byte_pieces[byte_val]
        
        return piece
    
    def str_lookup(self, str_val):
        # Initialize sorted_vocab if needed
        if self.sorted_vocab is None:
            self.sorted_vocab = [TokenIndex(self.vocab[i], i) for i in range(self.vocab_size)]
            self.sorted_vocab.sort(key=lambda x: x.str)
        
        # Binary search
        left, right = 0, len(self.sorted_vocab) - 1
        while left <= right:
            mid = (left + right) // 2
            if self.sorted_vocab[mid].str == str_val:
                return self.sorted_vocab[mid].id
            elif self.sorted_vocab[mid].str < str_val:
                left = mid + 1
            else:
                right = mid - 1
        
        return -1
    
    def encode(self, text, bos, eos):
        if text is None:
            raise ValueError("Cannot encode NULL text")
        
        # Initialize sorted_vocab if needed
        if self.sorted_vocab is None:
            self.sorted_vocab = [TokenIndex(self.vocab[i], i) for i in range(self.vocab_size)]
            self.sorted_vocab.sort(key=lambda x: x.str)
        
        # Create buffer for merges
        tokens = []
        
        # Add optional BOS token
        if bos:
            tokens.append(1)
        
        # Add dummy prefix if text is not empty
        if text:
            dummy_prefix = self.str_lookup(" ")
            tokens.append(dummy_prefix)
        
        # Process input text
        i = 0
        while i < len(text):
            # Handle UTF-8 encoding
            str_buffer = ""
            c = text[i]
            str_buffer += c
            i += 1
            
            # Collect continuation bytes for UTF-8
            while i < len(text) and ord(text[i]) & 0xC0 == 0x80 and len(str_buffer.encode('utf-8')) < 4:
                str_buffer += text[i]
                i += 1
            
            # Look up the token
            id_val = self.str_lookup(str_buffer)
            
            if id_val != -1:
                tokens.append(id_val)
            else:
                # Byte fallback: encode each byte separately
                for b in str_buffer.encode('utf-8'):
                    tokens.append(b + 3)  # +3 because first 3 are special tokens
        
        # Merge tokens according to scores
        while True:
            best_score = -1e10
            best_id = -1
            best_idx = -1
            
            for i in range(len(tokens) - 1):
                # Check if we can merge the pair
                merged = self.vocab[tokens[i]] + self.vocab[tokens[i+1]]
                id_val = self.str_lookup(merged)
                
                if id_val != -1 and self.vocab_scores[id_val] > best_score:
                    best_score = self.vocab_scores[id_val]
                    best_id = id_val
                    best_idx = i
            
            if best_idx == -1:
                break  # No more pairs to merge
            
            # Merge the pair
            tokens[best_idx] = best_id
            tokens.pop(best_idx + 1)
        
        # Add optional EOS token
        if eos:
            tokens.append(2)
        
        return tokens


# ----------------------------------------------------------------------------
# Sampler
# ----------------------------------------------------------------------------

class Sampler:
    def __init__(self, vocab_size, temperature=1.0, topp=0.9, seed=None):
        self.vocab_size = vocab_size
        self.temperature = temperature
        self.topp = topp
        self.rng_state = np.random.RandomState(seed if seed is not None else int(time.time()))
    
    def sample_argmax(self, probabilities):
        return np.argmax(probabilities)
    
    def sample_mult(self, probabilities, coin):
        cdf = 0.0
        for i in range(len(probabilities)):
            cdf += probabilities[i]
            if coin < cdf:
                return i
        return len(probabilities) - 1
    
    def sample_topp(self, probabilities, topp, coin):
        # Create and sort probindex
        probindex = [(probabilities[i], i) for i in range(len(probabilities))]
        probindex.sort(reverse=True)
        
        # Truncate the list where cumulative probability exceeds topp
        cumulative_prob = 0.0
        last_idx = len(probindex) - 1
        for i, (prob, _) in enumerate(probindex):
            cumulative_prob += prob
            if cumulative_prob > topp:
                last_idx = i
                break
        
        # Sample from the truncated list
        r = coin * cumulative_prob
        cdf = 0.0
        for i in range(last_idx + 1):
            prob, idx = probindex[i]
            cdf += prob
            if r < cdf:
                return idx
        
        return probindex[last_idx][1]
    
    def sample(self, logits):
        """Sample a token based on logits"""
        if self.temperature == 0.0:
            # Greedy sampling
            return self.sample_argmax(logits)
        else:
            # Apply temperature and softmax
            logits = logits / self.temperature
            probs = np.exp(logits - np.max(logits))
            probs = probs / np.sum(probs)
            
            # Sample from the distribution
            coin = self.rng_state.random()
            if self.topp <= 0 or self.topp >= 1:
                return self.sample_mult(probs, coin)
            else:
                return self.sample_topp(probs, self.topp, coin)


# ----------------------------------------------------------------------------
# Generation functions
# ----------------------------------------------------------------------------

def generate(transformer, tokenizer, sampler, prompt=None, steps=100):
    prompt = prompt or ""
    
    # Encode the prompt
    prompt_tokens = tokenizer.encode(prompt, True, False)
    
    # Start the main loop
    start = 0
    pos = 0
    token = prompt_tokens[0]
    
    while pos < steps:
        # Forward the transformer
        logits = transformer.forward(token, pos)
        
        # Determine next token
        if pos < len(prompt_tokens) - 1:
            # Force the next token from prompt
            next_token = prompt_tokens[pos + 1]
        else:
            # Sample the next token
            next_token = sampler.sample(logits)
        
        pos += 1
        
        # End condition: BOS token
        if next_token == 1:
            break
        
        # Print the token
        piece = tokenizer.decode(token, next_token)
        print(piece, end='', flush=True)
        token = next_token
        
        # Start the timer after first token
        if start == 0:
            start = time.time()
    
    print()
    
    # Report speed
    if pos > 1 and start > 0:
        end = time.time()
        print(f"Speed: {(pos-1)/(end-start):.2f} tokens/second")


def chat(transformer, tokenizer, sampler, user_prompt=None, system_prompt=None, steps=512):
    # Prepare buffers
    system_prompt = system_prompt or ""
    user_prompt = user_prompt or ""
    
    # Start the main loop
    user_turn = True
    pos = 0
    
    while pos < steps:
        if user_turn:
            # Handle system prompt at position 0
            if pos == 0:
                if not system_prompt:
                    system_prompt = input("Enter system prompt (optional): ")
            
            # Get user prompt
            if pos == 0 and user_prompt:
                current_prompt = user_prompt
            else:
                current_prompt = input("User: ")
            
            # Render prompts into Llama 2 Chat schema
            if pos == 0 and system_prompt:
                rendered_prompt = f"[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{current_prompt} [/INST]"
            else:
                rendered_prompt = f"[INST] {current_prompt} [/INST]"
            
            # Encode prompt
            prompt_tokens = tokenizer.encode(rendered_prompt, True, False)
            user_idx = 0
            user_turn = False
            print("Assistant: ", end='', flush=True)
        
        # Determine the token to pass to the transformer
        if user_idx < len(prompt_tokens):
            token = prompt_tokens[user_idx]
            user_idx += 1
        else:
            token = next_token
        
        # EOS token ends Assistant's turn
        if token == 2:
            user_turn = True
        
        # Forward the transformer
        logits = transformer.forward(token, pos)
        next_token = sampler.sample(logits)
        pos += 1
        
        if user_idx >= len(prompt_tokens) and next_token != 2:
            # Print Assistant's response
            piece = tokenizer.decode(token, next_token)
            print(piece, end='', flush=True)
        
        if next_token == 2:
            print()


# ----------------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Run Llama 2 inference using Triton')
    parser.add_argument('checkpoint', type=str, help='Path to model checkpoint')
    parser.add_argument('-t', '--temperature', type=float, default=1.0, help='Sampling temperature')
    parser.add_argument('-p', '--topp', type=float, default=0.9, help='Top-p sampling threshold')
    parser.add_argument('-s', '--seed', type=int, default=None, help='Random seed')
    parser.add_argument('-n', '--steps', type=int, default=256, help='Maximum number of steps')
    parser.add_argument('-i', '--input', type=str, default=None, help='Input prompt')
    parser.add_argument('-z', '--tokenizer', type=str, default='tokenizer.bin', help='Path to tokenizer')
    parser.add_argument('-m', '--mode', type=str, default='generate', choices=['generate', 'chat'], help='Mode: generate or chat')
    parser.add_argument('-y', '--system', type=str, default=None, help='System prompt for chat mode')
    parser.add_argument('--bandwidth', action='store_true', help='Track bandwidth usage', default=True)

    args = parser.parse_args()
    
    print("Initializing model...")
    transformer = Transformer(args.checkpoint)

    print("Model configuration:")
    print(transformer.config.__dict__)
    
    print("Initializing tokenizer...")
    tokenizer = Tokenizer(args.tokenizer, transformer.config.vocab_size)
    
    print("Initializing sampler...")
    sampler = Sampler(transformer.config.vocab_size, args.temperature, args.topp, args.seed)

    if args.mode == 'generate':
        generate(transformer, tokenizer, sampler, args.input, args.steps)
    else:
        chat(transformer, tokenizer, sampler, args.input, args.system, args.steps)

    if args.bandwidth:
        print_bandwidth_summary()

if __name__ == '__main__':
    main()