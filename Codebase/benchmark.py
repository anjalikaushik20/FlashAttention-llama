# NOTE: This script is AI generated and is solely used for benchmarking purposes.

import os
import time
import argparse
import numpy as np
import torch
import triton
import matplotlib.pyplot as plt
from collections import defaultdict
from tqdm import tqdm
import pandas as pd
import seaborn as sns

# Import the flash attention implementation from our llama2_triton_flash.py
from llama2_triton_flash import flash_attention
from llama2_triton_flash import bandwidth_stats, print_bandwidth_summary

# -----------------------------------------------------------------------
# Traditional attention implementation for comparison
# -----------------------------------------------------------------------
def standard_attention(q, key_cache, value_cache, pos, n_heads, n_kv_heads, head_size, seq_len):
    """Standard attention implementation (less memory efficient)"""
    # Convert to CUDA tensors
    q_tensor = torch.tensor(q, dtype=torch.float32, device='cuda')
    k_tensor = torch.tensor(key_cache[:pos+1], dtype=torch.float32, device='cuda')
    v_tensor = torch.tensor(value_cache[:pos+1], dtype=torch.float32, device='cuda')
    
    # Calculate sizes
    batch_size = 1
    seq_length = pos + 1
    q_len = 1  # Single token query in autoregressive generation
    
    # Reshape for batched attention calculation
    q_reshaped = q_tensor.view(batch_size, n_heads, head_size)
    
    # For grouped attention, expand kv_heads to match query heads
    head_mapping = torch.arange(n_heads, device='cuda') // (n_heads // n_kv_heads)
    k_reshaped = k_tensor.view(seq_length, n_kv_heads, head_size)
    v_reshaped = v_tensor.view(seq_length, n_kv_heads, head_size)
    
    # Calculate attention scores - less efficient with explicit storage
    # Shape: [batch_size, n_heads, q_len, seq_length]
    scores = torch.zeros((batch_size, n_heads, q_len, seq_length), device='cuda')
    for h in range(n_heads):
        kv_h = head_mapping[h]
        for t in range(seq_length):
            # Compute dot product between q and k
            scores[0, h, 0, t] = torch.sum(q_reshaped[0, h] * k_reshaped[t, kv_h]) / (head_size ** 0.5)

    # Apply softmax along sequence dimension
    attention_weights = torch.softmax(scores, dim=-1)
    
    # Apply attention weights to values
    # Shape: [batch_size, n_heads, q_len, head_size]
    weighted_sum = torch.zeros((batch_size, n_heads, q_len, head_size), device='cuda')
    for h in range(n_heads):
        kv_h = head_mapping[h]
        for t in range(seq_length):
            weight = attention_weights[0, h, 0, t]
            weighted_sum[0, h, 0] += weight * v_reshaped[t, kv_h]
    
    # Reshape to original dimensions
    output = weighted_sum.view(batch_size * n_heads * head_size)
    
    return output.cpu().numpy()

# -----------------------------------------------------------------------
# Benchmarking utilities
# -----------------------------------------------------------------------
def measure_attention(attention_fn, seq_len, n_heads=32, n_kv_heads=8, head_dim=64, trials=3):
    """Measure performance of an attention implementation"""
    # Initialize test data
    q = np.random.normal(0, 0.5, size=(n_heads * head_dim)).astype(np.float32)
    key_cache = np.random.normal(0, 0.5, size=(seq_len, n_kv_heads * head_dim)).astype(np.float32)
    value_cache = np.random.normal(0, 0.5, size=(seq_len, n_kv_heads * head_dim)).astype(np.float32)
    
    # Warmup
    _ = attention_fn(q, key_cache, value_cache, seq_len-1, n_heads, n_kv_heads, head_dim, seq_len)
    torch.cuda.synchronize()
    
    # Measurement with events
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    # Reset peak memory stats
    torch.cuda.reset_peak_memory_stats()
    start_memory = torch.cuda.memory_allocated()
    
    times = []
    for _ in range(trials):
        start_event.record()
        _ = attention_fn(q, key_cache, value_cache, seq_len-1, n_heads, n_kv_heads, head_dim, seq_len)
        end_event.record()
        torch.cuda.synchronize()
        times.append(start_event.elapsed_time(end_event))
    
    end_memory = torch.cuda.max_memory_allocated()
    memory_used = (end_memory - start_memory) / 1024 / 1024  # MB
    
    # Calculate theoretical memory traffic
    bytes_per_element = 4  # float32
    
    # Standard attention memory access pattern
    std_mem_traffic = bytes_per_element * (
        n_heads * head_dim +                      # Read query
        seq_len * n_kv_heads * head_dim * 2 +    # Read keys and values
        seq_len * n_heads +                      # Read/write attention weights
        n_heads * head_dim                       # Write output
    )
    
    # Flash attention memory access pattern (optimized)
    flash_mem_traffic = bytes_per_element * (
        n_heads * head_dim +                      # Read query
        seq_len * n_kv_heads * head_dim * 2 +    # Read keys and values
        n_heads * head_dim                       # Write output
    )
    
    avg_time_ms = sum(times) / len(times)
    
    # Extract bandwidth from our global stats if this is our flash attention function
    if attention_fn.__name__ == 'attention' and 'attention' in bandwidth_stats:
        bandwidth = bandwidth_stats['attention'][-1]
    else:
        # Estimate for standard attention
        bandwidth = std_mem_traffic / (avg_time_ms / 1000 * 1e9)  # GB/s

    # Calculate arithmetic intensity (ops per byte)
    # Each attention calculation requires: 
    # - 2*head_dim FLOPs for each query-key dot product 
    # - seq_len FLOPs for softmax
    # - 2*head_dim FLOPs for each value weighting
    flops = n_heads * (
        seq_len * (2 * head_dim) +  # query-key dot product
        seq_len +                   # softmax operations
        seq_len * (2 * head_dim)    # value weighting
    )
    
    arithmetic_intensity = flops / (
        std_mem_traffic if attention_fn.__name__ != 'attention' else flash_mem_traffic
    )
    
    return {
        'time_ms': avg_time_ms,
        'memory_mb': memory_used,
        'bandwidth_gbps': bandwidth,
        'theoretical_mem_traffic': std_mem_traffic if attention_fn.__name__ != 'attention' else flash_mem_traffic,
        'arithmetic_intensity': arithmetic_intensity
    }

def benchmark_attention_comparison(seq_lens=None, head_dims=None, trials=3):
    """Compare flash attention vs standard attention across sequence lengths"""
    if seq_lens is None:
        seq_lens = [32, 64, 128, 256, 512, 1024]
        
    if head_dims is None:
        head_dims = [64]  # Default head dimension
    
    results = []
    
    for head_dim in head_dims:
        for seq_len in tqdm(seq_lens, desc=f"Benchmarking (head_dim={head_dim})"):
            # Standard attention measurement
            std_metrics = measure_attention(standard_attention, seq_len, head_dim=head_dim, trials=trials)
            
            # Flash attention measurement
            flash_metrics = measure_attention(flash_attention, seq_len, head_dim=head_dim, trials=trials)
            
            # Calculate improvements
            speedup = std_metrics['time_ms'] / flash_metrics['time_ms']
            memory_reduction = std_metrics['memory_mb'] / max(0.1, flash_metrics['memory_mb'])  # Avoid div by zero
            bandwidth_improvement = flash_metrics['bandwidth_gbps'] / max(0.1, std_metrics['bandwidth_gbps'])
            efficiency_improvement = flash_metrics['arithmetic_intensity'] / std_metrics['arithmetic_intensity']
            
            results.append({
                'seq_len': seq_len,
                'head_dim': head_dim,
                'std_time_ms': std_metrics['time_ms'],
                'flash_time_ms': flash_metrics['time_ms'],
                'std_memory_mb': std_metrics['memory_mb'],
                'flash_memory_mb': flash_metrics['memory_mb'],
                'std_bandwidth_gbps': std_metrics['bandwidth_gbps'],
                'flash_bandwidth_gbps': flash_metrics['bandwidth_gbps'],
                'std_arithmetic_intensity': std_metrics['arithmetic_intensity'],
                'flash_arithmetic_intensity': flash_metrics['arithmetic_intensity'],
                'speedup': speedup,
                'memory_reduction': memory_reduction,
                'bandwidth_improvement': bandwidth_improvement,
                'efficiency_improvement': efficiency_improvement
            })
    
    return pd.DataFrame(results)

# -----------------------------------------------------------------------
# Visualization functions
# -----------------------------------------------------------------------
def plot_comparison_metrics(results, save_dir=None):
    """Generate plots comparing flash attention with standard attention"""
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # Set up the style
    sns.set(style="whitegrid")
    plt.rcParams.update({'font.size': 14})
    
    metrics = [
        ('time_ms', 'Execution Time (ms)', 'lower'),
        ('memory_mb', 'Memory Usage (MB)', 'lower'),
        ('bandwidth_gbps', 'Memory Bandwidth (GB/s)', 'higher'),
        ('arithmetic_intensity', 'Arithmetic Intensity (FLOPS/byte)', 'higher')
    ]
    
    # Plot each metric
    for metric, title, better in metrics:
        plt.figure(figsize=(12, 8))
        
        std_col = f'std_{metric}'
        flash_col = f'flash_{metric}'
        
        for head_dim in results['head_dim'].unique():
            df_hd = results[results['head_dim'] == head_dim]
            plt.plot(df_hd['seq_len'], df_hd[std_col], 'o-', label=f'Standard (head_dim={head_dim})')
            plt.plot(df_hd['seq_len'], df_hd[flash_col], 's-', label=f'Flash (head_dim={head_dim})')
        
        plt.xscale('log', base=2)
        if better == 'lower':
            plt.yscale('log')
        
        plt.xlabel('Sequence Length')
        plt.ylabel(title)
        plt.title(f'{title} vs Sequence Length')
        plt.legend()
        plt.grid(True)
        
        if save_dir:
            plt.savefig(os.path.join(save_dir, f"{metric}_comparison.png"), dpi=300, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
    
    # Plot improvement factors
    improvements = [
        ('speedup', 'Speedup Factor (×)'),
        ('memory_reduction', 'Memory Reduction Factor (×)'),
        ('bandwidth_improvement', 'Bandwidth Improvement (×)'),
        ('efficiency_improvement', 'Efficiency Improvement (×)')
    ]
    
    plt.figure(figsize=(12, 8))
    
    for imp, title in improvements:
        for head_dim in results['head_dim'].unique():
            df_hd = results[results['head_dim'] == head_dim]
            plt.plot(df_hd['seq_len'], df_hd[imp], 'o-', label=f'{title} (head_dim={head_dim})')
    
    plt.xscale('log', base=2)
    plt.yscale('log')
    plt.xlabel('Sequence Length')
    plt.ylabel('Improvement Factor (×)')
    plt.title('Flash Attention Improvement Factors')
    plt.legend()
    plt.grid(True)
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, "improvement_factors.png"), dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()
    
    # Create a roofline model plot
    plt.figure(figsize=(12, 8))
    max_bandwidth = results['flash_bandwidth_gbps'].max()
    
    # Plot theoretical roofline
    x = np.logspace(-2, 4, 100)
    y = np.minimum(x * max_bandwidth, max_bandwidth * 100)  # Assuming compute bound at 100 FLOPS/byte
    plt.loglog(x, y, 'k-', label='Theoretical Roofline')
    
    # Plot data points
    for head_dim in results['head_dim'].unique():
        df_hd = results[results['head_dim'] == head_dim]
        plt.scatter(df_hd['std_arithmetic_intensity'], df_hd['std_bandwidth_gbps'], 
                   marker='o', s=100, label=f'Standard (head_dim={head_dim})')
        plt.scatter(df_hd['flash_arithmetic_intensity'], df_hd['flash_bandwidth_gbps'], 
                   marker='s', s=100, label=f'Flash (head_dim={head_dim})')
    
    plt.xlabel('Arithmetic Intensity (FLOPS/byte)')
    plt.ylabel('Bandwidth (GB/s)')
    plt.title('Roofline Model: Flash vs Standard Attention')
    plt.legend()
    plt.grid(True)
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, "roofline_model.png"), dpi=300, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()

def display_summary_table(results):
    """Create a summary table with key metrics"""
    # Group by sequence length and calculate means
    summary = results.groupby('seq_len').agg({
        'speedup': 'mean',
        'memory_reduction': 'mean',
        'bandwidth_improvement': 'mean',
        'efficiency_improvement': 'mean'
    }).reset_index()
    
    print("\n===== FLASH ATTENTION IMPROVEMENT SUMMARY =====")
    print(f"{'Seq Length':<15} {'Speedup (×)':<15} {'Memory Reduction (×)':<20} {'Bandwidth Impr (×)':<20} {'Efficiency Impr (×)':<20}")
    print("-" * 90)
    
    for _, row in summary.iterrows():
        print(f"{int(row['seq_len']):<15} {row['speedup']:<15.2f} {row['memory_reduction']:<20.2f} " + 
              f"{row['bandwidth_improvement']:<20.2f} {row['efficiency_improvement']:<20.2f}")
    
    # Overall averages
    print("-" * 90)
    print(f"{'Overall Mean':<15} {results['speedup'].mean():<15.2f} {results['memory_reduction'].mean():<20.2f} " +
          f"{results['bandwidth_improvement'].mean():<20.2f} {results['efficiency_improvement'].mean():<20.2f}")

# -----------------------------------------------------------------------
# Main function
# -----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Benchmark Flash Attention vs Standard Attention')
    parser.add_argument('--seq-lens', type=int, nargs='+', default=[32, 64, 128, 256, 512, 1024, 2048], 
                       help='Sequence lengths to benchmark')
    parser.add_argument('--head-dims', type=int, nargs='+', default=[64, 128], 
                       help='Head dimensions to benchmark')
    parser.add_argument('--trials', type=int, default=3, 
                       help='Number of trials per configuration')
    parser.add_argument('--output-dir', type=str, default='benchmark_results', 
                       help='Directory to save results and plots')
    parser.add_argument('--save-csv', action='store_true', 
                       help='Save benchmark results to CSV')
    
    args = parser.parse_args()
    
    print(f"Starting benchmarks with sequence lengths: {args.seq_lens}")
    print(f"Head dimensions: {args.head_dims}")
    print(f"Trials per configuration: {args.trials}")
    
    # Run benchmarks
    results = benchmark_attention_comparison(args.seq_lens, args.head_dims, args.trials)
    
    # Display summary table
    display_summary_table(results)
    
    # Create directory for results if needed
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    
    # Save results to CSV if requested
    if args.save_csv:
        csv_path = os.path.join(args.output_dir, 'benchmark_results.csv')
        results.to_csv(csv_path, index=False)
        print(f"Results saved to {csv_path}")
    
    # Generate plots
    print("Generating visualizations...")
    plot_comparison_metrics(results, args.output_dir)
    print(f"Plots saved to {args.output_dir}")
    
    return 0

if __name__ == "__main__":
    main()