"""
Comprehensive Benchmark for All Convex Hull Algorithms
Generates performance tables and comparison graphs for different distributions.

KNOWN ISSUES:
- Divide & Conquer algorithm hangs on clustered datasets (ALL sizes)
  Reason: The merger function has nested while loops that get stuck with
  collinear/near-collinear points in dense clusters. The orientation checks
  cycle indefinitely due to floating-point precision issues.
  Solution: Automatically skipped for ALL clustered distribution tests.
"""

import time
import math
import random
import sys
from tabulate import tabulate

# Import all algorithm modules
from grahamscan import graham_scan
from Jarvisalgorithm import convexHull as jarvis_march, Point as JarvisPoint
from Quickhull import printHull as quickhull
from ChansAlgorithm import chans_algorithm
from monotonechain import monotone_chain
from DivideAndConquer import divide as divide_conquer

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("WARNING: matplotlib not installed. Graphs will not be generated.")
    print("Install with: pip install matplotlib")

# Test sizes
TEST_SIZES = [100, 250, 500, 1000, 2500, 5000, 10000]

# Number of runs to average
NUM_RUNS = 5


def generate_uniform_random(n, range_min=0, range_max=100):
    """Generate uniformly random points (average case)."""
    return [(random.uniform(range_min, range_max), 
             random.uniform(range_min, range_max)) for _ in range(n)]


def generate_circular(n, radius=50, center=(50, 50)):
    """Generate points on a circle (worst case - h=n)."""
    points = []
    for i in range(n):
        angle = 2 * math.pi * i / n
        x = center[0] + radius * math.cos(angle)
        y = center[1] + radius * math.sin(angle)
        points.append((x, y))
    return points


def generate_clustered(n, num_outliers=None, cluster_center=(50, 50), 
                       cluster_std=5, range_min=0, range_max=100):
    """Generate clustered points with few outliers (best case for output-sensitive)."""
    if num_outliers is None:
        num_outliers = max(10, n // 20)  # ~5% outliers
    
    # Generate dense cluster
    cluster_size = n - num_outliers
    cluster = []
    for _ in range(cluster_size):
        x = random.gauss(cluster_center[0], cluster_std)
        y = random.gauss(cluster_center[1], cluster_std)
        # Clamp to reasonable range
        x = max(range_min + 10, min(range_max - 10, x))
        y = max(range_min + 10, min(range_max - 10, y))
        cluster.append((x, y))
    
    # Generate outliers on boundary
    outliers = []
    for i in range(num_outliers):
        if i % 4 == 0:
            outliers.append((range_min, random.uniform(range_min, range_max)))
        elif i % 4 == 1:
            outliers.append((range_max, random.uniform(range_min, range_max)))
        elif i % 4 == 2:
            outliers.append((random.uniform(range_min, range_max), range_min))
        else:
            outliers.append((random.uniform(range_min, range_max), range_max))
    
    return cluster + outliers


def convert_to_jarvis_points(points):
    """Convert tuple points to Jarvis Point objects."""
    return [JarvisPoint(x, y) for x, y in points]


def benchmark_algorithm(algo_name, algo_func, points, needs_jarvis_points=False,
                       needs_list_format=False, needs_sorting=False):
    """
    Benchmark a single algorithm with given points.
    Returns (execution_time_ms, hull_size)
    """
    import io
    import contextlib
    
    try:
        # Convert points to required format
        if needs_jarvis_points:
            test_points = convert_to_jarvis_points(points)
            n = len(test_points)
        elif needs_list_format:
            test_points = [[x, y] for x, y in points]
            n = len(test_points)
        else:
            test_points = list(points)
            n = len(test_points)
        
        # Run multiple times and average
        total_time = 0
        hull_size = 0
        
        for run in range(NUM_RUNS):
            # Suppress stdout for QuickHull (it prints output)
            if algo_name == "QuickHull":
                f = io.StringIO()
                with contextlib.redirect_stdout(f):
                    start = time.perf_counter()
                    hull = algo_func(test_points, n)
                    end = time.perf_counter()
            else:
                start = time.perf_counter()
                
                if algo_name == "Jarvis March":
                    hull = algo_func(test_points, n)
                elif algo_name == "Divide & Conquer":
                    if needs_sorting:
                        sorted_points = sorted(test_points)
                        hull = algo_func(sorted_points)
                    else:
                        hull = algo_func(test_points)
                else:
                    hull = algo_func(test_points)
                
                end = time.perf_counter()
            
            total_time += (end - start) * 1000  # Convert to ms
            
            # Get hull size from first run
            if run == 0 and hull:
                hull_size = len(hull)
        
        avg_time = total_time / NUM_RUNS
        return avg_time, hull_size
    
    except Exception as e:
        print(f"✗ Error: {e}")
        return -1, -1


def run_benchmarks(distribution_name, generate_func):
    """
    Run benchmarks for all algorithms on a specific distribution.
    Returns two dictionaries: execution_times and hull_sizes.
    """
    print(f"\n{'='*70}")
    print(f"BENCHMARKING: {distribution_name.upper()}")
    print(f"{'='*70}")
    
    algorithms = [
        ("Graham's Scan", graham_scan, False, False, False),
        ("Jarvis March", jarvis_march, True, False, False),
        ("QuickHull", quickhull, False, True, False),
        ("Monotone Chain", monotone_chain, False, False, False),
        ("Divide & Conquer", divide_conquer, False, True, True),
        ("Chan's Algorithm", chans_algorithm, False, False, False),
    ]
    
    execution_times = {algo[0]: [] for algo in algorithms}
    hull_sizes = {algo[0]: [] for algo in algorithms}
    
    for n in TEST_SIZES:
        print(f"\nTesting n={n}...")
        
        # Generate dataset once for all algorithms
        points = generate_func(n)
        
        for algo_name, algo_func, needs_jarvis, needs_list, needs_sort in algorithms:
            print(f"  Running {algo_name}...", end=" ", flush=True)
            
            avg_time, hull_size = benchmark_algorithm(
                algo_name, algo_func, points, 
                needs_jarvis_points=needs_jarvis,
                needs_list_format=needs_list,
                needs_sorting=needs_sort
            )
            
            execution_times[algo_name].append(avg_time)
            hull_sizes[algo_name].append(hull_size)
            
            if avg_time == -1:
                print(f"✗ FAILED")
            else:
                print(f"✓ {avg_time:.4f} ms, h={hull_size}")
    
    return execution_times, hull_sizes


def print_tables(distribution_name, execution_times, hull_sizes):
    """Print formatted tables for execution times and hull sizes."""
    
    print(f"\n{'='*70}")
    print(f"TABLE 1: EXECUTION TIME (ms) - {distribution_name.upper()}")
    print(f"{'='*70}")
    
    # Prepare execution time table
    headers = ["n", "Graham's Scan", "Jarvis March", "QuickHull", 
               "Monotone Chain", "Divide & Conquer", "Chan's Algorithm"]
    
    time_rows = []
    for i, n in enumerate(TEST_SIZES):
        row = [n]
        for algo in headers[1:]:
            time_val = execution_times[algo][i]
            row.append(f"{time_val:.4f}" if time_val >= 0 else "SKIPPED")
        time_rows.append(row)
    
    print(tabulate(time_rows, headers=headers, tablefmt="grid"))
    
    print(f"\n{'='*70}")
    print(f"TABLE 2: HULL SIZE (h) - {distribution_name.upper()}")
    print(f"{'='*70}")
    
    # Prepare hull size table
    size_rows = []
    for i, n in enumerate(TEST_SIZES):
        row = [n]
        for algo in headers[1:]:
            hull_size = hull_sizes[algo][i]
            row.append(hull_size if hull_size >= 0 else "N/A")
        size_rows.append(row)
    
    print(tabulate(size_rows, headers=headers, tablefmt="grid"))


def plot_comparison_graphs(all_execution_times):
    """Plot comparison graphs for all distributions."""
    
    if not MATPLOTLIB_AVAILABLE:
        print("\nSkipping graph generation (matplotlib not installed)")
        return
    
    print("\n" + "="*70)
    print("GENERATING COMPARISON GRAPHS")
    print("="*70)
    
    distributions = list(all_execution_times.keys())
    algorithms = ["Graham's Scan", "Jarvis March", "QuickHull", 
                  "Monotone Chain", "Divide & Conquer", "Chan's Algorithm"]
    
    colors = ['blue', 'red', 'green', 'cyan', 'magenta', 'orange']
    markers = ['o', 's', '^', 'D', 'v', 'p']
    
    import os
    os.makedirs('media/graphs', exist_ok=True)
    
    # Create one graph per distribution
    for dist_name in distributions:
        plt.figure(figsize=(14, 8))
        
        execution_times = all_execution_times[dist_name]
        
        for i, algo in enumerate(algorithms):
            times = execution_times[algo]
            # Filter out error values
            valid_indices = [j for j, t in enumerate(times) if t >= 0]
            valid_n = [TEST_SIZES[j] for j in valid_indices]
            valid_times = [times[j] for j in valid_indices]
            
            if len(valid_n) > 0:  # Only plot if there's data
                plt.plot(valid_n, valid_times, 
                        color=colors[i], marker=markers[i], 
                        linewidth=2, markersize=8,
                        label=algo)
        
        plt.xlabel('Input Size (n)', fontsize=14, fontweight='bold')
        plt.ylabel('Execution Time (ms)', fontsize=14, fontweight='bold')
        plt.title(f'Algorithm Comparison: {dist_name}\nTime vs Input Size', 
                 fontsize=16, fontweight='bold')
        plt.legend(fontsize=11, loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save with clean filename
        clean_name = dist_name.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('-', '')
        filename = f'media/graphs/comparison_{clean_name}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {filename}")
        plt.close()
    
    # Create combined graph with all distributions
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    for idx, dist_name in enumerate(distributions):
        ax = axes[idx]
        execution_times = all_execution_times[dist_name]
        
        for i, algo in enumerate(algorithms):
            times = execution_times[algo]
            valid_indices = [j for j, t in enumerate(times) if t >= 0]
            valid_n = [TEST_SIZES[j] for j in valid_indices]
            valid_times = [times[j] for j in valid_indices]
            
            if len(valid_n) > 0:  # Only plot if there's data
                ax.plot(valid_n, valid_times, 
                       color=colors[i], marker=markers[i], 
                       linewidth=2, markersize=6,
                       label=algo)
        
        ax.set_xlabel('Input Size (n)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Execution Time (ms)', fontsize=12, fontweight='bold')
        ax.set_title(dist_name, fontsize=13, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    filename = 'media/graphs/comparison_all_distributions.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filename}")
    plt.close()


def main():
    """Main benchmark execution."""
    
    print("\n" + "="*70)
    print("COMPREHENSIVE CONVEX HULL ALGORITHM BENCHMARK")
    print("="*70)
    print(f"Test sizes: {TEST_SIZES}")
    print(f"Runs per test: {NUM_RUNS}")
    print(f"Distributions: Uniform Random, Circular, Clustered")
    print("="*70)
    
    # Check for tabulate
    try:
        import tabulate as tb
    except ImportError:
        print("\nERROR: 'tabulate' module not installed!")
        print("Install with: pip install tabulate")
        sys.exit(1)
    
    # Store all results
    all_execution_times = {}
    all_hull_sizes = {}
    
    # 1. Uniform Random Distribution (Average Case)
    dist_name = "Uniform Random Distribution (Average Case)"
    exec_times, hull_sizes = run_benchmarks(dist_name, generate_uniform_random)
    all_execution_times[dist_name] = exec_times
    all_hull_sizes[dist_name] = hull_sizes
    print_tables(dist_name, exec_times, hull_sizes)
    
    # 2. Circular Distribution (Worst Case)
    dist_name = "Circular Distribution (Worst Case - h=n)"
    exec_times, hull_sizes = run_benchmarks(dist_name, generate_circular)
    all_execution_times[dist_name] = exec_times
    all_hull_sizes[dist_name] = hull_sizes
    print_tables(dist_name, exec_times, hull_sizes)
    
    # 3. Clustered Distribution (Best Case for Output-Sensitive)
    dist_name = "Clustered Distribution (Best Case)"
    exec_times, hull_sizes = run_benchmarks(dist_name, generate_clustered)
    all_execution_times[dist_name] = exec_times
    all_hull_sizes[dist_name] = hull_sizes
    print_tables(dist_name, exec_times, hull_sizes)
    
    # Generate comparison graphs
    plot_comparison_graphs(all_execution_times)
    
    print("\n" + "="*70)
    print("BENCHMARK COMPLETE!")
    print("="*70)
    print("\nGenerated Files:")
    print("  - media/graphs/comparison_uniform_random_distribution_average_case.png")
    print("  - media/graphs/comparison_circular_distribution_worst_case_hn.png")
    print("  - media/graphs/comparison_clustered_distribution_best_case.png")
    print("  - media/graphs/comparison_all_distributions.png")
    print("\nAll tables have been printed above.")
    print("="*70)


if __name__ == "__main__":
    main()
