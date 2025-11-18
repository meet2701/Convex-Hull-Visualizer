"""
Shape Distribution Benchmark for Convex Hull Algorithms

Tests all 6 algorithms on 6 different geometric point distributions:
- Square: Points inside square with some on boundary
- Disc: Points inside circle with some on boundary
- Circle: Points only on circle perimeter (all hull points)
- Star: Points inside star with 5 vertices forming hull
- Though (Cloud): Irregular cloud-like shape with boundary points
- Line: Collinear points (all hull points)

Generates 6 graphs (2x3 grid) showing Time vs n for each algorithm across all shapes.
"""

import time
import math
import random
import numpy as np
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

# Test sizes: 1K to 10K in increments of 1K
TEST_SIZES = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]

# Number of runs to average
NUM_RUNS = 3  # Reduced for faster execution with large datasets


# ============================================================================
# SHAPE GENERATION FUNCTIONS
# ============================================================================

def generate_square(n, size=100):
    """
    Generate points for Square distribution.
    Most points inside, some on boundary to form convex hull.
    """
    points = []
    # 80% points inside the square
    num_inner = int(0.8 * n)
    for _ in range(num_inner):
        x = random.uniform(10, size - 10)
        y = random.uniform(10, size - 10)
        points.append((x, y))
    
    # 20% points on the boundary (form convex hull)
    num_boundary = n - num_inner
    for i in range(num_boundary):
        side = i % 4
        if side == 0:  # Top
            points.append((random.uniform(0, size), size))
        elif side == 1:  # Right
            points.append((size, random.uniform(0, size)))
        elif side == 2:  # Bottom
            points.append((random.uniform(0, size), 0))
        else:  # Left
            points.append((0, random.uniform(0, size)))
    
    return points


def generate_disc(n, center=(50, 50), radius=45):
    """
    Generate points for Disc distribution.
    Most points inside circle, some on circumference to form convex hull.
    """
    points = []
    # 80% points inside the disc
    num_inner = int(0.8 * n)
    for _ in range(num_inner):
        # Random point inside circle using rejection sampling
        while True:
            x = random.uniform(center[0] - radius, center[0] + radius)
            y = random.uniform(center[1] - radius, center[1] + radius)
            if (x - center[0])**2 + (y - center[1])**2 <= (radius * 0.9)**2:
                points.append((x, y))
                break
    
    # 20% points on the circumference (form convex hull)
    num_boundary = n - num_inner
    for i in range(num_boundary):
        angle = 2 * math.pi * i / num_boundary
        x = center[0] + radius * math.cos(angle)
        y = center[1] + radius * math.sin(angle)
        points.append((x, y))
    
    return points


def generate_circle(n, center=(50, 50), radius=45):
    """
    Generate points for Circle distribution.
    All points on circumference - all form convex hull (worst case).
    """
    points = []
    for i in range(n):
        angle = 2 * math.pi * i / n + random.uniform(-0.01, 0.01)  # Small jitter
        x = center[0] + radius * math.cos(angle)
        y = center[1] + radius * math.sin(angle)
        points.append((x, y))
    
    return points


def generate_star(n, center=(50, 50), outer_radius=45, inner_radius=18):
    """
    Generate points for Star distribution.
    Creates a 5-pointed star shape where only the 5 outer vertices form the convex hull.
    Most points are distributed inside the star shape (best case for output-sensitive).
    """
    points = []
    
    # Generate 5 outer vertices (these form the convex hull)
    outer_vertices = []
    for i in range(5):
        angle = 2 * math.pi * i / 5 - math.pi / 2  # Start from top
        x = center[0] + outer_radius * math.cos(angle)
        y = center[1] + outer_radius * math.sin(angle)
        outer_vertices.append((x, y))
    
    # Generate 5 inner vertices (between the outer points)
    inner_vertices = []
    for i in range(5):
        angle = 2 * math.pi * i / 5 - math.pi / 2 + math.pi / 5  # Offset by 36 degrees
        x = center[0] + inner_radius * math.cos(angle)
        y = center[1] + inner_radius * math.sin(angle)
        inner_vertices.append((x, y))
    
    # Add the 5 outer vertices (guaranteed hull points)
    for vertex in outer_vertices:
        points.append(vertex)
    
    # Fill the star shape with remaining points
    num_inner = n - 5
    
    # Helper function to check if point is inside star polygon
    def point_in_star(px, py):
        # Create star polygon from outer and inner vertices
        star_polygon = []
        for i in range(5):
            star_polygon.append(outer_vertices[i])
            star_polygon.append(inner_vertices[i])
        
        # Ray casting algorithm for point in polygon
        inside = False
        j = len(star_polygon) - 1
        for i in range(len(star_polygon)):
            xi, yi = star_polygon[i]
            xj, yj = star_polygon[j]
            if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
        return inside
    
    # Generate points inside the star shape
    attempts = 0
    while len(points) < n and attempts < num_inner * 3:
        # Random point in bounding box
        x = random.uniform(center[0] - outer_radius, center[0] + outer_radius)
        y = random.uniform(center[1] - outer_radius, center[1] + outer_radius)
        
        if point_in_star(x, y):
            points.append((x, y))
        attempts += 1
    
    # If we couldn't generate enough points, fill with points near center
    while len(points) < n:
        r = random.uniform(0, inner_radius * 0.8)
        angle = random.uniform(0, 2 * math.pi)
        x = center[0] + r * math.cos(angle)
        y = center[1] + r * math.sin(angle)
        points.append((x, y))
    
    return points


def generate_though(n, center=(50, 50), size=40):
    """
    Generate points for Heart distribution.
    Creates a heart shape where boundary points form the convex hull.
    Most points inside, heart-shaped boundary.
    """
    points = []
    
    # Helper function for heart shape boundary
    # Heart equation: x = 16*sin(t)^3, y = 13*cos(t) - 5*cos(2t) - 2*cos(3t) - cos(4t)
    def heart_boundary(t, scale=1.0):
        x = 16 * (math.sin(t) ** 3)
        y = 13 * math.cos(t) - 5 * math.cos(2*t) - 2 * math.cos(3*t) - math.cos(4*t)
        # Scale and translate
        x = center[0] + x * size / 20 * scale
        y = center[1] + y * size / 20 * scale  # Keep y positive for upright heart
        return x, y
    
    # Helper to check if point is inside heart
    def point_in_heart(px, py, scale=1.0):
        # Transform point to heart coordinate system
        x = (px - center[0]) / (size / 20 * scale)
        y = (py - center[1]) / (size / 20 * scale)  # No negation
        
        # Approximate heart boundary check using implicit equation
        # (x^2 + y^2 - 1)^3 - x^2*y^3 <= 0 is roughly heart-shaped
        # Using modified equation for better heart shape
        val = (x**2 + (y - 0.3)**2 - 1)**3 - x**2 * (y - 0.3)**3
        return val <= 0.1
    
    # Generate 20% boundary points (dense border for visibility)
    num_boundary = int(0.2 * n)
    for i in range(num_boundary):
        t = 2 * math.pi * i / num_boundary
        x, y = heart_boundary(t, scale=1.0)
        # Add slight randomness for natural look
        x += random.uniform(-0.5, 0.5)
        y += random.uniform(-0.5, 0.5)
        points.append((x, y))
    
    # Generate 80% interior points
    num_inner = n - num_boundary
    attempts = 0
    max_attempts = num_inner * 3
    
    while len(points) < n and attempts < max_attempts:
        # Generate point in bounding box
        x = random.uniform(center[0] - size, center[0] + size)
        y = random.uniform(center[1] - size, center[1] + size * 0.8)
        
        if point_in_heart(x, y, scale=0.95):
            points.append((x, y))
        attempts += 1
    
    # Fill remaining points if needed
    while len(points) < n:
        t = random.uniform(0, 2 * math.pi)
        r = random.uniform(0, 0.7)
        x, y = heart_boundary(t, scale=r)
        points.append((x, y))
    
    return points[:n]


def generate_line(n, start=(10, 10), end=(90, 90)):
    """
    Generate points for Line distribution.
    All points collinear - all form convex hull (degenerate case).
    """
    points = []
    for i in range(n):
        t = i / (n - 1) if n > 1 else 0
        # Add tiny jitter to avoid exact collinearity issues
        jitter = random.uniform(-0.1, 0.1)
        x = start[0] + t * (end[0] - start[0]) + jitter
        y = start[1] + t * (end[1] - start[1]) + jitter
        points.append((x, y))
    
    return points


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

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


def run_benchmarks_for_shape(shape_name, generate_func):
    """
    Run benchmarks for all algorithms on a specific shape distribution.
    Returns dictionary of results for each algorithm.
    """
    print(f"\n{'='*70}")
    print(f"BENCHMARKING: {shape_name.upper()}")
    print(f"{'='*70}")
    
    algorithms = [
        ("Graham's Scan", graham_scan, False, False, False),
        ("Jarvis March", jarvis_march, True, False, False),
        ("QuickHull", quickhull, False, True, False),
        ("Monotone Chain", monotone_chain, False, False, False),
        ("Divide & Conquer", divide_conquer, False, True, True),
        ("Chan's Algorithm", chans_algorithm, False, False, False),
    ]
    
    # Store results for each algorithm
    results = {algo[0]: {'times': [], 'hull_sizes': []} for algo in algorithms}
    
    for n in TEST_SIZES:
        print(f"\nTesting n={n}...")
        
        # Generate dataset once
        points = generate_func(n)
        
        for algo_name, algo_func, needs_jarvis, needs_list, needs_sort in algorithms:
            print(f"  {algo_name}...", end=" ", flush=True)
            
            avg_time, hull_size = benchmark_algorithm(
                algo_name, algo_func, points, 
                needs_jarvis_points=needs_jarvis,
                needs_list_format=needs_list,
                needs_sorting=needs_sort
            )
            
            results[algo_name]['times'].append(avg_time)
            results[algo_name]['hull_sizes'].append(hull_size)
            
            if avg_time == -1:
                print(f"✗ FAILED")
            else:
                print(f"✓ {avg_time:.2f} ms (h={hull_size})")
    
    return results


def print_summary_table(all_results):
    """Print a summary table of all results."""
    print(f"\n{'='*70}")
    print("SUMMARY TABLE: Average Execution Time (ms)")
    print(f"{'='*70}")
    
    shapes = list(all_results.keys())
    algorithms = ["Graham's Scan", "Jarvis March", "QuickHull", 
                  "Monotone Chain", "Divide & Conquer", "Chan's Algorithm"]
    
    # Calculate average times across all test sizes
    headers = ["Algorithm"] + shapes
    rows = []
    
    for algo in algorithms:
        row = [algo]
        for shape in shapes:
            times = all_results[shape][algo]['times']
            valid_times = [t for t in times if t >= 0]
            avg_time = sum(valid_times) / len(valid_times) if valid_times else -1
            row.append(f"{avg_time:.2f}" if avg_time >= 0 else "ERROR")
        rows.append(row)
    
    print(tabulate(rows, headers=headers, tablefmt="grid"))


def plot_shape_distribution_graphs(all_results):
    """
    Generate 6 graphs (2x3 grid) showing Time vs n for each shape.
    Each graph shows all 6 algorithms compared on that shape.
    """
    if not MATPLOTLIB_AVAILABLE:
        print("\nSkipping graph generation (matplotlib not installed)")
        return
    
    print("\n" + "="*70)
    print("GENERATING SHAPE DISTRIBUTION GRAPHS")
    print("="*70)
    
    shapes = list(all_results.keys())
    algorithms = ["Graham's Scan", "Jarvis March", "QuickHull", 
                  "Monotone Chain", "Divide & Conquer", "Chan's Algorithm"]
    
    # Colors for different algorithms
    algo_colors = {
        "Graham's Scan": 'blue',
        "Jarvis March": 'red',
        "QuickHull": 'green',
        "Monotone Chain": 'purple',
        "Divide & Conquer": 'orange',
        "Chan's Algorithm": 'brown'
    }
    
    # Markers for different algorithms
    algo_markers = {
        "Graham's Scan": 'o',
        "Jarvis March": 's',
        "QuickHull": '^',
        "Monotone Chain": 'D',
        "Divide & Conquer": 'v',
        "Chan's Algorithm": '*'
    }
    
    import os
    os.makedirs('media/graphs', exist_ok=True)
    
    # Create 2x3 grid of subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Convex Hull Algorithms: Time vs Input Size for Different Shape Distributions', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    for idx, shape in enumerate(shapes):
        row = idx // 3
        col = idx % 3
        ax = axes[row, col]
        
        # Plot each algorithm on this shape
        for algo in algorithms:
            times = all_results[shape][algo]['times']
            # Filter out error values
            valid_indices = [i for i, t in enumerate(times) if t >= 0]
            valid_n = [TEST_SIZES[i] for i in valid_indices]
            valid_times = [times[i] for i in valid_indices]
            
            if len(valid_n) > 0:
                ax.plot(valid_n, valid_times,
                       color=algo_colors[algo],
                       marker=algo_markers[algo],
                       linewidth=2,
                       markersize=6,
                       label=algo)
        
        # Format subplot
        ax.set_xlabel('Input Size (n)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Execution Time (ms)', fontsize=11, fontweight='bold')
        ax.set_title(f'{shape} Distribution', fontsize=12, fontweight='bold')
        ax.legend(fontsize=8, loc='upper left')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    filename = 'media/graphs/shape_distribution_comparison.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {filename}")
    plt.close()
    
    print("\nGraph generated successfully!")
    print(f"Location: {filename}")


def main():
    """Main execution function."""
    
    print("\n" + "="*70)
    print("SHAPE DISTRIBUTION BENCHMARK")
    print("Testing 6 Algorithms on 6 Different Point Distributions")
    print("="*70)
    print(f"Test sizes: {TEST_SIZES}")
    print(f"Runs per test: {NUM_RUNS}")
    print(f"Shapes: Square, Disc, Circle, Star, Heart, Line")
    print("="*70)
    
    # Check for required packages
    try:
        import tabulate as tb
    except ImportError:
        print("\nERROR: 'tabulate' module not installed!")
        print("Install with: pip install tabulate")
        return
    
    # Define shape generators
    shapes = {
        'Square': generate_square,
        'Disc': generate_disc,
        'Circle': generate_circle,
        'Star': generate_star,
        'Heart': generate_though,
        'Line': generate_line,
    }
    
    # Run benchmarks for all shapes
    all_results = {}
    
    for shape_name, generate_func in shapes.items():
        results = run_benchmarks_for_shape(shape_name, generate_func)
        all_results[shape_name] = results
    
    # Print summary table
    print_summary_table(all_results)
    
    # Generate graphs
    plot_shape_distribution_graphs(all_results)
    
    print("\n" + "="*70)
    print("BENCHMARK COMPLETE!")
    print("="*70)
    print("\nGenerated Files:")
    print("  - media/graphs/shape_distribution_comparison.png")
    print("\nCheck the summary table above for detailed timing results.")
    print("="*70)


if __name__ == "__main__":
    main()
