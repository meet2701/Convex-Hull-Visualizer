from manim import *
import numpy as np
import math


COUNTERCLOCKWISE = 1
COLLINEAR = 0
CLOCKWISE = -1


class Algorithm(MovingCameraScene):

    def orientation(self, p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]):
        """
        Determine the orientation of an ordered triplet of points (p1, p2, p3).
        
        Uses the cross product to determine the direction of turn from p1->p2 to p2->p3.
        
        Args:
            p1 (tuple[float, float]): First point as (x, y)
            p2 (tuple[float, float]): Second point as (x, y)
            p3 (tuple[float, float]): Third point as (x, y)
        
        Returns:
            int: COUNTERCLOCKWISE (1) if left turn, CLOCKWISE (-1) if right turn, 
                 COLLINEAR (0) if points are collinear
        """
        x1, y1, x2, y2, x3, y3 = *p1, *p2, *p3
        diff = (y3-y2)*(x2-x1) - (y2-y1)*(x3-x2)
        return COUNTERCLOCKWISE if diff > 0 else (CLOCKWISE if diff < 0 else COLLINEAR)

    def dist(self, p1: tuple[float, float], p2: tuple[float, float]):
        """
        Calculate the Euclidean distance between two points.
        
        Args:
            p1 (tuple[float, float]): First point as (x, y)
            p2 (tuple[float, float]): Second point as (x, y)
        
        Returns:
            float: Euclidean distance between p1 and p2
        """
        x1, y1, x2, y2 = *p1, *p2
        return math.sqrt((y2-y1)**2 + (x2-x1)**2)
    
    def polar_angle(self, p1: tuple[float, float], p2: tuple[float, float]):
        """
        Calculate the polar angle from point p2 to point p1.
        
        Uses atan2 to compute the angle in radians from the positive x-axis.
        
        Args:
            p1 (tuple[float, float]): Target point as (x, y)
            p2 (tuple[float, float]): Reference point as (x, y)
        
        Returns:
            float: Polar angle in radians in range [-π, π]
        """
        dy = p1[1] - p2[1]
        dx = p1[0] - p2[0]
        return math.atan2(dy, dx)
    
    def graham_scan(self, points: list[tuple[float, float]]):
        """
        Compute convex hull using Graham Scan algorithm.
        
        Sorts points by polar angle from the lowest point, then builds hull
        by maintaining counterclockwise turns.
        
        Args:
            points (list[tuple[float, float]]): List of points as (x, y) tuples
        
        Returns:
            list[tuple[float, float]]: Convex hull vertices in counterclockwise order
        """
        if len(points) < 3:
            return points
        
        # Find lowest point (by y-coordinate, then x-coordinate)
        p0 = min(points, key=lambda p: (p[1], p[0]))
        
        # Sort points by polar angle with respect to p0
        sorted_points = sorted(points, key=lambda p: (self.polar_angle(p, p0), self.dist(p, p0)))
        
        hull = [sorted_points[0]]
        for i in range(1, len(sorted_points)):
            while len(hull) >= 2 and self.orientation(hull[-2], hull[-1], sorted_points[i]) != COUNTERCLOCKWISE:
                hull.pop()
            hull.append(sorted_points[i])
        
        return hull
    
    def jarvis_march(self, points: list[tuple[float, float]], m: int):
        """
        Execute Jarvis March (Gift Wrapping) with a vertex limit.
        
        Finds the convex hull by wrapping around the point set, selecting the most
        counterclockwise point at each step. Stops if hull exceeds m vertices.
        
        Args:
            points (list[tuple[float, float]]): List of points as (x, y) tuples
            m (int): Maximum allowed hull vertices before failure
        
        Returns:
            list[tuple[float, float]] | bool: Hull vertices if successful (h ≤ m),
                                               False if hull has more than m vertices
        """
        n = len(points)
        if n < 3:
            return points
        
        # Find leftmost point
        l = min(range(n), key=lambda i: (points[i][0], points[i][1]))
        
        hull = []
        p = l
        
        # Keep wrapping until we come back to first point
        for _ in range(m + 1):
            hull.append(points[p])
            
            # Find most counterclockwise point
            q = (p + 1) % n
            for i in range(n):
                if self.orientation(points[p], points[i], points[q]) == COUNTERCLOCKWISE:
                    q = i
            
            p = q
            
            # If we've wrapped back to start
            if p == l:
                return hull
        
        # Hull has more than m vertices
        return False

    def split_points(self, points: list[tuple[float, float]], k: int):
        """
        Divide a list of points into k approximately equal-sized subsets.
        
        Args:
            points (list[tuple[float, float]]): List of points to partition
            k (int): Number of subsets to create
        
        Returns:
            list[list[tuple[float, float]]]: List of k subsets of points
        """
        n = len(points)
        avg = n / k
        subsets = []
        last = 0.0
        
        while last < n:
            subsets.append(points[int(last):int(last + avg)])
            last += avg
        
        return subsets

    def chans_algorithm(self, points: list[tuple[float, float]]):
        """
        Execute Chan's Algorithm with complete Manim visualization.
        
        Chan's algorithm is an output-sensitive convex hull algorithm that achieves
        optimal O(n log h) complexity by combining Graham Scan and Jarvis March.
        It iteratively doubles the guess for hull size m until successful.
        
        Args:
            points (list[tuple[float, float]]): List of points as (x, y) tuples, must have ≥ 3 points
        
        Returns:
            None (displays animated visualization of the algorithm execution)
        
        Raises:
            AssertionError: If points list is invalid or has fewer than 3 points
        """
        
        assert isinstance(points, list) and len(points) >= 3, "points must be a list of size >= 3"
        
        n = len(points)
        min_x = min([p[0] for p in points])
        max_x = max([p[0] for p in points])
        min_y = min([p[1] for p in points])
        max_y = max([p[1] for p in points])

        # Drawing the number plane
        number_plane = NumberPlane(
            x_range=(-100, 100),
            y_range=(-100, 100),
            background_line_style={"stroke_color": WHITE, "stroke_opacity": 0.2}
        )
        number_plane.x_axis.set_opacity(0.2)
        number_plane.y_axis.set_opacity(0.2)
        self.play(FadeIn(number_plane), run_time=0.5)

        # Create Dot objects for each point
        points_mobs = {
            p: Dot((*p, 0), radius=0.1, color=WHITE, fill_opacity=1.0, z_index=float('inf'))
            for p in points
        }

        # Draw points and center camera
        scene_aspect_ratio = config.frame_width / config.frame_height
        self.play(
            self.camera.frame.animate.set(
                width=max((max_x-min_x+1)*1.2, (max_y-min_y+1)*1.2*scene_aspect_ratio)
            ).move_to(
                ((min_x+max_x)/2, (min_y+max_y)/2, 0)
            ),
            *[FadeIn(points_mobs[p]) for p in points]
        )

        # Title
        title = Text("Chan's Algorithm", font_size=36, color=YELLOW, weight=BOLD).to_edge(UP, buff=0.3).shift(RIGHT * 2)
        self.play(Write(title), run_time=0.5)
        self.wait(0.5)

        # Algorithm iterations
        m = 3
        iteration = 0
        max_iterations = 5
        
        while iteration < max_iterations:
            # Calculate m value for this iteration
            if iteration == 0:
                m_value = m
            else:
                m_value = min(m ** (2 ** iteration), n)
            
            iteration_text = Text(f"Iteration {iteration + 1}: m = {m_value}", 
                                font_size=24, color=BLUE).next_to(title, DOWN, buff=0.2)
            self.play(Write(iteration_text), run_time=0.5)
            
            # Calculate number of subsets
            k = int(np.floor(n / m_value))
            if k < 1:
                k = 1
            
            subset_text = Text(f"Splitting into {k} subsets", 
                             font_size=20, color=GREEN).next_to(iteration_text, DOWN, buff=0.2)
            self.play(Write(subset_text), run_time=0.5)
            self.wait(0.5)

            # Split points into k subsets
            subsets = self.split_points(points, k)
            
            # Colors for different subsets
            subset_colors = [RED, BLUE, GREEN, PURPLE, ORANGE, PINK, TEAL, MAROON]
            
            # Compute sub-hulls using Graham Scan
            sub_hulls = []
            sub_hull_lines = []
            
            phase_text = Text("Phase 1: Computing Sub-Hulls (Graham Scan)", 
                            font_size=20, color=ORANGE).next_to(subset_text, DOWN, buff=0.2)
            self.play(Write(phase_text), run_time=0.5)
            
            for idx, subset in enumerate(subsets):
                if len(subset) < 2:
                    continue
                
                color = subset_colors[idx % len(subset_colors)]
                
                # Highlight subset points
                for p in subset:
                    self.play(points_mobs[p].animate.set_color(color), run_time=0.1)
                
                # Compute hull for this subset
                hull = self.graham_scan(subset)
                sub_hulls.append(hull)
                
                # Draw sub-hull
                hull_mobjects = []
                for i in range(len(hull)):
                    line = Line(
                        points_mobs[hull[i]].get_center(),
                        points_mobs[hull[(i+1) % len(hull)]].get_center(),
                        color=color,
                        stroke_width=2.0,
                        z_index=1
                    )
                    hull_mobjects.append(line)
                    self.play(Create(line), run_time=0.2)
                
                sub_hull_lines.extend(hull_mobjects)
                self.wait(0.3)
            
            # Phase 2: Jarvis March on sub-hulls
            self.play(FadeOut(phase_text), run_time=0.3)
            phase2_text = Text("Phase 2: Jarvis March on Sub-Hulls", 
                             font_size=20, color=ORANGE).next_to(subset_text, DOWN, buff=0.2)
            self.play(Write(phase2_text), run_time=0.5)
            
            # Flatten all sub-hull points
            all_sub_hull_points = []
            for hull in sub_hulls:
                all_sub_hull_points.extend(hull)
            
            # Remove duplicates
            all_sub_hull_points = list(set(all_sub_hull_points))
            
            # Run Jarvis march with limit m
            final_hull = self.jarvis_march(all_sub_hull_points, m_value)
            
            if final_hull is not False:
                # Success! Draw final hull
                self.play(
                    FadeOut(iteration_text),
                    FadeOut(subset_text),
                    FadeOut(phase2_text),
                    *[FadeOut(line) for line in sub_hull_lines],
                    run_time=0.5
                )
                
                success_text = Text("Final Convex Hull Found!", 
                                  font_size=32, color=GREEN, weight=BOLD).to_edge(UP, buff=0.3).shift(RIGHT * 2)
                self.play(ReplacementTransform(title, success_text), run_time=0.5)
                
                # Draw final hull
                final_hull_lines = []
                for i in range(len(final_hull)):
                    line = Line(
                        points_mobs[final_hull[i]].get_center(),
                        points_mobs[final_hull[(i+1) % len(final_hull)]].get_center(),
                        color=ORANGE,
                        stroke_width=4.0,
                        z_index=2
                    )
                    final_hull_lines.append(line)
                    self.play(Create(line), run_time=0.3)
                
                # Highlight hull points
                anims = []
                for p in points:
                    if p in final_hull:
                        anims.append(points_mobs[p].animate.set_color(ORANGE).scale(1.2))
                    else:
                        anims.append(points_mobs[p].animate.set_opacity(0.3))
                
                self.play(anims, run_time=0.8)
                self.wait(3)
                return
            else:
                # Need to increase m
                self.play(
                    FadeOut(iteration_text),
                    FadeOut(subset_text),
                    FadeOut(phase2_text),
                    *[FadeOut(line) for line in sub_hull_lines],
                    run_time=0.5
                )
                
                fail_text = Text(f"Hull > {m_value} vertices. Increasing m...", 
                               font_size=22, color=RED).next_to(title, DOWN, buff=0.2)
                self.play(Write(fail_text), run_time=0.5)
                self.wait(0.8)
                self.play(FadeOut(fail_text), run_time=0.3)
                
                # Reset point colors
                for p in points:
                    self.play(points_mobs[p].animate.set_color(WHITE), run_time=0.05)
                
                iteration += 1

    def construct(self):
        points = [
            (5.29, 3.48), (9.75, -1.54), (11.02, -0.28), (10.39, -0.28), (11.02, 0.98),
            (8.48, -0.911), (9.75, 1), (9.72, 1.6), (9.12, 2.91), (7.85, 2.29), (7.21, 1.62),
            (6.57, 0.36), (4.65, 2.29), (5.29, 0.36), (3.38, 2.91), (4.03, 1), (2.75, 1),
            (5.29, -1.573), (3.38, -0.911), (5.94, -2.18), (2.11, -0.911), (4.66, -2.2),
            (3.38, -2.18), (7.21, -2.782)
        ]
        self.chans_algorithm(points)


# Non-visual helper functions for console-only execution
def orientation(p1, p2, p3):
    """
    Determine the orientation of an ordered triplet of points (p1, p2, p3).
    
    Args:
        p1 (tuple[float, float]): First point as (x, y)
        p2 (tuple[float, float]): Second point as (x, y)
        p3 (tuple[float, float]): Third point as (x, y)
    
    Returns:
        int: COUNTERCLOCKWISE (1) if left turn, CLOCKWISE (-1) if right turn,
             COLLINEAR (0) if points are collinear
    """
    x1, y1, x2, y2, x3, y3 = *p1, *p2, *p3
    diff = (y3-y2)*(x2-x1) - (y2-y1)*(x3-x2)
    return COUNTERCLOCKWISE if diff > 0 else (CLOCKWISE if diff < 0 else COLLINEAR)


def dist(p1, p2):
    """
    Calculate the Euclidean distance between two points.
    
    Args:
        p1 (tuple[float, float]): First point as (x, y)
        p2 (tuple[float, float]): Second point as (x, y)
    
    Returns:
        float: Euclidean distance between p1 and p2
    """
    x1, y1, x2, y2 = *p1, *p2
    return math.sqrt((y2-y1)**2 + (x2-x1)**2)


def polar_angle(p1, p2):
    """
    Calculate the polar angle from point p2 to point p1.
    
    Args:
        p1 (tuple[float, float]): Target point as (x, y)
        p2 (tuple[float, float]): Reference point as (x, y)
    
    Returns:
        float: Polar angle in radians in range [-π, π]
    """
    dy = p1[1] - p2[1]
    dx = p1[0] - p2[0]
    return math.atan2(dy, dx)


def graham_scan(points):
    """
    Compute convex hull using Graham Scan algorithm (non-visual).
    
    Args:
        points (list[tuple[float, float]]): List of points as (x, y) tuples
    
    Returns:
        list[tuple[float, float]]: Convex hull vertices in counterclockwise order
    """
    if len(points) < 3:
        return points
    
    p0 = min(points, key=lambda p: (p[1], p[0]))
    sorted_points = sorted(points, key=lambda p: (polar_angle(p, p0), dist(p, p0)))
    
    hull = [sorted_points[0]]
    for i in range(1, len(sorted_points)):
        while len(hull) >= 2 and orientation(hull[-2], hull[-1], sorted_points[i]) != COUNTERCLOCKWISE:
            hull.pop()
        hull.append(sorted_points[i])
    
    return hull


def jarvis_march(points, m):
    """
    Execute Jarvis March (Gift Wrapping) with a vertex limit (non-visual).
    
    Args:
        points (list[tuple[float, float]]): List of points as (x, y) tuples
        m (int): Maximum allowed hull vertices before failure
    
    Returns:
        list[tuple[float, float]] | bool: Hull vertices if successful, False if hull exceeds m vertices
    """
    n = len(points)
    if n < 3:
        return points
    
    l = min(range(n), key=lambda i: (points[i][0], points[i][1]))
    
    hull = []
    p = l
    
    for _ in range(m + 1):
        hull.append(points[p])
        
        q = (p + 1) % n
        for i in range(n):
            if orientation(points[p], points[i], points[q]) == COUNTERCLOCKWISE:
                q = i
        
        p = q
        
        if p == l:
            return hull
    
    return False


def split_points(points, k):
    """
    Divide a list of points into k approximately equal-sized subsets.
    
    Args:
        points (list[tuple[float, float]]): List of points to partition
        k (int): Number of subsets to create
    
    Returns:
        list[list[tuple[float, float]]]: List of k subsets of points
    """
    n = len(points)
    avg = n / k
    subsets = []
    last = 0.0
    
    while last < n:
        subsets.append(points[int(last):int(last + avg)])
        last += avg
    
    return subsets


def convex_hull_area(hull_points):
    """
    Calculate the area of a convex hull using the Shoelace formula.
    
    Args:
        hull_points (list[tuple[float, float]]): Hull vertices in order
    
    Returns:
        float: Area of the convex hull in square units
    """
    if len(hull_points) < 3:
        return 0.0
    
    area = 0.0
    n = len(hull_points)
    for i in range(n):
        j = (i + 1) % n
        area += hull_points[i][0] * hull_points[j][1]
        area -= hull_points[j][0] * hull_points[i][1]
    
    return abs(area) / 2.0


def convex_hull_perimeter(hull_points):
    """
    Calculate the perimeter of a convex hull.
    
    Args:
        hull_points (list[tuple[float, float]]): Hull vertices in order
    
    Returns:
        float: Perimeter of the convex hull in units
    """
    if len(hull_points) < 2:
        return 0.0
    
    perimeter = 0.0
    n = len(hull_points)
    for i in range(n):
        j = (i + 1) % n
        perimeter += dist(hull_points[i], hull_points[j])
    
    return perimeter


def point_in_convex_hull(point, hull_points):
    """
    Check if a point is inside, on an edge, or outside a convex hull.
    
    Args:
        point (tuple[float, float]): Point to test as (x, y)
        hull_points (list[tuple[float, float]]): Hull vertices in order
    
    Returns:
        str: 'inside' if point is inside hull, 'on_edge' if on boundary, 'outside' otherwise
    """
    if len(hull_points) < 3:
        return 'outside'
    
    n = len(hull_points)
    epsilon = 1e-9
    
    # Check if point is on any edge
    for i in range(n):
        j = (i + 1) % n
        if orientation(hull_points[i], hull_points[j], point) == COLLINEAR:
            # Check if point is between hull_points[i] and hull_points[j]
            min_x = min(hull_points[i][0], hull_points[j][0])
            max_x = max(hull_points[i][0], hull_points[j][0])
            min_y = min(hull_points[i][1], hull_points[j][1])
            max_y = max(hull_points[i][1], hull_points[j][1])
            
            if (min_x - epsilon <= point[0] <= max_x + epsilon and 
                min_y - epsilon <= point[1] <= max_y + epsilon):
                return 'on_edge'
    
    # Check if point is inside
    for i in range(n):
        j = (i + 1) % n
        if orientation(hull_points[i], hull_points[j], point) == CLOCKWISE:
            return 'outside'
    
    return 'inside'


def chans_algorithm(points):
    """
    Compute convex hull using Chan's Algorithm (non-visual).
    
    Chan's algorithm combines Graham Scan for sub-hulls and Jarvis March for merging,
    achieving optimal O(n log h) time complexity where h is the hull size.
    
    Args:
        points (list[tuple[float, float]]): List of points as (x, y) tuples
    
    Returns:
        list[tuple[float, float]] | None: Convex hull vertices, or None if failed
    """
    n = len(points)
    m = 3
    
    for iteration in range(10):  # Maximum iterations
        if iteration == 0:
            m_value = m
        else:
            m_value = min(m ** (2 ** iteration), n)
        
        # Split into subsets
        k = max(1, int(np.floor(n / m_value)))
        subsets = split_points(points, k)
        
        # Compute sub-hulls using Graham Scan
        sub_hulls = []
        for subset in subsets:
            if len(subset) >= 2:
                hull = graham_scan(subset)
                sub_hulls.append(hull)
        
        # Flatten sub-hull points
        all_sub_hull_points = []
        for hull in sub_hulls:
            all_sub_hull_points.extend(hull)
        all_sub_hull_points = list(set(all_sub_hull_points))
        
        # Run Jarvis march with limit m_value
        final_hull = jarvis_march(all_sub_hull_points, m_value)
        
        if final_hull is not False:
            return final_hull
    
    return None


def performance_analysis(dataset_sizes, distribution_name="custom"):
    """
    Analyzes performance of Chan's Algorithm across different input sizes.
    Generates and saves performance graphs to media/graphs/.
    
    Args:
        dataset_sizes: List of tuples (n, points) where n is the size and points is the list of coordinates
        distribution_name: Name of the distribution type for the graph title
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n⚠️  matplotlib not installed. Install it with:")
        print("    pip install matplotlib")
        return
    
    import os
    import math
    
    sizes = []
    times = []
    hull_sizes = []
    nlogh_values = []
    
    print("\n" + "=" * 60)
    print("PERFORMANCE ANALYSIS - CHAN'S ALGORITHM")
    print("=" * 60)
    print(f"Distribution: {distribution_name}")
    print(f"Testing {len(dataset_sizes)} different input sizes...")
    
    for n, test_points in dataset_sizes:
        # Run multiple times and take average
        num_runs = 5
        total_time = 0
        hull_size = 0
        
        for run in range(num_runs):
            start = time.perf_counter()
            hull = chans_algorithm(test_points)
            end = time.perf_counter()
            total_time += (end - start) * 1000  # Convert to ms
            
            # Get hull size from first run
            if run == 0 and hull:
                hull_size = len(hull)
        
        avg_time = total_time / num_runs
        sizes.append(n)
        times.append(avg_time)
        hull_sizes.append(hull_size)
        nlogh_values.append(n * math.log2(hull_size) if hull_size > 1 else n)
        print(f"  n={n:5d}, h={hull_size:4d}: {avg_time:.4f} ms (avg of {num_runs} runs)")
    
    os.makedirs('media/graphs', exist_ok=True)
    
    # Graph 1: Time vs n (Input Size) - More populated x-axis
    plt.figure(figsize=(12, 6))
    plt.plot(sizes, times, 'mo-', linewidth=2, markersize=8)
    plt.xlabel('Input Size (n)', fontsize=12, fontweight='bold')
    plt.ylabel('Execution Time (ms)', fontsize=12, fontweight='bold')
    plt.title(f"Chan's Algorithm: Time vs Input Size (n)\n{distribution_name.replace('_', ' ').title()} Distribution", 
              fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    # Add more x-axis ticks for better visualization
    if len(sizes) > 0:
        plt.xticks(sizes, rotation=45)
    plt.tight_layout()
    
    filename1 = f'media/graphs/chans_algorithm_{distribution_name}_time_vs_n.png'
    plt.savefig(filename1, dpi=300, bbox_inches='tight')
    print(f"\n✓ Graph 1 (Time vs n) saved to: {filename1}")
    plt.close()
    
    # Graph 2: Time vs O(n log h) - Theoretical Complexity
    plt.figure(figsize=(12, 6))
    plt.plot(nlogh_values, times, 'yo-', linewidth=2, markersize=8)
    plt.xlabel('O(n log h)', fontsize=12, fontweight='bold')
    plt.ylabel('Execution Time (ms)', fontsize=12, fontweight='bold')
    plt.title(f"Chan's Algorithm: Time vs O(n log h)\n{distribution_name.replace('_', ' ').title()} Distribution", 
              fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    filename2 = f'media/graphs/chans_algorithm_{distribution_name}_time_vs_nlogh.png'
    plt.savefig(filename2, dpi=300, bbox_inches='tight')
    print(f"✓ Graph 2 (Time vs O(n log h)) saved to: {filename2}")
    plt.close()


if __name__ == '__main__':
    import time
    import random
    
    points = [
        (5.29, 3.48), (9.75, -1.54), (11.02, -0.28), (10.39, -0.28), (11.02, 0.98),
        (8.48, -0.911), (9.75, 1), (9.72, 1.6), (9.12, 2.91), (7.85, 2.29), (7.21, 1.62),
        (6.57, 0.36), (4.65, 2.29), (5.29, 0.36), (3.38, 2.91), (4.03, 1), (2.75, 1),
        (5.29, -1.573), (3.38, -0.911), (5.94, -2.18), (2.11, -0.911), (4.66, -2.2),
        (3.38, -2.18), (7.21, -2.782)
    ]
    
    print("=" * 60)
    print("CHAN'S ALGORITHM - CONVEX HULL ALGORITHM")
    print("=" * 60)
    print(f"\nNumber of input points: {len(points)}")
    
    # Measure execution time
    start_time = time.perf_counter()
    hull = chans_algorithm(points)
    end_time = time.perf_counter()
    execution_time = (end_time - start_time) * 1000  # Convert to milliseconds
    
    if hull:
        print(f"Number of hull points: {len(hull)}")
        print(f"Execution time: {execution_time:.4f} ms")
        
        print("\n" + "-" * 60)
        print("CONVEX HULL COORDINATES:")
        print("-" * 60)
        for i, point in enumerate(hull, 1):
            print(f"{i:2d}. ({point[0]:7.3f}, {point[1]:7.3f})")
        
        # Calculate area and perimeter
        area = convex_hull_area(hull)
        perimeter = convex_hull_perimeter(hull)
        
        print("\n" + "-" * 60)
        print("GEOMETRIC PROPERTIES:")
        print("-" * 60)
        print(f"Area:      {area:.4f} square units")
        print(f"Perimeter: {perimeter:.4f} units")
        
        # Point inclusion testing (only if n <= 100)
        if len(points) <= 100:
            print("\n" + "-" * 60)
            print("POINT INCLUSION TEST:")
            print("-" * 60)
            
            inside_count = 0
            on_edge_count = 0
            
            for i, point in enumerate(points, 1):
                status = point_in_convex_hull(point, hull)
                if status == 'inside':
                    inside_count += 1
                    print(f"{i:3d}. ({point[0]:7.3f}, {point[1]:7.3f}) -> Inside")
                elif status == 'on_edge':
                    on_edge_count += 1
                    print(f"{i:3d}. ({point[0]:7.3f}, {point[1]:7.3f}) -> On Edge")
            
            print(f"\nSummary: {on_edge_count} points on hull edges, {inside_count} points inside")
            print(f"Total: {on_edge_count + inside_count} points (all points should be inside or on edge)")
    else:
        print("Chan's algorithm failed to find convex hull!")
    
    
    print("\n" + "=" * 60)
    
    # Uncomment below to run performance analysis
    # Using larger input sizes (1K-500K) to clearly show O(n log h) behavior
    # Smaller sizes are dominated by overhead and don't show theoretical complexity
    
    print("\n")
    test_datasets = [
        (1000, [(random.uniform(0, 100), random.uniform(0, 100)) for _ in range(1000)]),
        (10000, [(random.uniform(0, 100), random.uniform(0, 100)) for _ in range(10000)]),
        (50000, [(random.uniform(0, 100), random.uniform(0, 100)) for _ in range(50000)]),
        (100000, [(random.uniform(0, 100), random.uniform(0, 100)) for _ in range(100000)]),
        (250000, [(random.uniform(0, 100), random.uniform(0, 100)) for _ in range(250000)]),
        (500000, [(random.uniform(0, 100), random.uniform(0, 100)) for _ in range(500000)]),
        (750000, [(random.uniform(0, 100), random.uniform(0, 100)) for _ in range(750000)]),
        (1000000, [(random.uniform(0, 100), random.uniform(0, 100)) for _ in range(1000000)]),
    ]
    performance_analysis(test_datasets, distribution_name="uniform_random")


