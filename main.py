import matplotlib.pyplot as plt

# Import from our other files
from planner import PotentialFieldPlanner
from visualizer import Visualizer
import scenarios

def run_scenario(scenario_func, scenario_name: str, animate: bool = True):
    """Run a planning scenario"""
    print(f"Running {scenario_name}")
    
    # Get scenario data from scenarios.py
    grid, start, goal, robot_w, robot_h = scenario_func()
    
    # Initialize Planner
    planner = PotentialFieldPlanner(grid, robot_w, robot_h)
    
    # Run Planning
    path, stats = planner.plan(start, goal)
    
    # Print Results
    print(f"Success: {stats.success}")
    print(f"Path Length: {stats.path_length:.2f}")
    print(f"Computation Time: {stats.computation_time:.4f}s")
    print(f"Iterations: {stats.iterations}")
    print(f"Stuck in Local Minimum: {stats.stuck_in_local_minimum}")
    
    # Visualize
    visualizer = Visualizer(grid, planner)
    
    # Static visualization
    fig_static = visualizer.visualize_static(path, start, goal, stats)
    plt.show()
    
    # Animation
    if animate and path:
        fig_anim, anim = visualizer.animate_path(path, start, goal, stats)
        plt.show()
    
    return stats

if __name__ == "__main__":
    # Run different scenarios
    print("Potential Field Path Planner for Rectangular Robot")
    
    # Scenario 1: Simple
    stats1 = run_scenario(scenarios.create_scenario_1, "Scenario 1: Simple Obstacles", animate=True)
    
    # Scenario 2: Narrow passage
    stats2 = run_scenario(scenarios.create_scenario_2, "Scenario 2: Narrow Passage", animate=True)
    
    # Summary comparison
    print("SUMMARY COMPARISON")
    print(f"{'Scenario':<20} {'Success':<10} {'Path Length':<15} {'Time (s)':<12} {'Iterations':<12}")
    print(f"{'Simple':<20} {str(stats1.success):<10} {stats1.path_length:<15.2f} {stats1.computation_time:<12.4f} {stats1.iterations:<12}")
    print(f"{'Narrow Passage':<20} {str(stats2.success):<10} {stats2.path_length:<15.2f} {stats2.computation_time:<12.4f} {stats2.iterations:<12}")