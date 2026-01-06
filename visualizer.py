import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
from typing import List, Tuple

# Import custom classes
from grid import OccupancyGrid
from planner import PotentialFieldPlanner
from datatypes import PlanningStatistics

class Visualizer:
    """Visualize planning results with animation"""
    
    def __init__(self, grid: OccupancyGrid, planner: PotentialFieldPlanner):
        self.grid = grid
        self.planner = planner
        
    def visualize_static(self, path: List[Tuple[float, float]], start: Tuple[float, float], 
                        goal: Tuple[float, float], stats: PlanningStatistics):
        """Create static visualization"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Plot 1: Grid with path
        ax1 = axes[0]
        ax1.imshow(self.grid.grid, cmap='binary', origin='lower', alpha=0.3)
        ax1.imshow(self.planner.config_space, cmap='Reds', origin='lower', alpha=0.3)
        
        if path:
            path_array = np.array(path)
            ax1.plot(path_array[:, 0], path_array[:, 1], 'b-', linewidth=2, label='Path')
        
        ax1.plot(start[0], start[1], 'go', markersize=12, label='Start')
        ax1.plot(goal[0], goal[1], 'r*', markersize=15, label='Goal')
        
        # Draw robot at start
        rect = patches.Rectangle((start[0] - self.planner.robot_width/2, 
                                  start[1] - self.planner.robot_height/2),
                                 self.planner.robot_width, self.planner.robot_height,
                                 linewidth=2, edgecolor='green', facecolor='none')
        ax1.add_patch(rect)
        
        ax1.set_xlim(-1, self.grid.width)
        ax1.set_ylim(-1, self.grid.height)
        ax1.set_title('Path Planning Result')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Potential field
        ax2 = axes[1]
        if self.planner.potential_field is not None:
            im = ax2.imshow(self.planner.potential_field, cmap='viridis', origin='lower')
            plt.colorbar(im, ax=ax2, label='Potential')
        
        if path:
            path_array = np.array(path)
            ax2.plot(path_array[:, 0], path_array[:, 1], 'r-', linewidth=2, label='Path')
        
        ax2.plot(start[0], start[1], 'go', markersize=12, label='Start')
        ax2.plot(goal[0], goal[1], 'r*', markersize=15, label='Goal')
        ax2.set_title('Potential Field')
        ax2.legend()
        
        # Add statistics text
        stats_text = f"Success: {stats.success}\n"
        stats_text += f"Path Length: {stats.path_length:.2f}\n"
        stats_text += f"Time: {stats.computation_time:.4f}s\n"
        stats_text += f"Iterations: {stats.iterations}"
        
        fig.text(0.5, 0.02, stats_text, ha='center', fontsize=10, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout(rect=[0, 0.08, 1, 1])
        return fig
    
    def animate_path(self, path: List[Tuple[float, float]], start: Tuple[float, float],
                    goal: Tuple[float, float], stats: PlanningStatistics):
        """Create animated visualization of robot moving along path"""
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Setup background
        ax.imshow(self.grid.grid, cmap='binary', origin='lower', alpha=0.3)
        ax.imshow(self.planner.config_space, cmap='Reds', origin='lower', alpha=0.2)
        
        ax.plot(start[0], start[1], 'go', markersize=12, label='Start', zorder=5)
        ax.plot(goal[0], goal[1], 'r*', markersize=15, label='Goal', zorder=5)
        
        # Plot full path as light line
        if path:
            path_array = np.array(path)
            ax.plot(path_array[:, 0], path_array[:, 1], 'b-', linewidth=1, 
                   alpha=0.3, label='Planned Path')
        
        # Robot rectangle
        robot_rect = patches.Rectangle((0, 0), self.planner.robot_width, 
                                     self.planner.robot_height,
                                     linewidth=2, edgecolor='blue', 
                                     facecolor='cyan', alpha=0.5)
        ax.add_patch(robot_rect)
        
        # Trail line
        trail_line, = ax.plot([], [], 'b-', linewidth=2, alpha=0.7, label='Trail')
        
        ax.set_xlim(-2, self.grid.width + 2)
        ax.set_ylim(-2, self.grid.height + 2)
        ax.set_title('Robot Navigation Animation')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        # Stats text
        stats_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, 
                            verticalalignment='top',
                            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        trail_x, trail_y = [], []
        
        def init():
            robot_rect.set_xy((start[0] - self.planner.robot_width/2,
                             start[1] - self.planner.robot_height/2))
            trail_line.set_data([], [])
            return robot_rect, trail_line, stats_text
        
        def animate(frame):
            if frame < len(path):
                x, y = path[frame]
                robot_rect.set_xy((x - self.planner.robot_width/2,
                                 y - self.planner.robot_height/2))
                
                trail_x.append(x)
                trail_y.append(y)
                trail_line.set_data(trail_x, trail_y)
                
                dist_to_goal = np.sqrt((x - goal[0])**2 + (y - goal[1])**2)
                text = f"Step: {frame}/{len(path)-1}\n"
                text += f"Position: ({x:.1f}, {y:.1f})\n"
                text += f"Distance to Goal: {dist_to_goal:.2f}"
                stats_text.set_text(text)
            
            return robot_rect, trail_line, stats_text
        
        # Adjust animation speed based on path length
        interval = max(20, min(100, 5000 // len(path))) if path else 50
        
        anim = FuncAnimation(fig, animate, init_func=init, frames=len(path),
                           interval=interval, blit=True, repeat=True)
        
        return fig, anim