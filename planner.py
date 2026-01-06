import numpy as np
import time
from typing import List, Tuple, Optional
from scipy.ndimage import binary_dilation

# Import our custom classes
from grid import OccupancyGrid
from datatypes import PlanningStatistics

class PotentialFieldPlanner:
    """Potential field path planner for rectangular robot"""
    
    def __init__(self, grid: OccupancyGrid, robot_width: float, robot_height: float):
        self.grid = grid
        self.robot_width = robot_width
        self.robot_height = robot_height
        
        # Potential field parameters
        self.k_att = 1.0  # Attractive potential gain
        self.k_rep = 100.0  # Repulsive potential gain
        self.d0 = 10.0  # Distance of influence for obstacles
        self.step_size = 0.2  # Step size for gradient descent
        self.max_iterations = 2000
        self.goal_threshold = 1.0
        
        # For detecting local minima
        self.stuck_threshold = 0.1
        self.stuck_count_max = 50
        
        self.config_space = None
        self.potential_field = None
        
    def compute_configuration_space(self):
        """Expand obstacles by robot dimensions (Minkowski sum approximation)"""
        
        # Compute structuring element size based on robot dimensions
        struct_w = int(np.ceil(self.robot_width / 2))
        struct_h = int(np.ceil(self.robot_height / 2))
        
        # Create structuring element
        structure = np.ones((2 * struct_h + 1, 2 * struct_w + 1), dtype=bool)
        
        # Dilate obstacles
        self.config_space = binary_dilation(self.grid.grid, structure=structure)
    
    def attractive_potential(self, x: float, y: float, goal: Tuple[float, float]) -> float:
        """Compute attractive potential (quadratic)"""
        dx = x - goal[0]
        dy = y - goal[1]
        return 0.5 * self.k_att * (dx**2 + dy**2)
    
    def attractive_force(self, x: float, y: float, goal: Tuple[float, float]) -> Tuple[float, float]:
        """Compute attractive force (negative gradient)"""
        fx = -self.k_att * (x - goal[0])
        fy = -self.k_att * (y - goal[1])
        return fx, fy
    
    def repulsive_potential(self, x: float, y: float) -> float:
        """Compute repulsive potential from obstacles"""
        ix, iy = int(x), int(y)
        
        # Find minimum distance to obstacles
        min_dist = float('inf')
        
        # Search in neighborhood
        search_range = int(self.d0) + 5
        for dy in range(-search_range, search_range + 1):
            for dx in range(-search_range, search_range + 1):
                nx, ny = ix + dx, iy + dy
                if 0 <= nx < self.grid.width and 0 <= ny < self.grid.height:
                    if self.config_space[ny, nx]:
                        dist = np.sqrt((x - nx)**2 + (y - ny)**2)
                        min_dist = min(min_dist, dist)
        
        if min_dist <= self.d0:
            return 0.5 * self.k_rep * ((1.0 / min_dist) - (1.0 / self.d0))**2
        return 0.0
    
    def repulsive_force(self, x: float, y: float) -> Tuple[float, float]:
        """Compute repulsive force from obstacles"""
        ix, iy = int(x), int(y)
        
        fx, fy = 0.0, 0.0
        
        # Find nearest obstacle and compute force
        search_range = int(self.d0) + 5
        min_dist = float('inf')
        nearest_obs = None
        
        for dy in range(-search_range, search_range + 1):
            for dx in range(-search_range, search_range + 1):
                nx, ny = ix + dx, iy + dy
                if 0 <= nx < self.grid.width and 0 <= ny < self.grid.height:
                    if self.config_space[ny, nx]:
                        dist = np.sqrt((x - nx)**2 + (y - ny)**2)
                        if dist < min_dist:
                            min_dist = dist
                            nearest_obs = (nx, ny)
        
        if nearest_obs and min_dist <= self.d0 and min_dist > 0.01:
            # Direction away from obstacle
            dir_x = (x - nearest_obs[0]) / min_dist
            dir_y = (y - nearest_obs[1]) / min_dist
            
            # Repulsive force magnitude
            force_mag = self.k_rep * ((1.0 / min_dist) - (1.0 / self.d0)) * (1.0 / min_dist**2)
            
            fx = force_mag * dir_x
            fy = force_mag * dir_y
        
        return fx, fy
    
    def compute_potential_field(self, goal: Tuple[float, float]):
        """Compute potential field for visualization"""
        self.potential_field = np.zeros((self.grid.height, self.grid.width))
        
        for y in range(self.grid.height):
            for x in range(self.grid.width):
                if self.config_space[y, x]:
                    self.potential_field[y, x] = np.nan
                else:
                    att = self.attractive_potential(x, y, goal)
                    rep = self.repulsive_potential(x, y)
                    self.potential_field[y, x] = att + rep
    
    def plan(self, start: Tuple[float, float], goal: Tuple[float, float]) -> Tuple[Optional[List[Tuple[float, float]]], PlanningStatistics]:
        """Plan a path from start to goal"""
        start_time = time.time()
        
        # Compute configuration space
        self.compute_configuration_space()
        
        # Check if start or goal is in collision
        if self.is_in_collision(start[0], start[1]) or self.is_in_collision(goal[0], goal[1]):
            stats = PlanningStatistics(
                success=False,
                path_length=0.0,
                computation_time=time.time() - start_time,
                iterations=0,
                stuck_in_local_minimum=False
            )
            return None, stats
        
        # Compute potential field
        self.compute_potential_field(goal)
        
        # Initialize path
        path = [start]
        current = list(start)
        
        iterations = 0
        stuck_count = 0
        prev_potential = float('inf')
        
        while iterations < self.max_iterations:
            iterations += 1
            
            # Check if goal reached
            dist_to_goal = np.sqrt((current[0] - goal[0])**2 + (current[1] - goal[1])**2)
            if dist_to_goal < self.goal_threshold:
                path.append(goal)
                path_length = self.compute_path_length(path)
                stats = PlanningStatistics(
                    success=True,
                    path_length=path_length,
                    computation_time=time.time() - start_time,
                    iterations=iterations,
                    stuck_in_local_minimum=False
                )
                return path, stats
            
            # Compute total force
            f_att_x, f_att_y = self.attractive_force(current[0], current[1], goal)
            f_rep_x, f_rep_y = self.repulsive_force(current[0], current[1])
            
            f_total_x = f_att_x + f_rep_x
            f_total_y = f_att_y + f_rep_y
            
            # Normalize and scale force
            force_mag = np.sqrt(f_total_x**2 + f_total_y**2)
            if force_mag > 0:
                f_total_x = (f_total_x / force_mag) * self.step_size
                f_total_y = (f_total_y / force_mag) * self.step_size
            
            # Update position
            new_x = current[0] + f_total_x
            new_y = current[1] + f_total_y
            
            # Check for collision
            if self.is_in_collision(new_x, new_y):
                # Try to move tangentially
                new_x = current[0] - f_total_y * 0.5
                new_y = current[1] + f_total_x * 0.5
                
                if self.is_in_collision(new_x, new_y):
                    break
            
            # Check for local minimum
            current_potential = self.attractive_potential(new_x, new_y, goal) + \
                              self.repulsive_potential(new_x, new_y)
            
            if abs(current_potential - prev_potential) < self.stuck_threshold:
                stuck_count += 1
                if stuck_count > self.stuck_count_max:
                    # Add random walk to escape
                    new_x += np.random.uniform(-2, 2)
                    new_y += np.random.uniform(-2, 2)
                    stuck_count = 0
            else:
                stuck_count = 0
            
            prev_potential = current_potential
            
            current[0] = new_x
            current[1] = new_y
            path.append(tuple(current))
        
        # Failed to reach goal
        path_length = self.compute_path_length(path)
        stats = PlanningStatistics(
            success=False,
            path_length=path_length,
            computation_time=time.time() - start_time,
            iterations=iterations,
            stuck_in_local_minimum=stuck_count > 0
        )
        return path, stats
    
    def is_in_collision(self, x: float, y: float) -> bool:
        """Check if robot center at (x,y) is in collision"""
        ix, iy = int(x), int(y)
        if 0 <= ix < self.grid.width and 0 <= iy < self.grid.height:
            return self.config_space[iy, ix]
        return True
    
    def compute_path_length(self, path: List[Tuple[float, float]]) -> float:
        """Compute total path length"""
        length = 0.0
        for i in range(len(path) - 1):
            dx = path[i+1][0] - path[i][0]
            dy = path[i+1][1] - path[i][1]
            length += np.sqrt(dx**2 + dy**2)
        return length