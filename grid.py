import numpy as np

class OccupancyGrid:
    """Static occupancy grid representation"""
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.grid = np.zeros((height, width), dtype=bool)
    
    def add_obstacle(self, x: int, y: int, w: int, h: int):
        """Add rectangular obstacle"""
        x1, x2 = max(0, x), min(self.width, x + w)
        y1, y2 = max(0, y), min(self.height, y + h)
        self.grid[y1:y2, x1:x2] = True
    
    def is_occupied(self, x: int, y: int) -> bool:
        """Check if cell is occupied"""
        if 0 <= x < self.width and 0 <= y < self.height:
            return self.grid[y, x]
        return True  # Out of bounds considered occupied