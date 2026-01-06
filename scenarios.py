from grid import OccupancyGrid

def create_scenario_1():
    """Simple scenario with few obstacles"""
    grid = OccupancyGrid(80, 60)
    grid.add_obstacle(20, 20, 15, 20)
    grid.add_obstacle(50, 10, 10, 30)

    grid.add_obstacle(30, 50, 5, 5)   # Small block top-left
    grid.add_obstacle(65, 20, 5, 10)  # Small block near goal
    grid.add_obstacle(40, 5, 5, 5)    # Small block bottom middle

    return grid, (10, 10), (70, 50), 4.5, 3.0
    

def create_scenario_2():
    """Narrow passage scenario"""
    grid = OccupancyGrid(100, 80)
    grid.add_obstacle(0, 30, 40, 5)
    grid.add_obstacle(0, 45, 40, 5)
    grid.add_obstacle(60, 30, 40, 5)
    grid.add_obstacle(60, 45, 40, 5)
    return grid, (10, 40), (90, 40), 4.5, 3.0
