from dataclasses import dataclass

@dataclass
class PlanningStatistics:
    """Statistics for a planning run"""
    success: bool
    path_length: float
    computation_time: float
    iterations: int
    stuck_in_local_minimum: bool