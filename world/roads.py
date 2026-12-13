"""A shared road layout for scenery, power lines and traffic generation."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Road:
    axis: int  # Longitudinal world axis (0 = X, 1 = Y).
    low: float
    high: float
    length: float

    @property
    def cross_axis(self):
        return 1 - self.axis

    @property
    def center(self):
        return (self.low + self.high) / 2

    def bounds(self, height):
        low, high = np.zeros(3), np.array([self.length, self.length, height])
        low[self.cross_axis], high[self.cross_axis] = self.low, self.high
        return low, high


def road_layout(config):
    if config.road_width <= 0:
        return []
    if config.scenario == "city":
        roads = []
        for cross_axis in (0, 1):
            for start in np.arange(config.city_block_size, config.size[cross_axis],
                                   config.city_block_size + config.road_width):
                roads.append(Road(1 - cross_axis, float(start),
                                  min(float(start) + config.road_width, config.size[cross_axis]),
                                  config.size[1 - cross_axis]))
        return roads
    if config.enable_power_lines or (config.enable_dynamic_objects and config.num_cars):
        # A visible access road/clearing in forest and empty scenarios.
        axis = int(config.size[1] > config.size[0])
        cross_size = config.size[1 - axis]
        width = min(config.road_width, cross_size)
        return [Road(axis, (cross_size - width) / 2, (cross_size + width) / 2, config.size[axis])]
    return []


def bounds_distance(first, second, dimensions=3):
    """Euclidean gap between closed AABBs; zero means touching/overlap."""
    low_a, high_a = (np.asarray(v)[:dimensions] for v in first)
    low_b, high_b = (np.asarray(v)[:dimensions] for v in second)
    return float(np.linalg.norm(np.maximum(np.maximum(low_a - high_b, low_b - high_a), 0)))


def overlaps(first, second, clearance=0.):
    return bounds_distance(first, second) <= clearance


def blocks_road(obstacle, config, margin=0.):
    return any(overlaps(obstacle.aabb, road.bounds(config.size[2]), margin)
               for road in road_layout(config))
