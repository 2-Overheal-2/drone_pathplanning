"""Collision-free reservations for complete, repeating obstacle trajectories."""
import warnings
import numpy as np

from world.models import CarModel
from world.objects import DynamicObject, LinearTrajectory
from world.roads import road_layout, overlaps


def linear_motion_bounds(start, end, dimensions, axis):
    """Exact swept AABB for axis-aligned boxes/cylinders/spheres, including turns.

    LinearTrajectory reverses yaw by pi at the endpoints; these shapes have
    the same occupied volume in both directions, so no extra turning arc occurs.
    """
    half = np.asarray(dimensions, dtype=float) / 2
    if axis == 1:
        half = half[[1, 0, 2]]
    return np.minimum(start, end) - half, np.maximum(start, end) + half


def generate_traffic(config, obstacles, power_lines):
    if not config.enable_dynamic_objects:
        return []
    rng = np.random.default_rng(config.seed + 19007)
    size = np.asarray(config.size)
    roads = road_layout(config)
    fixed = [o.aabb for o in obstacles] + [span.swept_bounds for span in power_lines]
    reservations, objects, bird_lanes = [], [], []
    bird_axis = int(rng.integers(0, 2))
    specs = [("car", config.num_cars, np.array([1.8, .9, .8]), .4, 1.5, "box"),
             ("pedestrian", config.num_pedestrians, np.array([.45, .45, 1.7]), .85, 1., "cylinder"),
             ("bird", config.num_birds, np.full(3, config.bird_diameter), config.bird_height,
              config.bird_speed, "sphere")]
    for kind, requested, dimensions, height, speed, geometry in specs:
        placed = 0
        for _ in range(requested * 400):
            if placed >= requested:
                break
            road = None
            if kind == "car":
                suitable = [r for r in roads if r.high-r.low >= dimensions[1] + 2*config.dynamic_clearance]
                if not suitable:
                    break
                road = suitable[int(rng.integers(len(suitable)))]
            elif kind == "pedestrian" and roads:
                road = roads[int(rng.integers(len(roads)))]
            axis = bird_axis if kind == "bird" else (road.axis if road else int(rng.integers(0, 2)))
            cross = 1-axis
            half_along, half_across = dimensions[0]/2, dimensions[1]/2
            if size[axis] <= 2*half_along+2.1 or size[cross] <= 2*half_across+.02:
                continue
            if kind == "car":
                lane = road.center
            elif road:
                lane = (road.low - half_across - config.dynamic_clearance if rng.random() < .5
                        else road.high + half_across + config.dynamic_clearance)
            else:
                lane = rng.uniform(half_across+.01, size[cross]-half_across-.01)
            if kind == "bird" and any(abs(lane-other) < max(config.bird_lane_spacing,
                                                           config.bird_diameter+config.dynamic_clearance)
                                       for other in bird_lanes):
                continue
            available = size[axis]-2*half_along-.02
            length = rng.uniform(2., min(12., available))
            start = np.zeros(3)
            start[axis] = rng.uniform(half_along+.01, size[axis]-half_along-.01-length)
            start[cross], start[2] = lane, height
            end = start.copy()
            end[axis] += length
            bounds = linear_motion_bounds(start, end, dimensions, axis)
            if np.any(bounds[0] < -1e-9) or np.any(bounds[1] > size+1e-9):
                continue
            if any(overlaps(bounds, blocked, config.dynamic_clearance) for blocked in fixed+reservations):
                continue
            if any(overlaps(bounds, (point, point), config.start_goal_clearance)
                   for point in (config.start, config.goal)):
                continue
            color = {"car": (.1,.25,.8,1), "pedestrian": (.85,.45,.15,1), "bird": (1.,.75,.05,1)}[kind]
            obj = DynamicObject(kind=kind, geometry=geometry, dimensions=dimensions,
                                trajectory=LinearTrajectory(start, end, speed=speed, loop=True),
                                model=CarModel(*dimensions) if kind == "car" else None,
                                color=color, motion_bounds=bounds)
            objects.append(obj)
            reservations.append(bounds)
            if kind == "bird":
                bird_lanes.append(lane)
            placed += 1
        if placed < requested:
            warnings.warn(f"Placed {placed}/{requested} {kind} objects: no collision-free trajectory space",
                          RuntimeWarning, stacklevel=2)
    return objects
