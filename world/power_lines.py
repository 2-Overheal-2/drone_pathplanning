"""Wind-driven, anchored power spans with conservative capsule collisions."""
import math
import warnings

import numpy as np
import pybullet as p

from world.objects import Obstacle
from world.models.wire import wire_transform
from world.roads import road_layout, overlaps, bounds_distance


class PowerLine:
    def __init__(self, start, end, config, wind):
        config.validate()
        self.start = np.asarray(start, dtype=float)
        self.end = np.asarray(end, dtype=float)
        if (self.start.shape != (3,) or self.end.shape != (3,)
                or not np.isfinite([self.start, self.end]).all()
                or np.linalg.norm(self.end - self.start) < 1e-6):
            raise ValueError("Power line anchors must be distinct finite 3D points")
        self.config, self.wind = config, wind
        self.body_ids = []
        self.axis = (self.end - self.start) / np.linalg.norm(self.end - self.start)
        self.u = np.linspace(0., 1., config.power_wire_segments + 1)
        # Fixed-length capsules cover every possible segment, without allocating
        # collision shapes on each tick. Export exactly these collision capsules.
        dx = np.linalg.norm(self.end - self.start) / config.power_wire_segments
        transverse = (4 * config.power_wire_sag + np.pi * config.power_wire_max_sway) / config.power_wire_segments
        self.capsule_length = math.sqrt(dx ** 2 + transverse ** 2 +
                                      2 * dx * 4 * config.power_wire_sag * abs(self.axis[2]) / config.power_wire_segments)
        self.reset()

    def reset(self):
        self.displacement = np.zeros(3)
        self.velocity = np.zeros(3)
        self.tick = 0
        self._update_geometry()

    def _update_geometry(self):
        self.points = self.start + self.u[:, None] * (self.end - self.start)
        self.points[:, 2] -= 4 * self.config.power_wire_sag * self.u * (1 - self.u)
        self.points += np.sin(np.pi * self.u)[:, None] * self.displacement
        self.points[0], self.points[-1] = self.start, self.end
        self.segments = []
        for a, b in zip(self.points[:-1], self.points[1:]):
            midpoint, orientation, length = wire_transform(a, b)
            half = (b - a) / length * self.capsule_length / 2
            self.segments.append((midpoint - half, midpoint + half, midpoint, orientation))

    def spawn(self, client_id):
        if self.body_ids:
            return
        self.reset()
        c = self.config
        collision = p.createCollisionShape(p.GEOM_CAPSULE, radius=c.power_wire_radius,
                                          height=self.capsule_length, physicsClientId=client_id)
        visual = p.createVisualShape(p.GEOM_CAPSULE, radius=c.power_wire_radius,
                                    length=self.capsule_length, rgbaColor=[.12, .14, .17, 1],
                                    physicsClientId=client_id)
        for _, _, center, orientation in self.segments:
            self.body_ids.append(p.createMultiBody(
                baseMass=0, baseCollisionShapeIndex=collision, baseVisualShapeIndex=visual,
                basePosition=center, baseOrientation=orientation, physicsClientId=client_id))

    def update(self, simulation_time, client_id):
        if not math.isfinite(simulation_time) or simulation_time < 0:
            raise ValueError("simulation_time must be finite and non-negative")
        # Fixed integration grid makes results independent of GUI/control rate.
        target_tick = int(math.floor(simulation_time * 240 + 1e-8))
        if target_tick < self.tick:
            self.reset()
        c = self.config
        dt, omega, damping = 1 / 240, 2 * np.pi * c.power_wire_frequency, c.power_wire_damping
        decay = math.exp(-damping * omega * dt)
        wd = omega * math.sqrt(1 - damping ** 2)
        cosine, sine = math.cos(wd * dt), math.sin(wd * dt)
        while self.tick < target_tick:
            wind = self.wind.velocity((self.start + self.end) / 2, self.tick / 240)
            cross = wind - np.dot(wind, self.axis) * self.axis
            equilibrium = c.power_wire_wind_gain * np.linalg.norm(cross) * cross
            norm = np.linalg.norm(equilibrium)
            if norm > c.power_wire_max_sway:
                equilibrium *= c.power_wire_max_sway / norm
            y, v = self.displacement - equilibrium, self.velocity
            self.displacement = equilibrium + decay * (y * cosine + (v + damping * omega * y) / wd * sine)
            self.velocity = decay * (v * cosine - (damping * omega * v + omega ** 2 * y) / wd * sine)
            norm = np.linalg.norm(self.displacement)
            if norm > c.power_wire_max_sway:
                normal = self.displacement / norm
                self.displacement *= c.power_wire_max_sway / norm
                self.velocity -= max(0., np.dot(self.velocity, normal)) * normal
            self.tick += 1
        self._update_geometry()
        for body, (_, _, center, orientation) in zip(self.body_ids, self.segments):
            p.resetBasePositionAndOrientation(body, center, orientation, physicsClientId=client_id)

    def export(self):
        radius = self.config.power_wire_radius
        endpoints = np.asarray([[a, b] for a, b, _, _ in self.segments])
        return {
            "type": "capsule_chain", "kind": "power_wire", "dynamic": True,
            "position": self.points.mean(axis=0).tolist(), "points": self.points.tolist(),
            "anchors": [self.start.tolist(), self.end.tolist()], "radius": radius,
            "segments": endpoints.tolist(), "displacement": self.displacement.tolist(),
            "velocity": self.velocity.tolist(),
            "aabb_min": (endpoints.min(axis=(0, 1)) - radius).tolist(),
            "aabb_max": (endpoints.max(axis=(0, 1)) + radius).tolist(),
        }

    def distance(self, point):
        point = np.asarray(point)
        distances = []
        for a, b, _, _ in self.segments:
            ab = b - a
            nearest = a + np.clip(np.dot(point - a, ab) / np.dot(ab, ab), 0, 1) * ab
            distances.append(np.linalg.norm(point - nearest) - self.config.power_wire_radius)
        return max(0., float(min(distances)))

    @property
    def swept_bounds(self):
        """Conservative wire envelope for all allowed sway, excluding poles."""
        c = self.config
        shortest = np.linalg.norm(self.end - self.start) / c.power_wire_segments
        extra = max(0., self.capsule_length - shortest) / 2
        pad = c.power_wire_max_sway + c.power_wire_radius + extra
        low, high = np.minimum(self.start, self.end) - pad, np.maximum(self.start, self.end) + pad
        low[2] -= c.power_wire_sag
        return low, high


def generate_power_lines(config, obstacles, wind):
    """Cross roads on roadside supports, with separated movement envelopes."""
    if not config.enable_power_lines or config.num_power_lines == 0:
        return [], []
    rng = np.random.default_rng(config.seed + 9173)
    roads = road_layout(config)
    size = np.asarray(config.size)
    static_bounds = [o.aabb for o in obstacles]
    candidates = []
    offset = config.power_pole_road_offset + config.power_pole_diameter / 2
    margin = config.power_wire_max_sway + config.power_wire_radius + .3
    for road in roads:
        # Exclude clipped edge roads where an outer support cannot fit.
        if road.low - offset <= config.power_pole_diameter / 2 or road.high + offset >= size[road.cross_axis] - config.power_pole_diameter / 2:
            continue
        step = max(.75, min(2., config.power_line_spacing / 2))
        for along in np.arange(margin, road.length - margin, step):
            height = min(rng.uniform(*config.power_pole_height_range), size[2] - margin)
            a = np.zeros(3)
            a[road.axis], a[road.cross_axis], a[2] = along, road.low - offset, height
            b = a.copy()
            b[road.cross_axis] = road.high + offset
            span = PowerLine(a, b, config, wind)
            span.road = road
            low, high = span.swept_bounds
            if np.any(low < 0) or np.any(high > size):
                continue
            poles = [Obstacle(kind="power_pole", geometry="cylinder",
                              position=np.array([anchor[0], anchor[1], height / 2]),
                              dimensions=np.array([config.power_pole_diameter] * 2 + [height]),
                              color=(.38, .32, .24, 1)) for anchor in (a, b)]
            if any(overlaps(pole.aabb, other.bounds(size[2]), .05) for pole in poles for other in roads):
                continue  # Do not put supports on road intersections.
            envelopes = [span.swept_bounds] + [pole.aabb for pole in poles]
            if any(overlaps(envelope, obstacle, config.min_clearance)
                   for envelope in envelopes for obstacle in static_bounds):
                continue
            if any(overlaps(envelope, (point, point), config.start_goal_clearance)
                   for envelope in envelopes for point in (config.start, config.goal)):
                continue
            footprint = (np.min([v[0] for v in envelopes], axis=0),
                         np.max([v[1] for v in envelopes], axis=0))
            candidates.append((span, poles, footprint))
    rng.shuffle(candidates)
    spans, poles, footprints = [], [], []
    while candidates and len(spans) < config.num_power_lines:
        # Farthest-first selection avoids clustering even above the minimum gap.
        index = max(range(len(candidates)),
                    key=lambda i: min(bounds_distance(candidates[i][2], old, 2) for old in footprints)) if footprints else 0
        span, supports, footprint = candidates.pop(index)
        if any(bounds_distance(footprint, old, 2) <= max(config.power_line_spacing, config.min_clearance)
               for old in footprints):
            continue
        spans.append(span)
        poles.extend(supports)
        footprints.append(footprint)
    if len(spans) < config.num_power_lines:
        warnings.warn(f"Placed {len(spans)}/{config.num_power_lines} power lines: insufficient clear roadside space "
                      f"with {config.power_line_spacing:g} m spacing", RuntimeWarning, stacklevel=2)
    return spans, poles
