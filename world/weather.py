"""Seeded wind and rain disturbances, in SI units."""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np


@dataclass(frozen=True)
class WeatherConfig:
    enabled: bool = False
    wind_velocity: tuple[float, float, float] = (2.0, 0.0, 0.0)
    gust_amplitude: float = 0.6
    gust_frequency: float = 0.25
    turbulence: float = 0.15
    spatial_scale: float = 15.0
    air_density: float = 1.225
    drag_coefficient: float = 1.0
    drone_area: float = 0.003
    seed: int = 42
    rain_intensity: float = 0.0
    rain_randomness: float = 0.6
    rain_seed: int | None = None
    rain_force_n: float = 0.006
    rain_impact_radius_m: float = 0.012

    def validate(self):
        if len(self.wind_velocity) != 3 or not np.isfinite(self.wind_velocity).all():
            raise ValueError("wind_velocity must contain three finite values")
        for name in ("gust_amplitude", "gust_frequency", "turbulence", "drag_coefficient", "drone_area",
                     "rain_force_n", "rain_impact_radius_m"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name in ("spatial_scale", "air_density"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("weather seed must be a non-negative integer")
        for name in ("rain_intensity", "rain_randomness"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.rain_seed is not None and (type(self.rain_seed) is not int or self.rain_seed < 0):
            raise ValueError("rain_seed must be a non-negative integer or None")

    @property
    def effective_rain_seed(self):
        return self.seed if self.rain_seed is None else self.rain_seed


@dataclass(frozen=True)
class RainLoad:
    """Vertical force and equivalent horizontal point of application in world axes."""

    force_z_n: float = 0.0
    offset_x_m: float = 0.0
    offset_y_m: float = 0.0

    @property
    def torque_xy_nm(self):
        return self.offset_y_m * self.force_z_n, -self.offset_x_m * self.force_z_n


DRY = RainLoad()


@lru_cache(maxsize=128)
def _rain_event(seed, interval):
    """One randomly timed aggregate impact per 50 ms, independent of sample order."""
    rng = np.random.default_rng([seed, 0x5241494E, interval])
    start, amplitude, area, angle = rng.random(4)
    radius = math.sqrt(area)
    return start / 2, 0.5 + amplitude, radius * math.cos(math.tau * angle), radius * math.sin(math.tau * angle)


def rain_load(config: WeatherConfig, simulation_time: float) -> RainLoad:
    """Combine steady pressure at the centre with a 25 ms off-centre cosine pulse.

    The pulse has unit expected mean over a full interval and a peak below 6.
    At most half the mean load is stochastic; total force is bounded by 3.5 times
    the requested mean. Only the pulse contributes to the moment.
    """
    if not math.isfinite(simulation_time) or simulation_time < 0:
        raise ValueError("Rain requires finite non-negative simulation time")
    mean = config.rain_intensity * config.rain_force_n
    if not mean:
        return DRY
    fraction = 0.5 * config.rain_randomness
    if not fraction:
        return RainLoad(-mean)
    phase, interval = math.modf(simulation_time * 20)
    start, amplitude, offset_x, offset_y = _rain_event(config.effective_rain_seed, int(interval))
    pulse_phase = 2 * (phase - start)
    steady = mean * (1 - fraction)
    if not 0 < pulse_phase < 1:
        return RainLoad(-steady)
    pulse = mean * fraction * amplitude * 2 * (1 - math.cos(math.tau * pulse_phase))
    total = steady + pulse
    arm = config.rain_impact_radius_m * (pulse / total)
    return RainLoad(-total, arm * offset_x, arm * offset_y)


class WindField:
    """Continuous bounded field; sampling never consumes random state."""

    def __init__(self, config: WeatherConfig):
        config.validate()
        self.config = config
        rng = np.random.default_rng(config.seed)
        self.phases = rng.uniform(0, 2 * np.pi, (3, 3))
        self.directions = rng.normal(size=(3, 3))
        self.directions /= np.linalg.norm(self.directions, axis=1)[:, None]

    def velocity(self, position, simulation_time):
        c = self.config
        if not c.enabled:
            return np.zeros(3)
        position = np.asarray(position, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all() or not math.isfinite(simulation_time):
            raise ValueError("Wind samples require a finite position and time")
        mean = np.asarray(c.wind_velocity, dtype=float)
        norm = np.linalg.norm(mean)
        direction = mean / norm if norm > 1e-12 else np.array([1., 0., 0.])
        phase = 2 * np.pi * c.gust_frequency * simulation_time
        gust = direction * c.gust_amplitude * np.sin(phase + self.phases[0, 0])
        space = self.directions @ position / c.spatial_scale
        waves = np.sin(space[:, None] + phase * np.array([1.7, 2.3, 3.1]) + self.phases)
        return mean + gust + c.turbulence * waves.mean(axis=0)

    def force(self, position, velocity, simulation_time):
        """Fuselage drag: F = rho Cd A / 2 * |w-v| (w-v).

        Cd*A describes the body, separately from BaseAviary's optional rotor
        drag. Disabling weather removes this additional aerodynamic model.
        """
        if not self.config.enabled:
            return np.zeros(3)
        v = np.asarray(velocity, dtype=float)
        if v.shape != (3,) or not np.isfinite(v).all():
            raise ValueError("velocity must contain three finite values")
        relative = self.velocity(position, simulation_time) - v
        c = self.config
        return 0.5 * c.air_density * c.drag_coefficient * c.drone_area * np.linalg.norm(relative) * relative
