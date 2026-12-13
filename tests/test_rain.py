from dataclasses import replace

import numpy as np
import pytest

from envs import Base3DEnv
from hover_demo import HoverDemoEnv
from world import ArenaConfig, WeatherConfig, WindField
from world.weather import rain_load


@pytest.mark.parametrize("settings", [
    {"rain_intensity": -0.01}, {"rain_intensity": 1.01}, {"rain_randomness": float("nan")},
    {"rain_randomness": 1.1}, {"rain_seed": -1}, {"rain_seed": 2.5},
    {"rain_force_n": float("inf")}, {"rain_impact_radius_m": -0.01},
])
def test_invalid_rain_settings(settings):
    with pytest.raises(ValueError, match="rain_"):
        WeatherConfig(**settings).validate()


def test_rain_bounds_and_independent_random_streams():
    weather = WeatherConfig(enabled=True, rain_intensity=.8, rain_randomness=1., rain_seed=17)
    times = np.arange(480) / 240
    samples = [rain_load(weather, time) for time in times]
    changed_wind = replace(weather, seed=53)
    changed_rain = replace(weather, rain_seed=18)
    assert samples[::-1] == [rain_load(changed_wind, time) for time in reversed(times)]
    assert samples != [rain_load(changed_rain, time) for time in times]
    np.testing.assert_array_equal(WindField(weather).velocity([1, 2, 3], .4),
                                  WindField(changed_rain).velocity([1, 2, 3], .4))
    mean = weather.rain_intensity * weather.rain_force_n
    downforce = np.array([-sample.force_z_n for sample in samples])
    moments = np.linalg.norm([sample.torque_xy_nm for sample in samples], axis=1)
    assert 0 < downforce.min() < mean < downforce.max() <= 3.5 * mean
    assert moments.min() == 0 < moments.max() <= 3 * mean * weather.rain_impact_radius_m
    assert rain_load(WeatherConfig(), 1.).force_z_n == 0


def test_steady_rain_causes_vertical_descent_without_rotation():
    weather = WeatherConfig(rain_intensity=.75, rain_randomness=0.)
    env = HoverDemoEnv(weather=weather, controller="open-loop", gui=False, output=None)
    try:
        env.reset()
        for _ in range(60):
            result, row = env.control_step()
        assert row["rain_force_z_n"] == pytest.approx(-.75 * weather.rain_force_n)
        assert result[4]["rain_torque_xy_nm"] == [0., 0.]
        assert abs(row["roll_deg"]) + abs(row["pitch_deg"]) < 1e-6
        assert row["height_error_m"] == pytest.approx(row["rain_force_z_n"] / (2 * env.M), rel=.03)
    finally:
        env.close()


def test_rain_motion_replays_across_reset_and_control_rates():
    config = ArenaConfig(scenario="empty", start=(2., 2., 3.), goal=(8., 8., 3.),
                         weather=WeatherConfig(rain_intensity=1., rain_randomness=1., rain_seed=17))
    runs = []
    for frequency in (30, 60):
        env = Base3DEnv(world_config=config, ctrl_freq=frequency, gui=False, metrics_dir=None)
        try:
            for _ in range(2):
                _, info = env.reset(seed=42)
                assert info["rain_force_z_n"] == 0
                loads = []
                for _ in range(frequency // 2):
                    *_, info = env.step(np.zeros((1, 4)))
                    loads.append([info["rain_force_z_n"], *info["rain_torque_xy_nm"]])
                state = env._getDroneStateVector(0)
                assert state[2] < config.start[2]
                assert np.linalg.norm(state[7:9]) > 1e-4
                runs.append(np.r_[state[:16], np.mean(loads, axis=0)])
        finally:
            env.close()
    for run in runs[1:]:
        np.testing.assert_allclose(run, runs[0], atol=1e-10)
