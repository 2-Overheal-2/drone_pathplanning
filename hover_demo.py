"""Hold position in wind and rain; compare PID stabilization with open-loop hover RPM."""
import argparse
import csv
from dataclasses import asdict, replace
from pathlib import Path
import time

import numpy as np
import pybullet as p
from gymnasium import spaces
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl

from envs import Base3DEnv
from simulation.metrics import atomic_json
from utils.weather_cli import add_rain_arguments, weather_from_args
from world import ArenaConfig, WeatherConfig, WindField


class HoverDemoEnv(Base3DEnv):
    """Demo-only RPM interface; existing navigation/PPO environments are unchanged."""

    def __init__(self, position=(6., 6., 3.), weather=None, duration=60., gui=True,
                 output="results/hover", controller="pid", seed=42):
        if controller not in {"pid", "open-loop"}:
            raise ValueError("controller must be pid or open-loop")
        config = ArenaConfig(size=(12.,12.,8.), scenario="empty", start=tuple(position),
                             goal=tuple(position), enable_dynamic_objects=False, seed=seed,
                             weather=weather or WeatherConfig(enabled=True, wind_velocity=(3.,0.,0.), seed=seed))
        super().__init__(world_config=config, episode_length=duration, gui=gui, metrics_dir=output,
                         pyb_freq=240, ctrl_freq=60)
        self.controller_mode = controller
        self.controller = DSLPIDControl(drone_model=self.DRONE_MODEL)
        self.action_space = spaces.Box(0., float(self.MAX_RPM), shape=(1,4), dtype=np.float32)
        self.metrics.algorithm = "HoverPID" if controller == "pid" else "HoverOpenLoop"
        self.metrics.algorithm_type = "hover_demo"

    def _preprocessAction(self, action):
        rpm = np.asarray(action, dtype=float)
        if rpm.shape != (1,4) or not np.isfinite(rpm).all():
            raise ValueError("Hover demo expects finite motor RPMs with shape (1, 4)")
        rpm = np.clip(rpm, 0., self.MAX_RPM)
        self.action_buffer.append(2*rpm/self.MAX_RPM-1)
        return rpm

    def reset(self, seed=None, options=None):
        if hasattr(self, "controller"):
            self.controller.reset()
        return super().reset(seed=seed, options=options)

    def _target_reached(self, drone_pos):
        # Reaching the hover point starts the experiment rather than ending it.
        return False

    def close(self):
        if self._closed:
            return
        if p.isConnected(self.CLIENT):
            super().close()
        else:
            if self.metrics.active and self.metrics.physics_steps:
                self.metrics.finish("interrupted")
            self._closed = True

    def _computeReward(self):
        self._observe_physics()
        return -float(np.linalg.norm(self._getDroneStateVector(0)[:3]-self.target))

    def _setup_target_marker(self):
        for axis, color in enumerate(([1,.2,.2],[.2,1,.2],[.2,.5,1])):
            delta = np.zeros(3)
            delta[axis] = .15
            p.addUserDebugLine(self.target-delta, self.target+delta, color, 2, physicsClientId=self.CLIENT)

    def _setup_camera(self):
        p.resetDebugVisualizerCamera(2., 40., -25., self.target.tolist(), physicsClientId=self.CLIENT)

    def control_step(self):
        state = self._getDroneStateVector(0)
        started = time.perf_counter()
        if self.controller_mode == "pid":
            rpm, _, _ = self.controller.computeControlFromState(
                control_timestep=1/self.CTRL_FREQ, state=state, target_pos=self.target)
        else:
            rpm = np.full(4, self.HOVER_RPM)
        self.metrics.record_algorithm(time.perf_counter()-started)
        result = self.step(np.asarray(rpm).reshape(1,4))
        state = self._getDroneStateVector(0)
        error = state[:3]-self.target
        row = {"time_s": self._physics_ticks/self.PYB_FREQ,
               **dict(zip(("x_m","y_m","z_m"),map(float,state[:3]))),
               "position_error_m": float(np.linalg.norm(error)), "height_error_m": float(error[2]),
               "roll_deg": float(np.degrees(state[7])), "pitch_deg": float(np.degrees(state[8])),
               "speed_m_s": float(np.linalg.norm(state[10:13])),
               **dict(zip(("wind_x_m_s","wind_y_m_s","wind_z_m_s"), result[4]["wind_velocity"])),
               "rain_intensity": result[4]["rain_intensity"],
               "rain_randomness": self.world_config.weather.rain_randomness,
               "rain_force_z_n": result[4]["rain_force_z_n"],
               "rain_torque_x_nm": result[4]["rain_torque_xy_nm"][0],
               "rain_torque_y_nm": result[4]["rain_torque_xy_nm"][1],
               "rpm_max": float(np.max(np.clip(rpm,0,self.MAX_RPM))),
               "saturated": bool(np.any(rpm < 0) or np.any(rpm >= self.MAX_RPM))}
        return result, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wind", nargs=3, type=float, default=[3.,0.,0.])
    parser.add_argument("--gust", type=float, default=.6)
    parser.add_argument("--turbulence", type=float, default=.15)
    add_rain_arguments(parser)
    parser.add_argument("--position", nargs=3, type=float, default=[6.,6.,3.])
    parser.add_argument("--seconds", type=float, default=60.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--controller", choices=["pid","open-loop"], default="pid")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--output", default="results/hover")
    args = parser.parse_args()
    weather = weather_from_args(args)
    env = HoverDemoEnv(args.position, weather, args.seconds, not args.headless, args.output,
                       args.controller, args.seed)
    rows, events = [], [{"time_s":0., "weather":asdict(weather)}]
    sliders, label, arrow, error_line = [], -1, -1, -1
    env.reset(seed=args.seed)
    directory = Path(env.metrics.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if not args.headless:
        # Hide BaseAviary's motor override controls so they cannot bypass the PID.
        env.USER_DEBUG = False
        p.removeAllUserParameters(physicsClientId=env.CLIENT)
        for name, value in zip(("Wind X (m/s)","Wind Y (m/s)","Wind Z (m/s)","Gust (m/s)"),
                               [*weather.wind_velocity, weather.gust_amplitude]):
            low, high = (0.,max(4.,value)) if name.startswith("Gust") else (-max(8.,abs(value)),max(8.,abs(value)))
            sliders.append(p.addUserDebugParameter(name, low, high, value, physicsClientId=env.CLIENT))
        for name, value in (("Rain intensity", weather.rain_intensity), ("Rain randomness", weather.rain_randomness)):
            sliders.append(p.addUserDebugParameter(name, 0., 1., value, physicsClientId=env.CLIENT))
    reason = "interrupted"
    try:
        with (directory/"hover_samples.csv").open("w",newline="",encoding="utf-8") as stream:
            writer = None
            while p.isConnected(env.CLIENT):
                started = time.perf_counter()
                if sliders:
                    values = [p.readUserDebugParameter(s, physicsClientId=env.CLIENT) for s in sliders]
                    current = (*weather.wind_velocity, weather.gust_amplitude, weather.rain_intensity,
                               weather.rain_randomness)
                    values = [original if float(np.float32(original)) == value else value
                              for original, value in zip(current, values)]
                    updated = replace(weather, wind_velocity=tuple(values[:3]), gust_amplitude=values[3],
                                      rain_intensity=values[4], rain_randomness=values[5])
                    if updated != weather:
                        weather = updated
                        env.world_config = replace(env.world_config, weather=weather)
                        env.world.config = env.world_config
                        env.world.wind = WindField(weather)
                        events.append({"time_s":env._physics_ticks/env.PYB_FREQ, "weather":asdict(weather)})
                result, row = env.control_step()
                rows.append(row)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                if not args.headless:
                    position = env._getDroneStateVector(0)[:3]
                    wind = np.array([row[k] for k in ("wind_x_m_s","wind_y_m_s","wind_z_m_s")])
                    base = env.target + [0,0,.35]
                    label = p.addUserDebugText(
                        f"{args.controller} | t={row['time_s']:.1f}s | error={row['position_error_m']*100:.1f}cm\n"
                        f"wind={np.linalg.norm(wind):.1f}m/s | roll={row['roll_deg']:.1f} pitch={row['pitch_deg']:.1f}\n"
                        f"rain={row['rain_intensity']:.0%} | downforce={-1000 * row['rain_force_z_n']:.2f} mN",
                        env.target+[-.6,0,.65], textSize=1.15, textColorRGB=[.1,.1,.1],
                        replaceItemUniqueId=label, physicsClientId=env.CLIENT)
                    arrow = p.addUserDebugLine(base,base+wind*.12,[.15,.45,1.],3,
                                               replaceItemUniqueId=arrow,physicsClientId=env.CLIENT)
                    error_line = p.addUserDebugLine(env.target,position,[1.,.2,.1],3,
                                                    replaceItemUniqueId=error_line,physicsClientId=env.CLIENT)
                if result[2] or result[3]:
                    reason = result[4]["termination_reason"]
                    break
                if not args.headless:
                    time.sleep(max(0.,1/env.CTRL_FREQ-(time.perf_counter()-started)))
    except KeyboardInterrupt:
        pass
    except p.error:
        if p.isConnected(env.CLIENT):
            reason = "error"
            raise
    except Exception:
        reason = "error"
        raise
    finally:
        if rows:
            errors = np.array([r["position_error_m"] for r in rows])
            summary = {"controller":args.controller,"termination_reason":reason,
                       "simulation_time_s":rows[-1]["time_s"],"rms_position_error_m":float(np.sqrt(np.mean(errors**2))),
                       "max_position_error_m":float(errors.max()),"final_position_error_m":float(errors[-1]),
                       "saturation_fraction":float(np.mean([r["saturated"] for r in rows])),
                       "mean_rain_force_z_n":float(np.mean([r["rain_force_z_n"] for r in rows])),
                       "rain_seed":weather.effective_rain_seed,
                       "weather_history":events}
            atomic_json(directory/"hover_summary.json",summary)
            print(f"{reason}: RMS error={summary['rms_position_error_m']:.4f} m; max={errors.max():.4f} m")
        if env.metrics.active and rows:
            env.metrics.finish(reason)
        env.close()
        print(f"Results: {directory}")


if __name__ == "__main__":
    main()
