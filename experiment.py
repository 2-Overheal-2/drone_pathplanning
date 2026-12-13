"""Run repeatable planner/policy experiments with automatic metrics."""
import argparse
from dataclasses import replace
import time

from algorithms.adapter import AlgorithmAdapter
from algorithms.policies.dummy import DummyPolicyController
from envs.base_3d_env import Base3DEnv
from planners.direct import DirectPlanner
from simulation.runner import SimulationRunner
from utils.weather_cli import add_rain_arguments, weather_from_args
from world import ArenaConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["direct", "dummy", "ppo"], default="direct")
    parser.add_argument("--model", help="PPO model path (for --algorithm ppo)")
    parser.add_argument("--scenario", choices=["empty", "city", "forest"], default="empty")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=30.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wind", nargs=3, type=float, default=None)
    parser.add_argument("--gust", type=float, default=.6)
    add_rain_arguments(parser)
    parser.add_argument("--power-lines", type=int, default=0)
    parser.add_argument("--line-spacing", type=float, default=5.)
    parser.add_argument("--birds", type=int, default=0)
    parser.add_argument("--bird-height", type=float, default=4.)
    parser.add_argument("--bird-speed", type=float, default=1.5)
    parser.add_argument("--output", default="results")
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.algorithm == "ppo":
        if not args.model:
            parser.error("--model is required for PPO")
        from algorithms.policies.ppo import PPOPolicyController
        algorithm = PPOPolicyController(args.model)
    else:
        algorithm = DirectPlanner() if args.algorithm == "direct" else DummyPolicyController()
    weather = weather_from_args(args)
    config = ArenaConfig(scenario=args.scenario, seed=args.seed, weather=weather,
                         enable_power_lines=args.power_lines > 0, num_power_lines=args.power_lines,
                         power_line_spacing=args.line_spacing, num_birds=args.birds,
                         bird_height=args.bird_height, bird_speed=args.bird_speed,
                         goal=(8., 8., 3.))
    env = Base3DEnv(world_config=config, gui=args.gui, episode_length=args.seconds, metrics_dir=args.output)
    runner = SimulationRunner(env, AlgorithmAdapter(algorithm))
    try:
        for index in range(args.episodes):
            seed = args.seed + index
            env.world_config = replace(config, seed=seed, weather=replace(weather, seed=seed))
            runner.reset(seed=seed)
            while True:
                result = runner.planner_step() if args.algorithm == "direct" else runner.policy_step()
                if args.gui:
                    time.sleep(1 / env.CTRL_FREQ)
                if result[2] or result[3]:
                    metrics = result[4]["episode_metrics"]
                    print(f"Episode {index+1}: {metrics['termination_reason']}; "
                          f"distance={metrics['path_length_m']:.3f} m; time={metrics['simulation_time_s']:.3f} s")
                    break
        print(f"Results: {env.metrics.output_dir}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
