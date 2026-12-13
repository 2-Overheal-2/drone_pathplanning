"""Common rain controls for the simulation entry points."""
import argparse

from world.weather import WeatherConfig


def _unit_interval(text):
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("expected a value in [0, 1]")
    return value


def _seed(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("expected a non-negative seed")
    return value


def add_rain_arguments(parser):
    parser.add_argument("--rain", type=_unit_interval, default=WeatherConfig.rain_intensity,
                        help="Rain intensity, 0 (dry) to 1 (heavy)")
    parser.add_argument("--rain-randomness", type=_unit_interval, default=WeatherConfig.rain_randomness,
                        help="Impact variability, 0 (steady pressure) to 1")
    parser.add_argument("--rain-seed", type=_seed, help="Fixed rain seed (default: episode weather seed)")


def weather_from_args(args):
    return WeatherConfig(enabled=args.wind is not None, wind_velocity=tuple(args.wind or [0, 0, 0]),
                         gust_amplitude=args.gust, turbulence=getattr(args, "turbulence", WeatherConfig.turbulence),
                         seed=args.seed, rain_intensity=args.rain, rain_randomness=args.rain_randomness,
                         rain_seed=args.rain_seed)
