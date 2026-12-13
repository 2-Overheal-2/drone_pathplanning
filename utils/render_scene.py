"""Render a scene using Bullet's CPU renderer, without opening a window."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import pybullet as p
from world import ArenaConfig, SimulationWorld, WeatherConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["city", "forest"], default="city")
    parser.add_argument("--output", default="results/scene.png")
    parser.add_argument("--birds", type=int, default=0)
    args = parser.parse_args()
    client = p.connect(p.DIRECT)
    try:
        config = ArenaConfig(scenario=args.scenario, density=.12, enable_power_lines=True,
                             num_birds=args.birds,
                             weather=WeatherConfig(enabled=True, wind_velocity=(0,3,0)))
        world = SimulationWorld(config, client).generate()
        world.spawn()
        world.update(2.)
        view = p.computeViewMatrixFromYawPitchRoll([10,10,2],25,35,-38,0,2)
        projection = p.computeProjectionMatrixFOV(55,1.5,.1,100)
        _,_,rgba,_,_ = p.getCameraImage(1200,800,view,projection,
                                       lightDirection=[-3,-4,8],shadow=1,
                                       renderer=p.ER_TINY_RENDERER,physicsClientId=client)
        path = Path(args.output)
        path.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(np.asarray(rgba,dtype=np.uint8).reshape(800,1200,4)).convert("RGB").save(path)
        print(path)
    finally:
        p.disconnect(physicsClientId=client)


if __name__ == "__main__":
    main()
