"""Camera-local GUI streaks. No collision bodies or physics random samples."""
import math

import numpy as np
import pybullet as p


class RainVisuals:
    def __init__(self, client_id, seed):
        self.client_id = client_id
        self.lines = []
        self.frame = -1
        rng = np.random.default_rng([seed, 0x44524F50])
        self.starts = rng.random((64, 3))
        self.speeds = rng.uniform(4., 6., (len(self.starts), 1))

    def clear(self, keep=0):
        while len(self.lines) > keep:
            p.removeUserDebugItem(self.lines.pop(), physicsClientId=self.client_id)

    def update(self, weather, simulation_time):
        count = math.ceil(len(self.starts) * weather.rain_intensity)
        frame = int(simulation_time * 24)
        if frame == self.frame and len(self.lines) == count:
            return
        self.frame = frame
        self.clear(count)
        if not count:
            return
        camera = p.getDebugVisualizerCamera(physicsClientId=self.client_id)
        width = max(1., camera[10] * 1.5)
        centre = np.array(camera[11])
        centre[2] = max(centre[2], width / 2)
        velocity = np.zeros((count, 3))
        if weather.enabled:
            velocity[:, :2] = np.asarray(weather.wind_velocity[:2]) * 0.35
        velocity[:, 2:] = -self.speeds[:count]
        heads = centre + (self.starts[:count] * width + velocity * simulation_time) % width - width / 2
        tails = heads - velocity * min(0.05, width * 0.005)
        for index, (head, tail) in enumerate(zip(heads, tails)):
            if index == len(self.lines):
                self.lines.append(-1)
            self.lines[index] = p.addUserDebugLine(head, tail, [.3, .6, .9], 1.,
                                                   replaceItemUniqueId=self.lines[index],
                                                   physicsClientId=self.client_id)
