"""Textured low-poly building with a separate conservative box collider."""
from pathlib import Path
import numpy as np
import pybullet as p
from world.models.base import ObjectModel

ASSETS = Path(__file__).resolve().parents[2] / 'assets' / 'environment'


class BuildingModel(ObjectModel):
    def __init__(self, width, depth, height, color=(1., 1., 1., 1.)):
        self.width, self.depth, self.height = float(width), float(depth), float(height)
        self.color = tuple(color)
        if not np.isfinite(self.bounding_dimensions).all() or min(width, depth, height) <= 0:
            raise ValueError('Building dimensions must be finite and positive')

    @property
    def kind(self):
        return 'building'

    @property
    def bounding_dimensions(self):
        return np.array([self.width, self.depth, self.height])

    def spawn(self, client_id, position, orientation=(0, 0, 0, 1), mass=0.):
        collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=self.bounding_dimensions / 2,
                                          physicsClientId=client_id)
        visual = p.createVisualShape(p.GEOM_MESH, fileName=str(ASSETS / 'building.obj'),
                                    meshScale=self.bounding_dimensions, rgbaColor=self.color,
                                    physicsClientId=client_id)
        body = p.createMultiBody(baseMass=mass, baseCollisionShapeIndex=collision,
                                 baseVisualShapeIndex=visual, basePosition=position,
                                 baseOrientation=orientation, physicsClientId=client_id)
        texture = p.loadTexture(str(ASSETS / 'building.png'), physicsClientId=client_id)
        p.changeVisualShape(body, -1, textureUniqueId=texture, physicsClientId=client_id)
        return body
