"""Faceted foliage and bark atlas with separate simplified collisions."""
import numpy as np
import pybullet as p
from world.models.base import ObjectModel
from world.models.building import ASSETS


class TreeModel(ObjectModel):
    def __init__(self, height, trunk_diameter, crown_diameter,
                 trunk_color=(1,1,1,1), crown_color=(1,1,1,1), detailed=True):
        self.height, self.trunk_diameter, self.crown_diameter = map(float, (height,trunk_diameter,crown_diameter))
        self.trunk_color, self.crown_color = tuple(trunk_color), tuple(crown_color)
        self.detailed = detailed
        if not np.isfinite([height,trunk_diameter,crown_diameter]).all() or min(height,trunk_diameter,crown_diameter) <= 0:
            raise ValueError('Tree dimensions must be finite and positive')

    @property
    def kind(self):
        return 'tree'

    @property
    def bounding_dimensions(self):
        return np.array([max(self.trunk_diameter,self.crown_diameter)]*2+[self.height])

    def spawn(self, client_id, position, orientation=(0,0,0,1), mass=0.):
        h, d = self.height, self.crown_diameter
        positions = [[0,0,-h*.25],[0,0,h*.03],[0,0,h*.30]]
        scales = [[self.trunk_diameter,self.trunk_diameter,h*.5],[d,d,h*.5],[d*.75,d*.75,h*.4]]
        if self.detailed:
            visual = p.createVisualShapeArray(
                shapeTypes=[p.GEOM_MESH]*3,
                fileNames=[str(ASSETS/'trunk.obj'),str(ASSETS/'crown.obj'),str(ASSETS/'crown.obj')],
                meshScales=scales, visualFramePositions=positions,
                rgbaColors=[self.trunk_color,self.crown_color,self.crown_color], physicsClientId=client_id)
        else:
            visual = p.createVisualShapeArray(
                shapeTypes=[p.GEOM_CYLINDER,p.GEOM_BOX,p.GEOM_BOX],
                radii=[self.trunk_diameter/2,0,0], lengths=[h*.5,0,0],
                halfExtents=[[0,0,0],np.array(scales[1])/2,np.array(scales[2])/2],
                visualFramePositions=positions, rgbaColors=[[.4,.25,.1,1],[.2,.5,.2,1],[.2,.5,.2,1]],
                physicsClientId=client_id)
        collision = p.createCollisionShapeArray(
            shapeTypes=[p.GEOM_CYLINDER,p.GEOM_BOX,p.GEOM_BOX],
            radii=[self.trunk_diameter/2,0,0], lengths=[h*.5,0,0],
            halfExtents=[[0,0,0],np.array(scales[1])/2,np.array(scales[2])/2],
            collisionFramePositions=positions, physicsClientId=client_id)
        body = p.createMultiBody(baseMass=mass,baseCollisionShapeIndex=collision,baseVisualShapeIndex=visual,
                                 basePosition=position,baseOrientation=orientation,physicsClientId=client_id)
        if self.detailed:
            texture = p.loadTexture(str(ASSETS/'tree.png'),physicsClientId=client_id)
            p.changeVisualShape(body,-1,textureUniqueId=texture,physicsClientId=client_id)
        return body
