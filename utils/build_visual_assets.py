"""Rebuild original low-poly meshes and texture atlases (requires Pillow)."""
from pathlib import Path
import math
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1] / "assets" / "environment"


class Mesh:
    def __init__(self):
        self.lines = ["# Original procedural asset for the UAV demonstration stand"]
        self.count = 0

    def face(self, vertices, uv):
        indices = []
        for point, tex in zip(vertices, uv):
            self.count += 1
            self.lines += ["v " + " ".join(map(str, point)), "vt " + " ".join(map(str, tex))]
            indices.append(f"{self.count}/{self.count}")
        for i in range(1, len(indices) - 1):
            self.lines.append("f " + " ".join([indices[0], indices[i], indices[i + 1]]))

    def box(self, low, high):
        x, y, z = low
        X, Y, Z = high
        faces = [[(x,y,z),(X,y,z),(X,y,Z),(x,y,Z)],
                 [(X,Y,z),(x,Y,z),(x,Y,Z),(X,Y,Z)],
                 [(x,Y,z),(x,y,z),(x,y,Z),(x,Y,Z)],
                 [(X,y,z),(X,Y,z),(X,Y,Z),(X,y,Z)],
                 [(x,y,Z),(X,y,Z),(X,Y,Z),(x,Y,Z)],
                 [(x,Y,z),(X,Y,z),(X,y,z),(x,y,z)]]
        for i, vertices in enumerate(faces):
            u0, u1 = (.01, .49) if i < 4 else (.51, .99)
            self.face(vertices, [(u0,.01),(u1,.01),(u1,.99),(u0,.99)])

    def write(self, name):
        (ROOT / name).write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    building = Mesh()
    building.box((-.5,-.5,-.5),(.5,.5,.40))
    building.box((-.5,-.5,.40),(.5,.5,.435))
    building.box((.10,-.25,.435),(.35,0,.5))
    building.write("building.obj")
    for name, rings, texture_half in [
        ("crown.obj", [(-.5,.12),(-.28,.42),(.08,.5),(.35,.32),(.5,.05)], .5),
        ("trunk.obj", [(-.5,.5),(.5,.36)], 0),
    ]:
        mesh = Mesh()
        for (z0,r0),(z1,r1) in zip(rings[:-1], rings[1:]):
            for i in range(8):
                a, b = i * math.pi / 4, (i+1) * math.pi / 4
                mesh.face([(r0*math.cos(a),r0*math.sin(a),z0),
                           (r0*math.cos(b),r0*math.sin(b),z0),
                           (r1*math.cos(b),r1*math.sin(b),z1),
                           (r1*math.cos(a),r1*math.sin(a),z1)],
                          [(texture_half+.01,.01),(texture_half+.49,.01),
                           (texture_half+.49,.99),(texture_half+.01,.99)])
        for z,r in (rings[0],rings[-1]):
            vertices = [(r*math.cos(i*math.pi/4),r*math.sin(i*math.pi/4),z) for i in range(8)]
            if z < 0: vertices.reverse()
            mesh.face(vertices, [(texture_half+.25,.5)]*8)
        mesh.write(name)
    image = Image.new("RGB", (256,256), (180,171,153))
    draw = ImageDraw.Draw(image)
    draw.rectangle((128,0,255,255), fill=(74,82,87))
    for y in range(12,256,40):
        draw.line((0,y+28,127,y+28), fill=(149,142,129), width=3)
        for x in range(10,128,28):
            draw.rectangle((x,y,x+15,y+22), fill=(217,211,184))
            draw.rectangle((x+2,y+2,x+13,y+19), fill=(49,87,108))
            draw.line((x+8,y+2,x+8,y+19), fill=(117,148,151))
    for y in range(0,256,32):
        draw.line((128,y,255,y), fill=(94,103,108))
    image.save(ROOT / "building.png")
    image = Image.new("RGB", (256,256), (110,78,48))
    draw = ImageDraw.Draw(image)
    draw.rectangle((128,0,255,255), fill=(63,123,63))
    for x in range(0,128,11):
        draw.line((x,0,x+5,255), fill=(78,56,38), width=3)
    for y in range(0,256,24):
        for x in range(132,256,22):
            draw.polygon([(x,y+12),(x+8,y),(x+17,y+14),(x+6,y+20)], fill=(80,143,72))
    image.save(ROOT / "tree.png")
    for name, base in [("ground.png",(101,122,78)),("asphalt.png",(91,97,101))]:
        image = Image.new("RGB",(64,64),base)
        pixels = image.load()
        for y in range(64):
            for x in range(64):
                delta = ((x*31+y*17+x*y*3) % 13) - 6
                pixels[x,y] = tuple(c+delta for c in base)
        image.save(ROOT / name)


if __name__ == "__main__":
    build()
