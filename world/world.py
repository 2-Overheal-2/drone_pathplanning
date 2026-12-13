from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pybullet as p

from world.config import ArenaConfig

from world.models.building import ASSETS

from world.objects import (
    DynamicObject,
    Obstacle,
)

from world.scenarios import make_scenario
from world.weather import WindField
from world.rain_visuals import RainVisuals
from world.power_lines import generate_power_lines
from world.roads import road_layout
from world.traffic import generate_traffic


Point3D = Tuple[
    float,
    float,
    float,
]


@dataclass(frozen=True)
class EnvironmentSnapshot:
    """
    Нейтральное описание текущего состояния среды.

    Этот объект используется как контракт между:

        SimulationWorld
            ↓
        AlgorithmAdapter
            ↓
        PathPlanner / PolicyController

    PyBullet body_id сюда намеренно не передаются.
    """

    bounds: Tuple[
        Point3D,
        Point3D,
    ]

    start: Point3D
    goal: Point3D

    static_obstacles: list
    dynamic_obstacles: list
    simulation_time: float = 0.0
    weather: dict | None = None


class SimulationWorld:
    """
    Основной класс окружающего мира.

    Отвечает за:

    - генерацию сценария;
    - создание объектов в PyBullet;
    - динамические объекты;
    - EnvironmentSnapshot;
    - collision queries;
    - reset среды.

    Не отвечает за:

    - управление дроном;
    - PPO;
    - A* / RRT / PRM;
    - reward;
    - action space.
    """

    def __init__(
        self,
        config: ArenaConfig,
        client_id: int,
    ):
        config.validate()

        self.config = config
        self.wind = WindField(config.weather)
        self.power_lines = []
        self.decoration_ids = []
        self.rain_visuals = None
        self.simulation_time = 0.0

        self.client_id = int(
            client_id
        )

        self.static_obstacles: List[
            Obstacle
        ] = []

        self.dynamic_objects: List[
            DynamicObject
        ] = []

        self.floor_id: Optional[
            int
        ] = None

        self.generated = False
        self.spawned = False

    # =========================================================
    # GENERATION
    # =========================================================

    def generate(
        self,
    ) -> "SimulationWorld":
        """
        Сгенерировать логическое описание мира.

        На этом этапе PyBullet bodies
        ещё не создаются.
        """

        self.config.validate()
        if self.spawned:
            self.remove_bodies()
        self.wind = WindField(self.config.weather)
        self.simulation_time = 0.0

        rng = np.random.default_rng(
            self.config.seed
        )

        scenario = make_scenario(
            self.config.scenario
        )

        self.static_obstacles = (
            scenario.generate(
                self.config,
                rng,
            )
        )

        self.power_lines, poles = generate_power_lines(self.config, self.static_obstacles, self.wind)
        self.static_obstacles.extend(poles)
        self.dynamic_objects = self._generate_dynamic_objects()

        self.generated = True
        self.spawned = False

        return self

    # =========================================================
    # SPAWN
    # =========================================================

    def spawn(
        self,
        create_floor: bool = True,
    ) -> None:
        """
        Создать все объекты мира в PyBullet.

        create_floor=True:
            standalone SimulationWorld.

        create_floor=False:
            используется внутри Base3DEnv,
            потому что BaseAviary уже создаёт plane.
        """

        if not self.generated:
            self.generate()
        if self.spawned:
            return

        self._spawn_floor(create_collision=create_floor)

        for obstacle in (
            self.static_obstacles
        ):
            obstacle.spawn(
                self.client_id
            )

        for dynamic_object in (
            self.dynamic_objects
        ):
            dynamic_object.spawn(
                self.client_id
            )

        for span in self.power_lines:
            span.spawn(self.client_id)
        if p.getConnectionInfo(physicsClientId=self.client_id)["connectionMethod"] == p.GUI:
            self.rain_visuals = RainVisuals(self.client_id, self.config.weather.effective_rain_seed)
        self.simulation_time = 0.0
        self.spawned = True

    # =========================================================
    # UPDATE
    # =========================================================

    def update(
        self,
        simulation_time: float,
    ) -> None:
        """
        Обновить динамические объекты.

        Статические объекты не изменяются.
        """

        if not self.spawned:
            return

        if not np.isfinite(simulation_time) or simulation_time < 0:
            raise ValueError("simulation_time must be finite and non-negative")

        self.simulation_time = float(simulation_time)
        if self.rain_visuals is not None:
            self.rain_visuals.update(self.config.weather, simulation_time)
        for span in self.power_lines:
            span.update(simulation_time, self.client_id)

        for dynamic_object in (
            self.dynamic_objects
        ):
            dynamic_object.update(
                simulation_time,
                self.client_id,
            )

    # =========================================================
    # SNAPSHOT
    # =========================================================

    def snapshot(
        self,
    ) -> EnvironmentSnapshot:
        """
        Получить нейтральное описание текущего мира.

        Snapshot можно безопасно передавать
        внешнему алгоритму навигации.
        """

        size_x = float(
            self.config.size[0]
        )

        size_y = float(
            self.config.size[1]
        )

        size_z = float(
            self.config.size[2]
        )

        return EnvironmentSnapshot(
            bounds=(
                (
                    0.0,
                    0.0,
                    0.0,
                ),
                (
                    size_x,
                    size_y,
                    size_z,
                ),
            ),

            start=tuple(
                float(value)
                for value
                in self.config.start
            ),

            goal=tuple(
                float(value)
                for value
                in self.config.goal
            ),

            static_obstacles=[
                obstacle.export()
                for obstacle
                in self.static_obstacles
            ],

            dynamic_obstacles=[
                dynamic_object.export()
                for dynamic_object
                in self.dynamic_objects
            ] + [span.export() for span in self.power_lines],
            simulation_time=self.simulation_time,
            weather={"enabled": self.config.weather.enabled or self.config.weather.rain_intensity > 0,
                     "wind_enabled": self.config.weather.enabled,
                     "rain_seed": self.config.weather.effective_rain_seed,
                     "config": asdict(self.config.weather),
                     "wind_at_start": self.wind.velocity(self.config.start, self.simulation_time).tolist(),
                     "mean_velocity": list(self.config.weather.wind_velocity)},
        )

    # =========================================================
    # RESET
    # =========================================================

    def reset(
        self,
        regenerate: bool = False,
        create_floor: bool = True,
        pybullet_was_reset: bool = False,
    ) -> None:
        """
        Перезапустить окружающую среду.

        regenerate=False:
            использовать старое расположение объектов.

        regenerate=True:
            сгенерировать новую сцену.

        pybullet_was_reset=False:
            SimulationWorld сам удаляет свои bodies.

        pybullet_was_reset=True:
            BaseAviary уже вызвал resetSimulation().

            В этом случае старые body_id уже
            не существуют, поэтому удалять их нельзя.
        """

        if pybullet_was_reset:
            self._clear_body_ids()

            self.spawned = False

        else:
            self.remove_bodies()

        self.wind = WindField(self.config.weather)
        for span in self.power_lines:
            span.wind = self.wind
            span.reset()

        if regenerate:
            self.generate()

        self.spawn(
            create_floor=create_floor
        )

    # =========================================================
    # REMOVE
    # =========================================================

    def remove_bodies(
        self,
    ) -> None:
        """
        Удалить из PyBullet только объекты,
        принадлежащие SimulationWorld.

        Дрон этим методом не удаляется.
        """

        if not p.isConnected(
            self.client_id
        ):
            self._clear_body_ids()

            self.spawned = False

            return

        if self.rain_visuals is not None:
            self.rain_visuals.clear()
        existing_body_ids = {
            p.getBodyUniqueId(
                index,
                physicsClientId=(
                    self.client_id
                ),
            )
            for index
            in range(
                p.getNumBodies(
                    physicsClientId=(
                        self.client_id
                    ),
                )
            )
        }

        body_ids = list(self.decoration_ids)

        if self.floor_id is not None:
            body_ids.append(
                self.floor_id
            )

        for obstacle in (
            self.static_obstacles
        ):
            if obstacle.body_id is not None:
                body_ids.append(
                    obstacle.body_id
                )

        for dynamic_object in (
            self.dynamic_objects
        ):
            if (
                dynamic_object.body_id
                is not None
            ):
                body_ids.append(
                    dynamic_object.body_id
                )

        for span in self.power_lines:
            body_ids.extend(span.body_ids)
        for body_id in body_ids:
            if body_id in existing_body_ids:
                p.removeBody(
                    body_id,
                    physicsClientId=(
                        self.client_id
                    ),
                )

        self._clear_body_ids()

        self.spawned = False

    def _clear_body_ids(
        self,
    ) -> None:
        """
        Забыть PyBullet body_id.

        Этот метод ничего физически
        из PyBullet не удаляет.
        """

        self.floor_id = None
        self.rain_visuals = None
        self.decoration_ids.clear()
        for span in self.power_lines:
            span.body_ids.clear()

        for obstacle in (
            self.static_obstacles
        ):
            obstacle.body_id = None

        for dynamic_object in (
            self.dynamic_objects
        ):
            dynamic_object.body_id = None

    # =========================================================
    # COLLISION QUERIES
    # =========================================================

    def distance_to_nearest_obstacle(
        self,
        position: Sequence[float],
    ) -> float:
        """
        Расстояние от точки до ближайшего
        статического или динамического препятствия.

        Пока используется AABB.
        """

        point = np.asarray(
            position,
            dtype=float,
        )

        if point.shape != (3,):
            raise ValueError(
                "position должен содержать 3 координаты."
            )

        minimum_distance = float("inf")
        for obstacle in self.static_obstacles + self.dynamic_objects:
            low, high = obstacle.aabb
            distance = float(np.linalg.norm(np.maximum(np.maximum(low - point, point - high), 0)))
            minimum_distance = min(minimum_distance, distance)
        for span in self.power_lines:
            minimum_distance = min(minimum_distance, span.distance(point))
        return minimum_distance

    def check_collision(
        self,
        position: Sequence[float],
        radius: float = 0.0,
    ) -> bool:
        """
        Проверить столкновение точки/сферы
        с препятствием.

        radius=0:
            обычная точка.

        radius>0:
            приближённая сферическая модель дрона.
        """

        if radius < 0.0:
            raise ValueError(
                "radius не может быть отрицательным."
            )

        distance = (
            self.distance_to_nearest_obstacle(
                position
            )
        )

        return (
            distance
            <= float(radius)
        )

    # =========================================================
    # FLOOR
    # =========================================================

    def _spawn_floor(self, create_collision=True):
        sx, sy, _ = self.config.size
        collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=[sx/2, sy/2, .05],
                                            physicsClientId=self.client_id) if create_collision else -1
        visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[sx/2, sy/2, .05],
                                     rgbaColor=[1,1,1,1] if self.config.detailed_visuals else [.7,.7,.7,1],
                                     physicsClientId=self.client_id)
        self.floor_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=collision,
                                          baseVisualShapeIndex=visual, basePosition=[sx/2,sy/2,-.049],
                                          physicsClientId=self.client_id)
        if not self.config.detailed_visuals:
            return
        texture = p.loadTexture(str(ASSETS / "ground.png"), physicsClientId=self.client_id)
        p.changeVisualShape(self.floor_id, -1, textureUniqueId=texture, physicsClientId=self.client_id)
        roads = road_layout(self.config)
        if not roads:
            return
        asphalt = p.loadTexture(str(ASSETS / "asphalt.png"), physicsClientId=self.client_id)
        for road in roads:
            dimensions = [sx,sy,.002]
            dimensions[road.cross_axis] = road.high-road.low
            center = [sx/2,sy/2,.003 + road.axis*.001]
            center[road.cross_axis] = road.center
            shape = p.createVisualShape(p.GEOM_BOX, halfExtents=np.array(dimensions)/2,
                                         rgbaColor=[1,1,1,1], physicsClientId=self.client_id)
            body = p.createMultiBody(baseMass=0,baseVisualShapeIndex=shape,basePosition=center,
                                     physicsClientId=self.client_id)
            p.changeVisualShape(body,-1,textureUniqueId=asphalt,physicsClientId=self.client_id)
            self.decoration_ids.append(body)

    def _generate_dynamic_objects(self) -> List[DynamicObject]:
        return generate_traffic(self.config, self.static_obstacles, self.power_lines)
