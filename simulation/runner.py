from __future__ import annotations

from typing import Optional, Sequence
import time
import numpy as np

from algorithms.adapter import AlgorithmAdapter
from algorithms.base import AlgorithmType

from planners.base import PlannerResult


class SimulationRunner:
    """
    Связывает среду и подключённый алгоритм.

    Для policy:
        observation
        -> algorithm
        -> action
        -> environment.step()

    Для planner:
        world.snapshot()
        -> algorithm
        -> path
    """

    def __init__(
        self,
        env,
        algorithm_adapter: AlgorithmAdapter,
    ):
        self.env = env

        self.algorithm_adapter = (
            algorithm_adapter
        )

        self.observation = None
        self.info = None
        self._path = None
        self._waypoint_index = 0
        self._controller = None
        if hasattr(env, "metrics"):
            env.metrics.algorithm = algorithm_adapter.algorithm.name
            env.metrics.algorithm_type = algorithm_adapter.algorithm_type.value

    @property
    def world(self):
        """
        Получить SimulationWorld из среды.
        """

        world = getattr(
            self.env,
            "world",
            None,
        )

        if world is None:
            raise RuntimeError(
                "Environment не содержит "
                "активный SimulationWorld"
            )

        return world

    def reset(
        self,
        seed: int | None = None,
    ):
        """
        Начать новый эпизод.
        """

        self.algorithm_adapter.reset()
        self._path = None
        self._controller = None
        self._waypoint_index = 0

        self.observation, self.info = (
            self.env.reset(
                seed=seed
            )
        )
        if hasattr(self.env, "metrics"):
            self.env.metrics.algorithm = self.algorithm_adapter.algorithm.name
            self.env.metrics.algorithm_type = self.algorithm_adapter.algorithm_type.value

        return (
            self.observation,
            self.info,
        )

    def policy_step(self):
        """
        Выполнить один шаг policy-based алгоритма.

        observation
            ↓
        PPO / другая policy
            ↓
        action
            ↓
        env.step(action)
        """

        if (
            self.algorithm_adapter.algorithm_type
            != AlgorithmType.POLICY
        ):
            raise TypeError(
                "Подключённый алгоритм "
                "не является PolicyController"
            )

        if self.observation is None:
            raise RuntimeError(
                "Перед policy_step() "
                "необходимо вызвать reset()"
            )

        started = time.perf_counter()
        try:
            action = self.algorithm_adapter.act(
                observation=self.observation,
                world=self.world,
            )
        except Exception:
            if hasattr(self.env, "metrics"):
                self.env.metrics.record_algorithm(time.perf_counter() - started)
                self.env.metrics.finish("error")
            raise
        if hasattr(self.env, "metrics"):
            self.env.metrics.record_algorithm(time.perf_counter() - started)

        result = self.env.step(
            action
        )

        self.observation = result[0]
        self.info = result[4]

        return result

    def plan_path(
        self,
        start: Optional[Sequence[float]] = None,
        goal: Optional[Sequence[float]] = None,
    ) -> PlannerResult:
        """
        Запустить классический path planner.
        """

        if (
            self.algorithm_adapter.algorithm_type
            != AlgorithmType.PATH_PLANNER
        ):
            raise TypeError(
                "Подключённый алгоритм "
                "не является PathPlanner"
            )

        if self.observation is None:
            self.reset()
        started = time.perf_counter()
        try:
            result = self.algorithm_adapter.plan(
                world=self.world,
                start=start,
                goal=goal,
            )
        except Exception:
            if hasattr(self.env, "metrics"):
                self.env.metrics.finish("error")
            raise
        if hasattr(self.env, "metrics"):
            self.env.metrics.record_plan(result, time.perf_counter() - started)
        return result

    def planner_step(self):
        """Follow a planned path using the existing RPM action interface.

        This controller tracks waypoints; obstacle avoidance/replanning remains
        the responsibility of the connected planner. RPM commands are clipped
        to the environment's existing action limits.
        """
        if self.algorithm_adapter.algorithm_type != AlgorithmType.PATH_PLANNER:
            raise TypeError("planner_step requires a PathPlanner")
        if self.observation is None:
            raise RuntimeError("Call reset() first")
        if self._path is None:
            result = self.plan_path()
            path = np.asarray(result.path, dtype=float)
            if not result.success or path.ndim != 2 or path.shape[1] != 3 or len(path) < 1 or not np.isfinite(path).all():
                self.env.metrics.finish("planning_failed")
                raise ValueError("Planner did not return a usable path")
            if (np.any(path < 0) or np.any(path > np.asarray(self.world.config.size))
                    or np.linalg.norm(path[0] - self.env._getDroneStateVector(0)[:3]) > .45
                    or np.linalg.norm(path[-1] - self.env.target) > .45):
                self.env.metrics.finish("planning_failed")
                raise ValueError("Path must connect the current drone position and goal within the arena")
            from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
            self._controller = DSLPIDControl(drone_model=self.env.DRONE_MODEL)
            self._path = path
            self._waypoint_index = min(1, len(path) - 1)
        state = self.env._getDroneStateVector(0)
        destination = self._path[self._waypoint_index]
        if np.linalg.norm(destination - state[:3]) < .25 and self._waypoint_index < len(self._path) - 1:
            self._waypoint_index += 1
            destination = self._path[self._waypoint_index]
        delta = destination - state[:3]
        target = state[:3] + delta * min(1., .4 / max(np.linalg.norm(delta), 1e-9))
        rpm, _, _ = self._controller.computeControlFromState(
            control_timestep=1 / self.env.CTRL_FREQ, state=state, target_pos=target)
        action = np.clip((rpm / self.env.HOVER_RPM - 1.) / .05, -1., 1.).reshape(1, 4)
        result = self.env.step(action)
        self.observation, self.info = result[0], result[4]
        return result

    def run_episode(self, seed=None):
        """Run either algorithm type to a terminal state and return its metrics."""
        self.reset(seed=seed)
        try:
            while True:
                result = self.policy_step() if self.algorithm_adapter.algorithm_type == AlgorithmType.POLICY else self.planner_step()
                if result[2] or result[3]:
                    return result[4]["episode_metrics"]
        except Exception:
            if hasattr(self.env, "metrics"):
                self.env.metrics.finish("error")
            raise
