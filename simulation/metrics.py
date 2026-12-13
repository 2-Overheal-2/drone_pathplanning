"""Automatic per-episode metrics with isolated JSON/CSV output."""
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import math
import os
import time
import uuid

import numpy as np


def path_length(points):
    return sum(math.dist(a, b) for a, b in zip(points[:-1], points[1:]))


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


class MetricsRecorder:
    """One writer per environment; each worker receives its own directory.

    Trajectory length and clearance are sampled at physics frequency. Simulation,
    wall-clock, algorithm and planning times are deliberately separate metrics.
    """

    def __init__(self, output_dir="results", save_trajectory=True):
        self.output_dir = None if output_dir is None else Path(output_dir) / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:10])
        self.save_trajectory = save_trajectory
        self.algorithm = "unlabelled"
        self.algorithm_type = "external"
        self.active = False
        self.last_result = None
        self.records = []

    def start(self, config, position, goal, settings=None):
        self.config = asdict(config)
        self.rain_seed = config.weather.effective_rain_seed
        self.settings = settings or {}
        self.previous = np.asarray(position, dtype=float).copy()
        self.start_position = self.previous.tolist()
        self.goal = np.asarray(goal, dtype=float).copy()
        self.started = time.perf_counter()
        self.distance = self.reward = self.algorithm_time = self.planning_time = 0.
        self.control_steps = self.physics_steps = self.algorithm_calls = self.planning_calls = 0
        self.minimum_clearance = math.inf
        self.planned_length = None
        self.simulation_time = 0.
        self.trajectory = [{"t": 0., "position": self.previous.tolist()}] if self.save_trajectory else []
        self.active = True

    def sample(self, position, simulation_time, clearance):
        if not self.active:
            return
        position = np.asarray(position, dtype=float)
        self.distance += float(np.linalg.norm(position - self.previous))
        self.previous = position.copy()
        self.simulation_time = float(simulation_time)
        self.minimum_clearance = min(self.minimum_clearance, float(clearance))
        self.physics_steps += 1

    def control_step(self, reward):
        if self.active:
            self.control_steps += 1
            self.reward += float(reward)
            if self.save_trajectory:
                self.trajectory.append({"t": self.simulation_time, "position": self.previous.tolist()})

    def record_algorithm(self, elapsed):
        if self.active:
            self.algorithm_time += elapsed
            self.algorithm_calls += 1

    def record_plan(self, result, elapsed):
        if self.active:
            self.planning_time += elapsed
            self.planning_calls += 1
            self.planned_length = path_length(result.path) if result.path else None
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            atomic_json(self.output_dir / ("plan_" + uuid.uuid4().hex[:12] + ".json"), {
                "schema_version": 1, "algorithm": self.algorithm,
                "planner_reported_success": bool(result.success),
                "goal_reached": None, "planning_time_s": elapsed,
                "path_length_m": path_length(result.path),
                "path": np.asarray(result.path).tolist(), "message": result.message,
                "config": self.config,
            })

    def finish(self, reason):
        if not self.active:
            return self.last_result
        record = {
            "schema_version": 1, "episode": len(self.records) + 1,
            "algorithm": self.algorithm, "algorithm_type": self.algorithm_type,
            "seed": self.config["seed"], "weather_seed": self.config["weather"]["seed"],
            "rain_seed": self.rain_seed, "rain_intensity": self.config["weather"]["rain_intensity"],
            "rain_randomness": self.config["weather"]["rain_randomness"],
            "scenario": self.config["scenario"], "success": reason == "goal_reached",
            "termination_reason": reason, "path_length_m": self.distance,
            "planned_path_length_m": self.planned_length,
            "simulation_time_s": self.simulation_time,
            "wall_time_s": time.perf_counter() - self.started,
            "planning_time_s": self.planning_time, "planning_calls": self.planning_calls,
            "algorithm_time_s": self.algorithm_time, "algorithm_calls": self.algorithm_calls,
            "control_steps": self.control_steps, "physics_steps": self.physics_steps,
            "reward": self.reward, "final_distance_m": float(np.linalg.norm(self.goal - self.previous)),
            "minimum_clearance_m": self.minimum_clearance if math.isfinite(self.minimum_clearance) else None,
            "collision": reason == "collision",
        }
        records = self.records + [record]
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            atomic_json(self.output_dir / f"episode_{record['episode']:05d}.json", {
                **record, "config": self.config, "settings": self.settings,
                "start_position": self.start_position, "goal": self.goal.tolist(),
                "trajectory": self.trajectory,
            })
            csv_path = self.output_dir / "episodes.csv"
            write_header = not csv_path.exists() or csv_path.stat().st_size == 0
            with csv_path.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(record))
                if write_header:
                    writer.writeheader()
                writer.writerow(record)
                stream.flush()
            completed = [r for r in records if r["termination_reason"] not in {"interrupted", "reset", "error", "plan_only"}]
            atomic_json(self.output_dir / "summary.json", {
                "episodes": len(records), "completed_episodes": len(completed),
                "success_rate": sum(r["success"] for r in completed) / len(completed) if completed else None,
                "mean_path_length_m": float(np.mean([r["path_length_m"] for r in completed])) if completed else None,
            })
        self.active = False
        self.records = records
        self.last_result = record
        return record
