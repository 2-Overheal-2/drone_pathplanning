from dataclasses import replace
import csv
import json

import numpy as np
import pybullet as p
import pytest

from world import ArenaConfig, SimulationWorld, WeatherConfig, WindField
from world.power_lines import PowerLine
from simulation.metrics import MetricsRecorder
from planners.base import PlannerResult


@pytest.fixture
def client():
    client_id = p.connect(p.DIRECT)
    yield client_id
    p.disconnect(physicsClientId=client_id)


def config(**kwargs):
    return ArenaConfig(scenario="empty", start=(1.,1.,2.), goal=(18.,18.,3.), **kwargs)


def test_wind_reproducible_and_sampling_order_independent():
    c = WeatherConfig(enabled=True)
    a, b = WindField(c), WindField(c)
    expected = a.velocity([1,2,3], 2.5)
    a.velocity([7,9,2], 100.)
    np.testing.assert_array_equal(a.velocity([1,2,3], 2.5), expected)
    np.testing.assert_array_equal(b.velocity([1,2,3], 2.5), expected)
    assert not np.allclose(expected, WindField(replace(c,seed=43)).velocity([1,2,3],2.5))


def test_disabled_weather_preserves_original_dynamics():
    wind = WindField(WeatherConfig(enabled=False))
    np.testing.assert_array_equal(wind.force([0,0,0],[3,2,1],4),np.zeros(3))


def test_drag_uses_relative_air_velocity():
    wind = WindField(WeatherConfig(enabled=True,wind_velocity=(2,0,0),gust_amplitude=0,turbulence=0))
    np.testing.assert_array_equal(wind.force([0,0,0],[2,0,0],0),np.zeros(3))
    assert wind.force([0,0,0],[3,0,0],0)[0]<0
    calm = WindField(WeatherConfig(enabled=True,wind_velocity=(0,0,0),gust_amplitude=0,turbulence=0))
    np.testing.assert_array_equal(calm.force([0,0,0],[0,0,0],0),np.zeros(3))


def test_wind_force_matches_drag_at_rest():
    c = WeatherConfig(enabled=True, wind_velocity=(2,0,0),gust_amplitude=0,turbulence=0)
    force = WindField(c).force([0,0,0],[0,0,0],0)
    np.testing.assert_allclose(force,[.5*c.air_density*c.drag_coefficient*c.drone_area*4,0,0])


@pytest.mark.parametrize("settings", [{"gust_amplitude":-1},{"air_density":0},{"wind_velocity":(float('nan'),0,0)},
                                       {"spatial_scale":0},{"seed":-1}])
def test_invalid_weather(settings):
    with pytest.raises(ValueError):
        WindField(WeatherConfig(**settings))


def make_span():
    c = config(weather=WeatherConfig(enabled=True,wind_velocity=(0,4,0),gust_amplitude=0,turbulence=0))
    return PowerLine((3,5,5),(11,5,5),c,WindField(c.weather))


def test_wire_moves_has_fixed_anchors_and_replays(client):
    span = make_span()
    span.spawn(client)
    initial = span.points.copy()
    count = p.getNumBodies(physicsClientId=client)
    span.update(2.,client)
    changed = span.points.copy()
    assert not np.allclose(initial[10],changed[10])
    np.testing.assert_array_equal(changed[[0,-1]],initial[[0,-1]])
    assert np.linalg.norm(span.displacement) <= span.config.power_wire_max_sway
    assert p.getNumBodies(physicsClientId=client) == count
    span.reset()
    for t in np.arange(1,481)/240:
        span.update(t,client)
    np.testing.assert_allclose(span.points,changed,atol=1e-12)


def test_wire_collision_matches_bullet_capsules(client):
    span = make_span()
    span.spawn(client)
    span.update(1.,client)
    assert span.distance(span.points[10]) == 0
    assert span.distance(span.points[10]+[0,0,1]) > .8
    for body,(a,b,center,orientation) in zip(span.body_ids,span.segments):
        np.testing.assert_allclose(p.getBasePositionAndOrientation(body,physicsClientId=client)[0],center)
        assert np.linalg.norm(b-a) == pytest.approx(span.capsule_length)
    assert 'body_id' not in json.dumps(span.export())


def test_calm_wire_does_not_sway(client):
    c=config()
    span=PowerLine((3,5,5),(11,5,5),c,WindField(c.weather))
    span.spawn(client)
    original=span.points.copy()
    span.update(5.,client)
    np.testing.assert_array_equal(span.points,original)


def test_world_reset_and_snapshot(client):
    c=config(enable_power_lines=True,num_power_lines=2,weather=WeatherConfig(enabled=True))
    world=SimulationWorld(c,client).generate()
    world.spawn()
    assert len(world.power_lines)==2
    count=p.getNumBodies(physicsClientId=client)
    initial=world.snapshot()
    world.update(2.)
    assert world.snapshot().simulation_time==2.
    assert all(o['dynamic'] for o in world.snapshot().dynamic_obstacles)
    assert 'body_id' not in json.dumps(world.snapshot().dynamic_obstacles)
    world.reset()
    assert p.getNumBodies(physicsClientId=client)==count
    assert world.snapshot()==initial
    p.resetSimulation(physicsClientId=client)
    sentinel=p.createMultiBody(baseMass=0,physicsClientId=client)
    world.reset(pybullet_was_reset=True)
    assert p.getBodyInfo(sentinel,physicsClientId=client) is not None
    world.remove_bodies()
    assert p.getNumBodies(physicsClientId=client)==1


@pytest.mark.parametrize("scenario",["city","forest"])
def test_detailed_assets_spawn_and_stay_inside_bounds(client,scenario):
    c=ArenaConfig(scenario=scenario,density=.08)
    world=SimulationWorld(c,client).generate()
    world.spawn()
    assert world.static_obstacles
    for obstacle in world.static_obstacles:
        low,high=obstacle.aabb
        assert np.all(low>=-1e-8) and np.all(high<=np.asarray(c.size)+1e-8)
        assert p.getVisualShapeData(obstacle.body_id,physicsClientId=client)
    count=p.getNumBodies(physicsClientId=client)
    world.reset()
    assert p.getNumBodies(physicsClientId=client)==count


def test_visual_quality_does_not_change_forest_geometry(client):
    detailed = SimulationWorld(ArenaConfig(scenario='forest'), client).generate()
    simple = SimulationWorld(ArenaConfig(scenario='forest', detailed_visuals=False), client).generate()
    assert detailed.snapshot().static_obstacles == simple.snapshot().static_obstacles
    simple.spawn()
    assert simple.static_obstacles


def test_physical_wire_contact_is_detected(client):
    span = make_span()
    span.spawn(client)
    span.update(1, client)
    shape = p.createCollisionShape(p.GEOM_SPHERE, radius=.1, physicsClientId=client)
    probe = p.createMultiBody(baseMass=.03, baseCollisionShapeIndex=shape,
                              basePosition=span.points[10], physicsClientId=client)
    p.performCollisionDetection(physicsClientId=client)
    contacts = p.getContactPoints(bodyA=probe, physicsClientId=client)
    assert any(contact[2] in span.body_ids for contact in contacts)


def test_metrics_distance_timing_files_and_idempotence(tmp_path):
    recorder=MetricsRecorder(tmp_path)
    recorder.start(config(),(0,0,1),(3,4,1))
    recorder.sample((3,0,1),.5,2.)
    recorder.sample((3,4,1),1.,1.)
    recorder.record_algorithm(.02)
    recorder.control_step(7.)
    result=recorder.finish('goal_reached')
    assert result['path_length_m']==7.
    assert result['simulation_time_s']==1.
    assert result['physics_steps']==2
    assert result['success'] and result['final_distance_m']==0
    assert recorder.finish('collision')==result
    assert len(recorder.records)==1
    directory=recorder.output_dir
    saved=json.loads((directory/'episode_00001.json').read_text())
    assert saved['path_length_m']==7
    with (directory/'episodes.csv').open(newline='') as stream:
        assert len(list(csv.DictReader(stream)))==1
    assert json.loads((directory/'summary.json').read_text())['success_rate']==1


def test_planning_is_not_goal_success(tmp_path):
    recorder=MetricsRecorder(tmp_path)
    recorder.start(config(),(1,1,2),(18,18,3))
    recorder.record_plan(PlannerResult(True,[(1,1,2),(18,18,3)]),.1)
    result=recorder.finish('plan_only')
    assert not result['success'] and result['path_length_m']==0
    assert result['planned_path_length_m']>0
    plan=json.loads(next(recorder.output_dir.glob('plan_*.json')).read_text())
    assert plan['goal_reached'] is None
    assert json.loads((recorder.output_dir/'summary.json').read_text())['success_rate'] is None


def test_env_wind_physics_rate_and_timeout(tmp_path):
    from envs.base_3d_env import Base3DEnv
    def fly(ctrl_freq,wind):
        c=config(weather=WeatherConfig(enabled=True,wind_velocity=wind,gust_amplitude=0,turbulence=0))
        env=Base3DEnv(world_config=c,ctrl_freq=ctrl_freq,episode_length=1.,metrics_dir=tmp_path)
        try:
            env.reset(seed=42)
            while True:
                _,_,terminated,truncated,info=env.step(np.zeros((1,4)))
                if terminated or truncated: break
            position=env._getDroneStateVector(0)[:3].copy()
            metrics=info['episode_metrics']
            assert info['termination_reason']=='timeout'
            assert metrics['physics_steps']==240
            assert metrics['simulation_time_s']==1.
            assert env.timeout_count==1
            env._computeTruncated()
            assert env.timeout_count==1
            with pytest.raises(RuntimeError): env.step(np.zeros((1,4)))
            return position
        finally:
            env.close()
    calm=fly(30,(0,0,0))
    windy=fly(30,(2,0,0))
    faster=fly(60,(2,0,0))
    assert windy[0]>calm[0]+.05
    np.testing.assert_allclose(windy,faster,atol=1e-8)


def test_env_reset_reproducible_with_wires_and_failure_priority(client):
    from envs.base_3d_env import Base3DEnv
    c=config(enable_power_lines=True,weather=WeatherConfig(enabled=True))
    env=Base3DEnv(world_config=c,metrics_dir=None)
    try:
        env.reset(seed=123)
        initial=env.world.snapshot()
        count=p.getNumBodies(physicsClientId=env.CLIENT)
        env.step(np.zeros((1,4)))
        env.reset(seed=123)
        assert env.world.snapshot()==initial
        assert p.getNumBodies(physicsClientId=env.CLIENT)==count
        env.target=env._getDroneStateVector(0)[:3].copy()
        env._collision_in_step=True
        assert env._termination_reason()=='collision'
    finally:
        env.close()


def test_planner_execution_records_actual_goal_reaching(tmp_path):
    from envs.base_3d_env import Base3DEnv
    from simulation.runner import SimulationRunner
    from algorithms.adapter import AlgorithmAdapter
    from planners.direct import DirectPlanner
    c=ArenaConfig(scenario='empty',start=(2,2,2),goal=(3,2,2))
    env=Base3DEnv(world_config=c,episode_length=10,metrics_dir=tmp_path)
    try:
        runner=SimulationRunner(env,AlgorithmAdapter(DirectPlanner()))
        record=runner.run_episode(seed=42)
        assert record['success']
        assert record['path_length_m']>.5
        assert record['planned_path_length_m']==1
        assert record['planning_calls']==1
    finally:
        env.close()


def test_policy_failure_is_saved_once(tmp_path):
    from envs.base_3d_env import Base3DEnv
    from simulation.runner import SimulationRunner
    from algorithms.adapter import AlgorithmAdapter
    from algorithms.policies.dummy import DummyPolicyController

    class BrokenPolicy(DummyPolicyController):
        def act(self, observation, environment=None):
            raise RuntimeError('test policy failure')

    env = Base3DEnv(world_config=config(), metrics_dir=tmp_path)
    runner = SimulationRunner(env, AlgorithmAdapter(BrokenPolicy()))
    try:
        runner.reset()
        with pytest.raises(RuntimeError, match='test policy failure'):
            runner.policy_step()
        assert env.metrics.last_result['termination_reason'] == 'error'
        assert env.metrics.last_result['algorithm_calls'] == 1
    finally:
        env.close()
    assert len(list(env.metrics.output_dir.glob('episode_*.json'))) == 1
