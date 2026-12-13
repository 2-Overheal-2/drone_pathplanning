from dataclasses import replace
from itertools import combinations
import warnings

import numpy as np
import pybullet as p
import pytest

from world import ArenaConfig, SimulationWorld, WeatherConfig
from world.objects import Obstacle
from world.roads import bounds_distance, overlaps, road_layout
from world.traffic import generate_traffic


@pytest.fixture
def client():
    client_id = p.connect(p.DIRECT)
    yield client_id
    p.disconnect(physicsClientId=client_id)


@pytest.mark.parametrize("scenario", ["city", "forest", "empty"])
def test_power_lines_cross_roads_and_keep_spacing(client, scenario):
    config = ArenaConfig(size=(30,30,12),scenario=scenario,density=.12,enable_power_lines=True,
                         num_power_lines=3,power_line_spacing=5.,seed=42)
    world = SimulationWorld(config,client).generate()
    assert len(world.power_lines) == 3
    roads = road_layout(config)
    for span in world.power_lines:
        road = span.road
        assert road in roads
        assert span.start[road.axis] == span.end[road.axis]
        assert span.start[road.cross_axis] < road.low < road.high < span.end[road.cross_axis]
    for first,second in combinations(world.power_lines,2):
        assert bounds_distance(first.swept_bounds,second.swept_bounds,2) > config.power_line_spacing
    for pole in [o for o in world.static_obstacles if o.kind == 'power_pole']:
        assert not any(overlaps(pole.aabb,road.bounds(config.size[2]),.05) for road in roads)
    if scenario == 'forest':
        for tree in [o for o in world.static_obstacles if o.kind == 'tree']:
            assert not any(overlaps(tree.aabb,road.bounds(config.size[2])) for road in roads)


def test_no_random_power_lines_without_roads(client):
    config = ArenaConfig(road_width=0,enable_power_lines=True)
    with pytest.warns(RuntimeWarning, match='Placed 0/2 power lines'):
        world = SimulationWorld(config,client).generate()
    assert not world.power_lines


@pytest.mark.parametrize('scenario', ['city','forest','empty'])
@pytest.mark.parametrize('seed', [0,42,99])
def test_entire_routes_are_collision_free(client,scenario,seed):
    config = ArenaConfig(size=(30,30,12), scenario=scenario, seed=seed,density=.12,
                         num_cars=2,num_pedestrians=2,num_birds=4,
                         enable_power_lines=True,num_power_lines=2)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        world = SimulationWorld(config,client).generate()
    birds = [o for o in world.dynamic_objects if o.kind == 'bird']
    assert len(birds) == 4
    assert len([o for o in world.dynamic_objects if o.kind == 'car']) == 2
    fixed = [o.aabb for o in world.static_obstacles] + [s.swept_bounds for s in world.power_lines]
    for obj in world.dynamic_objects:
        assert not any(overlaps(obj.motion_bounds,bounds,config.dynamic_clearance) for bounds in fixed)
        for t in (0.,.25,1.,5.,10.,50.):
            obj.update(t,client)
            low,high = obj.aabb
            assert np.all(low >= obj.motion_bounds[0]-1e-9)
            assert np.all(high <= obj.motion_bounds[1]+1e-9)
    for a,b in combinations(world.dynamic_objects,2):
        assert not overlaps(a.motion_bounds,b.motion_bounds,config.dynamic_clearance)
    for a,b in combinations(birds,2):
        direction = a.trajectory.unit_direction
        np.testing.assert_allclose(direction,b.trajectory.unit_direction)
        offset = b.trajectory.start-a.trajectory.start
        separation = np.linalg.norm(offset-np.dot(offset,direction)*direction)
        assert separation >= config.bird_lane_spacing


def test_bird_at_car_height_cannot_cross_car_route(client):
    config = ArenaConfig(scenario='empty',num_cars=2,num_birds=4,bird_height=.4)
    world = SimulationWorld(config,client).generate()
    assert len(world.dynamic_objects) == 6
    for a,b in combinations(world.dynamic_objects,2):
        assert not overlaps(a.motion_bounds,b.motion_bounds,config.dynamic_clearance)


def test_generated_moving_bodies_have_no_bullet_contacts(client):
    config = ArenaConfig(size=(30,30,12),scenario='city',num_cars=2,num_pedestrians=2,
                         num_birds=4,enable_power_lines=True,
                         weather=WeatherConfig(enabled=True,wind_velocity=(3,2,1)))
    world = SimulationWorld(config,client).generate()
    world.spawn()
    fixed = [o.body_id for o in world.static_obstacles] + [body for span in world.power_lines for body in span.body_ids]
    moving = [o.body_id for o in world.dynamic_objects]
    for t in (0.,1.,4.,9.):
        world.update(t)
        p.performCollisionDetection(physicsClientId=client)
        pairs = [(a,b) for a in moving for b in fixed] + list(combinations(moving,2))
        for a,b in pairs:
            assert not p.getClosestPoints(a,b,0.,physicsClientId=client), (t,a,b)


def test_bird_sphere_ping_pong_export_and_reset(client):
    config = ArenaConfig(scenario='empty',num_birds=3,bird_height=4.,bird_speed=2.)
    world = SimulationWorld(config,client).generate()
    world.spawn()
    initial = world.snapshot()
    count = p.getNumBodies(physicsClientId=client)
    bird = world.dynamic_objects[0]
    assert p.getVisualShapeData(bird.body_id,physicsClientId=client)[0][2] == p.GEOM_SPHERE
    duration = bird.trajectory.distance/config.bird_speed
    world.update(duration)
    np.testing.assert_allclose(bird.position,bird.trajectory.end)
    world.update(duration*1.5)
    np.testing.assert_allclose(bird.position,(bird.trajectory.start+bird.trajectory.end)/2)
    assert bird.position[2] == config.bird_height
    world.update(duration*2)
    np.testing.assert_allclose(bird.position,bird.trajectory.start)
    exported = bird.export()
    assert exported['trajectory']['type'] == 'linear_ping_pong'
    assert exported['dimensions'] == [.2,.2,.2]
    assert 'body_id' not in exported
    world.reset()
    assert world.snapshot() == initial
    assert p.getNumBodies(physicsClientId=client) == count


def test_blocked_space_reports_instead_of_spawning_unsafe_objects():
    config = ArenaConfig(scenario='empty',num_cars=1,num_birds=2)
    obstacle = Obstacle('building','box',np.array(config.size)/2,np.array(config.size))
    with pytest.warns(RuntimeWarning) as caught:
        objects = generate_traffic(config,[obstacle],[])
    assert not objects
    assert len(caught) == 2


@pytest.mark.parametrize('changes',[{'num_birds':-1},{'bird_speed':0},{'bird_diameter':float('nan')},
                                    {'power_line_spacing':-1},{'dynamic_clearance':-1},
                                    {'num_birds':1,'bird_height':10.}])
def test_invalid_new_parameters(changes):
    with pytest.raises(ValueError):
        ArenaConfig(**changes).validate()


def test_hover_pid_holds_position_and_open_loop_drifts():
    from hover_demo import HoverDemoEnv
    weather = WeatherConfig(enabled=True,wind_velocity=(3.,0.,0.),gust_amplitude=0,turbulence=0)
    errors = {}
    for controller in ('pid','open-loop'):
        env = HoverDemoEnv(weather=weather,duration=3,gui=False,output=None,controller=controller)
        try:
            env.reset(seed=42)
            first,row = env.control_step()
            assert not first[2] and not first[3]  # At the target, but keep hovering.
            while True:
                result,row = env.control_step()
                if result[2] or result[3]:
                    break
            errors[controller] = row['position_error_m']
            assert result[4]['termination_reason'] == 'timeout'
            if controller == 'pid':
                assert abs(row['pitch_deg']) > .1  # Leaning into the wind.
        finally:
            env.close()
    assert errors['pid'] < .1
    assert errors['open-loop'] > .5
    assert errors['pid'] < errors['open-loop']/5


def test_hover_reset_replays_controller_and_weather():
    from hover_demo import HoverDemoEnv
    env = HoverDemoEnv(gui=False,output=None,duration=5)
    try:
        tracks = []
        for _ in range(2):
            env.reset(seed=42)
            track = []
            for _ in range(30):
                _,row = env.control_step()
                track.append([row[k] for k in ('x_m','y_m','z_m','pitch_deg')])
            tracks.append(track)
        np.testing.assert_allclose(tracks[0],tracks[1],atol=1e-12)
    finally:
        env.close()
