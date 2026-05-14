#!/usr/bin/env python

# Copyright (c) 2019 Computer Vision Center (CVC) at the Universitat Autonoma de
# Barcelona (UAB).
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.
#
# Modified for DBC paper.

import random
import glob
import os
import sys
import time
from PIL import Image
from PIL.PngImagePlugin import PngImageFile, PngInfo

import carla
import math
from PIL import Image

from dotmap import DotMap

try:
    import pygame
except ImportError:
    raise RuntimeError('cannot import pygame, make sure pygame package is installed')

try:
    import numpy as np
except ImportError:
    raise RuntimeError('cannot import numpy, make sure numpy package is installed')

try:
    import queue
except ImportError:
    import Queue as queue

from carla_env.my_agents.navigation.agent import Agent, AgentState
from carla_env.my_agents.navigation.local_planner import LocalPlanner
from carla_env.waypoints_planner import WaypointsPlanner


from carla_env.scenarios.Ghost_probe import Ghost_probe_two_static_vehicle, Ghost_probe_walk, set_randome_vehicles

WEATHERS = {
    'ClearNoon': carla.WeatherParameters.ClearNoon,
    'ClearSunset': carla.WeatherParameters.ClearSunset,

    'CloudyNoon': carla.WeatherParameters.CloudyNoon,
    'CloudySunset': carla.WeatherParameters.CloudySunset,

    'WetNoon': carla.WeatherParameters.WetNoon,
    'WetSunset': carla.WeatherParameters.WetSunset,

    'MidRainyNoon': carla.WeatherParameters.MidRainyNoon,
    'MidRainSunset': carla.WeatherParameters.MidRainSunset,

    'WetCloudyNoon': carla.WeatherParameters.WetCloudyNoon,
    'WetCloudySunset': carla.WeatherParameters.WetCloudySunset,

    'HardRainNoon': carla.WeatherParameters.HardRainNoon,
    'HardRainSunset': carla.WeatherParameters.HardRainSunset,

    'SoftRainNoon': carla.WeatherParameters.SoftRainNoon,
    'SoftRainSunset': carla.WeatherParameters.SoftRainSunset,
}


class CarlaSyncMode(object):
    """
    Context manager to synchronize output from different sensors. Synchronous
    mode is enabled as long as we are inside this context

        with CarlaSyncMode(world, sensors) as sync_mode:
            while True:
                data = sync_mode.tick(timeout=1.0)

    """

    def __init__(self, world, *sensors, **kwargs):
        self.world = world
        self.sensors = sensors
        self.frame = None
        self.delta_seconds = 1.0 / kwargs.get('fps', 20)
        self._queues = []
        self._settings = None

        self.start()

    def start(self):
        self._settings = self.world.get_settings()
        self.frame = self.world.apply_settings(carla.WorldSettings(
            no_rendering_mode=False,
            synchronous_mode=True,
            fixed_delta_seconds=self.delta_seconds))

        def make_queue(register_event):
            q = queue.Queue()
            register_event(q.put)
            self._queues.append(q)

        make_queue(self.world.on_tick)
        for sensor in self.sensors:
            make_queue(sensor.listen)

    def tick(self, timeout):
        self.frame = self.world.tick()
        data = [self._retrieve_data(q, timeout) for q in self._queues]
        assert all(x.frame == self.frame for x in data)
        return data

    def __exit__(self, *args, **kwargs):
        self.world.apply_settings(self._settings)

    def _retrieve_data(self, sensor_queue, timeout):
        while True:
            data = sensor_queue.get(timeout=timeout)
            if data.frame == self.frame:
                return data


def draw_image(surface, image, blend=False):
    array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
    array = np.reshape(array, (image.height, image.width, 4))
    array = array[:, :, :3]
    array = array[:, :, ::-1]
    image_surface = pygame.surfarray.make_surface(array.swapaxes(0, 1))
    if blend:
        image_surface.set_alpha(100)
    surface.blit(image_surface, (0, 0))


def get_font():
    fonts = [x for x in pygame.font.get_fonts()]
    default_font = 'ubuntumono'
    font = default_font if default_font in fonts else fonts[0]
    font = pygame.font.match_font(font)
    return pygame.font.Font(font, 14)


def should_quit():
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            return True
        elif event.type == pygame.KEYUP:
            if event.key == pygame.K_ESCAPE:
                return True
    return False


def clamp(value, minimum=0.0, maximum=100.0):
    return max(minimum, min(value, maximum))


class Sun(object):
    def __init__(self, azimuth, altitude):
        self.azimuth = azimuth
        self.altitude = altitude
        self._t = 0.0

    def tick(self, delta_seconds):
        self._t += 0.008 * delta_seconds
        self._t %= 2.0 * math.pi
        self.azimuth += 0.25 * delta_seconds
        self.azimuth %= 360.0
        # self.altitude = (70 * math.sin(self._t)) - 20  # [50, -90]
        min_alt, max_alt = [30, 90]
        self.altitude = 0.5 * (max_alt + min_alt) + 0.5 * (max_alt - min_alt) * math.cos(self._t)

    def __str__(self):
        return 'Sun(alt: %.2f, azm: %.2f)' % (self.altitude, self.azimuth)


class Storm(object):
    def __init__(self, precipitation):
        self._t = precipitation if precipitation > 0.0 else -50.0
        self._increasing = True
        self.clouds = 0.0
        self.rain = 0.0
        self.wetness = 0.0
        self.puddles = 0.0
        self.wind = 0.0
        self.fog = 0.0

    def tick(self, delta_seconds):
        delta = (1.3 if self._increasing else -1.3) * delta_seconds
        self._t = clamp(delta + self._t, -250.0, 100.0)
        self.clouds = clamp(self._t + 40.0, 0.0, 60.0)
        self.rain = clamp(self._t, 0.0, 80.0)
        self.wind = 5.0 if self.clouds <= 20 else 90 if self.clouds >= 70 else 40
        if self._t == -250.0:
            self._increasing = True
        if self._t == 100.0:
            self._increasing = False

    def __str__(self):
        return 'Storm(clouds=%d%%, rain=%d%%, wind=%d%%)' % (self.clouds, self.rain, self.wind)


class Weather(object):
    def __init__(self, world, changing_weather_speed):
        self.world = world
        self.weather = WEATHERS['HardRainSunset']
        self.reset()
        self.changing_weather_speed = changing_weather_speed
        self._sun = Sun(self.weather.sun_azimuth_angle, self.weather.sun_altitude_angle)
        self._storm = Storm(self.weather.precipitation)

    def reset(self):
        self.world.set_weather(self.weather)

    def tick(self):
        # self._sun.tick(self.changing_weather_speed)
        # self._storm.tick(self.changing_weather_speed)
        # self.weather.cloudiness = self._storm.clouds
        # self.weather.precipitation = self._storm.rain
        # self.weather.precipitation_deposits = self._storm.puddles
        # self.weather.wind_intensity = self._storm.wind
        # self.weather.fog_density = self._storm.fog
        # self.weather.wetness = self._storm.wetness
        # self.weather.sun_azimuth_angle = self._sun.azimuth
        # self.weather.sun_altitude_angle = self._sun.altitude
        self.world.set_weather(self.weather)

    def __str__(self):
        return '%s %s' % (self._sun, self._storm)


class CarlaEnv(object):
    def __init__(self,
                 render_display=0,  # 0, 1
                 record_display_images=0,  # 0, 1
                 record_rl_images=0,  # 0, 1
                 changing_weather_speed=0.0,  # [0, +inf)
                 display_text=0,  # 0, 1
                 rl_image_size=84,
                 max_episode_steps=1000,
                 frame_skip=1,
                 fov=60,  # degrees for rl camera
                 num_cameras=1,
                 port=2000,
                 trafficManagerPort=8000,
                 town="Town05",
                 scenarios="ghost_static",
                 algorithm="sac"
                 ):
        if record_display_images:
            assert render_display
        self.render_display = render_display
        self.save_display_images = record_display_images
        self.save_rl_images = record_rl_images
        self.changing_weather_speed = changing_weather_speed
        self.display_text = display_text
        self.rl_image_size = rl_image_size
        self._max_episode_steps = max_episode_steps  # DMC uses this
        self.frame_skip = frame_skip
        self.scenarios = scenarios
        self.algorithm = algorithm
        print("scenarios of vehicles:{}".format(self.scenarios))
        self.num_cameras = num_cameras
        print("number of used cameras:{}".format(self.num_cameras))

        self.actor_list = []
        self.previous_throttle = 0
        self.previous_steer = 0
        self.previous_brake = 0

        if self.render_display:
            pygame.init()
            self.display = pygame.display.set_mode((800, 600), pygame.HWSURFACE | pygame.DOUBLEBUF)
            self.font = get_font()
            self.clock = pygame.time.Clock()

        if self.scenarios == "ghost_static":
            self.town = "Town05"
        elif self.scenarios == "highway":
            self.town = "Town04"
        elif self.scenarios == "highway_random":
            self.town = "Town04"
        else:
            self.town = town
            sys.exit()
        self.trafficManagerPort = trafficManagerPort
        self.client = carla.Client('localhost', port)
        self.client.set_timeout(10.0)
        self.world = self.client.load_world(self.town)
        self.map = self.world.get_map()
        self.traffic_manager = self.client.get_trafficmanager(int(self.trafficManagerPort))  # 8000? which port?
        self.traffic_manager.set_synchronous_mode(True)
        # assert self.map.name == self.town

        # remove old vehicles and sensors (in case they survived)
        self.world.tick()
        actor_list = self.world.get_actors()
        for vehicle in actor_list.filter("*vehicle*"):
            print("Warning: removing old vehicle")
            vehicle.destroy()
        for sensor in actor_list.filter("*sensor*"):
            print("Warning: removing old sensor")
            sensor.destroy()

        # ego
        if self.scenarios == "highway":
            self.stat_pose = carla.Transform(carla.Location(x=7.746319, y=-176.374084, z=0.500000),
                                             carla.Rotation(pitch=0.000000, yaw=-90.224854, roll=0.000000))
            self.goal_location = carla.Location(x=160.372131, y=-371.640350, z=0.200000)

        elif self.scenarios == "highway_random":
            self.stat_pose = carla.Transform(carla.Location(x=-479.593018, y=340.415558, z=0.200000),
                                             carla.Rotation(pitch=0.000000, yaw=57.992210, roll=0.000000))

            self.goal_location = carla.Location(x=8.823779, y=174.374573, z=0.006000)

        elif self.scenarios == "ghost_static":
            self.stat_pose = carla.Transform(carla.Location(x=-111.12045288085938, y=2.8197994232177734, z=0.1))
            self.goal_location = carla.Location(x=-55.1206169128418, y=2.683493137359619, z=0)
        else:
            sys.exit()
        self.vehicle = None
        self.vehicle_start_pose = None
        self.vehicles_list = []  # their ids
        self.vehicles = None
        self.reset_vehicle()  # creates self.vehicle
        self.actor_list.append(self.vehicle)
        self.waypoints_planner = WaypointsPlanner(self.world, self.vehicle, self.stat_pose, self.goal_location)
        self.image_front = None

        blueprint_library = self.world.get_blueprint_library()

        # Implementation note.
        self.last_dist_to_goal = 1e10
        self._prev_centering_factor = None  # Tracking-error note.
        self._prev_d = None  # Tracking-error note.
        self._warmup_steps = 0  # Training-related note.
        self._stall_counter = 0              #
        self.train_model_change = 0  # Implementation note.
        # Implementation note.
        if render_display:
            bp = blueprint_library.find('sensor.camera.rgb')
            bp.set_attribute('enable_postprocess_effects', str(True))
            self.camera_rgb = self.world.spawn_actor(bp, carla.Transform(carla.Location(x=-5.5, z=2.8),
                                                                         carla.Rotation(pitch=-15)),
                                                     attach_to=self.vehicle)
            self.actor_list.append(self.camera_rgb)

        # we'll use up to five cameras, which we'll stitch together
        bp = blueprint_library.find('sensor.camera.rgb')
        bp.set_attribute('image_size_x', str(self.rl_image_size))
        bp.set_attribute('image_size_y', str(self.rl_image_size))
        bp.set_attribute('fov', str(fov))
        bp.set_attribute('enable_postprocess_effects', str(True))
        location = carla.Location(x=1.6, y=0, z=1.7)
        self.camera_rl = self.world.spawn_actor(bp, carla.Transform(location, carla.Rotation(yaw=0.0)),
                                                attach_to=self.vehicle)
        # self.camera_rl_left = self.world.spawn_actor(bp, carla.Transform(location, carla.Rotation(yaw=-float(fov))),
        #                                              attach_to=self.vehicle)
        # self.camera_rl_lefter = self.world.spawn_actor(bp,
        #                                                carla.Transform(location, carla.Rotation(yaw=-2 * float(fov))),
        #                                                attach_to=self.vehicle)
        # self.camera_rl_right = self.world.spawn_actor(bp, carla.Transform(location, carla.Rotation(yaw=float(fov))),
        #                                               attach_to=self.vehicle)
        # self.camera_rl_righter = self.world.spawn_actor(bp,
        #                                                 carla.Transform(location, carla.Rotation(yaw=2 * float(fov))),
        #                                                 attach_to=self.vehicle)
        self.actor_list.append(self.camera_rl)
        # self.actor_list.append(self.camera_rl_left)
        # self.actor_list.append(self.camera_rl_lefter)
        # self.actor_list.append(self.camera_rl_right)
        # self.actor_list.append(self.camera_rl_righter)

        bp = self.world.get_blueprint_library().find('sensor.other.collision')
        self.collision_sensor = self.world.spawn_actor(bp, carla.Transform(), attach_to=self.vehicle)
        self.collision_sensor.listen(lambda event: self._on_collision(event))
        self.actor_list.append(self.collision_sensor)
        self._collision_intensities_during_last_time_step = []

        bp = self.world.get_blueprint_library().find('sensor.other.lane_invasion')
        self.lane_invasion_sensor = self.world.spawn_actor(bp, carla.Transform(), attach_to=self.vehicle)
        self.lane_invasion_sensor.listen(lambda event: self._on_invasion(event))
        self.actor_list.append(self.lane_invasion_sensor)
        self._lane_invasion_intensities_during_last_time_step = []

        if self.save_display_images or self.save_rl_images:
            import datetime
            import os
            now = datetime.datetime.now()
            image_dir = "images-" + now.strftime("%Y-%m-%d-%H-%M-%S")
            os.mkdir(image_dir)
            print("Route-planning debug information.",os.getcwd())
            self.image_dir = image_dir

        if self.render_display:
            self.sync_mode = CarlaSyncMode(self.world, self.camera_rgb, self.camera_rl, fps=20)
        else:
            self.sync_mode = CarlaSyncMode(self.world, self.camera_rl, fps=20)

        # weather
        self.weather = Weather(self.world, self.changing_weather_speed)

        # dummy variables given bisim's assumption on deep-mind-control suite APIs
        low = -1.0
        high = 1.0
        self.action_space = DotMap()
        self.action_space.low.min = lambda: low
        self.action_space.high.max = lambda: high
        self.action_space.shape = [2]
        self.observation_space = DotMap()
        self.observation_space.shape = (3, rl_image_size, num_cameras * rl_image_size)
        self.observation_space.dtype = np.dtype(np.uint8)
        self.reward_range = None
        self.metadata = None
        self.action_space.sample = lambda: np.random.uniform(low=low, high=high,
                                                             size=self.action_space.shape[0]).astype(np.float32)

        # roaming carla agent

        # Implementation note.
        self.agent = None
        self.count = 0
        self.dist_s = 0
        self.return_ = 0
        self.collide_count = 0
        self.lane_invasion_count = 0
        self.centering_factor_reward_accumulation_count = 0  # Reward-design note.
        self.angle_factor_reward_accumulation_count = 0  # Reward-design note.
        self.reward_progress_reward_accumulation_count = 0  # Implementation note.
        self.count_total = 0
        self.cross_track_error = 0  # Tracking-error note.
        self._cprog_accumulation_count = 0  # Reward-design note.
        self.r_progress = 0  # Reward-design note.
        self.distance_accumulation_count = 0  # Implementation note.
        self.distance_forward = 0.0  # Implementation note.
        self.distance_net = 0.0  # Implementation note.
        self.arrive_flag = 0  # Implementation note.
        self.speed_accumulation_count = 0  # Implementation note.
        self.count_all = 0  # Training-related note.

        # Speed-related note.
        self.q_center = 0  # Tracking-error note.
        self.q_angle = 0  # Tracking-error note.
        self.g_track = 0  # Implementation note.
        self.centering_factor_delta = 0  # Tracking-error note.
        self.angle_factor_delta = 0  # Tracking-error note.
        self.centering_factor_pre = 0  # Tracking-error note.
        self.angle_factor_pre = 0  # Implementation note.

        # Speed-related note.
        self.speed_low_count = 0  # Speed-related note.

        # Implementation note.
        self._epis_e_y = []  # Tracking-error note.
        self._epis_center = []  # Implementation note.
        self._epis_angle = []  # Implementation note.

        self.lat_kp_cte = 0.9  # Implementation note.
        self.lat_kd_cte = 0.25  # Implementation note.
        self._prev_cte = 0.0

        # Implementation note.


        if self.scenarios == "ghost_static":
            self.collide_count_max = 1
            self.lane_invasion_count_max = 5
        elif self.scenarios == "highway":
            self.collide_count_max = 20
            self.lane_invasion_count_max = 5
        elif self.scenarios == "highway_random":
            self.collide_count_max = 20
            self.lane_invasion_count_max = 5
        else:
            sys.exit()

        self.velocities = []
        self.world.tick()
        self.reset()  # creates self.agent

    def _on_collision(self, event):
        impulse = event.normal_impulse
        intensity = math.sqrt(impulse.x ** 2 + impulse.y ** 2 + impulse.z ** 2)
        # print('Collision (intensity {})'.format(intensity))
        if self.scenarios == "ghost_static":
            self._collision_intensities_during_last_time_step.append(1)
        elif self.scenarios == "highway":
            self._collision_intensities_during_last_time_step.append(intensity)
        elif self.scenarios == "highway_random":
            self._collision_intensities_during_last_time_step.append(intensity)
        else:
            sys.exit()

    def _on_invasion(self, event):
        lane_types = set(x.type for x in event.crossed_lane_markings)
        text = ['%r' % str(x).split()[-1] for x in lane_types]
        # Record only where there are solid lines
        if "Solid" in str(text[0]) or "Vegetation" in str(text[0]):
            # print('Invasion (type {})'.format(str(text[0])))
            self._lane_invasion_intensities_during_last_time_step.append(1)

    def reset(self):
        self.waypoints_planner.reset()
        self.reset_vehicle()
        self.world.tick()
      # Route-planning note.
        # route = getattr(self.waypoints_planner, 'route_waypoints', None)
        # if route is not None and len(route) > 1:
        #     def _get_wp(elem):
        # Implementation note.
        #         if hasattr(elem, 'transform'):
        #             return elem  # Waypoint
        #         if isinstance(elem, (list, tuple)) and len(elem) > 0 and hasattr(elem[0], 'transform'):
        #             return elem[0]  # (Waypoint, RoadOption)
        #         return None
        #
        #     prev = _get_wp(route[0])
        #     for i in range(1, len(route)):
        #         cur = _get_wp(route[i])
        #         if prev is not None and cur is not None:
        #             self.world.debug.draw_line(
        #                 prev.transform.location, cur.transform.location,
        #                 thickness=0.2,
        #                 color=carla.Color(0, 255, 0),
        #                 life_time=0.0
        #             )
        #         prev = cur
        #————————————————————————————————————————————————#
        if self.scenarios == "highway_random":
            self.reset_random_vehicles()
        elif self.scenarios == "ghost_static":
            self.walker_probe = None
            self.walker_flag = False
            self.reset_ghost_scenarios()

        self.world.tick()
        self.agent = RoamingAgentModified(self.vehicle, follow_traffic_lights=False)
        self.count = 0
        self.dist_s = 0
        self.return_ = 0
        self.velocities = []


        # Implementation note.
        # Vehicle-control note.
        vehicle_location = self.vehicle.get_location()
        vehicle_xy = np.array([vehicle_location.x, vehicle_location.y])
        goal_xy = np.array([self.goal_location.x, self.goal_location.y])
        self.last_dist_to_goal = np.linalg.norm(vehicle_xy - goal_xy)

        self.count_total = 0  # Training-related note.
        self._prev_centering_factor = None  # Tracking-error note.
        self._prev_d = None  # Tracking-error note.
        self._ey_ema_d = None
        # Debug visualization note.
        self.centering_factor_reward_accumulation_count = 0  # Reward-design note.
        self.angle_factor_reward_accumulation_count = 0  # Reward-design note.
        self.reward_progress_reward_accumulation_count = 0  # Implementation note.
        self._cprog_accumulation_count = 0  # Reward-design note.
        self.r_progress = 0  # Reward-design note.
        self.distance_accumulation_count = 0  # Implementation note.
        self.distance_forward = 0.0  # Implementation note.
        self.distance_net = 0.0  # Implementation note.
        self.arrive_flag = 0  # Implementation note.

        # Speed-related note.
        self._warmup_steps = 200  # Implementation note.
        self._stall_counter = 0

        # Speed-related note.
        self.speed_accumulation_count = 0  # Implementation note.

        # Speed-related note.
        self.q_center = 0  # Tracking-error note.
        self.q_angle = 0  # Tracking-error note.
        self.g_track = 0  # Implementation note.
        self.centering_factor_delta = 0  # Tracking-error note.
        self.angle_factor_delta = 0  # Tracking-error note.
        self.centering_factor_pre = 0  # Tracking-error note.
        self.angle_factor_pre = 0  # Implementation note.
        self.v_ref = 20  # Speed-related note.
        self.speed_low_count = 0  # Speed-related note.

        # Implementation note.
        self._epis_e_y = []  # Tracking-error note.
        self._epis_center = []  # Implementation note.
        self._epis_angle = []  # Implementation note.
        # Implementation note.
        obs, _, _, _ = self.step(action=None)
        return obs

    def reset_vehicle(self):
        # I modified this function
        self.vehicle_start_pose = self.stat_pose
        if self.vehicle is None:
            # create vehicle
            blueprint_library = self.world.get_blueprint_library()
            vehicle_blueprint = blueprint_library.find('vehicle.tesla.model3')
            self.vehicle = self.world.spawn_actor(vehicle_blueprint, self.vehicle_start_pose)
            # self.vehicle.set_light_state(carla.libcarla.VehicleLightState.HighBeam)  # HighBeam # LowBeam  # All
        else:
            self.vehicle.set_transform(self.vehicle_start_pose)
        # carla > 0.9.10 :
        # self.vehicle.set_target_velocity(carla.Vector3D())
        # self.vehicle.add_angular_impulse(carla.Vector3D())
        # carla <= 0.9.8  :
        self.vehicle.set_velocity(carla.Vector3D())
        self.vehicle.set_angular_velocity(carla.Vector3D())

    def _enable_autopilot(self, actor, enabled=True):
        """
        Implementation note.
        Implementation note.
        Implementation note.
        """
        import carla
        tm_port = int(self.trafficManagerPort)
        try:
            # Implementation note.
            actor.set_autopilot(enabled, tm_port)
        except TypeError:
            # Implementation note.
            actor.set_autopilot(enabled)
            if enabled:
                # Implementation note.
                self.client.apply_batch([carla.command.SetAutopilot(actor.id, True, tm_port)])

    def reset_random_vehicles(self):
        """
           Implementation note.
           Implementation note.
             Implementation note.
             Implementation note.
           """
        world = self.world
        tm = self.traffic_manager
        tm.set_global_distance_to_leading_vehicle(2.5)
        tm.global_percentage_speed_difference(0.0)  # Implementation note.

        # Vehicle-control note.
        if hasattr(self, "_npc_actors") and self._npc_actors:
            for a in list(self._npc_actors):
                if a.is_alive:
                    a.destroy()
            self._npc_actors = []
        else:
            self._npc_actors = []
        self._cutin_npc = None
        self._cutin_hook = None

        # Implementation note.
        try:
            blueprints = world.get_blueprint_library().filter("vehicle.*")
            spawn_points = self.map.get_spawn_points()
            random.shuffle(spawn_points)
            bg_num = min(20, len(spawn_points))  # Vehicle-control note.
            for sp in spawn_points[:bg_num]:
                bp = random.choice(blueprints)
                v = world.try_spawn_actor(bp, sp)
                if v is not None:
                    self._enable_autopilot(v, True)
                    tm.auto_lane_change(v, True)
                    tm.distance_to_leading_vehicle(v, 2.5)
                    self._npc_actors.append(v)
            self.world.tick()
        except Exception as e:
            print(f"Debug information.")

        # Vehicle-control note.
        def _pick_adjacent_lane(ego_wp, prefer='right'):
            adj = None
            if prefer == 'right':
                try:
                    adj = ego_wp.get_right_lane()
                except:
                    adj = None
            if adj is None:
                try:
                    adj = ego_wp.get_left_lane()
                except:
                    adj = None
            if adj is None or adj.lane_type != carla.LaneType.Driving:
                return None
            return adj

        try:
            ego_loc = self.vehicle.get_location()
            ego_wp = self.map.get_waypoint(ego_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
            adj_wp = _pick_adjacent_lane(ego_wp, prefer='right')
            if adj_wp is None:
                print("Debug information.")
                return

            ahead_dist = 25.0
            seq = adj_wp.next(ahead_dist)
            spawn_wp = seq[0] if len(seq) > 0 else adj_wp
            tf = spawn_wp.transform
            tf.location.z += 0.2

            bp_lib = world.get_blueprint_library()
            veh_bp = (bp_lib.filter("vehicle.*model3*") or bp_lib.filter("vehicle.*"))[0]
            npc = world.try_spawn_actor(veh_bp, tf)
            if npc is None:
                # Implementation note.
                seq2 = spawn_wp.next(10.0)
                if len(seq2) > 0:
                    npc = world.try_spawn_actor(veh_bp, seq2[0].transform)

            if npc is None:
                print("Debug information.")
                return

            self._enable_autopilot(npc, True)
            tm.auto_lane_change(npc, True)
            tm.distance_to_leading_vehicle(npc, 2.0)
            tm.vehicle_percentage_speed_difference(npc, -12.0)  # Implementation note.
            self.world.tick()  # Implementation note.
            self._npc_actors.append(npc)
            self._cutin_npc = npc
            self._cutin_target_lane_id = ego_wp.lane_id
            print(
                f"Debug information.")

        except Exception as e:
            print(f"Debug information.")
            return

        # Implementation note.
        def _maybe_trigger_cutin():
            npc = self._cutin_npc
            if npc is None or (not npc.is_alive):
                self._cutin_npc = None
                self._cutin_hook = None
                return

            try:
                ego = self.vehicle
                ego_loc = ego.get_location()
                npc_loc = npc.get_location()

                # Implementation note.
                ego_wp_now = self.map.get_waypoint(ego_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
                fwd = ego_wp_now.transform.get_forward_vector()
                fx, fy = fwd.x, fwd.y
                dx = npc_loc.x - ego_loc.x
                dy = npc_loc.y - ego_loc.y
                # Implementation note.
                s = dx * fx + dy * fy  # Implementation note.
                n = -dx * fy + dy * fx  # Implementation note.

                close_longitudinal = (-3.0 <= s <= 8.0)  # Implementation note.
                close_lateral = (abs(n) <= 4.0)  # Implementation note.

                if close_longitudinal and close_lateral:
                    # Implementation note.
                    to_right = (n > 0.0)  # Implementation note.
                    tm.force_lane_change(npc, to_right)
                    print(f"Debug information.")
                    # Implementation note.
                    self._cutin_npc = None
                    self._cutin_hook = None
            except Exception as e:
                print(f"Debug information.")
                self._cutin_npc = None
                self._cutin_hook = None

        # Implementation note.
        self._cutin_hook = _maybe_trigger_cutin

        print("[diag] TM sync:", self.traffic_manager.get_synchronous_mode(),
              "port:", int(self.trafficManagerPort))

        if self._cutin_npc is not None:
            vel = self._cutin_npc.get_velocity()
            spd = (vel.x ** 2 + vel.y ** 2 + vel.z ** 2) ** 0.5 * 3.6
            self.world.debug.draw_string(
                self._cutin_npc.get_location() + carla.Location(z=1.2),
                f"NPC {spd:.1f} km/h", color=carla.Color(0, 255, 0), life_time=1.0)

    # test env
    def compute_steer_action(self):
        control = self.agent.run_step()  # PID decides control.steer
        steer = control.steer
        throttle = control.throttle
        brake = control.brake
        throttle_brake = -brake
        if throttle > 0.:
            throttle_brake = throttle
        steer_action = np.array([steer, throttle_brake], dtype=np.float32)
        return steer_action

    def step(self, action):
        rewards = []
        for _ in range(self.frame_skip):  # default 1
            next_obs, reward, done, info = self.simulator_step(action)
            rewards.append(reward)
            if done:
                break
        return next_obs, np.mean(rewards), done, info  # just last info?

    def _direct_control(self, v_cur, v_ref, cte, dt):
        """
        Implementation note.
          Implementation note.
          Implementation note.
          Implementation note.
          Implementation note.
        Implementation note.
        """
        import numpy as np
        import math

        # Implementation note.
        if not hasattr(self, "k_stanley"):
            self.k_stanley = 0.8  # Implementation note.
        if not hasattr(self, "lat_kd_cte"):
            self.lat_kd_cte = 0.25  # Implementation note.
        if not hasattr(self, "_prev_cte"):
            self._prev_cte = 0.0

        if not hasattr(self, "lon_kp"):
            self.lon_kp, self.lon_ki, self.lon_kd = 0.6, 0.05, 0.0  # Implementation note.
        if not hasattr(self, "_lon_int"):
            self._lon_int, self._lon_prev_err = 0.0, 0.0

        if not hasattr(self, "previous_throttle"):
            self.previous_throttle = 0.0
        if not hasattr(self, "previous_steer"):
            self.previous_steer = 0.0

        dt = max(1e-3, float(dt))
        v_cur = float(v_cur)
        v_ref = float(v_ref)
        cte = float(cte)

        # Implementation note.
        # Implementation note.
        stanley = math.atan2(self.k_stanley * cte, max(v_cur, 0.1))
        d_cte = (cte - self._prev_cte) / dt
        self._prev_cte = cte

        steer_cmd = -stanley + (-self.lat_kd_cte * d_cte)

        # Implementation note.
        alpha = 0.3  # Implementation note.
        steer = (1 - alpha) * self.previous_steer + alpha * steer_cmd
        steer = float(np.clip(steer, -1.0, 1.0))

        # Speed-related note.
        err = v_ref - v_cur
        self._lon_int += err * dt
        der = (err - self._lon_prev_err) / dt
        self._lon_prev_err = err

        a = self.lon_kp * err + self.lon_ki * self._lon_int + self.lon_kd * der  # Speed-related note.

        # Speed-related note.
        if a >= 0.0:
            throttle = self.previous_throttle * 0.5 + 0.5 * (a / 3.0)  # Implementation note.
            brake = 0.0
        else:
            throttle = 0.0
            brake = (-a) / 5.0  # Vehicle-control note.

        # Implementation note.
        if v_cur < 0.3:
            brake = 0.0
            throttle = max(throttle, 0.15)
        throttle = float(np.clip(throttle, 0.0, 1.0))
        brake = float(np.clip(brake, 0.0, 1.0))
        if brake > 1e-3:
            throttle = 0.0

        # Implementation note.
        self.previous_throttle = throttle
        self.previous_steer = steer

        return steer, throttle, brake

    def _stanley_control(self, v_cur, v_ref, cte, dt):
        """
        Implementation note.
          Implementation note.
          Implementation note.
          Implementation note.
          Implementation note.
        Implementation note.
        """
        import numpy as np, math

        # Implementation note.
        # Implementation note.
        if not hasattr(self, "stanley_k"):
            self.stanley_k = 1.4  # Tracking-error note.
        if not hasattr(self, "stanley_kd"):
            self.stanley_kd = 1  # Implementation note.
        if not hasattr(self, "stanley_vsoft"):
            self.stanley_vsoft = 0.6  # Implementation note.
        if not hasattr(self, "_prev_cte"):
            self._prev_cte = 0.0

        # Implementation note.
        if not hasattr(self, "lon_kp"):
            self.lon_kp, self.lon_ki, self.lon_kd = 0.6, 0.05, 0.0
        if not hasattr(self, "_lon_int"):
            self._lon_int, self._lon_prev_err = 0.0, 0.0

        # Implementation note.
        if not hasattr(self, "previous_throttle"):
            self.previous_throttle = 0.0
        if not hasattr(self, "previous_steer"):
            self.previous_steer = 0.0

        # Implementation note.
        dt = max(1e-3, float(dt))
        v = float(max(v_cur, 0.0))
        vref = float(max(v_ref, 0.0))
        cte = float(cte)

        # Implementation note.
        # Tracking-error note.
        # Implementation note.
        # Implementation note.
        if hasattr(self, "heading_error"):
            psi_e = float(self.heading_error)  # Implementation note.
        else:
            d_cte = (cte - self._prev_cte) / dt
            arc = max(v * dt, 1e-3)  # Implementation note.
            psi_e = np.clip(d_cte / max(arc, 1e-3), -0.7, 0.7)
        # Implementation note.
        d_cte = (cte - self._prev_cte) / dt
        self._prev_cte = cte

        # Implementation note.
        stanley_term = math.atan2(self.stanley_k * cte, v + self.stanley_vsoft)

        # Implementation note.
        steer_cmd_rad = psi_e + stanley_term - self.stanley_kd * d_cte

        # Implementation note.
        # Vehicle-control note.
        steer_raw = math.tanh(steer_cmd_rad)  # Implementation note.
        alpha = 0.2  # Implementation note.
        steer = (1 - alpha) * self.previous_steer + alpha * steer_raw
        steer = float(np.clip(steer, -1.0, 1.0))

        # Speed-related note.
        err = vref - v
        self._lon_int += err * dt
        der = (err - self._lon_prev_err) / dt
        self._lon_prev_err = err
        a_des = self.lon_kp * err + self.lon_ki * self._lon_int + self.lon_kd * der  # Speed-related note.

        # Implementation note.
        if a_des >= 0.0:
            throttle = 0.5 * self.previous_throttle + 0.5 * (a_des / 3.0)  # Implementation note.
            brake = 0.0
        else:
            throttle = 0.0
            brake = (-a_des) / 5.0

        # Implementation note.
        if v < 0.3:
            brake = 0.0
            throttle = max(throttle, 0.15)
        throttle = float(np.clip(throttle, 0.0, 1.0))
        brake = float(np.clip(brake, 0.0, 1.0))
        if brake > 1e-3:
            throttle = 0.0

        # Implementation note.
        self.previous_throttle = throttle
        self.previous_steer = steer

        return steer, throttle, brake


    def simulator_step(self, action, dt=0.05):
        if self.scenarios == "ghost_static":
            #
            vehicle_velocity = self.vehicle.get_velocity()  # Vecor3D
            vehicle_velocity_xy = np.array([vehicle_velocity.x, vehicle_velocity.y])
            ego_speed = np.linalg.norm(vehicle_velocity_xy)
            # Implementation note.
            TargetLocation = [-76.393974, -2.885394]
            # Get the current position
            current_position = np.array([self.walker_probe.get_location().x, self.walker_probe.get_location().y])
            # Compute the distance from TargetLocation
            dist_from_TargetLocation = np.linalg.norm(TargetLocation - current_position)

            # Compute the distance from vehicle
            vehicle_location = [self.vehicle.get_location().x, self.vehicle.get_location().y]
            dist_from_vehicle_location = np.linalg.norm(vehicle_location - current_position)
            # print("dist_from_vehicle_location:", dist_from_vehicle_location)
            if self.walker_flag is False and dist_from_vehicle_location < 30:
                pedestrain_control = carla.WalkerControl()
                # Speed-related note.
                if ego_speed >= 3.0:
                    pedestrain_control.speed = 1.0
                    pedestrain_rotation = carla.Rotation(0, -90, 0)
                    pedestrain_control.direction = pedestrain_rotation.get_forward_vector()
                    self.walker_probe.apply_control(pedestrain_control)
                    self.walker_flag = True
                elif ego_speed < 3.0:
                    pedestrain_control.speed = 0.5
                    pedestrain_rotation = carla.Rotation(0, -90, 0)
                    pedestrain_control.direction = pedestrain_rotation.get_forward_vector()
                    self.walker_probe.apply_control(pedestrain_control)
                    self.walker_flag = True

            if self.walker_flag is True and (dist_from_TargetLocation < 1.0):
                control = carla.WalkerControl()
                control.direction.x = 0
                control.direction.z = 0
                control.direction.y = 0
                self.walker_probe.apply_control(control)
                self.walker_flag = False

        if self.render_display:
            if should_quit():
                return
            self.clock.tick()

        if hasattr(self, '_cutin_hook') and self._cutin_hook:
            self._cutin_hook()

        # Vehicle-control note.
        vel_s, speed, done, centering_factor, angle_factor, self.cross_track_error = self.waypoints_planner.get_angle_diff(self.count,
                                                                                                  self.scenarios)
        # Implementation note.
        self.speed_accumulation_count += vel_s
        # Vehicle-control note.
        if vel_s < 0.5:
            self.speed_low_count += 1
        else:
            self.speed_low_count = 0

        # Implementation note.
        # Implementation note.
        A_LAT_MAX = 10  # Speed-related note.
        KAPPA_SCALE = 1.1  # Implementation note.
        VEL_GATE_R = 0.92  # Speed-related note.
        P_KAPPA = 4.5  # Implementation note.
        V_REF_FLOOR = 9  # Speed-related note.

        err = max(0.0, 1.0 - float(angle_factor))  # Implementation note.
        kappa = KAPPA_SCALE * (err ** P_KAPPA)  # Implementation note.
        v_ref_curve = float(np.sqrt(A_LAT_MAX / (kappa + 1e-6)))  # Implementation note.
        v_ref_local = max(V_REF_FLOOR, min(float(self.v_ref), v_ref_curve))  # Speed-related note.



        # Tracking-error note.
        # Implementation note.
        self._center_ema = 0.7 * getattr(self, '_center_ema', centering_factor) + 0.3 * centering_factor
        self._angle_ema = 0.7 * getattr(self, '_angle_ema', angle_factor) + 0.3 * angle_factor

        # Tracking-error note.
        self.centering_factor_delta = self._center_ema - getattr(self, '_center_prev', self._center_ema)
        self.angle_factor_delta = self._angle_ema - getattr(self, '_angle_prev', self._angle_ema)

        # Implementation note.
        self._center_prev = self._center_ema
        self._angle_prev = self._angle_ema

        # Implementation note.
        self.trend_center = 1.0 / (1.0 + np.exp(+4.0 * (self.centering_factor_delta / 0.02)))  # Implementation note.
        self.trend_angle = 1.0 / (1.0 + np.exp(+4.0 * (self.angle_factor_delta / 0.02)))  # Implementation note.

        # Implementation note.
        self.q_center = centering_factor
        self.q_angle = angle_factor

        # Implementation note.
        # Route-planning note.
        # Tracking-error note.
        self.g_track = (self.q_center * self.q_angle) ** 0.5

        # Tracking-error note.
        # Vehicle-control note.


        # Vehicle-control note.
        action = None
        if action is not None:

            # Vehicle-control note.
            steer = float(action[0])  # Implementation note.
            a_long = float(action[1])  # Vehicle-control note.
            a_long = np.clip(a_long, -1.0, 1.0)  # Implementation note.

            # Vehicle-control note.
            MIN_THROTTLE = 0.10  # Implementation note.
            FIXED_THROTTLE = 0.3  # Implementation note.
            HANDOVER_STEPS = 120  # Implementation note.

            ratio = vel_s / max(1.0, v_ref_local)  # Speed-related note.

            # Vehicle-control note.
            # Implementation note.
            nn_throttle = 0.5 * (np.clip(a_long, -1.0, 1.0) + 1.0)  #
            # Vehicle-control note.
            nn_brake = max(-a_long, 0.0)  # Implementation note.

            # Implementation note.
            # Vehicle-control note.
            if self.count < self._warmup_steps:  # Implementation note.
                throttle_cmd = FIXED_THROTTLE  # Implementation note.
                brake_cmd = 0.0  # Vehicle-control note.
            else:
            # Implementation note.
                tau_raw = (self.count - self._warmup_steps) / float(HANDOVER_STEPS)  # Implementation note.
                tau = np.clip(tau_raw, 0.0, 1.0)  # Implementation note.

                w = 0.6 * tau + 0.4 * self.g_track  # Implementation note.

                throttle_cmd = (1.0 - w) * FIXED_THROTTLE + w * nn_throttle  # Implementation note.

                if vel_s < VEL_GATE_R * v_ref_local:
                    # Speed-related note.
                    BOOST_K = 0.45  # Implementation note.
                    throttle_cmd = np.clip(throttle_cmd + BOOST_K * (1.0 - ratio), 0.0, 1.0)  # Speed-related note.
                # Speed-related note.
                if vel_s > v_ref_local:
                    reduce = np.clip((vel_s - v_ref_local) / max(1.0, v_ref_local), 0.0, 1.0)  # Speed-related note.
                    throttle_cmd *= (1.0 - 0.35 * reduce)  # Implementation note.


                # Vehicle-control note.
                if vel_s < VEL_GATE_R * v_ref_local:
                    brake_cmd = 0.0
                else:
                    brake_cmd = nn_brake

            # Implementation note.
            # Implementation note.
            SMOOTH = 0.5  # Implementation note.
            throttle = (1.0 - SMOOTH) * self.previous_throttle + SMOOTH * throttle_cmd
            brake = (1.0 - SMOOTH) * self.previous_brake + SMOOTH * brake_cmd
            # Implementation note.



            if brake < 0.05 and ratio < 0.90:  # Implementation note.
                throttle = max(throttle, 0.15)  # Implementation note.

            # Speed-related note.
            if speed < 0.5:
                brake = 0.0  # Speed-related note.
                throttle = max(throttle, MIN_THROTTLE)  # Speed-related note.
            else:  # Implementation note.
                if brake > 1e-3:
                    throttle = 0.0
                elif throttle > 1e-3:
                    brake = 0.0

            throttle = np.clip(throttle, 0.0, 1.0)  # Vehicle-control note.
            brake = np.clip(brake, 0.0, 1.0)
            # Vehicle-control note.
            # hazard = (
            #         (vel_s > 1.05 * self.v_ref) or
            #         (abs(self.cross_track_error) > 0.7 and self.centering_factor_delta > 0) or
            # Tracking-error note.
            # )
            # Speed-related note.
            # Implementation note.
            #     if self.count % 50 == 0:
            # Implementation note.
            #         print(f"test_par: {test_par}, g_track: {self.g_track}")
            # throttle = max(0.0, a_long_mixed)
            # brake = max(0.0, -a_long_mixed)

            # Vehicle-control note.



            # Vehicle-control note.


            vehicle_control = carla.VehicleControl(
                throttle=throttle,
                steer=steer,
                brake=brake,
                hand_brake=False,
                reverse=False,
                manual_gear_shift=False
            )


            self.vehicle.apply_control(vehicle_control)
        else:
            v_ref = 10
            # steer, throttle, brake = self._direct_control(
            # Speed-related note.
            # Speed-related note.
            #     cte=float(self.cross_track_error),
            #     dt=dt
            # )

            steer, throttle, brake = self._stanley_control(
                v_cur=vel_s,  # Speed-related note.
                v_ref=v_ref,  # Speed-related note.
                cte=float(-self.cross_track_error),
                dt=dt
            )
            self.vehicle.apply_control(carla.VehicleControl(throttle=throttle, steer=steer, brake=brake))

        self.previous_throttle = throttle
        prev = self.previous_steer  # Implementation note.
        self.previous_steer = steer
        self.previous_brake = brake
        # Vehicle-control note.

        # Implementation note.
        # Advance the simulation and wait for the data.
        if self.render_display:
            snapshot, image_rgb, image_rl  = self.sync_mode.tick( timeout=2.0)
        else:
            snapshot, image_rl,  = self.sync_mode.tick(  timeout=2.0)

        info = {}
        info['reason_each_episode_ended'] = ''  # Implementation note.
        # 1.Center line deviation penalty
        vel_s, speed, done, centering_factor, angle_factor, self.cross_track_error = self.waypoints_planner.get_angle_diff(self.count,
                                                                                                  self.scenarios)

        # Reward-design note.
        # Reward-design note.
        # Implementation note.
        k_center, k_angle = 1.0, 1.5  # Tracking-error note.
        r_center = centering_factor
        r_angle = angle_factor ** k_angle
        # Implementation note.
        r_smooth = math.exp(-abs(steer - prev) / 0.10)  # Implementation note.

        # Reward-design note.
        # Implementation note.
        # Implementation note.
        # Reward-design note.

        # Reward-design note.
        d_now = self.waypoints_planner.distance_from_center  # m

        # Implementation note.
        if self._ey_ema_d is None:
            self._ey_ema_d = d_now
        else:
            self._ey_ema_d = 0.7 * self._ey_ema_d + 0.3 * d_now

        if self._prev_d is None:
            self._prev_d = self._ey_ema_d
        # Tracking-error note.
        delta_d = self._prev_d - self._ey_ema_d  # Tracking-error note.
        # Implementation note.
        r_cprog = np.clip(delta_d / 0.05, 0.0, 1.0)  # Implementation note.

        # Implementation note.
        gate = max(0.2, (centering_factor ** 1.0) * (angle_factor ** 0.6))  # Implementation note.

        r_cprog *= gate

        # Implementation note.
        self._prev_d = self._ey_ema_d
        self._cprog_accumulation_count += r_cprog

        # Implementation note.
        if self.count % 50 == 0:
            print(f"[{self.count}] d_now={d_now:.2f}, ema={self._ey_ema_d:.2f}, "
                  f"Δd={delta_d:.3f}, gate={gate:.2f}, r_cprog_step={r_cprog:.3f}")
            print("Speed debug information.",vel_s)
            print("Debug information.", self.count_all)
            print("Throttle debug information.",throttle)
            print("Speed debug information.",v_ref_local)

        # Reward-design note.

        # Reward-design note.
        step_prog = vel_s * dt  # Implementation note.
        self.distance_forward += max(0.0, step_prog)
        self.distance_net += step_prog
        # Debug visualization note.
        info['distance_step_pos'] = float(max(0.0, step_prog))
        info['distance_step_signed'] = float(step_prog)

        self.distance_accumulation_count +=  vel_s * dt
        # Reward-design note.

        # Reward-design note.
        cte = float(self.cross_track_error)
        steer = float(steer)
        s_max = 1.0

        # Implementation note.
        r_dir = 0.5 * (1.0 + np.sign(-cte * steer)) * (min(abs(steer) / s_max, 1.0) ** 0.5)

        # Implementation note.
        abs_cte = abs(cte)
        if not hasattr(self, "_prev_abs_cte"):
            self._prev_abs_cte = abs_cte
        delta = self._prev_abs_cte - abs_cte
        self._prev_abs_cte = abs_cte

        cte_improve_ref = 0.03  # Implementation note.
        r_state = np.clip(delta / cte_improve_ref, -1.0, 1.0)
        r_state = (r_state + 1.0) * 0.5

        # Implementation note.
        cte_ref = 0.40  # Implementation note.
        need = 1.0 - np.exp(-abs_cte / cte_ref)

        # Reward-design note.
        w_r_fix = 5.0  # Reward-design note.
        r_fix = w_r_fix * (0.5 * r_dir + 0.5 * r_state) * need

        # Reward-design note.


        # Reward-design note.
        # Reward-design note.
        self.speed_sigma = 2.0  # Speed-related note.

        # Reward-design note.

        # Implementation note.
        # ratio = vel_s / max(1.0, v_ref_local)

        # Speed-related note.
        # Vehicle-control note.
        # over = max(0.0, vel_s - v_ref_local)
        # Speed-related note.
        # Speed-related note.

        # Reward-design note.
        S_ANCHOR = 10.0  # Implementation note.

        # Implementation note.
        gate_curve = np.sqrt(np.clip(v_ref_local / S_ANCHOR, 0.0, 1.0))

        # Reward-design note.
        S_MAX_REWARD = 10.0
        speed_norm = np.clip(vel_s / S_MAX_REWARD, 0.0, 1.0)  # Speed-related note.
        r_speed_main = speed_norm

        # Implementation note.
        ratio_local = vel_s / max(1e-3, v_ref_local)  # Speed-related note.
        r_speed_pen = -0.10 * max(0.0, 0.60 - ratio_local)  # Speed-related note.

        r_speed = r_speed_main + r_speed_pen

        # Reward-design note.
        if not hasattr(self, "_prev_speed"):  # Speed-related note.
            self._prev_speed = speed
        a_est = (speed - self._prev_speed) / dt  # Speed-related note.
        self._prev_speed = speed  # Speed-related note.

        # Implementation note.
        warm = np.clip(self.count / 30000., 0., 1.)  # Implementation note.
        bonus_k = 0.18 * (1.0 - warm) + 0.05 * warm                             #
        if speed < VEL_GATE_R * v_ref_local:
            bonus_acc = bonus_k * max(0.0, a_est)  # Reward-design note.
        else:
            bonus_acc = 0.0

        speed_reward = bonus_acc + r_speed
        # Reward-design note.
        if self.count % 50 == 0:
            print("Reward debug information.", speed_reward)

        sched = min(1.0, self.count_all / 20000.0)  # Reward-design note.

        # Reward-design note.
        gate_track = 0.3 + 0.7 * float(self.g_track)  # ∈[0.3,1]

        # Reward-design note.
        # gate_curve = float(v_ref_local / max(1.0, self.v_ref))  # ∈(0,1]


        # Implementation note.

        # Vehicle-control note.
        gate_heading = float(angle_factor ** 0.5)  # ∈[0,1]
        gate_center = np.clip((centering_factor - 0.55) / 0.45, 0.0, 1.0)  # Reward-design note.

        w_velocity = 12.0 * sched * gate_curve * gate_heading * (gate_center ** 2)  # Implementation note.
        # Reward-design note.


        # Reward-design note.
        # Tracking-error note.
        corr = self.cross_track_error * steer  # Implementation note.
        pen_dir = np.maximum(0.0, corr)  # Implementation note.
        pen_dir = np.clip(pen_dir/0.4, 0.0, 1.0)  # Implementation note.
        x = min(abs(self.cross_track_error) / self.waypoints_planner.max_distance_from_center, 1.0)  # 0~1
        pen_dir *= np.clip((x - 0.2) / 0.8, 0.0, 1.0)  # Vehicle-control note.
        if self.count % 50 == 0:
            print("Debug information.",pen_dir)
            print("\n\n\n")
        # Implementation note.

        # Implementation note.
        # Reward-design note.
        # Implementation note.
        # Reward-design note.
        self.centering_factor_reward_accumulation_count += centering_factor
        self.angle_factor_reward_accumulation_count += angle_factor

        # Implementation note.
        # Training-related note.
        # 2.Collision penalty
        collision_intensities_during_last_time_step = sum(self._collision_intensities_during_last_time_step)
        self._collision_intensities_during_last_time_step.clear()  # clear it ready for next time step
        assert collision_intensities_during_last_time_step >= 0.
        colliding = float(collision_intensities_during_last_time_step > 0.)
        if colliding:
            self.collide_count += 1
        else:
            self.collide_count = 0
        if self.collide_count >= self.collide_count_max:
            print("Episode fail: too many collisions ({})! (frame {})".format(speed, self.collide_count))
            done = True
        # Training-related note.

        # Training-related note.
        # 3.Line pressure punishment
        lane_invasion_times_during_last_time_step = sum(self._lane_invasion_intensities_during_last_time_step)
        self._lane_invasion_intensities_during_last_time_step.clear()  # clear it ready for next time step
        assert lane_invasion_times_during_last_time_step >= 0.
        self.lane_invasion_count = lane_invasion_times_during_last_time_step
        if self.scenarios != "highway_random" and self.lane_invasion_count >= self.lane_invasion_count_max:
            print("Episode fail: too many lane_invasion ({})! (frame {})".format(speed, self.lane_invasion_count))
            done = True
        # Training-related note.
        # Implementation note.

        # Vehicle-control note.
        vehicle_location = self.vehicle.get_location()
        vehicle_xy = np.array([vehicle_location.x, vehicle_location.y])
        goal_xy = np.array([self.goal_location.x, self.goal_location.y])
        dist_to_goal = np.linalg.norm(vehicle_xy - goal_xy)
        # print("dist_to_goal:", dist_to_goal)

        # Reward-design note.
        # Reward-design note.
        progress = self.last_dist_to_goal - dist_to_goal  # Implementation note.
        reward_progress = np.clip(progress, -0.5, 0.5)  # Implementation note.
        self.reward_progress_reward_accumulation_count += reward_progress  # Reward-design note.
        self.last_dist_to_goal = dist_to_goal
        self.r_progress += reward_progress  # Reward-design note.
        # Reward-design note.

        # Reward-design note.
        # Reward-design note.
        r_vel_s = vel_s
        # Reward-design note.
        # Vehicle-control note.
        if dist_to_goal < 0.5:
            print("Episode done: arrive the goal. (frame %d)" % self.count)
            self.arrive_flag = 1
            done, vel_s = True, 0.

        # Implementation note.
        info['crash_intensity'] = collision_intensities_during_last_time_step
        info['throttle'] = throttle
        info['steer'] = steer
        info['brake'] = brake
        info['distance'] = vel_s * dt
        info['speed'] = float(speed)
        info['e_y'] = self.cross_track_error * 0.5  # Tracking-error note.
        info['angle_factor'] = angle_factor  # Tracking-error note.

        self._epis_e_y.append(float(self.cross_track_error))
        self._epis_angle.append(float(angle_factor))
        # Implementation note.
        # Closer to the goal
        # if dist_to_goal < self.last_dist_to_goal:
        #     reward_dist_to_goal = 1.0 / dist_to_goal  # 1.0 can be changed
        # else:
        reward_dist_to_goal = -0.001 * dist_to_goal
        # or
        self.last_dist_to_goal = dist_to_goal

        # Reward-design note.
        # Reward-design note.
        if self.scenarios == "ghost_static":
            collision_cost = 0.01 * collision_intensities_during_last_time_step
            lane_invasion_cost = 0.1 * lane_invasion_times_during_last_time_step
            # Implementation note.
            reward = vel_s * dt - collision_cost - lane_invasion_cost - 0.3 * abs(steer)

        elif self.scenarios == "highway":
            collision_cost = 0.001 * collision_intensities_during_last_time_step
            # reward = vel_s * dt + reward_dist_to_goal - collision_cost - 0.1 * brake - 0.1 * abs(steer)
            # Reward-design note.
            if self.algorithm == "ddqn":
                reward = vel_s * dt + centering_factor + angle_factor + reward_dist_to_goal
            elif self.algorithm == "ppo":
                # Reward-design note.
                # Reward-design note.
                w_center = 1.0
                w_angle = 0.20
                w_smooth = 0.25
                w_steering_alignment = 0.05
                w_dir_pen = 0.8     #0.8
                w_progress = 0.3
                w_cprog = 0.35
                w_r_fix = 5


                # Reward-design note.
                # reward = vel_s * dt + centering_factor + angle_factor + reward_dist_to_goal
                # Reward-design note.
                #reward = centering_factor + angle_factor + reward_dist_to_goal
                # Reward-design note.
                reward = 5.0 * (w_center * r_center
                                 + w_angle * r_angle
                                 + w_smooth * r_smooth
                                 + w_progress * r_vel_s
                                 + w_cprog * r_cprog
                                 + w_r_fix * r_fix
                                 + w_velocity * (bonus_acc + r_speed)
                                 - w_dir_pen * pen_dir
                                 ) - 1
                # Reward-design note.
                if self.arrive_flag:
                    R_goal = 600.0  # Implementation note.
                    time_bonus = 0.2 * R_goal * max(0.0, 1.0 - self.count / float(self._max_episode_steps))
                    reward += (R_goal + time_bonus)  # Reward-design note.
                    info['success'] = 1
                    arrive_Flag = 1
                    done = True
                # Reward-design note.
            # Route-planning note.
            elif self.algorithm == "sac":
                reward = vel_s * dt + reward_dist_to_goal + centering_factor - collision_cost - 0.1 * abs(steer)
            elif self.algorithm == "ddpg":
                reward = vel_s * dt + reward_dist_to_goal + centering_factor - collision_cost - 0.1 * abs(steer)
            elif self.algorithm == "td3":
                reward = vel_s * dt + reward_dist_to_goal + centering_factor - collision_cost - 0.1 * abs(steer)
            else:
                print("Reward debug information.")
                sys.exit()
        elif self.scenarios == "highway_random":
            collision_cost = 0.001 * collision_intensities_during_last_time_step
            if self.algorithm == "sac":
                reward = 200 * vel_s * dt - collision_cost - 0.1 * abs(steer)
            else:
                print("Unsupported algorithm.")
                sys.exit()
        else:
            print("Unsupported scenario.")
            sys.exit()
        # Reward-design note.



        self.dist_s += vel_s * dt
        self.return_ += reward
        # print("dist_s:", self.dist_s)

        self.weather.tick()

        # Draw the display.
        if self.render_display:
            draw_image(self.display, image_rgb)
            if self.display_text:
                self.display.blit(self.font.render('frame %d' % self.count, True, (255, 255, 255)), (8, 10))
                self.display.blit(self.font.render(
                    'highway progression %4.1f m/s (%5.2f m) (%5.2f speed)' % (vel_s, self.dist_s, speed), True,
                    (255, 255, 255)), (8, 28))
                self.display.blit(self.font.render('%5.2f meters off goal' % dist_to_goal, True, (255, 255, 255)),
                                  (8, 46))
                self.display.blit(
                    self.font.render('%5.2f reward (return %.1f)' % (reward, self.return_), True, (255, 255, 255)),
                    (8, 64))
                self.display.blit(
                    self.font.render('%5.2f collision intensity ' % collision_intensities_during_last_time_step, True,
                                     (255, 255, 255)), (8, 82))
                self.display.blit(
                    self.font.render('%5.2f thottle, %5.2f steer, %5.2f brake' % (throttle, steer, brake), True,
                                     (255, 255, 255)), (8, 100))
                self.display.blit(self.font.render(str(self.weather), True, (255, 255, 255)), (8, 118))
            pygame.display.flip()

        # get pixel image obs
        rgbs = []
        self.image_front = image_rl
        if self.num_cameras == 1:
            ims = [image_rl]
        elif self.num_cameras == 3:
            ims = [image_rl_left, image_rl, image_rl_right]
        elif self.num_cameras == 5:
            ims = [image_rl_lefter, image_rl_left, image_rl, image_rl_right, image_rl_righter]
        else:
            raise ValueError("num cameras must be 1 or 3 or 5")
        for im in ims:
            bgra = np.array(im.raw_data).reshape(self.rl_image_size, self.rl_image_size, 4)  # BGRA format
            bgr = bgra[:, :, :3]  # BGR format (84 x 84 x 3)
            rgb = np.flip(bgr, axis=2)  # RGB format (84 x 84 x 3)
            rgbs.append(rgb)
        rgb = np.concatenate(rgbs, axis=1)  # (84 x 252 x 3)
        # rgb: (84, 84, 3)
        # print("rgb:", rgb.shape)

        # Rowan added
        if self.render_display and self.save_display_images:
            image_name = os.path.join(self.image_dir, "display%08d.jpg" % self.count)
            pygame.image.save(self.display, image_name)
            # ffmpeg -r 20 -pattern_type glob -i 'display*.jpg' carla.mp4
        if self.save_rl_images:
            image_name = os.path.join(self.image_dir, "rl%08d.png" % self.count)
            im = Image.fromarray(rgb)
            metadata = PngInfo()
            metadata.add_text("throttle", str(throttle))
            metadata.add_text("steer", str(steer))
            metadata.add_text("brake", str(brake))
            im.save(image_name, "PNG", pnginfo=metadata)

            # # Example usage:
            # from PIL.PngImagePlugin import PngImageFile
            # im = PngImageFile("rl00001234.png")
            # # Actions are stored in the image's metadata:
            # print("Actions: %s" % im.text)
            # throttle = float(im.text['throttle'])  # range [0, 1]
            # steer = float(im.text['steer'])  # range [-1, 1]
            # brake = float(im.text['brake'])  # range [0, 1]
        self.count += 1
        self.count_total += 1  # Training-related note.
        self.count_all += 1  # Training-related note.
        next_obs = rgb  # (84 x 84 x 3) or (84 x 252 x 3) or (84 x 420 x 3)
        # debugging - to inspect images:
        # import matplotlib.pyplot as plt
        # import pdb; pdb.set_trace()
        # plt.imshow(next_obs)
        # plt.show()
        next_obs = np.transpose(next_obs, [2, 0, 1])  # 3 x 84 x 84/252/420
        assert next_obs.shape == self.observation_space.shape

        # Training-related note.
        # Training-related note.
        # Route-planning note.
        if self.count >= self._max_episode_steps:
            print("Episode success: I've reached the episode horizon ({}).".format(self._max_episode_steps))
            done = True
        # Training-related note.

        # Speed-related note.
        # Speed-related note.
        # if speed < 0.02 and self.count >= 100 and self.count % 100 == 0:  # a hack, instead of a counter
        #     print("Episode fail: speed too small ({}), think I'm stuck! (frame {})".format(speed, self.count))
        #     done = True
        # Speed-related note.

        # Speed-related note.
        if self.speed_low_count > 200:  # Speed-related note.
            done = True
            reward -= 500
            print("Speed debug information.")
        # Speed-related note.
        # Training-related note.

        info['crash_intensity'] = collision_intensities_during_last_time_step
        info['throttle'] = throttle
        info['steer'] = steer
        info['brake'] = brake
        info['distance'] = vel_s * dt

        # Implementation note.
        if done:
            # Implementation note.
            # info['r_speed_mean'] = self.speed_reward_accumulation / self.count_total
            info['center_mean'] = self.centering_factor_reward_accumulation_count / self.count_total
            info['angle_mean'] = self.angle_factor_reward_accumulation_count / self.count_total
            info["r_cprog"] = self._cprog_accumulation_count / self.count_total
            # info["reward_progress"] = self.r_progress / self.count_total
            info['distance_forward_total'] = float(self.distance_forward)
            info['distance_net_total'] = float(self.distance_net)
            info['speed_mean'] = self.speed_accumulation_count / self.count_total
            self.last_info = info
            # Implementation note.

            self._epis_e_y.clear()
            self._epis_center.clear()
            self._epis_angle.clear()


        # Implementation note.
        return next_obs, reward, done, info

    def finish(self):
        print('destroying actors.')
        for actor in self.actor_list:
            actor.destroy()
        print('\ndestroying %d vehicles' % len(self.vehicles_list))
        self.client.apply_batch([carla.command.DestroyActor(x) for x in self.vehicles_list])
        time.sleep(0.5)
        pygame.quit()
        print('done.')

    def render(self, mode='rgb_array', height=None, width=None, camera_id=0):
        assert mode == 'rgb_array', 'only support rgb_array mode, given %s' % mode
        height = height or self._height
        width = width or self._width
        bgra = np.array(self.image_front.raw_data).reshape(self.rl_image_size, self.rl_image_size, 4)  # BGRA format
        bgr = bgra[:, :, :3]  # BGR format (84 x 84 x 3)
        rgb = np.flip(bgr, axis=2)  # RGB format (84 x 84 x 3)

        rgb_array = rgb.astype(np.uint8)  # Implementation note.

        # Implementation note.
        image = Image.fromarray(rgb_array, 'RGB')

        # Implementation note.
        resized_image = image.resize((256, 256), Image.BILINEAR)

        # Implementation note.
        resized_array = np.array(resized_image)

        return resized_array


class LocalPlannerModified(LocalPlanner):

    def __del__(self):
        pass  # otherwise it deletes our vehicle object

    def run_step(self):
        return super().run_step(debug=False)  # otherwise by default shows waypoints, that interfere with our camera


class RoamingAgentModified(Agent):
    """
    RoamingAgent implements a basic agent that navigates scenes making random
    choices when facing an intersection.

    This agent respects traffic lights and other vehicles.
    """

    def __init__(self, vehicle, follow_traffic_lights=True):
        """

        :param vehicle: actor to apply to local planner logic onto
        """
        super(RoamingAgentModified, self).__init__(vehicle)
        self._proximity_threshold = 10.0  # meters
        self._state = AgentState.NAVIGATING
        self._follow_traffic_lights = follow_traffic_lights

        # for throttle 0.5, 0.75, 1.0
        args_lateral_dict = {
            'K_P': 1.0,
            'K_D': 0.005,
            'K_I': 0.0,
            'dt': 1.0 / 20.0}
        opt_dict = {'lateral_control_dict': args_lateral_dict}

        self._local_planner = LocalPlannerModified(self._vehicle, opt_dict)

    def run_step(self, debug=False):
        """
        Execute one step of navigation.
        :return: carla.VehicleControl
        """

        # is there an obstacle in front of us?
        hazard_detected = False

        # retrieve relevant elements for safe navigation, i.e.: traffic lights
        # and other vehicles
        actor_list = self._world.get_actors()
        vehicle_list = actor_list.filter("*vehicle*")
        lights_list = actor_list.filter("*traffic_light*")

        # check possible obstacles
        vehicle_state, vehicle = self._is_vehicle_hazard(vehicle_list)
        if vehicle_state:
            if debug:
                print('!!! VEHICLE BLOCKING AHEAD [{}])'.format(vehicle.id))

            self._state = AgentState.BLOCKED_BY_VEHICLE
            hazard_detected = True

        # check for the state of the traffic lights
        light_state, traffic_light = self._is_light_red(lights_list)
        if light_state and self._follow_traffic_lights:
            if debug:
                print('=== RED LIGHT AHEAD [{}])'.format(traffic_light.id))

            self._state = AgentState.BLOCKED_RED_LIGHT
            hazard_detected = True

        if hazard_detected:
            control = self.emergency_stop()
        else:
            self._state = AgentState.NAVIGATING
            # standard local planner behavior
            control = self._local_planner.run_step()

        return control


if __name__ == '__main__':
    env = CarlaEnv(
        render_display=1,  # 0, 1
        record_display_images=1,  # 0, 1
        record_rl_images=1,  # 0, 1
        changing_weather_speed=1.0,  # [0, +inf)
        display_text=0,  # 0, 1
        frame_skip=4,
        max_episode_steps=100000,
        rl_image_size=84
    )

    try:
        done = False
        while not done:
            # action = env.compute_steer_action()
            next_obs, reward, done, info = env.step(action = None)
        obs = env.reset()

    finally:
        env.finish()