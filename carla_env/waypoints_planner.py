import carla
from carla_env.global_path_plan import global_path_planner
import numpy as np


class WaypointsPlanner():
    def __init__(self, world, ego_vehicle, stat_pose, goal_location):
        self.world = world
        self.ego_vehicle = ego_vehicle
        self.map = self.world.get_map()
        self.debug = self.world.debug

        self.global_route_plan = global_path_planner(world_map=self.map, sampling_resolution=50)  # Implementation note.
        self.stat_pose = stat_pose
        self.goal_location = goal_location

        self.route_waypoints = self.global_route_plan.search_path_way(
            origin=self.ego_vehicle.get_location(),
            destination=self.goal_location)

        # Training-related note.
        # for waypoint in self.route_waypoints:
        #     self.debug.draw_point(waypoint.transform.location + carla.Location(0, 0, 2),
        #                           size=0.05, color=carla.Color(0, 255, 0), life_time=0)

        self.current_waypoint_index = 0
        self.center_lane_deviation = 0
        self.distance_from_center = 0
        self.max_distance_from_center = 3

    def reset(self):
        self.current_waypoint_index = 0
        self.center_lane_deviation = 0
        self.distance_from_center = 0

    def get_angle_diff(self, count, scenarios):
        # Location of the car
        vehicle_location = self.ego_vehicle.get_location()
        vehicle_xy = np.array([vehicle_location.x, vehicle_location.y])
        vehicle_velocity = self.ego_vehicle.get_velocity()  # Vecor3D
        vehicle_velocity_xy = np.array([vehicle_velocity.x, vehicle_velocity.y])
        speed = np.linalg.norm(vehicle_velocity_xy)

        # Keep track of closest waypoint on the route
        waypoint_index = self.current_waypoint_index
        for _ in range(len(self.route_waypoints)):
            # Check if we passed the next waypoint along the route
            next_waypoint_index = waypoint_index + 1
            wp = self.route_waypoints[next_waypoint_index % len(self.route_waypoints)]
            dot = np.dot(self.vector(wp.transform.get_forward_vector())[:2],
                         self.vector(vehicle_location - wp.transform.location)[:2])
            if dot > 0.0:
                waypoint_index += 1
                # self.debug.draw_point(self.route_waypoints[waypoint_index].transform.location + carla.Location(0, 0, 2),
                #                       size=0.05, color=carla.Color(255, 0, 0), life_time=5)
            else:
                break

        self.current_waypoint_index = waypoint_index
        if self.current_waypoint_index == len(self.route_waypoints) - 1:
            print("Episode done: no more waypoints left. (frame %d)" % count)
            done, vel_s = True, 0.
            centering_factor, angle_factor = 0, 0
        else:

        # Vehicle-control note.
            # Calculate deviation from center of the lane
            self.current_waypoint = self.route_waypoints[self.current_waypoint_index % len(self.route_waypoints)]
            self.next_waypoint = self.route_waypoints[(self.current_waypoint_index + 1) % len(self.route_waypoints)]
            self.distance_from_center, cross_track_error= self.distance_to_line(self.vector(self.current_waypoint.transform.location),
                                                              self.vector(self.next_waypoint.transform.location),
                                                              self.vector(vehicle_location))
            self.center_lane_deviation += self.distance_from_center  # Implementation note.
        # Vehicle-control note.

        # Vehicle-control note.
            # Get angle difference between closest waypoint and vehicle forward vector
            fwd = self.vector(self.ego_vehicle.get_velocity())
            wp_fwd = self.vector(self.current_waypoint.transform.rotation.get_forward_vector())
            self.angle = self.angle_diff(fwd, wp_fwd)
        # Vehicle-control note.

            # Speed-related note.
            # Route-planning note.
            goal_waypoint = self.current_waypoint.next(5.)[0]
            # Route-planning note.
            next_goal_waypoint = goal_waypoint.next(0.1)  # waypoints are ever 0.02 meters
            if len(next_goal_waypoint) != 1:
                print('warning: {} waypoints (not 1)'.format(len(next_goal_waypoint)))
            if len(next_goal_waypoint) == 0:
                print("Episode done: no more waypoints left. (frame %d)" % count)
                done, vel_s = True, 0.
                centering_factor, angle_factor = 0, 0
            else:
                goal_location = goal_waypoint.transform.location
                local_goal_xy = np.array([goal_location.x, goal_location.y])
                location_ahead = next_goal_waypoint[0].transform.location
                highway_vector = np.array([location_ahead.x, location_ahead.y]) - local_goal_xy
                highway_unit_vector = np.array(highway_vector) / np.linalg.norm(highway_vector)
                vel_s = np.dot(vehicle_velocity_xy, highway_unit_vector)

            # local_goal_xy = np.array([goal_location.x, goal_location.y])
            # location_ahead = self.next_waypoint.transform.location
            # highway_vector = local_goal_xy - np.array([location_ahead.x, location_ahead.y])
            # highway_unit_vector = np.array(highway_vector) / np.linalg.norm(highway_vector)
            # vel_s = np.dot(vehicle_velocity_xy, highway_unit_vector)

            #
            # Interpolated from 1 when centered to 0 when 3 m from center
            # centering_factor = max(1.0 - self.distance_from_center / self.max_distance_from_center, 0.0)
            beta = 3
            centering_factor = np.exp(-abs(self.distance_from_center) / beta)
            # Interpolated from 1 when aligned with the road to 0 when +/- 40 degress of road
            angle_factor = max(1.0 - abs(self.angle / np.deg2rad(30)), 0.0)

            done = False

        # not algorithm's fault, but the simulator sometimes throws the car in the air wierdly
        if vehicle_velocity.z > 1. and count < 20:
            print("Episode done: vertical velocity too high ({}), usually a simulator glitch (frame {})".format(
                vehicle_velocity.z, count))
            done = True
        if vehicle_location.z > 0.5 and count < 20:
            print("Episode done: vertical velocity too high ({}), usually a simulator glitch (frame {})".format(
                vehicle_location.z, count))
            done = True
        # Implementation note.
        if scenarios != "highway_random" and self.distance_from_center > self.max_distance_from_center:
            print("Episode fail: there's too much deviation ({}), usually a simulator glitch (frame {})".format(
                self.distance_from_center, count))
            done = True

        return vel_s, speed, done, centering_factor, angle_factor, cross_track_error

    def angle_diff(self, v0, v1):
        angle = np.arctan2(v1[1], v1[0]) - np.arctan2(v0[1], v0[0])
        if angle > np.pi:
            angle -= 2 * np.pi
        elif angle <= -np.pi:
            angle += 2 * np.pi
        return angle

    def distance_to_line(self, A, B, p):
        num = np.linalg.norm(np.cross(B - A, A - p))
        denom = np.linalg.norm(B - A)
        # Route-planning note.
        AB = B - A  # Route-planning note.
        AP = p - A  # Vehicle-control note.
        cross = AB[0] * AP[1] - AB[1] * AP[0]  # Implementation note.

        if np.isclose(denom, 0):
            return np.linalg.norm(p - A),0.0
        cross = cross / denom
        return (num / denom), cross

    def vector(self, v):
        if isinstance(v, carla.Location) or isinstance(v, carla.Vector3D):
            return np.array([v.x, v.y, v.z])
        elif isinstance(v, carla.Rotation):
            return np.array([v.pitch, v.yaw, v.roll])
