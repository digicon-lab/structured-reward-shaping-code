#   -*- coding: utf-8 -*-

import math
import carla
import networkx as nx
import numpy as np
from enum import Enum


class RoadOption(Enum):
    """
    RoadOption represents the possible topological configurations when moving from a segment of lane to others.
    """
    VOID = -1
    LEFT = 1
    RIGHT = 2
    STRAIGHT = 3
    LANE_FOLLOW = 4
    CHANGE_LANE_LEFT = 5
    CHANGE_LANE_RIGHT = 6


class global_path_planner(object):
    def __init__(self, world_map, sampling_resolution):
        self._map = world_map  # type: carla.Map
        self._sampling_resolution = sampling_resolution
        self._topology = None
        self._graph = nx.DiGraph()  # type: nx.DiGraph
        self._id_map = None
        self._road_to_edge = None

        # initiate the planner
        self._build_topology()
        self._build_graph()

    def get_topology_and_graph_info(self):
        return self._topology, self._graph, self._id_map, self._road_to_edge

    def _build_topology(self):
        """
        the output of carla.Map.get_topology() could look like this: [(w0, w1), (w0, w2), (w1, w3), (w2, w3), (w0, w4)].
        Implementation note.
        Implementation note.
        {
        entry (carla.Waypoint): waypoint of entry point of road segment，
        exit (carla.Waypoint): waypoint of exit point of road segment，
        path (list of carla.Waypoint):  list of waypoints between entry to exit, separated by the resolution
        }
        :return None
        """
        self._topology = []
        for seg in self._map.get_topology():
            w1 = seg[0]  # type: carla.Waypoint
            w2 = seg[1]  # type: carla.Waypoint
            new_seg = dict()
            new_seg["entry"] = w1
            new_seg["exit"] = w2
            new_seg["path"] = []
            # Route-planning note.
            w1_loc = w1.transform.location  # type: carla.Location
            if w1_loc.distance(w2.transform.location) > self._sampling_resolution:
                # Implementation note.
                new_waypoint = w1.next(self._sampling_resolution)[0]  # Implementation note.
                while new_waypoint.transform.location.distance(w2.transform.location) > self._sampling_resolution:
                    # Implementation note.
                    new_seg["path"].append(new_waypoint)
                    new_waypoint = new_waypoint.next(self._sampling_resolution)[0]
            else:  # Implementation note.
                # new_seg["path"].append(w1.next(self._sampling_resolution)[0])
                pass
            self._topology.append(new_seg)

    def _build_graph(self):
        """"
        Implementation note.
        Implementation note.
            Node properties:
                Implementation note.
            Edge properties:
                Implementation note.
                Implementation note.
                Implementation note.
                Implementation note.
        self._id_map  # Implementation note.
        self._road_to_edge  # Implementation note.
        """
        # self._graph = nx.DiGraph()  # it is initializes in the
        self._id_map = dict()  # Implementation note.
        self._road_to_edge = dict()  # Implementation note.

        for seg in self._topology:
            entry_waypoint = seg["entry"]  # type: carla.Waypoint
            exit_waypoint = seg["exit"]  # type: carla.Waypoint
            path = seg["path"]  # Implementation note.
            intersection = entry_waypoint.is_intersection
            road_id, section_id, lane_id = entry_waypoint.road_id, entry_waypoint.section_id, entry_waypoint.lane_id
            entry_xyz = entry_waypoint.transform.location
            entry_xyz = (np.round(entry_xyz.x, 2), np.round(entry_xyz.y, 2), np.round(entry_xyz.z, 2))  # Implementation note.
            exit_xyz = exit_waypoint.transform.location
            exit_xyz = (np.round(exit_xyz.x, 2), np.round(exit_xyz.y, 2), np.round(exit_xyz.z, 2))
            for xyz in entry_xyz, exit_xyz:
                if xyz not in self._id_map:
                    New_ID = len(self._id_map)
                    self._id_map[xyz] = New_ID
                    # Implementation note.
                    self._graph.add_node(New_ID, vertex=xyz)

            n1 = self._id_map[entry_xyz]
            n2 = self._id_map[exit_xyz]

            if road_id not in self._road_to_edge:
                self._road_to_edge[road_id] = dict()
            if section_id not in self._road_to_edge[road_id]:
                self._road_to_edge[road_id][section_id] = dict()
            # Vehicle-control note.
            # Vehicle-control note.
            self._road_to_edge[road_id][section_id][lane_id] = (n1, n2)

            entry_forward_vector = entry_waypoint.transform.rotation.get_forward_vector()  # Implementation note.
            exit_forward_vector = exit_waypoint.transform.rotation.get_forward_vector()  # Route-planning note.

            # Implementation note.
            self._graph.add_edge(u_of_edge=n1, v_of_edge=n2,
                                 length=len(path) + 1, path=path,
                                 entry_waypoint=entry_waypoint, exit_waypoint=exit_waypoint,
                                 entry_vector=entry_forward_vector, exit_vector=exit_forward_vector,
                                 net_vector=self.Vector_fun(entry_waypoint.transform.location,
                                                                      exit_waypoint.transform.location),
                                 intersection=intersection, type=RoadOption.LANE_FOLLOW)

    def Vector_fun(self, loc_1: carla.Location, loc_2: carla.Location):
        """
        Implementation note.
        Implementation note.
        Implementation note.
        Implementation note.
        """

        delt_x = loc_2.x - loc_1.x
        delt_y = loc_2.y - loc_1.y
        delt_z = loc_2.z - loc_1.z
        norm = np.linalg.norm([delt_x, delt_y, delt_z]) + np.finfo(float).eps  # Implementation note.
        return np.round([delt_x / norm, delt_y / norm, delt_z / norm], 4)  # Implementation note.

    def _find_location_edge(self, loc: carla.Location):
        """
        Implementation note.
        Implementation note.
        Implementation note.
        """
        nearest_wp = self._map.get_waypoint(loc)  # type: carla.Waypoint
        # Route-planning note.
        # Implementation note.
        edge = None
        try:
            # Implementation note.
            edge = self._road_to_edge[nearest_wp.road_id][nearest_wp.section_id][nearest_wp.lane_id]
        except KeyError:
            pass
        return edge

    def _route_search(self, origin, destination):
        """
        Implementation note.
        Implementation note.
        :param destination:
        Implementation note.
        """
        start_edge = self._find_location_edge(origin)  # Implementation note.
        end_edge = self._find_location_edge(destination)  # Implementation note.
        route = self._A_star(start_edge[0], end_edge[0])
        if route is None:  # Implementation note.
            raise nx.NetworkXNoPath(f"Node {start_edge[0]} not reachable from {end_edge[0]}")
        route.append(end_edge[1])  # Route-planning note.
        return route

    def _A_star(self, n_begin, n_end):
        """
        Implementation note.
        Implementation note.
        Implementation note.
        Implementation note.
        """
        route = []
        open_set = dict()  # Route-planning note.
        closed_set = dict()
        open_set[n_begin] = (0, -1)  # Route-planning note.

        def cal_heuristic(n):
            x = self._graph.nodes[n]['vertex'][0] - self._graph.nodes[n_end]['vertex'][0]
            y = self._graph.nodes[n]['vertex'][1] - self._graph.nodes[n_end]['vertex'][1]
            z = self._graph.nodes[n]['vertex'][2] - self._graph.nodes[n_end]['vertex'][2]

            return math.sqrt(x * x + y * y + z * z)

        while 1:
            if len(open_set) == 0:  # Implementation note.
                return None
            # find the node with minimum distance between n_begin in open_set
            c_node = min(open_set, key=lambda n: open_set[n][0] + cal_heuristic(n))
            # print(c_node)
            if c_node == n_end:
                closed_set[c_node] = open_set[c_node]
                del open_set[c_node]  # Implementation note.
                break
            for suc in self._graph.successors(c_node):  # Implementation note.
                new_cost = self._graph.get_edge_data(c_node, suc)["length"]
                if suc in closed_set:  # Implementation note.
                    continue
                elif suc in open_set:  # Route-planning note.
                    if open_set[c_node][0] + new_cost < open_set[suc][0]:
                        open_set[suc] = (open_set[c_node][0] + new_cost, c_node)
                else:  # Implementation note.
                    open_set[suc] = (open_set[c_node][0] + new_cost, c_node)
            closed_set[c_node] = open_set[c_node]
            del open_set[c_node]  # Implementation note.
        route.append(n_end)
        while 1:
            if closed_set[route[-1]][1] != -1:
                route.append(closed_set[route[-1]][1])  # Route-planning note.
            else:
                break
        return list(reversed(route))

    @staticmethod
    def _closest_index(current_waypoint, waypoint_list):
        """
        Implementation note.
        :param current_waypoint:
        :param waypoint_list:
        Implementation note.
        """
        min_distance = float('inf')  # Implementation note.
        closest_index = -1
        for i, waypoint in enumerate(waypoint_list):
            distance = waypoint.transform.location.distance(
                current_waypoint.transform.location)
            if distance < min_distance:
                min_distance = distance
                closest_index = i

        return closest_index

    def search_path_way(self, origin, destination):
        """
        Implementation note.
        Implementation note.
        Implementation note.
        Implementation note.
        Implementation note.
        """
        route = self._route_search(origin, destination)  # Implementation note.
        origin_wp = self._map.get_waypoint(origin)  # type: carla.Waypoint
        destination_wp = self._map.get_waypoint(destination)  # type: carla.Waypoint
        path_way = []

        # Route-planning note.
        edge = self._graph.get_edge_data(route[0], route[1])
        path = [edge["entry_waypoint"]] + edge["path"] + [edge["exit_waypoint"]]
        clos_index = self._closest_index(origin_wp, path)
        for wp in path[clos_index:]:
            path_way.append(wp)

        # Route-planning note.
        if len(route) > 3:
            for index in range(1, len(route) - 2):
                edge = self._graph.get_edge_data(route[index], route[index + 1])
                path = edge["path"] + [edge["exit_waypoint"]]  # Implementation note.
                for wp in path:
                    path_way.append(wp)

        # Route-planning note.
        edge = self._graph.get_edge_data(route[-2], route[-1])
        # print(edge)
        path = edge["path"] + [edge["exit_waypoint"]]
        clos_index = self._closest_index(destination_wp, path)
        if clos_index != 0:  # Implementation note.
            for wp in path[:clos_index + 1]:
                path_way.append(wp)
        else:  # Implementation note.
            pass
        return path_way
