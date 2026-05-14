import carla
import random
import numpy as np


def Ghost_probe_two_static_vehicle(blueprint_library, world):
    #
    spawn_point = carla.Transform(carla.Location(x=-89.393974, y=6.247448, z=0.100000),
                                  carla.Rotation(pitch=0.000000, yaw=-0.139465, roll=0.000000))
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.audi.tt'))
    other_vehicle_1 = world.try_spawn_actor(bp_vehicle, spawn_point)

    spawn_point = carla.Transform(carla.Location(x=-80.983971, y=6.285394, z=0.100000),
                                  carla.Rotation(pitch=0.000000, yaw=-0.139465, roll=0.000000))
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.carlamotors.carlacola'))
    other_vehicle_2 = world.try_spawn_actor(bp_vehicle, spawn_point)

    spawn_point = carla.Transform(carla.Location(x=-72.393974, y=6.247448, z=0.100000),
                                  carla.Rotation(pitch=0.000000, yaw=-0.139465, roll=0.000000))
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.carlamotors.carlacola'))
    other_vehicle_3 = world.try_spawn_actor(bp_vehicle, spawn_point)
    

    return other_vehicle_1, other_vehicle_2, other_vehicle_3


def Ghost_probe_walk(blueprint_library, world):
    pedestrain_blueprints = world.get_blueprint_library().filter("walker.pedestrian.0001")
    pedestrain = world.try_spawn_actor(random.choice(pedestrain_blueprints),
                                       carla.Transform(carla.Location(x=-76.393974, y=7.885394, z=0.2),
                                                       carla.Rotation(yaw=-96.712929)))

    return pedestrain


def set_randome_vehicles(blueprint_library, world, transform):
    bp_vehicle = random.choice(blueprint_library.filter('vehicle.*'))
    other_vehicle = world.try_spawn_actor(bp_vehicle, transform)

    return other_vehicle

