import carla

client = carla.Client('localhost', 2000)
world = client.load_world('Town04')
client.set_timeout(10.0) # seconds
world = client.get_world()
m = world.get_map()
transform = carla.Transform()
spectator = world.get_spectator()
bv_transform = carla.Transform(transform.location + carla.Location(z=250, x=0), carla.Rotation(yaw=0, pitch=-90))
spectator.set_transform(bv_transform)

spawn_points = m.get_spawn_points()


print(world.get_map().get_spawn_points()[359])
print(world.get_map().get_spawn_points()[218])

for i, spawn_point in enumerate(spawn_points):
    world.debug.draw_string(spawn_point.location, str(i), life_time=1000)
    world.debug.draw_arrow(spawn_point.location, spawn_point.location + spawn_point.get_forward_vector(), life_time=1000)

while True:
    world.wait_for_tick()

