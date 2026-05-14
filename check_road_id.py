#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, time, argparse
try:
    import carla
except ImportError:
    print("ERROR: carla API not found. Add CARLA egg/wheel to PYTHONPATH.", file=sys.stderr)
    sys.exit(1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--town", default=None, help="e.g., Town04; omit to keep current")
    ap.add_argument("--spacing", type=float, default=30.0)
    ap.add_argument("--life", type=float, default=120.0)
    args = ap.parse_args()

    client = carla.Client(args.host, args.port); client.set_timeout(10.0)
    world = client.load_world(args.town) if args.town else client.get_world()
    m = world.get_map()
    print(f"[INFO] World loaded: {m.name}")

    # Implementation note.
    waypoints = m.generate_waypoints(args.spacing)
    n = 0
    for wp in waypoints:
        loc = wp.transform.location + carla.Location(z=2.0)  # Implementation note.
        world.debug.draw_string(loc, f"{wp.road_id}/{wp.lane_id}",
                                color=carla.Color(255,0,0),
                                life_time=args.life, draw_shadow=False)
        n += 1

    # Implementation note.
    settings = world.get_settings()
    if settings.synchronous_mode:
        print("[INFO] World is in synchronous mode → ticking once to commit drawings.")
        world.tick()
    else:
        world.wait_for_tick()

    print(f"[INFO] Drawn {n} labels (every {args.spacing} m, lifetime {args.life} s).")
    print("Switch to the CARLA window and use WASD/QE to observe.")

if __name__ == "__main__":
    main()
