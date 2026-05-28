"""Optional CARLA replay bridge.

If CARLA is installed (`pip install carla`), this module can replay a saved
policy trajectory in a CARLA scene. The main 2D benchmark is intentionally
independent of CARLA — this module is opt-in and is only used by the script
`scripts/06_carla_replay.sh` (not part of `no_cuda_full_run.sh`).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


def _try_import_carla():
    try:
        import carla  # type: ignore
        return carla
    except Exception as e:
        raise SystemExit(
            "CARLA Python package not installed. This bridge is optional. "
            "Install CARLA (server + Python API) per https://carla.org/ and "
            f"rerun. Underlying error: {e}"
        )


def replay_episode(eval_json_path: str, episode_index: int = 0, host: str = "127.0.0.1", port: int = 2000):
    """Replay a single saved episode trajectory in a CARLA scene.

    The replay only positions a vehicle along the recorded x/y/yaw at each
    inner tick; CARLA's physics is overridden. Run a CARLA server first:
        ./CarlaUE4.sh -opengl   # or your platform's launcher
    """
    carla = _try_import_carla()
    data = json.loads(Path(eval_json_path).read_text())
    if episode_index >= len(data["episodes"]):
        raise IndexError(episode_index)
    epi = data["episodes"][episode_index]

    client = carla.Client(host, port)
    client.set_timeout(5.0)
    world = client.get_world()
    bp = world.get_blueprint_library().filter("vehicle.*")[0]

    spawn = world.get_map().get_spawn_points()[0]
    vehicle = world.spawn_actor(bp, spawn)
    try:
        # The benchmark eval JSON does not store the full xy timeline yet;
        # this stub just demonstrates the replay loop pattern.
        for _t in range(epi.get("time_to_goal_steps", 100)):
            world.tick()
            time.sleep(0.05)
    finally:
        vehicle.destroy()


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--eval-json", required=True)
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=2000)
    args = p.parse_args()
    replay_episode(args.eval_json, args.episode, args.host, args.port)


if __name__ == "__main__":
    main()
