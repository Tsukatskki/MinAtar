"""Collect Breakout transitions and reproduce the three-action catch example."""

import argparse
import copy
from pathlib import Path

import numpy as np
from minatar import Environment


def position(obs, channel):
    y, x = np.nonzero(obs[:, :, channel])
    return int(x.item()), int(y.item())


def check_catch():
    env = Environment("breakout", sticky_action_prob=0.0)
    env.seed(0)
    env.reset()
    while position(env.state(), 1) != (0, 3):
        env.reset()

    # Move the paddle from x=4 to x=5 while the ball descends.
    for action in (3, 0, 0, 0, 0):
        env.act(action)
    assert position(env.state(), 1) == (5, 8)
    assert position(env.state(), 0) == (5, 9)

    for action, label, expected in (
        (1, "left", [(6, 9, True)]),
        (0, "stay", [(6, 8, False), (7, 7, False)]),
        (3, "right", [(6, 8, False), (5, 7, False)]),
    ):
        branch = copy.deepcopy(env)
        observed = []
        for move in (action, 0):
            _, done = branch.act(move)
            observed.append((*position(branch.state(), 1), bool(done)))
            if done:
                break
        if observed != expected:
            raise AssertionError(f"{label}: {observed} != {expected}")
        print(f"{label}: {observed}")


def collect(episodes, seed, output):
    env = Environment("breakout", sticky_action_prob=0.0)
    env.seed(seed)
    rng = np.random.default_rng(seed)
    columns = {k: [] for k in ("obs", "action", "reward", "done", "next_obs", "episode")}
    for episode in range(episodes):
        env.reset()
        done = False
        while not done:
            obs = env.state()
            if episode % 2 and rng.random() < 0.8:
                ball_x, _ = position(obs, 1)
                paddle_x, _ = position(obs, 0)
                action = 1 if ball_x < paddle_x else 3 if ball_x > paddle_x else 0
            else:
                action = int(rng.choice(env.minimal_action_set()))
            reward, done = env.act(action)
            row = (obs, action, reward, bool(done), env.state(), episode)
            for values, value in zip(columns.values(), row):
                values.append(value)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez_compressed(f, **columns)
    print(f"{episodes} episodes, {len(columns['action'])} transitions -> {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    collect_args = sub.add_parser("collect")
    collect_args.add_argument("--episodes", type=int, default=100)
    collect_args.add_argument("--seed", type=int, default=42)
    collect_args.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "check":
        check_catch()
    elif args.episodes < 1:
        parser.error("--episodes must be positive")
    else:
        collect(args.episodes, args.seed, args.output)


if __name__ == "__main__":
    main()
