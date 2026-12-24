"""Collect Breakout transitions and reproduce the three-action catch example.

    python examples/breakout_wm.py collect --seed 0 --output data/breakout_train.npz
    python examples/breakout_wm.py collect --seed 1 --mix 0.05:50,0.2:60,0.5:60,1.0:30 \\
        --output data/breakout_val.npz
"""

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


# Event labels, used only for evaluation; the world model never sees them.
EVENTS = ["straight", "wall", "brick", "catch", "miss"]
EVENT_NAMES = {"straight": "直飞", "wall": "撞墙", "brick": "打砖", "catch": "接球", "miss": "漏接"}
TRAIN_MIX = "0.05:250,0.2:300,0.5:300,1.0:150"


def ball_falling_low(game):
    """The ball is on the second-to-last row and moving down: the next step decides catch or miss."""
    return game.ball_y == 8 and game.ball_dir in (2, 3)


def landing_x(env):
    """Where the ball will be when it reaches the second-to-last row moving down.

    The paddle cannot change the ball's path before that moment, so we fast-forward a copy of
    the game with 'stay' actions. The real game does not move.
    """
    sim = copy.deepcopy(env)
    while not ball_falling_low(sim.env):
        sim.act(0)
    return sim.env.ball_x


def label_event(game_before, game_after, reward, done):
    if done:
        return "miss"
    if reward > 0:
        return "brick"
    if ball_falling_low(game_before):
        return "catch"
    if game_after.ball_dir != game_before.ball_dir:
        return "wall"
    return "straight"


def parse_mix(text):
    """'0.05:250,0.2:300' -> [(0.05, 250), (0.2, 300)]: random-action rate and episode count."""
    mix = []
    for part in text.split(","):
        epsilon, count = part.split(":")
        mix.append((float(epsilon), int(count)))
    return mix


def collect(mix, seed, max_steps, output):
    env = Environment("breakout", sticky_action_prob=0.0)
    env.seed(seed)
    rng = np.random.default_rng(seed)
    keys = ("prev_obs", "obs", "action", "reward", "done", "truncated", "next_obs",
            "episode", "epsilon", "event", "refill")
    columns = {k: [] for k in keys}
    episode = 0
    for epsilon, count in mix:
        for _ in range(count):
            env.reset()
            prev = None  # 上一帧（两帧输入用）；每局第一步没有更早的画面，用当前画面本身
            for t in range(max_steps):
                obs = env.state()
                game = env.env
                if rng.random() < epsilon:
                    action = int(rng.choice(env.minimal_action_set()))
                else:  # head for where the ball will land
                    target = landing_x(env)
                    action = 1 if target < game.pos else 3 if target > game.pos else 0
                before = copy.copy(game)  # shallow copy is enough for ball position and direction
                bricks_before = np.count_nonzero(game.brick_map)
                reward, done = env.act(action)
                row = {
                    "prev_obs": obs if prev is None else prev,
                    "obs": obs, "action": action, "reward": reward, "done": bool(done),
                    # cut off by us, not by the game: the world model should not learn this
                    "truncated": (not done) and t == max_steps - 1,
                    "next_obs": env.state(), "episode": episode, "epsilon": epsilon,
                    "event": EVENTS.index(label_event(before, game, reward, done)),
                    "refill": np.count_nonzero(game.brick_map) > bricks_before,
                }
                for k in keys:
                    columns[k].append(row[k])
                prev = obs
                if done:
                    break
            episode += 1
    data = {k: np.array(v) for k, v in columns.items()}
    data["event"] = data["event"].astype(np.int8)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez_compressed(f, **data)
    summarize(data, output)


def summarize(data, output):
    lengths = np.bincount(data["episode"])
    print(f"{len(lengths)} 局，{len(data['action'])} 步 -> {output}")
    print(f"  平均每局 {lengths.mean():.0f} 步；漏接结束 {data['done'].sum()} 局，"
          f"截断 {data['truncated'].sum()} 局；补砖 {data['refill'].sum()} 次")
    counts = np.bincount(data["event"], minlength=len(EVENTS))
    print("  事件：" + "，".join(f"{EVENT_NAMES[e]} {c}" for e, c in zip(EVENTS, counts)))
    print("  按随机率：")
    for epsilon in np.unique(data["epsilon"]):
        rows = data["epsilon"] == epsilon
        eps_lengths = np.bincount(data["episode"][rows])
        eps_lengths = eps_lengths[eps_lengths > 0]
        print(f"    {epsilon:>4.0%}: {len(eps_lengths)} 局，{rows.sum()} 步，"
              f"平均每局 {eps_lengths.mean():.0f} 步，补砖 {data['refill'][rows].sum()} 次")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    collect_args = sub.add_parser("collect")
    collect_args.add_argument("--mix", default=TRAIN_MIX,
                              help="random-action rate:episodes, comma separated "
                                   f"(default {TRAIN_MIX})")
    collect_args.add_argument("--seed", type=int, default=0)
    collect_args.add_argument("--max-steps", type=int, default=500)
    collect_args.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "check":
        check_catch()
        return
    try:
        mix = parse_mix(args.mix)
    except ValueError:
        parser.error(f"cannot read --mix {args.mix!r}; expected e.g. {TRAIN_MIX}")
    if any(not 0 <= e <= 1 or n < 1 for e, n in mix) or args.max_steps < 1:
        parser.error("random-action rates must be in [0, 1]; counts and --max-steps positive")
    if args.output.exists():
        parser.error(f"{args.output} already exists; delete it or choose another --output")
    collect(mix, args.seed, args.max_steps, args.output)


if __name__ == "__main__":
    main()
