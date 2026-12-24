"""规则裁判：给一张画面和一个动作，用真实的游戏规则算出下一帧应该是什么。

用途：多步想象里，模型第 t 步的输入是它自己上一步的预测（可能已经和真实过程不一样了）。
"和真实过程比"只能告诉我们第几步开始偏离；"和规则比"能告诉我们：从模型自己的画面出发，
这一步是不是按规则走的。一步走错之后、后面每步都按规则走，只算违规一次。

从画面还原游戏状态：
  - 球、尾迹（球上一步的位置）、挡板、砖块都能直接读出来；
  - 方向：一般就是"尾迹 → 球"的方向。刚反弹过时（球和尾迹同一行，或贴墙同一列），
    单看画面分不清接下来往哪边飞；
  - strike：球斜着飞、并且嵌在砖里 = 刚穿过砖，strike 为真；刚反弹过时分不清。

带记忆的裁判：上一步如果符合规则，这一步的方向和 strike 就能从上一步推出来（规则算出下一帧时，
也同时算出了下一帧的方向和 strike），通常只剩一种可能。只有在"上一步本身违规"或者"没有上一步"时，
才只看这一帧去猜，把分不清的情况都算一遍：模型的预测符合其中任何一种，就算符合规则。

画面本身坏了（球、尾迹、挡板不是正好一个），或者球在最底行（真实游戏里这时已经漏接结束）时，
规则没法用，记为"无法判断"。

用法（检验裁判本身：真实数据里每一步都应该被判为符合规则）:
    python examples/wm_oracle.py data/breakout_val.npz data/breakout_train_v2_dedup.npz
"""

import argparse
from pathlib import Path

import numpy as np

from minatar.environments.breakout import Env

DIRS = {(-1, -1): 0, (1, -1): 1, (1, 1): 2, (-1, 1): 3}  # (横向, 纵向) -> ball_dir

_env = Env()


def candidates(frame):
    """只看这一帧，画面可能对应的所有 (ball_dir, strike)。画面坏了返回 None。"""
    counts = frame.sum(axis=(0, 1))
    if counts[0] != 1 or counts[1] != 1 or counts[2] != 1 or not frame[9, :, 0].any():
        return None
    by, bx = np.argwhere(frame[..., 1])[0]
    ty, tx = np.argwhere(frame[..., 2])[0]
    if by == 9:  # 球到了最底行 = 漏接，游戏已经结束，规则里没有"下一步"
        return None
    dx, dy = int(np.sign(bx - tx)), int(np.sign(by - ty))
    overlap = bool(frame[by, bx, 3])
    if dx != 0 and dy != 0:  # 正常斜飞（或者穿砖）：方向就是尾迹 -> 球
        return [(DIRS[(dx, dy)], overlap)]
    # 刚反弹过：分不清的分量把两种都算上。
    # 球和尾迹同一行时，横向也可能被翻转（球打在挡板边上，横纵方向会一起反过来）。
    hs = [-1, 1]
    if dx == 0 and dy != 0:  # 贴墙反弹：横向被翻转，朝离开墙的方向
        hs = [1] if bx == 0 else [-1] if bx == 9 else [-1, 1]
    vs = [dy] if dy != 0 else [-1, 1]
    strikes = [overlap] if dy != 0 else [False, True]
    return [(DIRS[(h, v)], s) for h in hs for v in vs for s in strikes]


def read_frame(frame):
    """从画面读出球、尾迹、挡板、砖块。"""
    by, bx = np.argwhere(frame[..., 1])[0]
    ty, tx = np.argwhere(frame[..., 2])[0]
    return int(by), int(bx), int(ty), int(tx), int(np.argmax(frame[9, :, 0])), frame[..., 3].astype(float)


def outcomes(frame, action, hidden=None):
    """按规则，这张画面按下 action 之后所有可能的结果。

    hidden：这张画面可能的 (ball_dir, strike) 集合；None 表示只看这一帧去猜（candidates）。
    返回 {(下一帧字节, 奖励, 结束): {下一帧的 (ball_dir, strike)}}；画面坏了返回 None。
    """
    if hidden is None:
        hidden = candidates(frame)
        if hidden is None:
            return None
    by, bx, ty, tx, pos, bricks = read_frame(frame)
    results = {}
    g = _env
    for d, s in hidden:
        g.ball_y, g.ball_x, g.last_y, g.last_x = by, bx, ty, tx
        g.ball_dir, g.strike, g.pos, g.terminal = d, s, pos, False
        g.brick_map = bricks.copy()
        r, done = g.act(int(action))
        key = (g.state().tobytes(), int(r), bool(done))
        results.setdefault(key, set()).add((g.ball_dir, g.strike))
    return results


def judge(frame, action, pred_frame, pred_reward, pred_done, hidden=None):
    """判断一步预测是否符合规则，并推出下一帧可能的隐藏状态。

    返回 (结论, 下一帧的 hidden)。结论：'ok' 符合规则 / 'bad' 违反规则 / 'unknown' 输入画面坏了。
    符合规则时，下一帧的方向和 strike 由规则推出来；违反规则时，下一帧是"凭空出现"的，
    只能退回到只看那一帧去猜（返回 None）。
    """
    if candidates(frame) is None:
        return "unknown", None
    outs = outcomes(frame, action, hidden)
    key = (np.ascontiguousarray(pred_frame, dtype=bool).tobytes(), int(pred_reward), bool(pred_done))
    if key in outs:
        return "ok", outs[key]
    return "bad", None


PARTS = ["球数不对", "球放错格", "尾迹", "挡板", "砖块", "奖励", "结束"]


def wrong_parts(frame, action, pred_frame, pred_reward, pred_done, hidden=None):
    """违规的那一步错在哪些部分（可以同时错好几个）：和规则给出的结果逐个部分比。

    规则给出不止一种可能时，取和预测最接近（错的部分最少）的那一种。
    返回和 PARTS 等长的 True/False 列表。输入画面坏了返回 None。
    """
    if candidates(frame) is None:
        return None
    pred_frame = np.asarray(pred_frame, dtype=bool)
    n_ball = pred_frame[..., 1].sum()
    best = None
    for f_bytes, r, done in outcomes(frame, action, hidden):
        f = np.frombuffer(f_bytes, dtype=bool).reshape(10, 10, 4)
        ball_diff = not np.array_equal(f[..., 1], pred_frame[..., 1])
        wrong = [ball_diff and n_ball != 1, ball_diff and n_ball == 1,
                 not np.array_equal(f[..., 2], pred_frame[..., 2]),
                 not np.array_equal(f[..., 0], pred_frame[..., 0]),
                 not np.array_equal(f[..., 3], pred_frame[..., 3]),
                 r != int(pred_reward), done != bool(pred_done)]
        if best is None or sum(wrong) < sum(best):
            best = wrong
    return best


def hidden_of(game):
    """真实游戏当前的隐藏状态，作为裁判的起点。"""
    return {(game.ball_dir, game.strike)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.paths:
        d = np.load(path)
        obs, act, nxt, rew, done, ep = d["obs"], d["action"], d["next_obs"], d["reward"], d["done"], d["episode"]
        counts = {"ok": 0, "bad": 0, "unknown": 0}
        loose_multi = tracked_multi = 0
        hidden = None
        for i, frame in enumerate(obs):
            # 新的一局，或者和上一步接不上（去重后的数据不连续）：没有记忆
            if i > 0 and (ep[i] != ep[i - 1] or not np.array_equal(frame, nxt[i - 1])):
                hidden = None
            loose = outcomes(frame, act[i])
            tracked = loose if hidden is None else outcomes(frame, act[i], hidden)
            loose_multi += len(loose) > 1
            tracked_multi += len(tracked) > 1
            verdict, hidden = judge(frame, act[i], nxt[i], rew[i], done[i], hidden)
            counts[verdict] += 1
        n = len(obs)
        print(f"{path}: {n} 步；真实下一帧被判为 符合规则 {counts['ok']}，违反 {counts['bad']}，"
              f"无法判断 {counts['unknown']}")
        print(f"  规则给出不止一种可能：只看一帧 {loose_multi} 步（{loose_multi / n:.1%}），"
              f"带记忆 {tracked_multi} 步（{tracked_multi / n:.1%}）")


if __name__ == "__main__":
    main()
