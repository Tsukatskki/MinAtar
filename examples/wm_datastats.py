"""盘点训练数据：各种罕见局面在数据里到底出现了多少次。

只统计，不训练。为下一步"补罕见样本"做准备：先知道缺什么、缺多少。

用法:
    python examples/wm_datastats.py
    python examples/wm_datastats.py data/breakout_train.npz data/breakout_val.npz
    python examples/wm_datastats.py --compare data/breakout_train.npz data/breakout_train_v2.npz
"""

import argparse
from pathlib import Path

import numpy as np

from wm_explore import EVENTS, load, partial_direction


def cells(frames, channel):
    """每帧里某个通道（球=1，尾迹=2）所在格子的 (行, 列)。"""
    flat = frames[:, :, :, channel].reshape(len(frames), -1).argmax(axis=1)
    return flat // 10, flat % 10


def previous_index(episode):
    """同一局里上一步的下标，开局第一步为 -1。数据是按局、按时间顺序存的。"""
    prev = np.arange(len(episode)) - 1
    prev[0] = -1
    prev[1:][episode[1:] != episode[:-1]] = -1
    return prev


def situations(d):
    """各种情况的判定，返回 [(名字, 每条样本是否属于, 说明)]。一条样本可以同时属于好几种情况。

    只看样本本身（画面、动作、下一帧），不依赖前后步，所以去重后的数据也能用。
    """
    obs, nxt = d["obs"], d["next_obs"]
    ball_y, ball_x = cells(obs, 1)
    trail_y, _ = cells(obs, 2)
    _, next_x = cells(nxt, 1)
    paddle_x = obs[:, 9, :, 0].argmax(axis=1)
    bricks = obs[:, :, :, 3]
    brick_count = bricks.sum(axis=(1, 2))
    moving_down = ball_y > trail_y
    # 球砖重叠不一定是穿砖：斜着撞砖后球回到原来那一行，落点上可能正好也有砖，那一步是得分的；
    # 穿砖（strike 起作用）那一步不得分。
    hit = d["reward"] > 0
    overlap_next = (nxt[..., 1] & nxt[..., 3]).any(axis=(1, 2))
    pass_through = overlap_next & ~hit
    gone_row = (bricks & ~nxt[..., 3]).any(axis=2).argmax(axis=1)
    has_row = bricks.any(axis=2)
    top = np.where(has_row.any(axis=1), has_row.argmax(axis=1), 10)
    return [
        ("砖很少(1~3)", (brick_count >= 1) & (brick_count <= 3), ""),
        ("没有砖", brick_count == 0, ""),
        ("补砖时刻", d["refill"].astype(bool), ""),
        ("strike穿砖", pass_through, "strike 起作用：球穿进砖里（不得分）"),
        ("·穿砖在左半边", pass_through & (next_x < 5), "第 0~4 列：摆局只摆在这边"),
        ("·穿砖在右半边", pass_through & (next_x >= 5), "第 5~9 列：留作推广测试"),
        ("撞砖后落在砖上", overlap_next & hit, "得分，球弹回后落点正好有砖：球砖重叠，但不是穿砖"),
        ("向上撞砖", hit & (gone_row < ball_y), ""),
        ("向下撞砖", hit & (gone_row > ball_y), "球先钻到砖块上方，再往下撞"),
        ("球在砖块上方", (brick_count > 0) & (ball_y < top), "球所在行比最上面一块砖还高"),
        ("挡板很远", moving_down & (ball_y >= 5) & (ball_y <= 7) & (np.abs(paddle_x - ball_x) >= 4),
         "球在第 5~7 行往下掉，挡板离球 ≥4 格"),
        ("墙角接球", moving_down & (ball_y == 8) & ((ball_x == 0) | (ball_x == 9)), "球在倒数第二行往下，贴着左右墙"),
        ("方向不全", partial_direction(obs), "球和尾迹同行或同列"),
        ("砖在怪位置", bricks[:, [0, 4, 5, 6, 7, 8, 9], :].any(axis=(1, 2)), "第 1~3 行以外有砖"),
    ]


def sources(d):
    """每条样本来自哪种采集方式。v1 没有 source 字段，全部是标准开局。"""
    from wm_data_v2 import SOURCES
    if "source" in d:
        return [(name, d["source"] == i) for i, name in enumerate(SOURCES)]
    return [("标准开局（v1 采集）", np.ones(len(d["obs"]), dtype=bool))]


def compare(paths):
    """几份数据并排比较：每一类有多少条、占多少。"""
    sets = [load(p) for p in paths]
    names = [p.stem.replace("breakout_", "") for p in paths]
    width = 18

    def row(label, counts, totals):
        cols = "".join(f"{c:>9} {c / t:>7.2%} " for c, t in zip(counts, totals))
        print(f"  {label:<{width}}{cols}")

    totals = [len(d["obs"]) for d in sets]
    print("  " + " " * width + "".join(f"{n:>18} " for n in names))
    row("总数", totals, totals)
    from wm_dedup import sample_keys
    row("不重复的样本", [len(np.unique(sample_keys(d)[0], axis=0)) for d in sets], totals)

    print("\n[来源]（互斥，加起来是 100%）")
    labels = []
    for d in sets:
        labels += [name for name, _ in sources(d) if name not in labels]
    for label in labels:
        row(label, [int(dict(sources(d)).get(label, np.zeros(1, bool)).sum()) for d in sets], totals)

    print("\n[事件]（互斥，加起来是 100%）")
    for i, name in enumerate(EVENTS):
        row(name, [int((d["event"] == i).sum()) for d in sets], totals)

    print("\n[情况]（可以重叠：一条样本可能同时属于几种）")
    per_set = [situations(d) for d in sets]
    for k, (name, _, note) in enumerate(per_set[0]):
        row(name, [int(s[k][1].sum()) for s in per_set], totals)


def line(name, count, total, note=""):
    per_k = 1000 * count / total
    print(f"  {name:<14}{count:>8}  {count / total:>7.2%}  每千步 {per_k:>7.1f}  {note}")


def report(path):
    d = load(path)
    obs, nxt = d["obs"], d["next_obs"]
    n = len(obs)
    ball_y, _ = cells(obs, 1)
    trail_y, _ = cells(obs, 2)
    bricks = obs[:, :, :, 3]
    brick_count = bricks.sum(axis=(1, 2))
    moving_down = ball_y > trail_y
    moving_up = ball_y < trail_y

    # 隐藏变量 strike：上一步球"进了砖的格子"（打掉一块砖，或者穿进砖里）就是真。
    # 注意：球砖重叠不一定是穿砖。斜着撞砖后球回到原来那一行，落点上可能正好也有砖，
    # 那一步是得分的；穿砖那一步不得分。
    hit = d["reward"] > 0
    overlap_next = (nxt[..., 1] & nxt[..., 3]).any(axis=(1, 2))
    pass_through = overlap_next & ~hit
    prev = previous_index(d["episode"])
    strike = np.where(prev >= 0, (hit | pass_through)[prev], False)

    print(f"\n=== {path} ===")
    print("\n[1] 总览")
    episodes = np.unique(d["episode"])
    lengths = np.bincount(d["episode"])[episodes]
    print(f"  {n} 步，{len(episodes)} 局；每局步数 中位 {int(np.median(lengths))}，"
          f"最短 {lengths.min()}，最长 {lengths.max()}")
    print(f"  漏接结束 {int(d['done'].sum())} 局，步数上限截断 {int(d['truncated'].sum())} 局")
    packed = np.packbits(obs.reshape(n, -1), axis=1)
    print(f"  不重复的画面 {len(np.unique(packed, axis=0))} 种（占 {len(np.unique(packed, axis=0)) / n:.1%}）")
    if "source" in d:  # v2 数据：按采集方式拆开
        from wm_data_v2 import SOURCES
        print(f"  {'来源':<12}{'步数':>8}{'补砖':>6}{'穿砖':>6}{'向下撞砖':>8}{'没有砖':>8}{'漏接':>6}")
        down_hit = (d["reward"] > 0) & ((bricks & ~nxt[..., 3]).any(axis=2).argmax(axis=1) > ball_y)
        for i, name in enumerate(SOURCES):
            r = d["source"] == i
            print(f"  {name:<12}{r.sum():>8}{d['refill'][r].sum():>6}{pass_through[r].sum():>6}"
                  f"{down_hit[r].sum():>8}{(brick_count[r] == 0).sum():>8}{d['done'][r].sum():>6}")
    else:
        for eps in np.unique(d["epsilon"]):
            rows = d["epsilon"] == eps
            print(f"  随机按键 {eps:>4.0%}：{len(np.unique(d['episode'][rows]))} 局，{rows.sum()} 步")

    print("\n[2] 事件（每一步发生了什么）")
    for i, name in enumerate(EVENTS):
        line(name, int((d["event"] == i).sum()), n)

    print("\n[3] 各种情况（可以重叠）")
    sit = {name: (mask, note) for name, mask, note in situations(d)}
    for name, (mask, note) in sit.items():
        line(name, int(mask.sum()), n, note)
        if name == "strike穿砖":
            line("strike=真", int(strike.sum()), n, "隐藏变量为真的步数（大多不起作用；去重后的数据算不准）")
    down = sit["向下撞砖"][0]
    ceiling = down & (ball_y == 0) & (trail_y == 0)
    print(f"    向下撞砖里，{int(ceiling.sum())} 次是球刚在顶上反弹（球和尾迹都在第 0 行，单看这一帧分不出上下），"
          f"{int((down & moving_down).sum())} 次画面里能看出在往下飞")

    print("\n[4] 被打掉的砖在第几行")
    gone_row = (bricks & ~nxt[..., 3]).any(axis=2).argmax(axis=1)
    for r in range(10):
        k = int((hit & (gone_row == r)).sum())
        if k:
            print(f"    被打掉的砖在第 {r} 行：{k}")

    print("\n[5] 每帧剩几块砖")
    for lo, hi in [(0, 0), (1, 3), (4, 10), (11, 20), (21, 29), (30, 30)]:
        k = int(((brick_count >= lo) & (brick_count <= hi)).sum())
        label = f"{lo}" if lo == hi else f"{lo}~{hi}"
        print(f"  {label:>6} 块：{k:>8}  {k / n:>7.2%}")

    print("\n[6] 球在哪一行（括号里：往上飞 / 往下飞）")
    for r in range(10):
        k = int((ball_y == r).sum())
        print(f"  第 {r} 行：{k:>8}  {k / n:>7.2%}   ({int((moving_up & (ball_y == r)).sum())} / "
              f"{int((moving_down & (ball_y == r)).sum())})")

    print("\n[7] 接球那一步的动作（反事实测试要靠这里：同一个局面换个动作会怎样）")
    catch, miss = d["event"] == EVENTS.index("接球"), d["event"] == EVENTS.index("漏接")
    decisive = catch | miss
    for a, name in [(0, "不动"), (1, "左移"), (3, "右移")]:
        rows = decisive & (d["action"] == a)
        print(f"  {name}：接住 {int((rows & catch).sum()):>6}，漏接 {int((rows & miss).sum()):>4}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", type=Path, default=[Path("data/breakout_train_v2_dedup.npz")])
    parser.add_argument("--compare", action="store_true", help="几份数据并排比较各类的数量和占比")
    args = parser.parse_args()
    if args.compare:
        compare(args.paths)
        return
    for path in args.paths:
        report(path)


if __name__ == "__main__":
    main()
