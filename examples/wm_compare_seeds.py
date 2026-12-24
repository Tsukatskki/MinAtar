"""多个随机种子的统计比较：两种方案到底有没有差别？

同一种方案换一个随机种子重新训练，结果也会差几个百分点。只比较一次训练的结果，
分不清"方案真的不同"还是"运气不同"。这里每种方案用好几个种子，然后：

  1. 种子之间的波动：每个种子各算一个数，看平均值和最大最小值；
  2. 配对比较：所有方案跑的是完全相同的起点。对每个起点，先把同一方案几个种子的结果取平均，
     再算两种方案的差；然后对起点做 bootstrap（有放回地重复抽样），得到差的 95% 置信区间。
     区间不包含 0，才说明两种方案在这一组起点上真有差别。

用法（先用 wm_rollout.py --save 存下每段结果）:
    python examples/wm_compare_seeds.py outputs/logs/seeds.npz \\
        --method B=B0,B1,B2 --method C=C0,C1,C2 --compare B C
"""

import argparse
from pathlib import Path

import numpy as np

CHECKS = [("30步存活", "survival30"), ("1步存活", "survival1"), ("平均违规", "violations"), ("画面坏了", "broken")]


def rows(group, first_x):
    """和 wm_rollout.row_masks 相同的分组：各种起点，strike 再按左右半边拆开。"""
    out = [("标准开局", group == "标准开局")]
    for g in dict.fromkeys(group):
        if g == "标准开局":
            continue
        out.append((g, group == g))
        if g == "strike穿砖":
            out.append(("·左半边", (group == g) & (first_x < 5)))
            out.append(("·右半边", (group == g) & (first_x >= 5)))
    return out


def per_segment(d, k):
    """第 k 个模型每一段的各项结果。"""
    fe, ln, rule = d[f"m{k}_first_error"], d[f"m{k}_lengths"], d[f"m{k}_rule"]
    return {"survival30": (fe > np.minimum(30, ln)).astype(float),
            "survival1": (fe > 1).astype(float),
            "violations": (rule == 0).sum(axis=1).astype(float),
            "broken": (rule == -1).any(axis=1).astype(float)}


def bootstrap_ci(diff, n_boot=10000, seed=0):
    """对起点有放回地抽样，算平均差的 95% 置信区间。"""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("npz", type=Path)
    parser.add_argument("--method", action="append", required=True, metavar="名字=模型1,模型2,...",
                        help="一种方案由哪几个模型（不同种子）组成，名字要和 wm_rollout.py --models 里的一样")
    parser.add_argument("--compare", nargs=2, metavar=("甲", "乙"), required=True, help="配对比较：甲 - 乙")
    args = parser.parse_args()

    d = np.load(args.npz)
    names = list(d["models"])
    group, first_x = d["group"], d["first_x"]
    methods = {}
    for spec in args.method:
        label, members = spec.split("=", 1)
        methods[label] = [per_segment(d, names.index(m)) for m in members.split(",")]

    for title, key in CHECKS:
        pct = key != "violations"
        fmt = (lambda v: f"{v:6.1%}") if pct else (lambda v: f"{v:6.2f}")
        print(f"\n【{title}】每种方案：几个种子的平均（最小～最大）")
        print(f"{'起点':<12}{'段落':>5}" + "".join(f"{m:>26}" for m in methods)
              + f"{'  ' + args.compare[0] + ' - ' + args.compare[1] + '（95% 置信区间）':>34}")
        for label, m in rows(group, first_x):
            cells = []
            for runs in methods.values():
                vals = [r[key][m].mean() for r in runs]
                cells.append(f"{fmt(np.mean(vals))}（{fmt(min(vals)).strip()}～{fmt(max(vals)).strip()}）")
            a = np.mean([r[key][m] for r in methods[args.compare[0]]], axis=0)
            b = np.mean([r[key][m] for r in methods[args.compare[1]]], axis=0)
            diff = a - b
            lo, hi = bootstrap_ci(diff)
            mark = "  ← 有差别" if lo > 0 or hi < 0 else ""
            scale = 100 if pct else 1
            unit = " 个点" if pct else ""
            print(f"{label:<12}{m.sum():>5}" + "".join(f"{c:>24}" for c in cells)
                  + f"    {diff.mean() * scale:+6.1f}{unit}（{lo * scale:+.1f} ～ {hi * scale:+.1f}）{mark}")


if __name__ == "__main__":
    main()
