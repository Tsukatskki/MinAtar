"""去掉重复样本：同一个 (画面, 动作, 下一帧, 奖励, 结束) 只留一条。

为什么可以去重：数据里同一个 (画面, 动作) 从来没有出现过两种不同的答案（wm_datastats.py 验证过），
所以重复样本不带新信息，只是给常见局面加权。去重之后每种局面的分量相同。

去重之后各局不再连续，只能用于单步训练；做多步训练要用原始文件。

用法:
    python examples/wm_dedup.py data/breakout_train_v2.npz data/breakout_train_v2_dedup.npz
    python examples/wm_dedup.py data/breakout_train_v2.npz data/breakout_train_v2_dedup_24k.npz --size 24255
"""

import argparse
from pathlib import Path

import numpy as np

from wm_explore import load


def sample_keys(d):
    """把每条样本压成一行字节，用来判断两条样本是否完全相同。"""
    n = len(d["obs"])
    parts = [np.packbits(d["obs"].reshape(n, -1), axis=1),
             d["action"].astype(np.uint8)[:, None],
             np.packbits(d["next_obs"].reshape(n, -1), axis=1),
             d["reward"].astype(np.uint8)[:, None],
             d["done"].astype(np.uint8)[:, None]]
    return np.concatenate(parts, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=None, help="去重后再随机抽多少条（默认全留）")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} 已存在；删掉它或换一个名字")

    d = load(args.input)
    n = len(d["obs"])
    keys = sample_keys(d)
    _, first = np.unique(keys, axis=0, return_index=True)
    keep = np.sort(first)  # 每种样本留第一次出现的那条，保持原来的先后顺序

    # 再确认一次：同一个 (画面, 动作) 只有一种答案
    inputs = keys[keep][:, :np.packbits(d["obs"][:1].reshape(1, -1), axis=1).shape[1] + 1]
    conflicts = len(keep) - len(np.unique(inputs, axis=0))
    print(f"{args.input}: {n} 条 -> 不重复 {len(keep)} 条（去掉 {n - len(keep)} 条重复，"
          f"占 {(n - len(keep)) / n:.1%}）；同一输入不同答案 {conflicts} 组")

    if args.size is not None:
        if args.size > len(keep):
            parser.error(f"--size {args.size} 比不重复的样本数 {len(keep)} 还多")
        rng = np.random.default_rng(args.seed)
        keep = np.sort(rng.choice(keep, size=args.size, replace=False))
        print(f"  随机抽 {args.size} 条")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, **{k: v[keep] for k, v in d.items()})
    print(f"  -> {args.output}")


if __name__ == "__main__":
    main()
