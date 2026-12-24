"""去掉重复样本：同一个 (画面, 动作, 下一帧, 奖励, 结束) 只留一条。

数据里有 prev_obs（两帧输入）时，去重的单位是整个两帧转移 (上一帧, 画面, 动作, 下一帧, 奖励, 结束)：
只有上一帧也相同才算重复，只有当前帧相同不算。

为什么可以去重：数据里同一个输入从来没有出现过两种不同的答案（这里会再检查一遍），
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


def sample_keys(d, two_frames=None):
    """把每条样本压成一行字节，用来判断两条样本是否完全相同。

    返回 (keys, 输入部分的字节数)：keys[:, :宽度] 是模型的输入（[上一帧,] 画面, 动作），用来查冲突。
    two_frames=None 时，数据里有 prev_obs 就按两帧算。
    """
    n = len(d["obs"])
    if two_frames is None:
        two_frames = "prev_obs" in d
    frames = (["prev_obs"] if two_frames else []) + ["obs"]
    inputs = [np.packbits(d[k].reshape(n, -1), axis=1) for k in frames]
    inputs.append(d["action"].astype(np.uint8)[:, None])
    answers = [np.packbits(d["next_obs"].reshape(n, -1), axis=1),
               d["reward"].astype(np.uint8)[:, None],
               d["done"].astype(np.uint8)[:, None]]
    width = sum(p.shape[1] for p in inputs)
    return np.concatenate(inputs + answers, axis=1), width


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=None, help="去重后再随机抽多少条（默认全留）")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--one-frame", action="store_true",
                        help="即使有 prev_obs 也按单帧去重（复现旧的单帧数据用）")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} 已存在；删掉它或换一个名字")

    d = load(args.input)
    n = len(d["obs"])
    two = "prev_obs" in d and not args.one_frame
    keys, width = sample_keys(d, two_frames=two)
    _, first = np.unique(keys, axis=0, return_index=True)
    keep = np.sort(first)  # 每种样本留第一次出现的那条，保持原来的先后顺序

    # 再确认一次：同一个输入只有一种答案
    conflicts = len(keep) - len(np.unique(keys[keep][:, :width], axis=0))
    unit = "两帧（上一帧, 画面, 动作）" if two else "单帧（画面, 动作）"
    print(f"{args.input}: 按{unit}去重，{n} 条 -> 不重复 {len(keep)} 条（去掉 {n - len(keep)} 条重复，"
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
