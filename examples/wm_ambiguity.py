"""剩下的错误是模型没学会，还是画面里信息不够？

只看一帧时，有些画面对应不止一种合乎规则的下一帧（比如球在水平移动：可能是刚撞顶，也可能是刚打掉一块砖），
这种画面叫"看不清"。这里用规则裁判数出三件事（都不含「砖在怪位置」）：
  1. 真实过程里，看一帧 / 看两帧 / 记住全部历史，各有多少步看不清；
  2. 单帧模型在"看得清"和"看不清"的画面上，单步出错率各是多少（输入都是真实画面）；
  3. 多步想象里第一次出错的那一步，有多少是看不清的画面；模型的预测是不是另一种合乎规则的结果。

用法（需要 PyTorch）:
    python examples/wm_ambiguity.py --models B0=outputs/d_cnn_v2d.pt B1=outputs/d_cnn_v2d_s1.pt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wm_explore import load  # noqa: E402
from wm_oracle import judge, outcomes  # noqa: E402
from wm_rollout import episode_trajectories, rollout, scenario_trajectories  # noqa: E402
from wm_train import ArgmaxBall, load_model, predict, to_tensors  # noqa: E402


def several(frame, action, hidden):
    """已知 hidden（None = 只看这一帧）时，合乎规则的下一帧是不是不止一种。"""
    return len(outcomes(frame, action, hidden) or {}) > 1


def ambiguity(trajs):
    """每一步看不看得清：只看一帧、看两帧、记住全部历史。返回 (步数, 3) 的 0/1 表。"""
    rows = []
    for tr in trajs:
        full = tr.get("hidden0")
        for t, a in enumerate(tr["actions"]):
            f = tr["frames"][t]
            two = tr.get("hidden0") if t == 0 else judge(
                tr["frames"][t - 1], tr["actions"][t - 1], f, tr["rewards"][t - 1], tr["dones"][t - 1], None)[1]
            rows.append((several(f, a, None), several(f, a, two), several(f, a, full)))
            _, full = judge(f, a, tr["frames"][t + 1], tr["rewards"][t], tr["dones"][t], full)
    return np.array(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--val", type=Path, default=Path("data/breakout_val_2f.npz"))
    parser.add_argument("--models", nargs="+", metavar="名字=路径", default=[
        "B0=outputs/d_cnn_v2d.pt", "B1=outputs/d_cnn_v2d_s1.pt", "B2=outputs/d_cnn_v2d_s2.pt"],
        help="要分析的模型（预测时球都只取概率最大的一格）")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    trajs = episode_trajectories(load(args.val), 5, 30, 123) + scenario_trajectories(200, 123, 30, 0.2)
    trajs = [t for t in trajs if t["group"] != "砖在怪位置"]

    amb = ambiguity(trajs)
    one, two, full = amb.mean(axis=0)
    print(f"真实步数 {len(amb)}。看不清的比例：看一帧 {one:.1%}，看两帧 {two:.1%}，记住全部历史 {full:.1%}")

    steps = {
        "prev_obs": np.concatenate([np.concatenate([t["prev0"][None], t["frames"][:-2]]) for t in trajs]),
        "obs": np.concatenate([t["frames"][:-1] for t in trajs]),
        "next_obs": np.concatenate([t["frames"][1:] for t in trajs]),
        **{k: np.concatenate([t[k + "s"] for t in trajs]) for k in ("action", "reward", "done")}}
    blind = amb[:, 0]
    print(f"\n{'模型':<6}{'看得清·出错率':>10}{'看不清·出错率':>10}{'错误里看不清的':>10}"
          f"{'首次出错段落':>12}{'其中看不清':>10}{'猜了另一种合规结果':>12}")
    for spec in args.models:
        name, path = spec.split("=", 1)
        model = ArgmaxBall(load_model(Path(path), device)).eval()
        obs, done, reward = predict(model, to_tensors(steps, device, model.frames))
        wrong = ~((obs == steps["next_obs"]).all(axis=(1, 2, 3))
                  & (reward == steps["reward"]) & (done == steps["done"]))

        res = rollout(model, trajs, device)
        unclear, other = [], []
        for i in np.flatnonzero(res["first_error"] <= res["lengths"]):
            t = res["first_error"][i] - 1
            outs = outcomes(trajs[i]["frames"][t], trajs[i]["actions"][t], None) or {}
            unclear.append(len(outs) > 1)
            other.append((res["imagined"][i, t].tobytes(), int(res["reward"][i, t]), bool(res["done"][i, t])) in outs)
        print(f"{name:<6}{wrong[~blind].mean():>14.2%}{wrong[blind].mean():>16.2%}"
              f"{(wrong & blind).sum() / max(wrong.sum(), 1):>16.1%}{len(unclear):>15}"
              f"{np.mean(unclear) if unclear else 0:>16.1%}{np.mean(other) if other else 0:>18.1%}")


if __name__ == "__main__":
    main()
