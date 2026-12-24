"""怪位置的砖没被碰到，为什么会消失？检验"模型靠位置走捷径"这个解释。

训练数据里砖只在第 1~3 行出现过，所以"砖没被碰到就不动"和"第 1~3 行以外永远没有砖"在训练集上分不出对错。
这里改动位置线索、不改画面内容，看模型的预测跟不跟着变：
  1. 不碰砖：第 r 行放一块砖，球离它 3 格以上，砖还在不在；
  2. 打砖：球这一步正好打中第 r 行的砖，球弹得对不对、有没有给奖励；
  3. 改行号：画面不变，把坐标通道里所有行的行号都说成"第 2 行"，再看 1 和 2；
  4. 去掉上边缘：在画面上方补一行空白，第 0 行就不再贴边（只能用于无坐标的模型）；
  5. 没见过的砖墙：验证集里，砖墙布局在训练集从没出现过的输入，单步对不对；
  6. 标准的「砖在怪位置」起点：逐块砖统计保留率（一张画面有很多块怪砖，错一块整张就算错）。

用法（需要 PyTorch）:
    python examples/wm_brick_cause.py
    python examples/wm_brick_cause.py --models F0=outputs/f_cnn_2f.pt G0=outputs/f_nocoord_2f_s0.pt
"""

import argparse
import copy
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minatar import Environment  # noqa: E402
from wm_data_v2 import fix_trail  # noqa: E402
from wm_probe import SCENARIOS, bricks, scenario_states  # noqa: E402
from wm_train import ArgmaxBall, load_model, predict, to_tensors  # noqa: E402

ACTIONS = [0, 1, 3]
ROWS = range(9)
FIELDS = ("prev_obs", "obs", "action", "next_obs", "reward", "done")


def make(kind, row, n):
    """摆 n 个局面。far：第 row 行的一块砖不会被碰到；hit：这一步球正好打中第 row 行的一块砖。"""
    seed = 1000 + row + (100 if kind == "hit" else 0)
    rng = np.random.default_rng(seed)
    env = Environment("breakout", sticky_action_prob=0.0)
    env.seed(seed)
    g = env.env
    out = {k: [] for k in FIELDS + ("cell",)}
    for _ in range(400_000):
        if len(out["obs"]) == n:
            break
        env.reset()
        cell = row, int(rng.integers(10))
        g.brick_map = bricks(rng)
        g.brick_map[cell] = 1
        low, high = (max(0, row - 2), min(8, row + 2)) if kind == "hit" else (0, 8)
        y, x = int(rng.integers(low, high + 1)), int(rng.integers(10))
        if g.brick_map[y, x]:
            continue
        g.ball_y, g.ball_x, g.ball_dir = y, x, int(rng.integers(4))
        g.pos, g.strike = int(rng.integers(10)), False
        fix_trail(g)
        prev, before = env.state(), g.brick_map.copy()
        reward, done = env.act(int(rng.choice(ACTIONS)))  # 先走一步得到当前帧，两帧都由游戏自己产生
        if reward or done or (g.brick_map != before).any() or g.brick_map[g.ball_y, g.ball_x]:
            continue
        cur, near = env.state(), [(g.ball_y, g.ball_x)]
        a = int(rng.choice(ACTIONS))
        reward, done = env.act(a)
        near.append((g.ball_y, g.ball_x))
        changed = [tuple(c) for c in np.argwhere(g.brick_map != before)]
        if kind == "hit":
            ok = reward == 1 and changed == [cell]
        else:
            ok = not (reward or done or changed) and all(
                max(abs(by - cell[0]), abs(bx - cell[1])) >= 3 for by, bx in near)
        if ok:
            for k, v in zip(out, (prev, cur, a, env.state(), reward, bool(done), cell)):
                out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}


def weird_starts():
    """标准评测里「砖在怪位置」的 200 个起点，每个试 3 个动作。"""
    out = {k: [] for k in FIELDS}
    index = [name for name, *_ in SCENARIOS].index("砖在怪位置")
    for s, env, prev in scenario_states(200, 123):
        if s != index:
            continue
        for a in ACTIONS:
            sim = copy.deepcopy(env)
            obs = sim.state()
            reward, done = sim.act(a)
            for k, v in zip(out, (prev, obs, a, sim.state(), reward, bool(done))):
                out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}


def kept(pred, d):
    """指定的那块砖还在的比例。"""
    return pred[np.arange(len(pred)), d["cell"][:, 0], d["cell"][:, 1], 3].mean()


def ball(frames):
    return frames[..., 1].reshape(len(frames), -1).argmax(axis=1)


@torch.no_grad()
def kept_without_edge(model, d, device):
    """在画面上方补一行空白再预测（无坐标的卷积网络可以接受更大的画面），看指定的那块砖还在不在。"""
    obs, action = to_tensors(d, device, model.frames)[:2]
    obs = F.pad(obs, (0, 0, 1, 0))
    n, _, h, w = obs.shape
    planes = F.one_hot(action, 3).float()[:, :, None, None].expand(n, 3, h, w)
    x = model.trunk(model.stem(torch.cat([obs, planes], dim=1)))
    g = model.summary(torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1))
    logits = model.pixel_head(torch.cat([x, g[:, :, None, None].expand_as(x)], dim=1))[:, 3].cpu().numpy()
    return (logits[np.arange(n), d["cell"][:, 0] + 1, d["cell"][:, 1]] > 0).mean()


def line(name, values):
    print(f"  {name:<22}" + "".join(f"{v:>7.0%}" for v in values))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, default=Path("data/breakout_train_v2_2f_dedup.npz"))
    parser.add_argument("--val", type=Path, default=Path("data/breakout_val_2f.npz"))
    parser.add_argument("--models", nargs="+", metavar="名字=路径", default=[
        "F0=outputs/f_cnn_2f.pt", "F1=outputs/f_cnn_2f_s1.pt", "F2=outputs/f_cnn_2f_s2.pt",
        "G0=outputs/f_nocoord_2f_s0.pt", "G1=outputs/f_nocoord_2f_s1.pt", "G2=outputs/f_nocoord_2f_s2.pt"])
    parser.add_argument("--n", type=int, default=500, help="每一行摆多少个局面")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {s.split("=", 1)[0]: load_model(Path(s.split("=", 1)[1]), device) for s in args.models}
    with Pool(6) as pool:
        made = pool.starmap(make, [(kind, r, args.n) for kind in ("far", "hit") for r in ROWS])
    far, hit = made[:len(ROWS)], made[len(ROWS):]
    short = [len(d["obs"]) for d in made if len(d["obs"]) < args.n]
    if short:
        raise SystemExit(f"有的局面没摆够 {args.n} 个：{short}")

    def run(model, d):
        return predict(ArgmaxBall(model).eval(), to_tensors(d, device, model.frames))

    train, val = dict(np.load(args.train)), dict(np.load(args.val))
    print("训练集每行出现过的砖（格数）:", train["obs"][..., 3].sum(axis=(0, 2)).tolist())
    header = " " * 24 + "".join(f"  第{r}行" for r in ROWS)

    print("\n[1] 球离砖 3 格以上：砖被保留的比例（应为 100%）\n" + header)
    for name, m in models.items():
        line(name, [kept(run(m, d)[0], d) for d in far])

    print("\n[2] 球正好打中第 r 行的砖\n" + header)
    for name, m in models.items():
        preds = [run(m, d) for d in hit]
        line(f"{name} 球弹对了", [(ball(p[0]) == ball(d["next_obs"])).mean() for p, d in zip(preds, hit)])
        line(f"{name} 给了奖励", [(p[2] == 1).mean() for p in preds])

    print("\n[3] 画面不变，把所有行号都说成「第 2 行」（只有带坐标的模型能测）\n" + header)
    for name, m in models.items():
        if not m.use_coords:
            continue
        original = m.coords.clone()
        m.coords[0, 0] = original[0, 0, 2]
        line(f"{name} 砖被保留", [kept(run(m, d)[0], d) for d in far])
        line(f"{name} 球弹对了", [(ball(run(m, d)[0]) == ball(d["next_obs"])).mean() for d in hit])
        m.coords.copy_(original)

    print("\n[4] 在画面上方补一行空白：砖被保留的比例（只有无坐标的模型能测）\n" + header)
    for name, m in models.items():
        if not m.use_coords:
            line(name, [kept_without_edge(m, d, device) for d in far])

    walls = {w.tobytes() for w in np.packbits(train["obs"][..., 3].reshape(len(train["obs"]), -1), axis=1)}
    packed = np.packbits(val["obs"][..., 3].reshape(len(val["obs"]), -1), axis=1)
    new_wall = np.array([w.tobytes() not in walls for w in packed])
    inputs = np.concatenate([val["prev_obs"].reshape(len(packed), -1), val["obs"].reshape(len(packed), -1),
                             val["action"][:, None]], axis=1).astype(np.uint8)
    unique = np.zeros(len(packed), dtype=bool)
    unique[np.unique(inputs, axis=0, return_index=True)[1]] = True
    mask = new_wall & unique
    print("\n[5] 验证集里砖墙布局从没在训练集出现过的输入（去掉重复），单步整步全对")
    for name, m in models.items():
        obs, done, reward = run(m, val)
        ok = (obs == val["next_obs"]).all(axis=(1, 2, 3)) & (done == val["done"]) & (reward == val["reward"])
        print(f"  {name:<6}{ok[mask].sum()}/{mask.sum()}")

    weird = weird_starts()
    true = weird["next_obs"][..., 3]
    print(f"\n[6] 「砖在怪位置」的标准起点，第 1 步逐块砖统计（平均每张 {true[:, [0, 4, 5, 6, 7]].sum(axis=(1, 2)).mean():.1f} "
          "块怪砖）\n" + header.removesuffix("  第8行") + "  砖块图全对  不看第0行")
    for name, m in models.items():
        pred = run(m, weird)[0][..., 3]
        rows = [(pred[:, r] & true[:, r]).sum() / true[:, r].sum() for r in range(8)]
        same = pred == true
        print(f"  {name:<22}" + "".join(f"{v:>7.0%}" for v in rows)
              + f"{same.all(axis=(1, 2)).mean():>10.0%}{same[:, 1:].all(axis=(1, 2)).mean():>11.0%}")


if __name__ == "__main__":
    main()
