"""多步想象测试（rollout）：让模型连续推演，每一步只吃自己上一步的预测。

单步测试里，模型每一步都能拿到真实画面，猜错了下一步也会被纠正。真正使用世界模型时
（做规划、在想象里训练 actor），没有人纠正它：一个像素的错误会被当成事实继续推演。

两类起点：
  - 标准开局：验证集各局里随机挑起点，动作用那一局里 actor 实际按过的键；
  - 8 种罕见局面：和 wm_probe.py 完全相同的起始状态（同一个 seed），之后由采集数据用的
    actor 在真实游戏里接着玩，得到标准答案；模型用同样的动作序列自己推演。

这是以后所有实验的标准评测：每个新模型都加进 --models，和旧模型在同样的起点上并排比较。

用法（需要 PyTorch）:
    python examples/wm_rollout.py
    python examples/wm_rollout.py --models 卷积=outputs/d_cnn_v2d.pt 新模型=outputs/wm_new.pt
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from breakout_wm import ball_falling_low  # noqa: E402
from wm_explore import ball_position, load  # noqa: E402
from wm_probe import SCENARIOS, encode, predict_probs, scenario_states  # noqa: E402
from wm_oracle import PARTS, hidden_of, judge, wrong_parts  # noqa: E402
from wm_train import ArgmaxBall, load_model  # noqa: E402

ACTIONS = [0, 1, 3]
CHECKPOINTS = [1, 5, 10, 20, 30]


# ---------------------------------------------------------------------------
# 标准答案：真实游戏里的一段过程
# ---------------------------------------------------------------------------

def actor_action(env, rng, epsilon):
    """和采集数据时同一个 actor：预演出球的落点，挡板往那边走；按 epsilon 的比例随机按键。"""
    if rng.random() < epsilon:
        return int(rng.choice(ACTIONS))
    sim = copy.deepcopy(env)
    for _ in range(200):  # 保险：最多预演 200 步
        if ball_falling_low(sim.env):
            break
        sim.act(0)
    target, pos = sim.env.ball_x, env.env.pos
    return 1 if target < pos else 3 if target > pos else 0


def scenario_trajectories(per_scenario, seed, horizon, epsilon):
    """从 8 种罕见局面出发，actor 在真实游戏里玩 horizon 步（或直到游戏结束）。"""
    rng = np.random.default_rng(seed + 1)
    trajs = []
    for s, env, prev in scenario_states(per_scenario, seed):
        sim = copy.deepcopy(env)
        hidden0 = hidden_of(sim.env)  # 起点的方向和 strike，规则裁判从这里开始
        frames, actions, rewards, dones = [sim.state()], [], [], []
        for _ in range(horizon):
            a = actor_action(sim, rng, epsilon)
            reward, done = sim.act(a)
            frames.append(sim.state())
            actions.append(a)
            rewards.append(reward)
            dones.append(bool(done))
            if done:
                break
        frames = np.array(frames)
        trajs.append({"group": SCENARIOS[s][0], "frames": frames, "prev0": prev, "actions": np.array(actions),
                      "rewards": np.array(rewards), "dones": np.array(dones),
                      # 第一步球落在哪一列：strike 局面里就是穿砖的格子（v2 数据的穿砖摆局只摆在左半边）
                      "first_x": int(frames[1][..., 1].any(axis=0).argmax()), "hidden0": hidden0})
    return trajs


def episode_trajectories(data, starts_per_episode, horizon, seed):
    """从验证集的各局里随机挑起点，截取最多 horizon 步。"""
    rng = np.random.default_rng(seed)
    trajs = []
    for ep in np.unique(data["episode"]):
        idx = np.flatnonzero(data["episode"] == ep)
        starts = rng.choice(len(idx), size=min(starts_per_episode, len(idx)), replace=False)
        for st in sorted(starts):
            steps = idx[st:st + horizon]
            frames = np.concatenate([data["obs"][steps[:1]], data["next_obs"][steps]])
            # 起点的方向和 strike：用这一局里起点的前一步推出来（局的第一步就只能只看一帧去猜）
            hidden0 = None
            if st > 0:
                j = idx[st - 1]
                _, hidden0 = judge(data["obs"][j], data["action"][j], data["next_obs"][j],
                                   data["reward"][j], data["done"][j])
            # 起点的上一帧（两帧输入的模型要用）：数据里有 prev_obs 就用；局的第一步上一帧就是自己
            prev0 = data["prev_obs"][steps[0]] if "prev_obs" in data else frames[0]
            trajs.append({"group": "标准开局", "frames": frames, "prev0": prev0, "actions": data["action"][steps],
                          "rewards": data["reward"][steps], "dones": data["done"][steps], "hidden0": hidden0})
    return trajs


# ---------------------------------------------------------------------------
# 模型自己推演
# ---------------------------------------------------------------------------

def rollout(model, trajs, device):
    """所有段落一起推演：第 0 帧用真实画面，之后每一步的输入都是模型上一步的预测。

    两帧输入的模型：第一步吃（真实的上一帧, 真实的第 0 帧），第二步吃（真实的第 0 帧, 自己预测的第 1 帧），
    之后两帧都是自己的预测。
    """
    two = getattr(model, "frames", 1) == 2
    n = len(trajs)
    lengths = np.array([len(t["actions"]) for t in trajs])
    horizon = lengths.max()
    current = np.stack([t["frames"][0] for t in trajs])
    previous = np.stack([t["prev0"] for t in trajs])
    imagined = np.zeros((n, horizon, 10, 10, 4), dtype=bool)
    p_reward = np.zeros((n, horizon), dtype=np.int64)
    p_done = np.zeros((n, horizon), dtype=bool)
    step_ok = np.zeros((n, horizon), dtype=bool)  # 这一步的预测（画面+奖励+结束）完全正确
    ball_ok = np.zeros((n, horizon), dtype=bool)  # 这一步预测的球位置正确（不管之前错没错）
    for t in range(horizon):
        alive = np.flatnonzero(lengths > t)
        inp = np.concatenate([previous[alive], current[alive]], axis=-1) if two else current[alive]
        obs_t = torch.from_numpy(inp).permute(0, 3, 1, 2).float().to(device)
        acts = np.array([trajs[i]["actions"][t] for i in alive])
        act_t = torch.from_numpy(np.searchsorted(ACTIONS, acts)).to(device)
        pix, rew, done = predict_probs(model, [obs_t, act_t])
        pred = pix > 0.5
        true = np.stack([trajs[i]["frames"][t + 1] for i in alive])
        t_rew = np.array([trajs[i]["rewards"][t] for i in alive])
        t_done = np.array([trajs[i]["dones"][t] for i in alive])
        imagined[alive, t] = pred
        p_reward[alive, t] = rew > 0.5
        p_done[alive, t] = done > 0.5
        step_ok[alive, t] = ((pred == true).all(axis=(1, 2, 3)) & (p_reward[alive, t] == t_rew)
                             & (p_done[alive, t] == t_done))
        ball_ok[alive, t] = (ball_position(pred) == ball_position(true)) & (pred[..., 1].sum(axis=(1, 2)) == 1)
        previous[alive] = current[alive]
        current[alive] = pred  # 关键：下一步的输入是模型自己的预测
    # 第一次出错是第几步（从 1 开始数）；全程没错就记为段落长度 + 1
    first_error = np.array([np.flatnonzero(~step_ok[i, :lengths[i]])[0] + 1
                            if (~step_ok[i, :lengths[i]]).any() else lengths[i] + 1 for i in range(n)])
    # 规则裁判：从模型自己的上一帧出发，这一步是否符合规则。
    # 1 符合 / 0 违反 / -1 输入画面坏了，无法判断 / -3 模型按规则推出了漏接，想象里游戏已经结束 / -2 这一段已经结束
    rule = np.full((n, horizon), -2, dtype=np.int8)
    parts = np.zeros((n, horizon, len(PARTS)), dtype=bool)  # 违规的那一步错在哪些部分
    for i in range(n):
        hidden = trajs[i].get("hidden0")
        for t in range(lengths[i]):
            frame = trajs[i]["frames"][0] if t == 0 else imagined[i, t - 1]
            before = hidden
            verdict, hidden = judge(frame, trajs[i]["actions"][t], imagined[i, t],
                                    p_reward[i, t], p_done[i, t], hidden)
            rule[i, t] = {"ok": 1, "bad": 0, "unknown": -1}[verdict]
            if verdict == "bad":
                parts[i, t] = wrong_parts(frame, trajs[i]["actions"][t], imagined[i, t],
                                          p_reward[i, t], p_done[i, t], before)
            if verdict == "ok" and p_done[i, t]:
                rule[i, t + 1:lengths[i]] = -3
                break
    balls = imagined[..., 1].sum(axis=(2, 3))
    return {"imagined": imagined, "reward": p_reward, "done": p_done, "step_ok": step_ok,
            "ball_ok": ball_ok, "first_error": first_error, "lengths": lengths, "rule": rule, "balls": balls,
            "parts": parts}


def true_event(traj, t):
    """真实游戏里第 t 步（从 0 数）发生了什么。"""
    before, after = traj["frames"][t], traj["frames"][t + 1]
    if traj["dones"][t]:
        return "漏接"
    if traj["rewards"][t] > 0:
        return "打砖"
    if (after[..., 1] & after[..., 3]).any():
        return "穿砖"
    by, bx = np.argwhere(before[..., 1])[0]
    ty, _ = np.argwhere(before[..., 2])[0]
    if by == 8 and by > ty:
        return "接球"
    ay, ax = np.argwhere(after[..., 1])[0]
    if ax == bx or ay == by:
        return "撞墙/顶"
    return "直飞"


EVENT_ORDER = ["直飞", "撞墙/顶", "打砖", "穿砖", "接球", "漏接"]


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------

def survival(res, mask, k):
    """前 k 步（段落比 k 短就看全程）都没出错的比例。"""
    need = np.minimum(k, res["lengths"][mask])
    return np.mean(res["first_error"][mask] > need)


def row_masks(trajs):
    """汇总表的每一行：各种起点，strike 局面再按穿砖的格子在左半边还是右半边拆开。"""
    group_of = np.array([t["group"] for t in trajs])
    first_x = np.array([t.get("first_x", -1) for t in trajs])
    rows = []
    for g in ["标准开局"] + [name for name, *_ in SCENARIOS]:
        rows.append((g, group_of == g))
        if g == "strike穿砖":
            rows.append(("·左半边(0~4列)", (group_of == g) & (first_x < 5)))
            rows.append(("·右半边(5~9列)", (group_of == g) & (first_x >= 5)))
    return rows


def summary(trajs, results, ks=(1, 30)):
    """模型 × 起点的汇总表，方便很多个模型并排比较。"""
    for k in ks:
        print(f"\n【汇总】前 {k} 步全部正确的段落比例")
        print(f"{'起点':<14}{'段落':>5}" + "".join(f"{name:>14}" for name in results))
        for label, m in row_masks(trajs):
            print(f"{label:<14}{m.sum():>5}" + "".join(f"{survival(res, m, k):>14.0%}" for res in results.values()))


def rule_summary(trajs, results):
    """新指标：每一步是否符合规则（从模型自己的上一帧出发），而不是是否和真实过程一样。"""
    print("\n【规则一致】从模型自己的上一帧出发，按规则判断每一步。")
    print("  全程守规则 = 一次违规都没有；只违规 1 次 = 错了一步、之后每步都按规则走；"
          "画面坏了 = 出现过球/尾迹/挡板不是正好一个（之后无法判断）；"
          "想象中结束 = 模型按规则推出了漏接（真实游戏并没有结束）")
    for name, res in results.items():
        rule = res["rule"]
        print(f"\n  {name}")
        print(f"  {'起点':<14}{'段落':>5}{'和真实一致30步':>14}{'全程守规则':>10}{'只违规1次':>10}{'违规≥2次':>9}"
              f"{'画面坏了':>9}{'想象中结束':>10}{'平均违规':>9}{'违规里球数≠1':>13}")
        for label, m in row_masks(trajs):
            r = rule[m]
            bad = (r == 0).sum(axis=1)
            broken = (r == -1).any(axis=1)
            bad_steps = (r == 0)
            ball_wrong = bad_steps & (res["balls"][m] != 1)
            share = ball_wrong.sum() / max(bad_steps.sum(), 1)
            ended = (r == -3).any(axis=1)
            print(f"  {label:<14}{m.sum():>5}{survival(res, m, 30):>14.0%}{np.mean((bad == 0) & ~broken):>12.0%}"
                  f"{np.mean((bad == 1) & ~broken):>11.0%}{np.mean((bad >= 2) & ~broken):>11.0%}"
                  f"{np.mean(broken):>10.0%}{np.mean(ended):>11.0%}{bad.mean():>10.2f}{share:>13.0%}")

    print("\n【违规拆分】违规的那一步错在哪些部分：占全部违规步数的比例（一步可以同时错好几个部分，所以加起来可以超过 100%）")
    for name, res in results.items():
        print(f"\n  {name}")
        print(f"  {'起点':<14}{'违规步数':>8}" + "".join(f"{k:>9}" for k in PARTS))
        for label, m in row_masks(trajs):
            bad = res["rule"][m] == 0
            k = int(bad.sum())
            shares = res["parts"][m][bad].mean(axis=0) if k else np.zeros(len(PARTS))
            print(f"  {label:<14}{k:>8}" + "".join(f"{v:>10.0%}" for v in shares))
        bad = res["rule"] == 0
        print(f"  {'全部':<14}{int(bad.sum()):>8}" + "".join(f"{v:>10.0%}" for v in res["parts"][bad].mean(axis=0)))

    print("\n【画面是怎么坏的】每段第一张坏掉的画面（模型自己画出来、之后被当作输入的那一帧）")
    causes = ["没有球", "两个以上球", "尾迹不是1个", "挡板不是1个", "球在最底行没结束"]
    for name, res in results.items():
        print(f"\n  {name}")
        print(f"  {'起点':<14}{'坏掉段落':>8}" + "".join(f"{c:>10}" for c in causes))
        for label, m in row_masks(trajs):
            count = dict.fromkeys(causes, 0)
            for i in np.flatnonzero(m):
                bad = np.flatnonzero(res["rule"][i] == -1)
                if not len(bad):
                    continue
                f = res["imagined"][i, bad[0] - 1]  # 第 t 步的输入是第 t-1 步的预测
                nb, nt, npd = f[..., 1].sum(), f[..., 2].sum(), f[9, :, 0].sum()
                cause = ("没有球" if nb == 0 else "两个以上球" if nb > 1 else "尾迹不是1个" if nt != 1
                         else "挡板不是1个" if npd != 1 or f[..., 0].sum() != npd else "球在最底行没结束")
                count[cause] += 1
            print(f"  {label:<14}{sum(count.values()):>8}" + "".join(f"{count[c]:>10}" for c in causes))

    print("\n【第一次和真实不一样时，真实游戏里正在发生什么】（每个起点里第一次出错的段落，按事件分）")
    for name, res in results.items():
        print(f"\n  {name}")
        print(f"  {'起点':<14}{'出错段落':>8}" + "".join(f"{e:>8}" for e in EVENT_ORDER))
        for label, m in row_masks(trajs):
            idx = [i for i in np.flatnonzero(m) if res["first_error"][i] <= res["lengths"][i]]
            ev = [true_event(trajs[i], res["first_error"][i] - 1) for i in idx]
            print(f"  {label:<14}{len(idx):>8}" + "".join(f"{ev.count(e):>8}" for e in EVENT_ORDER))


def report(trajs, results):
    groups = ["标准开局"] + [name for name, *_ in SCENARIOS]
    group_of = np.array([t["group"] for t in trajs])
    for name, res in results.items():
        print(f"\n【{name}】每格 = 前 k 步全部预测正确（画面、奖励、结束都对）的段落比例")
        print(f"{'起点':<8}{'段落':>6}{'平均长度':>8}" + "".join(f"{f'{k}步':>8}" for k in CHECKPOINTS)
              + f"{'平均连续正确':>10}")
        for g in groups:
            m = group_of == g
            if not m.any():
                continue
            correct_run = np.minimum(res["first_error"][m] - 1, res["lengths"][m])
            print(f"{g:<8}{m.sum():>6}{res['lengths'][m].mean():>10.1f}"
                  + "".join(f"{survival(res, m, k):>9.0%}" for k in CHECKPOINTS)
                  + f"{correct_run.mean():>12.1f} 步")

    print("\n出错之后会怎样？第 t 步球的位置是否正确（不管之前有没有出错）：")
    print(f"{'模型':<10}{'起点':<8}" + "".join(f"{f'第{k}步':>8}" for k in [1, 5, 10, 20, 30]))
    for name, res in results.items():
        for g, m in [("标准开局", group_of == "标准开局"), ("罕见局面", group_of != "标准开局")]:
            cells = []
            for k in [1, 5, 10, 20, 30]:
                alive = m & (res["lengths"] >= k)
                cells.append(f"{res['ball_ok'][alive, k - 1].mean():>9.0%}" if alive.any() else f"{'-':>9}")
            print(f"{name:<10}{g:<8}" + "".join(cells))


# ---------------------------------------------------------------------------
# 网页：真实过程和模型的想象并排播放
# ---------------------------------------------------------------------------

def write_html(trajs, results, output, per_group=12, main=None):
    main = main if main in results else list(results)[-1]
    groups = ["标准开局"] + [name for name, *_ in SCENARIOS]
    group_of = np.array([t["group"] for t in trajs])
    examples = {}
    for g in groups:
        idx = np.flatnonzero(group_of == g)
        fe, ln = results[main]["first_error"][idx], results[main]["lengths"][idx]
        wrong, right = idx[fe <= ln], idx[fe > ln]
        # 一半挑主模型出错的，一半挑全程正确的，方便对比
        chosen = sorted(list(wrong[:per_group // 2]) + list(right[:per_group - min(len(wrong), per_group // 2)]))
        items = []
        for i in chosen:
            t = trajs[i]
            n = len(t["actions"])
            item = {"frames": [encode(f) for f in t["frames"]], "actions": [int(a) for a in t["actions"]],
                    "rewards": [int(r) for r in t["rewards"]], "dones": [bool(d) for d in t["dones"]],
                    "models": {}}
            for name, res in results.items():
                item["models"][name] = {
                    "frames": [encode(t["frames"][0])] + [encode(res["imagined"][i, k]) for k in range(n)],
                    "rewards": [int(r) for r in res["reward"][i, :n]],
                    "dones": [bool(d) for d in res["done"][i, :n]],
                    "ok": [bool(o) for o in res["step_ok"][i, :n]],
                    "rule": [int(v) for v in res["rule"][i, :n]],
                    "parts": [int(sum(1 << j for j, w in enumerate(res["parts"][i, k]) if w)) for k in range(n)],
                    "first": int(res["first_error"][i]),
                }
            items.append(item)
        examples[g] = items

    table = {}
    for g in groups:
        m = group_of == g
        table[g] = {name: [round(100 * survival(res, m, k)) for k in CHECKPOINTS] for name, res in results.items()}

    rules = {}
    for g in groups:
        m = group_of == g
        rules[g] = {}
        for name, res in results.items():
            r = res["rule"][m]
            bad, broken = (r == 0).sum(axis=1), (r == -1).any(axis=1)
            rules[g][name] = [round(100 * np.mean((bad == 0) & ~broken)), round(100 * np.mean((bad == 1) & ~broken)),
                              round(100 * np.mean(broken)), round(100 * np.mean((r == -3).any(axis=1))),
                              round(float(bad.mean()), 2)]
    payload = {"models": list(results), "main": main, "groups": groups, "checkpoints": CHECKPOINTS,
               "table": table, "rules": rules, "examples": examples, "parts": PARTS,
               "notes": {name: note for name, _, _, note in SCENARIOS} | {"标准开局": "验证集里正常玩的一段，随机挑起点"}}
    page = ROLLOUT_TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    print(f"\n网页 -> {output}（用浏览器打开）")


ROLLOUT_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>多步想象测试</title>
<style>
  body { font-family: "Microsoft YaHei", sans-serif; background: #f4f4f4; margin: 0; color: #222; }
  main { background: #fff; max-width: 1180px; margin: 24px auto; padding: 20px 28px 24px;
         border-radius: 10px; box-shadow: 0 1px 6px rgba(0,0,0,.12); }
  h1 { font-size: 20px; margin: 0 0 6px; }
  h2 { font-size: 16px; margin: 20px 0 8px; }
  .explain { background: #f7f8fb; border-left: 4px solid #2b6cdf; padding: 10px 14px; font-size: 14px;
             line-height: 1.7; border-radius: 4px; }
  table.sv { border-collapse: collapse; font-size: 13px; }
  table.sv th, table.sv td { border: 1px solid #e3e3e3; padding: 4px 9px; text-align: center; }
  table.sv th { background: #f6f6f6; font-weight: normal; }
  table.sv td.g { text-align: left; }
  .row { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin: 10px 0; font-size: 14px; }
  .tabs button { font-size: 14px; padding: 5px 13px; border: 1px solid #ccc; background: #fafafa;
                 border-radius: 6px; cursor: pointer; margin-right: 6px; }
  .tabs button.on { background: #2b6cdf; color: #fff; border-color: #2b6cdf; }
  select { font-size: 14px; padding: 3px; }
  .note { font-size: 13px; color: #666; }
  .player { display: flex; gap: 26px; align-items: flex-start; margin-top: 8px; }
  .panel { text-align: center; font-size: 14px; }
  .panel h3 { font-size: 15px; margin: 0 0 6px; }
  .side { flex: 1; font-size: 14px; line-height: 1.8; }
  .timeline { display: flex; height: 18px; margin: 6px 0 2px; cursor: pointer; }
  .timeline div { flex: 1; margin-right: 1px; border-radius: 2px; }
  .timeline div.cur { outline: 2px solid #111; outline-offset: -1px; }
  #slider { width: 100%; }
  .banner { padding: 6px 10px; border-radius: 6px; margin: 6px 0; font-weight: bold; }
  .banner.good { background: #e7f5ea; color: #1e7b34; } .banner.bad { background: #fdecea; color: #b3261e; }
  .bad { color: #c0392b; font-weight: bold; }
  .legend { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 13px; color: #444; margin-top: 12px; }
  .sw { display: inline-block; width: 13px; height: 13px; margin-right: 5px; vertical-align: -2px; }
  button.ctl { font-size: 15px; padding: 3px 11px; cursor: pointer; }
</style>
</head>
<body>
<main>
  <h1>多步想象测试：模型只靠自己的预测，能撑多少步？</h1>
  <div class="explain">
    第 0 帧给模型真实画面，之后<b>每一步的输入都是模型自己上一步的预测</b>，动作和真实过程一样。
    一旦某一步预测错了，这个错误就会被当成事实继续推演下去。<br>
    "标准开局"取自验证集；其余 8 种起点和罕见局面测试（实验 A）完全相同，之后由采集数据用的 actor 在真实游戏里接着玩，作为标准答案。
  </div>

  <h2>总览：前 k 步全部预测正确的比例</h2>
  <div id="table"></div>

  <h2>规则一致：从模型自己的上一帧出发，每一步是否符合规则</h2>
  <div class="explain">
    上面的表和<b>真实过程</b>比：一步错了，之后每一帧都和真实不一样。这张表和<b>规则</b>比：第 t 步的输入是模型自己的
    第 t-1 帧，用真实规则算出"从这张画面出发，下一帧应该是什么"，再看模型画得对不对。错了一步、之后每步都按规则走，只算违规 1 次。<br>
    全程守规则 = 一次违规都没有；只违规 1 次；画面坏了 = 出现过球、尾迹或挡板不是正好一个（规则没法用，之后无法判断）；
    想象中结束 = 模型按规则推出了漏接、预测游戏结束（真实游戏并没有结束，之后不再判断）；平均违规 = 每段平均违规几步。
  </div>
  <div id="ruleTable"></div>

  <h2>逐步对比</h2>
  <div class="row tabs" id="modelTabs"></div>
  <div class="row">起点：<select id="group"></select> 例子：<select id="example"></select>
    <span class="note" id="groupNote"></span></div>
  <div class="player">
    <div class="panel"><h3>真实游戏</h3><canvas id="cTrue" width="300" height="300"></canvas></div>
    <div class="panel"><h3>模型的想象</h3><canvas id="cImag" width="300" height="300"></canvas>
      <div class="note">红框 = 和真实画面不一样的格子</div></div>
    <div class="side">
      <div id="banner"></div>
      <div id="stepInfo"></div>
      <div class="note">和真实比：绿 = 和真实画面一样，红 = 不一样（点击跳转）</div>
      <div class="timeline" id="timeline"></div>
      <div class="note">和规则比：绿 = 从模型上一帧出发符合规则，红 = 违反规则，灰 = 画面坏了无法判断，黑 = 想象里游戏已结束</div>
      <div class="timeline" id="ruleline"></div>
      <input type="range" id="slider" min="0" value="0">
      <div class="row">
        <button class="ctl" id="prev" title="上一步（←）">◀</button>
        <button class="ctl" id="play" title="播放 / 暂停（空格）">▶ 播放</button>
        <button class="ctl" id="next" title="下一步（→）">▶</button>
        <button class="ctl" id="jump">跳到第一次出错</button>
      </div>
    </div>
  </div>
  <div class="legend">
    <span><i class="sw" style="background:#734d33"></i>砖块</span>
    <span><i class="sw" style="background:#3380ff"></i>挡板</span>
    <span><i class="sw" style="background:#ffe61a;border-radius:50%"></i>球</span>
    <span><i class="sw" style="background:#e0632a;border-radius:50%;transform:scale(.6)"></i>尾迹</span>
    <span>键盘：← → 逐步，空格 播放 / 暂停</span>
  </div>
</main>
<script>
const D = __DATA__;
const ACT = {0: "不动", 1: "← 左移", 3: "右移 →"};
const NAME = {"MLP": "MLP 模型（只学表象）", "卷积": "卷积模型（有坐标）", "卷积无坐标": "卷积模型（无坐标）"};
const $ = id => document.getElementById(id);
let model = D.main, group = D.groups[0], ex = 0, t = 0, timer = null;

function bits(hex) { return [...hex].map(h => parseInt(h, 16)); }
function draw(canvas, hex, ref) {
  const ctx = canvas.getContext("2d"), C = canvas.width / 10, cells = bits(hex), r = ref ? bits(ref) : null;
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, canvas.width, canvas.height);
  for (let k = 0; k < 100; k++) {
    const x = (k % 10) * C, y = Math.floor(k / 10) * C, v = cells[k];
    if (v & 8) { ctx.fillStyle = "#734d33"; ctx.fillRect(x, y, C, C); }
    if (v & 1) { ctx.fillStyle = "#3380ff"; ctx.fillRect(x, y, C, C); }
    if (v & 4) { ctx.fillStyle = "#e0632a"; ctx.beginPath(); ctx.arc(x + C / 2, y + C / 2, C * .22, 0, 7); ctx.fill(); }
    if (v & 2) { ctx.fillStyle = "#ffe61a"; ctx.beginPath(); ctx.arc(x + C / 2, y + C / 2, C * .38, 0, 7); ctx.fill(); }
  }
  ctx.strokeStyle = "rgba(255,255,255,.13)"; ctx.lineWidth = 1;
  for (let i = 1; i < 10; i++) {
    ctx.beginPath(); ctx.moveTo(i * C + .5, 0); ctx.lineTo(i * C + .5, canvas.height); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, i * C + .5); ctx.lineTo(canvas.width, i * C + .5); ctx.stroke();
  }
  if (r) { ctx.strokeStyle = "#ff3b30"; ctx.lineWidth = 2.5;
    for (let k = 0; k < 100; k++) if (r[k] !== cells[k]) ctx.strokeRect((k % 10) * C + 2, Math.floor(k / 10) * C + 2, C - 4, C - 4); }
}

function renderTable() {
  let h = `<table class="sv"><tr><th>起点</th>`;
  D.models.forEach(m => h += `<th colspan="${D.checkpoints.length}">${NAME[m] || m}</th>`);
  h += `</tr><tr><th></th>`;
  D.models.forEach(() => D.checkpoints.forEach(k => h += `<th>${k} 步</th>`));
  h += `</tr>`;
  D.groups.forEach(g => {
    h += `<tr><td class="g">${g}</td>`;
    D.models.forEach(m => D.table[g][m].forEach(v => {
      const c = v >= 90 ? "#e7f5ea" : v >= 60 ? "#fff6dd" : "#fdecea";
      h += `<td style="background:${c}">${v}%</td>`;
    }));
    h += `</tr>`;
  });
  $("table").innerHTML = h + `</table>`;
}

function renderRuleTable() {
  const cols = ["全程守规则", "只违规 1 次", "画面坏了", "想象中结束", "平均违规"];
  let h = `<table class="sv"><tr><th>起点</th>`;
  D.models.forEach(m => h += `<th colspan="5">${NAME[m] || m}</th>`);
  h += `</tr><tr><th></th>`;
  D.models.forEach(() => cols.forEach(c => h += `<th>${c}</th>`));
  h += `</tr>`;
  D.groups.forEach(g => {
    h += `<tr><td class="g">${g}</td>`;
    D.models.forEach(m => { const [a, b, c, e, d] = D.rules[g][m];
      const bg = a >= 90 ? "#e7f5ea" : a >= 60 ? "#fff6dd" : "#fdecea";
      h += `<td style="background:${bg}">${a}%</td><td>${b}%</td><td>${c}%</td><td>${e}%</td><td>${d}</td>`; });
    h += `</tr>`;
  });
  $("ruleTable").innerHTML = h + `</table>`;
}

function renderControls() {
  $("modelTabs").innerHTML = "<span>模型：</span>";
  D.models.forEach(m => {
    const b = document.createElement("button"); b.textContent = NAME[m] || m; b.className = m === model ? "on" : "";
    b.onclick = () => { model = m; renderExamples(); show(); renderControls(); }; $("modelTabs").appendChild(b);
  });
}

function renderExamples() {
  const sel = $("example"); sel.innerHTML = "";
  D.examples[group].forEach((e, k) => {
    const m = e.models[model], n = e.actions.length;
    const o = document.createElement("option"); o.value = k;
    o.textContent = `第 ${k + 1} 段（${n} 步）：` + (m.first > n ? "全程正确" : `第 ${m.first} 步出错`);
    sel.appendChild(o);
  });
  sel.value = ex;
  $("groupNote").textContent = D.notes[group] || "";
}

function show() {
  const e = D.examples[group][ex], m = e.models[model], n = e.actions.length;
  t = Math.max(0, Math.min(t, n));
  $("slider").max = n; $("slider").value = t;
  draw($("cTrue"), e.frames[t]);
  draw($("cImag"), m.frames[t], e.frames[t]);
  $("banner").innerHTML = m.first > n
    ? `<div class="banner good">${n} 步全部预测正确</div>`
    : `<div class="banner bad">第 ${m.first} 步第一次出错（之后的输入已经是错的）</div>`;
  let info = `<b>第 ${t} 帧</b>（共 ${n} 步）`;
  if (t > 0) {
    const k = t - 1, rw = e.rewards[k], dn = e.dones[k], prw = m.rewards[k], pdn = m.dones[k];
    const mk = (ok, s) => ok ? s : `<span class="bad">${s}</span>`;
    info += `<br>上一步动作：${ACT[e.actions[k]]}<br>真实：奖励 ${rw}，${dn ? "游戏结束" : "继续"}　｜　模型：` +
            mk(prw === rw, `奖励 ${prw}`) + "，" + mk(pdn === dn, pdn ? "游戏结束" : "继续");
  }
  if (t > 0) { const v = m.rule[t - 1];
    const wrong = D.parts.filter((p, j) => (m.parts[t - 1] >> j) & 1).join("、");
    info += `<br>规则裁判（从模型上一帧出发）：` + (v === 1 ? "符合规则" : v === 0 ? `<span class="bad">违反规则（错在：${wrong}）</span>`
      : v === -3 ? "想象里游戏已结束（模型按规则推出了漏接）" : "画面坏了，无法判断"); }
  if (t < n) info += `<br>这一步要按：<b>${ACT[e.actions[t]]}</b>`;
  $("stepInfo").innerHTML = info;
  const tl = $("timeline"); tl.innerHTML = "";
  m.ok.forEach((ok, k) => {
    const d = document.createElement("div"); d.style.background = ok ? "#43a35a" : "#d9452b";
    if (k + 1 === t) d.className = "cur";
    d.title = `第 ${k + 1} 步：${ok ? "正确" : "有错"}`; d.onclick = () => { t = k + 1; show(); };
    tl.appendChild(d);
  });
  const rl = $("ruleline"); rl.innerHTML = "";
  m.rule.forEach((v, k) => {
    const d = document.createElement("div");
    d.style.background = v === 1 ? "#43a35a" : v === 0 ? "#d9452b" : v === -3 ? "#333" : "#b5b5b5";
    if (k + 1 === t) d.className = "cur";
    d.title = `第 ${k + 1} 步：` + (v === 1 ? "符合规则" : v === 0 ? "违反规则" : v === -3 ? "想象里游戏已结束" : "画面坏了，无法判断");
    d.onclick = () => { t = k + 1; show(); };
    rl.appendChild(d);
  });
}

D.groups.forEach(g => { const o = document.createElement("option"); o.value = o.textContent = g; $("group").appendChild(o); });
$("group").onchange = () => { group = $("group").value; ex = 0; t = 0; renderExamples(); show(); };
$("example").onchange = () => { ex = +$("example").value; t = 0; show(); };
$("slider").oninput = () => { t = +$("slider").value; show(); };
$("prev").onclick = () => { t--; show(); };
$("next").onclick = () => { t++; show(); };
$("jump").onclick = () => { const e = D.examples[group][ex], m = e.models[model]; t = Math.min(m.first, e.actions.length); show(); };
$("play").onclick = () => {
  if (timer) { clearInterval(timer); timer = null; $("play").textContent = "▶ 播放"; return; }
  $("play").textContent = "⏸ 暂停";
  timer = setInterval(() => { const n = D.examples[group][ex].actions.length; if (t >= n) { $("play").click(); return; } t++; show(); }, 400);
};
document.addEventListener("keydown", ev => {
  if (ev.target.tagName === "SELECT") return;
  if (ev.key === "ArrowLeft") $("prev").click(); else if (ev.key === "ArrowRight") $("next").click();
  else if (ev.key === " ") { ev.preventDefault(); $("play").click(); }
});
// 网址末尾 #g<起点编号>-<例子编号>[-<第几帧>]，例：#g5-3 或 #g1-0-12
const h = location.hash.match(/^#g(\d)-(\d+)(?:-(\d+))?$/);
if (h && +h[1] < D.groups.length) { group = D.groups[+h[1]]; ex = Math.min(+h[2], D.examples[group].length - 1);
  $("group").value = group; if (h[3]) t = +h[3]; }
renderTable(); renderRuleTable(); renderControls(); renderExamples(); show();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--val", type=Path, default=Path("data/breakout_val_2f.npz"),
                        help="验证集（带 prev_obs 的版本，两帧模型起点要用上一帧；其余内容和旧版完全一样）")
    parser.add_argument("--models", nargs="+", metavar="名字=路径",
                        default=["卷积·v1去重=outputs/d_cnn_v1d.pt", "卷积·v2去重=outputs/d_cnn_v2d.pt"],
                        help="要对比的模型，按顺序排列；文件不存在的会跳过。"
                             "路径后面加 +argmax = 预测时球只取概率最大的一格")
    parser.add_argument("--horizon", type=int, default=30, help="每段最多推演多少步")
    parser.add_argument("--per-scenario", type=int, default=200, help="每种罕见局面的起点数")
    parser.add_argument("--starts-per-episode", type=int, default=5, help="验证集每局挑几个起点")
    parser.add_argument("--epsilon", type=float, default=0.2, help="罕见局面之后，actor 随机按键的比例")
    parser.add_argument("--seed", type=int, default=123, help="和 wm_probe.py 相同，起始状态才一样")
    parser.add_argument("--html", type=Path, default=Path("outputs/rollout.html"))
    parser.add_argument("--main", default=None, help="网页里按哪个模型挑例子（默认：最后一个）")
    parser.add_argument("--summary-only", action="store_true", help="只打印汇总表，不打印每个模型的详细表")
    parser.add_argument("--save", type=Path, default=None,
                        help="把每一段的结果存成 .npz（给 wm_compare_seeds.py 做多个种子的统计比较）")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {}
    for spec in args.models:
        name, path = spec.split("=", 1)
        argmax = path.endswith("+argmax")  # 路径后面加 +argmax：预测时球只取概率最大的一格（不重训）
        path = path.removesuffix("+argmax")
        if Path(path).exists():
            models[name] = load_model(Path(path), device)
            if argmax:
                models[name] = ArgmaxBall(models[name]).eval()
        else:
            print(f"跳过 {name}：找不到 {path}")

    val = load(args.val)
    if "prev_obs" not in val and any(m.frames == 2 for m in models.values()):
        raise SystemExit(f"{args.val} 里没有上一帧（prev_obs），不能评测两帧输入的模型")
    trajs = episode_trajectories(val, args.starts_per_episode, args.horizon, args.seed)
    trajs += scenario_trajectories(args.per_scenario, args.seed, args.horizon, args.epsilon)
    print(f"共 {len(trajs)} 段，每段最多 {args.horizon} 步")
    results = {name: rollout(model, trajs, device) for name, model in models.items()}
    if not args.summary_only:
        report(trajs, results)
    summary(trajs, results)
    rule_summary(trajs, results)
    if args.save:
        save = {"models": np.array(list(results)), "group": np.array([t["group"] for t in trajs]),
                "first_x": np.array([t.get("first_x", -1) for t in trajs])}
        for k, res in enumerate(results.values()):
            for key in ("first_error", "lengths", "rule"):
                save[f"m{k}_{key}"] = res[key]
        args.save.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save, **save)
        print(f"每段结果 -> {args.save}")
    write_html(trajs, results, args.html, main=args.main)


if __name__ == "__main__":
    main()
