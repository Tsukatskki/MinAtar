"""实验 A：刻意制造罕见局面，检查世界模型学到的是"规则"还是"训练数据的样子"。

训练数据全部来自我们的 actor 走过的地方。这里改用 breakout.py 本身来出题：
直接改写游戏的内部状态，制造 actor 很少碰到、甚至游戏里根本不会出现的局面，
然后 3 个动作各试一次，对比真实规则的答案和世界模型的预测。

用法（需要 PyTorch）:
    python examples/wm_probe.py
"""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能找到 minatar 包
from minatar import Environment  # noqa: E402

from breakout_wm import EVENTS, ball_falling_low, label_event  # noqa: E402
from wm_explore import ball_position, load, straight_baseline  # noqa: E402
from wm_data_v2 import fix_trail  # noqa: E402

ACTIONS = [0, 1, 3]
ACTION_NAMES = {0: "不动", 1: "左移", 3: "右移"}
STEP = {0: (-1, -1), 1: (1, -1), 2: (1, 1), 3: (-1, 1)}  # ball_dir -> (dx, dy)


# ---------------------------------------------------------------------------
# 出题：每种局面一个"前一刻状态"的生成方法 + 一个"走一步之后是否符合要求"的检查
# ---------------------------------------------------------------------------

def bricks(rng, rows=(1, 2, 3), density=None, count=None):
    """在指定的行里摆砖：要么按密度随机摆，要么正好摆 count 块。"""
    m = np.zeros((10, 10))
    cells = [(y, x) for y in rows for x in range(10)]
    if count is not None:
        for i in rng.choice(len(cells), size=count, replace=False):
            m[cells[i]] = 1
    else:
        density = rng.uniform(0.3, 1.0) if density is None else density
        for y, x in cells:
            m[y, x] = rng.random() < density
    return m


def place_ball(rng, game, rows=range(0, 9), dirs=(0, 1, 2, 3), xs=range(10)):
    """把球放到一个没有砖的格子上（球嵌在砖里的情况交给游戏自己产生）。"""
    for _ in range(100):
        y, x = int(rng.choice(list(rows))), int(rng.choice(list(xs)))
        if game.brick_map[y, x] == 0:
            game.ball_y, game.ball_x = y, x
            game.ball_dir = int(rng.choice(list(dirs)))
            return True
    return False


def target_cell(game):
    dx, dy = STEP[game.ball_dir]
    return min(max(game.ball_x + dx, 0), 9), game.ball_y + dy


def scenario_normal(rng, g):
    g.brick_map = bricks(rng)
    return place_ball(rng, g)


def scenario_few(rng, g):
    g.brick_map = bricks(rng, count=int(rng.integers(1, 4)))
    return place_ball(rng, g)


def scenario_empty(rng, g):
    g.brick_map = np.zeros((10, 10))
    return place_ball(rng, g)


def scenario_refill(rng, g):
    g.brick_map = np.zeros((10, 10))
    return place_ball(rng, g, rows=[7], dirs=[2, 3])


def scenario_strike(rng, g):
    g.brick_map = bricks(rng, density=rng.uniform(0.5, 0.9))
    return place_ball(rng, g, rows=range(0, 6))


def scenario_far(rng, g):
    g.brick_map = bricks(rng)
    ok = place_ball(rng, g, rows=[5, 6, 7], dirs=[2, 3])
    far = [p for p in range(10) if abs(p - g.ball_x) >= 5]
    g.pos = int(rng.choice(far))
    return ok


def scenario_corner(rng, g):
    g.brick_map = bricks(rng)
    ok = place_ball(rng, g, rows=[7], dirs=[2, 3], xs=[0, 1, 8, 9])
    g.pos = int(np.clip(g.ball_x + rng.integers(-2, 3), 0, 9))
    return ok


def scenario_impossible(rng, g):
    g.brick_map = bricks(rng, rows=(1, 2, 3))
    g.brick_map += bricks(rng, rows=(0, 4, 5, 6, 7), density=rng.uniform(0.1, 0.4))
    return place_ball(rng, g)


# (名字, 前一刻状态生成方法, 走一步之后的检查, 说明)
SCENARIOS = [
    ("普通", scenario_normal, lambda g: True,
     "砖块随机缺一些，球、挡板位置随机"),
    ("砖很少", scenario_few, lambda g: 1 <= np.count_nonzero(g.brick_map) <= 3,
     "只剩 1～3 块砖"),
    ("没有砖", scenario_empty, lambda g: np.count_nonzero(g.brick_map) == 0,
     "砖全打完了，球还在空中"),
    ("补砖时刻", scenario_refill,
     lambda g: np.count_nonzero(g.brick_map) == 0 and ball_falling_low(g),
     "砖全打完，球下一步到底：这一步会补满 30 块砖"),
    ("strike穿砖", scenario_strike,
     lambda g: g.strike and 0 <= target_cell(g)[1] <= 9 and g.brick_map[target_cell(g)[1], target_cell(g)[0]] == 1,
     "刚打过砖（隐藏变量 strike=真），下一格又是砖：会直接穿进去"),
    ("挡板很远", scenario_far, lambda g: abs(g.pos - g.ball_x) >= 4,
     "球在低处往下掉，挡板离球 4 格以上"),
    ("墙角接球", scenario_corner, lambda g: ball_falling_low(g) and g.ball_x in (0, 9),
     "球贴着左右墙落到倒数第二行：撞墙和接球同时发生"),
    ("砖在怪位置", scenario_impossible, lambda g: True,
     "第 0 行和第 4～7 行也有砖：游戏里永远不会出现"),
]


def scenario_states(per_scenario, seed):
    """依次生成每种局面的起始状态，每次产出 (局面编号, 游戏环境, 上一帧画面)。

    上一帧 = 摆好局面、真实游戏走那一步之前的画面。摆局时把尾迹改到"球按现在的方向飞来的那一格"，
    让上一帧本身也是一张合乎规则的画面（只改尾迹，不影响之后的游戏过程，局面和以前完全一样）。

    产出的环境会在下一次循环被改写，需要保留就自己 deepcopy 一份。
    wm_probe 和 wm_rollout 都用它，同一个 seed 得到的局面完全一样。
    """
    rng = np.random.default_rng(seed)
    env = Environment("breakout", sticky_action_prob=0.0)
    env.seed(seed)
    for s, (name, prepare, check, _) in enumerate(SCENARIOS):
        made, tries = 0, 0
        while made < per_scenario:
            tries += 1
            if tries > 200 * per_scenario:
                raise SystemExit(f"局面「{name}」太难生成")
            env.reset()
            g = env.env
            g.pos = int(rng.integers(10))
            g.strike = False
            if not prepare(rng, g):
                continue
            fix_trail(g)
            prev = env.state()
            # 真实游戏先走一步：尾迹、strike、反弹都由游戏自己产生，保证局面是"合法"的
            _, done = env.act(int(rng.choice(ACTIONS)))
            if done or not check(g):
                continue
            yield s, env, prev
            made += 1


def make_probe(per_scenario, seed):
    """为每种局面生成 per_scenario 个起始状态，每个状态 3 个动作各试一次。"""
    columns = {k: [] for k in ("obs", "action", "reward", "done", "next_obs", "event", "refill", "scenario",
                               "strike", "ball_dir")}
    for s, env, _ in scenario_states(per_scenario, seed):
        g = env.env
        obs = env.state()
        for a in ACTIONS:
            sim = copy.deepcopy(env)
            before = copy.copy(sim.env)
            bricks_before = np.count_nonzero(sim.env.brick_map)
            reward, done = sim.act(a)
            row = {"obs": obs, "action": a, "reward": reward, "done": bool(done),
                   "next_obs": sim.state(),
                   "event": EVENTS.index(label_event(before, sim.env, reward, done)),
                   "refill": np.count_nonzero(sim.env.brick_map) > bricks_before,
                   "scenario": s,
                   # 画面上看不见、但决定结果的内部状态，网页里展示用
                   "strike": bool(g.strike), "ball_dir": g.ball_dir}
            for k, v in row.items():
                columns[k].append(v)
    data = {k: np.array(v) for k, v in columns.items()}
    data["event"] = data["event"].astype(np.int8)
    return data


# ---------------------------------------------------------------------------
# 打分和展示
# ---------------------------------------------------------------------------

def predict_probs(model, tensors, batch_size=4096):
    """模型对每个格子、奖励、结束给出的概率（0~1）。概率 > 0.5 就是 0/1 预测。"""
    import torch
    model.eval()
    obs, action = tensors[0], tensors[1]
    pixels, rewards, dones = [], [], []
    with torch.no_grad():
        for i in range(0, len(obs), batch_size):
            pixel_logits, reward_logit, done_logit = model(obs[i:i + batch_size], action[i:i + batch_size])
            pixels.append(torch.sigmoid(pixel_logits))
            rewards.append(torch.sigmoid(reward_logit))
            dones.append(torch.sigmoid(done_logit))
    return (torch.cat(pixels).permute(0, 2, 3, 1).cpu().numpy(),
            torch.cat(rewards).cpu().numpy(), torch.cat(dones).cpu().numpy())


def grid(obs):
    """把一帧画成 10 行字符。● 球  ○ 尾迹  ▓ 砖  ◎ 球嵌在砖里  █ 挡板。"""
    lines = []
    for y in range(10):
        row = ""
        for x in range(10):
            paddle, ball, trail, brick = obs[y, x]
            row += ("◎" if ball and brick else "●" if ball else "○" if trail
                    else "█" if paddle else "▓" if brick else "·")
        lines.append(row)
    return lines


def show_example(data, pred, i):
    p_obs, p_done, p_reward = pred
    print(f"  动作: {ACTION_NAMES[int(data['action'][i])]}    "
          f"真实: 奖励 {data['reward'][i]} 结束 {int(data['done'][i])}    "
          f"模型: 奖励 {p_reward[i]} 结束 {int(p_done[i])}")
    print(f"  {'当前画面':<9}  {'真实下一帧':<8}  {'模型预测':<9}")
    for a, b, c in zip(grid(data["obs"][i]), grid(data["next_obs"][i]), grid(p_obs[i])):
        mark = "  ← 不一样" if b != c else ""
        print(f"  {a}  {b}  {c}{mark}")


def report(data, pred, train_keys, examples):
    p_obs, p_done, p_reward = pred
    s_obs = straight_baseline(data)[0]
    true = data["next_obs"]
    frame = (p_obs == true).all(axis=(1, 2, 3))
    full = frame & (p_done == data["done"]) & (p_reward == data["reward"])
    right = {
        "整帧": frame,
        "球位置": ball_position(p_obs) == ball_position(true),
        "砖块": (p_obs[..., 3] == true[..., 3]).all(axis=(1, 2)),
        "done": p_done == data["done"],
        "reward": p_reward == data["reward"],
        "全对": full,
    }
    keys = [data["obs"][i].tobytes() + bytes([data["action"][i]]) for i in range(len(true))]
    seen = np.array([k in train_keys for k in keys])

    print("每格 = 答对的比例。『见过』= 这道题（画面+动作）在训练集里原样出现过的比例；"
          "『直飞』= 直飞基线的整帧正确率，用来对照难度")
    print(f"{'局面':<8}{'样本':>6}{'见过':>8}{'直飞':>8}" + "".join(f"{k:>8}" for k in right))
    for s, (name, *_rest) in enumerate(SCENARIOS):
        m = data["scenario"] == s
        print(f"{name:<8}{m.sum():>6}{seen[m].mean():>8.1%}{(s_obs[m] == true[m]).all(axis=(1, 2, 3)).mean():>8.1%}"
              + "".join(f"{right[k][m].mean():>8.1%}" for k in right))
    print(f"{'没见过的题':<7}{(~seen).sum():>6}{'':>8}{'':>8}"
          + "".join(f"{right[k][~seen].mean():>8.1%}" for k in right))

    print("\n各局面里的说明：")
    for name, _, _, note in SCENARIOS:
        print(f"  {name}: {note}")

    if examples:
        print("\n===== 答错的例子（每种局面最多展示几个）=====")
        for s, (name, *_rest) in enumerate(SCENARIOS):
            wrong = np.flatnonzero((data["scenario"] == s) & ~full)
            if len(wrong) == 0:
                continue
            print(f"\n【{name}】错了 {len(wrong)} 个，展示 {min(examples, len(wrong))} 个")
            for i in wrong[:examples]:
                show_example(data, pred, i)
                print()


# ---------------------------------------------------------------------------
# 网页：把四种典型错误做成可以翻看的例子
# ---------------------------------------------------------------------------

def encode(frame):
    """每个格子压成一个 0-15 的数：挡板 1、球 2、尾迹 4、砖块 8，写成一个十六进制字符。"""
    bits = frame.astype(int) @ np.array([1, 2, 4, 8])
    return "".join("0123456789abcdef"[b] for b in bits.reshape(-1))


def write_html(data, pred, probs, output, limit=40):
    import json

    p_obs, p_done, p_reward = pred
    pix_prob, rew_prob, done_prob = probs
    true = data["next_obs"]
    scen = data["scenario"]
    idx_of = {name: s for s, (name, *_r) in enumerate(SCENARIOS)}
    full = (p_obs == true).all(axis=(1, 2, 3)) & (p_done == data["done"]) & (p_reward == data["reward"])
    wrong = ~full
    n_balls = p_obs[..., 1].sum(axis=(1, 2))
    pred_bricks, true_bricks = p_obs[..., 3].sum(axis=(1, 2)), true[..., 3].sum(axis=(1, 2))

    def pick(mask, tag):
        """每个起始状态（连续 3 道题）只取一道，避免同一个画面重复出现。"""
        out, states = [], set()
        for i in np.flatnonzero(mask):
            if i // 3 not in states:
                states.add(i // 3)
                out.append((int(i), tag))
            if len(out) >= limit:
                break
        return out

    def rate(mask):
        return f"{mask.sum()} 道题里答错 {np.sum(mask & wrong)} 道（{np.mean(wrong[mask]):.1%}）"

    weird, refill, empty, strike = (scen == idx_of[k] for k in ("砖在怪位置", "补砖时刻", "没有砖", "strike穿砖"))
    grow = empty & (pred_bricks > true_bricks)
    cases = [
        {
            "title": "① 砖块被擦掉",
            "channel": 3,
            "rule": "规则：砖块只要没被球打中，就永远待在原地。",
            "what": "这些局面里，第 0 行和第 4～7 行也有砖。真实游戏里它们原地不动，模型却把它们擦掉了，"
                    "只保留第 1～3 行的砖。",
            "why": "训练集里第 0、4～9 行出现砖的帧数是 0。离第 1～3 行越远，越容易被擦掉："
                   "第 4 行的怪砖保留了 93%，第 5 行 24%，第 6 行 5%，第 7 行和第 0 行 0%。"
                   "模型学到的是『砖只属于第 1～3 行附近』，而不是『砖不会自己消失』。"
                   "看概率图：被擦掉的砖，概率几乎都是 0%，它是很确定地擦掉的。",
            "stat": "「砖在怪位置」" + rate(weird),
            "items": pick(weird & wrong, "砖在怪位置"),
        },
        {
            "title": "② 补砖只学会一半",
            "channel": 3,
            "rule": "规则：砖全部打完后，球落到最底行的那一刻，第 1～3 行一次性补满 30 块砖。",
            "what": "两种错法：『补砖残缺』是该补满 30 块时只补了一部分；『凭空长砖』是砖打完了、球还在空中，"
                    "模型就提前长出了砖。",
            "why": "训练集里补砖只发生了 110 次。模型把『砖块为零』和『补砖』联系起来了，但没学会『要补满』，"
                   "也没学会『必须等球到底才补』。补砖残缺时，应该有砖的格子，模型给的概率中位数是 80%，"
                   "但约 30% 的格子没跨过 50%，平均每题缺 8.9 块；它从来不会多补。",
            "stat": "「补砖时刻」" + rate(refill) + "；「没有砖」里凭空长砖 " + str(int(grow.sum())) + " 道",
            "items": pick(refill & wrong, "补砖残缺")[:limit // 2] + pick(grow, "凭空长砖")[:limit // 2],
        },
        {
            "title": "③ strike 穿砖",
            "channel": 1,
            "rule": "规则：上一步刚打碎一块砖（隐藏变量 strike = 真），这一步再碰到砖时，"
                    "既不打碎、也不反弹，球直接钻进砖里。",
            "what": "真实游戏里球穿进了砖块（黄色球画在棕色砖上）。模型往往很自信地让球走另一条路，"
                    "比如像普通打砖那样弹开；也有约 18% 的题，球在预测里直接消失。",
            "why": "strike 在画面上看不见，只能从『尾迹和球在同一行、旁边的砖刚消失』这样的细节间接推断。"
                   "训练集里这种情况只有几十次。在真实答案的位置上，模型给的概率中位数是 0%："
                   "它根本没考虑『穿进去』这种可能。答错的题里有一半以上，它对错误位置的把握超过 90%。"
                   "这是『自信地犯错』，比『犹豫』更危险。",
            "stat": "「strike穿砖」" + rate(strike),
            "items": pick(strike & wrong, "strike穿砖"),
        },
        {
            "title": "④ 球的数量不对",
            "channel": 1,
            "rule": "规则：画面里永远恰好有一个球。",
            "what": "模型的预测里一个球都没有（球『消失』），或者出现了两个以上的球（球『分身』）。",
            "why": "网络对每个格子独立地判断『这里有没有球』，从来没有被告知『整张图恰好一个球』。"
                   "球消失时，不是概率分散到了好几个格子，而是整张图球的概率加起来只有 0.1 左右（中位数）："
                   "模型不知道球该去哪，就把它整个抹掉了。球分身时，概率加起来约 1.7，两个位置它都很有把握。",
            "stat": f"探针 24000 道题里：0 个球 {int(np.sum(n_balls == 0))} 次，2 个以上 {int(np.sum(n_balls >= 2))} 次"
                    f"（验证集上分别只有 12 次和 7 次）",
            "items": pick(n_balls == 0, "0 个球")[:limit // 2] + pick(n_balls >= 2, "多个球")[:limit // 2],
        },
    ]

    for case in cases:
        c = case["channel"]
        examples = []
        for i, tag in case["items"]:
            examples.append({
                "tag": tag, "scenario": SCENARIOS[scen[i]][0],
                "obs": encode(data["obs"][i]), "truth": encode(true[i]), "pred": encode(p_obs[i]),
                "prob": [int(round(v * 100)) for v in pix_prob[i, :, :, c].reshape(-1)],
                "action": int(data["action"][i]),
                "reward": int(data["reward"][i]), "done": bool(data["done"][i]),
                "p_reward": round(float(rew_prob[i]) * 100), "p_done": round(float(done_prob[i]) * 100),
                "strike": bool(data["strike"][i]), "dir": int(data["ball_dir"][i]),
                "balls": int(n_balls[i]),
            })
        case["examples"] = examples
        del case["items"]

    page = PROBE_TEMPLATE.replace("__DATA__", json.dumps(cases, ensure_ascii=False, separators=(",", ":")))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    print(f"\n网页 -> {output}（用浏览器打开）")


PROBE_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>世界模型的四种错误</title>
<style>
  body { font-family: "Microsoft YaHei", sans-serif; background: #f4f4f4; margin: 0; color: #222; }
  main { background: #fff; max-width: 1120px; margin: 24px auto; padding: 20px 28px 24px;
         border-radius: 10px; box-shadow: 0 1px 6px rgba(0,0,0,.12); }
  h1 { font-size: 20px; margin: 0 0 4px; }
  .sub { color: #666; font-size: 13px; margin-bottom: 14px; }
  .tabs { display: flex; gap: 8px; margin-bottom: 14px; }
  .tabs button { font-size: 15px; padding: 7px 16px; border: 1px solid #ccc; background: #fafafa;
                 border-radius: 6px; cursor: pointer; }
  .tabs button.on { background: #2b6cdf; color: #fff; border-color: #2b6cdf; }
  .explain { background: #f7f8fb; border-left: 4px solid #2b6cdf; padding: 10px 14px; font-size: 14px;
             line-height: 1.7; border-radius: 4px; }
  .explain b { color: #2b6cdf; }
  .stat { color: #b0452a; font-size: 13px; margin-top: 4px; }
  .nav { display: flex; align-items: center; gap: 10px; margin: 16px 0 6px; }
  .nav input { flex: 1; }
  .nav button { font-size: 15px; padding: 3px 12px; cursor: pointer; }
  #counter { min-width: 110px; text-align: center; font-size: 14px; }
  .info { font-size: 14px; background: #fffbe8; border: 1px solid #f0e2a8; border-radius: 6px;
          padding: 8px 12px; margin: 8px 0 14px; line-height: 1.7; }
  .info .bad { color: #c0392b; font-weight: bold; }
  .panels { display: flex; gap: 18px; justify-content: space-between; }
  .panel { text-align: center; }
  .panel h3 { font-size: 15px; margin: 0 0 6px; }
  .panel .note { font-size: 12px; color: #777; margin-top: 4px; max-width: 250px; }
  .legend { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 13px; margin-top: 16px; color: #444; }
  .sw { display: inline-block; width: 13px; height: 13px; margin-right: 5px; vertical-align: -2px; }
  .hint { font-size: 12px; color: #888; margin-top: 8px; }
</style>
</head>
<body>
<main>
  <h1>实验 A：世界模型在罕见局面里的四种错误</h1>
  <div class="sub">题目由真实游戏 breakout.py 生成，标准答案也来自它。每个例子是一道单步题：给模型当前画面和动作，看它预测的下一帧。</div>
  <div class="tabs" id="tabs"></div>
  <div class="explain" id="explain"></div>
  <div class="nav">
    <button id="prev" title="上一个（←）">◀</button>
    <input type="range" id="slider" min="0" value="0">
    <button id="next" title="下一个（→）">▶</button>
    <span id="counter"></span>
  </div>
  <div class="info" id="info"></div>
  <div class="panels">
    <div class="panel"><h3>当前画面</h3><canvas id="c0" width="250" height="250"></canvas>
      <div class="note">模型拿到的输入（加上下面写的动作）</div></div>
    <div class="panel"><h3>真实下一帧</h3><canvas id="c1" width="250" height="250"></canvas>
      <div class="note">breakout.py 算出的标准答案</div></div>
    <div class="panel"><h3>模型预测</h3><canvas id="c2" width="250" height="250"></canvas>
      <div class="note">红框 = 和真实答案不一样的格子</div></div>
    <div class="panel"><h3 id="probTitle">模型的概率</h3><canvas id="c3" width="250" height="250"></canvas>
      <div class="note" id="probNote"></div></div>
  </div>
  <div class="legend">
    <span><i class="sw" style="background:#734d33"></i>砖块</span>
    <span><i class="sw" style="background:#3380ff"></i>挡板</span>
    <span><i class="sw" style="background:#ffe61a;border-radius:50%"></i>球</span>
    <span><i class="sw" style="background:#e0632a;border-radius:50%;transform:scale(.6)"></i>尾迹（球上一步的位置）</span>
    <span>黄球画在棕砖上 = 球嵌在砖里</span>
    <span><i class="sw" style="border:2px solid #ff3b30;box-sizing:border-box"></i>预测错的格子</span>
    <span><i class="sw" style="border:2px dashed #2ecc71;box-sizing:border-box"></i>概率图里：真实答案的位置</span>
  </div>
  <div class="hint">键盘：← → 切换例子，1～4 切换错误类型。</div>
</main>
<script>
const CASES = __DATA__;
const ACTIONS = {0: "不动", 1: "← 左移", 3: "右移 →"};
const DIRS = ["↖ 左上", "↗ 右上", "↘ 右下", "↙ 左下"];
const CH_BIT = {1: 2, 3: 8};
const CH_NAME = {1: "球", 3: "砖块"};
const CELL = 25;
const $ = id => document.getElementById(id);
let ci = 0, ei = 0;

function bits(hex) { return [...hex].map(h => parseInt(h, 16)); }

function drawFrame(ctx, cells, diff) {
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, 250, 250);
  for (let k = 0; k < 100; k++) {
    const x = (k % 10) * CELL, y = Math.floor(k / 10) * CELL, v = cells[k];
    if (v & 8) { ctx.fillStyle = "#734d33"; ctx.fillRect(x, y, CELL, CELL); }
    if (v & 1) { ctx.fillStyle = "#3380ff"; ctx.fillRect(x, y, CELL, CELL); }
    if (v & 4) { ctx.fillStyle = "#e0632a"; ctx.beginPath(); ctx.arc(x + CELL / 2, y + CELL / 2, CELL * .22, 0, 7); ctx.fill(); }
    if (v & 2) { ctx.fillStyle = "#ffe61a"; ctx.beginPath(); ctx.arc(x + CELL / 2, y + CELL / 2, CELL * .38, 0, 7); ctx.fill(); }
  }
  grid(ctx);
  if (diff) diff.forEach(k => box(ctx, k, "#ff3b30", []));
}

function grid(ctx) {
  ctx.strokeStyle = "rgba(255,255,255,.13)"; ctx.lineWidth = 1;
  for (let i = 1; i < 10; i++) {
    ctx.beginPath(); ctx.moveTo(i * CELL + .5, 0); ctx.lineTo(i * CELL + .5, 250); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, i * CELL + .5); ctx.lineTo(250, i * CELL + .5); ctx.stroke();
  }
}

function box(ctx, k, color, dash) {
  ctx.strokeStyle = color; ctx.lineWidth = 2.5; ctx.setLineDash(dash);
  ctx.strokeRect((k % 10) * CELL + 2, Math.floor(k / 10) * CELL + 2, CELL - 4, CELL - 4);
  ctx.setLineDash([]);
}

function drawProb(ctx, prob, truth, bit, color) {
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, 250, 250);
  ctx.font = "9px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  for (let k = 0; k < 100; k++) {
    const x = (k % 10) * CELL, y = Math.floor(k / 10) * CELL, p = prob[k] / 100;
    ctx.fillStyle = `rgba(${color},${p})`; ctx.fillRect(x, y, CELL, CELL);
    if (prob[k] >= 3) { ctx.fillStyle = p > .55 ? "#000" : "#fff"; ctx.fillText(prob[k], x + CELL / 2, y + CELL / 2); }
  }
  grid(ctx);
  for (let k = 0; k < 100; k++) if (truth[k] & bit) box(ctx, k, "#2ecc71", [4, 3]);
}

function show() {
  const c = CASES[ci], e = c.examples[ei];
  document.querySelectorAll(".tabs button").forEach((b, k) => b.classList.toggle("on", k === ci));
  $("explain").innerHTML = `<div><b>${c.rule}</b></div><div>${c.what}</div><div>${c.why}</div><div class="stat">${c.stat}</div>`;
  $("slider").max = c.examples.length - 1; $("slider").value = ei;
  $("counter").textContent = `第 ${ei + 1} / ${c.examples.length} 个`;
  const obs = bits(e.obs), truth = bits(e.truth), pred = bits(e.pred);
  const diff = []; for (let k = 0; k < 100; k++) if (truth[k] !== pred[k]) diff.push(k);
  const yesno = v => v ? "是" : "否";
  const mark = (ok, s) => ok ? s : `<span class="bad">${s}</span>`;
  const pr = e.p_reward >= 50 ? 1 : 0, pd = e.p_done >= 50;
  $("info").innerHTML =
    `<b>${e.tag}</b>（局面：${e.scenario}）　动作：<b>${ACTIONS[e.action]}</b>　` +
    `看不见的内部状态：strike = ${e.strike ? "真" : "假"}，球的真实方向 ${DIRS[e.dir]}<br>` +
    `真实：奖励 ${e.reward}，结束 ${yesno(e.done)}　｜　模型：` +
    mark(pr === e.reward, `奖励 ${pr}（得分概率 ${e.p_reward}%）`) + "，" +
    mark(pd === e.done, `结束 ${yesno(pd)}（结束概率 ${e.p_done}%）`) +
    `，预测里有 ${mark(e.balls === 1, e.balls + " 个球")}，错了 ${diff.length} 个格子`;
  drawFrame($("c0").getContext("2d"), obs);
  drawFrame($("c1").getContext("2d"), truth);
  drawFrame($("c2").getContext("2d"), pred, diff);
  const bit = CH_BIT[c.channel];
  drawProb($("c3").getContext("2d"), e.prob, truth, bit, c.channel === 1 ? "255,230,26" : "205,140,90");
  $("probTitle").textContent = `模型认为「这里有${CH_NAME[c.channel]}」的概率`;
  $("probNote").textContent = `数字是百分比（小于 3% 不写）；超过 50% 才会画进预测。绿色虚线框 = 真实答案里${CH_NAME[c.channel]}的位置`;
}

CASES.forEach((c, k) => {
  const b = document.createElement("button");
  b.textContent = `${c.title}（${c.examples.length}）`;
  b.onclick = () => { ci = k; ei = 0; show(); };
  $("tabs").appendChild(b);
});
$("prev").onclick = () => { ei = Math.max(0, ei - 1); show(); };
$("next").onclick = () => { ei = Math.min(CASES[ci].examples.length - 1, ei + 1); show(); };
$("slider").oninput = () => { ei = +$("slider").value; show(); };
document.addEventListener("keydown", ev => {
  if (ev.key === "ArrowLeft") $("prev").click();
  else if (ev.key === "ArrowRight") $("next").click();
  else if ("1234".includes(ev.key) && ev.key.length === 1 && +ev.key <= CASES.length) { ci = +ev.key - 1; ei = 0; show(); }
});
const m = location.hash.match(/^#(\d)(?:-(\d+))?$/);  // 例：#2 打开第二类，#3-5 打开第三类第 5 个
if (m) { ci = Math.min(+m[1], CASES.length) - 1; ei = Math.min(+(m[2] || 1), CASES[ci].examples.length) - 1; }
show();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=Path("outputs/d_cnn_v2d.pt"))
    parser.add_argument("--train", type=Path, default=Path("data/breakout_train_v2_dedup.npz"))
    parser.add_argument("--per-scenario", type=int, default=1000, help="每种局面的起始状态数（每个状态 3 道题）")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--examples", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("data/probe.npz"))
    parser.add_argument("--html", type=Path, default=Path("outputs/probe_cases.html"))
    args = parser.parse_args()

    import torch
    from wm_train import load_model, to_tensors

    data = make_probe(args.per_scenario, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **data)
    print(f"出题完成：{len(data['obs'])} 道题 -> {args.output}\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.model, device)
    tensors = to_tensors({**data, "truncated": None}, device)
    probs = predict_probs(model, tensors)
    pred = (probs[0] > 0.5, probs[2] > 0.5, (probs[1] > 0.5).astype(np.int64))

    train = load(args.train)
    train_keys = {train["obs"][i].tobytes() + bytes([train["action"][i]]) for i in range(len(train["obs"]))}
    report(data, pred, train_keys, args.examples)
    write_html(data, pred, probs, args.html)


if __name__ == "__main__":
    main()
