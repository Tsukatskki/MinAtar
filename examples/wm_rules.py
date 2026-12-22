"""实验：世界模型学到的是规则，还是只背下了训练里的画面？

四组对照：
  1. 查表基线（数据库，不是模型）：在训练集里找最像的一道题，把那道题的画面变化照搬过来。卷积模型如果只是在记忆，
     两者成绩应该差不多。
  2. 局部新颖度：撞墙、打砖、接球时，球周围 3x3 的局部组合在训练集里从没出现过，模型还能答对吗？
  3. 反事实动作：球快落地时，同一个画面分别试左、右、不动，结局（接住/漏接）不同，模型能跟着变吗？
  4. 单砖实验室：棋盘上只放一块砖，球从 4 个方向去撞它，逐个位置试；连续预测两步，
     第二步用模型自己的预测当输入，检查反弹后的新方向。

用法（需要 PyTorch；先跑过 wm_probe.py 生成 data/probe.npz，
并用 wm_train.py 分别训练好卷积模型和 MLP 模型）:
    python examples/wm_rules.py
"""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minatar import Environment  # noqa: E402

from wm_explore import EVENTS, ball_position, load  # noqa: E402
from wm_probe import STEP, predict_probs  # noqa: E402
from wm_train import load_model, to_tensors  # noqa: E402

ACTIONS = [0, 1, 3]
ARROWS = ["↖", "↗", "↘", "↙"]


# ---------------------------------------------------------------------------
# 两位考生：卷积世界模型（训练出来的模型），和查表基线（数据库 + 查找规则，没有可训练的参数）
# ---------------------------------------------------------------------------

def cnn_predict(model, data, device):
    pix, rew, done = predict_probs(model, to_tensors({**data, "truncated": None}, device))
    return pix > 0.5, done > 0.5, (rew > 0.5).astype(np.int64)


def knn_predict(train, data, device, chunk=2048):
    """查表基线：在训练集里找动作相同、画面差异格子数最少的那道题，
    把那道题里"哪些格子变了"原样搬到当前画面上；奖励和结束也照抄。"""
    n = len(data["obs"])
    q_all = data["obs"].reshape(n, -1)
    t_all = train["obs"].reshape(len(train["obs"]), -1)
    t_delta = train["obs"] ^ train["next_obs"]
    pred_obs = np.zeros_like(data["obs"])
    pred_done = np.zeros(n, dtype=bool)
    pred_reward = np.zeros(n, dtype=np.int64)
    distance = np.zeros(n, dtype=np.int64)
    for a in ACTIONS:
        ti, qi = np.flatnonzero(train["action"] == a), np.flatnonzero(data["action"] == a)
        T = torch.from_numpy(t_all[ti]).to(device).half()
        t_count = T.sum(dim=1)
        for k in range(0, len(qi), chunk):
            rows = qi[k:k + chunk]
            Q = torch.from_numpy(q_all[rows]).to(device).half()
            # 不同格子数 = |q| + |t| - 2·(q 和 t 都为 1 的格子数)
            dist = Q.sum(dim=1, keepdim=True) + t_count[None] - 2 * (Q @ T.T)
            best = dist.argmin(dim=1)
            j = ti[best.cpu().numpy()]
            distance[rows] = dist.gather(1, best[:, None]).squeeze(1).cpu().numpy().astype(np.int64)
            pred_obs[rows] = data["obs"][rows] ^ t_delta[j]
            pred_done[rows] = train["done"][j]
            pred_reward[rows] = train["reward"][j]
    return (pred_obs, pred_done, pred_reward), distance


# ---------------------------------------------------------------------------
# 打分
# ---------------------------------------------------------------------------

def neighborhood(obs, center_y, center_x):
    """每帧以 (center_y, center_x) 为中心的 3x3 局部（出界的格子用第 5 个通道标成"墙外"）。"""
    n = len(obs)
    padded = np.zeros((n, 12, 12, 5), dtype=bool)
    padded[..., 4] = True
    padded[:, 1:11, 1:11, 4] = False
    padded[:, 1:11, 1:11, :4] = obs
    d = np.arange(-1, 2)
    ys = (center_y + 1)[:, None, None] + d[None, :, None]
    xs = (center_x + 1)[:, None, None] + d[None, None, :]
    return padded[np.arange(n)[:, None, None], ys, xs]


def scores(data, pred):
    """整帧：400 个格子全对，外加奖励和结束。
    局部结果：只看规则直接管的地方：球的新位置、球原来周围 3x3 的砖、奖励、结束。
    （用来避开"远处的砖被擦掉"那类和碰撞规则无关的错误。）"""
    p_obs, p_done, p_reward = pred
    true = data["next_obs"]
    scalars = (p_done == data["done"]) & (p_reward == data["reward"])
    frame = (p_obs == true).all(axis=(1, 2, 3)) & scalars
    b = ball_position(data["obs"])
    by, bx = b // 10, b % 10
    bricks_ok = (neighborhood(p_obs, by, bx)[..., 3] == neighborhood(true, by, bx)[..., 3]).all(axis=(1, 2))
    local = (ball_position(p_obs) == ball_position(true)) & (p_obs[..., 1].sum(axis=(1, 2)) == 1) \
        & bricks_ok & scalars
    return frame, local


def local_key(data):
    """一道题的"局部长相"：球周围 3x3（含挡板、尾迹、砖、墙）+ 动作。碰撞规则只看这么大的范围。"""
    b = ball_position(data["obs"])
    patch = neighborhood(data["obs"], b // 10, b % 10)
    return [patch[i].tobytes() + bytes([data["action"][i]]) for i in range(len(patch))]


def pct(mask, where):
    return f"{mask[where].mean():.1%}" if where.sum() else "-"


# ---------------------------------------------------------------------------
# 四组实验。preds 是 {名字: 预测}，按 查表 → MLP → 卷积 的顺序比较
# ---------------------------------------------------------------------------

def experiment_memorize(sets):
    print("=" * 78)
    print("实验 1：卷积模型 vs 只学到表象的 MLP 模型 vs 查表基线")
    print("=" * 78)
    print("查表基线 = 存下全部训练数据，答题时找最像的一道题，把它的变化照搬过来（是数据库，不是模型）。")
    print("MLP 模型 = 全连接网络，同样的数据和训练方法，但看不出格子之间的位置关系，只能学到像素之间的相关性。")
    for name, data, preds, dist in sets:
        print(f"\n【{name}】{len(data['obs'])} 道题；和训练集里最像的那道题平均差 {dist.mean():.1f} 个格子"
              f"（完全一样的占 {np.mean(dist == 0):.1%}）")
        sc = {k: scores(data, v) for k, v in preds.items()}
        print(f"{'事件':<6}{'样本':>7}" + "".join(f"{k + '·整帧':>10}" for k in preds)
              + "".join(f"{k + '·局部':>10}" for k in preds))
        rows = [(ename, data["event"] == e) for e, ename in enumerate(EVENTS)]
        rows.append(("全部", np.ones(len(data["obs"]), dtype=bool)))
        for ename, m in rows:
            print(f"{ename:<6}{m.sum():>7}" + "".join(f"{pct(sc[k][0], m):>12}" for k in preds)
                  + "".join(f"{pct(sc[k][1], m):>12}" for k in preds))


def experiment_novelty(train, probe, preds):
    print("\n" + "=" * 78)
    print("实验 2：局部组合从没见过的碰撞（探针题）")
    print("=" * 78)
    print("『新组合』= 球周围 3x3 的样子 + 动作，在训练集 11 万道题里一次都没出现过。")
    print("排除『strike穿砖』（看不见的变量）和『砖在怪位置』（远处砖被擦掉）两类局面，"
          "它们出错的原因和碰撞规则本身无关。每格 = 局部结果答对的比例。")
    seen_keys = set(local_key(train))
    novel = np.array([k not in seen_keys for k in local_key(probe)])
    clean = ~np.isin(probe["scenario"], [4, 7])
    local = {k: scores(probe, v)[1] for k, v in preds.items()}
    print(f"{'事件':<6}{'新组合':>7}" + "".join(f"{k + '·新组合':>10}" for k in preds)
          + "".join(f"{k + '·见过':>9}" for k in preds))
    for e, ename in enumerate(EVENTS):
        m = (probe["event"] == e) & clean
        nm = m & novel
        print(f"{ename:<6}{nm.sum():>7}" + "".join(f"{pct(local[k], nm):>13}" for k in preds)
              + "".join(f"{pct(local[k], m & ~novel):>11}" for k in preds))

    # 打砖按球的飞行方向拆开：训练数据里两种方向的数量差别极大
    def going_up(obs):
        return obs[..., 1].any(axis=2).argmax(1) < obs[..., 2].any(axis=2).argmax(1)

    def going_down(obs):
        return obs[..., 1].any(axis=2).argmax(1) > obs[..., 2].any(axis=2).argmax(1)

    t_hit = train["event"] == 2
    print(f"\n训练集里打砖 {t_hit.sum()} 次：球往上飞时打砖 {np.sum(t_hit & going_up(train['obs']))} 次，"
          f"往下飞时打砖只有 {np.sum(t_hit & going_down(train['obs']))} 次。")
    for label, mk in [("往上飞打砖", going_up(probe["obs"])), ("往下飞打砖", going_down(probe["obs"]))]:
        m = (probe["event"] == 2) & clean & mk
        print(f"  探针里{label} {m.sum()} 题，局部结果答对：" + "，".join(f"{k} {pct(local[k], m)}" for k in preds))
    return novel


def experiment_counterfactual(probe, preds):
    print("\n" + "=" * 78)
    print("实验 3：反事实动作——同一个画面，换个动作，结局跟着变吗？")
    print("=" * 78)
    obs = probe["obs"]
    ball_row = obs[..., 1].any(axis=2).argmax(axis=1)
    trail_row = obs[..., 2].any(axis=2).argmax(axis=1)
    falling = (ball_row == 8) & (trail_row == 7)  # 球在倒数第二行往下走：这一步决定接住还是漏接
    # 探针里每个起始状态连续 3 道题，依次是 不动/左/右
    states = np.flatnonzero(falling[::3])
    true_done = probe["done"].reshape(-1, 3)[states]
    keep = true_done.any(axis=1) & ~true_done.all(axis=1)  # 3 个动作里有的接住、有的漏接
    mixed = states[keep]
    print(f"球即将落地的起始状态 {len(states)} 个，其中『换个动作结局就不同』的 {len(mixed)} 个。")
    print("每个状态要答 3 道题。随便猜『接住/漏接』，3 道全对的机会是 1/2 × 1/2 × 1/2 = 12.5%；"
          "永远猜同一个结局是 0%（因为 3 个结局里一定有接住也有漏接）。")
    print(f"{'':<10}{'只看接住/漏接':>14}{'再加球的位置':>14}")
    for name, pred in preds.items():
        outcome = (pred[1] == probe["done"]).reshape(-1, 3)[mixed].all(axis=1)
        local = scores(probe, pred)[1].reshape(-1, 3)[mixed].all(axis=1)
        print(f"{name:<10}{outcome.mean():>16.1%}{local.mean():>16.1%}")

    # 卷积模型错在哪：按局面拆开
    name = list(preds)[-1]
    local = scores(probe, preds[name])[1].reshape(-1, 3)[mixed].all(axis=1)
    scen = probe["scenario"][3 * mixed]
    from wm_probe import SCENARIOS
    print(f"\n{name}模型按局面拆开（3 道全对的比例）：")
    for s in np.unique(scen):
        m = scen == s
        print(f"  {SCENARIOS[s][0]:<8} {m.sum():>4} 个状态：{local[m].mean():.1%}")


def lab_states():
    """单砖实验室：整张图只有一块砖，球沿直线朝它飞来（下一步就会撞上）。"""
    env = Environment("breakout", sticky_action_prob=0.0)
    env.reset()
    states = []
    for row in range(0, 8):
        for col in range(10):
            for d in range(4):
                dx, dy = STEP[d]
                bx, by = col - dx, row - dy  # 撞砖前球所在的格子
                lx, ly = bx - dx, by - dy  # 再往前一格：尾迹
                # 尾迹也不能在第 9 行：真实游戏里球只有漏接、游戏结束时才会到第 9 行
                if not (0 <= bx <= 9 and 0 <= by <= 8 and 0 <= lx <= 9 and 0 <= ly <= 8):
                    continue
                g = env.env
                g.brick_map = np.zeros((10, 10))
                g.brick_map[row, col] = 1
                g.ball_x, g.ball_y, g.ball_dir = bx, by, d
                g.last_x, g.last_y = lx, ly
                g.pos, g.strike, g.terminal = 4, False, False
                states.append(((row, col, d), copy.deepcopy(env)))
    return states


def lab_data():
    """每个单砖状态 × 3 个动作：真实的第 1 步和第 2 步（第 2 步动作是不动）。"""
    cols = {k: [] for k in ("obs", "action", "next_obs", "reward", "done", "next2")}
    meta = []
    for (row, col, d), env in lab_states():
        obs = env.state()
        for a in ACTIONS:
            sim = copy.deepcopy(env)
            reward, done = sim.act(a)
            s1 = sim.state()
            sim.act(0)
            cols["obs"].append(obs)
            cols["action"].append(a)
            cols["next_obs"].append(s1)
            cols["reward"].append(reward)
            cols["done"].append(bool(done))
            cols["next2"].append(sim.state())
            meta.append((row, col, d))
    return {k: np.array(v) for k, v in cols.items()}, np.array(meta)


def lab_rollout(model, data, device):
    """第 1 步用真实画面；第 2 步用模型自己预测的第 1 步画面当输入。"""
    p1, d1, r1 = cnn_predict(model, data, device)
    step1 = (p1 == data["next_obs"]).all(axis=(1, 2, 3)) & (d1 == data["done"]) & (r1 == data["reward"])
    second = {"obs": p1, "action": np.zeros(len(p1), dtype=np.int64),
              "reward": np.zeros(len(p1), dtype=np.int64), "done": np.zeros(len(p1), dtype=bool), "next_obs": p1}
    p2, _, _ = cnn_predict(model, second, device)
    step2 = (p2 == data["next2"]).all(axis=(1, 2, 3))
    return {"p1": p1, "d1": d1, "r1": r1, "p2": p2, "step1": step1, "both": step1 & step2}


def experiment_lab(models, device, html_path):
    print("\n" + "=" * 78)
    print("实验 4：单砖实验室——只有一块砖，球从 4 个方向撞它，连续预测两步")
    print("=" * 78)
    data, meta = lab_data()
    results = {name: lab_rollout(model, data, device) for name, model in models.items()}
    usual = np.isin(meta[:, 0], [1, 2, 3])
    up = np.isin(meta[:, 2], [0, 1])
    print(f"共 {len(meta)} 道题（每道题两步都对才算对）。")
    print(f"{'':<10}{'第1～3行·往上撞':>16}{'第1～3行·往下撞':>16}{'其他行·往上撞':>15}{'其他行·往下撞':>15}")
    for name, r in results.items():
        cells = [r["both"][usual & up], r["both"][usual & ~up], r["both"][~usual & up], r["both"][~usual & ~up]]
        print(f"{name:<10}" + "".join(f"{c.mean():>17.1%}" for c in cells))
    print("\n按砖所在的行（只看球往上飞、从下方撞砖）：")
    print("      " + "".join(f"{name:>10}" for name in results))
    for row in range(8):
        m = (meta[:, 0] == row) & up
        if m.any():
            print(f"第{row}行" + "".join(f"{r['both'][m].mean():>12.0%}" for r in results.values()))
    write_lab_html(data, meta, results, html_path)


# ---------------------------------------------------------------------------
# 单砖实验室网页
# ---------------------------------------------------------------------------

def encode(frame):
    bits = frame.astype(int) @ np.array([1, 2, 4, 8])
    return "".join("0123456789abcdef"[b] for b in bits.reshape(-1))


def write_lab_html(data, meta, results, output):
    import json
    states = []
    for k in range(0, len(meta), 3):  # 每个状态连续 3 道题：不动、左、右
        row, col, d = (int(v) for v in meta[k])
        entry = {"row": row, "col": col, "dir": d, "obs": encode(data["obs"][k]), "actions": []}
        for j in range(3):
            i = k + j
            act = {"a": int(data["action"][i]), "t1": encode(data["next_obs"][i]), "t2": encode(data["next2"][i]),
                   "reward": int(data["reward"][i]), "done": bool(data["done"][i]), "models": {}}
            for name, r in results.items():
                act["models"][name] = {"p1": encode(r["p1"][i]), "p2": encode(r["p2"][i]),
                                       "reward": int(r["r1"][i]), "done": bool(r["d1"][i]),
                                       "ok1": bool(r["step1"][i]), "ok": bool(r["both"][i])}
            entry["actions"].append(act)
        states.append(entry)
    page = LAB_TEMPLATE.replace("__DATA__", json.dumps({"models": list(results), "states": states},
                                                       ensure_ascii=False, separators=(",", ":")))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    print(f"\n网页 -> {output}（用浏览器打开）")


LAB_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>单砖实验室</title>
<style>
  body { font-family: "Microsoft YaHei", sans-serif; background: #f4f4f4; margin: 0; color: #222; }
  main { background: #fff; max-width: 1180px; margin: 24px auto; padding: 20px 28px 24px;
         border-radius: 10px; box-shadow: 0 1px 6px rgba(0,0,0,.12); }
  h1 { font-size: 20px; margin: 0 0 6px; }
  h2 { font-size: 16px; margin: 22px 0 8px; }
  .explain { background: #f7f8fb; border-left: 4px solid #2b6cdf; padding: 10px 14px; font-size: 14px;
             line-height: 1.7; border-radius: 4px; }
  .tabs { display: flex; gap: 8px; margin: 14px 0 6px; align-items: center; }
  .tabs button { font-size: 15px; padding: 6px 16px; border: 1px solid #ccc; background: #fafafa;
                 border-radius: 6px; cursor: pointer; }
  .tabs button.on { background: #2b6cdf; color: #fff; border-color: #2b6cdf; }
  .maps { display: flex; gap: 22px; flex-wrap: wrap; }
  .map h3 { font-size: 14px; margin: 0 0 4px; text-align: center; }
  .map .sub { font-size: 12px; color: #777; text-align: center; margin-bottom: 4px; }
  table.hm { border-collapse: collapse; }
  table.hm td { width: 22px; height: 22px; text-align: center; font-size: 12px; border: 1px solid #fff;
                cursor: pointer; color: #fff; font-weight: bold; }
  table.hm td.na { background: #eee; cursor: default; }
  table.hm td.sel { outline: 3px solid #111; outline-offset: -2px; }
  table.hm th { font-size: 11px; color: #888; font-weight: normal; padding-right: 4px; }
  .detail { margin-top: 10px; }
  .info { font-size: 14px; background: #fffbe8; border: 1px solid #f0e2a8; border-radius: 6px;
          padding: 8px 12px; margin-bottom: 10px; line-height: 1.6; }
  .actrow { display: flex; align-items: flex-start; gap: 12px; margin: 8px 0 14px; }
  .actname { width: 74px; font-size: 14px; padding-top: 70px; font-weight: bold; }
  .cell { text-align: center; font-size: 12px; color: #555; }
  .cell canvas { display: block; margin-bottom: 3px; }
  .verdict { font-size: 13px; padding-top: 64px; width: 120px; }
  .ok { color: #1e8e3e; font-weight: bold; } .bad { color: #c0392b; font-weight: bold; }
  .legend { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 13px; color: #444; margin-top: 8px; }
  .sw { display: inline-block; width: 13px; height: 13px; margin-right: 5px; vertical-align: -2px; }
  .sep { width: 10px; }
</style>
</head>
<body>
<main>
  <h1>单砖实验室：模型学到撞砖反弹的规则了吗？</h1>
  <div class="explain">
    整张图<b>只放一块砖</b>，让球沿直线朝它飞来，下一步就会撞上。砖放在每个位置、球从 4 个方向各撞一次，每次把 3 个动作都试一遍。<br>
    <b>第 1 步</b>：给模型真实画面，看它能不能预测出撞砖：砖消失、得 1 分、球回到原来那一行。<br>
    <b>第 2 步</b>：把模型<b>自己预测的第 1 步画面</b>喂回去，再预测一步，看球是否朝反弹后的新方向飞出。两步都对才算对。<br>
    训练数据里没有『只剩一块孤零零的砖』这种局面；砖也只在第 1～3 行出现过；球往下飞时打砖只有 24 次（往上飞时有 8,875 次）。<br>
    第 7 行没有『从下往上撞』的题：那需要尾迹在第 9 行，真实游戏里不可能出现。
  </div>

  <div class="tabs"><span>选择模型：</span><span id="modelTabs"></span></div>
  <h2>总览：每格是"砖放在这里"，数字 = 3 个动作里两步都答对的个数（点任意一格看详情）</h2>
  <div class="maps" id="maps"></div>
  <div class="legend">
    <span><i class="sw" style="background:#1e8e3e"></i>3 个动作全对</span>
    <span><i class="sw" style="background:#8bc34a"></i>对 2 个</span>
    <span><i class="sw" style="background:#f0a030"></i>对 1 个</span>
    <span><i class="sw" style="background:#d9452b"></i>全错</span>
    <span><i class="sw" style="background:#eee"></i>球无法从这个方向撞到这一格</span>
  </div>

  <h2 id="detailTitle">详情</h2>
  <div class="detail" id="detail"></div>
  <div class="legend">
    <span><i class="sw" style="background:#734d33"></i>砖块</span>
    <span><i class="sw" style="background:#3380ff"></i>挡板</span>
    <span><i class="sw" style="background:#ffe61a;border-radius:50%"></i>球</span>
    <span><i class="sw" style="background:#e0632a;border-radius:50%;transform:scale(.6)"></i>尾迹</span>
    <span><i class="sw" style="border:2px solid #ff3b30;box-sizing:border-box"></i>和真实答案不一样的格子</span>
  </div>
</main>
<script>
const DATA = __DATA__;
const ARROW = ["↖", "↗", "↘", "↙"];
const DIRNAME = ["往左上飞（从右下方撞砖）", "往右上飞（从左下方撞砖）", "往右下飞（从左上方撞砖）", "往左下飞（从右上方撞砖）"];
const ACT = {0: "不动", 1: "← 左移", 3: "右移 →"};
const COLORS = ["#d9452b", "#f0a030", "#8bc34a", "#1e8e3e"];
const $ = id => document.getElementById(id);
let model = DATA.models.includes("卷积") ? "卷积" : DATA.models[0], sel = null;

const index = {};
DATA.states.forEach((s, k) => index[`${s.row},${s.col},${s.dir}`] = k);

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
  if (r) {
    ctx.strokeStyle = "#ff3b30"; ctx.lineWidth = 2;
    for (let k = 0; k < 100; k++) if (r[k] !== cells[k]) ctx.strokeRect((k % 10) * C + 2, Math.floor(k / 10) * C + 2, C - 4, C - 4);
  }
}

function canvasCell(hex, ref, label) {
  const div = document.createElement("div"); div.className = "cell";
  const c = document.createElement("canvas"); c.width = c.height = 150;
  draw(c, hex, ref); div.appendChild(c);
  div.appendChild(document.createTextNode(label));
  return div;
}

function renderTabs() {
  $("modelTabs").innerHTML = "";
  DATA.models.forEach(m => {
    const b = document.createElement("button");
    b.textContent = {"MLP": "MLP 模型（只能学表象）", "卷积": "卷积模型（有坐标通道）",
                     "卷积无坐标": "卷积模型（无坐标通道）"}[m] || m;
    b.className = m === model ? "on" : "";
    b.onclick = () => { model = m; render(); };
    $("modelTabs").appendChild(b);
  });
}

function renderMaps() {
  $("maps").innerHTML = "";
  for (let d = 0; d < 4; d++) {
    const wrap = document.createElement("div"); wrap.className = "map";
    let total = 0, good = 0;
    const t = document.createElement("table"); t.className = "hm";
    const head = document.createElement("tr"); head.appendChild(document.createElement("th"));
    for (let c = 0; c < 10; c++) { const th = document.createElement("th"); th.textContent = c; head.appendChild(th); }
    t.appendChild(head);
    for (let row = 0; row < 8; row++) {
      const tr = document.createElement("tr");
      const th = document.createElement("th"); th.textContent = `第${row}行`; tr.appendChild(th);
      for (let col = 0; col < 10; col++) {
        const td = document.createElement("td"), k = index[`${row},${col},${d}`];
        if (k === undefined) { td.className = "na"; }
        else {
          const n = DATA.states[k].actions.filter(a => a.models[model].ok).length;
          total += 3; good += n;
          td.textContent = n; td.style.background = COLORS[n];
          if (sel === k) td.className = "sel";
          td.onclick = () => { sel = k; render(); };
        }
        tr.appendChild(td);
      }
      t.appendChild(tr);
    }
    wrap.innerHTML = `<h3>球${ARROW[d]} ${DIRNAME[d]}</h3><div class="sub">两步都对：${good}/${total}（${(100 * good / total).toFixed(0)}%）</div>`;
    wrap.appendChild(t);
    $("maps").appendChild(wrap);
  }
}

function renderDetail() {
  const box = $("detail"); box.innerHTML = "";
  if (sel === null) { box.textContent = "点上面任意一格查看。"; return; }
  const s = DATA.states[sel];
  $("detailTitle").textContent = `详情：砖在第 ${s.row} 行第 ${s.col} 列，球${ARROW[s.dir]} ${DIRNAME[s.dir]}（${model === "MLP" ? "MLP 模型" : model + "模型"}）`;
  const info = document.createElement("div"); info.className = "info";
  info.innerHTML = "每一行是一个动作。从左到右：当前画面 → 真实第 1 步 / 模型第 1 步 → 真实第 2 步 / 模型第 2 步。" +
    "第 2 步的动作都是『不动』，模型第 2 步的输入是它<b>自己预测</b>的第 1 步。";
  box.appendChild(info);
  s.actions.forEach(a => {
    const m = a.models[model], row = document.createElement("div"); row.className = "actrow";
    const name = document.createElement("div"); name.className = "actname"; name.textContent = ACT[a.a]; row.appendChild(name);
    row.appendChild(canvasCell(s.obs, null, "当前画面"));
    const sep1 = document.createElement("div"); sep1.className = "sep"; row.appendChild(sep1);
    row.appendChild(canvasCell(a.t1, null, `真实第 1 步（奖励 ${a.reward}${a.done ? "，结束" : ""}）`));
    row.appendChild(canvasCell(m.p1, a.t1, `模型第 1 步（奖励 ${m.reward}${m.done ? "，结束" : ""}）`));
    const sep2 = document.createElement("div"); sep2.className = "sep"; row.appendChild(sep2);
    row.appendChild(canvasCell(a.t2, null, "真实第 2 步"));
    row.appendChild(canvasCell(m.p2, a.t2, "模型第 2 步"));
    const v = document.createElement("div"); v.className = "verdict";
    v.innerHTML = `第 1 步：${m.ok1 ? '<span class="ok">对</span>' : '<span class="bad">错</span>'}<br>` +
                  `两步：${m.ok ? '<span class="ok">都对</span>' : '<span class="bad">有错</span>'}`;
    row.appendChild(v);
    box.appendChild(row);
  });
}

function render() { renderTabs(); renderMaps(); renderDetail(); }
// 网址末尾：#m<模型编号>-<行>-<列>-<方向>，例：#m0-2-4-1 = 第 0 个模型（MLP），砖在第 2 行第 4 列，球往右上飞
const h = location.hash.match(/^#m(\d)-(\d+)-(\d+)-(\d)$/);
if (h) { if (+h[1] < DATA.models.length) model = DATA.models[+h[1]];
         const k = index[`${h[2]},${h[3]},${h[4]}`]; if (k !== undefined) sel = k; }
if (sel === null) sel = index["2,4,1"] ?? 0;
render();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cnn", type=Path, default=Path("outputs/wm_cnn.pt"))
    parser.add_argument("--mlp", type=Path, default=Path("outputs/wm_mlp.pt"))
    parser.add_argument("--cnn-nocoord", type=Path, default=Path("outputs/wm_cnn_nocoord.pt"),
                        help="不加坐标通道的卷积模型（文件不存在就跳过）")
    parser.add_argument("--train", type=Path, default=Path("data/breakout_train.npz"))
    parser.add_argument("--val", type=Path, default=Path("data/breakout_val.npz"))
    parser.add_argument("--probe", type=Path, default=Path("data/probe.npz"))
    parser.add_argument("--html", type=Path, default=Path("outputs/brick_lab.html"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {"MLP": load_model(args.mlp, device), "卷积": load_model(args.cnn, device)}
    if args.cnn_nocoord.exists():
        models["卷积无坐标"] = load_model(args.cnn_nocoord, device)
    train, val, probe = load(args.train), load(args.val), load(args.probe)

    sets = []
    for name, data in [("验证集：和训练数据同分布", val), ("探针题：刻意制造的罕见局面", probe)]:
        knn, dist = knn_predict(train, data, device)
        preds = {"查表": knn, **{k: cnn_predict(m, data, device) for k, m in models.items()}}
        sets.append((name, data, preds, dist))
    experiment_memorize(sets)
    probe_preds = sets[1][2]
    experiment_novelty(train, probe, probe_preds)
    experiment_counterfactual(probe, probe_preds)
    experiment_lab(models, device, args.html)


if __name__ == "__main__":
    main()
