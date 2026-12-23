"""多步想象测试（rollout）：让模型连续推演，每一步只吃自己上一步的预测。

单步测试里，模型每一步都能拿到真实画面，猜错了下一步也会被纠正。真正使用世界模型时
（做规划、在想象里训练 actor），没有人纠正它：一个像素的错误会被当成事实继续推演。

两类起点：
  - 正常对局：验证集各局里随机挑起点，动作用那一局里 actor 实际按过的键；
  - 8 种罕见局面：和 wm_probe.py 完全相同的起始状态（同一个 seed），之后由采集数据用的
    actor 在真实游戏里接着玩，得到标准答案；模型用同样的动作序列自己推演。

这是以后所有实验的标准评测：每个新模型都加进 --models，和旧模型在同样的起点上并排比较。

用法（需要 PyTorch）:
    python examples/wm_rollout.py
    python examples/wm_rollout.py --models 卷积=outputs/wm_cnn.pt 新模型=outputs/wm_new.pt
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
from wm_train import load_model  # noqa: E402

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
    for s, env in scenario_states(per_scenario, seed):
        sim = copy.deepcopy(env)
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
        trajs.append({"group": SCENARIOS[s][0], "frames": np.array(frames), "actions": np.array(actions),
                      "rewards": np.array(rewards), "dones": np.array(dones)})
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
            trajs.append({"group": "正常对局", "frames": frames, "actions": data["action"][steps],
                          "rewards": data["reward"][steps], "dones": data["done"][steps]})
    return trajs


# ---------------------------------------------------------------------------
# 模型自己推演
# ---------------------------------------------------------------------------

def rollout(model, trajs, device):
    """所有段落一起推演：第 0 帧用真实画面，之后每一步的输入都是模型上一步的预测。"""
    n = len(trajs)
    lengths = np.array([len(t["actions"]) for t in trajs])
    horizon = lengths.max()
    current = np.stack([t["frames"][0] for t in trajs])
    imagined = np.zeros((n, horizon, 10, 10, 4), dtype=bool)
    p_reward = np.zeros((n, horizon), dtype=np.int64)
    p_done = np.zeros((n, horizon), dtype=bool)
    step_ok = np.zeros((n, horizon), dtype=bool)  # 这一步的预测（画面+奖励+结束）完全正确
    ball_ok = np.zeros((n, horizon), dtype=bool)  # 这一步预测的球位置正确（不管之前错没错）
    for t in range(horizon):
        alive = np.flatnonzero(lengths > t)
        obs_t = torch.from_numpy(current[alive]).permute(0, 3, 1, 2).float().to(device)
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
        current[alive] = pred  # 关键：下一步的输入是模型自己的预测
    # 第一次出错是第几步（从 1 开始数）；全程没错就记为段落长度 + 1
    first_error = np.array([np.flatnonzero(~step_ok[i, :lengths[i]])[0] + 1
                            if (~step_ok[i, :lengths[i]]).any() else lengths[i] + 1 for i in range(n)])
    return {"imagined": imagined, "reward": p_reward, "done": p_done, "step_ok": step_ok,
            "ball_ok": ball_ok, "first_error": first_error, "lengths": lengths}


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------

def survival(res, mask, k):
    """前 k 步（段落比 k 短就看全程）都没出错的比例。"""
    need = np.minimum(k, res["lengths"][mask])
    return np.mean(res["first_error"][mask] > need)


def report(trajs, results):
    groups = ["正常对局"] + [name for name, *_ in SCENARIOS]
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
        for g, m in [("正常对局", group_of == "正常对局"), ("罕见局面", group_of != "正常对局")]:
            cells = []
            for k in [1, 5, 10, 20, 30]:
                alive = m & (res["lengths"] >= k)
                cells.append(f"{res['ball_ok'][alive, k - 1].mean():>9.0%}" if alive.any() else f"{'-':>9}")
            print(f"{name:<10}{g:<8}" + "".join(cells))


# ---------------------------------------------------------------------------
# 网页：真实过程和模型的想象并排播放
# ---------------------------------------------------------------------------

def write_html(trajs, results, output, per_group=12):
    main = "卷积" if "卷积" in results else list(results)[0]
    groups = ["正常对局"] + [name for name, *_ in SCENARIOS]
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
                    "first": int(res["first_error"][i]),
                }
            items.append(item)
        examples[g] = items

    table = {}
    for g in groups:
        m = group_of == g
        table[g] = {name: [round(100 * survival(res, m, k)) for k in CHECKPOINTS] for name, res in results.items()}

    payload = {"models": list(results), "main": main, "groups": groups, "checkpoints": CHECKPOINTS,
               "table": table, "examples": examples,
               "notes": {name: note for name, _, _, note in SCENARIOS} | {"正常对局": "验证集里正常玩的一段，随机挑起点"}}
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
    "正常对局"取自验证集；其余 8 种起点和罕见局面测试（实验 A）完全相同，之后由采集数据用的 actor 在真实游戏里接着玩，作为标准答案。
  </div>

  <h2>总览：前 k 步全部预测正确的比例</h2>
  <div id="table"></div>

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
      <div class="note">每一步的预测：绿 = 完全正确，红 = 有错（点击跳转）</div>
      <div class="timeline" id="timeline"></div>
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
  if (t < n) info += `<br>这一步要按：<b>${ACT[e.actions[t]]}</b>`;
  $("stepInfo").innerHTML = info;
  const tl = $("timeline"); tl.innerHTML = "";
  m.ok.forEach((ok, k) => {
    const d = document.createElement("div"); d.style.background = ok ? "#43a35a" : "#d9452b";
    if (k + 1 === t) d.className = "cur";
    d.title = `第 ${k + 1} 步：${ok ? "正确" : "有错"}`; d.onclick = () => { t = k + 1; show(); };
    tl.appendChild(d);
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
renderTable(); renderControls(); renderExamples(); show();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--val", type=Path, default=Path("data/breakout_val.npz"))
    parser.add_argument("--models", nargs="+", metavar="名字=路径",
                        default=["MLP=outputs/wm_mlp.pt", "卷积=outputs/wm_cnn.pt",
                                 "卷积无坐标=outputs/wm_cnn_nocoord.pt"],
                        help="要对比的模型，按顺序排列；文件不存在的会跳过")
    parser.add_argument("--horizon", type=int, default=30, help="每段最多推演多少步")
    parser.add_argument("--per-scenario", type=int, default=200, help="每种罕见局面的起点数")
    parser.add_argument("--starts-per-episode", type=int, default=5, help="验证集每局挑几个起点")
    parser.add_argument("--epsilon", type=float, default=0.2, help="罕见局面之后，actor 随机按键的比例")
    parser.add_argument("--seed", type=int, default=123, help="和 wm_probe.py 相同，起始状态才一样")
    parser.add_argument("--html", type=Path, default=Path("outputs/rollout.html"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {}
    for spec in args.models:
        name, path = spec.split("=", 1)
        if Path(path).exists():
            models[name] = load_model(Path(path), device)
        else:
            print(f"跳过 {name}：找不到 {path}")

    trajs = episode_trajectories(load(args.val), args.starts_per_episode, args.horizon, args.seed)
    trajs += scenario_trajectories(args.per_scenario, args.seed, args.horizon, args.epsilon)
    print(f"共 {len(trajs)} 段，每段最多 {args.horizon} 步")
    results = {name: rollout(model, trajs, device) for name, model in models.items()}
    report(trajs, results)
    write_html(trajs, results, args.html)


if __name__ == "__main__":
    main()
