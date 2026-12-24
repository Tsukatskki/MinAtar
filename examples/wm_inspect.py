"""细看模型"第一次出错"的那一步：挑有代表性的例子，做成网页并排对比。

多步想象里，第一次出错之前模型的输入都是真实画面，所以这一步最干净：
输入完全正确，错误只能来自模型自己。网页里每个例子并排画出
  上一帧 | 当前帧 | 真实的下一帧 | 模型预测的下一帧 | 模型认为每格"有砖"的概率
并标出错的格子（砖被擦掉 / 凭空多出 / 球放错格）。

顶部还有一张统计：「砖在怪位置」里，第一次出错时被改错的砖都在哪一行、离球多远。

用法（需要 PyTorch）:
    python examples/wm_inspect.py
    python examples/wm_inspect.py --models F0=outputs/f_cnn_2f.pt F1=outputs/f_cnn_2f_s1.pt
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wm_explore import load  # noqa: E402
from wm_oracle import judge, outcomes  # noqa: E402
from wm_probe import encode, predict_probs  # noqa: E402
from wm_rollout import episode_trajectories, rollout, scenario_trajectories, true_event  # noqa: E402
from wm_train import ArgmaxBall, load_model  # noqa: E402

ACTIONS = [0, 1, 3]
ACTION_NAME = {0: "不动", 1: "左", 3: "右"}
ARROW = {0: "↖", 1: "↗", 2: "↘", 3: "↙"}
ODD_ROWS = {0, 4, 5, 6, 7, 8, 9}  # 标准开局里砖只会出现在第 1~3 行


def hidden_at(traj, k):
    """真实过程第 k 步（从 0 数）开始时，规则裁判推出的隐藏状态（方向, strike）的集合。"""
    hidden = traj.get("hidden0")
    for j in range(k):
        _, hidden = judge(traj["frames"][j], traj["actions"][j], traj["frames"][j + 1],
                          traj["rewards"][j], traj["dones"][j], hidden)
    return hidden


def ball_cell(frame):
    cells = np.argwhere(frame[..., 1])
    return tuple(int(v) for v in cells[0]) if len(cells) == 1 else None


def first_error_cases(name, model, trajs, res, device):
    """每个出错段落的第一次出错：输入、真实答案、模型预测、错在哪些格子。"""
    cases, inputs = [], []
    for i, t in enumerate(trajs):
        if res["first_error"][i] > res["lengths"][i]:
            continue
        k = int(res["first_error"][i]) - 1
        prev = t["prev0"] if k == 0 else t["frames"][k - 1]
        cur, true, pred = t["frames"][k], t["frames"][k + 1], res["imagined"][i, k]
        a = int(t["actions"][k])
        hidden = hidden_at(t, k)
        near = {c for c in (ball_cell(cur), ball_cell(true)) if c}

        def far(y, x):
            return all(max(abs(y - by), abs(x - bx)) > 1 for by, bx in near)

        bricks = []
        for y, x in np.argwhere(true[..., 3] != pred[..., 3]):
            bricks.append({"y": int(y), "x": int(x), "kind": "擦掉" if true[y, x, 3] else "多出",
                           "far": far(y, x), "odd": int(y) in ODD_ROWS})
        outs = outcomes(cur, a, None) or {}
        key = (np.ascontiguousarray(pred, dtype=bool).tobytes(), int(res["reward"][i, k]), bool(res["done"][i, k]))
        cases.append({
            "model": name, "group": t["group"], "seg": i, "step": k + 1, "action": ACTION_NAME[a],
            "event": true_event(t, k),
            "hidden": " / ".join(f"{ARROW[d]}{' strike' if s else ''}" for d, s in sorted(hidden)) if hidden else "未知",
            "first_x": t.get("first_x", -1),
            "frames": [encode(prev), encode(cur), encode(true), encode(pred)],
            "bricks": bricks,
            "ball_wrong": ball_cell(true) != ball_cell(pred),
            "reward": [int(t["rewards"][k]), int(res["reward"][i, k])],
            "done": [bool(t["dones"][k]), bool(res["done"][i, k])],
            "one_frame_legal": key in outs,
        })
        inputs.append((np.concatenate([prev, cur], axis=-1) if getattr(model, "frames", 1) == 2 else cur, a))
    if inputs:  # 模型对每格的概率（砖块通道不受 +argmax 影响）
        obs = torch.from_numpy(np.stack([x for x, _ in inputs])).permute(0, 3, 1, 2).float().to(device)
        act = torch.from_numpy(np.searchsorted(ACTIONS, [a for _, a in inputs])).to(device)
        pix, rew, done = predict_probs(model, [obs, act])
        for c, p in zip(cases, pix):
            c["brick_prob"] = [round(float(v), 2) for v in p[..., 3].reshape(-1)]
            for b in c["bricks"]:
                b["p"] = round(float(p[b["y"], b["x"], 3]), 3)
    return cases


def pick_diverse(cases, n, key):
    """挑 n 个例子：先让 key 各不相同（覆盖不同情况），不够再按顺序补。"""
    chosen, seen = [], set()
    for c in cases:
        if key(c) not in seen:
            seen.add(key(c))
            chosen.append(c)
        if len(chosen) == n:
            return chosen
    rest = [c for c in cases if c not in chosen]
    return chosen + rest[:n - len(chosen)]


def weird_stats(cases):
    """「砖在怪位置」第一次出错时被改错的砖：按行、按擦掉/多出、按离球远近统计。"""
    rows = {y: {"擦掉": 0, "多出": 0, "远": 0} for y in range(10)}
    only_odd = far_only = 0
    with_brick = [c for c in cases if c["bricks"]]
    for c in with_brick:
        for b in c["bricks"]:
            rows[b["y"]][b["kind"]] += 1
            rows[b["y"]]["远"] += b["far"]
        only_odd += all(b["odd"] for b in c["bricks"])
        far_only += all(b["far"] for b in c["bricks"])
    events = {}
    for c in cases:
        events[c["event"]] = events.get(c["event"], 0) + 1
    return {"rows": rows, "n": len(cases), "with_brick": len(with_brick), "only_odd": only_odd,
            "far_only": far_only, "events": events,
            "ball_wrong": sum(c["ball_wrong"] for c in cases)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--val", type=Path, default=Path("data/breakout_val_2f.npz"))
    parser.add_argument("--models", nargs="+", metavar="名字=路径",
                        default=["F0=outputs/f_cnn_2f.pt", "F1=outputs/f_cnn_2f_s1.pt", "F2=outputs/f_cnn_2f_s2.pt"],
                        help="要看的模型（预测时球都只取概率最大的一格）；「砖在怪位置」的例子只从第一个模型里挑")
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--per-scenario", type=int, default=200)
    parser.add_argument("--starts-per-episode", type=int, default=5)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--html", type=Path, default=Path("outputs/inspect_errors.html"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    trajs = episode_trajectories(load(args.val), args.starts_per_episode, args.horizon, args.seed)
    trajs += scenario_trajectories(args.per_scenario, args.seed, args.horizon, args.epsilon)
    all_cases = []
    for spec in args.models:
        name, path = spec.split("=", 1)
        model = load_model(Path(path), device)
        res = rollout(ArgmaxBall(model).eval(), trajs, device)
        all_cases += first_error_cases(name, model, trajs, res, device)
        print(f"{name}: {int((res['first_error'] <= res['lengths']).sum())} 段出错")

    first = args.models[0].split("=", 1)[0]
    weird_all = [c for c in all_cases if c["group"] == "砖在怪位置"]
    weird = [c for c in weird_all if c["model"] == first]
    row_of = lambda c: (c["bricks"][0]["y"], c["bricks"][0]["kind"]) if c["bricks"] else (-1, "")  # noqa: E731
    sections = [
        {"title": "怪位置的砖·球没碰到砖", "note": "真实游戏里这一步球只是在飞（没打砖、没撞墙），砖块一块都不该变。"
                                         "按被改错的那一行、擦掉还是多出，挑不同的情况。",
         "cases": pick_diverse([c for c in weird if c["event"] == "直飞" and c["bricks"]], 10, row_of)},
        {"title": "怪位置的砖·球打到砖", "note": "这一步真实游戏里打到砖或穿进砖。",
         "cases": pick_diverse([c for c in weird if c["event"] in ("打砖", "穿砖")], 6, row_of)},
        {"title": "怪位置的砖·撞墙/接球/漏接", "note": "其它事件的那一步出错。",
         "cases": pick_diverse([c for c in weird if c["event"] in ("撞墙/顶", "接球", "漏接")], 6,
                               lambda c: c["event"])},
        {"title": "strike 穿砖的错误（全部）", "note": "三个种子在 strike 穿砖局面里的全部第一次出错。"
                                              "训练数据里的穿砖摆局只摆在左半边（0~4 列）。",
         "cases": [c for c in all_cases if c["group"] == "strike穿砖"]},
        {"title": "其它起点剩下的错误（全部）", "note": "除了怪位置和穿砖之外，三个种子剩下的全部第一次出错。",
         "cases": [c for c in all_cases if c["group"] not in ("砖在怪位置", "strike穿砖")]},
    ]
    stats = {name: weird_stats([c for c in weird_all if c["model"] == name])
             for name in dict.fromkeys(c["model"] for c in weird_all)}
    for name, s in stats.items():
        print(f"{name} 砖在怪位置：{s['n']} 段出错，其中错在砖块 {s['with_brick']}，"
              f"错的砖全在怪位置的行 {s['only_odd']}，错的砖全离球很远 {s['far_only']}，球放错 {s['ball_wrong']}")
    payload = {"sections": sections, "stats": stats, "first": first}
    page = TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text(page, encoding="utf-8")
    print(f"网页 -> {args.html}")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>第一次出错的那一步</title>
<style>
  body { font-family: "Microsoft YaHei", sans-serif; background: #f4f4f4; margin: 0; color: #222; }
  main { background: #fff; max-width: 1240px; margin: 24px auto; padding: 20px 28px 28px;
         border-radius: 10px; box-shadow: 0 1px 6px rgba(0,0,0,.12); }
  h1 { font-size: 20px; margin: 0 0 6px; }
  h2 { font-size: 16px; margin: 22px 0 8px; }
  .explain { background: #f7f8fb; border-left: 4px solid #2b6cdf; padding: 10px 14px; font-size: 14px;
             line-height: 1.75; border-radius: 4px; }
  table.st { border-collapse: collapse; font-size: 13px; margin-top: 6px; }
  table.st th, table.st td { border: 1px solid #e3e3e3; padding: 3px 9px; text-align: center; }
  table.st th { background: #f6f6f6; font-weight: normal; }
  table.st td.odd { background: #fff3e6; }
  .tabs { margin: 18px 0 6px; }
  .tabs button { font-size: 14px; padding: 5px 13px; border: 1px solid #ccc; background: #fafafa;
                 border-radius: 6px; cursor: pointer; margin: 0 6px 6px 0; }
  .tabs button.on { background: #2b6cdf; color: #fff; border-color: #2b6cdf; }
  .note { font-size: 13px; color: #555; margin: 4px 0 10px; }
  .case { border: 1px solid #e6e6e6; border-radius: 8px; padding: 10px 14px 12px; margin: 12px 0; }
  .case .head { font-size: 14px; margin-bottom: 8px; }
  .case .head b { margin-right: 10px; }
  .tag { display: inline-block; font-size: 12px; padding: 1px 7px; border-radius: 10px; margin-right: 6px;
         background: #eef1f6; color: #333; }
  .tag.warn { background: #fdecea; color: #b3261e; } .tag.ok { background: #e7f5ea; color: #1e7b34; }
  .panels { display: flex; gap: 14px; flex-wrap: wrap; }
  .panel { text-align: center; font-size: 13px; color: #444; }
  .desc { font-size: 13.5px; line-height: 1.7; margin-top: 6px; }
  .legend { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 13px; color: #444; margin-top: 10px; }
  .sw { display: inline-block; width: 13px; height: 13px; margin-right: 5px; vertical-align: -2px; }
</style>
</head>
<body>
<main>
  <h1>第一次出错的那一步</h1>
  <div class="explain">
    多步想象里，模型第一次和真实游戏不一样的那一步。<b>这一步之前模型都是对的，所以它的输入（上一帧、当前帧）就是真实画面</b>，
    错误只能来自模型自己。每个例子的标题里写着是哪个模型，预测时球都只取概率最大的一格。<br>
    每个例子五张图：<b>上一帧 · 当前帧</b>（模型的输入）→ <b>真实的下一帧</b> vs <b>模型预测</b>，
    最后一张是模型认为每格"有砖"的概率（越深越确定有砖，数字只标在不太确定或出错的格子上）。
    出错的格子画框：<span style="color:#e0262d">红框 = 真实有砖、模型擦掉了</span>，
    <span style="color:#8a2be2">紫框 = 真实没砖、模型多画了</span>，<span style="color:#00a0a0">青框 = 球放错格</span>。
    行号、列号从 0 开始，第 0 行在最上面。
  </div>
  <div class="legend">
    <span><i class="sw" style="background:#734d33"></i>砖块</span>
    <span><i class="sw" style="background:#3380ff"></i>挡板</span>
    <span><i class="sw" style="background:#ffe61a;border-radius:50%"></i>球</span>
    <span><i class="sw" style="background:#e0632a;border-radius:50%;transform:scale(.6)"></i>尾迹（球上一步的位置）</span>
    <span><i class="sw" style="background:#fff3e6;border:1px solid #f0c890"></i>怪位置的行（标准开局里砖只在第 1~3 行）</span>
  </div>

  <h2>「砖在怪位置」：第一次出错时，被改错的砖在哪里？</h2>
  <div id="stats"></div>

  <div class="tabs" id="tabs"></div>
  <div class="note" id="note"></div>
  <div id="cases"></div>
</main>
<script>
const D = __DATA__;
const C = 20, PAD = 14;

function cells(s) { return [...s].map(ch => parseInt(ch, 16)); }

function draw(canvas, code, marks, probs) {
  const ctx = canvas.getContext("2d");
  canvas.width = PAD + 10 * C + 2; canvas.height = PAD + 10 * C + 2;
  ctx.font = "10px sans-serif"; ctx.fillStyle = "#999"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  for (let i = 0; i < 10; i++) {
    ctx.fillText(i, PAD + i * C + C / 2, PAD / 2);
    ctx.fillText(i, PAD / 2, PAD + i * C + C / 2);
  }
  for (let y = 0; y < 10; y++) for (let x = 0; x < 10; x++) {
    const px = PAD + x * C, py = PAD + y * C;
    ctx.fillStyle = [0,4,5,6,7].includes(y) ? "#fff3e6" : "#fafafa";
    ctx.fillRect(px, py, C, C);
    ctx.strokeStyle = "#eee"; ctx.lineWidth = 1; ctx.strokeRect(px + .5, py + .5, C - 1, C - 1);
  }
  if (probs) {
    for (let y = 0; y < 10; y++) for (let x = 0; x < 10; x++) {
      const p = probs[y * 10 + x], px = PAD + x * C, py = PAD + y * C;
      ctx.fillStyle = `rgba(115,77,51,${p})`; ctx.fillRect(px, py, C, C);
      if ((p > 0.02 && p < 0.98) || (marks || []).some(m => m.y === y && m.x === x)) {
        ctx.fillStyle = p > 0.5 ? "#fff" : "#000"; ctx.font = "9px sans-serif";
        ctx.fillText(p.toFixed(2).replace(/^0/, ""), px + C / 2, py + C / 2);
      }
    }
  } else {
    const v = cells(code);
    for (let i = 0; i < 100; i++) {
      const px = PAD + (i % 10) * C, py = PAD + Math.floor(i / 10) * C, b = v[i];
      if (b & 8) { ctx.fillStyle = "#734d33"; ctx.fillRect(px, py, C, C); }
      if (b & 1) { ctx.fillStyle = "#3380ff"; ctx.fillRect(px, py, C, C); }
      if (b & 4) { ctx.fillStyle = "#e0632a"; ctx.beginPath(); ctx.arc(px + C/2, py + C/2, C * .22, 0, 7); ctx.fill(); }
      if (b & 2) { ctx.fillStyle = "#ffe61a"; ctx.beginPath(); ctx.arc(px + C/2, py + C/2, C * .38, 0, 7); ctx.fill(); }
    }
  }
  for (const m of marks || []) {
    ctx.strokeStyle = m.color; ctx.lineWidth = 2.5;
    ctx.strokeRect(PAD + m.x * C + 1.5, PAD + m.y * C + 1.5, C - 3, C - 3);
  }
}

function ballOf(code) { const i = cells(code).findIndex(b => b & 2); return i < 0 ? null : {y: Math.floor(i / 10), x: i % 10}; }

function panel(title, code, marks, probs) {
  const d = document.createElement("div"); d.className = "panel";
  const c = document.createElement("canvas"); draw(c, code, marks, probs);
  d.append(c, Object.assign(document.createElement("div"), {textContent: title}));
  return d;
}

function caseBox(c) {
  const box = document.createElement("div"); box.className = "case";
  const marks = c.bricks.map(b => ({y: b.y, x: b.x, color: b.kind === "擦掉" ? "#e0262d" : "#8a2be2"}));
  const tb = ballOf(c.frames[2]), pb = ballOf(c.frames[3]);
  if (c.ball_wrong) { if (tb) marks.push({...tb, color: "#00a0a0"}); if (pb) marks.push({...pb, color: "#00a0a0"}); }
  const tags = [];
  tags.push(`<span class="tag">真实事件：${c.event}</span>`);
  if (c.bricks.length) tags.push(`<span class="tag warn">砖块错 ${c.bricks.length} 格</span>`);
  if (c.ball_wrong) tags.push(`<span class="tag warn">球放错格</span>`);
  if (c.reward[0] !== c.reward[1]) tags.push(`<span class="tag warn">奖励 真实${c.reward[0]} 预测${c.reward[1]}</span>`);
  if (c.done[0] !== c.done[1]) tags.push(`<span class="tag warn">结束 真实${c.done[0] ? "是" : "否"} 预测${c.done[1] ? "是" : "否"}</span>`);
  tags.push(c.one_frame_legal ? `<span class="tag ok">只看当前帧时，这个预测是规则允许的结果之一</span>`
                              : `<span class="tag">只看当前帧也不合规则</span>`);
  box.innerHTML = `<div class="head"><b>${c.model} · ${c.group}${c.group === "strike穿砖" ? (c.first_x < 5 ? "（左半边）" : "（右半边）") : ""}</b>
    第 ${c.step} 步 · 按键：${c.action} · 隐藏状态：${c.hidden}　${tags.join("")}</div>`;
  const ps = document.createElement("div"); ps.className = "panels";
  ps.append(panel("上一帧（输入）", c.frames[0]), panel("当前帧（输入）", c.frames[1]),
            panel("真实的下一帧", c.frames[2], marks), panel("模型预测", c.frames[3], marks),
            panel("模型：每格有砖的概率", null, marks.filter(m => m.color !== "#00a0a0"), c.brick_prob));
  box.append(ps);
  if (c.bricks.length) {
    const lines = c.bricks.map(b => `第 ${b.y} 行第 ${b.x} 列：${b.kind === "擦掉" ? "真实有砖，模型擦掉了" : "真实没砖，模型多画了"}`
      + `（模型给的有砖概率 ${b.p}；${b.far ? "离球 2 格以上，球根本碰不到" : "就在球旁边"}${b.odd ? "；在怪位置的行" : ""}）`);
    box.append(Object.assign(document.createElement("div"), {className: "desc", innerHTML: lines.join("<br>")}));
  }
  return box;
}

function stats() {
  const el = document.getElementById("stats"), names = Object.keys(D.stats);
  let h = `<table class="st"><tr><th>模型</th><th>出错段落</th><th>错在砖块</th><th>错的砖全在怪位置的行</th>
           <th>错的砖全离球 2 格以上</th><th>球放错格</th><th>第一次出错时真实事件</th></tr>`;
  for (const n of names) {
    const s = D.stats[n];
    h += `<tr><td>${n}</td><td>${s.n}</td><td>${s.with_brick}</td><td>${s.only_odd}</td><td>${s.far_only}</td><td>${s.ball_wrong}</td>
          <td>${Object.entries(s.events).map(([k, v]) => k + " " + v).join("，")}</td></tr>`;
  }
  h += `</table><div class="note" style="margin-top:10px">被改错的砖按行统计（三个种子加起来；橙色 = 怪位置的行）：</div>
        <table class="st"><tr><th>行</th>${[...Array(10).keys()].map(y => `<th>${y}</th>`).join("")}</tr>`;
  for (const k of ["擦掉", "多出", "远"]) {
    h += `<tr><td>${k === "远" ? "其中离球 2 格以上" : k}</td>` + [...Array(10).keys()].map(y => {
      const v = names.reduce((a, n) => a + D.stats[n].rows[y][k], 0);
      return `<td class="${[0,4,5,6,7].includes(y) ? "odd" : ""}">${v}</td>`;
    }).join("") + "</tr>";
  }
  el.innerHTML = h + "</table>";
}

function show(i) {
  document.querySelectorAll("#tabs button").forEach((b, j) => b.classList.toggle("on", i === j));
  const s = D.sections[i];
  document.getElementById("note").textContent = s.note + `（${s.cases.length} 个例子）`;
  const box = document.getElementById("cases"); box.innerHTML = "";
  s.cases.forEach(c => box.append(caseBox(c)));
}

stats();
D.sections.forEach((s, i) => {
  const b = document.createElement("button"); b.textContent = `${s.title}（${s.cases.length}）`;
  b.onclick = () => show(i); document.getElementById("tabs").append(b);
});
show(0);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
