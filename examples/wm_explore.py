"""看懂 Breakout 数据，并评估手写基线（复制帧、直飞）。

用法:
    python examples/wm_explore.py html data/breakout_val.npz
    python examples/wm_explore.py gif data/breakout_val.npz
    python examples/wm_explore.py show data/breakout_val.npz
    python examples/wm_explore.py baseline data/breakout_val.npz
    python examples/wm_explore.py baseline data/breakout_val.npz --model straight
"""

import argparse
from pathlib import Path

import numpy as np

# 通道含义，见 minatar/environments/breakout.py
CHANNELS = ["paddle", "ball", "trail", "brick"]
ACTION_NAMES = {0: "stay", 1: "left", 3: "right"}

# 画图时每个通道的颜色 (RGB)。后画的会盖住先画的，所以球放在最后。
DRAW_ORDER = [
    (3, (0.45, 0.30, 0.20)),  # brick: 棕色
    (2, (0.80, 0.30, 0.10)),  # trail: 暗橙，表示球上一步的位置
    (0, (0.20, 0.50, 1.00)),  # paddle: 蓝色
    (1, (1.00, 0.90, 0.10)),  # ball: 黄色
]


def load(path):
    data = np.load(path)
    return {k: data[k] for k in data.files}


# ---------------------------------------------------------------------------
# 第 0 步：可视化
# ---------------------------------------------------------------------------

def to_rgb(obs):
    """把 10x10x4 的布尔画面转成 10x10x3 的彩色图片。"""
    img = np.zeros((10, 10, 3))
    for channel, color in DRAW_ORDER:
        img[obs[:, :, channel]] = color
    return img


def show(data, episode, max_steps, output):
    import matplotlib
    matplotlib.use("Agg")  # 只保存图片，不弹窗
    from matplotlib import pyplot as plt

    idx = np.flatnonzero(data["episode"] == episode)[:max_steps]
    if len(idx) == 0:
        raise SystemExit(f"episode {episode} 不存在")

    # 每一行是一条转移：obs | next_obs | 发生变化的格子
    fig, axes = plt.subplots(len(idx), 3, figsize=(6, 2 * len(idx)), squeeze=False)
    for row, i in enumerate(idx):
        obs, next_obs = data["obs"][i], data["next_obs"][i]
        changed = (obs != next_obs).any(axis=2)  # 哪些格子在任何通道上变了
        panels = [
            (to_rgb(obs), f"t={row}  obs"),
            (to_rgb(next_obs),
             f"action={ACTION_NAMES[int(data['action'][i])]}  "
             f"r={data['reward'][i]}  done={bool(data['done'][i])}"),
            (changed, f"changed cells: {changed.sum()}"),
        ]
        for ax, (img, title) in zip(axes[row], panels):
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="none")
            ax.set_title(title, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=120)
    print(f"episode {episode} 的前 {len(idx)} 步 -> {output}")


ACTION_LABELS = {0: "不动", 1: "← 左移", 3: "右移 →"}
LEGEND = [("挡板", 0), ("球", 1), ("尾迹 (球上一步的位置)", 2), ("砖块", 3)]


def gif(data, episode, output, ms_per_step):
    """把一整局游戏做成动画：每一帧是一步，标题写着这一步要执行的动作。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    from PIL import Image

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    if episode is None:  # 默认挑最长的一局，内容最丰富
        episode = int(np.bincount(data["episode"]).argmax())
    idx = np.flatnonzero(data["episode"] == episode)
    if len(idx) == 0:
        raise SystemExit(f"episode {episode} 不存在")
    colors = dict(DRAW_ORDER)

    def render(obs, title, subtitle):
        fig, ax = plt.subplots(figsize=(4.2, 5.0))
        ax.imshow(to_rgb(obs), interpolation="none")
        # 画出格子线，方便数格子
        ax.set_xticks(np.arange(-0.5, 10), minor=True)
        ax.set_yticks(np.arange(-0.5, 10), minor=True)
        ax.grid(which="minor", color=(0.25, 0.25, 0.25), linewidth=0.5)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel(subtitle, fontsize=11)
        fig.legend(handles=[Patch(color=colors[c], label=name) for name, c in LEGEND],
                   loc="lower center", ncol=2, fontsize=9, frameon=False)
        fig.subplots_adjust(bottom=0.2)
        fig.canvas.draw()
        img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        plt.close(fig)
        return img

    frames, durations, score = [], [], 0
    for step, i in enumerate(idx):
        action = int(data["action"][i])
        frames.append(render(data["obs"][i], f"第 {step} 步   得分 {score}",
                             f"actor 选择：{ACTION_LABELS[action]}"))
        durations.append(ms_per_step)
        score += int(data["reward"][i])
    # 最后一帧：游戏结束后的画面，停留久一点
    last = idx[-1]
    frames.append(render(data["next_obs"][last], f"第 {len(idx)} 步   得分 {score}",
                         "球掉到底了：游戏结束" if data["done"][last] else ""))
    durations.append(ms_per_step * 5)

    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(output, save_all=True, append_images=frames[1:],
                   duration=durations, loop=0)
    print(f"episode {episode}，共 {len(idx)} 步 -> {output}")


def html(data, output):
    """生成一个独立的网页播放器：可拖动进度条，逐步前进/后退，切换不同的局。"""
    import json

    def encode(frame):
        # 每个格子压成一个 0-15 的数：挡板 1、球 2、尾迹 4、砖块 8，再写成一个十六进制字符
        bits = frame.astype(int) @ np.array([1, 2, 4, 8])
        return "".join("0123456789abcdef"[b] for b in bits.reshape(-1))

    def ball_row(frame, channel):
        return int(frame[:, :, channel].any(axis=1).argmax())

    episodes = []
    for ep in np.unique(data["episode"]):
        idx = np.flatnonzero(data["episode"] == ep)
        frames = [encode(data["obs"][i]) for i in idx] + [encode(data["next_obs"][idx[-1]])]
        # 接球：球在倒数第二行、正往下走（尾迹在上一行），而这一步之后游戏没结束
        catches = [k for k, i in enumerate(idx)
                   if ball_row(data["obs"][i], 1) == 8 and ball_row(data["obs"][i], 2) == 7
                   and not data["done"][i]]
        episodes.append({
            "id": int(ep),
            "frames": frames,
            "actions": [int(a) for a in data["action"][idx]],
            "rewards": [int(r) for r in data["reward"][idx]],
            "done": bool(data["done"][idx[-1]]),
            "catches": catches,
        })

    page = HTML_TEMPLATE.replace("__DATA__", json.dumps(episodes, separators=(",", ":")))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    print(f"{len(episodes)} 局 -> {output}（用浏览器打开）")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>Breakout 回放</title>
<style>
  body { font-family: "Microsoft YaHei", sans-serif; background: #f4f4f4; margin: 0;
         display: flex; justify-content: center; }
  main { background: #fff; padding: 20px 28px; margin: 24px; border-radius: 10px;
         box-shadow: 0 1px 6px rgba(0,0,0,.12); width: 400px; }
  h1 { font-size: 18px; margin: 0 0 12px; }
  .row { display: flex; align-items: center; gap: 8px; margin: 10px 0; }
  canvas { display: block; margin: 0 auto; }
  #status { font-size: 16px; text-align: center; margin: 10px 0 2px; }
  #detail { font-size: 14px; text-align: center; color: #555; min-height: 20px; }
  .track { position: relative; width: 100%; }
  #slider { width: 100%; margin: 0; }
  #marks { position: relative; height: 10px; margin: 0 7px; }
  .mark { position: absolute; width: 4px; height: 10px; margin-left: -2px; border-radius: 2px; }
  button { font-size: 15px; padding: 3px 10px; cursor: pointer; }
  .legend { display: grid; grid-template-columns: 1fr 1fr; gap: 4px 12px; font-size: 13px; margin-top: 12px; }
  .sw { display: inline-block; width: 12px; height: 12px; margin-right: 6px; vertical-align: -1px; }
  .hint { font-size: 12px; color: #888; margin-top: 10px; }
</style>
</head>
<body>
<main>
  <h1>Breakout 回放</h1>
  <div class="row">选择一局：<select id="episode"></select></div>
  <canvas id="board" width="361" height="361"></canvas>
  <div id="status"></div>
  <div id="detail"></div>
  <div class="track">
    <input type="range" id="slider" min="0" value="0">
    <div id="marks"></div>
  </div>
  <div class="row" style="justify-content:center">
    <button id="first" title="第一步">⏮</button>
    <button id="prev" title="上一步（←）">◀</button>
    <button id="play" title="播放 / 暂停（空格）">▶ 播放</button>
    <button id="next" title="下一步（→）">▶</button>
    <button id="last" title="最后一步">⏭</button>
    <select id="speed">
      <option value="800">慢</option><option value="400" selected>中</option><option value="150">快</option>
    </select>
  </div>
  <div class="legend">
    <span><i class="sw" style="background:#3380ff"></i>挡板</span>
    <span><i class="sw" style="background:#ffe61a"></i>球</span>
    <span><i class="sw" style="background:#cc4d1a"></i>尾迹（球上一步的位置）</span>
    <span><i class="sw" style="background:#734d33"></i>砖块</span>
    <span><i class="sw" style="background:#2e9e44"></i>进度条：打掉砖块</span>
    <span><i class="sw" style="background:#3380ff"></i>进度条：接住球</span>
  </div>
  <div class="hint">键盘：← → 逐步，空格 播放 / 暂停。画面是"这一步开始时"的样子，下面写着 actor 这一步选的动作。</div>
</main>
<script>
const EPISODES = __DATA__;
const ACTIONS = {0: "不动", 1: "← 左移", 3: "右移 →"};
// 优先级从高到低：球 > 挡板 > 尾迹 > 砖块（和 GIF 里的画法一致）
const LAYERS = [[2, "#ffe61a"], [1, "#3380ff"], [4, "#cc4d1a"], [8, "#734d33"]];
const CELL = 36;

const $ = id => document.getElementById(id);
const ctx = $("board").getContext("2d");
let ep = null, t = 0, timer = null;

EPISODES.forEach((e, k) => {
  const opt = document.createElement("option");
  opt.value = k;
  opt.textContent = `第 ${e.id} 局（${e.actions.length} 步，得分 ${e.rewards.reduce((a, b) => a + b, 0)}）`;
  $("episode").appendChild(opt);
});

function draw() {
  const frame = ep.frames[t];
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, 361, 361);
  for (let i = 0; i < 100; i++) {
    const bits = parseInt(frame[i], 16);
    const layer = LAYERS.find(([b]) => bits & b);
    if (layer) {
      ctx.fillStyle = layer[1];
      ctx.fillRect((i % 10) * CELL, Math.floor(i / 10) * CELL, CELL, CELL);
    }
  }
  ctx.strokeStyle = "#444";
  ctx.lineWidth = 1;
  for (let k = 0; k <= 10; k++) {
    ctx.beginPath(); ctx.moveTo(k * CELL + 0.5, 0); ctx.lineTo(k * CELL + 0.5, 361); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, k * CELL + 0.5); ctx.lineTo(361, k * CELL + 0.5); ctx.stroke();
  }

  const n = ep.actions.length;
  const score = ep.rewards.slice(0, t).reduce((a, b) => a + b, 0);
  $("status").textContent = `第 ${t} 步 / 共 ${n} 步　　得分 ${score}`;
  if (t < n) {
    let note = `actor 这一步选择：${ACTIONS[ep.actions[t]]}`;
    if (ep.rewards[t] > 0) note += "（结果：打掉一块砖 +1）";
    if (ep.catches.includes(t)) note += "（结果：接住球）";
    $("detail").textContent = note;
  } else {
    $("detail").textContent = ep.done ? "球掉到底了：游戏结束" : "";
  }
  $("slider").value = t;
}

function selectEpisode(k) {
  ep = EPISODES[k];
  t = 0;
  const n = ep.actions.length;
  $("slider").max = n;
  const marks = $("marks");
  marks.innerHTML = "";
  const addMark = (step, color) => {
    const m = document.createElement("div");
    m.className = "mark";
    m.style.left = (step / n * 100) + "%";
    m.style.background = color;
    marks.appendChild(m);
  };
  ep.rewards.forEach((r, s) => { if (r > 0) addMark(s, "#2e9e44"); });
  ep.catches.forEach(s => addMark(s, "#3380ff"));
  stop();
  draw();
}

function go(step) { t = Math.max(0, Math.min(ep.actions.length, step)); draw(); }
function stop() { clearInterval(timer); timer = null; $("play").textContent = "▶ 播放"; }
function play() {
  if (t >= ep.actions.length) go(0);
  $("play").textContent = "⏸ 暂停";
  timer = setInterval(() => {
    if (t >= ep.actions.length) stop(); else go(t + 1);
  }, Number($("speed").value));
}

$("episode").onchange = e => selectEpisode(Number(e.target.value));
$("slider").oninput = e => { stop(); go(Number(e.target.value)); };
$("first").onclick = () => { stop(); go(0); };
$("prev").onclick = () => { stop(); go(t - 1); };
$("next").onclick = () => { stop(); go(t + 1); };
$("last").onclick = () => { stop(); go(ep.actions.length); };
$("play").onclick = () => timer ? stop() : play();
$("speed").onchange = () => { if (timer) { stop(); play(); } };
document.addEventListener("keydown", e => {
  if (e.target.tagName === "SELECT") return;
  if (e.key === "ArrowLeft") { stop(); go(t - 1); e.preventDefault(); }
  else if (e.key === "ArrowRight") { stop(); go(t + 1); e.preventDefault(); }
  else if (e.key === " ") { timer ? stop() : play(); e.preventDefault(); }
});

// 默认打开最长的一局
let longest = 0;
EPISODES.forEach((e, k) => { if (e.actions.length > EPISODES[longest].actions.length) longest = k; });
$("episode").value = longest;
selectEpisode(longest);
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# 第 1 步：评分工具
# ---------------------------------------------------------------------------

# 和 breakout_wm.py 里的 EVENTS 顺序一致：数据里 event 字段存的是这个列表的下标
EVENTS = ["直飞", "撞墙", "打砖", "接球", "漏接"]


def ball_position(frames):
    """每帧里球所在格子的扁平下标 (y*10+x)。预测里没有球时 argmax 会给 0，算作猜错。"""
    return frames[:, :, :, 1].reshape(len(frames), -1).argmax(axis=1)


def partial_direction(obs):
    """球和尾迹在同一行或同一列：只看这一帧，方向的某个分量看不出来（刚反弹过，或刚开局）。"""
    ball = ball_position(obs)
    trail = obs[:, :, :, 2].reshape(len(obs), -1).argmax(axis=1)
    return (ball // 10 == trail // 10) | (ball % 10 == trail % 10)


def situations(data):
    """把样本按"发生了什么"分组。分组可以重叠，比如补砖那一步同时也是接球。"""
    groups = {"全部": np.ones(len(data["obs"]), dtype=bool)}
    if "event" in data:
        for i, name in enumerate(EVENTS):
            groups[name] = data["event"] == i
        groups["补砖"] = data["refill"]
    next_obs = data["next_obs"]
    groups["球砖重叠"] = (next_obs[..., 1] & next_obs[..., 3]).any(axis=(1, 2))
    groups["方向不全"] = partial_direction(data["obs"])
    return groups


def evaluate(pred_obs, pred_done, pred_reward, data):
    """给任意一个"模型"的预测打分。之后训练的神经网络也用这个函数评估。

    只看一个总分会被骗：大部分像素和大部分步骤都很"无聊"。所以先给总览，
    再按情况分组，看模型在每一类难题上各答对多少。
    """
    true_obs = data["next_obs"]
    changed = data["obs"] != true_obs  # 真正发生变化的像素

    print(f"样本数: {len(true_obs)}")
    print(f"像素准确率 (全部):        {np.mean(pred_obs == true_obs):.2%}")
    for c, name in enumerate(CHANNELS):
        acc = np.mean(pred_obs[..., c] == true_obs[..., c])
        print(f"  通道 {name:<7}:            {acc:.2%}")
    print(f"变化像素占比:             {changed.mean():.2%}")
    print(f"变化像素里预测对的比例:   {np.mean(pred_obs[changed] == true_obs[changed]):.2%}")

    # 每个样本、每一项是否答对
    right = {
        "球位置": ball_position(pred_obs) == ball_position(true_obs),
        "挡板": (pred_obs[..., 0] == true_obs[..., 0]).all(axis=(1, 2)),
        "砖块": (pred_obs[..., 3] == true_obs[..., 3]).all(axis=(1, 2)),
        "整帧": (pred_obs == true_obs).all(axis=(1, 2, 3)),
        "done": pred_done == data["done"],
        "reward": pred_reward == data["reward"],
    }
    print()
    print("按情况分组（每格 = 这一组里答对的样本比例；挡板/砖块/整帧要求整张图完全一样）")
    header = f"{'情况':<6}{'样本数':>8}" + "".join(f"{k:>9}" for k in right)
    print(header)
    for name, mask in situations(data).items():
        n = mask.sum()
        if n == 0:
            continue
        cells = "".join(f"{right[k][mask].mean():>9.1%}" for k in right)
        print(f"{name:<6}{n:>8}{cells}")
    return right


# ---------------------------------------------------------------------------
# 第 2 步：两条"及格线"
# ---------------------------------------------------------------------------

def copy_baseline(data):
    """复制帧基线（手写规则，不是模型）：下一帧 = 当前帧，永远不结束，永远没奖励。完全不看动作。"""
    pred_obs = data["obs"].copy()
    pred_done = np.zeros_like(data["done"])
    pred_reward = np.zeros_like(data["reward"])
    return pred_obs, pred_done, pred_reward


def straight_baseline(data):
    """直飞基线（手写规则，不是模型）：挡板按动作走，球沿 尾迹→球 的方向再走一格。

    它不知道墙、砖、挡板会让球反弹，也不知道游戏会结束、会得分。
    球和尾迹在同一行（或同一列）时，那个方向分量就当作 0，因为只看这一帧确实看不出来。
    """
    obs = data["obs"]
    n = len(obs)
    rows = np.arange(n)
    pred = obs.copy()

    # 挡板：在最底行，左移/右移一格，碰到边就停
    paddle_x = obs[:, 9, :, 0].argmax(axis=1)
    step = np.select([data["action"] == 1, data["action"] == 3], [-1, 1], 0)
    new_paddle_x = np.clip(paddle_x + step, 0, 9)
    pred[..., 0] = False
    pred[rows, 9, new_paddle_x, 0] = True

    # 球：方向 = 球 - 尾迹，原样再走一格（出界就贴着边）
    ball = ball_position(obs)
    trail = obs[:, :, :, 2].reshape(n, -1).argmax(axis=1)
    by, bx = ball // 10, ball % 10
    dy = np.sign(by - trail // 10)
    dx = np.sign(bx - trail % 10)
    ny, nx = np.clip(by + dy, 0, 9), np.clip(bx + dx, 0, 9)
    pred[..., 1] = False
    pred[rows, ny, nx, 1] = True

    # 尾迹 = 球现在的位置；砖块原样不动
    pred[..., 2] = False
    pred[rows, by, bx, 2] = True

    pred_done = np.zeros_like(data["done"])
    pred_reward = np.zeros_like(data["reward"])
    return pred, pred_done, pred_reward


BASELINES = {"copy": copy_baseline, "straight": straight_baseline}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    show_args = sub.add_parser("show", help="把一个 episode 画成图片")
    show_args.add_argument("data", type=Path)
    show_args.add_argument("--episode", type=int, default=1)
    show_args.add_argument("--max-steps", type=int, default=8)
    show_args.add_argument("--output", type=Path, default=Path("outputs/transitions.png"))
    gif_args = sub.add_parser("gif", help="把一整局做成动画 GIF")
    gif_args.add_argument("data", type=Path)
    gif_args.add_argument("--episode", type=int, default=None, help="默认：最长的一局")
    gif_args.add_argument("--ms-per-step", type=int, default=400)
    gif_args.add_argument("--output", type=Path, default=Path("outputs/episode.gif"))
    html_args = sub.add_parser("html", help="生成可拖动进度条的网页播放器")
    html_args.add_argument("data", type=Path)
    html_args.add_argument("--output", type=Path, default=Path("outputs/replay.html"))
    base_args = sub.add_parser("baseline", help="评估手写基线")
    base_args.add_argument("data", type=Path)
    base_args.add_argument("--model", choices=sorted(BASELINES), default="copy",
                           help="copy: 复制帧；straight: 直飞")
    args = parser.parse_args()

    data = load(args.data)
    if args.command == "show":
        show(data, args.episode, args.max_steps, args.output)
    elif args.command == "gif":
        gif(data, args.episode, args.output, args.ms_per_step)
    elif args.command == "html":
        html(data, args.output)
    else:
        evaluate(*BASELINES[args.model](data), data)


if __name__ == "__main__":
    main()
