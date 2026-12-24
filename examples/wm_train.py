"""训练第一个 Breakout 世界模型：一个小卷积网络。

输入：当前画面 (10x10x4) + 动作。输出：下一帧画面、这一步的奖励、游戏是否结束。
--frames 2：输入再加上一帧画面（上一帧 4 个通道在前，当前帧 4 个通道在后，共 8 个通道）。
训练完用 wm_explore.py 里同一个 evaluate 打分，和复制帧、直飞两条及格线对比。

用法（需要 PyTorch，本机在 WSL 的 ~/anaconda3 里有）:
    python examples/wm_train.py --train data/breakout_train.npz --val data/breakout_val.npz
    python examples/wm_train.py --arch mlp     # 对照：只能学到表象的全连接网络
    python examples/wm_train.py --frames 2 --train data/breakout_train_v2_2f_dedup.npz --val data/breakout_val_2f.npz
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from wm_explore import evaluate, load

ACTIONS = [0, 1, 3]  # 最小动作集：不动、左、右


def to_tensors(data, device, frames=1):
    """把 numpy 数据变成网络要的格式：通道放在前面 (N, C, H, W)，0/1 变成浮点数。

    frames=2：输入 = 上一帧 + 当前帧，拼成 8 个通道（上一帧在前）。
    """
    obs = torch.from_numpy(data["obs"]).permute(0, 3, 1, 2).float()
    if frames == 2:
        prev = torch.from_numpy(data["prev_obs"]).permute(0, 3, 1, 2).float()
        obs = torch.cat([prev, obs], dim=1)
    next_obs = torch.from_numpy(data["next_obs"]).permute(0, 3, 1, 2).float()
    action = torch.from_numpy(np.searchsorted(ACTIONS, data["action"]))  # 0/1/3 -> 0/1/2
    reward = torch.from_numpy(data["reward"]).float()
    done = torch.from_numpy(data["done"]).float()
    return [t.to(device) for t in (obs, action, next_obs, reward, done)]


class ResBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class WorldModel(nn.Module):
    """卷积网络适合这个游戏：规则几乎都是"局部"的（球只看周围一格有没有砖、墙、挡板）。

    有两件事是"全局"的：
      - 奖励和结束是整局一个数，不是每个格子一个数；
      - 补砖要看"整张图还有没有砖"。
    所以在卷积主干之外，再把整张图汇总成一个向量：一路用来预测奖励/结束，
    一路广播回每个格子，让每个格子也能知道全局情况。
    """

    def __init__(self, width=64, blocks=4, coords=True, ball="sigmoid", frames=1):
        super().__init__()
        self.frames = frames  # 输入几帧画面：1 = 只看当前帧；2 = 上一帧 + 当前帧
        # ball="softmax"：球通道的 10x10 个分数不再是 100 个独立的"有没有"，而是摊平成一个
        # "球在哪一格"的 100 选 1（训练用 100 类交叉熵，预测取概率最大的一格），保证正好一个球
        self.ball_softmax = ball == "softmax"
        # 输入通道：4 个画面通道 + 3 个动作通道（独热，铺满整张图）+ 2 个坐标通道（让网络知道自己在哪一格）
        # coords=False 时去掉坐标通道：网络就只能靠画面内容（和图边缘的补零）判断位置
        self.use_coords = coords
        self.stem = nn.Conv2d(4 * frames + 3 + (2 if coords else 0), width, 3, padding=1)
        self.trunk = nn.Sequential(*[ResBlock(width) for _ in range(blocks)])
        self.summary = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU())
        self.pixel_head = nn.Sequential(nn.Conv2d(2 * width, width, 1), nn.ReLU(), nn.Conv2d(width, 4, 1))
        self.scalar_head = nn.Linear(width, 2)  # reward, done
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, 10), torch.linspace(-1, 1, 10), indexing="ij")
        self.register_buffer("coords", torch.stack([ys, xs])[None])

    def forward(self, obs, action):
        n = obs.shape[0]
        action_planes = F.one_hot(action, 3).float()[:, :, None, None].expand(n, 3, 10, 10)
        planes = [obs, action_planes] + ([self.coords.expand(n, 2, 10, 10)] if self.use_coords else [])
        x = torch.cat(planes, dim=1)
        h = self.trunk(self.stem(x))
        g = self.summary(torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1))
        pixel_logits = self.pixel_head(torch.cat([h, g[:, :, None, None].expand_as(h)], dim=1))
        reward_logit, done_logit = self.scalar_head(g).unbind(dim=1)
        return pixel_logits, reward_logit, done_logit


class MLPWorldModel(nn.Module):
    """只能学到"表象"的模型：全连接网络（MLP）。

    它把 10x10x4 的画面摊平成 400 个互不相干的数：不知道哪两个格子相邻，
    也不知道左上角的反弹和右下角的反弹是同一条规律，每个位置都得单独学。
    它能学到的只有"哪些像素经常一起出现"。用来和卷积模型对照。
    """

    frames = 1

    def __init__(self, width=512, depth=3):
        super().__init__()
        layers, size = [], 400 + 3
        for _ in range(depth):
            layers += [nn.Linear(size, width), nn.ReLU()]
            size = width
        layers.append(nn.Linear(size, 400 + 2))  # 400 个像素 + 奖励 + 结束
        self.net = nn.Sequential(*layers)

    def forward(self, obs, action):
        x = torch.cat([obs.flatten(1), F.one_hot(action, 3).float()], dim=1)
        out = self.net(x)
        return out[:, :400].view(-1, 4, 10, 10), out[:, 400], out[:, 401]


class ArgmaxBall(nn.Module):
    """预测时的后处理，不重新训练：球只画在概率最大的那一格，保证正好一个球。

    原来每个格子各自判断"有没有球"（概率 > 0.5 算有），可能一个都没有，也可能有两个。
    这里把球通道改成：概率最大的格子 = 有，其余 = 没有。模型本身完全不变。
    """

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.frames = getattr(model, "frames", 1)

    def forward(self, obs, action):
        pixel_logits, reward_logit, done_logit = self.model(obs, action)
        best = pixel_logits[:, 1].flatten(1).argmax(dim=1)
        onehot = F.one_hot(best, 100).bool().view(-1, 10, 10)
        pixel_logits = pixel_logits.clone()
        pixel_logits[:, 1] = torch.where(onehot, 20.0, -20.0)  # sigmoid 之后就是 1 和 0
        return pixel_logits, reward_logit, done_logit


def build_model(arch, width, blocks, coords=True, ball="sigmoid", frames=1):
    if arch == "mlp":
        assert frames == 1, "MLP 只支持单帧输入"
        return MLPWorldModel(width, blocks)
    return WorldModel(width, blocks, coords, ball, frames)


def for_inference(model):
    """预测时用的版本：softmax 球的模型，球画在概率最大的那一格；其他模型原样返回。"""
    return ArgmaxBall(model) if getattr(model, "ball_softmax", False) else model


def load_model(path, device):
    """读回训练好的模型（卷积或 MLP），切到评估模式。softmax 球的模型会包成"球画在概率最大的一格"。"""
    ckpt = torch.load(path, map_location=device)
    model = build_model(ckpt.get("arch", "cnn"), ckpt["width"], ckpt["blocks"], ckpt.get("coords", True),
                        ckpt.get("ball", "sigmoid"), ckpt.get("frames", 1)).to(device)
    model.load_state_dict(ckpt["model"])
    return for_inference(model).eval()


PARTS = ["挡板", "球", "尾迹", "砖块", "奖励", "结束"]  # 前 4 个是画面通道，顺序和通道一致


def losses(model, batch):
    """各部分的损失（对整批取平均），返回 {部分: 损失}，顺序同 PARTS。总损失 = 各部分直接相加。

    每个像素、奖励、结束都是"是/否"问题，所以都用二分类交叉熵。
    像素损失按每张图求和（而不是求平均），否则 400 个像素里只有几个在变化，
    这几个像素的错误会被稀释到几乎看不见。

    各部分都是负对数似然（单位 nats：模型对真实答案有多惊讶），直接相加 = 模型对整个下一帧有多惊讶，
    所以系数全为 1 是有道理的。分开记录是为了看出有没有哪一部分被拖慢。
    """
    obs, action, next_obs, reward, done = batch
    pixel_logits, reward_logit, done_logit = model(obs, action)
    per_channel = F.binary_cross_entropy_with_logits(pixel_logits, next_obs, reduction="none").sum(dim=(2, 3)).mean(dim=0)
    parts = dict(zip(PARTS[:4], per_channel))
    if getattr(model, "ball_softmax", False):  # 球：100 选 1，答案是真实球所在格子的编号
        target = next_obs[:, 1].flatten(1).argmax(dim=1)
        parts["球"] = F.cross_entropy(pixel_logits[:, 1].flatten(1), target)
    parts["奖励"] = F.binary_cross_entropy_with_logits(reward_logit, reward)
    parts["结束"] = F.binary_cross_entropy_with_logits(done_logit, done)
    return parts


@torch.no_grad()
def predict(model, tensors, batch_size=4096):
    """输出 0/1 的预测：概率 > 0.5 就当作"有"（softmax 球：概率最大的一格）。"""
    model = for_inference(model).eval()
    obs, action = tensors[0], tensors[1]
    pixels, rewards, dones = [], [], []
    for i in range(0, len(obs), batch_size):
        pixel_logits, reward_logit, done_logit = model(obs[i:i + batch_size], action[i:i + batch_size])
        pixels.append(pixel_logits > 0)
        rewards.append(reward_logit > 0)
        dones.append(done_logit > 0)
    pred_obs = torch.cat(pixels).permute(0, 2, 3, 1).cpu().numpy()
    pred_reward = torch.cat(rewards).cpu().numpy().astype(np.int64)
    pred_done = torch.cat(dones).cpu().numpy()
    return pred_obs, pred_done, pred_reward


@torch.no_grad()
def mean_losses(model, tensors, batch_size=4096):
    """整份数据上各部分的平均损失，顺序同 PARTS。"""
    model.eval()
    totals = np.zeros(len(PARTS))
    n = len(tensors[0])
    for i in range(0, n, batch_size):
        batch = [t[i:i + batch_size] for t in tensors]
        totals += np.array([v.item() for v in losses(model, batch).values()]) * len(batch[0])
    return totals / n


def train(args):
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    train_data, val_data = load(args.train), load(args.val)
    train_t, val_t = to_tensors(train_data, device, args.frames), to_tensors(val_data, device, args.frames)
    n = len(train_t[0])

    model = build_model(args.arch, args.width, args.blocks, not args.no_coords, args.ball, args.frames).to(device)
    print(f"输入：{'上一帧 + 当前帧（两帧）' if args.frames == 2 else '只有当前帧（一帧）'} + 动作")
    print(f"球的输出：{'100 选 1（softmax + 交叉熵）' if args.ball == 'softmax' else '每格独立判断（sigmoid）'}")
    print(f"结构: {args.arch}，训练样本 {n}，验证样本 {len(val_t[0])}，参数量 {sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = (n + args.batch_size - 1) // args.batch_size
    if args.updates:  # 按参数更新次数训练：数据少的多训几轮，保证比较公平
        args.epochs = max(1, round(args.updates / steps_per_epoch))
    print(f"{args.epochs} 轮 × 每轮 {steps_per_epoch} 次 = {args.epochs * steps_per_epoch} 次参数更新")
    show_every = max(1, args.epochs // 30)  # 轮数很多时，只打印约 30 行
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr,
                                                    total_steps=args.epochs * steps_per_epoch)

    # 每一行：训练集上这一轮各部分的平均损失 | 验证集上各部分的损失 | 验证集球位置、整帧正确率
    names = "".join(f"{k:>7}" for k in PARTS)
    print(f"各部分损失（nats/条）。{'':>2}训练：{names}  ｜ 验证：{names}  ｜ {'球位置':>6}{'整帧':>7}{'用时':>6}")
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(n, device=device)
        running = np.zeros(len(PARTS))
        for i in range(0, n, args.batch_size):
            batch = [t[order[i:i + args.batch_size]] for t in train_t]
            parts = losses(model, batch)
            loss = sum(parts.values())  # 直接相加，系数全为 1
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += np.array([v.item() for v in parts.values()]) * len(batch[0])

        if epoch % show_every and epoch != args.epochs:
            continue
        val_parts = mean_losses(model, val_t)
        pred_obs, _, _ = predict(model, val_t)
        true_obs = val_data["next_obs"]
        ball_acc = np.mean(pred_obs[..., 1].reshape(len(pred_obs), -1).argmax(1)
                           == true_obs[..., 1].reshape(len(true_obs), -1).argmax(1))
        frame_acc = np.mean((pred_obs == true_obs).all(axis=(1, 2, 3)))
        fmt = lambda v: "".join(f"{x:>8.4f}" for x in v)  # noqa: E731
        print(f"第 {epoch:>3} 轮{'':>13}{fmt(running / n)}  ｜     {fmt(val_parts)}  ｜ "
              f"{ball_acc:>7.2%}{frame_acc:>7.2%}{time.time() - start:>5.0f}s")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "arch": args.arch, "width": args.width, "blocks": args.blocks,
                "coords": not args.no_coords, "ball": args.ball, "frames": args.frames}, args.output)
    print(f"模型已保存到 {args.output}")

    print("\n===== 验证集上的完整评分 =====")
    evaluate(*predict(model, val_t), val_data)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, default=Path("data/breakout_train_v2_dedup.npz"))
    parser.add_argument("--val", type=Path, default=Path("data/breakout_val.npz"))
    parser.add_argument("--arch", choices=["cnn", "mlp"], default="cnn",
                        help="cnn: 卷积网络；mlp: 全连接网络（只能学到表象的对照）")
    parser.add_argument("--no-coords", action="store_true", help="卷积模型不加坐标通道")
    parser.add_argument("--ball", choices=["sigmoid", "softmax"], default="sigmoid",
                        help="球的输出：sigmoid 每格独立判断；softmax 100 选 1，保证正好一个球")
    parser.add_argument("--frames", type=int, choices=[1, 2], default=1,
                        help="输入几帧画面：1 只看当前帧；2 上一帧 + 当前帧（数据里要有 prev_obs）")
    parser.add_argument("--output", type=Path, default=None, help="默认 outputs/wm_<arch>.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--updates", type=int, default=None,
                        help="按参数更新次数训练（会覆盖 --epochs）。v1 原样 30 轮 = 13650 次")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--width", type=int, default=None, help="默认：cnn 64 个通道，mlp 每层 512 个神经元")
    parser.add_argument("--blocks", type=int, default=None, help="默认：cnn 4 个残差块，mlp 3 个隐藏层")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.width = args.width or {"cnn": 64, "mlp": 512}[args.arch]
    args.blocks = args.blocks or {"cnn": 4, "mlp": 3}[args.arch]
    args.output = args.output or Path(f"outputs/wm_{args.arch}.pt")
    train(args)


if __name__ == "__main__":
    main()
