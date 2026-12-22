"""训练第一个 Breakout 世界模型：一个小卷积网络。

输入：当前画面 (10x10x4) + 动作。输出：下一帧画面、这一步的奖励、游戏是否结束。
训练完用 wm_explore.py 里同一个 evaluate 打分，和复制帧、直飞两条及格线对比。

用法（需要 PyTorch，本机在 WSL 的 ~/anaconda3 里有）:
    python examples/wm_train.py --train data/breakout_train.npz --val data/breakout_val.npz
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


def to_tensors(data, device):
    """把 numpy 数据变成网络要的格式：通道放在前面 (N, C, H, W)，0/1 变成浮点数。"""
    obs = torch.from_numpy(data["obs"]).permute(0, 3, 1, 2).float()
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

    def __init__(self, width=64, blocks=4):
        super().__init__()
        # 输入通道：4 个画面通道 + 3 个动作通道（独热，铺满整张图）+ 2 个坐标通道（让网络知道自己在哪一格）
        self.stem = nn.Conv2d(4 + 3 + 2, width, 3, padding=1)
        self.trunk = nn.Sequential(*[ResBlock(width) for _ in range(blocks)])
        self.summary = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU())
        self.pixel_head = nn.Sequential(nn.Conv2d(2 * width, width, 1), nn.ReLU(), nn.Conv2d(width, 4, 1))
        self.scalar_head = nn.Linear(width, 2)  # reward, done
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, 10), torch.linspace(-1, 1, 10), indexing="ij")
        self.register_buffer("coords", torch.stack([ys, xs])[None])

    def forward(self, obs, action):
        n = obs.shape[0]
        action_planes = F.one_hot(action, 3).float()[:, :, None, None].expand(n, 3, 10, 10)
        x = torch.cat([obs, action_planes, self.coords.expand(n, 2, 10, 10)], dim=1)
        h = self.trunk(self.stem(x))
        g = self.summary(torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1))
        pixel_logits = self.pixel_head(torch.cat([h, g[:, :, None, None].expand_as(h)], dim=1))
        reward_logit, done_logit = self.scalar_head(g).unbind(dim=1)
        return pixel_logits, reward_logit, done_logit


def losses(model, batch):
    """每个像素、奖励、结束都是"是/否"问题，所以都用二分类交叉熵。

    像素损失按每张图求和（而不是求平均），否则 400 个像素里只有几个在变化，
    这几个像素的错误会被稀释到几乎看不见。
    """
    obs, action, next_obs, reward, done = batch
    pixel_logits, reward_logit, done_logit = model(obs, action)
    pixel = F.binary_cross_entropy_with_logits(pixel_logits, next_obs, reduction="none").sum(dim=(1, 2, 3)).mean()
    rew = F.binary_cross_entropy_with_logits(reward_logit, reward)
    end = F.binary_cross_entropy_with_logits(done_logit, done)
    return pixel, rew, end


@torch.no_grad()
def predict(model, tensors, batch_size=4096):
    """输出 0/1 的预测：概率 > 0.5 就当作"有"。"""
    model.eval()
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
    model.eval()
    totals = np.zeros(3)
    n = len(tensors[0])
    for i in range(0, n, batch_size):
        batch = [t[i:i + batch_size] for t in tensors]
        totals += np.array([l.item() for l in losses(model, batch)]) * len(batch[0])
    return totals / n


def train(args):
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    train_data, val_data = load(args.train), load(args.val)
    train_t, val_t = to_tensors(train_data, device), to_tensors(val_data, device)
    n = len(train_t[0])

    model = WorldModel(args.width, args.blocks).to(device)
    print(f"训练样本 {n}，验证样本 {len(val_t[0])}，参数量 {sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = (n + args.batch_size - 1) // args.batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr,
                                                    total_steps=args.epochs * steps_per_epoch)

    print(f"{'轮次':>4} {'训练损失':>10} {'验证: 像素':>10} {'奖励':>8} {'结束':>8} {'球位置':>8} {'整帧':>8} {'用时':>6}")
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(n, device=device)
        running = 0.0
        for i in range(0, n, args.batch_size):
            batch = [t[order[i:i + args.batch_size]] for t in train_t]
            pixel, rew, end = losses(model, batch)
            loss = pixel + rew + end
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item() * len(batch[0])

        val_pixel, val_rew, val_end = mean_losses(model, val_t)
        pred_obs, _, _ = predict(model, val_t)
        true_obs = val_data["next_obs"]
        ball_acc = np.mean(pred_obs[..., 1].reshape(len(pred_obs), -1).argmax(1)
                           == true_obs[..., 1].reshape(len(true_obs), -1).argmax(1))
        frame_acc = np.mean((pred_obs == true_obs).all(axis=(1, 2, 3)))
        print(f"{epoch:>4} {running / n:>10.4f} {val_pixel:>10.4f} {val_rew:>8.4f} {val_end:>8.4f}"
              f" {ball_acc:>8.2%} {frame_acc:>8.2%} {time.time() - start:>5.0f}s")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "width": args.width, "blocks": args.blocks}, args.output)
    print(f"模型已保存到 {args.output}")

    print("\n===== 验证集上的完整评分 =====")
    evaluate(*predict(model, val_t), val_data)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, default=Path("data/breakout_train.npz"))
    parser.add_argument("--val", type=Path, default=Path("data/breakout_val.npz"))
    parser.add_argument("--output", type=Path, default=Path("outputs/wm_cnn.pt"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
