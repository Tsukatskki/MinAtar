"""采集第二版训练数据：从标准开局出发的对局 + 从摆好的局面出发的对局（摆局）。

两者都是遵守规则的真实对局，区别只在起点：标准开局是原游戏 reset 给的起点，
摆局是我们改游戏内部状态摆出来的起点。世界模型要学的是规则，起点怎么来不重要。

v1 的问题（见 wm_datastats.py）：v1 全部从标准开局出发，罕见事件几乎全来自"打得好、打得久"
的对局，strike 穿砖只有 60 次、补砖 110 次，模型在这些局面上基本都错。

v2 的做法：
  - 我们只"摆局"：改游戏内部状态，把球、砖、挡板放到罕见的位置；
  - 真实游戏先走一步（这一步不记录），让尾迹、strike、反弹方向都由游戏自己产生，
    保证画面和内部状态前后一致；
  - 之后由 actor 接着玩一段，每一步的下一帧都是规则算出来的，所以答案一定正确。

"砖在第 1~3 行以外"在规则下同样成立，只是从标准开局永远到不了。我们有意不把它放进训练，
留作测试，检验模型能不能推广到完全没见过的砖位置。穿砖摆局也只摆在左半边，原因相同。

补砖时刻一共只有 600 种可能（200 种画面 × 3 个动作），所以不抽样，全部列举出来放在最后。

前三部分的总步数和 v1 一样（--total），再加 600 条补砖穷举。
注意：步数一样不等于信息量一样，v1 里重复样本很多；训练前用 wm_dedup.py 去重。

用法:
    python examples/wm_data_v2.py --output data/breakout_train_v2.npz
"""

import argparse
import copy
from pathlib import Path

import numpy as np
from minatar import Environment

from breakout_wm import EVENTS, ball_falling_low, label_event

ACTIONS = [0, 1, 3]

# 每一步数据来自哪种采集方式，存进 source 字段（下标）
SOURCES = ["标准开局·随机按键", "标准开局·高处随机", "摆局·没有砖", "摆局·砖很少", "摆局·球在砖缝",
           "摆局·挡板很远", "摆局·墙角", "摆局·穿砖", "摆局·补砖穷举"]


# ---------------------------------------------------------------------------
# actor：和 v1 相同的"预演落点"策略，外加随机按键
# ---------------------------------------------------------------------------

def actor_action(env, rng, epsilon):
    if rng.random() < epsilon:
        return int(rng.choice(ACTIONS))
    sim = copy.deepcopy(env)
    for _ in range(200):  # 保险：最多预演 200 步
        if ball_falling_low(sim.env):
            break
        sim.act(0)
    target, pos = sim.env.ball_x, env.env.pos
    return 1 if target < pos else 3 if target > pos else 0


def high_random_epsilon(game):
    """球往上飞时挡板随便乱动（球回来之前来得及归位），往下飞时认真接。

    这样局面更多样（挡板位置、球路都变了），又不会提前漏球结束，能打得很久。
    """
    return 0.5 if game.ball_dir in (0, 1) else 0.02


# ---------------------------------------------------------------------------
# 摆局：每种一个"摆局面"的方法
# ---------------------------------------------------------------------------

def random_bricks(rng, density):
    m = np.zeros((10, 10))
    m[1:4, :] = rng.random((3, 10)) < density
    return m


def put_ball(rng, g, rows, xs=range(10), dirs=(0, 1, 2, 3)):
    """把球放到一个没有砖的格子上。"""
    free = [(y, x) for y in rows for x in xs if g.brick_map[y, x] == 0]
    if not free:
        return False
    g.ball_y, g.ball_x = free[rng.integers(len(free))]
    g.ball_dir = int(rng.choice(list(dirs)))
    return True


def start_empty(rng, g):
    """砖全打完了：球一落到底就会补砖。球放得偏低，让补砖尽快发生。"""
    g.brick_map = np.zeros((10, 10))
    return put_ball(rng, g, rows=range(2, 9))


def start_few(rng, g):
    """只剩 1～3 块砖。"""
    g.brick_map = np.zeros((10, 10))
    cells = rng.choice(30, size=int(rng.integers(1, 4)), replace=False)
    for c in cells:
        g.brick_map[1 + c // 10, c % 10] = 1
    return put_ball(rng, g, rows=range(0, 9))


def start_in_gap(rng, g):
    """砖墙上有缺口，球在砖块上方或者砖缝里：会自然产生向下撞砖和 strike 穿砖。"""
    g.brick_map = random_bricks(rng, density=rng.uniform(0.4, 0.85))
    return put_ball(rng, g, rows=range(0, 4))


def start_far(rng, g):
    """球在低处往下掉，挡板离得很远。"""
    g.brick_map = random_bricks(rng, density=rng.uniform(0.3, 1.0))
    if not put_ball(rng, g, rows=[4, 5, 6], dirs=(2, 3)):
        return False
    g.pos = int(rng.choice([p for p in range(10) if abs(p - g.ball_x) >= 4]))
    return True


def start_corner(rng, g):
    """球贴着左右墙往下掉。"""
    g.brick_map = random_bricks(rng, density=rng.uniform(0.3, 1.0))
    if not put_ball(rng, g, rows=[5, 6, 7], xs=[0, 1, 8, 9], dirs=(2, 3)):
        return False
    g.pos = int(np.clip(g.ball_x + rng.integers(-3, 4), 0, 9))
    return True


def start_strike(rng, g):
    """砖比较密，球在砖块附近。是不是真的会穿砖，要等先走的那一步之后由 check_strike 判断。"""
    g.brick_map = random_bricks(rng, density=rng.uniform(0.5, 0.9))
    return put_ball(rng, g, rows=range(0, 5))


STEP = {0: (-1, -1), 1: (1, -1), 2: (1, 1), 3: (-1, 1)}  # ball_dir -> (dx, dy)
STRIKE_COLUMNS = range(0, 5)  # 留出右半边不教：测试时看模型能不能推广过去


def check_strike(g):
    """刚打过砖（strike 为真），下一格又是砖：下一步会穿进去。只要穿砖的格子在左半边。"""
    dx, dy = STEP[g.ball_dir]
    x, y = min(max(g.ball_x + dx, 0), 9), g.ball_y + dy
    return g.strike and 0 <= y <= 9 and g.brick_map[y, x] == 1 and x in STRIKE_COLUMNS


def came_from(y, x, d):
    """球在 (y, x)、方向 d：它上一步应该在哪一格。用来给摆出来的局面配一个说得通的尾迹。

    撞墙时横坐标被夹住，所以越界就当它是沿着墙过来的；撞顶同理。
    """
    dx, dy = STEP[d]
    px, py = x - dx, y - dy
    if not 0 <= px <= 9:
        px = x
    if not 0 <= py <= 9:
        py = y
    return py, px


def fix_trail(g):
    """把尾迹放到球"来的那一格"。游戏走一步时会先用球的位置覆盖尾迹，所以这不改变任何结果，
    只是让"走这一步之前"的那张画面（两帧输入里的上一帧）前后说得通。"""
    g.last_y, g.last_x = came_from(g.ball_y, g.ball_x, g.ball_dir)


# 名字 -> (摆局面的方法, 先走一步之后的检查)
STARTS = {"摆局·没有砖": (start_empty, None), "摆局·砖很少": (start_few, None),
          "摆局·球在砖缝": (start_in_gap, None), "摆局·挡板很远": (start_far, None),
          "摆局·墙角": (start_corner, None), "摆局·穿砖": (start_strike, check_strike)}


# ---------------------------------------------------------------------------
# 采集
# ---------------------------------------------------------------------------

KEYS = ("prev_obs", "obs", "action", "reward", "done", "truncated", "next_obs", "episode", "epsilon",
        "event", "refill", "source")


class Recorder:
    """记录每一步。prev_obs 是上一步的画面（两帧输入用）：

    - 一段中间的步：就是前一步的 obs；
    - 标准开局的第一步：reset 之前没有画面，用当前画面本身（reset 时尾迹和球在同一格，表示"还没动"）；
    - 摆局的第一步：先走的那一步（不记录）之前的画面。
    """

    def __init__(self):
        self.columns = {k: [] for k in KEYS}
        self.episode = 0
        self.prev = None  # 下一步记录时的上一帧；None 表示用当前画面本身

    def __len__(self):
        return len(self.columns["obs"])

    def step(self, env, action, source, eps, last):
        """在 env 里按一次 action，记下这一步。last 表示这是本段最后一步（没结束就算截断）。"""
        game = env.env
        obs = env.state()
        before = copy.copy(game)
        bricks_before = np.count_nonzero(game.brick_map)
        reward, done = env.act(action)
        row = {
            "prev_obs": obs if self.prev is None else self.prev,
            "obs": obs, "action": action, "reward": reward, "done": bool(done),
            "truncated": (not done) and last,
            "next_obs": env.state(), "episode": self.episode, "epsilon": eps,
            "event": EVENTS.index(label_event(before, game, reward, done)),
            "refill": np.count_nonzero(game.brick_map) > bricks_before,
            "source": SOURCES.index(source),
        }
        for k in KEYS:
            self.columns[k].append(row[k])
        self.prev = obs
        return done

    def play(self, env, rng, source, max_steps, epsilon=None, prev=None):
        """从 env 当前状态开始玩，记录每一步。epsilon=None 表示用"高处随机"。
        prev：第一步的上一帧（摆局传先走那一步之前的画面；标准开局不传）。"""
        self.prev = prev
        for t in range(max_steps):
            eps = high_random_epsilon(env.env) if epsilon is None else epsilon
            action = actor_action(env, rng, eps)
            if self.step(env, action, source, eps, last=t == max_steps - 1):
                break
        self.episode += 1

    def data(self):
        data = {k: np.array(v) for k, v in self.columns.items()}
        data["event"] = data["event"].astype(np.int8)
        data["source"] = data["source"].astype(np.int8)
        return data


def refill_moments(env):
    """列举"补砖前一刻"的所有可能画面：砖全打完，球在倒数第二行往下掉。

    能变的只有球的列、球从哪边来、挡板位置，一共 200 种。为了让尾迹一定由规则产生，
    先把球摆在第 7 行，让真实游戏走一步把它带到第 8 行（这一步不记录）。
    返回 [(环境, 走那一步之前的画面)]，后者是两帧输入里的上一帧。
    """
    found = {}
    for x in range(10):
        for d in (2, 3):
            for pos in range(10):
                for a in ACTIONS:
                    e = copy.deepcopy(env)
                    g = e.env
                    g.brick_map = np.zeros((10, 10))
                    g.ball_y, g.ball_x, g.ball_dir = 7, x, d
                    g.pos, g.strike = pos, False
                    fix_trail(g)
                    prev = e.state()
                    e.act(a)
                    if ball_falling_low(g):
                        found.setdefault(e.state().tobytes(), (e, prev))
    return list(found.values())


def special_start(env, rng, prepare, check):
    """摆一个罕见局面，真实游戏先走一步（不记录）。
    成功返回先走那一步之前的画面（两帧输入里第一步的上一帧），失败返回 None。"""
    env.reset()
    g = env.env
    g.pos = int(rng.integers(10))
    g.strike = False
    if not prepare(rng, g):
        return None
    fix_trail(g)
    prev = env.state()
    _, done = env.act(int(rng.choice(ACTIONS)))
    return prev if not done and (check is None or check(g)) else None


def collect(args):
    env = Environment("breakout", sticky_action_prob=0.0)
    env.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    rec = Recorder()

    # 1) 标准开局·随机按键：和 v1 同样的随机率，保留足够的漏接样本
    for epsilon, count in [(0.2, 300), (0.5, 300), (1.0, 150)]:
        for _ in range(count):
            env.reset()
            rec.play(env, rng, "标准开局·随机按键", args.max_steps, epsilon)
    print(f"标准开局·随机按键：{len(rec)} 步")

    # 2) 摆局片段：按权重抽一种开局，一直重试到摆成功（有的开局很难一次摆中）
    weights = dict(zip(STARTS, args.start_weights))
    budget = int(args.total * args.special_share)
    names = list(STARTS)
    p = np.array([weights[n] for n in names], dtype=float)
    p /= p.sum()
    start_len = len(rec)
    while len(rec) - start_len < budget:
        name = names[rng.choice(len(names), p=p)]
        for _ in range(10000):
            prev = special_start(env, rng, *STARTS[name])
            if prev is not None:
                break
        else:
            raise SystemExit(f"「{name}」摆了 10000 次都没成功")
        rec.play(env, rng, name, min(args.fragment, budget - (len(rec) - start_len)), prev=prev)
    print(f"摆局片段：{len(rec) - start_len} 步")

    # 3) 标准开局·高处随机：打得久的好对局，补齐到总步数
    start_len = len(rec)
    while len(rec) < args.total:
        env.reset()
        rec.play(env, rng, "标准开局·高处随机", min(args.long_steps, args.total - len(rec)))
    print(f"标准开局·高处随机：{len(rec) - start_len} 步")

    # 4) 摆局·补砖穷举：补砖时刻一共只有 200 种画面 × 3 个动作 = 600 种，全部放进去
    start_len = len(rec)
    env.reset()
    for moment, prev in refill_moments(env):
        for a in ACTIONS:
            rec.prev = prev
            rec.step(copy.deepcopy(moment), a, "摆局·补砖穷举", 0.0, last=True)
            rec.episode += 1
    print(f"摆局·补砖穷举：{len(rec) - start_len} 步")

    data = rec.data()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, **data)
    print(f"共 {len(rec)} 步，{rec.episode} 段 -> {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total", type=int, default=116460, help="前三部分的总步数，默认和 v1 训练集一样")
    parser.add_argument("--special-share", type=float, default=0.45, help="摆局片段占总步数的比例")
    parser.add_argument("--fragment", type=int, default=20, help="每个摆局之后玩多少步")
    parser.add_argument("--start-weights", type=float, nargs=6, default=[4, 1, 2, 0.5, 0.5, 4],
                        metavar="W", help="没有砖 / 砖很少 / 球在砖缝 / 挡板很远 / 墙角 / 穿砖 的权重")
    parser.add_argument("--max-steps", type=int, default=500, help="随机按键对局的步数上限")
    parser.add_argument("--long-steps", type=int, default=2000, help="高处随机对局的步数上限")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} 已存在；删掉它或换一个 --output")
    collect(args)


if __name__ == "__main__":
    main()
