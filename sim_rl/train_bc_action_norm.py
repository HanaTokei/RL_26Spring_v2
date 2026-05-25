from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class BCNet(nn.Module):
    def __init__(self, obs_dim: int = 8, hidden: list[int] | None = None, act_dim: int = 2):
        super().__init__()
        hidden = hidden or [8, 8]
        layers: list[nn.Module] = []
        prev = obs_dim
        for width in hidden:
            layers.append(nn.Linear(prev, width))
            layers.append(nn.ReLU())
            prev = width
        layers.append(nn.Linear(prev, act_dim))
        layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def parse_hidden(value: str) -> list[int]:
    if value.strip() == "":
        return []
    return [int(part) for part in value.split(",")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demos", required=True)
    parser.add_argument("--output", default="runs/straight_lqr/bc_straight_tiny8_action_norm.pt")
    parser.add_argument("--hidden", default="8,8")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--eval-episodes", type=int, default=20)
    return parser.parse_args()


def load_dataset(path: str) -> tuple[np.ndarray, np.ndarray, float, dict]:
    data = np.load(path, allow_pickle=True)
    states = data["states"].astype(np.float32)
    if "actions_norm" in data.files:
        actions_norm = data["actions_norm"].astype(np.float32)
    else:
        action_scale = float(data["action_scale"][0]) if "action_scale" in data.files else 200.0
        actions_norm = (data["actions"].astype(np.float32) / action_scale).astype(np.float32)

    action_scale = float(data["action_scale"][0]) if "action_scale" in data.files else 200.0
    metadata = {}
    if "metadata" in data.files:
        raw = data["metadata"].item()
        metadata = json.loads(str(raw))
    return states, actions_norm, action_scale, metadata


def train(args: argparse.Namespace) -> tuple[BCNet, float, dict]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    states, actions_norm, action_scale, metadata = load_dataset(args.demos)
    print(f"Loaded {len(states)} transitions from {args.demos}")
    print(f"states={states.shape}, actions_norm={actions_norm.shape}, action_scale={action_scale}")
    print(
        "actions_norm stats: "
        f"mean={actions_norm.mean():.4f}, std={actions_norm.std():.4f}, "
        f"min={actions_norm.min():.4f}, max={actions_norm.max():.4f}"
    )

    hidden = parse_hidden(args.hidden)
    model = BCNet(obs_dim=states.shape[1], hidden=hidden, act_dim=actions_norm.shape[1])
    print(f"Architecture: {states.shape[1]} -> {' -> '.join(map(str, hidden))} -> {actions_norm.shape[1]} -> tanh")

    dataset = TensorDataset(torch.from_numpy(states), torch.from_numpy(actions_norm))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    for epoch in range(args.epochs):
        total_loss = 0.0
        for batch_x, batch_y in loader:
            pred = model(batch_x)
            loss = loss_fn(pred, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        avg_loss = total_loss / max(len(loader), 1)
        if (epoch + 1) % 25 == 0 or epoch == 0:
            print(f"epoch {epoch + 1}/{args.epochs}: loss={avg_loss:.6f}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hidden": hidden,
            "obs_dim": states.shape[1],
            "act_dim": actions_norm.shape[1],
            "action_scale": action_scale,
            "demos": str(args.demos),
            "metadata": metadata,
        },
        output,
    )
    print(f"Saved model to {output}")
    return model, action_scale, metadata


def eval_model(model: BCNet, action_scale: float, metadata: dict, episodes: int, seed: int) -> None:
    from sim_rl.balance_car_env import BalanceCarEnv, BalanceCarParams

    params = BalanceCarParams(
        max_time_s=float(metadata.get("max_time_s", 10.0)),
        u_max=action_scale,
        obs_noise_std=0.0,
        init_theta1_range=float(metadata.get("init_theta1_range", 0.05)),
        init_theta2_range=float(metadata.get("init_theta2_range", 0.05)),
        init_omega_range=float(metadata.get("init_omega_range", 0.05)),
    )
    lengths = []
    failures = 0
    wheel_speeds = []
    model.eval()
    with torch.no_grad():
        for ep in range(episodes):
            env = BalanceCarEnv(params=params, seed=seed + ep)
            obs, _ = env.reset(seed=seed + ep)
            steps = 0
            wheel_sum = 0.0
            while True:
                action_norm = model(torch.from_numpy(obs).float().unsqueeze(0)).squeeze(0).numpy()
                action = np.clip(action_norm, -1.0, 1.0) * action_scale
                obs, _, term, trunc, info = env.step(action)
                wheel_sum += float(info.get("wheel_speed", 0.0))
                steps += 1
                if term or trunc:
                    failures += int(term)
                    break
            lengths.append(steps)
            wheel_speeds.append(wheel_sum / max(steps, 1))
    print(
        f"Eval: avg_steps={np.mean(lengths):.1f}, min={np.min(lengths)}, max={np.max(lengths)}, "
        f"failures={failures}/{episodes}, avg_wheel_speed={np.mean(wheel_speeds):.3f}"
    )
    print("lengths", lengths)


def main() -> None:
    args = parse_args()
    model, action_scale, metadata = train(args)
    if args.eval:
        eval_model(model, action_scale, metadata, args.eval_episodes, args.seed)


if __name__ == "__main__":
    main()
