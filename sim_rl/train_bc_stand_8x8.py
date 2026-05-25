from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class BCStand8x8(nn.Module):
    """BC student for stand-up balance: 8 -> 8 -> 8 -> 2."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 8),
            nn.ReLU(),
            nn.Linear(8, 8),
            nn.ReLU(),
            nn.Linear(8, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demos", default="sim_rl/demos_sac_v4_clean.npz")
    parser.add_argument("--output", default="runs/sac_v4_clean/bc_sac_stand_8x8_ep500.pt")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--normalize-actions", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-seed", type=int, default=1000)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def resolve_path(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return ROOT / candidate


def load_demos(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    states = data["states"].astype(np.float32)
    actions = data["actions"].astype(np.float32)
    if states.shape[1] != 8:
        raise ValueError(f"expected 8-dim states, got {states.shape}")
    if actions.shape[1] != 2:
        raise ValueError(f"expected 2-dim actions, got {actions.shape}")
    return states, actions


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device(name)


def evaluate_closed_loop(
    model: nn.Module,
    episodes: int,
    seed: int,
    device: torch.device,
    action_mean: np.ndarray | None = None,
    action_std: np.ndarray | None = None,
) -> dict:
    from sim_rl.balance_car_env import BalanceCarEnv, BalanceCarParams

    params = BalanceCarParams(
        obs_noise_std=0.0,
        max_time_s=10.0,
        u_max=200.0,
    )

    lengths: list[int] = []
    failures = 0
    mean_abs_u: list[float] = []
    max_abs_u: list[float] = []
    model.eval()

    with torch.no_grad():
        for ep in range(episodes):
            env = BalanceCarEnv(params=params, seed=seed + ep)
            obs, _ = env.reset(seed=seed + ep)
            steps = 0
            abs_actions: list[np.ndarray] = []

            while True:
                x = torch.from_numpy(obs).float().unsqueeze(0).to(device)
                action = model(x).squeeze(0).detach().cpu().numpy()
                if action_mean is not None and action_std is not None:
                    action = action * action_std + action_mean
                action = np.clip(action, -200.0, 200.0)
                abs_actions.append(np.abs(action))
                obs, _, terminated, truncated, _ = env.step(action)
                steps += 1
                if terminated or truncated:
                    failures += int(terminated)
                    break

            lengths.append(steps)
            stacked = np.asarray(abs_actions, dtype=np.float32)
            mean_abs_u.append(float(stacked.mean()))
            max_abs_u.append(float(stacked.max()))

    arr = np.asarray(lengths, dtype=np.float32)
    return {
        "episodes": episodes,
        "seed": seed,
        "avg_steps": float(arr.mean()),
        "std_steps": float(arr.std()),
        "min_steps": int(arr.min()),
        "max_steps": int(arr.max()),
        "failures_terminated": int(failures),
        "failures_lt_300": int((arr < 300).sum()),
        "full_1000": int((arr >= 1000).sum()),
        "mean_abs_u": float(np.mean(mean_abs_u)),
        "max_abs_u_mean": float(np.mean(max_abs_u)),
        "max_abs_u": float(np.max(max_abs_u)),
        "lengths": [int(x) for x in lengths],
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = choose_device(args.device)
    demos_path = resolve_path(args.demos)
    output_path = resolve_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    states, actions = load_demos(demos_path)
    print(f"Loaded demos: {demos_path}")
    print(f"states={states.shape}, actions={actions.shape}")
    print(
        "action stats: "
        f"mean={actions.mean(axis=0)}, std={actions.std(axis=0)}, "
        f"min={actions.min(axis=0)}, max={actions.max(axis=0)}"
    )
    print("Architecture: 8 -> 8 -> 8 -> 2")
    print(f"Device: {device}")

    action_mean = None
    action_std = None
    train_targets = actions
    if args.normalize_actions:
        action_mean = actions.mean(axis=0).astype(np.float32)
        action_std = actions.std(axis=0).astype(np.float32)
        action_std = np.maximum(action_std, 1e-6).astype(np.float32)
        train_targets = ((actions - action_mean) / action_std).astype(np.float32)
        print(f"Normalized action targets: mean={action_mean}, std={action_std}")

    dataset = TensorDataset(torch.from_numpy(states), torch.from_numpy(train_targets))
    val_len = int(round(len(dataset) * float(args.val_ratio)))
    train_len = len(dataset) - val_len
    generator = torch.Generator().manual_seed(args.seed)
    train_set, val_set = random_split(dataset, [train_len, val_len], generator=generator)

    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, drop_last=False)

    model = BCStand8x8().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            pred = model(batch_x)
            loss = loss_fn(pred, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(batch_x)
            train_count += len(batch_x)

        model.eval()
        val_loss_sum = 0.0
        val_count = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                pred = model(batch_x)
                loss = loss_fn(pred, batch_y)
                val_loss_sum += float(loss.item()) * len(batch_x)
                val_count += len(batch_x)

        train_loss = train_loss_sum / max(train_count, 1)
        val_loss = val_loss_sum / max(val_count, 1)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:04d}/{args.epochs}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")

    eval_result = evaluate_closed_loop(
        model,
        args.eval_episodes,
        args.eval_seed,
        device,
        action_mean=action_mean,
        action_std=action_std,
    )
    print(
        "Eval: "
        f"avg_steps={eval_result['avg_steps']:.2f}, min={eval_result['min_steps']}, "
        f"max={eval_result['max_steps']}, failures<300={eval_result['failures_lt_300']}/{args.eval_episodes}, "
        f"full1000={eval_result['full_1000']}/{args.eval_episodes}"
    )

    checkpoint = {
        "state_dict": model.state_dict(),
        "arch": [8, 8, 8, 2],
        "activation": "relu",
        "obs_dim": 8,
        "act_dim": 2,
        "action_scale": "raw [-200, 200]",
        "normalize_actions": bool(args.normalize_actions),
        "action_mean": None if action_mean is None else action_mean.tolist(),
        "action_std": None if action_std is None else action_std.tolist(),
        "obs_format": [
            "theta_L/10",
            "theta_R/10",
            "theta_L_dot/10",
            "theta_R_dot/10",
            "theta_1/0.8",
            "theta_dot_1/10",
            "theta_2/1",
            "theta_dot_2/10",
        ],
        "demos": str(demos_path),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "eval": eval_result,
    }
    torch.save(checkpoint, output_path)

    json_path = output_path.with_suffix(".json")
    json_path.write_text(
        json.dumps(
            {k: v for k, v in checkpoint.items() if k != "state_dict"} | {"history": history},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved model: {output_path}")
    print(f"Saved metadata: {json_path}")


if __name__ == "__main__":
    main()
