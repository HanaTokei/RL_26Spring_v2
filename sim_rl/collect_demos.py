"""
Collect teacher demonstrations for BC training.

Teachers:
1. LQR: compute K manually from env A,B, u = -Kx
2. SAC (32x32): our best trained model

Outputs: (state, action) pairs saved to .npz

Usage:
    python collect_demos.py --n-episodes 1000 --output demos_lqr.npz
    python collect_demos.py --teacher sac --model runs/sac_v3/model.zip --output demos_sac.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim_rl.balance_car_env import BalanceCarEnv, BalanceCarParams


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", choices=["lqr", "sac"], default="lqr")
    p.add_argument("--model", type=str, help="Path to SAC model (required if teacher=sac)")
    p.add_argument("--output", required=True)
    p.add_argument("--n-episodes", type=int, default=500)
    p.add_argument("--max-steps", type=int, default=1000, help="Max steps per episode")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--env-seed", type=int, default=0)
    return p.parse_args()


def build_lqr_controller(A, B, Q=None, R=None):
    """
    Compute LQR K for 8-state, 2-action system.
    Uses iterative Riccati equation (no scipy).
    Q: 8x8 state cost matrix (default identity)
    R: 2x2 input cost matrix (default identity)
    """
    n, m = A.shape[0], B.shape[1]
    if Q is None:
        Q = np.eye(n)
    if R is None:
        R = np.eye(m)

    def dare(A, B, Q, R, max_iter=200, tol=1e-8):
        P = Q.copy()
        for _ in range(max_iter):
            R_inv = np.linalg.inv(R + B.T @ P @ B)
            term = A.T @ P @ B @ R_inv @ B.T @ P @ A
            P_new = A.T @ P @ A - term + Q
            if np.max(np.abs(P_new - P)) < tol:
                break
            P = P_new
        return P

    P = dare(A, B, Q, R)
    K = np.linalg.inv(R + B.T @ P @ B) @ B.T @ P @ A
    return K


def collect_lqr_demos(env_params, n_episodes, max_steps, seed):
    """Collect LQR demonstrations using normalized observation (matching RL interface)."""
    env = BalanceCarEnv(params=env_params, seed=seed)

    # Build LQR controller from env A, B (for raw state)
    A, B = env.A, env.B
    Q = np.diag([51.2938, 51.2938, 32.8281, 131.3123, 51.2938, 51.2938, 131.3123, 131.3123])
    R = 0.0005 * np.eye(2)
    K_raw = build_lqr_controller(A, B, Q=Q, R=R)

    # Scale factors used in _observe() normalization
    OBS_SCALE = np.array([10.0, 10.0, 10.0, 10.0, 0.8, 10.0, 1.0, 10.0], dtype=np.float64)
    # K_scaled works with normalized obs: obs_norm = obs_raw / OBS_SCALE
    # action = -K_raw @ obs_raw = -K_raw @ (obs_norm * OBS_SCALE) = -(K_raw * OBS_SCALE) @ obs_norm
    K = K_raw * OBS_SCALE

    states, actions = [], []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        ep_states, ep_actions = [], []

        for step in range(max_steps):
            action = -K @ obs
            action = np.clip(action, -200.0, 200.0)

            ep_states.append(obs.copy())
            ep_actions.append(action)

            obs, reward, term, trunc, info = env.step(action)
            if term or trunc:
                break

        states.extend(ep_states)
        actions.extend(ep_actions)

        if (ep + 1) % 100 == 0:
            print(f"  LQR episodes: {ep+1}/{n_episodes}")

    return np.array(states, dtype=np.float32), np.array(actions, dtype=np.float32)


def collect_sac_demos(model_path, env_params, n_episodes, max_steps, seed):
    """Collect SAC teacher demonstrations."""
    model = SAC.load(model_path)
    env = BalanceCarEnv(params=env_params, seed=seed)

    states, actions = [], []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        ep_states, ep_actions = [], []

        for step in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)
            action = np.clip(action, -200.0, 200.0)

            ep_states.append(obs.copy())
            ep_actions.append(action)

            obs, reward, term, trunc, info = env.step(action)
            if term or trunc:
                break

        states.extend(ep_states)
        actions.extend(ep_actions)

        if (ep + 1) % 100 == 0:
            print(f"  SAC episodes: {ep+1}/{n_episodes}")

    return np.array(states, dtype=np.float32), np.array(actions, dtype=np.float32)


def main():
    args = parse_args()

    env_params = BalanceCarParams(
        obs_noise_std=0.05,
        actuator_alpha=0.5,
        max_time_s=10.0,
        u_max=200.0,
    )

    print(f"Collecting {args.n_episodes} episodes from {args.teacher}...")

    if args.teacher == "lqr":
        states, actions = collect_lqr_demos(env_params, args.n_episodes, args.max_steps, args.seed)
    elif args.teacher == "sac":
        if not args.model:
            print("Error: --model required for sac teacher")
            sys.exit(1)
        states, actions = collect_sac_demos(args.model, env_params, args.n_episodes, args.max_steps, args.seed)
    else:
        print(f"Unknown teacher: {args.teacher}")
        sys.exit(1)

    output_path = Path(args.output)
    np.savez(output_path, states=states, actions=actions)
    print(f"Saved {len(states)} transitions to {output_path}")
    print(f"State shape: {states.shape}, Action shape: {actions.shape}")
    print(f"Action stats: mean={actions.mean():.2f}, std={actions.std():.2f}, min={actions.min():.2f}, max={actions.max():.2f}")


if __name__ == "__main__":
    main()