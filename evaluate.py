#!/usr/bin/env python3
"""Evaluate a trained MaskablePPO Poka agent.

Example::

    python evaluate.py --model models/poka_ppo.zip --episodes 200 \
        --players 4 --opponent heuristic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO

from kadi.env import PokaEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Poka agent")
    parser.add_argument("--model", default="models/poka_ppo.zip")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--players", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument(
        "--opponent",
        choices=("random", "heuristic", "mixed"),
        default="heuristic",
    )
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="sample actions instead of using the deterministic policy",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="optional path for a JSON summary",
    )
    return parser.parse_args()


def _resolve_model_path(path: str) -> str:
    candidate = Path(path)
    if candidate.exists():
        return str(candidate)
    if candidate.suffix != ".zip":
        zipped = candidate.with_suffix(".zip")
        if zipped.exists():
            return str(zipped)
    raise FileNotFoundError(f"Model not found: {path}")


def main() -> int:
    args = parse_args()
    if args.episodes <= 0:
        raise ValueError("--episodes must be positive")

    model = MaskablePPO.load(_resolve_model_path(args.model), device=args.device)
    env = PokaEnv(
        num_players=args.players,
        opponent=args.opponent,
        max_steps=args.max_steps,
        seed=args.seed,
    )

    wins = losses = draws = truncations = 0
    rewards: list[float] = []
    lengths: list[int] = []

    for episode in range(args.episodes):
        obs, info = env.reset(seed=args.seed + episode)
        total_reward = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            mask = env.action_masks()
            action, _ = model.predict(
                obs,
                action_masks=mask,
                deterministic=not args.stochastic,
            )
            obs, reward, terminated, truncated, info = env.step(int(action))
            total_reward += float(reward)

        rewards.append(total_reward)
        lengths.append(int(info["move_count"]))
        if info["winner"] == env.agent_player:
            wins += 1
        elif info["winner"] is not None:
            losses += 1
        elif info["is_draw"]:
            draws += 1
        else:
            truncations += 1

    episodes = args.episodes
    summary = {
        "model": args.model,
        "episodes": episodes,
        "players": args.players,
        "opponent": args.opponent,
        "seed": args.seed,
        "stochastic": bool(args.stochastic),
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "truncations": truncations,
        "win_rate": wins / episodes,
        "loss_rate": losses / episodes,
        "draw_rate": draws / episodes,
        "truncation_rate": truncations / episodes,
        "mean_reward": float(np.mean(rewards)),
        "mean_episode_moves": float(np.mean(lengths)),
        "min_episode_moves": int(np.min(lengths)),
        "max_episode_moves": int(np.max(lengths)),
    }

    print(json.dumps(summary, indent=2))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved summary to {output}")

    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
