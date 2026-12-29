#!/usr/bin/env python3
"""Train a MaskablePPO agent for Poka.

Examples::

    python train.py --players 2 --opponent heuristic --timesteps 200000
    python train.py --players 4 --opponent mixed --timesteps 500000 --seed 7

The CSV logger writes PPO losses and custom win-rate metrics to ``--log-dir``.
Optional behavioural-cloning warm-up reads human decision data from a JSONL
file (see README.md and ``play.py --record``).
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure

from kadi.encoding import ACTION_SPACE_SIZE, OBSERVATION_SIZE
from kadi.env import PokaEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Poka MaskablePPO agent")
    parser.add_argument("--players", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument(
        "--opponent",
        choices=("random", "heuristic", "mixed"),
        default="random",
    )
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--n-steps", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--output", default="models/poka_ppo")
    parser.add_argument("--log-freq", type=int, default=1000)
    parser.add_argument("--save-freq", type=int, default=50_000)
    parser.add_argument(
        "--warmup-data",
        default=None,
        help="JSONL file of human decisions for supervised warm-up",
    )
    parser.add_argument("--bc-epochs", type=int, default=3)
    parser.add_argument("--bc-batch-size", type=int, default=256)
    parser.add_argument("--bc-learning-rate", type=float, default=1e-3)
    return parser.parse_args()


def load_warmup_data(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load ``{"obs", "action_mask", "action"}`` JSONL records."""

    observations: list[list[float]] = []
    masks: list[list[bool]] = []
    actions: list[int] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            obs = record["obs"]
            mask = record["action_mask"]
            action = int(record["action"])
            if len(obs) != OBSERVATION_SIZE:
                raise ValueError(
                    f"{path}:{line_number}: obs has {len(obs)} values, "
                    f"expected {OBSERVATION_SIZE}"
                )
            if len(mask) != ACTION_SPACE_SIZE:
                raise ValueError(
                    f"{path}:{line_number}: action_mask has {len(mask)} values, "
                    f"expected {ACTION_SPACE_SIZE}"
                )
            if not 0 <= action < ACTION_SPACE_SIZE:
                raise ValueError(f"{path}:{line_number}: action out of range")
            if not mask[action]:
                raise ValueError(
                    f"{path}:{line_number}: recorded action is masked out"
                )
            observations.append(obs)
            masks.append(mask)
            actions.append(action)

    if not observations:
        raise ValueError(f"No warm-up records found in {path}")

    return (
        np.asarray(observations, dtype=np.float32),
        np.asarray(masks, dtype=np.bool_),
        np.asarray(actions, dtype=np.int64),
    )


def behaviour_clone(
    model: MaskablePPO,
    data_path: str,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> None:
    """Supervised warm-up of the policy on human actions.

    This assumes the default MLP policy.  It optimises the same action logits
    that PPO uses, applying the recorded action mask.
    """

    import torch
    import torch.nn.functional as F

    observations, masks, actions = load_warmup_data(data_path)
    device = torch.device(model.device)

    obs_t = torch.as_tensor(observations, dtype=torch.float32, device=device)
    mask_t = torch.as_tensor(masks, dtype=torch.bool, device=device)
    actions_t = torch.as_tensor(actions, dtype=torch.long, device=device)

    optimizer = torch.optim.Adam(model.policy.parameters(), lr=learning_rate)
    model.policy.set_training_mode(True)

    n = len(obs_t)
    print(
        f"[warmup] {n} human decisions, {epochs} epochs, "
        f"batch={batch_size}, lr={learning_rate}"
    )
    for epoch in range(epochs):
        permutation = torch.randperm(n, device=device)
        total_loss = 0.0
        correct = 0
        seen = 0
        for start in range(0, n, batch_size):
            indices = permutation[start : start + batch_size]
            features = model.policy.extract_features(obs_t[indices])
            if isinstance(features, tuple):
                pi_features = features[0]
            else:
                pi_features = features
            latent_pi = model.policy.mlp_extractor.forward_actor(pi_features)
            logits = model.policy.action_net(latent_pi)
            logits = logits.masked_fill(
                ~mask_t[indices], torch.finfo(logits.dtype).min
            )
            loss = F.cross_entropy(logits, actions_t[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_len = len(indices)
            total_loss += loss.item() * batch_len
            correct += int((logits.argmax(dim=1) == actions_t[indices]).sum().item())
            seen += batch_len

        print(
            f"[warmup] epoch {epoch + 1}/{epochs}: "
            f"loss={total_loss / max(seen, 1):.4f} "
            f"accuracy={correct / max(seen, 1):.3f}"
        )

    model.policy.set_training_mode(True)


class PokaMetricsCallback(BaseCallback):
    """Log Poka outcomes and save periodic checkpoints."""

    def __init__(
        self,
        *,
        save_path: str,
        log_freq: int = 1000,
        save_freq: int = 0,
        window: int = 100,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.save_path = save_path
        self.log_freq = log_freq
        self.save_freq = save_freq
        self.window = window
        self.outcomes: deque[str] = deque(maxlen=window)
        self.lengths: deque[int] = deque(maxlen=window)
        self.total_episodes = 0

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])
        for done, info in zip(dones, infos):
            if not done:
                continue
            winner = info.get("winner")
            if winner == 0:
                outcome = "win"
            elif winner is not None:
                outcome = "loss"
            elif info.get("is_draw"):
                outcome = "draw"
            else:
                outcome = "truncated"
            self.outcomes.append(outcome)
            self.lengths.append(int(info.get("move_count", 0)))
            self.total_episodes += 1

        if self.total_episodes > 0 and self.n_calls % max(self.log_freq, 1) == 0:
            n = len(self.outcomes)
            self.logger.record(
                "poka/win_rate", sum(o == "win" for o in self.outcomes) / n
            )
            self.logger.record(
                "poka/loss_rate", sum(o == "loss" for o in self.outcomes) / n
            )
            self.logger.record(
                "poka/draw_rate", sum(o == "draw" for o in self.outcomes) / n
            )
            self.logger.record(
                "poka/truncation_rate",
                sum(o == "truncated" for o in self.outcomes) / n,
            )
            self.logger.record(
                "poka/avg_episode_length", float(np.mean(self.lengths))
            )
            self.logger.record("poka/total_episodes", self.total_episodes)

        if self.save_freq and self.num_timesteps % self.save_freq == 0:
            Path(self.save_path).parent.mkdir(parents=True, exist_ok=True)
            checkpoint = f"{self.save_path}_{self.num_timesteps}"
            self.model.save(checkpoint)
            if self.verbose:
                print(f"[checkpoint] {checkpoint}.zip")

        return True


def main() -> int:
    args = parse_args()
    if args.timesteps <= 0:
        raise ValueError("--timesteps must be positive")
    if args.n_steps <= 0 or args.batch_size <= 0:
        raise ValueError("--n-steps and --batch-size must be positive")
    if args.n_epochs < 0 or args.hidden <= 0:
        raise ValueError("--n-epochs must be non-negative and --hidden positive")

    seed = args.seed
    env = PokaEnv(
        num_players=args.players,
        opponent=args.opponent,
        max_steps=args.max_steps,
        seed=seed,
    )

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = configure(str(log_dir), ["stdout", "csv"])

    model = MaskablePPO(
        "MlpPolicy",
        env,
        verbose=1,
        seed=seed,
        device=args.device,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        policy_kwargs={"net_arch": [args.hidden, args.hidden]},
    )
    model.set_logger(logger)

    if args.warmup_data:
        behaviour_clone(
            model,
            args.warmup_data,
            epochs=args.bc_epochs,
            batch_size=args.bc_batch_size,
            learning_rate=args.bc_learning_rate,
        )

    callback = PokaMetricsCallback(
        save_path=args.output,
        log_freq=args.log_freq,
        save_freq=args.save_freq,
        window=100,
        verbose=1,
    )
    print(
        f"Training MaskablePPO | players={args.players} | "
        f"opponent={args.opponent} | timesteps={args.timesteps} | seed={seed}"
    )
    model.learn(total_timesteps=args.timesteps, callback=callback, progress_bar=False)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output))
    saved_model = output if output.suffix == ".zip" else output.with_suffix(".zip")
    config_path = output.with_suffix(".json")
    config = vars(args).copy()
    config["trained_timesteps"] = int(model.num_timesteps)
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Saved model to {saved_model}")
    print(f"Saved config to {config_path}")
    print(f"CSV logs in {log_dir / 'progress.csv'}")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
