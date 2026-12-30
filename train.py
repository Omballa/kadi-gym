#!/usr/bin/env python3
"""Train a MaskablePPO agent for Poka.

Examples::

    python train.py --players 2 --opponent mixed --timesteps 200000
    python train.py --players 4 --opponent mixed --timesteps 500000 --seed 7

The CSV logger writes PPO losses and custom win-rate metrics to ``--log-dir``.
A fixed-seed evaluation callback logs held-out ``eval/*`` metrics and saves a
separate best checkpoint.  Optional behavioural-cloning warm-up reads human
decision data from a JSONL file (see README.md and ``play.py --record``).
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from functools import partial
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecMonitor,
)

from kadi.encoding import (
    ACTION_SPACE_SIZE,
    OBSERVATION_SIZE,
    OBSERVATION_VERSION,
    observation_size,
)
from kadi.env import PokaEnv
from kadi.evaluation import (
    evaluate_model,
    infer_model_obs_version,
    load_model_sidecar,
    resolve_model_path,
)

VALID_OPPONENTS = ("random", "heuristic", "mixed", "pool")
VALID_EVAL_OPPONENTS = ("random", "heuristic", "mixed")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Poka MaskablePPO agent")
    parser.add_argument("--players", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument(
        "--opponent",
        choices=VALID_OPPONENTS,
        default="random",
        help=(
            "Opponent policy. 'pool' samples per seat from random, heuristic "
            "and --league-models (or mixed when no league models are given)."
        ),
    )
    parser.add_argument(
        "--league-models",
        nargs="*",
        default=None,
        help="Saved MaskablePPO .zip paths to include in the --opponent pool.",
    )
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--n-steps", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--lr-schedule",
        choices=("constant", "linear"),
        default="constant",
    )
    parser.add_argument(
        "--lr-end",
        type=float,
        default=0.0,
        help="Final learning rate for --lr-schedule linear.",
    )
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument(
        "--pi-hidden",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit actor hidden widths (overrides --hidden).",
    )
    parser.add_argument(
        "--vf-hidden",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit critic hidden widths (overrides --hidden).",
    )
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument(
        "--vec-env",
        choices=("dummy", "subproc"),
        default="dummy",
        help="Vectorised environment type when --n-envs > 1.",
    )
    parser.add_argument(
        "--init-from",
        default=None,
        help="Optional saved MaskablePPO .zip to continue/fine-tune from.",
    )
    parser.add_argument(
        "--obs-version",
        type=int,
        choices=(1, 2),
        default=None,
        help="Observation schema version (default: match --init-from or v2).",
    )
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--output", default="models/poka_ppo")
    parser.add_argument(
        "--best-output",
        default=None,
        help="Best-checkpoint base path (default: <output>_best).",
    )
    parser.add_argument("--log-freq", type=int, default=1000)
    parser.add_argument("--save-freq", type=int, default=50_000)
    parser.add_argument(
        "--snapshot-freq",
        type=int,
        default=0,
        help=(
            "With --opponent pool, save a frozen snapshot this often and add "
            "it to the opponent pool (0 disables)."
        ),
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=100_000,
        help="Fixed-seed evaluation interval in timesteps (0 disables periodic).",
    )
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-seed", type=int, default=10_000)
    parser.add_argument(
        "--eval-opponents",
        nargs="+",
        choices=VALID_EVAL_OPPONENTS,
        default=None,
        help="Opponents for held-out evaluation (default: random heuristic mixed).",
    )
    parser.add_argument(
        "--warmup-data",
        default=None,
        help="JSONL file of human decisions for supervised warm-up",
    )
    parser.add_argument("--bc-epochs", type=int, default=3)
    parser.add_argument("--bc-batch-size", type=int, default=256)
    parser.add_argument("--bc-learning-rate", type=float, default=1e-3)
    return parser.parse_args(argv)


def _base_path(path: str | Path) -> Path:
    """Strip a trailing ``.zip`` from a model path."""

    candidate = Path(path)
    if candidate.suffix == ".zip":
        return candidate.with_suffix("")
    return candidate


def _zip_path(base: Path) -> Path:
    return Path(f"{base}.zip")


def _json_path(base: Path) -> Path:
    return Path(f"{base}.json")


def _linear_schedule(start: float, end: float):
    def schedule(progress_remaining: float) -> float:
        return end + (start - end) * progress_remaining

    return schedule


def _resolve_lr(args: argparse.Namespace):
    if args.lr_schedule == "linear":
        return _linear_schedule(args.learning_rate, args.lr_end)
    return args.learning_rate


def _policy_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    if args.pi_hidden is not None or args.vf_hidden is not None:
        default = [args.hidden, args.hidden]
        pi = list(args.pi_hidden) if args.pi_hidden is not None else default
        vf = list(args.vf_hidden) if args.vf_hidden is not None else default
        return {"net_arch": {"pi": pi, "vf": vf}}
    return {"net_arch": [args.hidden, args.hidden]}


def _build_env(config: dict[str, Any], rank: int = 0) -> PokaEnv:
    return PokaEnv(
        num_players=config["num_players"],
        opponent=config["opponent"],
        max_steps=config["max_steps"],
        seed=config["seed"] + rank,
        obs_version=config["obs_version"],
    )


def _make_vec_env(config: dict[str, Any], *, n_envs: int, vec_env: str):
    factories = [partial(_build_env, config, rank) for rank in range(n_envs)]
    if vec_env == "subproc":
        vec = SubprocVecEnv(factories)
    else:
        vec = DummyVecEnv(factories)
    return VecMonitor(vec)


def _build_opponent_arg(args: argparse.Namespace) -> Any:
    if args.opponent != "pool":
        if args.league_models:
            raise ValueError("--league-models is only used with --opponent pool")
        return args.opponent
    pool: list[str] = ["random", "heuristic"]
    if args.league_models:
        for raw in args.league_models:
            pool.append(str(resolve_model_path(raw)))
    else:
        pool.append("mixed")
    return pool


def load_warmup_data(
    path: str, expected_obs_size: int = OBSERVATION_SIZE
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
            if len(obs) != expected_obs_size:
                raise ValueError(
                    f"{path}:{line_number}: obs has {len(obs)} values, "
                    f"expected {expected_obs_size}"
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
    expected_obs_size: int = OBSERVATION_SIZE,
) -> None:
    """Supervised warm-up of the policy on human actions.

    This assumes the default MLP policy.  It optimises the same action logits
    that PPO uses, applying the recorded action mask.
    """

    import torch
    import torch.nn.functional as F

    observations, masks, actions = load_warmup_data(
        data_path, expected_obs_size=expected_obs_size
    )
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
    """Log Poka outcomes, save checkpoints and expose shared support code."""

    def __init__(
        self,
        *,
        save_base: Path,
        log_freq: int = 1000,
        save_freq: int = 0,
        window: int = 100,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.save_base = save_base
        self.log_freq = max(log_freq, 1)
        self.save_freq = save_freq
        self.window = window
        self.outcomes: deque[str] = deque(maxlen=window)
        self.lengths: deque[int] = deque(maxlen=window)
        self.total_episodes = 0
        self._next_log = self.log_freq
        self._last_save_bucket = 0

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])
        if isinstance(dones, (bool, np.bool_)):
            dones = [dones]
        else:
            dones = list(np.asarray(dones).reshape(-1))
        if isinstance(infos, dict):
            infos = [infos]

        for done, info in zip(dones, infos):
            if not bool(done) or not isinstance(info, dict):
                continue
            final_info = info.get("final_info")
            if "winner" not in info and isinstance(final_info, dict):
                info = final_info
            if "winner" not in info:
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

        if self.total_episodes > 0 and self.num_timesteps >= self._next_log:
            while self.num_timesteps >= self._next_log:
                self._next_log += self.log_freq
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

        if self.save_freq and self.save_freq > 0:
            bucket = self.num_timesteps // self.save_freq
            if bucket > self._last_save_bucket and self.num_timesteps > 0:
                self._last_save_bucket = bucket
                checkpoint = Path(f"{self.save_base}_{self.num_timesteps}")
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                self.model.save(str(checkpoint))
                if self.verbose:
                    print(f"[checkpoint] {checkpoint}.zip")

        return True


class FixedSeedEvalCallback(BaseCallback):
    """Paired fixed-seed deterministic evaluation and best-checkpoint saving.

    Every evaluation runs the same seeds against every configured opponent and
    logs ``eval/*`` rates to the training CSV.  The checkpoint with the best
    mean win rate across opponents is saved separately from the final model.
    """

    def __init__(
        self,
        *,
        eval_freq: int,
        n_eval_episodes: int,
        eval_seed: int,
        players: int,
        opponents: Sequence[str],
        max_steps: int,
        obs_version: int,
        best_base: Path,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.eval_freq = max(int(eval_freq), 0)
        self.n_eval_episodes = int(n_eval_episodes)
        self.eval_seed = int(eval_seed)
        self.players = int(players)
        self.opponents = list(opponents)
        self.max_steps = int(max_steps)
        self.obs_version = int(obs_version)
        self.best_base = best_base
        self.best_score: tuple[float, float] | None = None
        self.best_timesteps: int | None = None
        self.best_summary: dict[str, Any] | None = None
        self.evaluations: list[dict[str, Any]] = []
        self._last_bucket = 0

    def _on_step(self) -> bool:
        if self.eval_freq <= 0:
            return True
        bucket = self.num_timesteps // self.eval_freq
        if bucket > self._last_bucket and self.num_timesteps > 0:
            self._last_bucket = bucket
            self.evaluate_and_maybe_save(log=True, dump=False)
        return True

    def evaluate_and_maybe_save(
        self, *, log: bool = True, dump: bool = False
    ) -> dict[str, Any]:
        training_mode = self.model.policy.training
        self.model.policy.set_training_mode(False)
        per_opponent: dict[str, dict[str, Any]] = {}
        try:
            for opponent in self.opponents:
                per_opponent[opponent] = evaluate_model(
                    self.model,
                    players=self.players,
                    opponent=opponent,
                    episodes=self.n_eval_episodes,
                    seed=self.eval_seed,
                    max_steps=self.max_steps,
                    obs_version=self.obs_version,
                    deterministic=True,
                )
        finally:
            self.model.policy.set_training_mode(training_mode)

        count = max(len(per_opponent), 1)
        mean_win = sum(s["win_rate"] for s in per_opponent.values()) / count
        mean_loss = sum(s["loss_rate"] for s in per_opponent.values()) / count
        mean_draw = sum(s["draw_rate"] for s in per_opponent.values()) / count
        mean_trunc = sum(s["truncation_rate"] for s in per_opponent.values()) / count
        mean_reward = sum(s["mean_reward"] for s in per_opponent.values()) / count
        mean_moves = (
            sum(s["mean_episode_moves"] for s in per_opponent.values()) / count
        )
        summary = {
            "timesteps": int(self.num_timesteps),
            "episodes_per_opponent": self.n_eval_episodes,
            "eval_seed": self.eval_seed,
            "mean_win_rate": mean_win,
            "mean_loss_rate": mean_loss,
            "mean_draw_rate": mean_draw,
            "mean_truncation_rate": mean_trunc,
            "mean_reward": mean_reward,
            "mean_episode_moves": mean_moves,
            "opponents": per_opponent,
        }
        self.evaluations.append(summary)

        if log and self.logger is not None:
            self.logger.record("eval/win_rate", mean_win)
            self.logger.record("eval/loss_rate", mean_loss)
            self.logger.record("eval/draw_rate", mean_draw)
            self.logger.record("eval/truncation_rate", mean_trunc)
            self.logger.record("eval/mean_reward", mean_reward)
            self.logger.record("eval/mean_moves", mean_moves)
            self.logger.record(
                "eval/episodes_total", self.n_eval_episodes * count
            )
            for opponent, item in per_opponent.items():
                self.logger.record(
                    f"eval_{opponent}/win_rate", item["win_rate"]
                )
                self.logger.record(
                    f"eval_{opponent}/mean_reward", item["mean_reward"]
                )
            if dump:
                self.logger.dump(step=self.num_timesteps)

        score = (mean_win, mean_reward)
        if self.best_score is None or score > self.best_score:
            self.best_score = score
            self.best_timesteps = int(self.num_timesteps)
            self.best_summary = summary
            self.best_base.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.best_base))
            eval_path = Path(f"{self.best_base}.eval.json")
            eval_path.write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            if self.verbose:
                print(
                    f"[best] step={self.num_timesteps} "
                    f"mean_eval_win={mean_win:.3f} -> {self.best_base}.zip"
                )
        return summary


class LeagueSnapshotCallback(BaseCallback):
    """Freeze periodic policy snapshots and add them to the opponent pool."""

    def __init__(
        self,
        *,
        save_base: Path,
        pool: list[str],
        freq: int,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.save_base = save_base
        self.pool = list(pool)
        self.freq = int(freq)
        self.snapshots: list[str] = []
        self._last_bucket = 0

    def _on_step(self) -> bool:
        if self.freq <= 0 or self.num_timesteps <= 0:
            return True
        bucket = self.num_timesteps // self.freq
        if bucket <= self._last_bucket:
            return True
        self._last_bucket = bucket
        snapshot_base = Path(f"{self.save_base}_snapshot_{self.num_timesteps}")
        snapshot_base.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(snapshot_base))
        snapshot_path = str(_zip_path(snapshot_base))
        self.snapshots.append(snapshot_path)
        self.pool.append(snapshot_path)
        try:
            self.training_env.env_method("set_opponent_pool", list(self.pool))
        except Exception as exc:  # pragma: no cover - defensive
            if self.verbose:
                print(f"[league] could not update env pool: {exc}")
        if self.logger is not None:
            self.logger.record("league/pool_size", len(self.pool))
            self.logger.record("league/snapshots", len(self.snapshots))
        if self.verbose:
            print(f"[league] added frozen snapshot {snapshot_path}")
        return True


def _sidecar_config(
    args: argparse.Namespace,
    *,
    model: MaskablePPO,
    env_obs_version: int,
    output_base: Path,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data = vars(args).copy() if config is None else dict(config)
    data["obs_version"] = env_obs_version
    data["observation_size"] = observation_size(env_obs_version)
    data["net_arch"] = _policy_kwargs(args)["net_arch"]
    data["parent_model"] = (
        str(resolve_model_path(args.init_from)) if args.init_from else None
    )
    data["trained_timesteps"] = int(model.num_timesteps)
    data["output"] = str(output_base)
    data["model_path"] = str(_zip_path(output_base))
    return data


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.timesteps <= 0:
        raise ValueError("--timesteps must be positive")
    if args.n_steps <= 0 or args.batch_size <= 0:
        raise ValueError("--n-steps and --batch-size must be positive")
    if args.n_epochs < 0 or args.hidden <= 0:
        raise ValueError("--n-epochs must be non-negative and --hidden positive")
    if not 0.0 <= args.gamma <= 1.0:
        raise ValueError("--gamma must be in [0, 1]")
    if not 0.0 <= args.gae_lambda <= 1.0:
        raise ValueError("--gae-lambda must be in [0, 1]")
    if args.n_envs <= 0:
        raise ValueError("--n-envs must be positive")
    if args.eval_freq < 0 or args.eval_episodes <= 0:
        raise ValueError("--eval-freq must be >= 0 and --eval-episodes positive")
    if args.snapshot_freq < 0:
        raise ValueError("--snapshot-freq must be >= 0")
    if args.snapshot_freq > 0 and args.opponent != "pool":
        raise ValueError("--snapshot-freq requires --opponent pool")
    if args.eval_opponents is None:
        eval_opponents = list(VALID_EVAL_OPPONENTS)
    else:
        eval_opponents = list(dict.fromkeys(args.eval_opponents))

    seed = args.seed
    output_base = _base_path(args.output)
    best_base = (
        _base_path(args.best_output)
        if args.best_output
        else Path(f"{output_base}_best")
    )

    parent_model: MaskablePPO | None = None
    if args.init_from:
        parent_path = resolve_model_path(args.init_from)
        probe_model = MaskablePPO.load(str(parent_path), device=args.device)
        inferred_obs_version = infer_model_obs_version(probe_model)
        obs_version = (
            args.obs_version
            if args.obs_version is not None
            else inferred_obs_version
        )
    else:
        obs_version = (
            args.obs_version
            if args.obs_version is not None
            else OBSERVATION_VERSION
        )

    opponent_arg = _build_opponent_arg(args)
    env_config = {
        "num_players": args.players,
        "opponent": opponent_arg,
        "max_steps": args.max_steps,
        "seed": seed,
        "obs_version": obs_version,
    }
    if args.n_envs == 1:
        env = PokaEnv(
            num_players=args.players,
            opponent=opponent_arg,
            max_steps=args.max_steps,
            seed=seed,
            obs_version=obs_version,
        )
    else:
        env = _make_vec_env(
            env_config, n_envs=args.n_envs, vec_env=args.vec_env
        )

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = configure(str(log_dir), ["stdout", "csv"])

    lr_value = _resolve_lr(args)
    model_kwargs = dict(
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        learning_rate=lr_value,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        seed=seed,
    )

    if args.init_from:
        parent_model = MaskablePPO.load(
            str(resolve_model_path(args.init_from)),
            env=env,
            device=args.device,
            **model_kwargs,
        )
        model = parent_model
    else:
        model = MaskablePPO(
            "MlpPolicy",
            env,
            verbose=1,
            device=args.device,
            policy_kwargs=_policy_kwargs(args),
            **model_kwargs,
        )
    model.set_logger(logger)

    if args.warmup_data:
        behaviour_clone(
            model,
            args.warmup_data,
            epochs=args.bc_epochs,
            batch_size=args.bc_batch_size,
            learning_rate=args.bc_learning_rate,
            expected_obs_size=observation_size(obs_version),
        )

    metrics_callback = PokaMetricsCallback(
        save_base=output_base,
        log_freq=args.log_freq,
        save_freq=args.save_freq,
        window=100,
        verbose=1,
    )
    eval_callback = FixedSeedEvalCallback(
        eval_freq=args.eval_freq,
        n_eval_episodes=args.eval_episodes,
        eval_seed=args.eval_seed,
        players=args.players,
        opponents=eval_opponents,
        max_steps=args.max_steps,
        obs_version=obs_version,
        best_base=best_base,
        verbose=1,
    )
    callbacks: list[BaseCallback] = [metrics_callback, eval_callback]
    league_callback: LeagueSnapshotCallback | None = None
    if args.snapshot_freq > 0 and args.opponent == "pool":
        league_callback = LeagueSnapshotCallback(
            save_base=output_base,
            pool=[
                str(item) if not isinstance(item, str) else item
                for item in (opponent_arg if isinstance(opponent_arg, list) else [])
            ],
            freq=args.snapshot_freq,
            verbose=1,
        )
        callbacks.append(league_callback)

    print(
        f"Training MaskablePPO | players={args.players} | "
        f"opponent={args.opponent} | timesteps={args.timesteps} | seed={seed} | "
        f"obs=v{obs_version} | n_envs={args.n_envs} | "
        f"gamma={args.gamma} | gae_lambda={args.gae_lambda}"
    )
    model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=False)

    # Final paired evaluation (kept in the CSV and saved as final_eval.json).
    final_eval = eval_callback.evaluate_and_maybe_save(log=True, dump=True)
    final_eval_path = log_dir / "final_eval.json"
    final_eval_path.write_text(json.dumps(final_eval, indent=2), encoding="utf-8")

    output_base.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_base))
    config = _sidecar_config(
        args, model=model, env_obs_version=obs_version, output_base=output_base
    )
    if args.init_from:
        parent_sidecar = load_model_sidecar(args.init_from) or {}
        if parent_sidecar.get("net_arch") is not None:
            config["net_arch"] = parent_sidecar["net_arch"]
    config["eval_opponents"] = eval_opponents
    config["eval_final"] = final_eval
    config["best_model"] = (
        str(_zip_path(best_base)) if eval_callback.best_summary is not None else None
    )
    config["best_timesteps"] = eval_callback.best_timesteps
    config["best_eval"] = eval_callback.best_summary
    config["league_snapshots"] = (
        league_callback.snapshots if league_callback is not None else []
    )
    _json_path(output_base).write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    if eval_callback.best_summary is not None:
        best_config = dict(config)
        best_config["source_model"] = str(_zip_path(output_base))
        best_config["best_source_timesteps"] = eval_callback.best_timesteps
        best_config["best_eval"] = eval_callback.best_summary
        best_config["model_path"] = str(_zip_path(best_base))
        best_config["output"] = str(best_base)
        _json_path(best_base).write_text(
            json.dumps(best_config, indent=2), encoding="utf-8"
        )

    print(f"Saved model to {_zip_path(output_base)}")
    print(f"Saved config to {_json_path(output_base)}")
    if eval_callback.best_summary is not None:
        print(f"Saved best checkpoint to {_zip_path(best_base)}")
    print(f"CSV logs in {log_dir / 'progress.csv'}")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
