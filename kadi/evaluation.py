"""Small evaluation helpers shared by training, evaluation and probes."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .encoding import OBSERVATION_VERSION
from .env import PokaEnv
from .opponents import infer_model_obs_version

__all__ = [
    "compact_sidecar",
    "evaluate_model",
    "infer_model_obs_version",
    "load_model_sidecar",
    "model_sha256",
    "resolve_model_path",
    "wilson_interval",
]

_SIDECAR_KEYS = (
    "players",
    "opponent",
    "league_models",
    "timesteps",
    "trained_timesteps",
    "max_steps",
    "seed",
    "obs_version",
    "observation_size",
    "gamma",
    "gae_lambda",
    "ent_coef",
    "vf_coef",
    "learning_rate",
    "lr_schedule",
    "n_steps",
    "batch_size",
    "n_epochs",
    "n_envs",
    "vec_env",
    "hidden",
    "net_arch",
    "init_from",
    "parent_model",
    "best_model",
    "best_timesteps",
)


def compact_sidecar(sidecar: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return the useful training metadata from a sidecar, without nesting."""

    if sidecar is None:
        return None
    return {key: sidecar[key] for key in _SIDECAR_KEYS if key in sidecar}


def wilson_interval(wins: int, episodes: int, z: float = 1.96) -> tuple[float, float]:
    """Return the 95% Wilson score interval for a win rate."""

    if episodes <= 0:
        return 0.0, 0.0
    p = wins / episodes
    denom = 1.0 + z * z / episodes
    center = (p + z * z / (2.0 * episodes)) / denom
    margin = (
        z
        * math.sqrt(p * (1.0 - p) / episodes + z * z / (4.0 * episodes * episodes))
        / denom
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def resolve_model_path(path: str | Path) -> Path:
    """Resolve a model path, adding ``.zip`` when needed."""

    candidate = Path(path)
    if candidate.is_file():
        return candidate
    if candidate.suffix != ".zip":
        zipped = candidate.with_suffix(".zip")
        if zipped.is_file():
            return zipped
    raise FileNotFoundError(f"Model not found: {path}")


def model_sha256(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a saved model archive."""

    digest = hashlib.sha256()
    with resolve_model_path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model_sidecar(path: str | Path) -> dict[str, Any] | None:
    """Load an adjacent ``.json`` sidecar if it exists and is a JSON object."""

    model_path = resolve_model_path(path)
    sidecar_path = model_path.with_suffix(".json")
    if not sidecar_path.is_file():
        return None
    try:
        loaded = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def evaluate_model(
    model: Any,
    *,
    players: int = 2,
    opponent: str = "heuristic",
    episodes: int = 100,
    seed: int = 10_000,
    max_steps: int = 1000,
    obs_version: int | None = None,
    deterministic: bool = True,
) -> dict[str, Any]:
    """Evaluate a model on fixed, consecutive seeds and return a full summary.

    The same fixed seed set is used for every model, opponent and player count
    so checkpoint comparisons are paired.  Deterministic argmax play is the
    default serving metric.
    """

    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if players not in (2, 3, 4):
        raise ValueError("players must be 2, 3 or 4")
    if obs_version is None:
        obs_version = infer_model_obs_version(
            model, default=OBSERVATION_VERSION
        )

    env = PokaEnv(
        num_players=players,
        opponent=opponent,
        max_steps=max_steps,
        seed=seed,
        obs_version=obs_version,
    )

    wins = losses = draws = truncations = 0
    rewards: list[float] = []
    lengths: list[int] = []
    failure_seeds: dict[str, list[int]] = {
        "loss": [],
        "draw": [],
        "truncated": [],
    }

    for episode in range(episodes):
        episode_seed = seed + episode
        obs, _info = env.reset(seed=episode_seed)
        total_reward = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            mask = env.action_masks()
            action, _ = model.predict(
                obs,
                action_masks=mask,
                deterministic=deterministic,
            )
            action_array = np.asarray(action).reshape(-1)
            if action_array.size != 1:
                raise RuntimeError(
                    f"Model returned {action_array.size} actions, expected 1"
                )
            obs, reward, terminated, truncated, info = env.step(
                int(action_array[0])
            )
            total_reward += float(reward)

        rewards.append(total_reward)
        lengths.append(int(info["move_count"]))
        if info["winner"] == env.agent_player:
            wins += 1
        elif info["winner"] is not None:
            losses += 1
            failure_seeds["loss"].append(episode_seed)
        elif info["is_draw"]:
            draws += 1
            failure_seeds["draw"].append(episode_seed)
        else:
            truncations += 1
            failure_seeds["truncated"].append(episode_seed)

    env.close()
    ci_low, ci_high = wilson_interval(wins, episodes)
    return {
        "episodes": episodes,
        "players": players,
        "opponent": opponent,
        "seed": seed,
        "max_steps": max_steps,
        "obs_version": obs_version,
        "stochastic": not deterministic,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "truncations": truncations,
        "win_rate": wins / episodes,
        "loss_rate": losses / episodes,
        "draw_rate": draws / episodes,
        "truncation_rate": truncations / episodes,
        "win_rate_ci95": [ci_low, ci_high],
        "mean_reward": float(np.mean(rewards)),
        "mean_episode_moves": float(np.mean(lengths)),
        "min_episode_moves": int(np.min(lengths)),
        "max_episode_moves": int(np.max(lengths)),
        "failure_seeds": failure_seeds,
    }
