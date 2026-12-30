#!/usr/bin/env python3
"""Evaluate a trained MaskablePPO Poka agent on fixed-seed matchups.

Examples::

    python evaluate.py --model models/poka_ppo.zip --episodes 200 \
        --players 2 --opponent heuristic

    python evaluate.py --model models/run.zip --episodes 500 \
        --players 2 4 --opponent random heuristic mixed \
        --seed 10000 --output reports/run_eval.json

When more than one player-count/opponent combination is requested, the
``--output`` path is used as a prefix and each matchup is written to its own
JSON file (for example ``run_eval_2p_random.json``).  Evaluation is
deterministic by default.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from sb3_contrib import MaskablePPO

from kadi.evaluation import (
    compact_sidecar,
    evaluate_model,
    infer_model_obs_version,
    load_model_sidecar,
    model_sha256,
    resolve_model_path,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Poka agent")
    parser.add_argument("--model", default="models/poka_ppo.zip")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument(
        "--players",
        type=int,
        nargs="+",
        choices=(2, 3, 4),
        default=[2],
    )
    parser.add_argument(
        "--opponent",
        dest="opponents",
        choices=("random", "heuristic", "mixed"),
        nargs="+",
        default=["heuristic"],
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
        help="optional path for a JSON summary (prefix when evaluating a matrix)",
    )
    parser.add_argument(
        "--combined-output",
        default=None,
        help="optional path for one JSON file containing all matchup summaries",
    )
    return parser.parse_args(argv)


def _dedupe(values: Sequence[Any]) -> list[Any]:
    seen: set[Any] = set()
    result: list[Any] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _combo_output_path(
    base: str | Path, players: int, opponent: str, combo_count: int
) -> Path:
    output = Path(base)
    if combo_count == 1:
        return output
    suffix = f"_{players}p_{opponent}.json"
    if output.suffix.lower() == ".json":
        return output.with_name(f"{output.stem}{suffix}")
    if output.exists() and output.is_dir():
        return output / f"{players}p_{opponent}.json"
    return output.with_name(f"{output.name}{suffix}")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.episodes <= 0:
        raise ValueError("--episodes must be positive")
    if args.max_steps <= 0:
        raise ValueError("--max-steps must be positive")

    players_list = _dedupe(args.players)
    opponents_list = _dedupe(args.opponents)
    resolved_path = resolve_model_path(args.model)
    digest = model_sha256(resolved_path)
    sidecar = load_model_sidecar(resolved_path)

    model = MaskablePPO.load(str(resolved_path), device=args.device)
    obs_version = infer_model_obs_version(model)
    warnings: list[str] = []
    if sidecar is not None:
        configured_version = sidecar.get("obs_version")
        if configured_version is not None and int(configured_version) != obs_version:
            warnings.append(
                f"sidecar obs_version={configured_version} but loaded model "
                f"observation shape implies v{obs_version}"
            )
    elif resolved_path.with_suffix(".json").exists():
        warnings.append("model sidecar exists but could not be parsed")

    combos = [
        (players, opponent)
        for players in players_list
        for opponent in opponents_list
    ]
    summaries: list[dict[str, Any]] = []
    timestamp = datetime.now(timezone.utc).isoformat()

    for players, opponent in combos:
        summary = evaluate_model(
            model,
            players=players,
            opponent=opponent,
            episodes=args.episodes,
            seed=args.seed,
            max_steps=args.max_steps,
            obs_version=obs_version,
            deterministic=not args.stochastic,
        )
        summary.update(
            {
                "model": args.model,
                "model_path": str(resolved_path),
                "model_sha256": digest,
                "model_config_path": (
                    str(resolved_path.with_suffix(".json"))
                    if resolved_path.with_suffix(".json").is_file()
                    else None
                ),
                "model_sidecar": compact_sidecar(sidecar),
                "obs_version": obs_version,
                "warnings": list(warnings),
                "timestamp_utc": timestamp,
            }
        )
        summaries.append(summary)
        print(json.dumps(summary, indent=2))

        if args.output:
            output_path = _combo_output_path(
                args.output, players, opponent, len(combos)
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            print(f"Saved summary to {output_path}")

    if args.combined_output:
        combined_path = Path(args.combined_output)
        combined_path.parent.mkdir(parents=True, exist_ok=True)
        combined_path.write_text(
            json.dumps(
                {
                    "model": args.model,
                    "model_path": str(resolved_path),
                    "model_sha256": digest,
                    "episodes": args.episodes,
                    "seed": args.seed,
                    "max_steps": args.max_steps,
                    "stochastic": bool(args.stochastic),
                    "summaries": summaries,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved combined summary to {combined_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
