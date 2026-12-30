#!/usr/bin/env python3
"""Behaviour probe for a trained MaskablePPO Poka model.

Outcome metrics tell you *that* a model is weak; this probe records *what it
does*: voluntary vs forced picks, penalty responses, Ace usage, end-turn and
chain choices, phase coverage and failure seeds.

Example::

    python probe.py --model models/run_best.zip --episodes 100 \
        --players 2 --opponent heuristic --seed 10000 \
        --output reports/run/probe_best.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sb3_contrib import MaskablePPO

from kadi.encoding import (
    ACE_NULLIFY_START,
    ACE_SUIT_START,
    END_TURN_INDEX,
    NUM_NON_ACE,
    PICK_INDEX,
    index_to_move,
)
from kadi.env import PokaEnv
from kadi.evaluation import (
    compact_sidecar,
    infer_model_obs_version,
    load_model_sidecar,
    model_sha256,
    resolve_model_path,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe Poka model behaviour")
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
        help="sample actions instead of using deterministic argmax play",
    )
    parser.add_argument("--output", default=None)
    return parser.parse_args(argv)


def _rate(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.episodes <= 0:
        raise ValueError("--episodes must be positive")

    resolved_path = resolve_model_path(args.model)
    digest = model_sha256(resolved_path)
    sidecar = load_model_sidecar(resolved_path)
    model = MaskablePPO.load(str(resolved_path), device=args.device)
    obs_version = infer_model_obs_version(model)

    env = PokaEnv(
        num_players=args.players,
        opponent=args.opponent,
        max_steps=args.max_steps,
        seed=args.seed,
        obs_version=obs_version,
    )

    outcomes: Counter[str] = Counter()
    actions: Counter[str] = Counter()
    phases: Counter[str] = Counter()
    phase_actions: dict[str, Counter[str]] = {}
    failures: list[dict[str, Any]] = []
    agent_decisions: list[int] = []
    episode_moves: list[int] = []
    rewards: list[float] = []

    opportunities = Counter()
    choices = Counter()
    legal_action_counts: list[int] = []
    penalty_totals: list[int] = []

    for episode in range(args.episodes):
        episode_seed = args.seed + episode
        obs, _info = env.reset(seed=episode_seed)
        total_reward = 0.0
        decisions = 0
        terminated = truncated = False
        while not (terminated or truncated):
            assert env.state is not None
            phase = env.state.phase.value
            mask = env.action_masks()
            legal = np.flatnonzero(mask)
            legal_action_counts.append(int(len(legal)))
            phases[phase] += 1

            non_pick_legal = bool(mask[:PICK_INDEX].any())
            pick_legal = bool(mask[PICK_INDEX])
            end_turn_legal = bool(mask[END_TURN_INDEX])
            ace_nullify_legal = bool(
                mask[ACE_NULLIFY_START:ACE_SUIT_START].any()
            )
            ace_suit_legal = bool(mask[ACE_SUIT_START:END_TURN_INDEX].any())

            if pick_legal:
                opportunities["pick_legal"] += 1
                if non_pick_legal:
                    opportunities["voluntary_pick"] += 1
            if end_turn_legal:
                opportunities["end_turn"] += 1
            if ace_nullify_legal:
                opportunities["ace_nullify"] += 1
            if ace_suit_legal:
                opportunities["ace_suit"] += 1
            if env.state.phase.value == "penalty":
                opportunities["penalty"] += 1
                penalty_totals.append(int(env.state.penalty_total))
            if env.state.turn_cards_played > 0:
                opportunities["chain_decision"] += 1

            action, _ = model.predict(
                obs,
                action_masks=mask,
                deterministic=not args.stochastic,
            )
            action_array = np.asarray(action).reshape(-1)
            if action_array.size != 1:
                raise RuntimeError(
                    f"Model returned {action_array.size} actions, expected 1"
                )
            action = int(action_array[0])

            if action == PICK_INDEX:
                category = "pick_voluntary" if non_pick_legal else "pick_forced"
                if non_pick_legal:
                    choices["voluntary_pick"] += 1
            elif action == END_TURN_INDEX:
                category = "end_turn"
                if env.state.turn_cards_played > 0:
                    choices["chain_end_turn"] += 1
            elif ACE_NULLIFY_START <= action < ACE_SUIT_START:
                category = "ace_nullify"
                choices["ace_nullify"] += 1
            elif ACE_SUIT_START <= action < END_TURN_INDEX:
                category = "ace_suit"
                choices["ace_suit"] += 1
            else:
                category = "card_play"
                if 0 <= action < NUM_NON_ACE:
                    move = index_to_move(action)
                    card = getattr(move, "card", None)
                    if card is not None and card.is_penalty:
                        category = "penalty_card"
            actions[category] += 1
            phases.setdefault(phase, Counter())
            phase_actions.setdefault(phase, Counter())
            phase_actions[phase][category] += 1
            if category == "end_turn" and opportunities["end_turn"]:
                choices["end_turn"] += 1
            if (
                env.state.turn_cards_played > 0
                and category != "end_turn"
            ):
                choices["chain_continue"] += 1
            if phase == "penalty":
                if category == "pick_forced" or category == "pick_voluntary":
                    choices["penalty_pick"] += 1
                elif category == "penalty_card":
                    choices["penalty_add"] += 1
                elif category == "ace_nullify":
                    choices["penalty_nullify"] += 1

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            decisions += 1

        agent_decisions.append(decisions)
        episode_moves.append(int(info["move_count"]))
        rewards.append(total_reward)
        if info["winner"] == env.agent_player:
            outcomes["win"] += 1
        elif info["winner"] is not None:
            outcomes["loss"] += 1
            failures.append(
                {
                    "seed": episode_seed,
                    "outcome": "loss",
                    "moves": int(info["move_count"]),
                }
            )
        elif info["is_draw"]:
            outcomes["draw"] += 1
            failures.append(
                {
                    "seed": episode_seed,
                    "outcome": "draw",
                    "moves": int(info["move_count"]),
                }
            )
        else:
            outcomes["truncated"] += 1
            failures.append(
                {
                    "seed": episode_seed,
                    "outcome": "truncated",
                    "moves": int(info["move_count"]),
                }
            )

    env.close()
    episodes = args.episodes
    total_actions = sum(actions.values())
    total_picks = actions["pick_voluntary"] + actions["pick_forced"]
    summary = {
        "model": args.model,
        "model_path": str(resolved_path),
        "model_sha256": digest,
        "model_sidecar": compact_sidecar(sidecar),
        "obs_version": obs_version,
        "episodes": episodes,
        "players": args.players,
        "opponent": args.opponent,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "stochastic": bool(args.stochastic),
        "wins": outcomes["win"],
        "losses": outcomes["loss"],
        "draws": outcomes["draw"],
        "truncations": outcomes["truncated"],
        "win_rate": _rate(outcomes["win"], episodes),
        "loss_rate": _rate(outcomes["loss"], episodes),
        "draw_rate": _rate(outcomes["draw"], episodes),
        "truncation_rate": _rate(outcomes["truncated"], episodes),
        "mean_reward": float(np.mean(rewards)),
        "mean_episode_moves": float(np.mean(episode_moves)),
        "mean_agent_decisions": float(np.mean(agent_decisions)),
        "actions": dict(actions),
        "action_shares": {
            key: _rate(value, total_actions)
            for key, value in actions.items()
        },
        "phases": dict(phases),
        "phase_actions": {
            phase: dict(counter) for phase, counter in phase_actions.items()
        },
        "opportunities": dict(opportunities),
        "choices": dict(choices),
        "metrics": {
            "mean_legal_actions": float(np.mean(legal_action_counts)),
            "voluntary_pick_rate": _rate(
                actions["pick_voluntary"], total_picks
            ),
            "voluntary_picks_per_decision": _rate(
                actions["pick_voluntary"], total_actions
            ),
            "forced_pick_rate": _rate(actions["pick_forced"], total_picks),
            "ace_nullify_rate": _rate(
                choices["ace_nullify"], opportunities["ace_nullify"]
            ),
            "ace_suit_rate": _rate(
                choices["ace_suit"], opportunities["ace_suit"]
            ),
            "end_turn_rate": _rate(
                choices["end_turn"], opportunities["end_turn"]
            ),
            "chain_end_turn_rate": _rate(
                choices["chain_end_turn"], opportunities["chain_decision"]
            ),
            "chain_continue_rate": _rate(
                choices["chain_continue"], opportunities["chain_decision"]
            ),
            "penalty_pick_rate": _rate(
                choices["penalty_pick"], opportunities["penalty"]
            ),
            "penalty_add_rate": _rate(
                choices["penalty_add"], opportunities["penalty"]
            ),
            "penalty_nullify_rate": _rate(
                choices["penalty_nullify"], opportunities["penalty"]
            ),
            "mean_penalty_faced": float(np.mean(penalty_totals))
            if penalty_totals
            else 0.0,
        },
        "failures": failures,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    print(json.dumps(summary, indent=2))
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved probe to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
