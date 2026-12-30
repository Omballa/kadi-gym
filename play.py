#!/usr/bin/env python3
"""Play Poka in the terminal against random or heuristic bots.

Examples::

    python play.py
    python play.py --players 4 --opponent heuristic --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from kadi.encoding import action_mask, encode_observation, move_to_index
from kadi.opponents import (
    HeuristicOpponent,
    Opponent,
    PpoOpponent,
    RandomOpponent,
    make_opponent,
)
from kadi.rules import (
    Move,
    apply_move,
    describe_move,
    legal_moves,
    new_game,
)
from kadi.state import GameState


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play Poka in the terminal")
    parser.add_argument(
        "--players",
        type=int,
        choices=(2, 3, 4),
        default=2,
        help="number of players (default: 2)",
    )
    parser.add_argument(
        "--opponent",
        choices=("random", "heuristic", "mixed", "ppo"),
        default="heuristic",
        help="opponent policy (default: heuristic)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="MaskablePPO .zip path used when --opponent ppo",
    )
    parser.add_argument(
        "--human-player",
        type=int,
        default=0,
        help="seat controlled by the human (default: 0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed (a random seed is chosen and printed if omitted)",
    )
    parser.add_argument(
        "--hotseat",
        action="store_true",
        help="all seats are human (local pass-and-play)",
    )
    parser.add_argument(
        "--record",
        default=None,
        help="append decisions of --record-player to this JSONL file",
    )
    parser.add_argument(
        "--record-player",
        type=int,
        default=0,
        help="seat whose decisions are recorded (default: 0)",
    )
    return parser.parse_args()


def _make_opponents(
    num_players: int,
    human_player: int,
    policy: str,
    rng: random.Random,
    *,
    hotseat: bool,
    ppo_opponent: Opponent | None = None,
) -> list[Opponent | None]:
    opponents: list[Opponent | None] = [None] * num_players
    if hotseat:
        return opponents
    for player in range(num_players):
        if player == human_player:
            continue
        if policy == "mixed":
            opponents[player] = (
                HeuristicOpponent() if rng.random() < 0.75 else RandomOpponent()
            )
        elif policy == "ppo":
            if ppo_opponent is None:
                raise ValueError("--opponent ppo requires --model")
            opponents[player] = ppo_opponent
        else:
            opponents[player] = make_opponent(policy)
    return opponents


def _player_name(player: int, human_player: int, *, hotseat: bool) -> str:
    if hotseat:
        return f"P{player}"
    return "You" if player == human_player else f"P{player}"


def _print_state(state: GameState, viewer: int, *, hotseat: bool) -> None:
    print()
    print(state.describe(show_hands=False))
    label = f"P{viewer} hand" if hotseat else "Your hand"
    print(f"{label}:")
    for index, card in enumerate(state.hands[viewer]):
        print(f"  [{index}] {card.label}")


def _read_move(state: GameState, moves: list[Move]) -> Move:
    print("Legal moves:")
    for index, move in enumerate(moves):
        print(f"  [{index}] {describe_move(move)}")
    while True:
        raw = input("Choose a move (number, q to quit): ").strip()
        if raw.lower() in {"q", "quit", "exit"}:
            raise SystemExit(0)
        try:
            choice = int(raw)
        except ValueError:
            print("Please enter a number from the list.")
            continue
        if not 0 <= choice < len(moves):
            print(f"Please enter a number between 0 and {len(moves) - 1}.")
            continue
        return moves[choice]


def main() -> int:
    args = _parse_args()
    if not 0 <= args.human_player < args.players:
        print(
            f"--human-player must be between 0 and {args.players - 1}",
            file=sys.stderr,
        )
        return 2
    if not 0 <= args.record_player < args.players:
        print(
            f"--record-player must be between 0 and {args.players - 1}",
            file=sys.stderr,
        )
        return 2

    seed = args.seed
    if seed is None:
        seed = random.SystemRandom().randrange(1_000_000)
    rng = random.Random(seed)
    state = new_game(args.players, rng)
    ppo_opponent: Opponent | None = None
    if args.opponent == "ppo":
        if not args.model:
            print("--opponent ppo requires --model PATH", file=sys.stderr)
            return 2
        from sb3_contrib import MaskablePPO

        from kadi.evaluation import resolve_model_path

        model = MaskablePPO.load(
            str(resolve_model_path(args.model)), device="cpu"
        )
        ppo_opponent = PpoOpponent(model, name="ppo")
    opponents = _make_opponents(
        args.players,
        args.human_player,
        args.opponent,
        rng,
        hotseat=args.hotseat,
        ppo_opponent=ppo_opponent,
    )

    record_handle = None
    if args.record:
        record_path = Path(args.record)
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_handle = record_path.open("a", encoding="utf-8")

    print(f"Poka | players={args.players} | opponent={args.opponent} | seed={seed}")
    if args.hotseat:
        print("Hotseat mode: every seat is human.")
    print("Only a normal card can be the winning last card.")
    print("Type q at any prompt to quit.")

    last_moves: list[str] = []
    while not state.is_over:
        if args.hotseat or state.current_player == args.human_player:
            _print_state(state, state.current_player, hotseat=args.hotseat)
            moves = legal_moves(state)
            move = _read_move(state, moves)
        else:
            opponent = opponents[state.current_player]
            assert opponent is not None
            move = opponent.choose_move(state, rng)

        player = state.current_player
        label = describe_move(move)
        if record_handle is not None and player == args.record_player:
            record = {
                "obs": encode_observation(state, player).tolist(),
                "action_mask": action_mask(state).tolist(),
                "action": move_to_index(move),
                "player": player,
            }
            record_handle.write(json.dumps(record) + "\n")
            record_handle.flush()
        apply_move(state, move, rng, validate=True)
        last_moves.append(
            f"{_player_name(player, args.human_player, hotseat=args.hotseat)}: {label}"
        )
        print(
            f"{_player_name(player, args.human_player, hotseat=args.hotseat)} "
            f"plays: {label}"
        )
        if len(last_moves) > 8:
            last_moves.pop(0)

    print()
    print("=== GAME OVER ===")
    if state.is_draw:
        print("The pick pile and discard pile were exhausted: draw.")
    elif state.winner is not None:
        winner = _player_name(
            state.winner, args.human_player, hotseat=args.hotseat
        )
        print(f"Winner: {winner}")
    print(state.describe(show_hands=True))
    print("Recent moves:")
    for entry in last_moves:
        print(f"  {entry}")
    if record_handle is not None:
        record_handle.close()
        print(f"Recorded human decisions to {args.record}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
