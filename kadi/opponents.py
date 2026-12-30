"""Simple opponents for Poka.

Bots only use :func:`kadi.rules.legal_moves`; they never re-implement rule
checks.  They also only inspect their own hand plus public state, so they do
not cheat by looking at other players' cards or the draw pile order.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np

from .cards import RANKS, Card, Rank, Suit
from .encoding import (
    OBSERVATION_VERSION,
    action_mask,
    encode_observation,
    index_to_move,
    observation_version_for_size,
)
from .rules import (
    PENALTY_VALUES,
    EndTurn,
    Move,
    Pick,
    PlayAce,
    PlayCard,
    legal_moves,
)
from .state import GameState, Phase

_RANK_ORDER = {rank: index for index, rank in enumerate(RANKS)}


class Opponent:
    """Base class for computer players."""

    name = "opponent"

    def choose_move(self, state: GameState, rng: random.Random) -> Move:
        raise NotImplementedError


class RandomOpponent(Opponent):
    """Uniformly choose a legal move."""

    name = "random"

    def choose_move(self, state: GameState, rng: random.Random) -> Move:
        moves = legal_moves(state)
        if not moves:
            raise RuntimeError("No legal moves for a live game")
        return rng.choice(moves)


def infer_model_obs_version(model: Any, default: int = OBSERVATION_VERSION) -> int:
    """Infer the observation schema version from a loaded SB3 model."""

    space = getattr(model, "observation_space", None)
    shape = getattr(space, "shape", None)
    if shape is not None and len(shape) == 1:
        try:
            return observation_version_for_size(int(shape[0]))
        except (TypeError, ValueError):
            pass
    return default


class PpoOpponent(Opponent):
    """A MaskablePPO policy wrapped as a Poka opponent.

    The model receives exactly the observation and action mask it was trained
    with (its own hand plus public information only).  Deterministic inference
    is the default so league/self-play opponents are reproducible from a seed.
    """

    def __init__(
        self,
        model: Any,
        name: str = "ppo",
        *,
        obs_version: int | None = None,
        deterministic: bool = True,
    ) -> None:
        self.model = model
        self.name = name
        self.deterministic = bool(deterministic)
        self.obs_version = (
            int(obs_version)
            if obs_version is not None
            else infer_model_obs_version(model)
        )

    def choose_move(self, state: GameState, rng: random.Random) -> Move:
        del rng  # Deterministic inference (or the model's own sampling RNG).
        moves = legal_moves(state)
        if not moves:
            raise RuntimeError("No legal moves for a live game")
        obs = encode_observation(
            state, state.current_player, version=self.obs_version
        )
        mask = action_mask(state)
        action, _ = self.model.predict(
            obs,
            action_masks=mask,
            deterministic=self.deterministic,
        )
        arr = np.asarray(action).reshape(-1)
        if arr.size != 1:
            raise RuntimeError(f"Model returned {arr.size} actions, expected 1")
        index = int(arr[0])
        if not 0 <= index < len(mask) or not bool(mask[index]):
            raise RuntimeError(f"Model chose illegal action {index}")
        move = index_to_move(index)
        if move not in moves:
            raise RuntimeError(
                f"Model action {index} does not match a legal move"
            )
        return move


class HeuristicOpponent(Opponent):
    """A small, deterministic-ish hand-written policy.

    The heuristic is intentionally simple.  It prefers shedding normal cards,
    answers questions when it can, adds cheap penalty cards, and uses aces to
    nullify large penalties.  Ties are broken with the supplied RNG so games
    remain reproducible from a seed.
    """

    name = "heuristic"

    def choose_move(self, state: GameState, rng: random.Random) -> Move:
        moves = legal_moves(state)
        if not moves:
            raise RuntimeError("No legal moves for a live game")

        # Immediate wins: only a normal card can be the winning last card.
        winning = [move for move in moves if _is_winning_move(state, move)]
        if winning:
            return rng.choice(winning)

        if state.phase is Phase.CARD_LESS:
            return Pick()

        if state.phase is Phase.ANSWER:
            return self._choose_answer(state, moves, rng)

        if state.phase in (Phase.QUESTION_Q, Phase.QUESTION_8):
            return self._choose_question(state, moves, rng)

        if state.phase is Phase.PENALTY:
            return self._choose_penalty(state, moves, rng)

        if state.phase in (Phase.J_CHAIN, Phase.K_CHAIN):
            # J/K end the turn.  Do not spend extra J/K unless the chain
            # itself is useful; ending is the safe default.
            end_turn = _find_end_turn(moves)
            if end_turn is not None:
                return end_turn
            # This should not happen (the engine always offers end turn).
            return rng.choice(moves)

        if state.phase is Phase.NORMAL:
            return self._choose_normal(state, moves, rng)

        return rng.choice(moves)

    # -- phase-specific policies ------------------------------------------

    def _choose_answer(
        self, state: GameState, moves: list[Move], rng: random.Random
    ) -> Move:
        normal = [
            move
            for move in moves
            if isinstance(move, PlayCard) and move.card.is_normal
        ]
        if normal:
            # Shedding another answer card is good; the lowest rank keeps
            # high cards for later.
            normal.sort(key=lambda move: _RANK_ORDER[move.card.rank])
            return normal[0]
        end_turn = _find_end_turn(moves)
        return end_turn if end_turn is not None else rng.choice(moves)

    def _choose_question(
        self, state: GameState, moves: list[Move], rng: random.Random
    ) -> Move:
        normal = [
            move
            for move in moves
            if isinstance(move, PlayCard) and move.card.is_normal
        ]
        if normal:
            # Answer the question and end the turn.
            normal.sort(key=lambda move: _RANK_ORDER[move.card.rank])
            return normal[0]

        questions = [
            move
            for move in moves
            if isinstance(move, PlayCard) and move.card.rank.is_question
        ]
        if questions:
            # Continue the question chain if no normal answer is available.
            return rng.choice(questions)

        picks = [move for move in moves if isinstance(move, Pick)]
        if picks:
            return picks[0]
        return rng.choice(moves)

    def _choose_penalty(
        self, state: GameState, moves: list[Move], rng: random.Random
    ) -> Move:
        if state.turn_penalty_added:
            # We already added a penalty card this turn.  Stop unless adding
            # another card is cheap and we are not about to go out on a
            # special card.
            end_turn = _find_end_turn(moves)
            penalty_cards = [
                move
                for move in moves
                if isinstance(move, PlayCard) and move.card.is_penalty
            ]
            if len(state.current_hand) <= 1:
                return end_turn if end_turn is not None else rng.choice(moves)
            if penalty_cards:
                penalty_cards.sort(key=_penalty_cost)
                return penalty_cards[0]
            return end_turn if end_turn is not None else rng.choice(moves)

        # Facing a penalty: add a cheap penalty card if possible, otherwise
        # nullify a large penalty with an ace, otherwise pick.
        penalty_cards = [
            move
            for move in moves
            if isinstance(move, PlayCard) and move.card.is_penalty
        ]
        if penalty_cards:
            penalty_cards.sort(key=_penalty_cost)
            return penalty_cards[0]

        aces = [
            move
            for move in moves
            if isinstance(move, PlayAce) and move.declared_suit is None
        ]
        if aces and state.penalty_total >= 3:
            return rng.choice(aces)

        picks = [move for move in moves if isinstance(move, Pick)]
        if picks:
            return picks[0]
        if aces:
            return rng.choice(aces)
        return rng.choice(moves)

    def _choose_normal(
        self, state: GameState, moves: list[Move], rng: random.Random
    ) -> Move:
        hand = state.current_hand
        normal = [
            move
            for move in moves
            if isinstance(move, PlayCard) and move.card.is_normal
        ]
        if normal:
            normal.sort(key=lambda move: _normal_card_score(move.card, hand))
            return normal[0]

        # No normal card: use a penalty card if it does not leave us cardless
        # on a special.  Otherwise try Q/8, J/K, or an ace suit-change.
        penalty_cards = [
            move
            for move in moves
            if isinstance(move, PlayCard) and move.card.is_penalty
        ]
        if penalty_cards and len(hand) > 1:
            penalty_cards.sort(key=_penalty_cost)
            return penalty_cards[0]

        questions = [
            move
            for move in moves
            if isinstance(move, PlayCard) and move.card.rank.is_question
        ]
        if questions and len(hand) > 1:
            return rng.choice(questions)

        jumps = [
            move
            for move in moves
            if isinstance(move, PlayCard)
            and move.card.rank in (Rank.JACK, Rank.KING)
        ]
        if jumps and len(hand) > 1:
            return rng.choice(jumps)

        aces = [
            move
            for move in moves
            if isinstance(move, PlayAce) and move.declared_suit is not None
        ]
        if aces and len(hand) > 1:
            return max(aces, key=lambda move: _declare_suit_score(state, move))

        end_turn = _find_end_turn(moves)
        if end_turn is not None:
            return end_turn
        picks = [move for move in moves if isinstance(move, Pick)]
        if picks:
            return picks[0]
        return rng.choice(moves)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_winning_move(state: GameState, move: Move) -> bool:
    if not isinstance(move, PlayCard):
        return False
    return move.card.is_normal and len(state.current_hand) == 1


def _find_end_turn(moves: list[Move]) -> EndTurn | None:
    for move in moves:
        if isinstance(move, EndTurn):
            return move
    return None


def _penalty_cost(move: Move) -> tuple[int, int]:
    if not isinstance(move, PlayCard):
        return (99, 99)
    return (
        PENALTY_VALUES.get(move.card.rank, 99),
        _RANK_ORDER.get(move.card.rank, 99),
    )


def _normal_card_score(card: Card, hand: list[Card]) -> tuple[int, int, int]:
    """Lower is better.  Prefer low ranks and suits/ranks we can chain."""

    rank_order = _RANK_ORDER[card.rank]
    same_suit = sum(1 for other in hand if other.suit == card.suit and other != card)
    same_rank = sum(1 for other in hand if other.rank == card.rank and other != card)
    return (rank_order, -same_suit, -same_rank)


def _declare_suit_score(state: GameState, move: PlayAce) -> tuple[int, int]:
    assert move.declared_suit is not None
    suit = move.declared_suit
    count = sum(1 for card in state.current_hand if card.suit == suit)
    return (count, -list(Suit).index(suit))


def make_opponent(name: str) -> Opponent:
    if name == "random":
        return RandomOpponent()
    if name == "heuristic":
        return HeuristicOpponent()
    raise ValueError(f"Unknown opponent type: {name!r}")
