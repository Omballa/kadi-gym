"""Mutable game state for Poka.

This module must not import Gymnasium, NumPy or any ML library.  It contains
data only; all legality decisions live in :mod:`kadi.rules`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from enum import Enum

from .cards import Card, Color, Deck, Rank, Suit


class Phase(str, Enum):
    """The part of a turn the current player is in."""

    NORMAL = "normal"
    PENALTY = "penalty"
    QUESTION_Q = "question_q"
    QUESTION_8 = "question_8"
    ANSWER = "answer"
    J_CHAIN = "j_chain"
    K_CHAIN = "k_chain"
    CARD_LESS = "card_less"
    GAME_OVER = "game_over"


PHASES: tuple[Phase, ...] = tuple(Phase)


@dataclass(slots=True)
class QuestionState:
    """State for a Q/8 question chain inside one turn.

    Q and 8 may alternate in either direction when the suit matches
    (e.g. ``8♦`` then ``Q♦`` or ``Q♦`` then ``8♦``).

    ``last_q_suit`` is the suit of the most recently played Q, or ``None`` if
    no Q has been played yet in this chain.  It is what a following 8 must
    match.  ``last_question_suit`` is the suit of the last Q or 8 played; it
    is what a Q/8 switch or the first normal answer must match.
    """

    last_q_suit: Suit | None
    last_question_suit: Suit
    last_question_rank: Rank
    answer_rank: Rank | None = None

    def __post_init__(self) -> None:
        if self.last_question_rank not in (Rank.QUEEN, Rank.EIGHT):
            raise ValueError("A question must be a Q or an 8")
        if self.answer_rank is not None and not self.answer_rank.is_normal:
            raise ValueError("A question answer must be a normal rank")

    @property
    def is_answered(self) -> bool:
        return self.answer_rank is not None


@dataclass(slots=True)
class GameState:
    """Everything needed to continue a Poka game."""

    num_players: int
    hands: list[list[Card]]
    draw_pile: Deck
    discard_pile: list[Card]
    current_player: int
    direction: int
    active_suit: Suit | None
    active_rank: Rank | None
    active_color: Color | None
    phase: Phase
    penalty_total: int = 0
    question: QuestionState | None = None
    turn_cards_played: int = 0
    turn_penalty_added: bool = False
    turn_jumps: int = 0
    turn_reversals: int = 0
    winner: int | None = None
    is_draw: bool = False
    move_count: int = 0
    first_player: int = 0

    def __post_init__(self) -> None:
        if not 2 <= self.num_players <= 4:
            raise ValueError("Poka supports 2 to 4 players")
        if len(self.hands) != self.num_players:
            raise ValueError("hands must have one entry per player")
        if not 0 <= self.current_player < self.num_players:
            raise ValueError("current_player is out of range")
        if self.direction not in (-1, 1):
            raise ValueError("direction must be +1 or -1")
        if not self.discard_pile:
            raise ValueError("the discard pile must contain the top card")
        if self.penalty_total < 0:
            raise ValueError("penalty_total cannot be negative")
        if self.active_color is None:
            raise ValueError("active_color must be set")

    @property
    def top_card(self) -> Card:
        return self.discard_pile[0]

    @property
    def is_over(self) -> bool:
        return self.winner is not None or self.is_draw

    @property
    def current_hand(self) -> list[Card]:
        return self.hands[self.current_player]

    @property
    def hand_sizes(self) -> list[int]:
        return [len(hand) for hand in self.hands]

    def total_cards(self) -> int:
        """Number of cards across hands, draw pile and discard pile."""

        return (
            sum(len(hand) for hand in self.hands)
            + len(self.draw_pile)
            + len(self.discard_pile)
        )

    def copy(self) -> GameState:
        """Return a deep copy (useful for simulations and tests)."""

        return copy.deepcopy(self)

    @property
    def active_label(self) -> str:
        if self.active_suit is not None and self.active_rank is not None:
            return f"{self.active_rank.value}{self.active_suit.symbol}"
        if self.active_color is not None:
            return f"Joker({self.active_color.value})"
        return "unknown"

    @property
    def question_label(self) -> str:
        if self.question is None:
            return "none"
        if self.question.answer_rank is not None:
            return (
                f"answer {self.question.answer_rank.value}"
                f" of {self.question.last_question_suit.value}"
            )
        return (
            f"{self.question.last_question_rank.value}"
            f"{self.question.last_question_suit.symbol}"
        )

    def describe(self, show_hands: bool = False) -> str:
        hands = self.hand_sizes
        text = (
            f"P{self.current_player} turn | top={self.top_card.label} | "
            f"active={self.active_label} | phase={self.phase.value} | "
            f"penalty={self.penalty_total} | hands={hands} | "
            f"draw={len(self.draw_pile)} | discard={len(self.discard_pile)} | "
            f"direction={self.direction:+d}"
        )
        if self.question is not None:
            text += f" | question={self.question_label}"
        if self.is_over:
            if self.is_draw:
                text += " | GAME OVER: draw"
            else:
                text += f" | GAME OVER: winner P{self.winner}"
        if show_hands:
            for index, hand in enumerate(self.hands):
                text += f"\n  P{index}: " + " ".join(card.label for card in hand)
        return text
