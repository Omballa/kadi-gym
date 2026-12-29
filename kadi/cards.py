"""Card and deck primitives for Poka.

This module is deliberately dependency-free: it must not import Gymnasium,
NumPy or any ML library.  All randomness is supplied by the caller as a
``random.Random`` instance.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum


class Color(str, Enum):
    """The two colours used by jokers and for joker matching."""

    RED = "red"
    BLACK = "black"


class Suit(str, Enum):
    """The four suits used by Poka.

    ``FLOWERS`` is the suit named "flowers" in RULES.md.  It is black, like
    clubs in a standard deck.
    """

    HEARTS = "hearts"
    DIAMONDS = "diamonds"
    SPADES = "spades"
    FLOWERS = "flowers"

    @property
    def color(self) -> Color:
        if self in (Suit.HEARTS, Suit.DIAMONDS):
            return Color.RED
        return Color.BLACK

    @property
    def symbol(self) -> str:
        return _SUIT_SYMBOLS[self]


_SUIT_SYMBOLS: dict[Suit, str] = {
    Suit.HEARTS: "♥",
    Suit.DIAMONDS: "♦",
    Suit.SPADES: "♠",
    Suit.FLOWERS: "✿",
}


class Rank(str, Enum):
    """Card ranks.

    ``JOKER`` is a rank so that a card always has a rank.  Jokers have no
    suit; they carry a colour instead.
    """

    ACE = "A"
    TWO = "2"
    THREE = "3"
    FOUR = "4"
    FIVE = "5"
    SIX = "6"
    SEVEN = "7"
    EIGHT = "8"
    NINE = "9"
    TEN = "10"
    JACK = "J"
    QUEEN = "Q"
    KING = "K"
    JOKER = "Joker"

    @property
    def is_normal(self) -> bool:
        """Ranks 4,5,6,7,9,10 are the normal cards (rule 3)."""

        return self in NORMAL_RANKS

    @property
    def is_penalty(self) -> bool:
        """2, 3 and Joker are penalty cards (rule 9)."""

        return self in PENALTY_RANKS

    @property
    def is_question(self) -> bool:
        """Q and 8 are question cards (rule 14)."""

        return self in QUESTION_RANKS


NORMAL_RANKS: frozenset[Rank] = frozenset(
    {Rank.FOUR, Rank.FIVE, Rank.SIX, Rank.SEVEN, Rank.NINE, Rank.TEN}
)
PENALTY_RANKS: frozenset[Rank] = frozenset({Rank.TWO, Rank.THREE, Rank.JOKER})
QUESTION_RANKS: frozenset[Rank] = frozenset({Rank.QUEEN, Rank.EIGHT})

# The order used everywhere for deterministic indexing and display.
SUITS: tuple[Suit, ...] = tuple(Suit)
RANKS: tuple[Rank, ...] = tuple(rank for rank in Rank if rank is not Rank.JOKER)


@dataclass(frozen=True, slots=True)
class Card:
    """A single Poka card.

    Suit cards have a suit and no joker colour.  Jokers have a colour and no
    suit.  Constructing any other combination is an error.
    """

    rank: Rank
    suit: Suit | None = None
    joker_color: Color | None = None

    def __post_init__(self) -> None:
        if self.rank is Rank.JOKER:
            if self.suit is not None:
                raise ValueError("A joker cannot have a suit")
            if self.joker_color is None:
                raise ValueError("A joker must have a colour")
        else:
            if self.suit is None:
                raise ValueError("A non-joker card must have a suit")
            if self.joker_color is not None:
                raise ValueError("Only a joker may have a joker colour")

    @property
    def is_joker(self) -> bool:
        return self.rank is Rank.JOKER

    @property
    def is_ace(self) -> bool:
        return self.rank is Rank.ACE

    @property
    def is_normal(self) -> bool:
        return self.rank.is_normal

    @property
    def is_penalty(self) -> bool:
        return self.rank.is_penalty

    @property
    def is_question(self) -> bool:
        return self.rank.is_question

    @property
    def color(self) -> Color:
        if self.is_joker:
            assert self.joker_color is not None
            return self.joker_color
        assert self.suit is not None
        return self.suit.color

    @property
    def label(self) -> str:
        if self.is_joker:
            return f"Joker({self.color.value})"
        assert self.suit is not None
        return f"{self.rank.value}{self.suit.symbol}"

    def __str__(self) -> str:
        return self.label


def _build_all_cards() -> tuple[Card, ...]:
    cards: list[Card] = []
    for rank in RANKS:
        for suit in SUITS:
            cards.append(Card(rank=rank, suit=suit))
    cards.append(Card(rank=Rank.JOKER, joker_color=Color.RED))
    cards.append(Card(rank=Rank.JOKER, joker_color=Color.BLACK))
    return tuple(cards)


ALL_CARDS: tuple[Card, ...] = _build_all_cards()
"""All 54 cards in a stable order.  Used for fixed encodings."""

CARD_TO_INDEX: dict[Card, int] = {card: i for i, card in enumerate(ALL_CARDS)}
INDEX_TO_CARD: tuple[Card, ...] = ALL_CARDS

ACE_CARDS: tuple[Card, ...] = tuple(card for card in ALL_CARDS if card.is_ace)
NON_ACE_CARDS: tuple[Card, ...] = tuple(card for card in ALL_CARDS if not card.is_ace)

ACE_INDEX: dict[Card, int] = {card: i for i, card in enumerate(ACE_CARDS)}
NON_ACE_INDEX: dict[Card, int] = {
    card: i for i, card in enumerate(NON_ACE_CARDS)
}
SUIT_INDEX: dict[Suit, int] = {suit: i for i, suit in enumerate(SUITS)}

assert len(ALL_CARDS) == 54
assert len(ACE_CARDS) == 4
assert len(NON_ACE_CARDS) == 50


def build_deck() -> list[Card]:
    """Return a fresh, ordered 54-card deck."""

    return list(ALL_CARDS)


@dataclass(slots=True)
class Deck:
    """A face-down pile with its top at index 0."""

    cards: list[Card] = field(default_factory=build_deck)

    def __len__(self) -> int:
        return len(self.cards)

    def __bool__(self) -> bool:
        return bool(self.cards)

    @property
    def top(self) -> Card | None:
        return self.cards[0] if self.cards else None

    @property
    def bottom(self) -> Card | None:
        return self.cards[-1] if self.cards else None

    def shuffle(self, rng: random.Random) -> None:
        rng.shuffle(self.cards)

    def draw(self) -> Card:
        if not self.cards:
            raise IndexError("Cannot draw from an empty deck")
        return self.cards.pop(0)

    def draw_available(self, count: int) -> list[Card]:
        """Draw up to ``count`` cards, returning however many are available."""

        if count < 0:
            raise ValueError("count must be non-negative")
        taken = self.cards[:count]
        del self.cards[:count]
        return taken

    def put_on_top(self, card: Card) -> None:
        self.cards.insert(0, card)

    def put_on_bottom(self, card: Card) -> None:
        self.cards.append(card)

    def put_on_bottom_many(self, cards: list[Card]) -> None:
        self.cards.extend(cards)

    def snapshot(self) -> tuple[Card, ...]:
        """Return an immutable snapshot (useful for tests and logging)."""

        return tuple(self.cards)
