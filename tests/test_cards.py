"""Rule 1, 3 and 9 card-level tests."""

from __future__ import annotations

import pytest

from kadi.cards import (
    ACE_CARDS,
    ALL_CARDS,
    CARD_TO_INDEX,
    NON_ACE_CARDS,
    RANKS,
    SUITS,
    Card,
    Color,
    Deck,
    Rank,
    Suit,
    build_deck,
)


def test_r1_deck_has_54_unique_cards() -> None:
    deck = build_deck()
    assert len(deck) == 54
    assert len(set(deck)) == 54
    assert set(deck) == set(ALL_CARDS)


def test_r1_ranks_and_suits() -> None:
    assert set(RANKS) == {
        Rank.ACE,
        Rank.TWO,
        Rank.THREE,
        Rank.FOUR,
        Rank.FIVE,
        Rank.SIX,
        Rank.SEVEN,
        Rank.EIGHT,
        Rank.NINE,
        Rank.TEN,
        Rank.JACK,
        Rank.QUEEN,
        Rank.KING,
    }
    assert len(SUITS) == 4
    assert set(SUITS) == {
        Suit.HEARTS,
        Suit.DIAMONDS,
        Suit.SPADES,
        Suit.FLOWERS,
    }


def test_r1_two_jokers_one_red_one_black() -> None:
    jokers = [card for card in ALL_CARDS if card.is_joker]
    assert len(jokers) == 2
    assert {card.color for card in jokers} == {Color.RED, Color.BLACK}
    assert all(card.suit is None for card in jokers)


def test_r1_flowers_is_black() -> None:
    assert Suit.FLOWERS.color is Color.BLACK
    assert Suit.SPADES.color is Color.BLACK
    assert Suit.HEARTS.color is Color.RED
    assert Suit.DIAMONDS.color is Color.RED


def test_r3_normal_and_special_ranks() -> None:
    normal = {Rank.FOUR, Rank.FIVE, Rank.SIX, Rank.SEVEN, Rank.NINE, Rank.TEN}
    special = {
        Rank.ACE,
        Rank.TWO,
        Rank.THREE,
        Rank.EIGHT,
        Rank.QUEEN,
        Rank.JACK,
        Rank.KING,
        Rank.JOKER,
    }
    assert {rank for rank in Rank if rank.is_normal} == normal
    assert {rank for rank in Rank if not rank.is_normal} == special
    assert {rank for rank in Rank if rank.is_penalty} == {
        Rank.TWO,
        Rank.THREE,
        Rank.JOKER,
    }
    assert {rank for rank in Rank if rank.is_question} == {Rank.QUEEN, Rank.EIGHT}


def test_r9_joker_card_validation() -> None:
    with pytest.raises(ValueError):
        Card(Rank.JOKER, suit=Suit.HEARTS)
    with pytest.raises(ValueError):
        Card(Rank.JOKER)
    with pytest.raises(ValueError):
        Card(Rank.ACE)
    with pytest.raises(ValueError):
        Card(Rank.ACE, suit=Suit.HEARTS, joker_color=Color.RED)


def test_card_indices_are_stable_and_complete() -> None:
    assert len(ALL_CARDS) == 54
    assert all(CARD_TO_INDEX[card] == index for index, card in enumerate(ALL_CARDS))
    assert len(ACE_CARDS) == 4
    assert len(NON_ACE_CARDS) == 50
    assert set(ACE_CARDS) | set(NON_ACE_CARDS) == set(ALL_CARDS)
    assert set(ACE_CARDS).isdisjoint(NON_ACE_CARDS)


def test_deck_draws_from_top_and_can_put_on_bottom() -> None:
    first = ALL_CARDS[0]
    second = ALL_CARDS[1]
    deck = Deck([first, second])
    assert deck.top == first
    assert deck.draw() == first
    assert deck.draw() == second
    with pytest.raises(IndexError):
        deck.draw()
    deck.put_on_bottom(first)
    assert deck.top == first
    assert len(deck) == 1
