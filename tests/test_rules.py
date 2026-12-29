"""Rule-by-rule tests for the Poka engine.

Test names carry the rule ID from RULES.md (for example ``test_r7_...``).
"""

from __future__ import annotations

import random

import pytest

from kadi.cards import Card, Color, Rank, Suit
from kadi.rules import (
    PENALTY_VALUES,
    EndTurn,
    Pick,
    PlayAce,
    PlayCard,
    apply_move,
    describe_move,
    legal_moves,
    new_game,
)
from kadi.state import Phase, QuestionState
from tests.helpers import c, joker, make_state

def cards_in(moves) -> set[Card]:
    return {move.card for move in moves if isinstance(move, PlayCard)}


def has_card(moves, card: Card) -> bool:
    return any(isinstance(move, PlayCard) and move.card == card for move in moves)


def has_end_turn(moves) -> bool:
    return any(isinstance(move, EndTurn) for move in moves)


def has_pick(moves) -> bool:
    return any(isinstance(move, Pick) for move in moves)


def has_ace_suit(moves, card: Card) -> bool:
    return any(
        isinstance(move, PlayAce)
        and move.card == card
        and move.declared_suit is not None
        for move in moves
    )


def has_ace_nullify(moves, card: Card) -> bool:
    return any(
        isinstance(move, PlayAce)
        and move.card == card
        and move.declared_suit is None
        for move in moves
    )


def play(state, move, rng=None):
    return apply_move(state, move, random.Random(0) if rng is None else rng)


# ---------------------------------------------------------------------------
# Rules 1, 2 and 4: deck, deal, top card
# ---------------------------------------------------------------------------


def test_r1_supports_two_to_four_players() -> None:
    for players in (2, 3, 4):
        state = new_game(players, random.Random(1))
        assert state.num_players == players
        assert len(state.hands) == players
    for players in (1, 5):
        with pytest.raises(ValueError):
            new_game(players, random.Random(1))


def test_r2_deals_four_cards_and_preserves_all_54() -> None:
    for players in (2, 3, 4):
        state = new_game(players, random.Random(2))
        assert [len(hand) for hand in state.hands] == [4] * players
        assert len(state.discard_pile) == 1
        assert len(state.draw_pile) == 54 - 4 * players - 1
        assert state.total_cards() == 54


def test_r2_same_seed_gives_same_setup() -> None:
    a = new_game(4, random.Random(123))
    b = new_game(4, random.Random(123))
    assert [sorted(card.label for card in hand) for hand in a.hands] == [
        sorted(card.label for card in hand) for hand in b.hands
    ]
    assert a.top_card == b.top_card
    assert a.current_player == b.current_player


def test_r4_starting_top_card_is_always_normal() -> None:
    for seed in range(200):
        state = new_game(4, random.Random(seed))
        assert state.top_card.is_normal
        assert state.active_suit == state.top_card.suit
        assert state.active_rank == state.top_card.rank


# ---------------------------------------------------------------------------
# Rule 5: clockwise turn order
# ---------------------------------------------------------------------------


def test_r5_turns_move_clockwise() -> None:
    state = make_state(
        [
            [c(Rank.SIX, Suit.HEARTS), c(Rank.FOUR, Suit.FLOWERS)],
            [c(Rank.SIX, Suit.SPADES), c(Rank.FIVE, Suit.FLOWERS)],
            [c(Rank.SIX, Suit.DIAMONDS), c(Rank.SIX, Suit.FLOWERS)],
        ],
        c(Rank.SEVEN, Suit.HEARTS),
        current_player=0,
        direction=1,
    )
    play(state, PlayCard(c(Rank.SIX, Suit.HEARTS)))
    play(state, EndTurn())
    assert state.current_player == 1
    play(state, PlayCard(c(Rank.SIX, Suit.SPADES)))
    play(state, EndTurn())
    assert state.current_player == 2
    play(state, PlayCard(c(Rank.SIX, Suit.DIAMONDS)))
    play(state, EndTurn())
    assert state.current_player == 0


def test_r5_counterclockwise_turns_are_used_after_a_reverse() -> None:
    state = make_state(
        [
            [c(Rank.SIX, Suit.HEARTS), c(Rank.FOUR, Suit.FLOWERS)],
            [c(Rank.SIX, Suit.SPADES), c(Rank.FIVE, Suit.FLOWERS)],
            [c(Rank.SIX, Suit.DIAMONDS), c(Rank.SIX, Suit.FLOWERS)],
        ],
        c(Rank.SEVEN, Suit.HEARTS),
        current_player=0,
        direction=-1,
    )
    play(state, PlayCard(c(Rank.SIX, Suit.HEARTS)))
    play(state, EndTurn())
    assert state.current_player == 2


# ---------------------------------------------------------------------------
# Rule 6: match suit or rank
# ---------------------------------------------------------------------------


def test_r6_matches_suit_or_rank_only() -> None:
    hand = [
        c(Rank.SEVEN, Suit.SPADES),
        c(Rank.KING, Suit.HEARTS),
        c(Rank.TWO, Suit.FLOWERS),
        c(Rank.NINE, Suit.SPADES),
        c(Rank.ACE, Suit.DIAMONDS),
    ]
    state = make_state([hand, [c(Rank.FOUR, Suit.FLOWERS)]], c(Rank.SEVEN, Suit.HEARTS))
    moves = legal_moves(state)
    assert cards_in(moves) == {
        c(Rank.SEVEN, Suit.SPADES),
        c(Rank.KING, Suit.HEARTS),
    }
    assert has_ace_suit(moves, c(Rank.ACE, Suit.DIAMONDS))
    assert has_pick(moves)
    assert not has_end_turn(moves)


def test_r6_illegal_card_raises() -> None:
    state = make_state(
        [[c(Rank.FOUR, Suit.FLOWERS)], [c(Rank.FIVE, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
    )
    with pytest.raises(ValueError):
        play(state, PlayCard(c(Rank.FOUR, Suit.FLOWERS)))


def test_r6_joker_needs_matching_suit_color() -> None:
    red = joker(Color.RED)
    black = joker(Color.BLACK)
    red_top = make_state(
        [[red, black], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
    )
    assert has_card(legal_moves(red_top), red)
    assert not has_card(legal_moves(red_top), black)

    black_top = make_state(
        [[red, black], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.SPADES),
    )
    assert has_card(legal_moves(black_top), black)
    assert not has_card(legal_moves(black_top), red)


def test_r6_after_a_joker_any_matching_color_card_is_legal() -> None:
    top = joker(Color.RED)
    state = make_state(
        [
            [
                c(Rank.SEVEN, Suit.HEARTS),
                c(Rank.SEVEN, Suit.DIAMONDS),
                c(Rank.SEVEN, Suit.SPADES),
                joker(Color.BLACK),
            ],
            [c(Rank.FOUR, Suit.FLOWERS)],
        ],
        top,
    )
    moves = legal_moves(state)
    assert cards_in(moves) == {
        c(Rank.SEVEN, Suit.HEARTS),
        c(Rank.SEVEN, Suit.DIAMONDS),
    }
    assert not has_card(moves, c(Rank.SEVEN, Suit.SPADES))
    assert not has_card(moves, joker(Color.BLACK))


# ---------------------------------------------------------------------------
# Rule 7 and D2: chains
# ---------------------------------------------------------------------------


def test_r7_same_rank_chain_can_use_different_suits() -> None:
    state = make_state(
        [[c(Rank.SEVEN, Suit.SPADES), c(Rank.SEVEN, Suit.DIAMONDS), c(Rank.FOUR, Suit.FLOWERS)],
         [c(Rank.FIVE, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.SEVEN, Suit.SPADES)))
    moves = legal_moves(state)
    assert has_card(moves, c(Rank.SEVEN, Suit.DIAMONDS))
    play(state, PlayCard(c(Rank.SEVEN, Suit.DIAMONDS)))
    assert has_end_turn(legal_moves(state))


def test_r7_only_same_rank_cards_can_be_chained() -> None:
    state = make_state(
        [
            [
                c(Rank.SIX, Suit.HEARTS),
                c(Rank.SIX, Suit.SPADES),
                c(Rank.SEVEN, Suit.HEARTS),
                c(Rank.SEVEN, Suit.SPADES),
            ],
            [c(Rank.FOUR, Suit.FLOWERS)],
        ],
        c(Rank.FIVE, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.SIX, Suit.HEARTS)))
    moves = legal_moves(state)
    assert has_card(moves, c(Rank.SIX, Suit.SPADES))
    assert not has_card(moves, c(Rank.SEVEN, Suit.HEARTS))  # same suit, wrong rank
    assert has_end_turn(moves)
    play(state, PlayCard(c(Rank.SIX, Suit.SPADES)))
    moves = legal_moves(state)
    assert not has_card(moves, c(Rank.SEVEN, Suit.SPADES))  # same suit, wrong rank
    assert has_end_turn(moves)
    with pytest.raises(ValueError):
        play(state, PlayCard(c(Rank.SEVEN, Suit.SPADES)))


def test_r7_user_example_only_the_sevens_can_chain() -> None:
    # 7✿, 7♦ is allowed; 9♦ after them is not (same suit as 7♦, wrong rank).
    state = make_state(
        [
            [
                c(Rank.SEVEN, Suit.FLOWERS),
                c(Rank.SEVEN, Suit.DIAMONDS),
                c(Rank.NINE, Suit.DIAMONDS),
            ],
            [c(Rank.FOUR, Suit.FLOWERS)],
        ],
        c(Rank.SEVEN, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.SEVEN, Suit.FLOWERS)))
    assert has_card(legal_moves(state), c(Rank.SEVEN, Suit.DIAMONDS))
    play(state, PlayCard(c(Rank.SEVEN, Suit.DIAMONDS)))
    moves = legal_moves(state)
    assert not has_card(moves, c(Rank.NINE, Suit.DIAMONDS))
    assert moves == [EndTurn()]
    with pytest.raises(ValueError):
        play(state, PlayCard(c(Rank.NINE, Suit.DIAMONDS)))


def test_r7_user_example_five_flowers_cannot_chain_six_flowers() -> None:
    state = make_state(
        [
            [
                c(Rank.FIVE, Suit.FLOWERS),
                c(Rank.SIX, Suit.FLOWERS),
                c(Rank.SIX, Suit.HEARTS),
                c(Rank.NINE, Suit.HEARTS),
            ],
            [c(Rank.FOUR, Suit.FLOWERS)],
        ],
        c(Rank.FIVE, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.FIVE, Suit.FLOWERS)))
    moves = legal_moves(state)
    assert not has_card(moves, c(Rank.SIX, Suit.FLOWERS))
    assert not has_card(moves, c(Rank.SIX, Suit.HEARTS))
    assert moves == [EndTurn()]
    with pytest.raises(ValueError):
        play(state, PlayCard(c(Rank.SIX, Suit.FLOWERS)))


def test_r7_user_example_six_flowers_six_hearts_not_nine_hearts() -> None:
    # 6✿, 6♥ is allowed; 9♥ after them is not (same suit as 6♥, wrong rank).
    state = make_state(
        [
            [
                c(Rank.SIX, Suit.FLOWERS),
                c(Rank.SIX, Suit.HEARTS),
                c(Rank.NINE, Suit.HEARTS),
            ],
            [c(Rank.FOUR, Suit.FLOWERS)],
        ],
        c(Rank.FIVE, Suit.FLOWERS),
    )
    play(state, PlayCard(c(Rank.SIX, Suit.FLOWERS)))
    assert has_card(legal_moves(state), c(Rank.SIX, Suit.HEARTS))
    play(state, PlayCard(c(Rank.SIX, Suit.HEARTS)))
    moves = legal_moves(state)
    assert not has_card(moves, c(Rank.NINE, Suit.HEARTS))
    assert moves == [EndTurn()]
    with pytest.raises(ValueError):
        play(state, PlayCard(c(Rank.NINE, Suit.HEARTS)))


def test_r7_user_example_nine_hearts_is_standalone() -> None:
    state = make_state(
        [[c(Rank.NINE, Suit.HEARTS), c(Rank.TEN, Suit.HEARTS)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.EIGHT, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.NINE, Suit.HEARTS)))
    assert legal_moves(state) == [EndTurn()]
    with pytest.raises(ValueError):
        play(state, PlayCard(c(Rank.TEN, Suit.HEARTS)))


def test_r7_question_cannot_follow_a_normal_card_of_the_same_suit() -> None:
    state = make_state(
        [
            [c(Rank.FIVE, Suit.FLOWERS), c(Rank.QUEEN, Suit.FLOWERS)],
            [c(Rank.FOUR, Suit.FLOWERS)],
        ],
        c(Rank.FOUR, Suit.FLOWERS),
    )
    play(state, PlayCard(c(Rank.FIVE, Suit.FLOWERS)))
    assert not has_card(legal_moves(state), c(Rank.QUEEN, Suit.FLOWERS))


def test_r9_same_player_penalty_additions_must_match_rank() -> None:
    state = make_state(
        [
            [
                c(Rank.TWO, Suit.HEARTS),
                c(Rank.THREE, Suit.HEARTS),
                c(Rank.TWO, Suit.SPADES),
            ],
            [c(Rank.FOUR, Suit.FLOWERS)],
        ],
        c(Rank.FIVE, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.TWO, Suit.HEARTS)))
    moves = legal_moves(state)
    assert has_card(moves, c(Rank.TWO, Suit.SPADES))
    assert not has_card(moves, c(Rank.THREE, Suit.HEARTS))  # same suit, wrong rank
    assert has_end_turn(moves)
    play(state, PlayCard(c(Rank.TWO, Suit.SPADES)))
    assert legal_moves(state) == [EndTurn()]


# ---------------------------------------------------------------------------
# Rule 8 and D10: winning
# ---------------------------------------------------------------------------


def test_r8_normal_last_card_wins_immediately() -> None:
    state = make_state(
        [[c(Rank.SEVEN, Suit.SPADES)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.SEVEN, Suit.SPADES)))
    assert state.winner == 0
    assert state.is_over
    assert state.phase is Phase.GAME_OVER
    assert legal_moves(state) == []


def test_r8_last_card_special_does_not_win() -> None:
    state = make_state(
        [[c(Rank.TWO, Suit.HEARTS)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.TWO, Suit.HEARTS)))
    assert state.winner is None
    assert not state.is_over
    assert state.phase is Phase.PENALTY
    assert has_end_turn(legal_moves(state))
    assert not has_pick(legal_moves(state))


def test_d10_question_as_last_card_forces_an_immediate_answer_pick() -> None:
    state = make_state(
        [[c(Rank.QUEEN, Suit.HEARTS)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.SIX, Suit.HEARTS),
        draw=[c(Rank.FIVE, Suit.FLOWERS)],
    )
    play(state, PlayCard(c(Rank.QUEEN, Suit.HEARTS)))
    assert state.winner is None
    assert state.phase is Phase.QUESTION_Q
    assert legal_moves(state) == [Pick()]
    play(state, Pick())
    assert state.winner is None
    assert state.current_player == 1
    assert len(state.hands[0]) == 1


def test_d10_jack_as_last_card_applies_skip_and_leaves_cardless() -> None:
    state = make_state(
        [[c(Rank.JACK, Suit.HEARTS)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
        draw=[c(Rank.FIVE, Suit.FLOWERS)],
    )
    play(state, PlayCard(c(Rank.JACK, Suit.HEARTS)))
    assert state.winner is None
    assert state.phase is Phase.J_CHAIN
    assert legal_moves(state) == [EndTurn()]
    play(state, EndTurn())
    # With two players, the jack skips the opponent, so the same player is
    # cardless and must recover on their next turn.
    assert state.current_player == 0
    assert state.phase is Phase.CARD_LESS
    play(state, Pick())
    assert len(state.hands[0]) == 1
    assert state.current_player == 1


# ---------------------------------------------------------------------------
# Rules 9 and 10: penalties
# ---------------------------------------------------------------------------


def test_r9_penalty_values() -> None:
    assert PENALTY_VALUES[Rank.TWO] == 2
    assert PENALTY_VALUES[Rank.THREE] == 3
    assert PENALTY_VALUES[Rank.JOKER] == 5


def test_r10_penalties_accumulate_across_players_until_a_pick() -> None:
    draw = [c(Rank.FOUR, Suit.SPADES), c(Rank.FIVE, Suit.SPADES), c(Rank.SIX, Suit.SPADES),
            c(Rank.SEVEN, Suit.SPADES), c(Rank.EIGHT, Suit.SPADES), c(Rank.NINE, Suit.SPADES)]
    state = make_state(
        [
            [c(Rank.TWO, Suit.HEARTS), c(Rank.FOUR, Suit.FLOWERS)],
            [c(Rank.THREE, Suit.HEARTS), c(Rank.FIVE, Suit.FLOWERS)],
            [c(Rank.SIX, Suit.FLOWERS), c(Rank.SEVEN, Suit.FLOWERS)],
        ],
        c(Rank.FIVE, Suit.HEARTS),
        draw=draw,
    )
    play(state, PlayCard(c(Rank.TWO, Suit.HEARTS)))
    assert state.penalty_total == 2
    assert state.phase is Phase.PENALTY
    assert state.turn_penalty_added
    assert has_end_turn(legal_moves(state))
    assert not has_pick(legal_moves(state))
    play(state, EndTurn())

    assert state.current_player == 1
    assert state.penalty_total == 2
    assert not state.turn_penalty_added
    play(state, PlayCard(c(Rank.THREE, Suit.HEARTS)))
    assert state.penalty_total == 5
    play(state, EndTurn())

    assert state.current_player == 2
    assert state.penalty_total == 5
    assert has_pick(legal_moves(state))
    play(state, Pick())
    assert state.penalty_total == 0
    assert state.current_player == 0
    assert state.phase is Phase.NORMAL
    assert len(state.hands[2]) == 7
    assert state.top_card == c(Rank.THREE, Suit.HEARTS)


def test_r9_joker_adds_five_and_matches_by_color() -> None:
    state = make_state(
        [
            [joker(Color.RED), c(Rank.FOUR, Suit.FLOWERS)],
            [c(Rank.TWO, Suit.HEARTS), c(Rank.THREE, Suit.DIAMONDS), c(Rank.TWO, Suit.SPADES)],
        ],
        c(Rank.FIVE, Suit.HEARTS),
        draw=[c(Rank.SIX, Suit.SPADES)],
    )
    play(state, PlayCard(joker(Color.RED)))
    assert state.penalty_total == 5
    assert state.top_card == joker(Color.RED)
    assert state.active_suit is None
    assert state.active_rank is None
    assert state.active_color is Color.RED
    assert has_end_turn(legal_moves(state))
    play(state, EndTurn())

    assert state.current_player == 1
    moves = legal_moves(state)
    assert has_card(moves, c(Rank.TWO, Suit.HEARTS))
    assert has_card(moves, c(Rank.THREE, Suit.DIAMONDS))
    assert not has_card(moves, c(Rank.TWO, Suit.SPADES))
    play(state, PlayCard(c(Rank.TWO, Suit.HEARTS)))
    assert state.penalty_total == 7
    assert has_card(legal_moves(state), c(Rank.TWO, Suit.SPADES))
    play(state, PlayCard(c(Rank.TWO, Suit.SPADES)))
    assert state.penalty_total == 9
    assert has_end_turn(legal_moves(state))
    assert not has_pick(legal_moves(state))


def test_r9_black_joker_cannot_be_played_on_red_top() -> None:
    state = make_state(
        [[joker(Color.BLACK)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
    )
    assert not has_card(legal_moves(state), joker(Color.BLACK))


# ---------------------------------------------------------------------------
# Rules 11, 12 and 13: aces
# ---------------------------------------------------------------------------


def test_r11_ace_nullifies_entire_penalty_even_with_a_penalty_card() -> None:
    state = make_state(
        [
            [c(Rank.ACE, Suit.FLOWERS), c(Rank.THREE, Suit.SPADES)],
            [c(Rank.FOUR, Suit.HEARTS), c(Rank.FIVE, Suit.FLOWERS)],
        ],
        c(Rank.THREE, Suit.HEARTS),
        discard_extra=[c(Rank.TWO, Suit.HEARTS)],
        penalty_total=5,
        phase=Phase.PENALTY,
        turn_penalty_added=False,
    )
    moves = legal_moves(state)
    assert has_ace_nullify(moves, c(Rank.ACE, Suit.FLOWERS))
    assert has_card(moves, c(Rank.THREE, Suit.SPADES))
    assert has_pick(moves)

    play(state, PlayAce(c(Rank.ACE, Suit.FLOWERS), None))
    assert state.penalty_total == 0
    assert state.current_player == 1
    assert state.phase is Phase.NORMAL
    assert state.top_card == c(Rank.THREE, Suit.HEARTS)
    assert state.discard_pile[1] == c(Rank.ACE, Suit.FLOWERS)
    assert state.active_suit == Suit.HEARTS
    assert state.active_rank == Rank.THREE
    # The next player must match the last penalty card, not the ace.
    moves = legal_moves(state)
    assert has_card(moves, c(Rank.FOUR, Suit.HEARTS))
    assert not has_card(moves, c(Rank.FIVE, Suit.FLOWERS))


def test_r11_ace_cannot_nullify_after_adding_a_penalty_card() -> None:
    state = make_state(
        [[c(Rank.ACE, Suit.FLOWERS), c(Rank.TWO, Suit.HEARTS)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.TWO, Suit.HEARTS),
        penalty_total=2,
        phase=Phase.PENALTY,
        turn_penalty_added=True,
    )
    moves = legal_moves(state)
    assert not has_ace_nullify(moves, c(Rank.ACE, Suit.FLOWERS))
    assert not has_pick(moves)
    assert has_end_turn(moves)


def test_r12_ace_suit_change_is_standalone_wild() -> None:
    state = make_state(
        [
            [c(Rank.ACE, Suit.FLOWERS), c(Rank.FOUR, Suit.FLOWERS)],
            [c(Rank.FIVE, Suit.SPADES), c(Rank.FIVE, Suit.HEARTS)],
        ],
        c(Rank.SEVEN, Suit.HEARTS),
    )
    moves = legal_moves(state)
    assert has_ace_suit(moves, c(Rank.ACE, Suit.FLOWERS))
    assert not has_ace_nullify(moves, c(Rank.ACE, Suit.FLOWERS))

    play(state, PlayAce(c(Rank.ACE, Suit.FLOWERS), Suit.SPADES))
    assert state.active_suit == Suit.SPADES
    assert state.active_rank == Rank.ACE
    assert state.active_color == Color.BLACK
    assert state.top_card == c(Rank.ACE, Suit.FLOWERS)
    assert state.current_player == 1

    moves = legal_moves(state)
    assert has_card(moves, c(Rank.FIVE, Suit.SPADES))
    assert not has_card(moves, c(Rank.FIVE, Suit.HEARTS))


def test_r12_ace_suit_change_must_be_first_card_of_turn() -> None:
    state = make_state(
        [[c(Rank.SEVEN, Suit.FLOWERS), c(Rank.ACE, Suit.FLOWERS)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.SEVEN, Suit.FLOWERS)))
    assert not any(
        isinstance(move, PlayAce) and move.card == c(Rank.ACE, Suit.FLOWERS)
        for move in legal_moves(state)
    )


def test_r12_ace_may_declare_its_printed_suit() -> None:
    state = make_state(
        [[c(Rank.ACE, Suit.FLOWERS)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
    )
    moves = legal_moves(state)
    assert any(
        isinstance(move, PlayAce)
        and move.card == c(Rank.ACE, Suit.FLOWERS)
        and move.declared_suit == Suit.FLOWERS
        for move in moves
    )


def test_r13_ace_never_both_nullifies_and_changes_suit() -> None:
    penalty_state = make_state(
        [[c(Rank.ACE, Suit.FLOWERS)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.TWO, Suit.HEARTS),
        penalty_total=2,
        phase=Phase.PENALTY,
        turn_penalty_added=False,
    )
    moves = legal_moves(penalty_state)
    assert has_ace_nullify(moves, c(Rank.ACE, Suit.FLOWERS))
    assert not has_ace_suit(moves, c(Rank.ACE, Suit.FLOWERS))

    normal_state = make_state(
        [[c(Rank.ACE, Suit.FLOWERS)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
    )
    moves = legal_moves(normal_state)
    assert has_ace_suit(moves, c(Rank.ACE, Suit.FLOWERS))
    assert not has_ace_nullify(moves, c(Rank.ACE, Suit.FLOWERS))


# ---------------------------------------------------------------------------
# Rule 14: Q/8 questions
# ---------------------------------------------------------------------------


def test_r14_question_combo_example() -> None:
    hand = [
        c(Rank.QUEEN, Suit.HEARTS),
        c(Rank.QUEEN, Suit.SPADES),
        c(Rank.EIGHT, Suit.SPADES),
        c(Rank.EIGHT, Suit.HEARTS),
        c(Rank.SEVEN, Suit.HEARTS),
        c(Rank.SEVEN, Suit.SPADES),
    ]
    state = make_state([hand, [c(Rank.FOUR, Suit.FLOWERS)]], c(Rank.SIX, Suit.HEARTS))

    play(state, PlayCard(c(Rank.QUEEN, Suit.HEARTS)))
    assert state.phase is Phase.QUESTION_Q
    moves = legal_moves(state)
    assert has_card(moves, c(Rank.QUEEN, Suit.SPADES))
    assert has_card(moves, c(Rank.EIGHT, Suit.HEARTS))
    assert not has_card(moves, c(Rank.EIGHT, Suit.SPADES))
    assert has_card(moves, c(Rank.SEVEN, Suit.HEARTS))
    assert has_pick(moves)

    play(state, PlayCard(c(Rank.QUEEN, Suit.SPADES)))
    moves = legal_moves(state)
    assert has_card(moves, c(Rank.EIGHT, Suit.SPADES))
    assert not has_card(moves, c(Rank.EIGHT, Suit.HEARTS))
    assert not has_card(moves, c(Rank.SEVEN, Suit.HEARTS))

    play(state, PlayCard(c(Rank.EIGHT, Suit.SPADES)))
    assert state.phase is Phase.QUESTION_8
    moves = legal_moves(state)
    assert has_card(moves, c(Rank.EIGHT, Suit.HEARTS))
    assert has_card(moves, c(Rank.SEVEN, Suit.SPADES))
    assert not has_card(moves, c(Rank.SEVEN, Suit.HEARTS))

    play(state, PlayCard(c(Rank.EIGHT, Suit.HEARTS)))
    moves = legal_moves(state)
    assert has_card(moves, c(Rank.SEVEN, Suit.HEARTS))
    assert not has_card(moves, c(Rank.SEVEN, Suit.SPADES))

    play(state, PlayCard(c(Rank.SEVEN, Suit.HEARTS)))
    assert state.phase is Phase.ANSWER
    moves = legal_moves(state)
    assert has_card(moves, c(Rank.SEVEN, Suit.SPADES))
    assert has_end_turn(moves)
    play(state, PlayCard(c(Rank.SEVEN, Suit.SPADES)))
    assert state.winner == 0


def test_r14_answer_group_is_one_rank() -> None:
    state = make_state(
        [
            [c(Rank.QUEEN, Suit.HEARTS), c(Rank.EIGHT, Suit.HEARTS), c(Rank.SEVEN, Suit.HEARTS),
             c(Rank.NINE, Suit.HEARTS)],
            [c(Rank.FOUR, Suit.FLOWERS)],
        ],
        c(Rank.SIX, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.QUEEN, Suit.HEARTS)))
    play(state, PlayCard(c(Rank.EIGHT, Suit.HEARTS)))
    play(state, PlayCard(c(Rank.SEVEN, Suit.HEARTS)))
    assert state.phase is Phase.ANSWER
    moves = legal_moves(state)
    assert not has_card(moves, c(Rank.NINE, Suit.HEARTS))
    assert has_end_turn(moves)


def test_r14_failure_to_answer_picks_one_and_ends_turn() -> None:
    state = make_state(
        [[c(Rank.QUEEN, Suit.HEARTS), c(Rank.FOUR, Suit.FLOWERS)], [c(Rank.FIVE, Suit.FLOWERS)]],
        c(Rank.SIX, Suit.HEARTS),
        draw=[c(Rank.SEVEN, Suit.FLOWERS)],
    )
    play(state, PlayCard(c(Rank.QUEEN, Suit.HEARTS)))
    assert state.phase is Phase.QUESTION_Q
    assert legal_moves(state) == [Pick()]
    play(state, Pick())
    assert state.current_player == 1
    assert state.phase is Phase.NORMAL
    assert state.question is None
    assert len(state.hands[0]) == 2
    assert state.top_card == c(Rank.QUEEN, Suit.HEARTS)


def test_r14_no_other_special_between_question_and_answer() -> None:
    state = make_state(
        [
            [c(Rank.QUEEN, Suit.HEARTS), c(Rank.JACK, Suit.HEARTS), c(Rank.SEVEN, Suit.HEARTS)],
            [c(Rank.FOUR, Suit.FLOWERS)],
        ],
        c(Rank.SIX, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.QUEEN, Suit.HEARTS)))
    moves = legal_moves(state)
    assert not has_card(moves, c(Rank.JACK, Suit.HEARTS))
    assert has_card(moves, c(Rank.SEVEN, Suit.HEARTS))


def test_r14_eight_can_start_a_question_without_a_queen() -> None:
    state = make_state(
        [[c(Rank.EIGHT, Suit.HEARTS), c(Rank.SEVEN, Suit.HEARTS)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.SIX, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.EIGHT, Suit.HEARTS)))
    assert state.phase is Phase.QUESTION_8
    play(state, PlayCard(c(Rank.SEVEN, Suit.HEARTS)))
    assert state.winner == 0


def test_r14_eight_diamond_can_be_followed_by_queen_diamond() -> None:
    state = make_state(
        [
            [
                c(Rank.EIGHT, Suit.DIAMONDS),
                c(Rank.QUEEN, Suit.DIAMONDS),
                c(Rank.SEVEN, Suit.DIAMONDS),
            ],
            [c(Rank.FOUR, Suit.FLOWERS)],
        ],
        c(Rank.SIX, Suit.DIAMONDS),
    )
    play(state, PlayCard(c(Rank.EIGHT, Suit.DIAMONDS)))
    moves = legal_moves(state)
    assert has_card(moves, c(Rank.QUEEN, Suit.DIAMONDS))
    assert has_card(moves, c(Rank.SEVEN, Suit.DIAMONDS))
    play(state, PlayCard(c(Rank.QUEEN, Suit.DIAMONDS)))
    assert state.phase is Phase.QUESTION_Q
    assert has_card(legal_moves(state), c(Rank.SEVEN, Suit.DIAMONDS))
    play(state, PlayCard(c(Rank.SEVEN, Suit.DIAMONDS)))
    assert state.winner == 0


def test_r14_queen_diamond_can_be_followed_by_eight_diamond() -> None:
    state = make_state(
        [
            [
                c(Rank.QUEEN, Suit.DIAMONDS),
                c(Rank.EIGHT, Suit.DIAMONDS),
                c(Rank.SEVEN, Suit.DIAMONDS),
            ],
            [c(Rank.FOUR, Suit.FLOWERS)],
        ],
        c(Rank.SIX, Suit.DIAMONDS),
    )
    play(state, PlayCard(c(Rank.QUEEN, Suit.DIAMONDS)))
    assert has_card(legal_moves(state), c(Rank.EIGHT, Suit.DIAMONDS))
    play(state, PlayCard(c(Rank.EIGHT, Suit.DIAMONDS)))
    assert state.phase is Phase.QUESTION_8
    play(state, PlayCard(c(Rank.SEVEN, Suit.DIAMONDS)))
    assert state.winner == 0


def test_r14_queen_of_wrong_suit_cannot_follow_an_eight() -> None:
    state = make_state(
        [
            [
                c(Rank.EIGHT, Suit.DIAMONDS),
                c(Rank.QUEEN, Suit.HEARTS),
                c(Rank.QUEEN, Suit.DIAMONDS),
            ],
            [c(Rank.FOUR, Suit.FLOWERS)],
        ],
        c(Rank.SIX, Suit.DIAMONDS),
    )
    play(state, PlayCard(c(Rank.EIGHT, Suit.DIAMONDS)))
    moves = legal_moves(state)
    assert not has_card(moves, c(Rank.QUEEN, Suit.HEARTS))
    assert has_card(moves, c(Rank.QUEEN, Suit.DIAMONDS))


def test_r14_questions_can_alternate_and_chain_same_rank() -> None:
    state = make_state(
        [
            [
                c(Rank.QUEEN, Suit.DIAMONDS),
                c(Rank.EIGHT, Suit.DIAMONDS),
                c(Rank.EIGHT, Suit.FLOWERS),
                c(Rank.QUEEN, Suit.FLOWERS),
                c(Rank.SEVEN, Suit.FLOWERS),
            ],
            [c(Rank.FOUR, Suit.HEARTS)],
        ],
        c(Rank.SIX, Suit.DIAMONDS),
    )
    play(state, PlayCard(c(Rank.QUEEN, Suit.DIAMONDS)))
    play(state, PlayCard(c(Rank.EIGHT, Suit.DIAMONDS)))
    assert state.phase is Phase.QUESTION_8
    play(state, PlayCard(c(Rank.EIGHT, Suit.FLOWERS)))  # same rank 8
    assert state.phase is Phase.QUESTION_8
    play(state, PlayCard(c(Rank.QUEEN, Suit.FLOWERS)))  # suit switch 8 -> Q
    assert state.phase is Phase.QUESTION_Q
    play(state, PlayCard(c(Rank.SEVEN, Suit.FLOWERS)))  # normal answer to Q
    assert state.winner == 0


# ---------------------------------------------------------------------------
# Rules 15 and 16: J and K
# ---------------------------------------------------------------------------


def test_r15_jack_skips_the_next_player() -> None:
    state = make_state(
        [[c(Rank.JACK, Suit.HEARTS), c(Rank.FOUR, Suit.FLOWERS)], [c(Rank.FIVE, Suit.FLOWERS)],
         [c(Rank.SIX, Suit.FLOWERS)]],
        c(Rank.FIVE, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.JACK, Suit.HEARTS)))
    assert state.phase is Phase.J_CHAIN
    assert legal_moves(state) == [EndTurn()]
    play(state, EndTurn())
    assert state.current_player == 2


def test_r15_multiple_jacks_skip_multiple_players() -> None:
    state = make_state(
        [
            [c(Rank.JACK, Suit.HEARTS), c(Rank.JACK, Suit.SPADES), c(Rank.FOUR, Suit.FLOWERS)],
            [c(Rank.FIVE, Suit.FLOWERS)],
            [c(Rank.SIX, Suit.FLOWERS)],
        ],
        c(Rank.FIVE, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.JACK, Suit.HEARTS)))
    play(state, PlayCard(c(Rank.JACK, Suit.SPADES)))
    play(state, EndTurn())
    assert state.current_player == 0


def test_r15_jack_cannot_be_followed_by_another_rank() -> None:
    state = make_state(
        [[c(Rank.JACK, Suit.HEARTS), c(Rank.SEVEN, Suit.HEARTS)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.FIVE, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.JACK, Suit.HEARTS)))
    assert not has_card(legal_moves(state), c(Rank.SEVEN, Suit.HEARTS))


def test_r16_king_reverses_direction() -> None:
    state = make_state(
        [
            [c(Rank.KING, Suit.HEARTS), c(Rank.FOUR, Suit.FLOWERS)],
            [c(Rank.FIVE, Suit.FLOWERS)],
            [c(Rank.SIX, Suit.FLOWERS)],
            [c(Rank.SEVEN, Suit.FLOWERS)],
        ],
        c(Rank.FIVE, Suit.HEARTS),
        current_player=0,
        direction=1,
    )
    play(state, PlayCard(c(Rank.KING, Suit.HEARTS)))
    assert state.phase is Phase.K_CHAIN
    play(state, EndTurn())
    assert state.direction == -1
    assert state.current_player == 3


def test_r16_two_kings_restore_direction() -> None:
    state = make_state(
        [
            [c(Rank.KING, Suit.HEARTS), c(Rank.KING, Suit.SPADES), c(Rank.FOUR, Suit.FLOWERS)],
            [c(Rank.FIVE, Suit.FLOWERS)],
            [c(Rank.SIX, Suit.FLOWERS)],
            [c(Rank.SEVEN, Suit.FLOWERS)],
        ],
        c(Rank.FIVE, Suit.HEARTS),
        direction=1,
    )
    play(state, PlayCard(c(Rank.KING, Suit.HEARTS)))
    play(state, PlayCard(c(Rank.KING, Suit.SPADES)))
    play(state, EndTurn())
    assert state.direction == 1
    assert state.current_player == 1


def test_r16_king_cannot_be_followed_by_another_rank() -> None:
    state = make_state(
        [[c(Rank.KING, Suit.HEARTS), c(Rank.SEVEN, Suit.HEARTS)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.FIVE, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.KING, Suit.HEARTS)))
    assert not has_card(legal_moves(state), c(Rank.SEVEN, Suit.HEARTS))


# ---------------------------------------------------------------------------
# Rule 17: reshuffling and exhaustion
# ---------------------------------------------------------------------------


def test_r17_reshuffles_discard_except_the_top_card() -> None:
    top = c(Rank.SIX, Suit.HEARTS)
    state = make_state(
        [[c(Rank.FOUR, Suit.FLOWERS), c(Rank.FIVE, Suit.FLOWERS)], [c(Rank.SEVEN, Suit.FLOWERS)]],
        top,
        draw=[],
        discard_extra=[c(Rank.EIGHT, Suit.FLOWERS), c(Rank.NINE, Suit.FLOWERS)],
        current_player=0,
    )
    before_total = state.total_cards()
    play(state, Pick())
    assert state.top_card == top
    assert len(state.discard_pile) == 1
    assert len(state.draw_pile) == 1
    assert len(state.hands[0]) == 3
    assert state.total_cards() == before_total


def test_r17_penalty_pick_can_reshuffle_mid_pick() -> None:
    top = c(Rank.THREE, Suit.HEARTS)
    state = make_state(
        [[c(Rank.FOUR, Suit.FLOWERS)], [c(Rank.FIVE, Suit.FLOWERS)]],
        top,
        draw=[c(Rank.SIX, Suit.SPADES), c(Rank.SEVEN, Suit.SPADES)],
        discard_extra=[
            c(Rank.EIGHT, Suit.SPADES),
            c(Rank.NINE, Suit.SPADES),
            c(Rank.TEN, Suit.SPADES),
            c(Rank.JACK, Suit.SPADES),
            c(Rank.QUEEN, Suit.SPADES),
        ],
        penalty_total=5,
        phase=Phase.PENALTY,
        turn_penalty_added=False,
    )
    before_total = state.total_cards()
    play(state, Pick())
    assert state.penalty_total == 0
    assert len(state.hands[0]) == 6
    assert state.total_cards() == before_total
    assert state.top_card == top


def test_r17_exhaustion_ends_in_a_draw() -> None:
    state = make_state(
        [[c(Rank.FOUR, Suit.FLOWERS)], [c(Rank.FIVE, Suit.FLOWERS)]],
        c(Rank.SIX, Suit.HEARTS),
        draw=[],
    )
    play(state, Pick())
    assert state.is_draw
    assert state.winner is None
    assert state.phase is Phase.GAME_OVER
    assert len(state.hands[0]) == 1


def test_r17_penalty_exhaustion_draws_what_it_can_then_draws_the_game() -> None:
    state = make_state(
        [[c(Rank.FOUR, Suit.FLOWERS)], [c(Rank.FIVE, Suit.FLOWERS)]],
        c(Rank.TWO, Suit.HEARTS),
        draw=[c(Rank.SEVEN, Suit.SPADES)],
        penalty_total=5,
        phase=Phase.PENALTY,
        turn_penalty_added=False,
    )
    play(state, Pick())
    assert state.is_draw
    assert len(state.hands[0]) == 2


# ---------------------------------------------------------------------------
# Voluntary picking, cardless turns, and A nullify details
# ---------------------------------------------------------------------------


def test_voluntary_pick_is_available_at_turn_start_even_with_a_play() -> None:
    state = make_state(
        [[c(Rank.SEVEN, Suit.SPADES), c(Rank.FOUR, Suit.FLOWERS)], [c(Rank.FIVE, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
        draw=[c(Rank.SIX, Suit.FLOWERS)],
    )
    moves = legal_moves(state)
    assert has_card(moves, c(Rank.SEVEN, Suit.SPADES))
    assert has_pick(moves)
    play(state, Pick())
    assert state.current_player == 1
    assert len(state.hands[0]) == 3


def test_voluntary_pick_is_not_available_after_playing_a_card() -> None:
    state = make_state(
        [[c(Rank.SEVEN, Suit.SPADES), c(Rank.FOUR, Suit.FLOWERS)], [c(Rank.FIVE, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
        draw=[c(Rank.SIX, Suit.FLOWERS)],
    )
    play(state, PlayCard(c(Rank.SEVEN, Suit.SPADES)))
    assert not has_pick(legal_moves(state))
    assert has_end_turn(legal_moves(state))


def test_cardless_player_picks_one_and_ends_turn() -> None:
    state = make_state(
        [[], [c(Rank.FIVE, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
        draw=[c(Rank.SIX, Suit.FLOWERS)],
        phase=Phase.CARD_LESS,
    )
    assert legal_moves(state) == [Pick()]
    play(state, Pick())
    assert len(state.hands[0]) == 1
    assert state.current_player == 1
    assert state.phase is Phase.NORMAL


def test_cardless_player_picks_the_penalty() -> None:
    state = make_state(
        [[], [c(Rank.FIVE, Suit.FLOWERS)]],
        c(Rank.TWO, Suit.HEARTS),
        draw=[c(Rank.SIX, Suit.FLOWERS), c(Rank.SEVEN, Suit.FLOWERS)],
        penalty_total=2,
        phase=Phase.CARD_LESS,
    )
    play(state, Pick())
    assert len(state.hands[0]) == 2
    assert state.penalty_total == 0
    assert state.current_player == 1


def test_a_nullify_then_reshuffle_keeps_last_penalty_card_on_top() -> None:
    top = c(Rank.THREE, Suit.HEARTS)
    state = make_state(
        [[c(Rank.ACE, Suit.FLOWERS)], [c(Rank.FOUR, Suit.HEARTS)]],
        top,
        draw=[],
        discard_extra=[c(Rank.TWO, Suit.HEARTS), c(Rank.FIVE, Suit.HEARTS)],
        penalty_total=5,
        phase=Phase.PENALTY,
        turn_penalty_added=False,
    )
    play(state, PlayAce(c(Rank.ACE, Suit.FLOWERS), None))
    assert state.top_card == top
    assert state.discard_pile[1] == c(Rank.ACE, Suit.FLOWERS)
    # Player 1 voluntarily picks; the reshuffle must keep the effective top.
    play(state, Pick())
    assert state.top_card == top


# ---------------------------------------------------------------------------
# Illegal moves and end-state guards
# ---------------------------------------------------------------------------


def test_illegal_moves_raise() -> None:
    state = make_state(
        [[c(Rank.FOUR, Suit.FLOWERS), c(Rank.SEVEN, Suit.SPADES)], [c(Rank.FIVE, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
    )
    with pytest.raises(ValueError):
        play(state, PlayCard(c(Rank.FOUR, Suit.FLOWERS)))
    with pytest.raises(ValueError):
        play(state, EndTurn())
    with pytest.raises(ValueError):
        play(state, PlayAce(c(Rank.ACE, Suit.HEARTS), None))


def test_cannot_apply_move_after_game_over() -> None:
    state = make_state(
        [[c(Rank.SEVEN, Suit.SPADES)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.SEVEN, Suit.SPADES)))
    with pytest.raises(RuntimeError):
        play(state, Pick())


def test_new_game_deterministic_from_seed() -> None:
    a = new_game(3, random.Random(99))
    b = new_game(3, random.Random(99))
    assert [sorted(card.label for card in hand) for hand in a.hands] == [
        sorted(card.label for card in hand) for hand in b.hands
    ]
    assert a.top_card == b.top_card
    assert a.current_player == b.current_player
    assert a.direction == b.direction


def test_r18_first_player_to_finish_with_a_normal_card_wins() -> None:
    state = make_state(
        [
            [c(Rank.SEVEN, Suit.SPADES)],
            [c(Rank.SIX, Suit.FLOWERS)],
            [c(Rank.EIGHT, Suit.FLOWERS)],
        ],
        c(Rank.SEVEN, Suit.HEARTS),
    )
    play(state, PlayCard(c(Rank.SEVEN, Suit.SPADES)))
    assert state.winner == 0
    assert state.is_over
    assert legal_moves(state) == []
    # The other players still have cards; the game ends at the first finisher.
    assert len(state.hands[1]) == 1
    assert len(state.hands[2]) == 1
