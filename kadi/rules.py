"""Poka rules engine.

Only this module decides what is legal.  Other modules (bots, the Gymnasium
wrapper, the CLI) must call :func:`legal_moves` and :func:`apply_move` rather
than re-implementing rule checks.

This module must not import Gymnasium, NumPy or any ML library.  Randomness is
supplied by the caller as a ``random.Random`` instance.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TypeAlias

from .cards import (
    CARD_TO_INDEX,
    SUIT_INDEX,
    SUITS,
    Card,
    Deck,
    Rank,
    Suit,
    build_deck,
)
from .state import GameState, Phase, QuestionState

# ---------------------------------------------------------------------------
# Moves
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PlayCard:
    """Play a non-ace card from hand."""

    card: Card


@dataclass(frozen=True, slots=True)
class PlayAce:
    """Play an ace.

    ``declared_suit is None`` means the ace nullifies a penalty.  Otherwise the
    ace changes the suit to ``declared_suit`` (rule 12).
    """

    card: Card
    declared_suit: Suit | None = None


@dataclass(frozen=True, slots=True)
class EndTurn:
    """Explicitly end the current turn."""


@dataclass(frozen=True, slots=True)
class Pick:
    """Draw cards: a voluntary pick, a penalty pick, or a question answer."""


Move: TypeAlias = PlayCard | PlayAce | EndTurn | Pick

PENALTY_VALUES: dict[Rank, int] = {
    Rank.TWO: 2,
    Rank.THREE: 3,
    Rank.JOKER: 5,
}


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


def new_game(num_players: int, rng: random.Random) -> GameState:
    """Shuffle, deal four cards each, and reveal a normal starting card."""

    if not 2 <= num_players <= 4:
        raise ValueError("Poka supports 2 to 4 players")

    deck = Deck(build_deck())
    deck.shuffle(rng)

    hands: list[list[Card]] = [[] for _ in range(num_players)]
    # Deal round-robin, four cards each (rule 2).
    for _ in range(4):
        for player in range(num_players):
            hands[player].append(deck.draw())

    # Rule 4: the starting top card must be a normal card.  Special cards
    # revealed while searching go to the bottom of the pick pile in the order
    # they were revealed.
    specials: list[Card] = []
    while True:
        card = deck.draw()
        if card.is_normal:
            top_card = card
            break
        specials.append(card)
    deck.put_on_bottom_many(specials)

    first_player = rng.randrange(num_players)
    state = GameState(
        num_players=num_players,
        hands=hands,
        draw_pile=deck,
        discard_pile=[top_card],
        current_player=first_player,
        direction=1,
        active_suit=top_card.suit,
        active_rank=top_card.rank,
        active_color=top_card.color,
        phase=Phase.NORMAL,
        first_player=first_player,
    )
    return state


# ---------------------------------------------------------------------------
# Legality
# ---------------------------------------------------------------------------


def legal_moves(state: GameState) -> list[Move]:
    """Return every legal move for the current player, in a stable order."""

    if state.is_over:
        return []

    if state.phase is Phase.GAME_OVER:
        return []
    if state.phase is Phase.CARD_LESS:
        moves: list[Move] = [Pick()]
    elif state.phase is Phase.PENALTY:
        moves = _legal_penalty(state)
    elif state.phase in (Phase.QUESTION_Q, Phase.QUESTION_8):
        moves = _legal_question(state)
    elif state.phase is Phase.ANSWER:
        moves = _legal_answer(state)
    elif state.phase is Phase.J_CHAIN:
        moves = _legal_rank_chain(state, Rank.JACK)
    elif state.phase is Phase.K_CHAIN:
        moves = _legal_rank_chain(state, Rank.KING)
    elif state.phase is Phase.NORMAL:
        moves = _legal_normal(state)
    else:  # pragma: no cover - defensive
        raise RuntimeError(f"Unknown phase: {state.phase!r}")

    return sorted(moves, key=_move_sort_key)


def _legal_normal(state: GameState) -> list[Move]:
    moves: list[Move] = []
    hand = state.current_hand

    # An ace suit-change is standalone: it may only be the first card of a
    # normal turn (rule 12, decision F3).
    if state.turn_cards_played == 0:
        for card in hand:
            if card.is_ace:
                for suit in SUITS:
                    moves.append(PlayAce(card, suit))
        # A player may choose to pick instead of playing (decision D4).
        moves.append(Pick())

    for card in hand:
        if card.is_ace:
            continue
        if state.turn_cards_played == 0:
            # First card of the turn: match the top card by suit or rank
            # (jokers by colour).
            if _matches(state, card):
                moves.append(PlayCard(card))
        else:
            # Rule 7 correction (2026-12-17): after the first card, only cards
            # of the SAME RANK may be chained.  Matching a different rank by
            # suit is not enough to continue a chain.
            if card.rank is state.top_card.rank and _matches(state, card):
                moves.append(PlayCard(card))

    if state.turn_cards_played > 0:
        moves.append(EndTurn())

    return moves


def _legal_penalty(state: GameState) -> list[Move]:
    moves: list[Move] = []
    hand = state.current_hand

    if state.turn_penalty_added:
        # After adding a penalty card, the player may only add more penalty
        # cards of the SAME RANK or stop and pass the total on (rule 7,
        # decision N3, corrected 2026-12-17).
        for card in hand:
            if (
                card.is_penalty
                and not card.is_ace
                and card.rank is state.top_card.rank
                and _matches(state, card)
            ):
                moves.append(PlayCard(card))
        moves.append(EndTurn())
        return moves

    # Facing a penalty from a previous turn: add a penalty card, nullify with
    # an ace, or pick.  There is no "pass" without paying.
    for card in hand:
        if card.is_penalty and not card.is_ace and _matches(state, card):
            moves.append(PlayCard(card))
        if card.is_ace:
            moves.append(PlayAce(card, None))
    moves.append(Pick())
    return moves


def _legal_question(state: GameState) -> list[Move]:
    question = state.question
    if question is None:
        raise RuntimeError("Question phase without question state")

    moves: list[Move] = []
    hand = state.current_hand

    if state.phase is Phase.QUESTION_Q:
        for card in hand:
            if card.rank is Rank.QUEEN:
                # Any Q chains by rank (rule 7).
                moves.append(PlayCard(card))
            elif card.rank is Rank.EIGHT and card.suit == question.last_q_suit:
                # An 8 following a Q must match the last Q's suit (rule 14).
                moves.append(PlayCard(card))
            elif card.is_normal and card.suit == question.last_question_suit:
                # First normal answer matches the last question's suit.
                moves.append(PlayCard(card))
    else:  # QUESTION_8
        for card in hand:
            if card.rank is Rank.EIGHT:
                # More 8s chain by rank (rule 7).
                moves.append(PlayCard(card))
            elif card.rank is Rank.QUEEN and card.suit == question.last_question_suit:
                # A Q following an 8 must match the last 8's suit (rule 14).
                moves.append(PlayCard(card))
            elif card.is_normal and card.suit == question.last_question_suit:
                moves.append(PlayCard(card))

    # A player who cannot or will not answer picks one card (decision N4/F1).
    moves.append(Pick())
    return moves


def _legal_answer(state: GameState) -> list[Move]:
    question = state.question
    if question is None or question.answer_rank is None:
        raise RuntimeError("Answer phase without an answer rank")

    moves: list[Move] = []
    for card in state.current_hand:
        if card.is_normal and card.rank is question.answer_rank:
            moves.append(PlayCard(card))
    moves.append(EndTurn())
    return moves


def _legal_rank_chain(state: GameState, rank: Rank) -> list[Move]:
    moves: list[Move] = [
        PlayCard(card) for card in state.current_hand if card.rank is rank
    ]
    moves.append(EndTurn())
    return moves


def _matches(state: GameState, card: Card) -> bool:
    """Does ``card`` match the effective top card by suit or rank?

    Jokers match by colour (rule 9).  Aces are handled separately because they
    are wild suit-changes or penalty nullifiers (rules 11-13).
    """

    if card.is_ace:
        return False

    if card.is_joker:
        return state.active_color is not None and card.color is state.active_color

    # A joker as the effective top is matched by colour only.
    if state.active_suit is None and state.active_rank is None:
        return state.active_color is not None and card.color is state.active_color

    if state.active_suit is not None and card.suit is state.active_suit:
        return True
    if state.active_rank is not None and card.rank is state.active_rank:
        return True
    return False


# ---------------------------------------------------------------------------
# Applying moves
# ---------------------------------------------------------------------------


def apply_move(
    state: GameState,
    move: Move,
    rng: random.Random,
    *,
    validate: bool = True,
) -> GameState:
    """Apply ``move`` to ``state`` in place and return the state.

    With ``validate=True`` (the default) an illegal move raises ``ValueError``.
    Facades such as the Gymnasium environment may pass ``validate=False`` after
    checking the action mask themselves.
    """

    if state.is_over:
        raise RuntimeError("Cannot apply a move after the game has ended")

    if validate and move not in legal_moves(state):
        raise ValueError(f"Illegal move: {describe_move(move)}")

    if isinstance(move, Pick):
        _apply_pick(state, rng)
    elif isinstance(move, EndTurn):
        _apply_end_turn(state)
    elif isinstance(move, PlayAce):
        _apply_ace(state, move)
    elif isinstance(move, PlayCard):
        _apply_play_card(state, move)
    else:  # pragma: no cover - defensive
        raise TypeError(f"Unknown move type: {type(move)!r}")

    state.move_count += 1
    return state


def _remove_from_hand(state: GameState, card: Card) -> None:
    try:
        state.hands[state.current_player].remove(card)
    except ValueError as exc:
        raise ValueError(f"Card {card.label} is not in the current hand") from exc


def _apply_play_card(state: GameState, move: PlayCard) -> None:
    card = move.card
    if card.is_ace:
        raise ValueError("Aces must be played with PlayAce")

    player = state.current_player
    _remove_from_hand(state, card)
    state.discard_pile.insert(0, card)
    state.turn_cards_played += 1

    if card.is_joker:
        state.active_suit = None
        state.active_rank = None
        state.active_color = card.color
    else:
        state.active_suit = card.suit
        state.active_rank = card.rank
        state.active_color = card.color

    if card.is_normal:
        if state.phase in (Phase.QUESTION_Q, Phase.QUESTION_8):
            question = state.question
            if question is None:
                raise RuntimeError("Question phase without question state")
            question.answer_rank = card.rank
            state.phase = Phase.ANSWER
        elif state.phase is Phase.ANSWER:
            pass
        elif state.phase is Phase.NORMAL:
            pass
        else:  # pragma: no cover - legal_moves prevents this
            raise RuntimeError(f"Normal card played in phase {state.phase}")

        if not state.hands[player]:
            _win(state, player)
        return

    if card.rank is Rank.QUEEN:
        if state.phase is Phase.NORMAL:
            state.question = QuestionState(
                last_q_suit=card.suit,
                last_question_suit=card.suit,
                last_question_rank=Rank.QUEEN,
            )
            state.phase = Phase.QUESTION_Q
        elif state.phase is Phase.QUESTION_Q:
            question = state.question
            if question is None:
                raise RuntimeError("Question phase without question state")
            question.last_q_suit = card.suit
            question.last_question_suit = card.suit
            question.last_question_rank = Rank.QUEEN
        elif state.phase is Phase.QUESTION_8:
            # Q and 8 may alternate when the suit matches the last question.
            question = state.question
            if question is None:
                raise RuntimeError("Question phase without question state")
            question.last_q_suit = card.suit
            question.last_question_suit = card.suit
            question.last_question_rank = Rank.QUEEN
            state.phase = Phase.QUESTION_Q
        else:  # pragma: no cover - legal_moves prevents this
            raise RuntimeError(f"Q played in phase {state.phase}")
        return

    if card.rank is Rank.EIGHT:
        if state.phase is Phase.NORMAL:
            state.question = QuestionState(
                last_q_suit=None,
                last_question_suit=card.suit,
                last_question_rank=Rank.EIGHT,
            )
            state.phase = Phase.QUESTION_8
        elif state.phase is Phase.QUESTION_Q:
            question = state.question
            if question is None:
                raise RuntimeError("Question phase without question state")
            question.last_question_suit = card.suit
            question.last_question_rank = Rank.EIGHT
            state.phase = Phase.QUESTION_8
        elif state.phase is Phase.QUESTION_8:
            question = state.question
            if question is None:
                raise RuntimeError("Question phase without question state")
            question.last_question_suit = card.suit
        else:  # pragma: no cover - legal_moves prevents this
            raise RuntimeError(f"8 played in phase {state.phase}")
        return

    if card.rank is Rank.JACK:
        if state.phase not in (Phase.NORMAL, Phase.J_CHAIN):
            raise RuntimeError(f"J played in phase {state.phase}")
        state.turn_jumps += 1
        state.phase = Phase.J_CHAIN
        return

    if card.rank is Rank.KING:
        if state.phase not in (Phase.NORMAL, Phase.K_CHAIN):
            raise RuntimeError(f"K played in phase {state.phase}")
        state.turn_reversals += 1
        state.phase = Phase.K_CHAIN
        return

    if card.rank in PENALTY_VALUES:
        if state.phase not in (Phase.NORMAL, Phase.PENALTY):
            raise RuntimeError(f"Penalty card played in phase {state.phase}")
        state.penalty_total += PENALTY_VALUES[card.rank]
        state.turn_penalty_added = True
        state.phase = Phase.PENALTY
        return

    raise RuntimeError(f"Unhandled card rank: {card.rank}")  # pragma: no cover


def _apply_ace(state: GameState, move: PlayAce) -> None:
    card = move.card
    if not card.is_ace:
        raise ValueError("PlayAce requires an ace")
    if card not in state.current_hand:
        raise ValueError(f"Card {card.label} is not in the current hand")

    if move.declared_suit is None:
        # Rule 11: nullify the entire penalty.  The ace goes below the last
        # penalty card, which remains the effective top.
        if state.phase is not Phase.PENALTY or state.turn_penalty_added:
            raise ValueError("An ace may only nullify at the start of a penalty turn")
        _remove_from_hand(state, card)
        state.discard_pile.insert(1, card)
        state.penalty_total = 0
        state.turn_cards_played += 1
        _apply_end_turn(state)
        return

    # Rule 12: standalone wild suit-change.
    if (
        state.phase is not Phase.NORMAL
        or state.turn_cards_played != 0
        or state.penalty_total != 0
        or state.question is not None
    ):
        raise ValueError("An ace suit-change must be the first card of a normal turn")
    if move.declared_suit not in SUITS:
        raise ValueError("Invalid declared suit")

    _remove_from_hand(state, card)
    state.discard_pile.insert(0, card)
    state.active_suit = move.declared_suit
    state.active_rank = Rank.ACE
    state.active_color = move.declared_suit.color
    state.turn_cards_played += 1

    # The ace is standalone; the turn ends immediately.
    _apply_end_turn(state)


def _apply_pick(state: GameState, rng: random.Random) -> None:
    if state.phase is Phase.CARD_LESS:
        amount = state.penalty_total if state.penalty_total > 0 else 1
    elif state.phase is Phase.PENALTY:
        if state.turn_penalty_added:
            raise ValueError("A player who added a penalty card cannot pick it")
        amount = state.penalty_total
    elif state.phase is Phase.NORMAL:
        if state.turn_cards_played != 0:
            raise ValueError("A voluntary pick must be the first action of a turn")
        amount = 1
    elif state.phase in (Phase.QUESTION_Q, Phase.QUESTION_8):
        amount = 1
    else:
        raise ValueError(f"Cannot pick in phase {state.phase}")

    drew, success = _draw_cards(state, amount, rng)
    state.hands[state.current_player].extend(drew)

    if not success:
        # Rule 17: the pick pile and discard pile are exhausted.
        state.is_draw = True
        state.phase = Phase.GAME_OVER
        state.question = None
        return

    state.penalty_total = 0
    state.question = None
    _apply_end_turn(state)


def _draw_cards(
    state: GameState, amount: int, rng: random.Random
) -> tuple[list[Card], bool]:
    """Draw ``amount`` cards, reshuffling the discard pile as needed.

    Returns ``(drawn_cards, success)``.  On failure the caller still receives
    any cards drawn before exhaustion; the game then ends in a draw.
    """

    if amount < 0:
        raise ValueError("amount must be non-negative")

    drawn: list[Card] = []
    remaining = amount
    while remaining > 0:
        take = min(remaining, len(state.draw_pile))
        if take:
            drawn.extend(state.draw_pile.draw_available(take))
            remaining -= take
        if remaining == 0:
            break

        # Rule 17: keep the top discard card, shuffle the rest into the pick
        # pile.
        if len(state.discard_pile) <= 1:
            return drawn, False
        top = state.discard_pile[0]
        rest = state.discard_pile[1:]
        rng.shuffle(rest)
        state.draw_pile.cards = rest
        state.discard_pile = [top]

    return drawn, True


def _apply_end_turn(state: GameState) -> None:
    if state.turn_jumps > 0 and state.turn_reversals > 0:  # pragma: no cover
        raise RuntimeError("A turn cannot contain both a J and a K chain")

    player = state.current_player
    num_players = state.num_players

    if state.turn_reversals > 0:
        if state.turn_reversals % 2 == 1:
            state.direction *= -1
        next_player = (player + state.direction) % num_players
    elif state.turn_jumps > 0:
        # Each J skips one player.  Skipping every other player brings the
        # turn back to the J player (rule 15, decision N2).
        skip = min(state.turn_jumps, num_players - 1)
        next_player = (player + state.direction * (1 + skip)) % num_players
    else:
        next_player = (player + state.direction) % num_players

    state.current_player = next_player
    state.turn_cards_played = 0
    state.turn_penalty_added = False
    state.turn_jumps = 0
    state.turn_reversals = 0
    state.question = None

    if not state.hands[next_player]:
        state.phase = Phase.CARD_LESS
    elif state.penalty_total > 0:
        state.phase = Phase.PENALTY
    else:
        state.phase = Phase.NORMAL


def _win(state: GameState, player: int) -> None:
    state.winner = player
    state.phase = Phase.GAME_OVER
    state.question = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _move_sort_key(move: Move) -> tuple[int, int, int]:
    if isinstance(move, PlayCard):
        return (0, CARD_TO_INDEX[move.card], -1)
    if isinstance(move, PlayAce):
        suit_index = -1 if move.declared_suit is None else SUIT_INDEX[move.declared_suit]
        return (1, CARD_TO_INDEX[move.card], suit_index)
    if isinstance(move, EndTurn):
        return (2, 0, 0)
    if isinstance(move, Pick):
        return (3, 0, 0)
    raise TypeError(f"Unknown move type: {type(move)!r}")  # pragma: no cover


def describe_move(move: Move) -> str:
    """Human-readable description used by the CLI and logs."""

    if isinstance(move, PlayCard):
        return f"play {move.card.label}"
    if isinstance(move, PlayAce):
        if move.declared_suit is None:
            return f"nullify with {move.card.label}"
        return f"play {move.card.label} and change suit to {move.declared_suit.value}"
    if isinstance(move, EndTurn):
        return "end turn"
    if isinstance(move, Pick):
        return "pick"
    return repr(move)  # pragma: no cover


def is_legal(state: GameState, move: Move) -> bool:
    return move in legal_moves(state)
