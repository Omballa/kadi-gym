"""Observation and action encoding for the Poka Gymnasium environment.

The action space is a fixed ``Discrete(72)``:

====================================  =====
Range                                 Meaning
====================================  =====
0 .. 49                               play a non-ace card (50 cards)
50 .. 53                              play an ace to nullify a penalty
54 .. 69                              play an ace and declare a suit
70                                    end turn
71                                    pick
====================================  =====

The observation is a flat float32 vector.  It never contains opponents' card
identities, hidden card locations, or the order of the draw pile.

Two observation schemas are supported:

``v1`` (183 features)
    The original compact encoding.  Retained so existing ``models/*.zip``
    archives trained under ``v1`` remain evaluable and playable.

``v2`` (283 features, default)
    Everything in ``v1`` plus public discard contents, unseen-card counts
    (full deck minus the agent's hand and public discard), hand composition,
    active-target match counts and legal-action counts.  These are derived
    from public information and the agent's own hand only.
"""

from __future__ import annotations

import numpy as np

from .cards import (
    ACE_CARDS,
    ACE_INDEX,
    ALL_CARDS,
    CARD_TO_INDEX,
    NON_ACE_CARDS,
    NON_ACE_INDEX,
    RANKS,
    SUITS,
    SUIT_INDEX,
    Color,
    Rank,
    Suit,
)
from .rules import EndTurn, Move, Pick, PlayAce, PlayCard, describe_move, legal_moves
from .state import GameState, PHASES, Phase

# ---------------------------------------------------------------------------
# Action encoding
# ---------------------------------------------------------------------------

NUM_NON_ACE = len(NON_ACE_CARDS)  # 50
NUM_ACE = len(ACE_CARDS)  # 4
ACE_NULLIFY_START = NUM_NON_ACE  # 50
ACE_SUIT_START = ACE_NULLIFY_START + NUM_ACE  # 54
END_TURN_INDEX = ACE_SUIT_START + NUM_ACE * len(SUITS)  # 70
PICK_INDEX = END_TURN_INDEX + 1  # 71
ACTION_SPACE_SIZE = PICK_INDEX + 1  # 72

assert ACTION_SPACE_SIZE == 72


def move_to_index(move: Move) -> int:
    """Map a :class:`kadi.rules.Move` to its fixed action index."""

    if isinstance(move, PlayCard):
        if move.card.is_ace:
            raise ValueError("Aces must be encoded with PlayAce")
        return NON_ACE_INDEX[move.card]
    if isinstance(move, PlayAce):
        if not move.card.is_ace:
            raise ValueError("PlayAce requires an ace")
        if move.declared_suit is None:
            return ACE_NULLIFY_START + ACE_INDEX[move.card]
        return (
            ACE_SUIT_START
            + ACE_INDEX[move.card] * len(SUITS)
            + SUIT_INDEX[move.declared_suit]
        )
    if isinstance(move, EndTurn):
        return END_TURN_INDEX
    if isinstance(move, Pick):
        return PICK_INDEX
    raise TypeError(f"Unknown move type: {type(move)!r}")


def index_to_move(index: int) -> Move:
    """Map a fixed action index back to a move object."""

    if not isinstance(index, (int, np.integer)):
        raise TypeError("action index must be an integer")
    index = int(index)
    if not 0 <= index < ACTION_SPACE_SIZE:
        raise ValueError(f"action index out of range: {index}")

    if index < NUM_NON_ACE:
        return PlayCard(NON_ACE_CARDS[index])
    if index < ACE_SUIT_START:
        return PlayAce(ACE_CARDS[index - ACE_NULLIFY_START], None)
    if index < END_TURN_INDEX:
        offset = index - ACE_SUIT_START
        ace_index, suit_index = divmod(offset, len(SUITS))
        return PlayAce(ACE_CARDS[ace_index], SUITS[suit_index])
    if index == END_TURN_INDEX:
        return EndTurn()
    return Pick()


def action_label(index: int) -> str:
    return describe_move(index_to_move(index))


ACTION_LABELS: tuple[str, ...] = tuple(
    action_label(index) for index in range(ACTION_SPACE_SIZE)
)


def action_mask(state: GameState) -> np.ndarray:
    """Boolean mask of legal action indices, as MaskablePPO expects."""

    mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.bool_)
    for move in legal_moves(state):
        mask[move_to_index(move)] = True
    return mask


def legal_action_indices(state: GameState) -> list[int]:
    return np.flatnonzero(action_mask(state)).tolist()


# ---------------------------------------------------------------------------
# Observation encoding
# ---------------------------------------------------------------------------

MAX_PLAYERS = 4
NUM_CARDS = 54
NUM_SUITS = len(SUITS)  # 4
NUM_COLORS = 2
RANK_ENCODING: tuple[Rank, ...] = RANKS + (Rank.JOKER,)
NUM_RANKS = len(RANK_ENCODING)  # 14
NUM_PHASES = len(PHASES)
NUM_PLAYER_COUNTS = 3  # 2, 3, 4
NUM_WIN_FLAGS = 3

_SUIT_INDEX_BY_VALUE: dict[Suit, int] = {suit: i for i, suit in enumerate(SUITS)}
_RANK_INDEX_BY_VALUE: dict[Rank, int] = {
    rank: i for i, rank in enumerate(RANK_ENCODING)
}
_COLOR_INDEX: dict[Color, int] = {Color.RED: 0, Color.BLACK: 1}
_PHASE_INDEX: dict[Phase, int] = {phase: i for i, phase in enumerate(PHASES)}

# Offsets in the flat observation vector (shared prefix for v1 and v2).
_HAND_OFF = 0
_HAND_COUNTS_OFF = _HAND_OFF + NUM_CARDS
_CURRENT_PLAYER_OFF = _HAND_COUNTS_OFF + MAX_PLAYERS
_DIRECTION_OFF = _CURRENT_PLAYER_OFF + MAX_PLAYERS
_TOP_CARD_OFF = _DIRECTION_OFF + 1
_ACTIVE_SUIT_OFF = _TOP_CARD_OFF + NUM_CARDS
_ACTIVE_RANK_OFF = _ACTIVE_SUIT_OFF + (NUM_SUITS + 1)
_ACTIVE_COLOR_OFF = _ACTIVE_RANK_OFF + (NUM_RANKS + 1)
_PENALTY_TOTAL_OFF = _ACTIVE_COLOR_OFF + (NUM_COLORS + 1)
_PENALTY_ACTIVE_OFF = _PENALTY_TOTAL_OFF + 1
_PHASE_OFF = _PENALTY_ACTIVE_OFF + 1
_QUESTION_SUIT_OFF = _PHASE_OFF + NUM_PHASES
_ANSWER_RANK_OFF = _QUESTION_SUIT_OFF + (NUM_SUITS + 1)
_TURN_CARDS_OFF = _ANSWER_RANK_OFF + (NUM_RANKS + 1)
_TURN_PENALTY_ADDED_OFF = _TURN_CARDS_OFF + 1
_TURN_JUMPS_OFF = _TURN_PENALTY_ADDED_OFF + 1
_TURN_REVERSALS_OFF = _TURN_JUMPS_OFF + 1
_DRAW_COUNT_OFF = _TURN_REVERSALS_OFF + 1
_DISCARD_COUNT_OFF = _DRAW_COUNT_OFF + 1
_PLAYER_COUNT_OFF = _DISCARD_COUNT_OFF + 1
# The last shared-prefix offset is the where v1 places its win flags.
_WIN_FLAGS_OFF = _PLAYER_COUNT_OFF + NUM_PLAYER_COUNTS  # 180

# v1 layout.
OBSERVATION_SIZE_V1 = _WIN_FLAGS_OFF + NUM_WIN_FLAGS  # 183

# v2 additions (after the shared 180-feature prefix).
_DISCARD_CONTENTS_OFF = _WIN_FLAGS_OFF
_UNSEEN_RANK_OFF = _DISCARD_CONTENTS_OFF + NUM_CARDS
_UNSEEN_SUIT_OFF = _UNSEEN_RANK_OFF + NUM_RANKS
_HAND_SUIT_OFF = _UNSEEN_SUIT_OFF + NUM_SUITS
_HAND_RANK_OFF = _HAND_SUIT_OFF + NUM_SUITS
_MATCH_SUIT_OFF = _HAND_RANK_OFF + NUM_RANKS
_MATCH_RANK_OFF = _MATCH_SUIT_OFF + 1
_MATCH_COLOR_OFF = _MATCH_RANK_OFF + 1
_PENALTY_CARDS_OFF = _MATCH_COLOR_OFF + 1
_ACES_OFF = _PENALTY_CARDS_OFF + 1
_NORMALS_OFF = _ACES_OFF + 1
_QUESTIONS_OFF = _NORMALS_OFF + 1
_JACK_KINGS_OFF = _QUESTIONS_OFF + 1
_LEGAL_ACTIONS_OFF = _JACK_KINGS_OFF + 1
_PICK_LEGAL_OFF = _LEGAL_ACTIONS_OFF + 1
_WIN_FLAGS_OFF_V2 = _PICK_LEGAL_OFF + 1

OBSERVATION_SIZE_V2 = _WIN_FLAGS_OFF_V2 + NUM_WIN_FLAGS  # 283

OBSERVATION_VERSION = 2
OBSERVATION_VERSIONS = (1, 2)
OBSERVATION_SIZE = OBSERVATION_SIZE_V2
OBSERVATION_SIZE_BY_VERSION: dict[int, int] = {
    1: OBSERVATION_SIZE_V1,
    2: OBSERVATION_SIZE_V2,
}

assert OBSERVATION_SIZE_V1 == 183
assert OBSERVATION_SIZE_V2 == 283


def observation_size(version: int = OBSERVATION_VERSION) -> int:
    """Return the flat observation size for an encoding version."""

    if version not in OBSERVATION_SIZE_BY_VERSION:
        raise ValueError(f"Unknown observation encoding version: {version}")
    return OBSERVATION_SIZE_BY_VERSION[version]


def observation_version_for_size(size: int) -> int:
    """Map an observation vector length back to its schema version."""

    for version, expected in OBSERVATION_SIZE_BY_VERSION.items():
        if int(size) == expected:
            return version
    raise ValueError(
        f"Unknown observation size {size}; supported sizes are "
        f"{OBSERVATION_SIZE_BY_VERSION}"
    )


def _encode_shared_prefix(
    obs: np.ndarray, state: GameState, agent: int
) -> None:
    """Encode the 180 features shared by v1 and v2."""

    # Agent hand.
    for card in state.hands[agent]:
        obs[_HAND_OFF + CARD_TO_INDEX[card]] = 1.0

    # Hand counts for every seat (opponents only reveal counts).
    for player in range(MAX_PLAYERS):
        if player < state.num_players:
            obs[_HAND_COUNTS_OFF + player] = len(state.hands[player]) / NUM_CARDS

    # Whose turn it is (absolute index; the env only returns during the
    # agent's turn, but the field keeps the observation complete).
    obs[_CURRENT_PLAYER_OFF + state.current_player] = 1.0

    # Direction: +1 clockwise, -1 counterclockwise.
    obs[_DIRECTION_OFF] = 1.0 if state.direction == 1 else 0.0

    # Physical top card.
    obs[_TOP_CARD_OFF + CARD_TO_INDEX[state.top_card]] = 1.0

    # Effective matching state (may differ from the physical top after an ace
    # suit-change).
    obs[_ACTIVE_SUIT_OFF + (
        _SUIT_INDEX_BY_VALUE[state.active_suit]
        if state.active_suit is not None
        else NUM_SUITS
    )] = 1.0
    obs[_ACTIVE_RANK_OFF + (
        _RANK_INDEX_BY_VALUE[state.active_rank]
        if state.active_rank is not None
        else NUM_RANKS
    )] = 1.0
    obs[_ACTIVE_COLOR_OFF + (
        _COLOR_INDEX[state.active_color]
        if state.active_color is not None
        else NUM_COLORS
    )] = 1.0

    obs[_PENALTY_TOTAL_OFF] = min(state.penalty_total, NUM_CARDS) / NUM_CARDS
    obs[_PENALTY_ACTIVE_OFF] = 1.0 if state.penalty_total > 0 else 0.0
    obs[_PHASE_OFF + _PHASE_INDEX[state.phase]] = 1.0

    if state.question is not None:
        obs[_QUESTION_SUIT_OFF + _SUIT_INDEX_BY_VALUE[
            state.question.last_question_suit
        ]] = 1.0
        if state.question.answer_rank is not None:
            obs[_ANSWER_RANK_OFF + _RANK_INDEX_BY_VALUE[
                state.question.answer_rank
            ]] = 1.0
        else:
            obs[_ANSWER_RANK_OFF + NUM_RANKS] = 1.0
    else:
        obs[_QUESTION_SUIT_OFF + NUM_SUITS] = 1.0
        obs[_ANSWER_RANK_OFF + NUM_RANKS] = 1.0

    obs[_TURN_CARDS_OFF] = min(state.turn_cards_played, NUM_CARDS) / NUM_CARDS
    obs[_TURN_PENALTY_ADDED_OFF] = 1.0 if state.turn_penalty_added else 0.0
    obs[_TURN_JUMPS_OFF] = min(state.turn_jumps, 4) / 4.0
    obs[_TURN_REVERSALS_OFF] = min(state.turn_reversals, 4) / 4.0

    obs[_DRAW_COUNT_OFF] = len(state.draw_pile) / NUM_CARDS
    obs[_DISCARD_COUNT_OFF] = len(state.discard_pile) / NUM_CARDS

    obs[_PLAYER_COUNT_OFF + (state.num_players - 2)] = 1.0


def _encode_win_flags(
    obs: np.ndarray, state: GameState, agent: int, offset: int
) -> None:
    if state.winner is not None:
        if state.winner == agent:
            obs[offset] = 1.0
        else:
            obs[offset + 1] = 1.0
    elif state.is_draw:
        obs[offset + 2] = 1.0


def _encode_v2_extensions(
    obs: np.ndarray, state: GameState, agent: int
) -> None:
    """Encode public-information and derived features added in v2."""

    # Public discard pile contents (includes the physical top card).  The
    # actual cards in the discard are visible to every player.
    for card in state.discard_pile:
        obs[_DISCARD_CONTENTS_OFF + CARD_TO_INDEX[card]] = 1.0

    hand = state.hands[agent]
    known = set(hand) | set(state.discard_pile)

    # Unseen card counts by rank and suit.  This is the full deck minus the
    # agent's own hand and public discard; it depends only on public/known
    # information, never on how the remaining cards are split between
    # opponents' hands and the draw pile.
    unseen_rank = [0] * NUM_RANKS
    unseen_suit = [0] * NUM_SUITS
    for card in ALL_CARDS:
        if card in known:
            continue
        unseen_rank[_RANK_INDEX_BY_VALUE[card.rank]] += 1
        if card.suit is not None:
            unseen_suit[_SUIT_INDEX_BY_VALUE[card.suit]] += 1

    for index, count in enumerate(unseen_rank):
        # 4 copies of each ordinary rank, 2 jokers.
        capacity = 2.0 if RANK_ENCODING[index] is Rank.JOKER else 4.0
        obs[_UNSEEN_RANK_OFF + index] = min(count / capacity, 1.0)
    for index, count in enumerate(unseen_suit):
        obs[_UNSEEN_SUIT_OFF + index] = min(count / 13.0, 1.0)

    # Own-hand composition by suit and rank.
    hand_suit = [0] * NUM_SUITS
    hand_rank = [0] * NUM_RANKS
    for card in hand:
        hand_rank[_RANK_INDEX_BY_VALUE[card.rank]] += 1
        if card.suit is not None:
            hand_suit[_SUIT_INDEX_BY_VALUE[card.suit]] += 1
    for index, count in enumerate(hand_suit):
        obs[_HAND_SUIT_OFF + index] = min(count / 13.0, 1.0)
    for index, count in enumerate(hand_rank):
        capacity = 2.0 if RANK_ENCODING[index] is Rank.JOKER else 4.0
        obs[_HAND_RANK_OFF + index] = min(count / capacity, 1.0)

    # Match counts against the active target.
    match_suit = (
        sum(1 for card in hand if card.suit == state.active_suit)
        if state.active_suit is not None
        else 0
    )
    match_rank = (
        sum(1 for card in hand if card.rank == state.active_rank)
        if state.active_rank is not None
        else 0
    )
    match_color = (
        sum(1 for card in hand if card.color == state.active_color)
        if state.active_color is not None
        else 0
    )
    obs[_MATCH_SUIT_OFF] = min(match_suit / 13.0, 1.0)
    obs[_MATCH_RANK_OFF] = min(
        match_rank / (2.0 if state.active_rank is Rank.JOKER else 4.0), 1.0
    )
    obs[_MATCH_COLOR_OFF] = min(match_color / 27.0, 1.0)

    # Hand composition summaries with natural maximum-normalisation.
    obs[_PENALTY_CARDS_OFF] = min(
        sum(1 for card in hand if card.is_penalty) / 10.0, 1.0
    )
    obs[_ACES_OFF] = min(sum(1 for card in hand if card.is_ace) / 4.0, 1.0)
    obs[_NORMALS_OFF] = min(
        sum(1 for card in hand if card.is_normal) / 24.0, 1.0
    )
    obs[_QUESTIONS_OFF] = min(
        sum(1 for card in hand if card.is_question) / 8.0, 1.0
    )
    obs[_JACK_KINGS_OFF] = min(
        sum(
            1
            for card in hand
            if card.rank in (Rank.JACK, Rank.KING)
        )
        / 8.0,
        1.0,
    )

    moves = legal_moves(state)
    obs[_LEGAL_ACTIONS_OFF] = min(len(moves) / ACTION_SPACE_SIZE, 1.0)
    obs[_PICK_LEGAL_OFF] = 1.0 if any(isinstance(move, Pick) for move in moves) else 0.0


def encode_observation_v1(state: GameState, agent: int = 0) -> np.ndarray:
    """Encode the original 183-feature observation (schema v1)."""

    if not 0 <= agent < state.num_players:
        raise ValueError("agent must be a valid player index")
    obs = np.zeros(OBSERVATION_SIZE_V1, dtype=np.float32)
    _encode_shared_prefix(obs, state, agent)
    _encode_win_flags(obs, state, agent, _WIN_FLAGS_OFF)
    return obs


def encode_observation(
    state: GameState,
    agent: int = 0,
    *,
    version: int = OBSERVATION_VERSION,
) -> np.ndarray:
    """Encode public information and the agent's own hand.

    The agent's hand is a multi-hot vector.  Opponents contribute only hand
    counts.  The draw pile contributes only its size, never its order.  In v2
    the public discard contents and unseen-card aggregates are also included;
    neither reveals hidden card locations.
    """

    if version == 1:
        return encode_observation_v1(state, agent)
    if version != 2:
        raise ValueError(f"Unknown observation encoding version: {version}")

    if not 0 <= agent < state.num_players:
        raise ValueError("agent must be a valid player index")

    obs = np.zeros(OBSERVATION_SIZE_V2, dtype=np.float32)
    _encode_shared_prefix(obs, state, agent)
    _encode_v2_extensions(obs, state, agent)
    _encode_win_flags(obs, state, agent, _WIN_FLAGS_OFF_V2)
    return obs


def encode_observation_batch(
    states: list[GameState],
    agent: int = 0,
    *,
    version: int = OBSERVATION_VERSION,
) -> np.ndarray:
    """Stack observations (small convenience for training code)."""

    return np.stack(
        [encode_observation(state, agent, version=version) for state in states]
    )
