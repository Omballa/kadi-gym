"""Tests for the Gymnasium wrapper.

These cover the environment contract in AGENTS.md: reset/step tuple shapes,
action masks, illegal-action errors, determinism, rewards, truncation and
multi-player support.
"""

from __future__ import annotations

import random

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from kadi.cards import Rank, Suit
from kadi.encoding import (
    ACTION_SPACE_SIZE,
    OBSERVATION_SIZE,
    OBSERVATION_SIZE_V1,
    action_mask,
    encode_observation,
    move_to_index,
)
from kadi.env import PokaEnv
from kadi.opponents import (
    HeuristicOpponent,
    PpoOpponent,
    RandomOpponent,
)
from kadi.rules import Pick, PlayCard, legal_moves, new_game
from kadi.state import Phase
from tests.helpers import c, make_state


class _LegalActionCheckWrapper(gym.ActionWrapper):
    """Map arbitrary sampled actions to legal ones, for Gymnasium's checker.

    The real ``PokaEnv`` raises on illegal actions (tested separately).  The
    generic Gymnasium checker samples from ``action_space`` without knowing
    about action masks, so this thin wrapper is used only around ``check_env``.
    """

    def __init__(self, env: PokaEnv) -> None:
        super().__init__(env)
        self.action_space = gym.spaces.Discrete(ACTION_SPACE_SIZE)

    def action(self, action):
        if not isinstance(action, (int, np.integer)):
            return action
        action = int(action)
        mask = self.env.action_masks()
        if 0 <= action < len(mask) and bool(mask[action]):
            return action
        legal = np.flatnonzero(mask)
        if len(legal) == 0:
            return action
        return int(legal[0])


def test_env_reset_and_step_contract() -> None:
    env = PokaEnv(num_players=2, opponent="random", max_steps=100, seed=0)
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBSERVATION_SIZE,)
    assert obs.dtype == np.float32
    assert isinstance(info, dict)
    assert env.state is not None
    assert env.state.current_player == env.agent_player
    mask = env.action_masks()
    assert mask.shape == (ACTION_SPACE_SIZE,)
    assert mask.dtype == np.bool_
    assert mask.any()

    done = False
    steps = 0
    while not done and steps < 200:
        legal = np.flatnonzero(env.action_masks())
        assert len(legal) > 0
        obs, reward, terminated, truncated, info = env.step(int(legal[0]))
        assert obs.shape == (OBSERVATION_SIZE,)
        assert obs.dtype == np.float32
        assert reward in (-1.0, 0.0, 1.0)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)
        done = terminated or truncated
        steps += 1
    assert done


def test_env_action_masks_match_rules_engine() -> None:
    env = PokaEnv(num_players=3, opponent="heuristic", max_steps=200, seed=1)
    env.reset(seed=1)
    for _ in range(20):
        if env.state is None or env.state.is_over:
            break
        expected = action_mask(env.state)
        actual = env.action_masks()
        assert np.array_equal(actual, expected)
        assert actual.sum() > 0
        legal = np.flatnonzero(actual)
        _, _, terminated, truncated, _ = env.step(int(legal[0]))
        if terminated or truncated:
            break


def test_env_illegal_action_raises() -> None:
    env = PokaEnv(num_players=2, opponent="random", max_steps=200, seed=2)
    env.reset(seed=2)
    mask = env.action_masks()
    illegal = int(np.flatnonzero(~mask)[0])
    with pytest.raises(ValueError):
        env.step(illegal)


def test_env_same_seed_and_actions_are_deterministic() -> None:
    env_a = PokaEnv(num_players=3, opponent="random", max_steps=200, seed=7)
    env_b = PokaEnv(num_players=3, opponent="random", max_steps=200, seed=7)
    obs_a, info_a = env_a.reset(seed=7)
    obs_b, info_b = env_b.reset(seed=7)
    assert np.array_equal(obs_a, obs_b)
    assert info_a["num_players"] == info_b["num_players"]

    for _ in range(30):
        if env_a.state is None or env_a.state.is_over:
            break
        legal_a = np.flatnonzero(env_a.action_masks())
        legal_b = np.flatnonzero(env_b.action_masks())
        assert np.array_equal(legal_a, legal_b)
        action = int(legal_a[0])
        obs_a, reward_a, term_a, trunc_a, info_a = env_a.step(action)
        obs_b, reward_b, term_b, trunc_b, info_b = env_b.step(action)
        assert np.array_equal(obs_a, obs_b)
        assert reward_a == reward_b
        assert term_a == term_b
        assert trunc_a == trunc_b
        if term_a or trunc_a:
            break


def test_env_agent_win_reward() -> None:
    env = PokaEnv(num_players=2, opponent="random", max_steps=100, seed=3)
    env.reset(seed=3)
    env.state = make_state(
        [[c(Rank.SEVEN, Suit.SPADES)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
        draw=[c(Rank.FIVE, Suit.FLOWERS)],
    )
    action = move_to_index(PlayCard(c(Rank.SEVEN, Suit.SPADES)))
    _, reward, terminated, truncated, info = env.step(action)
    assert reward == 1.0
    assert terminated
    assert not truncated
    assert info["winner"] == 0


def test_env_opponent_win_reward() -> None:
    env = PokaEnv(num_players=2, opponent="heuristic", max_steps=100, seed=4)
    env.reset(seed=4)
    env.state = make_state(
        [[c(Rank.FOUR, Suit.FLOWERS)], [c(Rank.SEVEN, Suit.SPADES)]],
        c(Rank.SEVEN, Suit.HEARTS),
        draw=[c(Rank.FIVE, Suit.FLOWERS)],
    )
    _, reward, terminated, truncated, info = env.step(move_to_index(Pick()))
    assert reward == -1.0
    assert terminated
    assert not truncated
    assert info["winner"] == 1


def test_env_truncates_at_step_limit() -> None:
    env = PokaEnv(num_players=2, opponent="random", max_steps=1, seed=5)
    env.reset(seed=5)
    env.state = make_state(
        [[c(Rank.FOUR, Suit.FLOWERS), c(Rank.FIVE, Suit.FLOWERS)], [c(Rank.SIX, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
        draw=[c(Rank.EIGHT, Suit.FLOWERS)],
    )
    env.state.move_count = 0
    _, reward, terminated, truncated, _ = env.step(move_to_index(Pick()))
    assert not terminated
    assert truncated
    assert reward == 0.0


@pytest.mark.parametrize("players", [2, 3, 4])
def test_env_supports_two_to_four_players(players: int) -> None:
    env = PokaEnv(num_players=players, opponent="mixed", max_steps=100, seed=players)
    obs, info = env.reset(seed=players)
    assert obs.shape == (OBSERVATION_SIZE,)
    assert info["num_players"] == players
    assert len(info["opponent_hand_sizes"]) == players - 1
    assert env.state is not None
    assert env.state.current_player == 0


def test_env_render_ansi() -> None:
    env = PokaEnv(num_players=2, opponent="random", max_steps=100, render_mode="ansi", seed=6)
    env.reset(seed=6)
    text = env.render()
    assert isinstance(text, str)
    assert "turn" in text


def test_env_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError):
        PokaEnv(num_players=1)
    with pytest.raises(ValueError):
        PokaEnv(num_players=5)
    with pytest.raises(ValueError):
        PokaEnv(opponent="not-a-bot")
    with pytest.raises(ValueError):
        PokaEnv(max_steps=0)
    with pytest.raises(ValueError):
        PokaEnv(render_mode="not-a-mode")


def test_env_passes_gymnasium_checker_with_masked_actions() -> None:
    env = PokaEnv(num_players=2, opponent="random", max_steps=100, seed=8)
    check_env(_LegalActionCheckWrapper(env), skip_render_check=True)


def test_env_observation_versions() -> None:
    env_v2 = PokaEnv(num_players=2, opponent="random", max_steps=100, seed=9)
    obs_v2, _ = env_v2.reset(seed=9)
    assert obs_v2.shape == (OBSERVATION_SIZE,)
    assert obs_v2.shape == (283,)

    env_v1 = PokaEnv(
        num_players=2, opponent="random", max_steps=100, seed=9, obs_version=1
    )
    obs_v1, _ = env_v1.reset(seed=9)
    assert obs_v1.shape == (OBSERVATION_SIZE_V1,)
    with pytest.raises(ValueError):
        PokaEnv(obs_version=3)


def test_env_opponent_pool_is_seeded_and_deterministic() -> None:
    pool = [
        RandomOpponent(),
        HeuristicOpponent(),
        lambda: RandomOpponent(),
    ]
    env_a = PokaEnv(num_players=4, opponent=pool, max_steps=80, seed=11)
    env_b = PokaEnv(num_players=4, opponent=pool, max_steps=80, seed=11)
    obs_a, info_a = env_a.reset(seed=11)
    obs_b, info_b = env_b.reset(seed=11)
    assert info_a["opponent_names"] == info_b["opponent_names"]
    assert info_a["opponent_names"][0] == "agent"
    assert len(info_a["opponent_names"]) == 4
    assert np.array_equal(obs_a, obs_b)

    for _ in range(10):
        if env_a.state is None or env_a.state.is_over:
            break
        legal_a = np.flatnonzero(env_a.action_masks())
        legal_b = np.flatnonzero(env_b.action_masks())
        assert np.array_equal(legal_a, legal_b)
        action = int(legal_a[0])
        obs_a, _, term_a, trunc_a, info_a = env_a.step(action)
        obs_b, _, term_b, trunc_b, info_b = env_b.step(action)
        assert np.array_equal(obs_a, obs_b)
        assert (term_a, trunc_a, info_a["opponent_names"]) == (
            term_b,
            trunc_b,
            info_b["opponent_names"],
        )
        if term_a or trunc_a:
            break

    env_a.set_opponent_pool("heuristic")
    _, info_new = env_a.reset(seed=12)
    assert info_new["opponent_names"][1:] == ["heuristic"] * 3


def test_env_rejects_missing_model_opponent_and_empty_pool() -> None:
    with pytest.raises(ValueError):
        PokaEnv(opponent="missing_model.zip")
    with pytest.raises(ValueError):
        PokaEnv(opponent=[])
    with pytest.raises(ValueError):
        PokaEnv(opponent=[object()])  # type: ignore[list-item]


def test_ppo_opponent_infers_legacy_observation_version() -> None:
    class _FakeModel:
        def __init__(self) -> None:
            from gymnasium import spaces

            self.observation_space = spaces.Box(
                low=0.0, high=1.0, shape=(OBSERVATION_SIZE_V1,), dtype=np.float32
            )
            self.calls: list[tuple[np.ndarray, np.ndarray, bool]] = []

        def predict(self, obs, action_masks=None, deterministic=False):
            assert action_masks is not None
            self.calls.append(
                (np.asarray(obs).copy(), np.asarray(action_masks).copy(), deterministic)
            )
            legal = np.flatnonzero(action_masks)
            return np.array([int(legal[0])]), None

    state = new_game(2, random.Random(3))
    model = _FakeModel()
    opponent = PpoOpponent(model)  # type: ignore[arg-type]
    assert opponent.obs_version == 1
    move = opponent.choose_move(state, random.Random(0))
    assert move in legal_moves(state)
    obs, mask, deterministic = model.calls[0]
    assert obs.shape == (OBSERVATION_SIZE_V1,)
    assert deterministic is True
    assert mask.shape == (ACTION_SPACE_SIZE,)
    np.testing.assert_array_equal(obs, encode_observation(state, state.current_player, version=1))
