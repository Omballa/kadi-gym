"""Gymnasium wrapper for Poka.

The agent is always player 0.  Opponents play inside ``step()`` (and during
``reset()`` if an opponent starts) until it is the agent's turn or the game
ends.  Illegal actions raise ``ValueError``; they are never silently replaced.
"""

from __future__ import annotations

import random
from typing import Any

import gymnasium as gym
import numpy as np

from .encoding import (
    ACTION_SPACE_SIZE,
    OBSERVATION_SIZE,
    action_mask,
    encode_observation,
    index_to_move,
)
from .opponents import HeuristicOpponent, Opponent, RandomOpponent
from .rules import apply_move, new_game
from .state import GameState

_VALID_OPPONENTS = ("random", "heuristic", "mixed")


class PokaEnv(gym.Env[np.ndarray, int]):
    """A MaskablePPO-compatible Poka environment.

    Parameters
    ----------
    num_players:
        Number of players, 2 to 4.  Player 0 is the learning agent.
    opponent:
        ``"random"``, ``"heuristic"``, or ``"mixed"``.  Mixed assigns each
        opponent seat a heuristic policy with probability 0.75.
    max_steps:
        Maximum number of applied moves (agent plus opponents) before the
        episode is truncated.
    render_mode:
        ``None``, ``"human"`` or ``"ansi"``.
    seed:
        Initial seed for the environment's ``random.Random``.  A seed passed
        to ``reset()`` reseeds it deterministically.
    """

    metadata = {"render_modes": ["human", "ansi"], "render_fps": 4}

    def __init__(
        self,
        num_players: int = 2,
        opponent: str = "random",
        max_steps: int = 1000,
        render_mode: str | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()

        if not 2 <= num_players <= 4:
            raise ValueError("num_players must be between 2 and 4")
        if opponent not in _VALID_OPPONENTS:
            raise ValueError(f"opponent must be one of {_VALID_OPPONENTS}")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode: {render_mode!r}")

        self.num_players = num_players
        self.opponent_name = opponent
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.agent_player = 0

        self.action_space = gym.spaces.Discrete(ACTION_SPACE_SIZE)
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(OBSERVATION_SIZE,),
            dtype=np.float32,
        )

        self._rng = random.Random(seed) if seed is not None else random.Random()
        self._opponents: list[Opponent | None] = []
        self.state: GameState | None = None
        self._last_info: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = random.Random(seed)

        # If an opponent would win or draw before the agent's first turn,
        # restart with the same seeded RNG.  This keeps reset() always
        # returning a live agent turn.
        for _ in range(100):
            self.state = new_game(self.num_players, self._rng)
            self._opponents = self._make_opponents()
            self._advance_until_agent_or_done(enforce_limit=False)
            if not self.state.is_over:
                break
        else:  # pragma: no cover - extremely unlikely
            raise RuntimeError(
                "Could not start an episode with a live agent turn after 100 attempts"
            )

        obs = encode_observation(self.state, self.agent_player)
        self._last_info = self._info()
        return obs, self._last_info

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.state is None:
            raise RuntimeError("reset() must be called before step()")
        if self.state.is_over:
            raise RuntimeError("The episode is over; call reset()")

        if not isinstance(action, (int, np.integer)):
            raise TypeError("action must be an integer")
        action = int(action)
        mask = action_mask(self.state)
        if not 0 <= action < ACTION_SPACE_SIZE or not bool(mask[action]):
            raise ValueError(
                f"Illegal action {action}; legal actions are "
                f"{np.flatnonzero(mask).tolist()}"
            )

        move = index_to_move(action)
        apply_move(self.state, move, self._rng, validate=False)

        if not self.state.is_over and self.state.move_count < self.max_steps:
            self._advance_until_agent_or_done(enforce_limit=True)

        terminated = self.state.is_over
        truncated = (not terminated) and self.state.move_count >= self.max_steps
        reward = self._reward()
        obs = encode_observation(self.state, self.agent_player)
        self._last_info = self._info()
        return obs, reward, terminated, truncated, self._last_info

    def action_masks(self) -> np.ndarray:
        """Return the boolean legal-action mask for the current state."""

        if self.state is None:
            raise RuntimeError("reset() must be called before action_masks()")
        return action_mask(self.state)

    def render(self) -> str | None:
        if self.state is None:
            raise RuntimeError("reset() must be called before render()")
        text = self.state.describe(show_hands=False)
        if self.render_mode == "ansi":
            return text
        if self.render_mode == "human":
            print(text)
            return None
        return None

    def close(self) -> None:
        return None

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _make_opponents(self) -> list[Opponent | None]:
        opponents: list[Opponent | None] = [None]
        for _seat in range(1, self.num_players):
            if self.opponent_name == "random":
                opponents.append(RandomOpponent())
            elif self.opponent_name == "heuristic":
                opponents.append(HeuristicOpponent())
            else:
                if self._rng.random() < 0.75:
                    opponents.append(HeuristicOpponent())
                else:
                    opponents.append(RandomOpponent())
        return opponents

    def _advance_until_agent_or_done(self, *, enforce_limit: bool) -> None:
        assert self.state is not None
        while (
            not self.state.is_over
            and self.state.current_player != self.agent_player
        ):
            if enforce_limit and self.state.move_count >= self.max_steps:
                break
            opponent = self._opponents[self.state.current_player]
            if opponent is None:  # pragma: no cover - defensive
                raise RuntimeError("Missing opponent policy")
            move = opponent.choose_move(self.state, self._rng)
            apply_move(self.state, move, self._rng, validate=False)

    def _reward(self) -> float:
        assert self.state is not None
        if self.state.winner == self.agent_player:
            return 1.0
        if self.state.winner is not None:
            return -1.0
        return 0.0

    def _info(self) -> dict[str, Any]:
        assert self.state is not None
        return {
            "winner": self.state.winner,
            "is_draw": self.state.is_draw,
            "move_count": self.state.move_count,
            "current_player": self.state.current_player,
            "num_players": self.state.num_players,
            "phase": self.state.phase.value,
            "penalty_total": self.state.penalty_total,
            "top_card": self.state.top_card.label,
            "agent_hand_size": len(self.state.hands[self.agent_player]),
            "opponent_hand_sizes": [
                len(hand)
                for index, hand in enumerate(self.state.hands)
                if index != self.agent_player
            ],
        }
