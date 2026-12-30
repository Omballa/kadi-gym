"""Gymnasium wrapper for Poka.

The agent is always player 0.  Opponents play inside ``step()`` (and during
``reset()`` if an opponent starts) until it is the agent's turn or the game
ends.  Illegal actions raise ``ValueError``; they are never silently replaced.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable, Sequence

import gymnasium as gym
import numpy as np

from .encoding import (
    ACTION_SPACE_SIZE,
    OBSERVATION_VERSION,
    action_mask,
    encode_observation,
    index_to_move,
    observation_size,
)
from .opponents import (
    HeuristicOpponent,
    Opponent,
    PpoOpponent,
    RandomOpponent,
)
from .rules import apply_move, new_game
from .state import GameState

_VALID_OPPONENTS = ("random", "heuristic", "mixed")
OpponentSpec = str | Path | Opponent | Callable[[], Opponent]


class PokaEnv(gym.Env[np.ndarray, int]):
    """A MaskablePPO-compatible Poka environment.

    Parameters
    ----------
    num_players:
        Number of players, 2 to 4.  Player 0 is the learning agent.
    opponent:
        ``"random"``, ``"heuristic"``, ``"mixed"``, a path to a saved
        MaskablePPO ``.zip`` model, an :class:`Opponent` instance, a zero-arg
        factory returning an :class:`Opponent`, or a sequence (pool) of any of
        those specs.  For a sequence, each opponent seat independently draws a
        spec from the pool at ``reset()`` using the environment's seeded RNG.
        ``"mixed"`` assigns each opponent seat a heuristic policy with
        probability 0.75 and random with probability 0.25.
    max_steps:
        Maximum number of applied moves (agent plus opponents) before the
        episode is truncated.
    render_mode:
        ``None``, ``"human"`` or ``"ansi"``.
    seed:
        Initial seed for the environment's ``random.Random``.  A seed passed
        to ``reset()`` reseeds it deterministically.
    obs_version:
        Observation encoding schema version (1 or 2).  Defaults to the latest
        schema; use ``1`` for models trained with the original 183-feature
        encoder.
    """

    metadata = {"render_modes": ["human", "ansi"], "render_fps": 4}

    def __init__(
        self,
        num_players: int = 2,
        opponent: OpponentSpec | Sequence[OpponentSpec] = "random",
        max_steps: int = 1000,
        render_mode: str | None = None,
        seed: int | None = None,
        obs_version: int = OBSERVATION_VERSION,
    ) -> None:
        super().__init__()

        if not 2 <= num_players <= 4:
            raise ValueError("num_players must be between 2 and 4")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode: {render_mode!r}")

        self.obs_version = int(obs_version)
        obs_size = observation_size(self.obs_version)

        self.num_players = num_players
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.agent_player = 0

        self.action_space = gym.spaces.Discrete(ACTION_SPACE_SIZE)
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(obs_size,),
            dtype=np.float32,
        )

        self._rng = random.Random(seed) if seed is not None else random.Random()
        self._model_cache: dict[str, Any] = {}
        self._set_opponent_spec(opponent)
        self._opponents: list[Opponent | None] = []
        self._episode_opponent_names: list[str] = []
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

        obs = encode_observation(
            self.state, self.agent_player, version=self.obs_version
        )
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
        obs = encode_observation(
            self.state, self.agent_player, version=self.obs_version
        )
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
    # Opponent configuration / self-play support
    # ------------------------------------------------------------------

    def set_opponent_pool(
        self, opponent: OpponentSpec | Sequence[OpponentSpec]
    ) -> None:
        """Replace the opponent spec/pool for future episodes.

        Existing self-play/league callbacks call this through the vectorised
        environment API so frozen snapshots become available on the next
        ``reset()``.  It does not mutate an in-progress game.
        """

        self._set_opponent_spec(opponent)

    @property
    def opponent_specs(self) -> tuple[Any, ...]:
        return tuple(self._opponent_pool)

    def _set_opponent_spec(
        self, opponent: OpponentSpec | Sequence[OpponentSpec]
    ) -> None:
        if isinstance(opponent, (list, tuple)):
            if not opponent:
                raise ValueError("opponent pool cannot be empty")
            for item in opponent:
                self._validate_opponent_spec(item)
            self._opponent_pool: list[Any] = list(opponent)
            self.opponent_name = "pool"
            return

        self._validate_opponent_spec(opponent)
        if isinstance(opponent, str):
            if opponent in _VALID_OPPONENTS:
                self.opponent_name = opponent
            else:
                self.opponent_name = "ppo"
            self._opponent_pool = [opponent]
            return
        if isinstance(opponent, Path):
            self.opponent_name = "ppo"
            self._opponent_pool = [str(opponent)]
            return
        if isinstance(opponent, Opponent):
            self.opponent_name = opponent.name
            self._opponent_pool = [opponent]
            return
        self.opponent_name = "callable"
        self._opponent_pool = [opponent]

    @staticmethod
    def _validate_opponent_spec(spec: Any) -> None:
        if isinstance(spec, str):
            if spec in _VALID_OPPONENTS:
                return
            path = Path(spec)
            if spec.endswith(".zip") or path.is_file():
                if not path.is_file():
                    raise ValueError(f"Opponent model not found: {spec}")
                return
            raise ValueError(
                f"opponent must be one of {_VALID_OPPONENTS}, a model path, "
                f"an Opponent, a factory, or a pool; got {spec!r}"
            )
        if isinstance(spec, Path):
            if not spec.is_file():
                raise ValueError(f"Opponent model not found: {spec}")
            return
        if isinstance(spec, Opponent) or callable(spec):
            return
        raise ValueError(
            "opponent pool entries must be policy names, model paths, "
            "Opponent instances, or zero-arg factories"
        )

    def _make_opponents(self) -> list[Opponent | None]:
        opponents: list[Opponent | None] = [None]
        names: list[str] = ["agent"]
        for _seat in range(1, self.num_players):
            spec = self._rng.choice(self._opponent_pool)
            opponent = self._instantiate_opponent(spec)
            opponents.append(opponent)
            names.append(opponent.name)
        self._episode_opponent_names = names
        return opponents

    def _instantiate_opponent(self, spec: Any) -> Opponent:
        if isinstance(spec, str):
            if spec == "random":
                return RandomOpponent()
            if spec == "heuristic":
                return HeuristicOpponent()
            if spec == "mixed":
                if self._rng.random() < 0.75:
                    return HeuristicOpponent()
                return RandomOpponent()
            return self._load_ppo_opponent(spec)
        if isinstance(spec, Path):
            return self._load_ppo_opponent(spec)
        if isinstance(spec, Opponent):
            return spec
        opponent = spec()
        if not isinstance(opponent, Opponent):
            raise TypeError(
                "opponent factory must return a kadi.opponents.Opponent"
            )
        return opponent

    def _load_ppo_opponent(self, path: str | Path) -> PpoOpponent:
        model_path = Path(path)
        key = str(model_path.resolve())
        model = self._model_cache.get(key)
        if model is None:
            try:
                from sb3_contrib import MaskablePPO
            except ImportError as exc:  # pragma: no cover - env dependent
                raise RuntimeError(
                    "Loading a PPO opponent requires stable-baselines3 and "
                    "sb3-contrib"
                ) from exc
            model = MaskablePPO.load(str(model_path), device="cpu")
            self._model_cache[key] = model
        return PpoOpponent(model, name=model_path.stem)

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
            "opponent_names": list(self._episode_opponent_names),
        }
