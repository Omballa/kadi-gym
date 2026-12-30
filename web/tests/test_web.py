"""API, service and static-asset tests for the Poka web platform.

Run from the repository root with ``pytest web/tests -q`` (or simply
``pytest`` to include the whole project suite).
"""

from __future__ import annotations

import contextlib
import json
import random
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pytest

from kadi.encoding import (
    ACTION_SPACE_SIZE,
    OBSERVATION_SIZE,
    action_mask,
    encode_observation,
)
from kadi.rules import legal_moves, new_game
from web.game_service import (
    GameService,
    GitHubReleasesClient,
    ModelRegistry,
    PpoOpponent,
    ReleaseSourceError,
    ServiceError,
)
from web.server import STATIC_DIR, AccessControl, create_server, load_env_file

_MISSING = object()
NORMAL_RANKS = {"4", "5", "6", "7", "9", "10"}


def _sha256_digest(payload: bytes) -> str:
    import hashlib

    return "sha256:" + hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def running_server(
    service: GameService, **server_kwargs: Any
) -> Iterator[tuple[Any, str]]:
    server = create_server(
        "127.0.0.1", 0, service=service, quiet=True, **server_kwargs
    )
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield server, base
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def request(
    base: str,
    method: str,
    path: str,
    payload: Any = _MISSING,
    *,
    raw: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, Any, Any, bytes]:
    data: bytes | None = None
    request_headers = dict(headers or {})
    if raw is not None:
        data = raw
    elif payload is not _MISSING:
        data = json.dumps(payload).encode("utf-8")
        request_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(
        base + path, data=data, method=method, headers=request_headers
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as response:
            status = response.status
            body = response.read()
            response_headers = response.headers
    except urllib.error.HTTPError as exc:
        status = exc.code
        body = exc.read()
        response_headers = exc.headers
    content_type = response_headers.get("Content-Type", "")
    if "application/json" in content_type and body:
        parsed = json.loads(body.decode("utf-8"))
    else:
        parsed = body.decode("utf-8", errors="replace")
    return status, parsed, response_headers, body


class _FakeReleasesClient:
    """Stand-in for GitHubReleasesClient; no network is used in tests."""

    repo = "Omballa/kadi-gym"

    def __init__(
        self,
        releases: list[dict[str, Any]] | None = None,
        *,
        error: str | None = None,
        json_payloads: dict[str, Any] | None = None,
        downloads: dict[str, bytes] | None = None,
    ) -> None:
        self.releases = list(releases or [])
        self.error = error
        self.json_payloads = dict(json_payloads or {})
        self.downloads = dict(downloads or {})
        self.fetch_calls = 0
        self.download_calls: list[tuple[str, Path]] = []
        self.json_calls: list[str] = []

    def fetch_releases(self) -> list[dict[str, Any]]:
        self.fetch_calls += 1
        if self.error:
            raise RuntimeError(self.error)
        return self.releases

    def fetch_json(self, url: str) -> Any:
        self.json_calls.append(url)
        if url in self.json_payloads:
            return self.json_payloads[url]
        raise RuntimeError("metadata returned 404")

    def download_asset(self, url: str, destination: Path) -> None:
        self.download_calls.append((url, Path(destination)))
        if url not in self.downloads:
            raise RuntimeError("Model download failed (404)")
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.downloads[url])


def _asset(
    tag: str,
    name: str,
    *,
    asset_id: int = 1,
    updated_at: str = "2026-12-30T18:22:51Z",
    digest: str | None = None,
    size: int = 3_596_570,
    include_url: bool = True,
) -> dict[str, Any]:
    asset: dict[str, Any] = {
        "id": asset_id,
        "name": name,
        "state": "uploaded",
        "size": size,
        "updated_at": updated_at,
        "digest": digest,
    }
    if include_url:
        asset["browser_download_url"] = (
            f"https://github.com/Omballa/kadi-gym/releases/download/{tag}/{name}"
        )
    return asset


def _release(
    tag: str,
    assets: list[dict[str, Any]],
    *,
    release_id: int = 1,
    published_at: str = "2026-12-30T18:23:01Z",
    created_at: str = "2026-12-29T10:13:40Z",
    draft: bool = False,
) -> dict[str, Any]:
    return {
        "id": release_id,
        "tag_name": tag,
        "name": tag,
        "draft": draft,
        "prerelease": False,
        "published_at": published_at,
        "created_at": created_at,
        "assets": assets,
    }


@pytest.fixture()
def web(tmp_path: Path) -> Iterator[SimpleNamespace]:
    cache_dir = tmp_path / "cache"
    service = GameService(
        releases_client=_FakeReleasesClient(), cache_dir=cache_dir
    )
    with running_server(service) as (server, base):
        yield SimpleNamespace(
            service=service, server=server, base=base, cache_dir=cache_dir
        )


def _create(base: str, **payload: Any) -> dict[str, Any]:
    status, body, _, _ = request(base, "POST", "/api/games", payload)
    assert status == 201, body
    return body


def _choose_action(snapshot: dict[str, Any], rng: random.Random) -> int:
    moves = snapshot["you"]["legal_moves"]
    assert moves
    card_moves = [move for move in moves if move.get("card")]
    return int(rng.choice(card_moves if card_moves else moves)["action"])


# ---------------------------------------------------------------------------
# Service: models
# ---------------------------------------------------------------------------


def test_health_and_models_endpoint(web: SimpleNamespace) -> None:
    status, body, headers, _ = request(web.base, "GET", "/api/health")
    assert status == 200
    assert body == {"status": "ok"}
    assert headers["Cache-Control"] == "no-store"
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["X-Frame-Options"] == "DENY"
    assert headers["Cross-Origin-Opener-Policy"] == "same-origin"
    assert "camera=()" in headers["Permissions-Policy"]
    assert "default-src 'self'" in headers["Content-Security-Policy"]

    status, body, headers, _ = request(web.base, "GET", "/api/models")
    assert status == 200
    assert headers["Cache-Control"] == "no-store"
    ids = [model["id"] for model in body["models"]]
    assert ids == ["heuristic", "random", "mixed"]
    assert body["default_model"] == "heuristic"
    assert body["opponent_options"] == [1, 2, 3]
    assert body["players_options"] == [2, 3, 4]
    assert body["has_ppo"] is False
    assert body["models_repo"] == "Omballa/kadi-gym"
    assert body["models_source"] == "github_releases"
    assert body["models_error"] is None
    assert body["seed_range"] == {"min": 0, "max": 2_147_483_647}
    heuristic = body["models"][0]
    assert heuristic["name"] == "Heuristic"
    assert heuristic["kind"] == "builtin"
    assert heuristic["glyph"] == "H"


def test_models_endpoint_lists_github_releases_newest_first(
    tmp_path: Path,
) -> None:
    newer_zip = _asset(
        "kadi_ppo_v1",
        "iter3_2p_league_ms2000_best.zip",
        asset_id=10,
        digest="sha256:abc",
    )
    sidecar = _asset(
        "kadi_ppo_v1",
        "iter3_2p_league_ms2000_best.json",
        asset_id=11,
    )
    older_zip = _asset("kadi_ppo_v0", "poka_ppo.zip", asset_id=20)
    older_extra = _asset("kadi_ppo_v0", "agent_v2.zip", asset_id=21)
    ignored = [
        _asset("kadi_ppo_v1", "notes.txt", asset_id=12),
        _asset("kadi_ppo_v1", ".hidden.zip", asset_id=13),
        _asset("kadi_ppo_v1", "missing-url.zip", asset_id=14, include_url=False),
    ]
    # Feed oldest-first to prove the registry sorts newest releases first.
    older = _release(
        "kadi_ppo_v0",
        [older_zip, older_extra],
        release_id=1,
        published_at="2026-01-01T00:00:00Z",
        created_at="2026-01-01T00:00:00Z",
    )
    newer = _release(
        "kadi_ppo_v1",
        [newer_zip, sidecar, *ignored],
        release_id=2,
        published_at="2026-12-30T18:23:01Z",
    )
    draft = _release(
        "kadi_ppo_v2",
        [_asset("kadi_ppo_v2", "draft_model.zip", asset_id=30)],
        release_id=3,
        published_at="2027-01-01T00:00:00Z",
        draft=True,
    )
    client = _FakeReleasesClient(
        releases=[older, newer, draft],
        json_payloads={
            sidecar["browser_download_url"]: {
                "players": 2,
                "opponent": "mixed",
                "trained_timesteps": 500_000,
            }
        },
    )
    service = GameService(releases_client=client, cache_dir=tmp_path / "cache")
    payload = service.models_payload()
    assert payload["has_ppo"] is True
    assert payload["models_repo"] == "Omballa/kadi-gym"
    assert payload["models_source"] == "github_releases"
    assert payload["models_error"] is None
    ppo_models = [m for m in payload["models"] if m["kind"] == "ppo"]
    assert [m["id"] for m in ppo_models] == [
        "ppo:kadi_ppo_v1/iter3_2p_league_ms2000_best",
        "ppo:kadi_ppo_v1/missing-url",
        "ppo:kadi_ppo_v0/agent_v2",
        "ppo:kadi_ppo_v0/poka_ppo",
    ]

    main = ppo_models[0]
    assert main["name"] == "Iter3 2p League Ms2000 Best"
    assert main["tagline"] == "Trained PPO policy"
    assert main["glyph"] == "AI"
    assert main["tone"] == "ppo"
    assert "2 players" in main["description"]
    assert "500,000 steps" in main["description"]
    assert "vs mixed" in main["description"]
    assert "release kadi_ppo_v1" in main["description"]
    assert main["file"] == "iter3_2p_league_ms2000_best.zip"
    assert main["release"] == "kadi_ppo_v1"
    assert main["download_url"] == (
        "https://github.com/Omballa/kadi-gym/releases/download/"
        "kadi_ppo_v1/iter3_2p_league_ms2000_best.zip"
    )

    # A missing browser_download_url is rebuilt in the canonical release form.
    rebuilt = ppo_models[1]
    assert rebuilt["download_url"] == (
        "https://github.com/Omballa/kadi-gym/releases/download/"
        "kadi_ppo_v1/missing-url.zip"
    )
    older_model = ppo_models[-1]
    assert older_model["name"] == "Poka PPO"
    assert older_model["tagline"] == "Trained PPO policy"
    assert "release kadi_ppo_v0" in older_model["description"]

    # Catalog is cached briefly, so repeated list calls do not hammer GitHub.
    service.models_payload()
    assert client.fetch_calls == 1


def test_models_endpoint_survives_github_release_failure(tmp_path: Path) -> None:
    client = _FakeReleasesClient(error="GitHub API rate limit exceeded")
    service = GameService(releases_client=client, cache_dir=tmp_path / "cache")
    payload = service.models_payload()
    assert [model["id"] for model in payload["models"]] == [
        "heuristic",
        "random",
        "mixed",
    ]
    assert payload["has_ppo"] is False
    assert "rate limit" in payload["models_error"]


# ---------------------------------------------------------------------------
# Service: creating games, hidden information, moves
# ---------------------------------------------------------------------------


def test_create_game_shapes_and_hidden_information(web: SimpleNamespace) -> None:
    status, snap, _, _ = request(
        web.base,
        "POST",
        "/api/games",
        {"model_id": "heuristic", "opponents": 3, "seed": 42},
    )
    assert status == 201
    assert snap["game_id"]
    assert snap["seed"] == 42
    assert snap["status"] == "playing"
    assert snap["num_players"] == 4
    assert snap["public"]["current_player"] == 0
    assert len(snap["you"]["hand"]) == 4
    assert snap["you"]["legal_moves"]

    players = snap["players"]
    assert len(players) == 4
    assert players[0]["is_human"] is True
    for seat, player in enumerate(players[1:], start=1):
        assert player["seat"] == seat
        assert player["name"] == f"Bot {seat}"
        assert player["role"] == "Heuristic"
        assert player["tone"] == "heuristic"
        assert player["glyph"] == "H"
        assert player["is_human"] is False
        assert set(player) == {
            "seat",
            "name",
            "role",
            "glyph",
            "tone",
            "hand_size",
            "is_human",
        }

    # Only public information and the human hand are exposed.
    assert "hands" not in snap
    assert "draw_pile" not in snap
    assert "hands" not in snap["public"]
    hand_ids = {card["id"] for card in snap["you"]["hand"]}
    assert len(hand_ids) == 4
    assert snap["public"]["top_card"]["id"] not in hand_ids
    assert snap["public"]["draw_count"] >= 0
    assert snap["public"]["discard_count"] >= 1
    assert snap["result"] is None
    assert snap["model"]["id"] == "heuristic"

    # The log contains public moves only, matching the move counter.
    assert len(snap["log"]) == snap["public"]["move_count"]
    for event in snap["log"]:
        assert event["player"] in (1, 2, 3)
        assert event["text"].startswith(f"Bot {event['player']} ")


def test_mixed_model_assigns_per_seat_roles(web: SimpleNamespace) -> None:
    snap = _create(web.base, model_id="mixed", opponents=3, seed=5)
    roles = [snap["players"][seat]["role"] for seat in (1, 2, 3)]
    tones = [snap["players"][seat]["tone"] for seat in (1, 2, 3)]
    assert set(roles) <= {"Heuristic", "Random"}
    assert set(tones) <= {"heuristic", "random"}
    assert snap["model"]["id"] == "mixed"
    for seat, role in zip((1, 2, 3), roles):
        assert snap["players"][seat]["glyph"] == role[0]


def test_human_move_advances_bots_and_persists(web: SimpleNamespace) -> None:
    snap = _create(web.base, model_id="heuristic", opponents=2, seed=42)
    action = _choose_action(snap, random.Random(1))
    before_hand = len(snap["you"]["hand"])
    before_moves = snap["public"]["move_count"]

    status, body, _, _ = request(
        web.base,
        "POST",
        f"/api/games/{snap['game_id']}/moves",
        {"action": action},
    )
    assert status == 200, body
    assert set(body) == {"snapshot", "events"}
    events = body["events"]
    after = body["snapshot"]

    assert events
    assert events[0]["player"] == 0
    assert events[0]["action"] == action
    assert events[0]["text"].startswith("You ")
    assert [e["seq"] for e in events] == list(
        range(before_moves + 1, before_moves + len(events) + 1)
    )
    assert len(events) == len(after["log"]) - len(snap["log"])
    assert after["public"]["move_count"] == before_moves + len(events)
    assert events[-1]["seq"] == after["public"]["move_count"]

    # The human's hand only changes by the human's own action.
    if events[0]["kind"] == "pick":
        assert len(after["you"]["hand"]) == before_hand + events[0]["pick_count"]
    elif events[0]["kind"] == "play":
        assert len(after["you"]["hand"]) == before_hand - 1

    if after["status"] == "playing":
        assert after["public"]["current_player"] == 0
        assert after["you"]["legal_moves"]
    else:
        assert after["result"] is not None

    # Event views expose public state, never hidden hands.
    for event in events:
        view = event["view"]
        assert "hand_sizes" in view
        assert "hands" not in view
        assert "draw_pile" not in view
        assert view["phase"]

    # GET returns the same persisted session snapshot.
    status, fetched, _, _ = request(web.base, "GET", f"/api/games/{snap['game_id']}")
    assert status == 200
    assert fetched == after


@pytest.mark.parametrize(
    ("opponents", "seed", "rng_seed"),
    [(3, 42, 142), (2, 7, 107)],
)
def test_play_game_to_completion_over_http(
    web: SimpleNamespace, opponents: int, seed: int, rng_seed: int
) -> None:
    snap = _create(web.base, model_id="heuristic", opponents=opponents, seed=seed)
    rng = random.Random(rng_seed)
    human_turns = 0
    while snap["status"] == "playing" and human_turns < 500:
        assert snap["public"]["current_player"] == 0
        action = _choose_action(snap, rng)
        status, body, _, _ = request(
            web.base,
            "POST",
            f"/api/games/{snap['game_id']}/moves",
            {"action": action},
        )
        assert status == 200, body
        snap = body["snapshot"]
        events = body["events"]
        assert events[0]["player"] == 0
        human_turns += 1

    assert snap["status"] == "over", "game did not finish within 500 human turns"
    result = snap["result"]
    assert result is not None
    assert result["outcome"] in {"win", "loss", "draw"}
    assert result["move_count"] == snap["public"]["move_count"]
    assert len(snap["log"]) == snap["public"]["move_count"]
    assert len(result["hands"]) == opponents + 1
    assert snap["you"]["legal_moves"] == []

    if result["outcome"] == "win":
        assert result["winner"] == 0
        assert result["winner_name"] == "You"
        assert result["hands"][0] == []
        assert snap["public"]["top_card"]["rank"] in NORMAL_RANKS
    elif result["outcome"] == "loss":
        assert result["winner"] in (1, 2, 3)
        assert result["winner_name"] == f"Bot {result['winner']}"
        assert result["hands"][result["winner"]] == []
        assert snap["public"]["top_card"]["rank"] in NORMAL_RANKS
    else:
        assert result["winner"] is None
        assert result["is_draw"] is True

    # No moves are accepted after the round is over.
    status, body, _, _ = request(
        web.base,
        "POST",
        f"/api/games/{snap['game_id']}/moves",
        {"action": 0},
    )
    assert status == 409
    assert body["error"]["code"] == "game_over"


def test_seeded_games_are_deterministic(web: SimpleNamespace) -> None:
    payload = {"model_id": "mixed", "opponents": 2, "seed": 123}
    snap_a = _create(web.base, **payload)
    snap_b = _create(web.base, **payload)
    assert snap_a["game_id"] != snap_b["game_id"]

    keys = (
        "status",
        "num_players",
        "model",
        "players",
        "you",
        "public",
        "log",
        "result",
    )
    for key in keys:
        assert snap_a[key] == snap_b[key]

    rng_a = random.Random(9)
    rng_b = random.Random(9)
    for _ in range(5):
        if snap_a["status"] != "playing":
            break
        action_a = _choose_action(snap_a, rng_a)
        action_b = _choose_action(snap_b, rng_b)
        assert action_a == action_b
        status_a, body_a, _, _ = request(
            web.base,
            "POST",
            f"/api/games/{snap_a['game_id']}/moves",
            {"action": action_a},
        )
        status_b, body_b, _, _ = request(
            web.base,
            "POST",
            f"/api/games/{snap_b['game_id']}/moves",
            {"action": action_b},
        )
        assert status_a == status_b == 200
        snap_a = body_a["snapshot"]
        snap_b = body_b["snapshot"]
        assert body_a["events"] == body_b["events"]
        for key in keys:
            assert snap_a[key] == snap_b[key]


# ---------------------------------------------------------------------------
# Validation and error handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("opponents", [0, 4, -1, 1.5, "2", True, None])
def test_create_rejects_invalid_opponent_counts(web: SimpleNamespace, opponents: Any) -> None:
    status, body, _, _ = request(
        web.base,
        "POST",
        "/api/games",
        {"model_id": "heuristic", "opponents": opponents, "seed": 1},
    )
    assert status == 400, body
    assert body["error"]["code"] == "invalid_opponents"
    assert body["error"]["message"]


@pytest.mark.parametrize("seed", [-1, 2_147_483_648, 1.5, "12", True, [1]])
def test_create_rejects_invalid_seeds(web: SimpleNamespace, seed: Any) -> None:
    status, body, _, _ = request(
        web.base,
        "POST",
        "/api/games",
        {"model_id": "heuristic", "opponents": 1, "seed": seed},
    )
    assert status == 400
    assert body["error"]["code"] == "invalid_seed"


def test_create_rejects_unknown_model_and_bad_requests(web: SimpleNamespace) -> None:
    status, body, _, _ = request(
        web.base,
        "POST",
        "/api/games",
        {"model_id": "does-not-exist", "opponents": 1},
    )
    assert status == 404
    assert body["error"]["code"] == "unknown_model"

    status, body, _, _ = request(
        web.base, "POST", "/api/games", {"model_id": "", "opponents": 1}
    )
    assert status == 400
    assert body["error"]["code"] == "invalid_model"

    status, body, _, _ = request(web.base, "POST", "/api/games", raw=b"{not json")
    assert status == 400
    assert body["error"]["code"] == "invalid_json"

    status, body, _, _ = request(web.base, "POST", "/api/games", raw=b"[]")
    assert status == 400
    assert body["error"]["code"] == "invalid_request"

    status, body, _, _ = request(web.base, "POST", "/api/games", raw=b"")
    assert status == 400
    assert body["error"]["code"] in {"empty_body", "missing_body", "invalid_json"}

    # Defaults apply when optional fields are omitted.
    snap = _create(web.base, model_id="heuristic")
    assert snap["num_players"] == 2
    assert snap["model"]["id"] == "heuristic"
    assert len(str(snap["seed"])) <= 6


def test_unknown_game_and_illegal_actions_leave_state_untouched(web: SimpleNamespace) -> None:
    status, body, _, _ = request(web.base, "GET", "/api/games/nope")
    assert status == 404
    assert body["error"]["code"] == "game_not_found"

    status, body, _, _ = request(
        web.base, "POST", "/api/games/nope/moves", {"action": 0}
    )
    assert status == 404
    assert body["error"]["code"] == "game_not_found"

    snap = _create(web.base, model_id="heuristic", opponents=2, seed=42)
    game_id = snap["game_id"]
    legal = {move["action"] for move in snap["you"]["legal_moves"]}
    illegal = next(action for action in range(72) if action not in legal)
    before = snap

    status, body, _, _ = request(
        web.base, "POST", f"/api/games/{game_id}/moves", {"action": illegal}
    )
    assert status == 400
    assert body["error"]["code"] == "illegal_action"
    status, fetched, _, _ = request(web.base, "GET", f"/api/games/{game_id}")
    assert status == 200
    assert fetched == before

    for payload in ({}, {"action": True}, {"action": "0"}, {"action": 1.5}, {"action": None}):
        status, body, _, _ = request(
            web.base, "POST", f"/api/games/{game_id}/moves", payload
        )
        assert status == 400
        assert body["error"]["code"] == "invalid_action"

    status, body, _, _ = request(web.base, "POST", "/api/games/unknown/route", {})
    assert status == 404
    assert body["error"]["code"] == "not_found"
    status, body, _, _ = request(web.base, "GET", "/api/unknown")
    assert status == 404
    assert body["error"]["code"] == "not_found"


# ---------------------------------------------------------------------------
# MaskablePPO integration
# ---------------------------------------------------------------------------


class _FakePpoModel:
    """Chooses the first legal action and records what it was shown."""

    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, np.ndarray, bool]] = []

    def predict(
        self,
        obs: np.ndarray,
        action_masks: np.ndarray | None = None,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, None]:
        assert action_masks is not None
        self.calls.append(
            (np.asarray(obs).copy(), np.asarray(action_masks).copy(), deterministic)
        )
        legal = np.flatnonzero(action_masks)
        return np.array([int(legal[0])]), None


class _BadPpoModel:
    def __init__(self, result: np.ndarray) -> None:
        self.result = result

    def predict(self, obs: np.ndarray, action_masks: np.ndarray, deterministic: bool = True):
        del obs, action_masks, deterministic
        return self.result, None


def test_ppo_opponent_encodes_and_masks_actions() -> None:
    state = new_game(3, random.Random(5))
    model = _FakePpoModel()
    opponent = PpoOpponent(model)  # type: ignore[arg-type]
    move = opponent.choose_move(state, random.Random(0))

    assert move in legal_moves(state)
    assert len(model.calls) == 1
    obs, mask, deterministic = model.calls[0]
    assert obs.shape == (OBSERVATION_SIZE,)
    assert mask.shape == (ACTION_SPACE_SIZE,)
    assert mask.dtype == np.bool_
    assert deterministic is True
    assert bool(mask.any())
    np.testing.assert_array_equal(obs, encode_observation(state, state.current_player))
    np.testing.assert_array_equal(mask, action_mask(state))


def test_ppo_opponent_rejects_illegal_or_malformed_output() -> None:
    state = new_game(2, random.Random(5))
    mask = action_mask(state)
    illegal = int(np.flatnonzero(~mask)[0])
    with pytest.raises(RuntimeError, match="illegal action"):
        PpoOpponent(_BadPpoModel(np.array([illegal]))).choose_move(  # type: ignore[arg-type]
            state, random.Random(0)
        )
    with pytest.raises(RuntimeError, match="expected 1"):
        PpoOpponent(_BadPpoModel(np.array([1, 2]))).choose_move(  # type: ignore[arg-type]
            state, random.Random(0)
        )


def test_trained_ppo_model_can_be_selected_via_http(tmp_path: Path) -> None:
    zip_asset = _asset("kadi_ppo_v1", "poka_ppo.zip", asset_id=41)
    json_asset = _asset("kadi_ppo_v1", "poka_ppo.json", asset_id=42)
    client = _FakeReleasesClient(
        releases=[_release("kadi_ppo_v1", [zip_asset, json_asset])],
        json_payloads={
            json_asset["browser_download_url"]: {
                "players": 2,
                "opponent": "random",
                "trained_timesteps": 512,
            }
        },
        downloads={zip_asset["browser_download_url"]: b"fake-trained-model"},
    )

    model = _FakePpoModel()
    loader_calls: list[tuple[Path, str]] = []

    def loader(path: Path, device: str) -> Any:
        loader_calls.append((Path(path), device))
        return model

    service = GameService(
        releases_client=client,
        cache_dir=tmp_path / "cache",
        device="cpu",
        ppo_loader=loader,
    )
    with running_server(service) as (_, base):
        status, models, _, _ = request(base, "GET", "/api/models")
        assert status == 200
        assert models["has_ppo"] is True
        assert "ppo:kadi_ppo_v1/poka_ppo" in {
            m["id"] for m in models["models"]
        }
        assert models["models_repo"] == "Omballa/kadi-gym"
        assert models["models_error"] is None

        snap = _create(
            base, model_id="ppo:kadi_ppo_v1/poka_ppo", opponents=2, seed=42
        )
        assert snap["model"]["kind"] == "ppo"
        assert snap["model"]["name"] == "Poka PPO"
        for seat in (1, 2):
            assert snap["players"][seat]["role"] == "PPO"
            assert snap["players"][seat]["tone"] == "ppo"
            assert snap["players"][seat]["glyph"] == "AI"
        assert len(loader_calls) == 1
        cached_path, device = loader_calls[0]
        assert device == "cpu"
        assert cached_path.is_file()
        assert cached_path.read_bytes() == b"fake-trained-model"
        assert cached_path.name == "poka_ppo.zip"
        assert (tmp_path / "cache") in cached_path.parents
        assert len(client.download_calls) == 1

        # Picking ends the human's turn, so the PPO-driven bots must respond.
        pick_move = next(m for m in snap["you"]["legal_moves"] if m["type"] == "pick")
        status, body, _, _ = request(
            base,
            "POST",
            f"/api/games/{snap['game_id']}/moves",
            {"action": pick_move["action"]},
        )
        assert status == 200, body
        events = body["events"]
        assert events[0]["player"] == 0
        assert events[0]["kind"] == "pick"
        assert any(event["player"] in (1, 2) for event in events)
        assert len(model.calls) >= 1
        for obs, mask, deterministic in model.calls:
            assert obs.shape == (OBSERVATION_SIZE,)
            assert mask.shape == (ACTION_SPACE_SIZE,)
            assert deterministic is True
        final = body["snapshot"]
        if final["status"] == "playing":
            assert final["public"]["current_player"] == 0

        # A second game with the same release asset reuses the cached download
        # and the cached model object.
        calls_before = len(model.calls)
        snap_two = _create(
            base, model_id="ppo:kadi_ppo_v1/poka_ppo", opponents=1, seed=7
        )
        assert len(loader_calls) == 1
        assert len(client.download_calls) == 1
        assert len(model.calls) >= calls_before
        pick_two = next(m for m in snap_two["you"]["legal_moves"] if m["type"] == "pick")
        calls_before_turn = len(model.calls)
        status, body_two, _, _ = request(
            base,
            "POST",
            f"/api/games/{snap_two['game_id']}/moves",
            {"action": pick_two["action"]},
        )
        assert status == 200, body_two
        assert len(model.calls) > calls_before_turn
        assert len(loader_calls) == 1
        assert len(client.download_calls) == 1


def test_broken_ppo_file_returns_clear_error(tmp_path: Path) -> None:
    broken = _asset("kadi_ppo_v1", "broken.zip", asset_id=51)
    client = _FakeReleasesClient(
        releases=[_release("kadi_ppo_v1", [broken])],
        downloads={broken["browser_download_url"]: b"not-a-model"},
    )

    def bad_loader(path: Path, device: str) -> Any:
        del path, device
        raise ValueError("not a valid MaskablePPO archive")

    service = GameService(
        releases_client=client, cache_dir=tmp_path / "cache", ppo_loader=bad_loader
    )
    with running_server(service) as (_, base):
        status, body, _, _ = request(
            base,
            "POST",
            "/api/games",
            {
                "model_id": "ppo:kadi_ppo_v1/broken",
                "opponents": 1,
                "seed": 1,
            },
        )
        assert status == 422, body
        assert body["error"]["code"] == "model_load_failed"
        assert "broken.zip" in body["error"]["message"]
        assert "not a valid MaskablePPO archive" in body["error"]["message"]


def test_release_download_failure_returns_clear_error(tmp_path: Path) -> None:
    missing = _asset(
        "kadi_ppo_v1", "missing.zip", asset_id=61, include_url=False
    )
    client = _FakeReleasesClient(releases=[_release("kadi_ppo_v1", [missing])])
    service = GameService(
        releases_client=client, cache_dir=tmp_path / "cache"
    )
    with running_server(service) as (_, base):
        status, body, _, _ = request(
            base,
            "POST",
            "/api/games",
            {
                "model_id": "ppo:kadi_ppo_v1/missing",
                "opponents": 1,
                "seed": 1,
            },
        )
        assert status == 502, body
        assert body["error"]["code"] == "model_download_failed"
        assert "missing.zip" in body["error"]["message"]
        assert "kadi_ppo_v1" in body["error"]["message"]


def test_model_download_verifies_sha256_digest(tmp_path: Path) -> None:
    payload = b"fake-trained-model"
    good_digest = _sha256_digest(payload)
    good = _asset("kadi_ppo_v1", "good.zip", asset_id=71, digest=good_digest)
    bad = _asset(
        "kadi_ppo_v1",
        "bad.zip",
        asset_id=72,
        digest="sha256:" + "0" * 64,
    )
    client = _FakeReleasesClient(
        releases=[_release("kadi_ppo_v1", [good, bad])],
        downloads={
            good["browser_download_url"]: payload,
            bad["browser_download_url"]: payload,
        },
    )

    def loader(path: Path, device: str) -> Any:
        del path, device
        return _FakePpoModel()

    service = GameService(
        releases_client=client, cache_dir=tmp_path / "cache", ppo_loader=loader
    )
    with running_server(service) as (_, base):
        status, body, _, _ = request(
            base,
            "POST",
            "/api/games",
            {"model_id": "ppo:kadi_ppo_v1/good", "opponents": 1, "seed": 1},
        )
        assert status == 201, body

        status, body, _, _ = request(
            base,
            "POST",
            "/api/games",
            {"model_id": "ppo:kadi_ppo_v1/bad", "opponents": 1, "seed": 1},
        )
        assert status == 502, body
        assert body["error"]["code"] == "model_download_failed"
        assert "integrity check" in body["error"]["message"]
        cache = tmp_path / "cache"
        assert not any(path.name == "bad.zip" for path in cache.rglob("*.zip"))


def test_untrusted_release_urls_are_rejected_or_rebuilt(tmp_path: Path) -> None:
    untrusted = _asset("kadi_ppo_v1", "evil.zip", asset_id=81)
    untrusted["browser_download_url"] = "https://evil.example/evil.zip"
    client = _FakeReleasesClient(
        releases=[_release("kadi_ppo_v1", [untrusted])]
    )
    registry = ModelRegistry(releases_client=client, cache_dir=tmp_path / "cache")
    spec = next(
        spec for spec in registry._refresh_specs() if spec.remote is not None
    )
    assert spec.remote is not None
    assert spec.remote.download_url.startswith(
        "https://github.com/Omballa/kadi-gym/releases/download/"
    )

    real_client = GitHubReleasesClient(token="do-not-leak")
    with pytest.raises(ReleaseSourceError, match="untrusted URL"):
        real_client.fetch_json("https://evil.example/sidecar.json")
    with pytest.raises(ReleaseSourceError, match="untrusted URL"):
        real_client.download_asset(
            "http://127.0.0.1/private", tmp_path / "model.zip"
        )


def test_env_file_loading_does_not_override_deployment_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# comment",
                "POKA_TEST_NEW=from-file",
                'POKA_TEST_QUOTED="hello world"',
                "export POKA_TEST_EXPORTED=exported",
                "POKA_TEST_EXISTING=from-file",
                "not a valid line",
                "1INVALID=skip",
                "POKA_TEST_COMMENTED=value # inline",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("POKA_TEST_EXISTING", "from-deployment")
    for key in (
        "POKA_TEST_NEW",
        "POKA_TEST_QUOTED",
        "POKA_TEST_EXPORTED",
        "POKA_TEST_COMMENTED",
    ):
        monkeypatch.delenv(key, raising=False)
    try:
        loaded = load_env_file(env_file)
        assert loaded == env_file
        assert load_env_file(tmp_path / "missing.env") is None
        import os

        assert os.environ["POKA_TEST_NEW"] == "from-file"
        assert os.environ["POKA_TEST_QUOTED"] == "hello world"
        assert os.environ["POKA_TEST_EXPORTED"] == "exported"
        assert os.environ["POKA_TEST_COMMENTED"] == "value"
        assert os.environ["POKA_TEST_EXISTING"] == "from-deployment"
    finally:
        for key in (
            "POKA_TEST_NEW",
            "POKA_TEST_QUOTED",
            "POKA_TEST_EXPORTED",
            "POKA_TEST_COMMENTED",
            "POKA_TEST_EXISTING",
        ):
            os.environ.pop(key, None)


def test_api_access_allowlist_for_host_and_origin(tmp_path: Path) -> None:
    service = GameService(
        releases_client=_FakeReleasesClient(), cache_dir=tmp_path / "cache"
    )
    control = AccessControl(allowed_hosts=frozenset({"kadi.example.com"}))
    with running_server(service, access_control=control) as (_, base):
        status, body, _, _ = request(
            base, "GET", "/api/models", headers={"Host": "kadi.example.com"}
        )
        assert status == 200, body

        status, body, _, _ = request(base, "GET", "/api/models")
        assert status == 403, body
        assert body["error"]["code"] == "forbidden"

        status, body, _, _ = request(
            base,
            "POST",
            "/api/games",
            {"model_id": "heuristic", "opponents": 1, "seed": 1},
            headers={
                "Host": "kadi.example.com",
                "Origin": "https://evil.example",
            },
        )
        assert status == 403, body
        assert body["error"]["code"] == "forbidden"

        status, body, _, _ = request(
            base,
            "POST",
            "/api/games",
            {"model_id": "heuristic", "opponents": 1, "seed": 1},
            headers={
                "Host": "kadi.example.com",
                "Origin": "https://kadi.example.com",
            },
        )
        assert status == 201, body

        # Health checks and static assets are not blocked.
        status, body, _, _ = request(base, "GET", "/api/health")
        assert status == 200 and body == {"status": "ok"}
        status, _, _, _ = request(base, "GET", "/")
        assert status == 200


def test_api_access_allowlist_for_ip_and_trusted_proxy(tmp_path: Path) -> None:
    service = GameService(
        releases_client=_FakeReleasesClient(), cache_dir=tmp_path / "cache"
    )
    import ipaddress

    control = AccessControl(
        allowed_ips=(ipaddress.ip_network("203.0.113.10/32"),),
        trusted_proxies=(ipaddress.ip_network("127.0.0.1/32"),),
    )
    with running_server(service, access_control=control) as (_, base):
        status, body, _, _ = request(base, "GET", "/api/models")
        assert status == 403, body
        assert body["error"]["code"] == "forbidden"

        status, body, _, _ = request(
            base,
            "GET",
            "/api/models",
            headers={"X-Forwarded-For": "203.0.113.10"},
        )
        assert status == 200, body

        status, body, _, _ = request(
            base,
            "GET",
            "/api/models",
            headers={"X-Forwarded-For": "198.51.100.7"},
        )
        assert status == 403, body

        status, body, _, _ = request(base, "GET", "/api/health")
        assert status == 200 and body == {"status": "ok"}

    untrusted_proxy = AccessControl(
        allowed_ips=(ipaddress.ip_network("203.0.113.10/32"),)
    )
    with running_server(service, access_control=untrusted_proxy) as (_, base):
        status, body, _, _ = request(
            base,
            "GET",
            "/api/models",
            headers={"X-Forwarded-For": "203.0.113.10"},
        )
        assert status == 403, body


def test_access_control_parses_environment_allowlists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "POKA_ALLOWED_HOSTS",
        "https://Kadi.Example.com, www.kadi.example.com:443",
    )
    monkeypatch.setenv("POKA_ALLOWED_ORIGINS", "https://kadi.example.com")
    monkeypatch.setenv("POKA_ALLOWED_IPS", "203.0.113.10, 198.51.100.0/24")
    monkeypatch.setenv("POKA_TRUSTED_PROXIES", "10.0.0.0/8")
    control = AccessControl.from_env()
    assert control.allowed_hosts == frozenset(
        {"kadi.example.com", "www.kadi.example.com"}
    )
    assert control.allowed_origins == frozenset({"https://kadi.example.com"})
    assert len(control.allowed_ips) == 2
    assert len(control.trusted_proxies) == 1
    assert control.host_allowed("kadi.example.com:8443")
    assert not control.host_allowed("evil.example")
    assert control.origin_allowed("https://kadi.example.com")
    assert not control.origin_allowed("https://evil.example")

    monkeypatch.setenv("POKA_ALLOWED_IPS", "not-an-ip")
    with pytest.raises(ValueError, match="Invalid POKA_ALLOWED_IPS"):
        AccessControl.from_env()


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------


def test_session_limit_evicts_oldest_game(tmp_path: Path) -> None:
    service = GameService(
        releases_client=_FakeReleasesClient(),
        cache_dir=tmp_path / "cache",
        session_limit=2,
    )
    first = service.create_game({"model_id": "heuristic", "opponents": 1, "seed": 1})
    second = service.create_game({"model_id": "heuristic", "opponents": 1, "seed": 2})
    third = service.create_game({"model_id": "heuristic", "opponents": 1, "seed": 3})

    with pytest.raises(ServiceError) as excinfo:
        service.get_game(first["game_id"])
    assert excinfo.value.status == 404
    assert excinfo.value.code == "game_not_found"
    assert service.get_game(second["game_id"])["game_id"] == second["game_id"]
    assert service.get_game(third["game_id"])["game_id"] == third["game_id"]


def test_expired_session_is_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = GameService(
        releases_client=_FakeReleasesClient(),
        cache_dir=tmp_path / "cache",
        session_ttl=10.0,
    )
    snap = service.create_game({"model_id": "heuristic", "opponents": 1, "seed": 4})
    now = [1000.0]
    monkeypatch.setattr("web.game_service.time.time", lambda: now[0])
    assert service.get_game(snap["game_id"])["game_id"] == snap["game_id"]
    now[0] += 11.0
    with pytest.raises(ServiceError) as excinfo:
        service.get_game(snap["game_id"])
    assert excinfo.value.code == "game_not_found"


# ---------------------------------------------------------------------------
# Static frontend
# ---------------------------------------------------------------------------


def test_static_frontend_is_served(web: SimpleNamespace) -> None:
    status, body, headers, raw = request(web.base, "GET", "/")
    assert status == 200
    assert headers["Content-Type"].startswith("text/html")
    assert "POKA" in body
    assert "/static/app.js" in body
    assert "/static/styles.css" in body
    assert headers["Cache-Control"] == "no-cache"
    assert headers["X-Content-Type-Options"] == "nosniff"

    for asset, expected_type in [
        ("/static/app.js", "text/javascript"),
        ("/static/styles.css", "text/css"),
        ("/static/favicon.svg", "image/svg+xml"),
        ("/favicon.ico", "image/svg+xml"),
    ]:
        status, _, asset_headers, raw = request(web.base, "GET", asset)
        assert status == 200, asset
        assert expected_type in asset_headers["Content-Type"]
        assert len(raw) > 100
        if asset.endswith(".js"):
            assert "Poka Web Table" in raw.decode("utf-8")

    status, _, headers, raw = request(web.base, "HEAD", "/")
    assert status == 200
    assert raw == b""
    assert int(headers["Content-Length"]) > 0

    # Static files stay inside web/static and no other repository files leak.
    for path in [
        "/static/..%2Fserver.py",
        "/static/%2e%2e/game_service.py",
        "/static/does-not-exist.js",
        "/server.py",
        "/web/server.py",
        "/static/",
    ]:
        status, _, _, _ = request(web.base, "GET", path)
        assert status == 404, path


def test_static_assets_do_not_reference_external_urls() -> None:
    static = Path(STATIC_DIR)
    for path in [static / "index.html", static / "styles.css", static / "app.js"]:
        text = path.read_text(encoding="utf-8")
        assert "http://" not in text
        assert "https://" not in text
        assert "//cdn" not in text
