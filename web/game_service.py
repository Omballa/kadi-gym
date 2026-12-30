"""Application service behind the Poka web platform.

Responsibilities
----------------
* Discover opponent models: the built-in Random, Heuristic and Mixed bots plus
  trained MaskablePPO ``.zip`` assets published as GitHub releases.
* Download release assets lazily into a local cache and load them with
  MaskablePPO only when a trained model is actually selected.
* Keep per-game sessions on the server so the browser never receives opponents'
  hands or the draw-pile order.
* Translate engine moves to JSON for the browser and validate every human move
  against :func:`kadi.rules.legal_moves` (the rules engine remains the single
  source of truth).
* Advance bot seats until it is the human's turn or the game is over.

This module uses only the standard library plus the project's existing
dependencies. MaskablePPO is imported lazily, and only when a trained PPO model
is actually selected.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from kadi.cards import Color, Suit
from kadi.encoding import (
    action_mask,
    index_to_move,
    move_to_index,
)
from kadi.opponents import (
    HeuristicOpponent,
    Opponent,
    PpoOpponent,
    RandomOpponent,
)
from kadi.rules import (
    EndTurn,
    Move,
    Pick,
    PlayAce,
    PlayCard,
    apply_move,
    describe_move,
    legal_moves,
    new_game,
)
from kadi.state import GameState, Phase

LOGGER = logging.getLogger("poka.web")

ROOT = Path(__file__).resolve().parents[1]
HUMAN_SEAT = 0
DEFAULT_MODEL = "heuristic"
MIN_OPPONENTS = 1
MAX_OPPONENTS = 3
MAX_SEED = 2_147_483_647
DEFAULT_GITHUB_REPO = "Omballa/kadi-gym"
GITHUB_API_BASE = "https://api.github.com"
GITHUB_WEB_BASE = "https://github.com"
DEFAULT_CATALOG_TTL = 60.0
USER_AGENT = "poka-web/1.0"
_GITHUB_AUTH_HOSTS = frozenset({"github.com", "www.github.com", "api.github.com"})
_GITHUB_REDIRECT_HOSTS = frozenset(
    {"github.com", "www.github.com", "api.github.com", "codeload.github.com"}
)
_GITHUB_REDIRECT_SUFFIXES = (".githubusercontent.com",)
_SHA256_DIGEST_RE = re.compile(r"^sha256:([0-9a-fA-F]{64})$")

_SUIT_CODES: dict[Suit, str] = {
    Suit.HEARTS: "H",
    Suit.DIAMONDS: "D",
    Suit.SPADES: "S",
    Suit.FLOWERS: "F",
}
_SUIT_NAMES: dict[Suit, str] = {
    Suit.HEARTS: "Hearts",
    Suit.DIAMONDS: "Diamonds",
    Suit.SPADES: "Spades",
    Suit.FLOWERS: "Flowers",
}


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ServiceError(Exception):
    """An error with an HTTP status, a stable code and a user-safe message."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


def _suit_json(suit: Suit) -> dict[str, Any]:
    return {
        "id": suit.value,
        "name": _SUIT_NAMES[suit],
        "symbol": suit.symbol,
        "color": suit.color.value,
        "is_red": suit.color is Color.RED,
    }


def _card_json(card: Any) -> dict[str, Any]:
    if card.is_joker:
        color = card.color.value
        return {
            "id": "JR" if card.color is Color.RED else "JB",
            "rank": "Joker",
            "suit": None,
            "symbol": "★",
            "color": color,
            "is_red": card.color is Color.RED,
            "is_joker": True,
            "label": card.label,
            "display": f"{color.capitalize()} Joker",
        }
    assert card.suit is not None
    return {
        "id": f"{card.rank.value}{_SUIT_CODES[card.suit]}",
        "rank": card.rank.value,
        "suit": card.suit.value,
        "symbol": card.suit.symbol,
        "color": card.color.value,
        "is_red": card.color is Color.RED,
        "is_joker": False,
        "label": card.label,
        "display": card.label,
    }


def _seat_name(seat: int) -> str:
    return "You" if seat == HUMAN_SEAT else f"Bot {seat}"


# ---------------------------------------------------------------------------
# Opponents
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

_BUILTIN_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "heuristic",
        "name": "Heuristic",
        "kind": "builtin",
        "tagline": "Tactical bot",
        "description": (
            "Plays with a plan: answers questions, stacks penalties and saves "
            "Aces for the big ones."
        ),
        "glyph": "H",
        "tone": "heuristic",
        "short_name": "Heuristic",
    },
    {
        "id": "random",
        "name": "Random",
        "kind": "builtin",
        "tagline": "Chaos agent",
        "description": (
            "Picks uniformly from every legal move. Unpredictable, "
            "occasionally brilliant."
        ),
        "glyph": "R",
        "tone": "random",
        "short_name": "Random",
    },
    {
        "id": "mixed",
        "name": "Mixed",
        "kind": "builtin",
        "tagline": "House special",
        "description": (
            "Each seat rolls its own style: 75% Heuristic, 25% Random."
        ),
        "glyph": "M",
        "tone": "mixed",
        "short_name": "Mixed",
    },
)


class ReleaseSourceError(RuntimeError):
    """Raised when GitHub releases metadata or an asset download fails."""


def _default_cache_dir() -> Path:
    env_dir = os.environ.get("POKA_MODEL_CACHE")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return (base / "kadi-gym" / "models").resolve()


def _safe_cache_name(value: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip(".")
    return cleaned or fallback


def _release_timestamp(release: dict[str, Any]) -> float:
    for key in ("published_at", "created_at"):
        raw = release.get(key)
        if not isinstance(raw, str) or not raw:
            continue
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            continue
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    return 0.0


def _release_sort_key(release: dict[str, Any]) -> tuple[float, int]:
    ident = release.get("id")
    return (
        _release_timestamp(release),
        ident if isinstance(ident, int) and not isinstance(ident, bool) else 0,
    )


def _asset_fingerprint(asset: dict[str, Any]) -> str:
    digest = asset.get("digest")
    if isinstance(digest, str) and digest.strip():
        return digest.strip()
    return "{}:{}:{}".format(
        asset.get("id", ""), asset.get("updated_at", ""), asset.get("size", "")
    )


def _https_host(url: str) -> str | None:
    """Return the lower-case host for an https URL, or None if unsafe."""

    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return None
    if parsed.scheme != "https" or not parsed.hostname:
        return None
    if parsed.username or parsed.password:
        return None
    return parsed.hostname.lower()


def _is_github_api_url(url: str, api_base: str) -> bool:
    host = _https_host(url)
    if host is None:
        return False
    api_host = _https_host(api_base)
    return host == api_host and url.startswith(api_base.rstrip("/") + "/")


def _is_github_download_url(url: str) -> bool:
    host = _https_host(url)
    return host in _GITHUB_AUTH_HOSTS


def _is_allowed_redirect_url(url: str) -> bool:
    host = _https_host(url)
    if host is None:
        return False
    return host in _GITHUB_REDIRECT_HOSTS or host.endswith(
        _GITHUB_REDIRECT_SUFFIXES
    )


class _SafeGitHubRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow only HTTPS GitHub redirects and strip auth across hosts."""

    max_redirections = 5

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        target = urllib.parse.urljoin(req.full_url, newurl)
        if not _is_allowed_redirect_url(target):
            raise ReleaseSourceError(
                "Refusing to follow a release redirect to an untrusted host."
            )
        new_request = super().redirect_request(
            req, fp, code, msg, headers, target
        )
        if new_request is None:
            return None
        old_host = (_https_host(req.full_url) or "").lower()
        new_host = _https_host(target) or ""
        if old_host != new_host:
            new_request.remove_header("Authorization")
        return new_request


def _asset_download_url(
    asset: dict[str, Any], repo: str, tag: str, name: str
) -> str:
    url = asset.get("browser_download_url")
    if isinstance(url, str) and _is_github_download_url(url.strip()):
        return url.strip()
    return (
        f"{GITHUB_WEB_BASE}/{repo}/releases/download/"
        f"{urllib.parse.quote(tag, safe='')}/{urllib.parse.quote(name, safe='')}"
    )


def _asset_sha256(asset: dict[str, Any]) -> str | None:
    digest = asset.get("digest")
    if not isinstance(digest, str):
        return None
    match = _SHA256_DIGEST_RE.fullmatch(digest.strip())
    return match.group(1).lower() if match is not None else None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _next_link(header: str | None) -> str | None:
    if not header:
        return None
    for part in header.split(","):
        match = re.search(r'<([^>]+)>\s*;\s*rel="next"', part)
        if match is not None:
            return match.group(1)
    return None


class GitHubReleasesClient:
    """Read release metadata and download assets from a GitHub repository."""

    def __init__(
        self,
        repo: str = DEFAULT_GITHUB_REPO,
        *,
        token: str | None = None,
        timeout: float = 10.0,
        download_timeout: float = 120.0,
        api_base: str = GITHUB_API_BASE,
    ) -> None:
        cleaned = repo.strip().strip("/")
        if cleaned.count("/") != 1 or not all(cleaned.split("/")):
            raise ValueError("GitHub repo must look like 'owner/name'")
        self.repo = cleaned
        raw_token = (
            token
            if token is not None
            else os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        )
        self.token = raw_token.strip() if isinstance(raw_token, str) else ""
        self.timeout = timeout
        self.download_timeout = download_timeout
        self.api_base = api_base.rstrip("/")
        self._etag: str | None = None
        self._releases: list[dict[str, Any]] | None = None

    def _headers(self, accept: str, url: str | None = None) -> dict[str, str]:
        headers = {
            "Accept": accept,
            "User-Agent": USER_AGENT,
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.token and (
            url is None
            or _is_github_api_url(url, self.api_base)
            or _is_github_download_url(url)
        ):
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    @staticmethod
    def _http_error_message(exc: urllib.error.HTTPError, prefix: str) -> str:
        detail = ""
        try:
            payload = json.loads(exc.read().decode("utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("message"), str):
                detail = " ".join(payload["message"].split())[:160]
        except Exception:
            detail = ""
        suffix = f": {detail}" if detail else ""
        return f"{prefix} ({exc.code}){suffix}"

    def fetch_releases(self) -> list[dict[str, Any]]:
        """Return all releases, following pagination and using HTTP ETags."""

        url: str | None = (
            f"{self.api_base}/repos/{self.repo}/releases?per_page=100"
        )
        releases: list[dict[str, Any]] = []
        first = True
        etag = self._etag
        while url:
            if not _is_github_api_url(url, self.api_base):
                raise ReleaseSourceError(
                    "GitHub releases pagination pointed to an untrusted URL."
                )
            headers = self._headers("application/vnd.github+json", url)
            if first and self._etag:
                headers["If-None-Match"] = self._etag
            request = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(
                    request, timeout=self.timeout
                ) as response:
                    body = response.read()
                    next_url = _next_link(response.headers.get("Link"))
                    if first:
                        etag = response.headers.get("ETag") or self._etag
            except urllib.error.HTTPError as exc:
                if first and exc.code == 304 and self._releases is not None:
                    return self._releases
                raise ReleaseSourceError(
                    self._http_error_message(
                        exc, "GitHub releases request failed"
                    )
                ) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                reason = getattr(exc, "reason", exc)
                raise ReleaseSourceError(
                    f"Could not reach GitHub releases: {reason}"
                ) from exc
            try:
                data = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise ReleaseSourceError(
                    "GitHub releases response was not valid JSON."
                ) from exc
            if not isinstance(data, list):
                raise ReleaseSourceError(
                    "GitHub releases response was not a list."
                )
            releases.extend(item for item in data if isinstance(item, dict))
            first = False
            url = next_url
        self._etag = etag
        self._releases = releases
        return releases

    def fetch_json(self, url: str) -> Any:
        if not _is_github_download_url(url):
            raise ReleaseSourceError(
                "Refusing to fetch release metadata from an untrusted URL."
            )
        opener = urllib.request.build_opener(_SafeGitHubRedirectHandler())
        request = urllib.request.Request(
            url, headers=self._headers("application/vnd.github+json", url)
        )
        try:
            with opener.open(request, timeout=self.timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            raise ReleaseSourceError(
                self._http_error_message(exc, "Could not fetch release metadata")
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise ReleaseSourceError(
                f"Could not fetch release metadata: {reason}"
            ) from exc
        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ReleaseSourceError(
                "Release metadata was not valid JSON."
            ) from exc

    def download_asset(self, url: str, destination: Path) -> None:
        if not _is_github_download_url(url):
            raise ReleaseSourceError(
                "Refusing to download a model from an untrusted URL."
            )
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp_path = destination.with_name(
            f"{destination.name}.{uuid.uuid4().hex[:8]}.part"
        )
        opener = urllib.request.build_opener(_SafeGitHubRedirectHandler())
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/octet-stream",
                "User-Agent": USER_AGENT,
                "Authorization": f"Bearer {self.token}",
            }
            if self.token
            else {
                "Accept": "application/octet-stream",
                "User-Agent": USER_AGENT,
            },
        )
        try:
            with opener.open(
                request, timeout=self.download_timeout
            ) as response, temp_path.open("wb") as handle:
                while True:
                    chunk = response.read(64 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
            os.replace(temp_path, destination)
        except urllib.error.HTTPError as exc:
            raise ReleaseSourceError(
                self._http_error_message(exc, "Model download failed")
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise ReleaseSourceError(f"Model download failed: {reason}") from exc
        finally:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass


@dataclass(frozen=True)
class RemoteModel:
    """A PPO model asset hosted in a GitHub release."""

    release_tag: str
    asset_name: str
    download_url: str
    cache_path: Path
    fingerprint: str
    size: int | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class ModelSpec:
    """A public model description plus its remote/local model location."""

    public: dict[str, Any]
    path: Path | None = None
    remote: RemoteModel | None = None


def _pretty_model_name(stem: str) -> str:
    tokens = [token for token in re.split(r"[_\-\s]+", stem.strip()) if token]
    if not tokens:
        return "PPO Model"
    pretty: list[str] = []
    for token in tokens:
        low = token.lower()
        if low in {"ppo", "ai", "rl"}:
            pretty.append(low.upper())
        elif low in {"poka", "kadi"}:
            pretty.append(low.capitalize())
        elif token.isdigit():
            pretty.append(token)
        else:
            pretty.append(token[:1].upper() + token[1:])
    return " ".join(pretty)


class ModelRegistry:
    """Built-in bots plus PPO assets discovered from GitHub releases."""

    def __init__(
        self,
        releases_client: Any | None = None,
        *,
        github_repo: str | None = None,
        cache_dir: Path | str | None = None,
        catalog_ttl: float = DEFAULT_CATALOG_TTL,
        root: Path | str | None = None,
    ) -> None:
        self.root = Path(root).resolve() if root is not None else ROOT
        self.releases_client = releases_client or GitHubReleasesClient(
            github_repo or DEFAULT_GITHUB_REPO
        )
        if cache_dir is None:
            self.cache_dir = _default_cache_dir()
        else:
            candidate = Path(cache_dir).expanduser()
            self.cache_dir = (
                candidate if candidate.is_absolute() else self.root / candidate
            ).resolve()
        self.catalog_ttl = catalog_ttl
        self._catalog_lock = threading.RLock()
        self._specs: list[ModelSpec] | None = None
        self._catalog_time = 0.0
        self._catalog_error: str | None = None
        self._metadata_cache: dict[tuple[str, str], dict[str, Any]] = {}

    @property
    def repo(self) -> str:
        return str(
            getattr(self.releases_client, "repo", None) or DEFAULT_GITHUB_REPO
        )

    @property
    def catalog_error(self) -> str | None:
        return self._catalog_error

    def _refresh_specs(self) -> list[ModelSpec]:
        now = time.monotonic()
        with self._catalog_lock:
            if (
                self._specs is not None
                and now - self._catalog_time < self.catalog_ttl
            ):
                return self._specs
            try:
                releases = self.releases_client.fetch_releases()
                specs = self._parse_releases(releases)
            except Exception as exc:
                detail = " ".join(str(exc).split())[:240] or type(exc).__name__
                self._catalog_error = detail
                if self._specs is None:
                    self._specs = []
                self._catalog_time = now
                LOGGER.warning(
                    "Could not fetch GitHub releases for %s: %s",
                    self.repo,
                    detail,
                )
                return self._specs
            self._specs = specs
            self._catalog_time = now
            self._catalog_error = None
            return specs

    def _parse_releases(self, releases: Any) -> list[ModelSpec]:
        if not isinstance(releases, list):
            raise ReleaseSourceError("GitHub releases response must be a list.")
        valid = [
            release
            for release in releases
            if isinstance(release, dict)
            and not release.get("draft")
            and isinstance(release.get("tag_name"), str)
            and release["tag_name"].strip()
        ]
        # Newest releases first, regardless of the order the API returned.
        valid.sort(key=_release_sort_key, reverse=True)
        specs: list[ModelSpec] = []
        for release in valid:
            tag = release["tag_name"].strip()
            raw_assets = release.get("assets")
            assets = (
                [asset for asset in raw_assets if isinstance(asset, dict)]
                if isinstance(raw_assets, list)
                else []
            )
            by_name = {
                asset["name"]: asset
                for asset in assets
                if isinstance(asset.get("name"), str) and asset["name"]
            }
            zip_assets = sorted(
                (
                    asset
                    for asset in assets
                    if isinstance(asset.get("name"), str)
                    and asset["name"]
                    and not asset["name"].startswith(".")
                    and "/" not in asset["name"]
                    and "\\" not in asset["name"]
                    and asset["name"].lower().endswith(".zip")
                    and asset.get("state") in (None, "uploaded")
                ),
                key=lambda asset: asset["name"].lower(),
            )
            for asset in zip_assets:
                name = asset["name"]
                stem = name[:-4]
                meta: dict[str, Any] = {}
                sidecar = by_name.get(f"{stem}.json")
                if sidecar is not None:
                    meta = self._sidecar_metadata(
                        sidecar, self.repo, tag, f"{stem}.json"
                    )
                download_url = _asset_download_url(asset, self.repo, tag, name)
                cache_path = self._cache_path(tag, name)
                fingerprint = _asset_fingerprint(asset)
                raw_size = asset.get("size")
                size = (
                    raw_size
                    if isinstance(raw_size, int)
                    and not isinstance(raw_size, bool)
                    and raw_size > 0
                    else None
                )
                specs.append(
                    ModelSpec(
                        public=self._describe_ppo(
                            tag, name, stem, download_url, meta
                        ),
                        path=cache_path,
                        remote=RemoteModel(
                            release_tag=tag,
                            asset_name=name,
                            download_url=download_url,
                            cache_path=cache_path,
                            fingerprint=fingerprint,
                            size=size,
                            sha256=_asset_sha256(asset),
                        ),
                    )
                )
        return specs

    def _cache_path(self, tag: str, asset_name: str) -> Path:
        tag_slug = _safe_cache_name(tag, "release")
        tag_hash = hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8]
        asset_slug = _safe_cache_name(asset_name, "model.zip")
        if not asset_slug.lower().endswith(".zip"):
            asset_slug += ".zip"
        return (
            self.cache_dir / f"{tag_slug}-{tag_hash}" / asset_slug
        ).resolve()

    def _sidecar_metadata(
        self,
        asset: dict[str, Any],
        repo: str | None = None,
        tag: str | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        fetcher = getattr(self.releases_client, "fetch_json", None)
        if fetcher is None:
            return {}
        if repo is None or tag is None or name is None:
            url = asset.get("browser_download_url")
            if not isinstance(url, str) or not _is_github_download_url(url):
                return {}
        else:
            url = _asset_download_url(asset, repo, tag, name)
        key = (url, _asset_fingerprint(asset))
        cached = self._metadata_cache.get(key)
        if cached is not None:
            return dict(cached)
        try:
            loaded = fetcher(url)
        except Exception:
            loaded = None
        meta = loaded if isinstance(loaded, dict) else {}
        self._metadata_cache[key] = meta
        return dict(meta)

    def _describe_ppo(
        self,
        tag: str,
        asset_name: str,
        stem: str,
        download_url: str,
        meta: dict[str, Any],
    ) -> dict[str, Any]:
        parts: list[str] = ["MaskablePPO policy"]
        players = meta.get("players")
        if isinstance(players, int) and not isinstance(players, bool):
            parts.append(f"{players} players")
        steps = meta.get("trained_timesteps") or meta.get("timesteps")
        if (
            isinstance(steps, (int, float))
            and not isinstance(steps, bool)
            and steps > 0
        ):
            parts.append(f"{int(steps):,} steps")
        opponent = meta.get("opponent")
        if isinstance(opponent, str) and opponent:
            parts.append(f"vs {opponent}")
        parts.append(f"release {tag}")

        return {
            "id": f"ppo:{tag}/{stem}",
            "name": _pretty_model_name(stem),
            "kind": "ppo",
            "tagline": "Trained PPO policy",
            "description": " · ".join(parts),
            "glyph": "AI",
            "tone": "ppo",
            "short_name": "PPO",
            "file": asset_name,
            "release": tag,
            "download_url": download_url,
        }

    def list_models(self) -> list[dict[str, Any]]:
        models = [dict(model) for model in _BUILTIN_MODELS]
        models.extend(dict(spec.public) for spec in self._refresh_specs())
        return models

    def resolve(self, model_id: str) -> ModelSpec:
        for model in _BUILTIN_MODELS:
            if model["id"] == model_id:
                return ModelSpec(public=dict(model), path=None)
        for spec in self._refresh_specs():
            if spec.public["id"] == model_id:
                return spec
        raise ServiceError(
            404,
            "unknown_model",
            "That opponent model is not available. Pick another model and try again.",
        )


def _default_ppo_loader(path: Path, device: str) -> Any:
    try:
        from sb3_contrib import MaskablePPO
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ServiceError(
            503,
            "ppo_unavailable",
            "Trained PPO models need stable-baselines3 and sb3-contrib "
            "installed in this Python environment.",
        ) from exc
    return MaskablePPO.load(str(path), device=device)


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------


@dataclass
class GameSession:
    id: str
    seed: int
    model: dict[str, Any]
    state: GameState
    rng: random.Random
    opponents: list[Opponent | None]
    roles: dict[int, str]
    glyphs: dict[int, str]
    tones: dict[int, str]
    log: list[dict[str, Any]] = field(default_factory=list)
    seq: int = 0
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class GameService:
    """Thread-safe game sessions and API payload builders."""

    def __init__(
        self,
        *,
        github_repo: str | None = None,
        cache_dir: Path | str | None = None,
        device: str = "auto",
        ppo_loader: Callable[[Path, str], Any] | None = None,
        releases_client: Any | None = None,
        catalog_ttl: float = DEFAULT_CATALOG_TTL,
        session_limit: int = 200,
        session_ttl: float = 6 * 60 * 60,
        root: Path | str | None = None,
    ) -> None:
        self.registry = ModelRegistry(
            releases_client,
            github_repo=github_repo,
            cache_dir=cache_dir,
            catalog_ttl=catalog_ttl,
            root=root,
        )
        self.device = device
        self._ppo_loader = ppo_loader or _default_ppo_loader
        self._ppo_cache: dict[Path, tuple[int, Any]] = {}
        self._sessions: OrderedDict[str, GameSession] = OrderedDict()
        self._session_limit = session_limit
        self._session_ttl = session_ttl
        self._lock = threading.RLock()

    # -- public API -----------------------------------------------------

    def models_payload(self) -> dict[str, Any]:
        with self._lock:
            models = self.registry.list_models()
            catalog_error = self.registry.catalog_error
        return {
            "models": models,
            "default_model": DEFAULT_MODEL,
            "opponent_options": list(range(MIN_OPPONENTS, MAX_OPPONENTS + 1)),
            "players_options": [2, 3, 4],
            "seed_range": {"min": 0, "max": MAX_SEED},
            "has_ppo": any(model["kind"] == "ppo" for model in models),
            "models_repo": self.registry.repo,
            "models_source": "github_releases",
            "models_error": catalog_error,
        }

    def create_game(self, payload: Any) -> dict[str, Any]:
        model_id, opponent_count, seed = self._parse_create(payload)
        with self._lock:
            spec = self.registry.resolve(model_id)
            seed_value = (
                seed if seed is not None else secrets.randbelow(1_000_000)
            )
            rng = random.Random(seed_value)
            # Build opponents first so a broken PPO file fails before a game
            # is allocated or stored.
            opponents, roles, glyphs, tones = self._make_opponents(
                spec, opponent_count, rng
            )
            state = new_game(opponent_count + 1, rng)
            session = GameSession(
                id=secrets.token_urlsafe(18),
                seed=seed_value,
                model=_model_summary(spec.public),
                state=state,
                rng=rng,
                opponents=opponents,
                roles=roles,
                glyphs=glyphs,
                tones=tones,
            )
            try:
                self._advance_bots(session, events=None)
            except ServiceError:
                raise
            except Exception as exc:  # pragma: no cover - defensive
                LOGGER.exception("Failed to start game")
                raise ServiceError(
                    500,
                    "game_start_failed",
                    "The table could not be set up. Please try again.",
                ) from exc
            self._store_session(session)
            return self._snapshot(session)

    def get_game(self, game_id: str) -> dict[str, Any]:
        with self._lock:
            session = self._get_session(game_id)
            session.last_active = time.time()
            return self._snapshot(session)

    def apply_action(
        self, game_id: str, payload: Any
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        action = self._parse_action(payload)
        with self._lock:
            session = self._get_session(game_id)
            state = session.state
            if state.is_over:
                raise ServiceError(
                    409,
                    "game_over",
                    "This round is already over. Start a new game.",
                )
            if state.current_player != HUMAN_SEAT:  # pragma: no cover
                raise ServiceError(
                    409,
                    "not_your_turn",
                    "It is not your turn yet.",
                )

            mask = action_mask(state)
            if not 0 <= action < len(mask) or not bool(mask[action]):
                raise ServiceError(
                    400,
                    "illegal_action",
                    "That move is not legal right now.",
                )

            move = index_to_move(action)
            backup_state = state.copy()
            backup_rng = session.rng.getstate()
            backup_log_len = len(session.log)
            backup_seq = session.seq

            events: list[dict[str, Any]] = []
            try:
                self._apply_and_log(
                    session, HUMAN_SEAT, move, action, events
                )
                self._advance_bots(session, events)
                snapshot = self._snapshot(session)
            except Exception as exc:
                # Leave the table exactly as it was before the failed request.
                session.state = backup_state
                session.rng.setstate(backup_rng)
                del session.log[backup_log_len:]
                session.seq = backup_seq
                if isinstance(exc, ServiceError):
                    raise
                LOGGER.exception("Failed to resolve move")
                raise ServiceError(
                    500,
                    "move_failed",
                    "Something went wrong while resolving that move. "
                    "Please try again.",
                ) from exc

            session.last_active = time.time()
            return snapshot, events

    # -- validation -----------------------------------------------------

    @staticmethod
    def _parse_create(payload: Any) -> tuple[str, int, int | None]:
        if not isinstance(payload, dict):
            raise ServiceError(
                400, "invalid_request", "Request body must be a JSON object."
            )
        model_id = payload.get("model_id", DEFAULT_MODEL)
        if not isinstance(model_id, str) or not model_id.strip():
            raise ServiceError(
                400,
                "invalid_model",
                "Choose an opponent model by its id.",
            )
        opponents = payload.get("opponents", 1)
        if isinstance(opponents, bool) or not isinstance(opponents, int):
            raise ServiceError(
                400,
                "invalid_opponents",
                "Opponents must be a whole number from 1 to 3.",
            )
        if not MIN_OPPONENTS <= opponents <= MAX_OPPONENTS:
            raise ServiceError(
                400,
                "invalid_opponents",
                "Choose between 1 and 3 opponents (2 to 4 players).",
            )
        seed = payload.get("seed")
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ServiceError(
                    400,
                    "invalid_seed",
                    "Seed must be a whole number, or left blank.",
                )
            if not 0 <= seed <= MAX_SEED:
                raise ServiceError(
                    400,
                    "invalid_seed",
                    f"Seed must be between 0 and {MAX_SEED:_}.",
                )
        return model_id.strip(), opponents, seed

    @staticmethod
    def _parse_action(payload: Any) -> int:
        if not isinstance(payload, dict):
            raise ServiceError(
                400, "invalid_request", "Request body must be a JSON object."
            )
        action = payload.get("action")
        if isinstance(action, bool) or not isinstance(action, int):
            raise ServiceError(
                400,
                "invalid_action",
                "Move must include an integer action.",
            )
        return action

    # -- sessions -------------------------------------------------------

    def _store_session(self, session: GameSession) -> None:
        now = time.time()
        expired = [
            game_id
            for game_id, existing in self._sessions.items()
            if now - existing.last_active > self._session_ttl
        ]
        for game_id in expired:
            self._sessions.pop(game_id, None)
        while len(self._sessions) >= self._session_limit:
            self._sessions.popitem(last=False)
        self._sessions[session.id] = session

    def _get_session(self, game_id: str) -> GameSession:
        session = self._sessions.get(game_id)
        if session is None:
            raise ServiceError(
                404,
                "game_not_found",
                "That table has closed or never existed. Start a new game.",
            )
        if time.time() - session.last_active > self._session_ttl:
            self._sessions.pop(game_id, None)
            raise ServiceError(
                404,
                "game_not_found",
                "That table has closed. Start a new game.",
            )
        self._sessions.move_to_end(game_id)
        return session

    # -- opponents ------------------------------------------------------

    @staticmethod
    def _cache_record_matches(path: Path, fingerprint: str) -> bool:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return isinstance(payload, dict) and payload.get("fingerprint") == fingerprint

    def _ensure_local_model(self, spec: ModelSpec) -> Path:
        if spec.remote is None:
            if spec.path is None:
                raise ServiceError(
                    404,
                    "model_missing",
                    "That trained model file is not available. Pick another model.",
                )
            return spec.path
        remote = spec.remote
        target = remote.cache_path
        record_path = target.with_name(f"{target.name}.source.json")
        try:
            already_cached = (
                target.is_file()
                and target.stat().st_size > 0
                and self._cache_record_matches(record_path, remote.fingerprint)
            )
        except OSError:
            already_cached = False
        if already_cached:
            return target
        try:
            self.registry.releases_client.download_asset(
                remote.download_url, target
            )
        except Exception as exc:
            detail = " ".join(str(exc).split())[:200] or type(exc).__name__
            raise ServiceError(
                502,
                "model_download_failed",
                f"Couldn't download PPO model '{remote.asset_name}' from "
                f"release '{remote.release_tag}': {detail}",
            ) from exc
        try:
            downloaded = target.is_file() and target.stat().st_size > 0
        except OSError:
            downloaded = False
        if not downloaded:
            raise ServiceError(
                502,
                "model_download_failed",
                f"Downloaded PPO model '{remote.asset_name}' was empty.",
            )
        if remote.sha256 is not None:
            try:
                actual_sha256 = _file_sha256(target)
            except OSError as exc:
                target.unlink(missing_ok=True)
                raise ServiceError(
                    502,
                    "model_download_failed",
                    f"Couldn't verify downloaded PPO model "
                    f"'{remote.asset_name}': {exc}",
                ) from exc
            if actual_sha256 != remote.sha256:
                target.unlink(missing_ok=True)
                raise ServiceError(
                    502,
                    "model_download_failed",
                    f"Downloaded PPO model '{remote.asset_name}' failed its "
                    "integrity check.",
                )
        record = {
            "release": remote.release_tag,
            "asset": remote.asset_name,
            "url": remote.download_url,
            "fingerprint": remote.fingerprint,
        }
        try:
            record_path.write_text(json.dumps(record), encoding="utf-8")
        except OSError:
            pass
        return target

    def _get_ppo_model(self, spec: ModelSpec) -> Any:
        path = self._ensure_local_model(spec)
        try:
            mtime = path.stat().st_mtime_ns
        except OSError as exc:
            raise ServiceError(
                404,
                "model_missing",
                "That trained model file is no longer in the model cache.",
            ) from exc
        cached = self._ppo_cache.get(path)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        try:
            model = self._ppo_loader(path, self.device)
        except ServiceError:
            raise
        except ImportError as exc:
            raise ServiceError(
                503,
                "ppo_unavailable",
                "Trained PPO models need stable-baselines3 and "
                "sb3-contrib installed in this Python environment.",
            ) from exc
        except Exception as exc:
            first_line = " ".join(str(exc).split())[:240]
            detail = first_line or type(exc).__name__
            display_name = (
                spec.remote.asset_name
                if spec.remote is not None
                else path.name
            )
            raise ServiceError(
                422,
                "model_load_failed",
                f"Couldn't load PPO model '{display_name}': {detail}",
            ) from exc
        self._ppo_cache[path] = (mtime, model)
        return model

    def _make_opponents(
        self,
        spec: ModelSpec,
        opponent_count: int,
        rng: random.Random,
    ) -> tuple[
        list[Opponent | None],
        dict[int, str],
        dict[int, str],
        dict[int, str],
    ]:
        opponents: list[Opponent | None] = [None] * (opponent_count + 1)
        roles: dict[int, str] = {}
        glyphs: dict[int, str] = {}
        tones: dict[int, str] = {}

        model = spec.public
        if model["kind"] == "ppo":
            ppo_model = self._get_ppo_model(spec)
            for seat in range(1, opponent_count + 1):
                opponents[seat] = PpoOpponent(ppo_model, model["name"])
                roles[seat] = "PPO"
                glyphs[seat] = "AI"
                tones[seat] = "ppo"
        elif model["id"] == "mixed":
            for seat in range(1, opponent_count + 1):
                if rng.random() < 0.75:
                    opponents[seat] = HeuristicOpponent()
                    roles[seat] = "Heuristic"
                    glyphs[seat] = "H"
                    tones[seat] = "heuristic"
                else:
                    opponents[seat] = RandomOpponent()
                    roles[seat] = "Random"
                    glyphs[seat] = "R"
                    tones[seat] = "random"
        elif model["id"] == "random":
            for seat in range(1, opponent_count + 1):
                opponents[seat] = RandomOpponent()
                roles[seat] = "Random"
                glyphs[seat] = "R"
                tones[seat] = "random"
        else:
            for seat in range(1, opponent_count + 1):
                opponents[seat] = HeuristicOpponent()
                roles[seat] = "Heuristic"
                glyphs[seat] = "H"
                tones[seat] = "heuristic"

        return opponents, roles, glyphs, tones

    def _advance_bots(
        self,
        session: GameSession,
        events: list[dict[str, Any]] | None,
    ) -> None:
        state = session.state
        while not state.is_over and state.current_player != HUMAN_SEAT:
            seat = state.current_player
            opponent = session.opponents[seat]
            if opponent is None:  # pragma: no cover - defensive
                raise RuntimeError(f"Missing opponent for seat {seat}")
            try:
                move = opponent.choose_move(state, session.rng)
            except ServiceError:
                raise
            except Exception as exc:
                LOGGER.exception("Opponent at seat %s failed", seat)
                detail = " ".join(str(exc).split())[:160]
                suffix = f" ({detail})" if detail else ""
                raise ServiceError(
                    500,
                    "bot_failed",
                    f"Opponent {_seat_name(seat)} couldn't choose a move"
                    f"{suffix}. Please start a new game.",
                ) from exc
            if move not in legal_moves(state):
                raise RuntimeError(
                    f"Opponent chose illegal move: {describe_move(move)}"
                )
            self._apply_and_log(
                session, seat, move, move_to_index(move), events
            )

    def _apply_and_log(
        self,
        session: GameSession,
        seat: int,
        move: Move,
        action_index: int,
        events: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        state = session.state
        phase_before = state.phase
        penalty_before = state.penalty_total
        turn_penalty_added_before = state.turn_penalty_added
        hand_before = len(state.hands[seat])

        # Only the rules engine decides legality and applies effects.
        apply_move(state, move, session.rng, validate=True)

        card_json: dict[str, Any] | None = None
        suit_json: dict[str, Any] | None = None
        pick_count: int | None = None
        who = _seat_name(seat)

        if isinstance(move, PlayCard):
            kind = "play"
            card_json = _card_json(move.card)
            text = f"{who} played {card_json['display']}"
        elif isinstance(move, PlayAce):
            card_json = _card_json(move.card)
            if move.declared_suit is None:
                kind = "nullify"
                text = (
                    f"{who} wiped out a {penalty_before}-card penalty with "
                    f"{card_json['display']}"
                )
            else:
                kind = "ace_suit"
                suit_json = _suit_json(move.declared_suit)
                text = (
                    f"{who} played {card_json['display']} and called "
                    f"{suit_json['name']} {suit_json['symbol']}"
                )
        elif isinstance(move, EndTurn):
            kind = "end_turn"
            if (
                phase_before is Phase.PENALTY
                and turn_penalty_added_before
            ):
                text = (
                    f"{who} passed a {penalty_before}-card penalty onward"
                )
            else:
                text = f"{who} ended the turn"
        elif isinstance(move, Pick):
            kind = "pick"
            pick_count = len(state.hands[seat]) - hand_before
            plural = "" if pick_count == 1 else "s"
            text = f"{who} picked up {pick_count} card{plural}"
        else:  # pragma: no cover - defensive
            raise TypeError(f"Unknown move type: {type(move)!r}")

        session.seq += 1
        event: dict[str, Any] = {
            "seq": session.seq,
            "player": seat,
            "action": int(action_index),
            "kind": kind,
            "card": card_json,
            "suit": suit_json,
            "pick_count": pick_count,
            "penalty_before": (
                penalty_before if kind == "nullify" else None
            ),
            "text": text,
            "view": self._view(state),
        }
        session.log.append(event)
        if events is not None:
            events.append(event)
        return event

    # -- payload builders ----------------------------------------------

    def _players_payload(self, session: GameSession) -> list[dict[str, Any]]:
        state = session.state
        players: list[dict[str, Any]] = [
            {
                "seat": HUMAN_SEAT,
                "name": _seat_name(HUMAN_SEAT),
                "role": "Human",
                "glyph": "YOU",
                "tone": "human",
                "hand_size": len(state.hands[HUMAN_SEAT]),
                "is_human": True,
            }
        ]
        for seat in range(1, state.num_players):
            players.append(
                {
                    "seat": seat,
                    "name": _seat_name(seat),
                    "role": session.roles[seat],
                    "glyph": session.glyphs[seat],
                    "tone": session.tones[seat],
                    "hand_size": len(state.hands[seat]),
                    "is_human": False,
                }
            )
        return players

    @staticmethod
    def _legal_move_payloads(state: GameState) -> list[dict[str, Any]]:
        if state.is_over:
            return []
        payloads: list[dict[str, Any]] = []
        for move in legal_moves(state):
            action = move_to_index(move)
            base: dict[str, Any] = {
                "action": int(action),
                "description": describe_move(move),
            }
            if isinstance(move, PlayCard):
                card = _card_json(move.card)
                payloads.append(
                    {
                        **base,
                        "type": "play",
                        "card": card,
                        "label": f"Play {card['display']}",
                    }
                )
            elif isinstance(move, PlayAce):
                card = _card_json(move.card)
                if move.declared_suit is None:
                    payloads.append(
                        {
                            **base,
                            "type": "nullify",
                            "card": card,
                            "label": f"Nullify with {card['display']}",
                        }
                    )
                else:
                    suit = _suit_json(move.declared_suit)
                    payloads.append(
                        {
                            **base,
                            "type": "ace_suit",
                            "card": card,
                            "suit": suit,
                            "label": (
                                f"Call {suit['name']} {suit['symbol']}"
                            ),
                        }
                    )
            elif isinstance(move, EndTurn):
                payloads.append(
                    {**base, "type": "end_turn", "label": "End turn"}
                )
            elif isinstance(move, Pick):
                # Display-only label; the actual number drawn is decided by
                # rules.py and reported by the resulting pick event.
                amount = 1
                if (
                    state.phase in (Phase.PENALTY, Phase.CARD_LESS)
                    and state.penalty_total > 0
                ):
                    amount = state.penalty_total
                plural = "" if amount == 1 else "s"
                payloads.append(
                    {
                        **base,
                        "type": "pick",
                        "label": f"Pick {amount} card{plural}",
                        "pick_count": amount,
                    }
                )
            else:  # pragma: no cover - defensive
                raise TypeError(f"Unknown move type: {type(move)!r}")
        return payloads

    @staticmethod
    def _prompt_for(state: GameState) -> str:
        if state.is_over:
            return "Round complete."
        phase = state.phase
        if phase is Phase.CARD_LESS:
            if state.penalty_total > 0:
                return (
                    "Your hand is empty, but the last card wasn't normal. "
                    f"Pick up the {state.penalty_total}-card penalty to get "
                    "back in."
                )
            return (
                "Your hand is empty, but the last card wasn't normal. "
                "Pick up one card to get back in."
            )
        if phase is Phase.PENALTY:
            if state.turn_penalty_added:
                return (
                    "Add another matching penalty card, or end your turn to "
                    f"pass the {state.penalty_total}-card penalty on."
                )
            return (
                f"You're facing a {state.penalty_total}-card penalty. Add a "
                "matching 2, 3 or Joker, wipe it out with an Ace, or pick up "
                "the cards."
            )
        if phase is Phase.QUESTION_Q:
            question = state.question
            assert question is not None
            symbol = question.last_q_suit.symbol if question.last_q_suit else ""
            return (
                "Question! Chain another Q, play an 8"
                f"{symbol} to switch to 8s, or answer with a normal "
                f"{symbol} card — or pick one card."
            )
        if phase is Phase.QUESTION_8:
            question = state.question
            assert question is not None
            symbol = question.last_question_suit.symbol
            return (
                "Still a question — chain another 8, switch to a matching Q"
                f"{symbol}, or answer with a normal {symbol} card. Can't "
                "answer? Pick one card."
            )
        if phase is Phase.ANSWER:
            question = state.question
            assert question is not None and question.answer_rank is not None
            rank = question.answer_rank.value
            return f"Answer started with {rank}. Add more {rank}s or end your turn."
        if phase is Phase.J_CHAIN:
            return (
                "You played a Jack — chain another Jack to skip more players, "
                "or end your turn."
            )
        if phase is Phase.K_CHAIN:
            return (
                "You played a King — chain another King to reverse again, or "
                "end your turn."
            )

        # Phase.NORMAL
        if state.turn_cards_played > 0:
            return "Keep the chain going with a matching card, or end your turn."
        if state.active_suit is not None and state.active_rank is not None:
            symbol = state.active_suit.symbol
            name = _SUIT_NAMES[state.active_suit]
            return (
                f"Lead with a card matching {state.active_rank.value} or "
                f"{name} {symbol}, play an Ace to call any suit, or pick a card."
            )
        if state.active_color is not None:
            color = state.active_color.value
            return (
                f"The top card is a {color} Joker — play any {color} card or "
                "an Ace to call a suit, or pick a card."
            )
        return "Play a matching card, or pick a card."  # pragma: no cover

    @staticmethod
    def _view(state: GameState) -> dict[str, Any]:
        question_json: dict[str, Any] | None = None
        if state.question is not None:
            question = state.question
            question_json = {
                "last_q_suit": (
                    question.last_q_suit.value
                    if question.last_q_suit is not None
                    else None
                ),
                "last_question_suit": question.last_question_suit.value,
                "last_question_suit_symbol": (
                    question.last_question_suit.symbol
                ),
                "last_question_rank": question.last_question_rank.value,
                "answer_rank": (
                    question.answer_rank.value
                    if question.answer_rank is not None
                    else None
                ),
            }
        return {
            "phase": state.phase.value,
            "current_player": state.current_player,
            "direction": state.direction,
            "top_card": _card_json(state.top_card),
            "draw_count": len(state.draw_pile),
            "discard_count": len(state.discard_pile),
            "active_suit": (
                state.active_suit.value
                if state.active_suit is not None
                else None
            ),
            "active_rank": (
                state.active_rank.value
                if state.active_rank is not None
                else None
            ),
            "active_color": (
                state.active_color.value
                if state.active_color is not None
                else None
            ),
            "active_label": state.active_label,
            "penalty_total": state.penalty_total,
            "turn_penalty_added": state.turn_penalty_added,
            "turn_cards_played": state.turn_cards_played,
            "turn_jumps": state.turn_jumps,
            "turn_reversals": state.turn_reversals,
            "question": question_json,
            "question_label": state.question_label,
            "hand_sizes": state.hand_sizes,
            "winner": state.winner,
            "is_draw": state.is_draw,
            "is_over": state.is_over,
            "move_count": state.move_count,
        }

    def _result(self, session: GameSession) -> dict[str, Any] | None:
        state = session.state
        if not state.is_over:
            return None
        if state.is_draw or state.winner is None:
            outcome = "draw"
            winner_name = None
        elif state.winner == HUMAN_SEAT:
            outcome = "win"
            winner_name = _seat_name(state.winner)
        else:
            outcome = "loss"
            winner_name = _seat_name(state.winner)
        return {
            "outcome": outcome,
            "winner": state.winner,
            "winner_name": winner_name,
            "is_draw": state.is_draw,
            "move_count": state.move_count,
            "hands": [
                [_card_json(card) for card in hand] for hand in state.hands
            ],
        }

    def _snapshot(self, session: GameSession) -> dict[str, Any]:
        state = session.state
        human_turn = (
            not state.is_over and state.current_player == HUMAN_SEAT
        )
        return {
            "game_id": session.id,
            "seed": session.seed,
            "status": "over" if state.is_over else "playing",
            "num_players": state.num_players,
            "model": session.model,
            "players": self._players_payload(session),
            "you": {
                "seat": HUMAN_SEAT,
                "hand": [
                    _card_json(card) for card in state.hands[HUMAN_SEAT]
                ],
                "legal_moves": (
                    self._legal_move_payloads(state) if human_turn else []
                ),
                "prompt": self._prompt_for(state),
            },
            "public": self._view(state),
            "log": list(session.log),
            "result": self._result(session),
        }


def _model_summary(model: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": model["id"],
        "name": model["name"],
        "kind": model["kind"],
        "tagline": model["tagline"],
        "glyph": model["glyph"],
        "tone": model["tone"],
        "short_name": model["short_name"],
    }
