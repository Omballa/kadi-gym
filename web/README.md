# Poka Web Table

An interactive, browser-based platform for playing Poka. This folder is
self-contained and sits alongside the rules engine; it does not change
`RULES.md`, `QUESTIONS.md`, or any engine module.

- Choose an **opponent model**: Heuristic, Random, Mixed, or any trained
  MaskablePPO `.zip` hosted as a GitHub release asset (newest release first).
- Choose the **number of opponents**: 1, 2, or 3 (for 2–4 players total).
- Play with clickable cards, automatic bot turns, an Ace suit picker, penalty
  and question indicators, a move history, sound effects, and a result screen.

The backend uses only the Python standard library. The frontend is plain
HTML, CSS and JavaScript with no build step, no CDN, and no external assets.

---

## Run it

From the repository root, with the project virtual environment active:

```bash
source .venv/bin/activate
python web/server.py
```

Open **http://127.0.0.1:8000**.

No new packages are needed beyond the existing `requirements.txt`.
MaskablePPO is imported lazily, only when a trained PPO model is actually
selected.

### Server options

| Option | Default | Meaning |
| --- | --- | --- |
| `--host` | `127.0.0.1` | Interface to bind. Use `0.0.0.0` to expose on your LAN. Also reads `POKA_HOST`. |
| `--port` | `8000` | Port to listen on. Also reads `PORT`. |
| `--github-repo` | `Omballa/kadi-gym` | Repository whose GitHub releases host trained `.zip` models. Also reads `POKA_GITHUB_REPO`. |
| `--cache-dir` | `~/.cache/kadi-gym/models` | Folder where downloaded release models are cached. Also reads `POKA_MODEL_CACHE`. |
| `--device` | `auto` | Torch device for PPO inference (`cpu`, `cuda`, `auto`, ...). Also reads `POKA_DEVICE`. |
| `--quiet` | off | Suppress API request logging. |

Set `GITHUB_TOKEN` (or `GH_TOKEN`) to raise GitHub API rate limits or read
private release assets. The token stays on the server and is never sent to the
browser.

### Secrets and deployment

Copy [`.env.example`](../.env.example) to `.env` for local use, and set real
secrets in your hosting platform's environment/secret settings when deploying.
`web/server.py` loads `<repo>/.env` (or `$POKA_ENV_FILE`) on startup, but
**never overrides variables already present in the process environment**, so
deployment secrets always take precedence. `.env` and key files are ignored by
git and Docker; never commit them. For deployment:

- Set `GITHUB_TOKEN` only in server-side environment/secret settings, using a
  fine-grained, read-only token scoped to the model repository.
- Do not bake `.env` into a Docker image; pass secrets at runtime with
  `docker run --env-file .env ...` or your platform's secret manager.
- Terminate TLS at a reverse proxy/load balancer in front of the container.
- Restrict API access with the allowlists in `.env` / deployment env:
  - `POKA_ALLOWED_HOSTS=yourdomain.com,www.yourdomain.com` allows only those
    `Host` values and matching browser `Origin` hosts for `/api/*`.
  - `POKA_ALLOWED_ORIGINS=https://yourdomain.com` additionally pins exact
    browser origins (scheme + host + port).
  - `POKA_ALLOWED_IPS=203.0.113.10` (or CIDRs) enforces network-level client IP
    filtering. Behind a reverse proxy, also set `POKA_TRUSTED_PROXIES` to the
    proxy IP/CIDR so `X-Forwarded-For` is read only from trusted hops.
  - `/api/health` remains open so container/platform health checks keep working;
    requests without a configured allowlist are allowed (set at least
    `POKA_ALLOWED_HOSTS` and/or `POKA_ALLOWED_IPS` in production). Rejected API
    requests return `403 forbidden`.
- The server validates release download URLs to HTTPS GitHub hosts, only sends
  the token to GitHub hosts, strips `Authorization` across redirects, and
  verifies SHA-256 release asset digests when GitHub provides them.

The page works on desktop and mobile browsers. Games are held in server
memory for 6 hours (a rolling 200-session cap), and the active game id is kept
in `sessionStorage`, so refreshing the tab resumes your current hand. Leaving
the table or starting a new game clears it.

---

## Choosing models and opponents

### Built-in models

| Id | Name | Behaviour |
| --- | --- | --- |
| `heuristic` | Heuristic | Answers questions, stacks penalties, saves Aces for large penalties. |
| `random` | Random | Uniformly chooses from all legal moves. |
| `mixed` | Mixed | Each bot seat independently becomes Heuristic (75%) or Random (25%). |

### Trained MaskablePPO models (GitHub releases)

Trained models are hosted as assets on GitHub releases of
`Omballa/kadi-gym` (change this with `--github-repo` or `POKA_GITHUB_REPO`).
Publish a trained `.zip` with the GitHub CLI, for example:

```bash
python train.py --players 2 --opponent mixed --timesteps 500000 \
  --output models/poka_ppo

gh release create kadi_ppo_v1 models/poka_ppo.zip \
  --title "Kadi PPO Version 1.0" --notes "Initial release."
# Add another model to an existing release:
gh release upload kadi_ppo_v1 models/new_model.zip
```

The asset download URL has the form
`https://github.com/Omballa/kadi-gym/releases/download/kadi_ppo_v1/poka_ppo.zip`.
The web platform does not scan the local `models/` folder.

- `/api/models` lists every `.zip` asset from all non-draft releases,
  **newest release first** (ordered by release publish time). Within a release,
  assets are listed alphabetically.
- A model's public id is `ppo:<release-tag>/<asset-name-without-.zip>`, e.g.
  `ppo:kadi_ppo_v1/iter3_2p_league_ms2000_best`.
- Its name is made from the asset file name (`poka_ppo` → `Poka PPO`), and the
  description shows the release tag.
- Optional: upload a companion asset named `<asset-name>.json` (for example
  `poka_ppo.json`) to the same release with keys such as `players`,
  `opponent`, or `trained_timesteps` / `timesteps`; those details appear on the
  model card.
- Model archives are downloaded lazily on first use into the cache folder
  (`--cache-dir`, `$POKA_MODEL_CACHE`, or `~/.cache/kadi-gym/models`) and
  reused across games and server restarts. The release catalog is cached for
  60 seconds, so a newly published release appears after reloading the browser
  — no server restart needed.
- Inference uses the same observation encoder and action masks as training
  (`encode_observation`, `action_mask`, `index_to_move`) and selects actions
  with `deterministic=True`. Bots never see other hands or the draw-pile
  order.
- Loading is lazy and cached per process (keyed by the cached file's
  modification time). The first deal with a PPO model can take several seconds
  while the asset downloads and `sb3-contrib` / Torch are imported; the lobby
  shows a note when a PPO model is selected and the Deal button displays a
  spinner.
- If the release feed cannot be reached, the built-in bots still work and the
  lobby displays the reason. If an asset cannot be downloaded or loaded, the
  lobby shows the error and the game is not created.
- One model is used for all opponent seats. You always play as player `You`
  (seat 0); the first turn is chosen at random as the rules require.

### Game options

The collapsible **Game options** section takes an optional seed. Leaving it
blank gives a fresh random deal. Using the same model, opponent count and seed
replays the same deal and bot decisions. Seeds accept integers from `0` to
`2,147,483,647`.

---

## Playing at the table

- **Lifted cards** (gold outline) are legal right now. Click one to play it.
- A playable **Ace** on a normal lead opens the suit picker; choose any of the
  four suits. The Ace ends your turn.
- An **Ace while facing a penalty** has its own lifted card action and
  nullifies the whole penalty.
- Use the buttons above your hand to **Pick** or **End turn** (shown as
  **Pass the penalty** after adding a penalty card). When no card fits, the
  Pick button becomes the primary action.
- Clicking a card that is not legal gives a short explanation of what the
  current phase allows.
- The centre shows the draw/discard piles, the current **Target** (rank or
  suit, or a colour after a Joker), the **Penalty +N** badge, and question
  status.
- The **Move history** panel records every move with public information only.
  Click rule references or **Full rules** in the header/sidebar for the
  in-app rulebook.
- After the round ends, the result dialog shows the outcome, move count, final
  hands, **Play again** (same model and opponent count, fresh deal) and
  **Change setup**.
- **Sound** toggles short synthesised Web Audio effects; there are no audio
  files. The state is remembered in `localStorage`.
- The top-bar **New game** button returns to the lobby. Mid-round it asks for
  confirmation first.

The full rules remain in [`../RULES.md`](../RULES.md) and the approved rule
interpretations in [`../QUESTIONS.md`](../QUESTIONS.md). The engine is the
single source of truth: the web service only calls
`legal_moves()`, `apply_move()` and the existing encoders.

---

## Hidden information and safety

- The browser only receives the human hand, legal actions for the human, and
  public state (top card, active target, pile counts, hand sizes, penalties,
  phase, direction, question info, log of public moves).
- Opponents' cards and the draw-pile order never leave the server during play.
  All hands are revealed only in the final result payload after the game ends.
- Human moves are sent as action indices. The server checks them against
  `kadi.rules.legal_moves()` and rejects anything else with HTTP 400; illegal
  moves are never silently replaced.
- If a bot/model fails during turn resolution, the server rolls the session
  back to the state before that request and returns a clear error.
- All game randomness comes from `random.Random(seed)`. PPO inference is
  deterministic.
- Responses include `Content-Security-Policy`, `X-Content-Type-Options`,
  `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy` and
  `no-store`/`no-cache` headers. Static file serving is confined to
  `web/static/`, request bodies are capped at 64 KiB, and game ids use
  unguessable random tokens. `/api/*` (except `/api/health`) can be restricted
  to configured host/origin names and client IPs/CIDRs; invalid allowlist
  configuration fails at startup instead of silently disabling protection.
- Secret handling: `.env` files are excluded from git and Docker builds, local
  env loading never overrides deployment env vars, and the GitHub token is only
  attached to HTTPS GitHub requests (never cross-host redirects or the browser).

---

## JSON API

All endpoints are same-origin `/api/*` endpoints. Request and response bodies
are JSON. Errors use the shape
`{"error": {"code": "...", "message": "..."}}`.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness check. |
| `GET` | `/api/models` | Available models, defaults, opponent counts, seed range, and release-feed metadata (`models_repo`, `models_source`, `models_error`). |
| `POST` | `/api/games` | Create a game: `{"model_id": "heuristic", "opponents": 2, "seed": 42}` (`seed` optional; `opponents` 1–3). Returns `201` with the first snapshot, with bot turns already resolved until it is your turn or the game is over. |
| `GET` | `/api/games/{id}` | Current snapshot (used to resume after reload). |
| `POST` | `/api/games/{id}/moves` | Play a human move: `{"action": 17}`. Returns `{"snapshot": ..., "events": [...]}` after resolving the move and all following bot turns. |

Action indices use the existing 72-action encoding in `kadi/encoding.py`.
Snapshots have this shape:

```json
{
  "game_id": "…",
  "seed": 42,
  "status": "playing",
  "num_players": 3,
  "model": {"id": "heuristic", "name": "Heuristic", "kind": "builtin", "…": "…"},
  "players": [
    {"seat": 0, "name": "You", "role": "Human", "glyph": "YOU", "tone": "human", "hand_size": 4, "is_human": true},
    {"seat": 1, "name": "Bot 1", "role": "Heuristic", "glyph": "H", "tone": "heuristic", "hand_size": 4, "is_human": false}
  ],
  "you": {"seat": 0, "hand": ["…cards…"], "legal_moves": ["…actions…"], "prompt": "Lead with…"},
  "public": {"phase": "normal", "current_player": 0, "direction": 1, "top_card": {}, "active_suit": "hearts", "active_rank": "7", "hand_sizes": [4, 4], "penalty_total": 0, "question": null, "…": "…"},
  "log": ["…events…"],
  "result": null
}
```

Each entry in `events` (and `log`) contains `seq`, `player`, `action`,
`kind` (`play`, `ace_suit`, `nullify`, `end_turn`, `pick`), optional `card` /
`suit`, `pick_count`, `penalty_before`, `text`, and a public `view` of the
game after that move. The frontend replays these events with short delays so
bot turns are readable; the final `snapshot` is then applied.

Common error codes: `invalid_request`, `invalid_json`, `invalid_opponents`,
`invalid_seed`, `invalid_model`, `unknown_model`, `invalid_action`,
`illegal_action`, `game_not_found`, `game_over`, `model_load_failed`,
`model_download_failed`, `model_missing`, `ppo_unavailable`, `bot_failed`,
`move_failed`.

---

## Folder layout

```text
web/
  server.py            stdlib threaded HTTP server, static files, JSON routing
  game_service.py      GitHub release registry/downloader, PPO wrapper, sessions
  static/
    index.html         single-page app shell and modals
    tokens.css         DESIGN.md design tokens (room, felt, panels, accents, type)
    styles.css         custom responsive theme (felt table, cards, overlays)
    app.js             lobby, table, move handling, animation, sounds
    favicon.svg
    fonts/             self-hosted Bebas Neue and Rubik woff2 files + OFL licenses
  tests/
    test_web.py        API, validation, determinism, PPO-integration and static tests
  README.md            this file
```

Request flow:

1. `GameService.create_game()` resolves the model, builds bot opponents,
   calls `kadi.rules.new_game()`, and resolves any opening bot turns.
2. `POST /api/games/{id}/moves` validates the human action against
   `action_mask()` / `legal_moves()`, applies it with
   `apply_move(validate=True)`, then runs bots until control returns to the
   human or the round ends. Every applied move becomes a log event.
3. The browser receives the final snapshot plus the ordered new events,
   animates each event's public `view`, and then makes the final snapshot
   interactive.

---

## Tests

```bash
# Web-specific suite (fast, no real SB3 import required)
pytest web/tests -q

# Whole repository, including the 10,000-game fuzz test
pytest
```

`web/tests/test_web.py` covers:

- health/models endpoints and built-in metadata;
- GitHub release model discovery, newest-release ordering, download URLs,
  sidecar metadata, brief catalog caching, and graceful failure when the
  release feed is unreachable;
- snapshot shape, hidden-information boundaries, and opponent seat roles;
- playing moves, bot continuation, persisted log, and GET resume;
- full games to win and loss over HTTP, including game-over rejection and
  final hands;
- seeded determinism with Mixed models;
- request validation, malformed JSON, unknown games, illegal actions, and
  confirming failed moves leave the session untouched;
- PPO observation/mask wrapping and illegal-output rejection with fakes, lazy
  release download caching, model caching, distinct PPO seat labels, a clear
  `422` on a broken archive, and a clear `502` on a failed download;
- session eviction and TTL expiry;
- static HTML/CSS/JS/SVG serving, HEAD requests, CSP headers, path-traversal
  rejection, and no external URLs in the frontend assets.

The release client was also exercised against the real GitHub releases API:
`kadi_ppo_v1` / `iter3_2p_league_ms2000_best.zip` appeared at the expected
`releases/download` URL and was downloadable through the cache path.

---

## Design notes

- **No extra dependencies.** The original project approved only `gymnasium`,
  `numpy`, `pytest`, `stable-baselines3` and `sb3-contrib`. Instead of adding
  Flask/FastAPI/React, the server uses `http.server.ThreadingHTTPServer` and
  the UI is hand-written. `pytest` is only needed for the test suite.
- **Engine isolation.** `kadi/cards.py`, `kadi/state.py` and `kadi/rules.py`
  are untouched; the web service imports them and `kadi/encoding.py` /
  `kadi/opponents.py`.
- **Server-side sessions.** Game state and RNG live on the server. This keeps
  hidden information honest and makes reload recovery simple.
- **Readable bot turns.** The API resolves bot turns synchronously, but
  returns every event with its own public state so the UI can show the top
  card landing, hand counts changing, penalty badges updating, and the next
  bot thinking, at a comfortable pace. `prefers-reduced-motion` shortens these
  delays.
- **Accessibility and responsiveness.** Real buttons and radio inputs,
  labelled regions/dialogs, a focus trap in modals, Escape handling, ARIA live
  notices for moves/toasts, focus-visible rings, and a compact mobile table
  layout that keeps all opponents, piles, hand, and actions on screen.
- **Models stay out of git.** The server queries GitHub Releases for `.zip`
  assets and downloads them into a local cache on demand. The browser only
  talks to the same-origin `/api/*` routes. Bebas Neue and Rubik are
  self-hosted woff2 files under `web/static/fonts/`, card suits and icons are
  inline SVG, sounds are synthesised, and no external URLs are referenced in
  frontend assets.
- **Visual language.** The theme follows `web/DESIGN.md` tokens: deep-violet
  room with a diamond lattice, green felt table with rail and wooden rim, blue
  panels, gold accents, glossy green/pink/amber action gradients, and the
  Bebas Neue / Rubik type pairing.

---

## Next steps

- **Per-seat models:** let each opponent seat use a different built-in or
  trained model (the backend currently applies one chosen model to every bot
  seat).
- **Model management UI:** upload/import `.zip` files, show training metrics or
  evaluation summaries on model cards, and optionally choose stochastic vs
  deterministic PPO sampling.
- **Persistent storage:** move sessions from in-memory to SQLite if games
  should survive server restarts or support multiple users/accounts.
- **Browser warm-up recording:** record human decisions from the browser in
  the existing `obs`/`action_mask`/`action` JSONL format for
  `train.py --warmup-data`.
- **Hot-seat and spectating:** add local human-vs-human seats and optional
  live streaming via WebSockets for slower remote models.
- **Replay and export:** downloadable move history or seed replay, plus richer
  post-game stats.

---

## Troubleshooting

- **A PPO model is missing from the list:** check the model is a `.zip` asset
  on a published (not draft) GitHub release of the configured
  `--github-repo` / `POKA_GITHUB_REPO`, then reload after the 60-second catalog
  cache expires. If GitHub is unreachable or rate-limited, the lobby note and
  `/api/models` `models_error` show why; set `GITHUB_TOKEN` to raise limits.
- **"Couldn't download PPO model ...":** the release asset URL was unreachable
  or the cache directory is not writable. Check connectivity to GitHub, the
  release asset, and `--cache-dir` / `$POKA_MODEL_CACHE` permissions.
- **"Couldn't load PPO model ...":** train or export it with the same
  `sb3-contrib` version installed in `.venv`; verify the game's `torch`
  environment is healthy. The error message includes the asset name and the
  loader's brief reason.
- **Port already in use:** run `python web/server.py --port 8080`.
- **Game disappeared after a server restart:** sessions are in memory; the
  browser detects the missing session on reload and returns to the lobby.
- **No sound:** browsers only start audio after a user gesture; the first
  click or card play unlocks it. Use the Sound button to mute/unmute.
