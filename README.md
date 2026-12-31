# Poka RL Environment

A Python + Gymnasium environment for **Poka**, the Kenyan card game described in
[`RULES.md`](RULES.md). The project includes a dependency-free rules engine,
text-playable bots, a MaskablePPO training entry point, an evaluator, a
behaviour probe, metric analysis/reporting, a bash experiment workflow, and a
10,000-game fuzz test.

`RULES.md` is the source of truth. Ambiguities and the approved interpretations
are recorded in [`QUESTIONS.md`](QUESTIONS.md); the engine follows those
decisions. `RULES.md` itself was not edited.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

pytest
python play.py --players 2 --opponent heuristic --seed 42
python web/server.py          # optional browser platform: http://127.0.0.1:8000

# one model step: train -> fixed-seed eval -> probe -> analysis -> HTML report
./workflow.sh --timesteps 64 --eval-episodes 2 --probe-episodes 1 stage1
```

A live version is available at [Live Demo](https://kadi.brandon.co.ke)

The system Python on this machine is externally managed, so the project uses a
local `.venv`. The approved dependencies are `gymnasium`, `numpy`, `pytest`,
`stable-baselines3` and `sb3-contrib` (which installs `torch` transitively).

## Rules summary implemented by the engine

The full reference is [`RULES.md`](RULES.md). The engine implements these
decisions from [`QUESTIONS.md`](QUESTIONS.md):

- **Deck / players:** 54 cards (A,2,3,4,5,6,7,8,9,10,J,Q,K of hearts, diamonds,
  spades, flowers, plus one red and one black joker). Two to four players.
- **Setup:** shuffle, deal four cards each, reveal cards until a normal card
  (4,5,6,7,9,10) starts the discard pile. Revealed specials go to the bottom of
  the pick pile. The first player is random with the seeded RNG.
- **Turns:** clockwise. A turn is one card or a chain of cards of the **same
  rank** (rule 7). The first card must match the top card by suit or rank
  (jokers by colour); after that, only cards of the same rank may be played in
  that turn. Matching a different rank by suit is not enough to chain. The
  player may stop at any time, and may pick at the start of a normal turn even
  if a legal play exists. A pick ends the turn. The explicit exception is the
  Q/8 question combo (rule 14), which chains Q(s), optional 8(s), then normal
  answer card(s).
- **Penalties:** 2 adds 2, 3 adds 3, joker adds 5; totals accumulate. After a
  penalty card, the same player may add more penalty cards of the **same rank**,
  then the next player faces the total. The next player may add a different
  matching penalty card (e.g. a 3 on a 2 of the same suit), nullify with an A,
  or pick the total. Picking ends the turn.
- **Aces:** a normal-turn A is a standalone wild suit-change; it declares any
  suit and ends the turn. When facing a penalty, before adding a penalty card,
  an A may nullify the entire total. The nullified A goes below the last
  penalty card, which remains the effective top. An A never both nullifies and
  changes suit.
- **Q/8 questions:** a same-turn combo. Play Qs and 8s in either order — chain
  more of the same rank, or switch between Q and 8 when the suit matches
  (e.g. 8♦ → Q♦ and Q♦ → 8♦). Then play a normal answer of one rank whose first
  card matches the last question's suit. No other specials in between. If the
  player cannot or will not answer, they pick one card and the turn ends. The
  turn ends after the answer group or after the pick.
- **J / K:** J skips the next player; multiple Js skip multiple players. K
  reverses direction; multiple Ks reverse repeatedly. J/K end the turn and
  cannot be followed by another rank. If enough Js skip every other player, the
  J player gets another turn.
- **Jokers:** colour-only wild penalty cards. A joker may be played on any card
  whose suit colour matches the joker's colour. When a joker is the effective
  top after any penalty has been resolved, its colour acts as the matching
  suit. Opposite-colour jokers cannot chain.
- **Winning:** a player wins only when their last card is a normal card. If the
  last card is special, they do not win: Q/8 forces an immediate answer pick;
  other specials leave the player cardless, and on their next turn they pick
  one card (or the active penalty) and the turn ends.
- **Reshuffle:** when a draw is attempted and the pick pile is empty, keep the
  top discard and shuffle the rest into the pick pile. If there is nothing to
  shuffle, the game ends in a draw.
- **Rewards:** +1 if the agent wins, -1 if an opponent wins, 0 otherwise
  (including draws and truncation). No reward shaping.
- **Step limit:** configurable; `truncated=True` at the limit. The limit counts
  all applied moves, including opponent moves.

## Play in the terminal

```bash
python play.py --players 2 --opponent heuristic --seed 42
python play.py --players 4 --opponent mixed --seed 7
python play.py --players 2 --opponent ppo --model models/<run>_best.zip --seed 42
```

`play.py` shows the current hand, top card, active suit/rank, penalty total and
the numbered legal moves. Type `q` to quit.

Human-vs-human local play:

```bash
python play.py --players 2 --hotseat --seed 3
```

Record human decisions for warm-up:

```bash
python play.py --players 4 --opponent heuristic --record data/human.jsonl
python play.py --players 4 --hotseat --record data/human.jsonl
```

By default only the moves of `--record-player` (seat 0, the agent seat) are
recorded. This keeps the recorded observation perspective aligned with the
training environment. The JSONL record format is:

```json
{"obs": [283 floats], "action_mask": [72 booleans], "action": 17, "player": 0}
```

New records use observation schema `v2` (283 floats). The legacy `v1` schema
(183 floats) is still supported: evaluation and the web server infer the schema
from the loaded model's observation shape, and `train.py --warmup-data` checks
against the configured environment size. `play.py --record` always uses the
current default schema (`v2`).

## Play in the browser

A self-contained interactive web platform lives in [`web/`](web/README.md). It
uses the existing rules engine and needs no extra dependencies or frontend
build step:

```bash
source .venv/bin/activate
cp .env.example .env          # optional local config; never commit .env
python web/server.py
# open http://127.0.0.1:8000
```

Secrets (such as `GITHUB_TOKEN`) belong in `.env` locally or in your hosting
platform's secret/environment settings on deployment; real environment
variables always override `.env`. Restrict `/api/*` to your own domain/IP with
`POKA_ALLOWED_HOSTS`, `POKA_ALLOWED_ORIGINS`, `POKA_ALLOWED_IPS` and (behind a
trusted proxy) `POKA_TRUSTED_PROXIES` — see `.env.example`. See
[`web/README.md`](web/README.md#secrets-and-deployment) for deployment and
security notes, or run the container with
`docker build -t kadi-gym . && docker run --env-file .env -p 8000:8000 kadi-gym`.

In the lobby, choose an **opponent model** (Heuristic, Random, Mixed, or any
trained MaskablePPO `.zip` hosted as an asset on a GitHub release, newest
release first) and the **number of opponents** (1–3). The browser table
highlights legal cards, handles Ace suit choices and penalties, resolves bot
turns with readable animations, keeps a move history, and resumes the current
hand after a page refresh. See
[`web/README.md`](web/README.md) for controls, API details, trained-model
discovery, tests and next steps.

## Train

```bash
python train.py --players 2 --opponent random --timesteps 200000 --seed 42
python train.py --players 4 --opponent mixed --timesteps 500000 --seed 7
```

Useful options:

| Option | Meaning |
| --- | --- |
| `--players {2,3,4}` | number of players (agent is player 0) |
| `--opponent {random,heuristic,mixed,pool}` | opponent policy; `pool` samples per seat from random, heuristic and `--league-models` (or mixed if none) |
| `--league-models <zip...>` | saved models to include in the `--opponent pool` |
| `--timesteps` | total PPO timesteps |
| `--max-steps` | episode move limit (applies to training and held-out eval) |
| `--n-steps`, `--batch-size`, `--n-epochs` | PPO rollout/update sizes (`--n-steps` is per env) |
| `--learning-rate`, `--lr-schedule {constant,linear}`, `--lr-end` | learning rate and optional linear decay |
| `--gamma`, `--gae-lambda`, `--ent-coef`, `--vf-coef` | PPO hyperparameters; raise `--gae-lambda`/`--gamma` for long sparse games |
| `--hidden` | hidden layer width for both actor and critic |
| `--pi-hidden`, `--vf-hidden` | optional separate actor/critic hidden widths |
| `--n-envs`, `--vec-env {dummy,subproc}` | vectorised environments with deterministic per-env seeds |
| `--init-from <zip>` | continue/fine-tune from an existing MaskablePPO model; observation schema is inherited unless `--obs-version` is set |
| `--obs-version {1,2}` | observation schema override (default: latest `v2`, or the parent model's schema) |
| `--log-dir` | CSV/stdout log directory |
| `--output` | final model path (default `models/poka_ppo`) |
| `--best-output` | best-checkpoint base path (default `<output>_best`) |
| `--save-freq` | checkpoint interval in timesteps; 0 disables |
| `--snapshot-freq` | with `--opponent pool`, freeze a periodic snapshot and add it to the pool |
| `--eval-freq`, `--eval-episodes`, `--eval-seed`, `--eval-opponents` | fixed-seed in-training evaluation and best-checkpoint selection (`--eval-freq 0` disables periodic eval) |
| `--warmup-data` | optional human-decision JSONL for behaviour cloning |
| `--bc-epochs`, `--bc-batch-size`, `--bc-learning-rate` | warm-up settings |

Example warm-up:

```bash
python train.py --players 2 --opponent heuristic --timesteps 200000 \
  --warmup-data data/human.jsonl --bc-epochs 5
```

### Logs and metrics

SB3's CSV logger writes `logs/progress.csv` plus stdout tables. The CSV includes
the PPO gradient-descent metrics:

- `train/policy_gradient_loss`
- `train/value_loss`
- `train/entropy_loss`
- `train/approx_kl`
- `train/clip_fraction`
- `train/explained_variance`
- `train/learning_rate`
- `train/n_updates`
- `rollout/ep_rew_mean`, `rollout/ep_len_mean`

A custom metrics callback adds:

- `poka/win_rate`, `poka/loss_rate`, `poka/draw_rate`
- `poka/truncation_rate`
- `poka/avg_episode_length`
- `poka/total_episodes`

A fixed-seed evaluation callback adds held-out deterministic metrics to the
same CSV:

- `eval/win_rate`, `eval/loss_rate`, `eval/draw_rate`,
  `eval/truncation_rate`, `eval/mean_reward`, `eval/mean_moves`
- `eval_<opponent>/win_rate`, `eval_<opponent>/mean_reward`

It saves the best checkpoint by mean held-out win rate to
`models/<run>_best.zip` (with its own `.json` sidecar and `.eval.json`), while
the final model remains `models/<run>.zip`. The final paired evaluation is written
to `logs/<run>/final_eval.json`. The sidecar records
`obs_version`, `observation_size`, `gae_lambda`, `vf_coef`, `net_arch`,
parent/init-from metadata, eval settings and any league snapshots.

## Evaluate

```bash
# single matchup
python evaluate.py --model models/<run>_best.zip --episodes 500 \
  --players 2 --opponent heuristic --seed 10000 \
  --output reports/<run>_2p_heuristic.json

# fixed-seed matrix across player counts and opponents
python evaluate.py --model models/<run>_best.zip --episodes 500 \
  --players 2 4 --opponent random heuristic mixed --seed 10000 \
  --output reports/<run>_eval.json \
  --combined-output reports/<run>_eval_matrix.json
```

The evaluator reports wins, losses, draws, truncations, mean reward,
win-rate 95% Wilson CI (`win_rate_ci95`), mean/min/max moves and failure seeds.
It is deterministic by default and records the resolved model path, SHA-256
hash, sidecar metadata and observation schema version in each JSON summary.
When multiple player/opponent combinations are requested, `--output` is used
as a prefix and one JSON file is written per matchup (e.g.
`reports/<run>_eval_2p_random.json`).

## Probe, analyse and report

`probe.py` records *what* the policy actually does: voluntary vs forced picks,
penalty responses, Ace nullify/suit-change usage, chain/end-turn choices,
phase coverage, legal-action branching and failure seeds.

`analyze.py` combines the training CSV, evaluation JSONs, sidecar config and
probe JSON(s) into a Markdown + JSON report with:

- evaluation tables and Wilson confidence intervals;
- latest/recent training metrics with health status;
- automatic findings mapping symptoms to likely causes and corrections;
- behaviour-probe summaries and failure seeds;
- artifact identity/staleness warnings;
- a full metric guide explaining each metric, what to change to improve it,
  and what that change affects.

```bash
python probe.py --model models/<run>_best.zip --episodes 100 \
  --players 2 --opponent heuristic --seed 10000 \
  --output reports/<run>/probe_best.json

python analyze.py \
  --logs logs/<run>/progress.csv \
  --evals reports/<run>/eval_best_*.json \
  --config models/<run>_best.json \
  --probe reports/<run>/probe_best.json \
  --output reports/<run>/analysis_best.md \
  --json-output reports/<run>/analysis_best.json
```

The same explanations are embedded in the HTML dashboard's **Metric guide**
section and can be reused by tools via [`metric_guide.py`](metric_guide.py).

## Workflow: train → analyse → report per model step

`workflow.sh` runs the full experiment loop for one or more stages. Each step
gets a unique log directory, model base name, sidecar, evaluation files and
report directory, and the script appends a summary row to
`reports/workflow_summary.md`.

```bash
./workflow.sh stage0       # baseline evaluation of existing 2p models
./workflow.sh stage1       # 2p vs mixed with credit-assignment fix
./workflow.sh stage2       # 2p league/pool with frozen snapshots
./workflow.sh stage3_3p    # 3-player mixed
./workflow.sh stage3_4p    # 4-player mixed
./workflow.sh all          # all stages

# smoke / override example
N_STEPS=32 BATCH_SIZE=16 N_EPOCHS=1 N_ENVS=2 HIDDEN=32 \
  ./workflow.sh --timesteps 64 --eval-episodes 2 --probe-episodes 1 \
  --callback-episodes 1 --eval-freq 32 --max-steps 30 stage1
```

For each training step the workflow:

1. runs `train.py` with the stage's config, evaluation callback and best-model
   selection;
2. evaluates final and best checkpoints (only one if weights are identical) on
   fixed held-out seeds across the requested opponent matrix;
3. runs `probe.py` on the primary matchup;
4. runs `analyze.py` per evaluated model to produce
   `reports/<run>/analysis_<tag>.{md,json}`;
5. builds `reports/<run>/training_report.html` + SVG charts with
   `visualize.py`, embedding the findings and metric guide.

Stage defaults follow `NEXT_STEPS.md` (stage1 500k steps, stage2 1M,
stage3_3p 1M, stage3_4p 2M; 500 eval episodes, seed 10000, max steps 1000).
Override with `--timesteps`, `--eval-episodes`, `--eval-seed`, `--max-steps`,
`--eval-players`, `--eval-opponents`, `--probe-episodes`, `--callback-episodes`,
`--eval-freq`, `--eval-checkpoints`, or the hyperparameter environment
variables documented at the top of the script. See
[`EXPERIMENT.md`](EXPERIMENT.md) for the circular experiment loop, everything
that can be altered, algorithm options, report interpretation and the
best-model promotion decision gate.

## Visualize training and evaluation

`visualize.py` uses only the standard library to build a self-contained HTML
dashboard (inline CSS/SVG) plus standalone SVG charts from SB3 CSV logs and
`evaluate.py --output` summaries:

```bash
python visualize.py \
  --logs logs/2p_random/progress.csv logs/4p_mixed/progress.csv \
  --eval reports/eval_2p_random.json reports/eval_2p_heuristic.json \
  --analysis-json reports/<run>/analysis_best.json \
  --output reports/training_report.html \
  --charts-dir reports/charts
```

The report includes evaluation outcome/mean-reward/move charts with 95% Wilson
confidence intervals, evaluation identity/hash and stale/duplicate-weight
warnings, training curves for outcome rates, reward, episode length, PPO
losses, entropy, approx KL, clip fraction, explained variance, learning rate
and in-training `eval/*` metrics, plus the embedded analysis findings and full
metric guide. Open `reports/training_report.html` in a browser to view it.
See [`NEXT_STEPS.md`](NEXT_STEPS.md) for the full train → evaluate → visualize
→ load-in-web-server playbook and suggested training progression.

## Environment contract

`kadi/env.py` implements the `AGENTS.md` contract:

```python
obs, info = env.reset(seed=123)
obs, reward, terminated, truncated, info = env.step(action)
mask = env.action_masks()          # numpy bool array, shape (72,)
```

- Agent is player 0; opponents play inside `step()` (and during `reset()` when an
  opponent starts) until it is the agent's turn or the game ends.
- Illegal actions raise `ValueError`; they are never silently replaced.
- Observations never contain opponents' card identities or draw-pile order.
- `terminated=True` on a win or a draw; `truncated=True` at the step limit.
- The environment is deterministic given a seed and the sequence of actions.

### Action space

`gym.spaces.Discrete(72)`:

| Indices | Meaning |
| --- | --- |
| 0..49 | play a non-ace card |
| 50..53 | play an ace to nullify a penalty |
| 54..69 | play an ace and declare a suit |
| 70 | end turn |
| 71 | pick |

The mapping lives in `kadi/encoding.py` (`move_to_index`, `index_to_move`).

### Observation space

Current default schema `v2`: `gym.spaces.Box(0.0, 1.0, shape=(283,), dtype=np.float32)`.
The original `v1` schema (183 features) remains available for older models via
`PokaEnv(obs_version=1)` and is auto-detected by `evaluate.py`, `probe.py` and
the web server from the model's saved observation shape.

| Part | v1 | v2 |
| --- | ---: | ---: |
| agent hand multi-hot | 54 | 54 |
| hand counts for up to 4 seats | 4 | 4 |
| current player one-hot | 4 | 4 |
| direction | 1 | 1 |
| physical top card one-hot | 54 | 54 |
| active suit one-hot + none | 5 | 5 |
| active rank one-hot + none | 15 | 15 |
| active colour one-hot + none | 3 | 3 |
| penalty total (scaled) | 1 | 1 |
| penalty active flag | 1 | 1 |
| phase one-hot | 9 | 9 |
| question suit one-hot + none | 5 | 5 |
| answer rank one-hot + none | 15 | 15 |
| turn cards played | 1 | 1 |
| turn penalty-added flag | 1 | 1 |
| turn jumps | 1 | 1 |
| turn reversals | 1 | 1 |
| draw-pile count | 1 | 1 |
| discard-pile count | 1 | 1 |
| player-count one-hot | 3 | 3 |
| public discard contents multi-hot | — | 54 |
| unseen counts by rank (full deck − own hand − discard) | — | 14 |
| unseen counts by suit | — | 4 |
| hand counts by suit | — | 4 |
| hand counts by rank | — | 14 |
| active-target match counts (suit/rank/colour) | — | 3 |
| hand composition (penalty/Ace/normal/Q8/JK) | — | 5 |
| legal-action count & pick-legal flag | — | 2 |
| win flags (agent win, opponent win, draw) | 3 | 3 |
| **Total** | **183** | **283** |

The v2 additions use only the agent's own hand and public information (top card,
discard pile, pile sizes, hand sizes). Unseen counts are derived from the fixed
deck minus own hand and public discard, so they never reveal the split between
opponent hands and the draw pile or the draw-pile order; tests enforce this.

## Project layout

```text
kadi/cards.py       Card, Deck, ranks, suits, colours, fixed card indices
kadi/state.py       GameState, Phase, QuestionState
kadi/rules.py       new_game(), legal_moves(), apply_move(), reseeding
kadi/encoding.py    observation/action encoding (v1 & v2) and action masks
kadi/env.py         Gymnasium wrapper, opponent pool/model-opponent support
kadi/opponents.py   random, heuristic and PPO model opponents
kadi/evaluation.py  fixed-seed eval, Wilson CI, model hashing/sidecars
tests/              pytest suite, pipeline smoke test and 10,000-game fuzz test
play.py             terminal game (random/heuristic/mixed/ppo opponents)
train.py            MaskablePPO training, eval callback, vector envs, pool/league
evaluate.py         fixed-seed single/matrix model evaluation
probe.py            behaviour probe (picks, penalties, aces, chains, phases)
analyze.py          metric analysis, findings, recommendations and reports
metric_guide.py     shared metric explanations (what to change / what it affects)
visualize.py        dependency-free HTML/SVG training and evaluation charts
workflow.sh         train -> evaluate -> probe -> analyse -> report per stage
EXPERIMENT.md       circular experiment loop, model/algorithm options, decisions
NEXT_STEPS.md       train, evaluate, visualize and serve-model playbook
web/                interactive browser platform (stdlib server + vanilla JS UI)
  README.md         web platform overview, API, models, tests and next steps
QUESTIONS.md        ambiguity log and approved rule decisions
RULES.md            source-of-truth rules (not edited)
```

`cards.py`, `state.py` and `rules.py` do not import Gymnasium, NumPy or any ML
library. All randomness comes from a seeded `random.Random` passed by the caller.

The package directory is `kadi/` (the existing repository name); it corresponds
to the `poka/` layout shown in `AGENTS.md`.

## Tests

```bash
source .venv/bin/activate
pytest
```

The suite covers every rule ID from `RULES.md` (`test_r1_...` through
`test_r18_...`), card/deck invariants, action/observation encoding, the
Gymnasium contract, illegal-action errors, determinism, multi-player support,
rewards, truncation and hidden information.

The full fuzz test is:

```bash
pytest tests/test_fuzz.py -q
```

It plays 10,000 random legal games (2–4 players, 300-move cap) and checks that:

- all 54 cards are always accounted for exactly once;
- every live game has at least one legal action;
- every game ends or reaches the move limit;
- a winner's hand is empty and the winning top card is normal;
- draws have no winner.

It takes about two minutes on this machine.

### Gymnasium checker

Gymnasium's generic `check_env` samples from `action_space` without knowing
about action masks. The real environment correctly raises on illegal actions, so
the test runs `check_env` on a thin wrapper that maps sampled actions to legal
ones. This is only for the generic checker; `PokaEnv.step` still raises:

```bash
pytest tests/test_env.py::test_env_passes_gymnasium_checker_with_masked_actions
```

## Determinism and multi-player training

- `reset(seed=...)` reseeds the game RNG; the same seed plus the same sequence
  of actions produces the same game.
- Opponent bots use the same seeded RNG, so opponent behaviour is reproducible.
- Training supports 2, 3 or 4 players. The agent is always seat 0; other seats
  are bots. The first player is random per episode.
- If an opponent would win or draw before the agent's first turn, `reset()`
  retries with the same seeded RNG so the episode starts with a live agent turn.

## Known limitations and next steps

See [`NEXT_STEPS.md`](NEXT_STEPS.md) for the end-to-end training, evaluation,
visualization and web-serving guide, plus a staged training roadmap.

- The rule interpretations in `QUESTIONS.md` are the reference for this
  implementation. If you want to change any of them, update that file and the
  engine together.
- Warm-up data currently records only the agent seat (default seat 0). Recording
  and training on all seats in human-vs-human games would need a perspective
  rotation step. New records use obs schema v2; older v1 JSONL can still be used
  with `--obs-version 1`.
- Behaviour cloning assumes the default MLP policy and updates the policy
  network only; PPO then fine-tunes value and policy.
- TensorBoard logging is not enabled by default; the CSV logger already records
  PPO losses, custom win-rate metrics and held-out `eval/*` metrics. SB3 can log
  TensorBoard if the optional `tensorboard` package is installed.
- Observation `v2` adds public discard/unseen/derived features but is still a
  single-frame encoding. Play-history features or a recurrent policy remain
  natural next steps.
- `--opponent pool` samples frozen model snapshots and `--snapshot-freq` adds
  periodic frozen snapshots; PFSP/prioritised league sampling is future work.
- The heuristic bot is intentionally simple. Stronger search-based opponents and
  reward/truncation changes remain approval-gated future work.
- Old `models/*.zip` archives trained with the 183-feature `v1` encoder are
  still loadable/evaluable/playable because the schema version is inferred from
  the model's observation shape. New training defaults to `v2` (283 features);
  retrain for any new schema.
