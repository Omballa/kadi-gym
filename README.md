# Poka RL Environment

A Python + Gymnasium environment for **Poka**, the Kenyan card game described in
[`RULES.md`](RULES.md). The project includes a dependency-free rules engine,
text-playable bots, a MaskablePPO training entry point, an evaluator, and a
10,000-game fuzz test.

`RULES.md` is the source of truth. Ambiguities and the approved interpretations
are recorded in [`QUESTIONS.md`](QUESTIONS.md); the engine follows those
decisions. `RULES.md` itself was not edited.

## Quick start

```bash
cd /media/brandon/HardDisk8/Python/kadi

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

pytest
python play.py --players 2 --opponent heuristic --seed 42
python web/server.py          # optional browser platform: http://127.0.0.1:8000
```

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
{"obs": [183 floats], "action_mask": [72 booleans], "action": 17, "player": 0}
```

## Play in the browser

A self-contained interactive web platform lives in [`web/`](web/README.md). It
uses the existing rules engine and needs no extra dependencies or frontend
build step:

```bash
source .venv/bin/activate
python web/server.py
# open http://127.0.0.1:8000
```

In the lobby, choose an **opponent model** (Heuristic, Random, Mixed, or any
trained MaskablePPO `.zip` found under `models/`) and the **number of
opponents** (1–3). The browser table highlights legal cards, handles Ace suit
choices and penalties, resolves bot turns with readable animations, keeps a
move history, and resumes the current hand after a page refresh. See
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
| `--opponent {random,heuristic,mixed}` | opponent policy |
| `--timesteps` | total PPO timesteps |
| `--max-steps` | episode move limit |
| `--n-steps`, `--batch-size`, `--n-epochs` | PPO rollout/update sizes |
| `--learning-rate`, `--gamma`, `--ent-coef` | PPO hyperparameters |
| `--hidden` | hidden layer width for the MLP policy |
| `--log-dir` | CSV/stdout log directory |
| `--output` | final model path (default `models/poka_ppo`) |
| `--save-freq` | checkpoint interval in timesteps; 0 disables |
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

A custom callback adds:

- `poka/win_rate`, `poka/loss_rate`, `poka/draw_rate`
- `poka/truncation_rate`
- `poka/avg_episode_length`
- `poka/total_episodes`

The final model is `models/poka_ppo.zip` and the run configuration is
`models/poka_ppo.json`. Periodic checkpoints are
`models/poka_ppo_<timesteps>.zip`.

## Evaluate

```bash
python evaluate.py --model models/poka_ppo.zip --episodes 200 \
  --players 4 --opponent heuristic --seed 10000
```

The evaluator reports wins, losses, draws, truncations, mean reward and episode
length, and can write a JSON summary with `--output`.

## Visualize training and evaluation

`visualize.py` uses only the standard library to build a self-contained HTML
dashboard (inline CSS/SVG) plus standalone SVG charts from SB3 CSV logs and
`evaluate.py --output` summaries:

```bash
python visualize.py \
  --logs logs/2p_random/progress.csv logs/4p_mixed/progress.csv \
  --eval reports/eval_2p_random.json reports/eval_2p_heuristic.json \
  --output reports/training_report.html \
  --charts-dir reports/charts
```

The report includes evaluation outcome/mean-reward/move charts with 95% Wilson
confidence intervals and training curves for outcome rates, reward, episode
length, PPO losses, entropy, approx KL, clip fraction, explained variance and
learning rate. Open `reports/training_report.html` in a browser to view it.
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

`gym.spaces.Box(0.0, 1.0, shape=(183,), dtype=np.float32)`:

| Part | Size |
| --- | --- |
| agent hand multi-hot | 54 |
| hand counts for up to 4 seats | 4 |
| current player one-hot | 4 |
| direction | 1 |
| physical top card one-hot | 54 |
| active suit one-hot + none | 5 |
| active rank one-hot + none | 15 |
| active colour one-hot + none | 3 |
| penalty total (scaled) | 1 |
| penalty active flag | 1 |
| phase one-hot | 9 |
| question suit one-hot + none | 5 |
| answer rank one-hot + none | 15 |
| turn cards played | 1 |
| turn penalty-added flag | 1 |
| turn jumps | 1 |
| turn reversals | 1 |
| draw-pile count | 1 |
| discard-pile count | 1 |
| player-count one-hot | 3 |
| win flags (agent win, opponent win, draw) | 3 |

## Project layout

```text
kadi/cards.py       Card, Deck, ranks, suits, colours, fixed card indices
kadi/state.py       GameState, Phase, QuestionState
kadi/rules.py       new_game(), legal_moves(), apply_move(), reseeding
kadi/encoding.py    observation/action encoding and action masks
kadi/env.py         Gymnasium wrapper
kadi/opponents.py   random and heuristic bots
tests/              pytest suite and 10,000-game fuzz test
play.py             terminal game
train.py            MaskablePPO training + optional behaviour cloning
evaluate.py         model evaluation
visualize.py        dependency-free HTML/SVG training and evaluation charts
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
  rotation step.
- Behaviour cloning assumes the default MLP policy and updates the policy
  network only; PPO then fine-tunes value and policy.
- TensorBoard logging is not enabled by default; the CSV logger already records
  PPO losses and custom win-rate metrics. SB3 can log TensorBoard if the
  optional `tensorboard` package is installed.
- The observation is a compact single-frame encoding. Adding public play history
  or a recurrent policy is a natural next step.
- The heuristic bot is intentionally simple. Self-play, league training and
  stronger search-based opponents are future work.
