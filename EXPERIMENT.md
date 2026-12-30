# EXPERIMENT — Circular Training, Evaluation and Model-Selection Guide

This is the practical experiment manual for improving Poka models. It is the
companion to:

- [`RULES.md`](RULES.md) — authoritative game rules (never edit without approval);
- [`QUESTIONS.md`](QUESTIONS.md) — approved rule interpretations;
- [`NEXT_STEPS.md`](NEXT_STEPS.md) — diagnosis of the existing runs and roadmap;
- [`workflow.sh`](workflow.sh) — runnable train → evaluate → probe → analyse →
  report pipeline;
- [`metric_guide.py`](metric_guide.py) — metric definitions, what to change and
  what each change affects.

The goal is not "train longer". The goal is to make a **small number of
controlled changes**, evaluate them on a **fixed paired benchmark**, diagnose
the result from the generated report, and promote only the model that is
demonstrably better and still healthy.

---

## 1. The circular experiment loop

Run this loop for every experiment. It is circular on purpose: the report from
one iteration chooses the single change for the next iteration and updates the
baseline when a model is promoted.

```text
                 ┌────────────────────────────────────────────┐
                 │                                            │
                 ▼                                            │
  0. Define question / baseline                               │
                 │                                            │
                 ▼                                            │
  1. Choose ONE change (hypothesis)                           │
                 │                                            │
                 ▼                                            │
  2. Create unique run name + config                          │
                 │                                            │
                 ▼                                            │
  3. Train with fixed-seed eval callback                      │
                 │                                            │
                 ▼                                            │
  4. Held-out paired evaluation matrix                        │
                 │                                            │
                 ▼                                            │
  5. Behaviour probe                                          │
                 │                                            │
                 ▼                                            │
  6. Read training CSV + analyze report                       │
                 │                                            │
                 ▼                                            │
  7. Build HTML/SVG report + decision                         │
                 │                                            │
        ┌────────┴────────┐                                   │
        ▼                 ▼                                   │
   PROMOTE /          ITERATE / REJECT ──────────────────────┘
   update champion    archive + change one thing
```

### Step-by-step

| Step | Action | Tool / command | Output | Decision before moving on |
| --- | --- | --- | --- | --- |
| 0 | Establish the current champion and fixed benchmark | `./workflow.sh stage0` or previous promoted run | Baseline eval JSONs and report | You can name the exact model hash, seeds, opponents, player counts and `max_steps`. |
| 1 | Write a hypothesis that changes one major thing | This document + `NEXT_STEPS.md` | One-sentence hypothesis | E.g. "Raising GAE horizon improves critic explained variance and eval win rate." |
| 2 | Choose unique paths and settings | `workflow.sh` stage or `train.py` flags | `logs/<run>/`, `models/<run>*` | No path collides with an existing run or champion. |
| 3 | Train with held-out eval callback | `./workflow.sh ... stage1` or `python train.py ...` | `progress.csv`, checkpoints, `_best.zip`, sidecar `.json` | Training finishes, no illegal-action or shape errors, `eval/*` metrics present. |
| 4 | Evaluate final and best checkpoints on fixed seeds | `evaluate.py` via workflow | `reports/<run>/eval_*.json` | Model path/hash verified; deterministic and `max_steps` match the benchmark. |
| 5 | Probe behaviour | `probe.py` via workflow | `probe_*.json` | Patterns make sense vs outcome; failure seeds are recorded. |
| 6 | Analyse training and eval metrics | `analyze.py` via workflow | `analysis_*.md` and `.json` | Findings identify the next single thing to change (or say healthy). |
| 7 | Build report and make decision | `visualize.py` via workflow | `training_report.html`, charts, `workflow_summary.md` | Apply the promotion gate in §7.4. |
| 8 | Close the loop | Update champion log or archive | Updated baseline + next hypothesis | Only promote if the gate passes; otherwise revert to the previous champion and change one thing. |

### Three nested loops

Use three time scales so you do not waste compute or promote noise:

1. **Smoke loop (minutes):** tiny `--timesteps`, 1–10 eval/probe episodes.
   Checks that code/config/artifacts work. Never use smoke results to choose a
   champion.
2. **Candidate loop (30 minutes to a few hours):** one controlled change,
   500k–2M timesteps depending on stage, 200–500 eval episodes on fixed seeds.
   Compare checkpoints and opponents; reject obvious failures early.
3. **Promotion loop:** best candidate vs champion on 500–1000+ fixed episodes,
   full opponent/player matrix, probe, artifact verification and test suite.
   Updates the champion only if it passes the promotion gate (§7.4).

---

## 2. Model types and what "model" means here

"Model" can refer to several different layers. Keep them separate when
experimenting; change one layer at a time.

### 2.1 Learning algorithm (solver)

Only **MaskablePPO** is currently wired into `train.py`. See §6 for other
algorithms and the requirements to add them.

| Family | Algorithm | Masking status | Fit for Poka | Current status |
| --- | --- | --- | --- | --- |
| On-policy policy gradient | **MaskablePPO** (`sb3-contrib`) | Native action-mask API, implemented | Good default: stable updates, variable episode length, deterministic serving | **Implemented and tested** |
| On-policy actor-critic | A2C | No masked variant in installed `sb3-contrib`; needs custom masked distribution | Faster/simpler but noisier; sparse long-horizon reward is hard | Not implemented; code + tests required |
| Trust-region on-policy | TRPO (`sb3-contrib`) | No masked variant; needs custom masked policy/distribution | Stable but heavier; possible later comparison | Not implemented; code + tests required |
| Recurrent policy gradient | RecurrentPPO (`sb3-contrib`) | Not maskable in installed version; needs masked recurrent policy and sequence handling | Interesting if partial observability/history is limiting | Not implemented; future spike |
| Off-policy value-based | DQN / QRDQN | No masked variant in installed version; needs masked Q-values and mask-aware replay | Long sparse episodes and 72 actions make it harder; likely needs more design | Not implemented; lower priority |
| Supervised warm-up only | Behaviour cloning (`--warmup-data`) | Applies mask during loss; policy only | Useful to initialise from human data; PPO still does RL afterwards | Implemented as optional warm-up |

### 2.2 Policy / network

Currently the policy is an SB3 `MlpPolicy`:

- shared or separate actor/critic MLP hidden widths (`--hidden`, `--pi-hidden`,
  `--vf-hidden`);
- input = flat observation vector (`v1` 183 features or `v2` 283 features);
- output = 72 action logits masked by the authoritative action mask.

Possible future model changes (not exposed today; code + schema versioning
required):

- card/suit/rank embeddings or a structured feature extractor;
- factorised action head (card vs suit declaration vs pick/end turn);
- recurrent/history policy (LSTM/GRU) for play history;
- separate larger critic or value calibration;
- policy activation/initialisation changes.

### 2.3 Opponent types and training regimes

| Opponent / regime | Meaning | Best for | Risk |
| --- | --- | --- | --- |
| `random` | Uniform random legal move | Mechanic learning, early smoke tests | Policy learns habits that fail vs heuristic play |
| `heuristic` | Hand-written bot | Learning to beat a real opponent | Overfits to one predictable style |
| `mixed` | Per-seat 75% heuristic / 25% random | Better default diversity | Still a fixed distribution |
| `pool` | Per-seat sample from random, heuristic and `--league-models` (or mixed if none) | League/opponent diversity | More inference cost with many model opponents |
| `model .zip` | A saved MaskablePPO opponent | Specific matchup testing / league | Can overfit or cycle against old snapshot |
| Self-play snapshots | `--snapshot-freq` freezes current model and adds it to `--opponent pool` | Continued robustness to own style | Old early snapshots may be weak; pool grows in cost |
| `PpoOpponent` adapter | Any saved model wrapped as an opponent | Evaluation against checkpoints, web serving | Observation schema must match the model (`v1`/`v2` auto-detected) |

### 2.4 Data / observation / reward layers

- **Observation schema:** `v1` (legacy 183 features) or `v2` (283 features with
  public discard, unseen counts, hand composition, match counts, legal-action
  counts). New training defaults to `v2`. Changing features requires a schema
  version, new tests and retraining.
- **Action space:** fixed `Discrete(72)`; changing it breaks existing models and
  web/evaluation and requires encoding tests.
- **Reward and truncation:** currently `+1` win, `-1` opponent win, `0`
  otherwise, including draws and truncation. **No reward shaping or
  truncation-as-loss without explicit approval.**
- **Warm-up data:** optional human JSONL (`play.py --record`) cloned into the
  policy before PPO. New records use `v2`; `--obs-version 1` supports older
  records with a v1 model.

---

## 3. Everything that can be changed

### 3.1 Training entry point (`train.py`)

| Area | Flag / option | Default | What it changes | When to change | What it affects / risks |
| --- | --- | --- | --- | --- | --- |
| Game table | `--players {2,3,4}` | `2` | Number of players at the table (agent is seat 0) | Need a multi-player model | 2p dynamics do not transfer cleanly to 3p/4p; episode lengths and chance win rate change |
| Opponent | `--opponent {random,heuristic,mixed,pool}` | `random` | Opponent selection per seat at reset | After mechanics work; after overfitting appears | Changes the objective indirectly; train/eval win rates are not comparable across opponents |
| League | `--league-models <zip...>` | none | Model paths in the `pool` | Stage 2+ league/fine-tuning | More CPU inference, pool diversity, possible old-style cycling |
| Self-play snapshots | `--snapshot-freq N` | `0` | Freeze periodic snapshots and add to pool (requires `pool`) | After Stage 1, for robust self-play | Pool size and runtime grow; early snapshots may be weak |
| Training budget | `--timesteps N` | `100000` | Total environment steps | Need more data or more updates | More time; more steps do not fix bad credit assignment or wrong hyperparameters |
| Episode cap | `--max-steps N` | `1000` | Applied moves (agent + all bots) before truncation | High truncation or long legal games | Must match evaluation; changes truncation rate and reward signal |
| Seed | `--seed N` | `42` | RNG seed for training env and model | Reproducibility and multi-seed confirmation | Same config with different seeds can vary substantially |
| Device | `--device` | `auto` | Torch device | CPU/GPU availability | Speed only; no intended quality difference |
| Rollout length | `--n-steps N` | `2048` | Rollout steps **per env** | Noisy updates / few episodes per rollout | Larger = more diverse data per update, slower iterations, must divide sensibly with batch size |
| Minibatch | `--batch-size N` | `64` | PPO minibatch size | Noisy gradients / small updates | Larger = smoother but slower; should divide rollout buffer size sensibly |
| Epochs | `--n-epochs N` | `10` | PPO passes over each rollout | KL/clip high or policy collapsing | More = stronger updates, higher instability risk |
| Learning rate | `--learning-rate X` | `3e-4` | Optimiser step size | KL spikes / late oscillation / slow learning | Higher = faster but unstable; lower = stable but slower |
| LR schedule | `--lr-schedule {constant,linear}`, `--lr-end X` | constant / `0` | Decay LR over training | Late oscillation after good early learning | Linear decay can stabilise late training but slows late progress |
| Discount | `--gamma X` | `0.99` | Reward discount | Long sparse episodes, weak critic | Changes return/value-loss scale; raising without more rollout/batch raises advantage variance |
| GAE lambda | `--gae-lambda X` | `0.95` | Advantage bias/variance trade-off | `explained_variance <= 0`, weak credit assignment | Higher reaches farther in time but is noisier; key Stage 1 change (`0.98–0.99`) |
| Entropy coefficient | `--ent-coef X` | `0.01` | Exploration bonus | Entropy collapse / stalled policy | Higher keeps exploration but can slow convergence and keep stochastic noise |
| Value coefficient | `--vf-coef X` | `0.5` | Critic loss weight | Critic underfit/overfit relative to policy | Shifts policy vs critic learning pressure; watch explained variance and eval |
| Network width | `--hidden N` | `128` | Both actor and critic MLP width (2 layers) | Capacity limit after credit/opponent fixes | Bigger = more capacity, slower, more overfit risk |
| Separate widths | `--pi-hidden W...`, `--vf-hidden W...` | inherit `--hidden` | Explicit actor/critic hidden layers | Critic is weak while policy is okay | Better critic/value fit possible; larger model/cost |
| Vector envs | `--n-envs N`, `--vec-env {dummy,subproc}` | `1`, `dummy` | Number of parallel environments and process mode | Throughput and rollout diversity | More envs improve data per update; subprocess adds complexity; per-env seeds deterministic |
| Initialise from | `--init-from <zip>` | none | Continue/fine-tune a saved MaskablePPO | League/curriculum continuation | Inherits policy architecture and obs schema; hyperparameters are overridden from CLI; not for switching algorithm |
| Observation schema | `--obs-version {1,2}` | latest (`2`) or parent's schema | Encoding feature set | Evaluating/continuing v1 or deliberately retraining v2 | Size mismatch errors if wrong; old checkpoints are not compatible with new schema |
| Log directory | `--log-dir DIR` | `logs` | CSV/stdout/checkpoint folder | Every run should be unique | Wrong reuse confuses report/CSV history |
| Final output | `--output BASE` | `models/poka_ppo` | Final model path (`.zip` + `.json`) | Always unique per run | Overwriting breaks artifact identity and comparisons |
| Best checkpoint | `--best-output BASE` | `<output>_best` | Best fixed-seed eval checkpoint | Usually keep derived from run name | Should be separate from final model |
| Checkpoint interval | `--save-freq N` | `50000` | Periodic `_<timesteps>.zip`; `0` disables | Checkpoint comparisons | More files/disk; useful for picking best step |
| Eval interval | `--eval-freq N` | `100000` | Periodic fixed-seed eval; `0` skips periodic (final still runs) | Model selection and monitoring | Adds evaluation time; must use fixed seeds |
| Eval episodes | `--eval-episodes N` | `100` | Episodes per opponent at each in-training eval | Best-checkpoint reliability | Too few = noisy best selection; more = slower training |
| Eval seed | `--eval-seed N` | `10000` | First held-out evaluation seed | Keep fixed across candidates | Changing seeds makes comparisons unpaired |
| Eval opponents | `--eval-opponents ...` | `random heuristic mixed` | Opponents used for checkpoint selection | Match the required benchmark | Narrow selection causes specialization |
| Warm-up | `--warmup-data FILE`, `--bc-epochs`, `--bc-batch-size`, `--bc-learning-rate` | none / `3` / `256` / `1e-3` | Behaviour-cloning warm-up | Human data available | BC changes policy before PPO; validate on held-out human records and final PPO eval |

### 3.2 Evaluation, probing, reporting options

| Tool | Option | Purpose / advice |
| --- | --- | --- |
| `evaluate.py` | `--model`, `--episodes`, `--players`, `--opponent`, `--seed`, `--max-steps`, `--stochastic` | Deterministic fixed-seed evaluation; keep `max_steps`, seeds and episode counts identical when comparing candidates |
| `evaluate.py` | `--output`, `--combined-output` | Unique filenames per run; matrix writes one JSON per player/opponent combo |
| `probe.py` | `--model`, `--episodes`, `--players`, `--opponent`, `--seed`, `--max-steps`, `--stochastic`, `--output` | Behaviour diagnostics; probe at least heuristic/mixed and inspect failure seeds |
| `analyze.py` | `--logs`, `--evals`, `--probe`, `--config`, `--output`, `--json-output` | Produces verdict, findings, recommendations and the full metric guide |
| `visualize.py` | `--logs`, `--eval`, `--analysis-json`, `--output`, `--charts-dir`, `--title` | Self-contained HTML dashboard + SVG charts; warns about duplicate/stale weights |
| `workflow.sh` | stage names + `--timesteps`, `--seed`, `--eval-episodes`, `--eval-seed`, `--max-steps`, `--eval-players`, `--eval-opponents`, `--probe-episodes`, `--callback-episodes`, `--eval-freq`, `--eval-checkpoints` | Runs the whole loop per stage and appends to `reports/workflow_summary.md` |

### 3.3 Changes that require code/tests or approval

Do not sneak these into a config experiment:

- **Game rules:** never change `RULES.md` or rule interpretations to help a
  model. Ambiguities go to `QUESTIONS.md` and wait for approval.
- **Reward shaping / truncation-as-loss / draw penalties:** approval required
  from the project owner (`AGENTS.md`). Keep the unshaped metric as the final
  judge even if later approved.
- **Action space or legality:** only `rules.py` decides legality; illegal
  actions must raise, never be silently replaced. Any new mask/algorithm adapter
  needs tests proving legality and seeded determinism.
- **Observation schema:** add a new version, update tests (shape, range,
  non-leakage), document it, and retrain from scratch. Existing `v1` models are
  auto-detected; `v2` is the new default.
- **Dependencies:** only add after approval; allowed baseline is `gymnasium`,
  `numpy`, `pytest`, `stable-baselines3` and `sb3-contrib`.
- **Algorithm change:** see §6; needs a masked-policy implementation and the
  same smoke/eval/fuzz gates.

---

## 4. Fixed evaluation protocol

Before comparing anything, freeze your benchmark. Never compare a new model's
100 episodes on one seed range to an old model's 500 episodes on another.

1. **Fixed held-out seeds:** use `--seed 10000` (or another fixed start not used
   for training) and `--episodes N`; episode `i` uses seed `seed + i`.
2. **Enough episodes:**
   - 100–200: quick smoke only;
   - 500+: checkpoint/candidate decisions;
   - 1000+: final promotion comparison.
   Wilson 95% CI half-width around a 60% win rate is roughly ±10 pp at 100, ±6–7
   pp at 200, ±4 pp at 500, ±3 pp at 1000 episodes.
3. **Deterministic by default:** `evaluate.py` uses argmax actions. Run
   `--stochastic` as a diagnostic only.
4. **Matched `max_steps`:** training and evaluation must use the same setting;
   record it in the sidecar and eval JSON.
5. **Matrix, not one matchup:**
   - 2p model: 2p vs `random`, `heuristic`, `mixed`;
   - multi-player model: all trained player counts and transfer checks;
   - include failure seeds for replay.
6. **Evaluate checkpoints, not just final:** compare saved checkpoints/best
   model on the same seeds; use `--eval-checkpoints` in `workflow.sh` if you
   want every periodic checkpoint reported.
7. **Verify artifact identity:** check `model_path`, `model_sha256`,
   `obs_version`, sidecar and warnings in the report. Do not trust an eval JSON
   whose `"model"` field points at a different file than intended.
8. **Same code/tests:** if code or encoding changed, run `pytest` (including
   the 10,000-game fuzz test). A model result is not promotable if rules or
   env contract tests fail.

---

## 5. Iterative training ladder

### 5.1 The candidate ladder

| Loop | Budget | Eval episodes | Opponents | Purpose | Exit criterion |
| --- | ---: | ---: | --- | --- | --- |
| Smoke | 16–256 steps | 1–5 | one | Wiring check | Completes, saves model/config/best, report builds |
| Inner | 50k–200k | 50–100 | 1–3 | See direction and training health | Learning trend + no truncation/KL/entropy red flags |
| Middle | 500k–1M | 200–500 | all built-ins | Candidate comparison | Best checkpoint improves vs incumbent or reveals a clear single failure |
| Outer/promotion | 1M–5M | 500–1000+ | full matrix | Trusted decision | Passes promotion gate (§7.4); champion updated or rejected |

### 5.2 Staged roadmap (one major change per stage)

Use `workflow.sh` stages with unique names; never overwrite prior model
artifacts.

#### Stage 0 — Baseline and artifact hygiene

**Question:** What are the current champions and trustworthy baseline numbers?

```bash
./workflow.sh --eval-episodes 500 --eval-seed 10000 stage0
```

- Evaluates existing `models/poka_2p_random.zip` and
  `models/poka_2p_heuristic.zip` (v1 schema is auto-detected).
- Generates `reports/stage0_baseline/` with eval matrices, probes, analysis
  and HTML report.
- **Exit gate:** every baseline number has a model hash, fixed seeds, episode
  count, `max_steps`, opponent matrix and CI.

#### Stage 1 — Credit assignment fix

**Hypothesis:** long terminal-only episodes with `gamma=0.99`,
`gae_lambda=0.95` leave the critic unable to assign outcome to early actions
(`explained_variance <= 0`, high `value_loss`).

```bash
./workflow.sh --timesteps 500000 --eval-episodes 500 stage1
```

Workflow defaults: `2p vs mixed`, `gamma=1.0`, `gae_lambda=0.98`,
`n_steps=4096`, `batch_size=128`, `n_epochs=10`, `ent_coef=0.02`,
`hidden=256`, `n_envs=4`, evaluation callback every 100k, best checkpoint saved.

- **Compare:** `explained_variance`, `value_loss` (only within the same gamma
  family), eval win rate across all opponents, entropy/KL/clip.
- **If critic still weak:** try `gae_lambda=0.99`, larger rollout/batch or
  `--vf-hidden 256 256`; if instability appears, raise `n_steps`/batch before
  lowering gamma.
- **Exit gate:** eval improves over Stage 0 at comparable compute, critic
  variance improves, no sustained KL > 0.1 or entropy collapse.

#### Stage 2 — Opponent diversity / league

**Hypothesis:** a single training opponent causes specialization and limits
robustness.

```bash
./workflow.sh --timesteps 1000000 --eval-episodes 500 stage2
```

Stage 2 continues from Stage 1's best model when present (`--init-from`) and
uses `--opponent pool --snapshot-freq 100000`: random, heuristic, Stage 1
snapshot, then periodic frozen snapshots.

- **Compare:** win rate across `random`, `heuristic`, `mixed`, and league
  members on identical seeds; check opponent-specialisation warning in report.
- **Exit gate:** improves or holds across all built-ins while reducing the
  best-vs-worst opponent gap; no single-opponent regression.

#### Stage 3 — Multi-player training

**Hypothesis:** 2p policies do not transfer cleanly to 3p/4p tables.

```bash
./workflow.sh --timesteps 1000000 --eval-players "3 2" stage3_3p
./workflow.sh --timesteps 2000000 --eval-players "4 2" stage3_4p
```

- Set `--max-steps` high enough that truncation is rare at 3–4 players (test
  2000–3000 and use the same value in training and evaluation).
- **Compare:** per-player-count outcome rates, mean moves, player-count
  transfer gap in the analysis report.
- **Exit gate:** meaningful win rate above chance baseline, low truncation/draw,
  no catastrophic collapse at the trained table size.

#### Stage 4 — Representation / observation change (code + retrain)

**Hypothesis:** the policy lacks public card-counting/history/structured
features.

- `v2` already adds public discard contents, unseen counts, hand composition,
  match counts and legal-action counts. Future work: play history, richer
  embeddings/card grid, recurrent policy.
- Add a new schema version, update tests for shape/range/non-leakage, retrain
  from scratch. Old models are incompatible with the new schema.
- **Exit gate:** held-out improvement at equal timestep budget or a documented
  decision to revert to the simpler encoder.

#### Stage 5 — Reward / truncation policy (approval-gated)

Only after asking for approval. Keep unshaped evaluation metrics as the final
judge. Document the flag, tests and trade-offs; never silently change the
environment contract.

#### Stage 6 — Warm-up / advanced methods

- Human BC warm-up (`play.py --record` → `--warmup-data`), validate held-out
  human accuracy/log-loss and final PPO eval.
- Then self-play/PFSP prioritisation, stronger search opponents, card
  embeddings, recurrent policy, or alternative masked algorithms (§6).

### 5.3 Iterating on a report

Always change **one major thing** per iteration and record it. Good candidate
changes derived from findings:

| Finding in report | Change to try next | Do not do |
| --- | --- | --- |
| `explained_variance <= 0`, long episodes | `gamma=1.0`, `gae_lambda=0.98–0.99`, larger `n_steps`/batch, separate critic | Just double timesteps with same gamma/GAE |
| `approx_kl > 0.1`, clip > 0.3–0.4, reward collapse | Lower LR, lower epochs, larger rollout/batch, linear LR decay | Keep training a collapsed checkpoint or raise LR |
| Entropy near 0 and eval stalls | Raise `ent_coef` 0.02–0.03, diversify opponents | Add reward shaping to force behaviour |
| Eval truncation > 2–5% or lengths pinned at max | Raise `max_steps` in both training and eval, inspect stalling seeds | Treat truncation as win/loss without approval |
| High draw rate | Inspect draw seeds/probe picks/finishing, train longer with diverse opponents | Change rules/reward silently |
| Good vs random, weak vs heuristic | Train `mixed` or `pool` with league models, evaluate all opponents | Select on training-opponent win rate |
| Good 2p, weak 3p/4p | Train `--players 3/4` with mixed/pool, evaluate each count | Assume 2p model transfers |
| High voluntary pick rate | Fix credit horizon/opponents, inspect probe phases/failure seeds | Force legal moves in env |
| Aces/penalties rarely used | Credit fix, more data/opponents, inspect match-count features | Hard-code heuristic actions |
| Last checkpoint worse than earlier | Use fix-seed eval callback/best checkpoint, evaluate checkpoints | Overwrite champion with latest checkpoint blindly |
| Stale/duplicate hash warning | Re-run evaluation with unique paths and verify JSON/hash | Compare stale JSON numbers |
| BC accuracy high but PPO eval low | Held-out human accuracy, distribution mismatch, value warm-up/DAgger | Trust training accuracy alone |

---

## 6. Experimenting with different algorithms

Only **MaskablePPO** is implemented in `train.py` today. The project depends on
`stable-baselines3` and `sb3-contrib`; installed versions expose
`MaskablePPO` as the masked on-policy algorithm. Other SB3 algorithms have no
built-in action-mask support here and must not be used by letting them choose
illegal actions or by silently replacing illegal moves.

### 6.1 Algorithm comparison criteria

If you add another algorithm, compare it under the same rules:

1. **Legality:** every action at every step must come from `legal_moves` /
   `action_mask`. Illegal actions must raise in the env; masking must be part
   of the algorithm/policy integration.
2. **Mask-correct learning:** the algorithm must use the mask both when acting
   and when computing loss/Q-values/advantages (not just at rollout time).
3. **Deterministic/seeded:** same seed + actions gives reproducible games;
   algorithm sampling/seeding is handled.
4. **Player counts 2–4** and no hidden-information leakage.
5. **Same evaluation protocol:** fixed seeds, same `max_steps`, same
   opponents/episodes/budget; report compute (FPS/wall-clock) as well as win
   rate.
6. **Fallback:** keep MaskablePPO as champion until the new algorithm passes
   the promotion gate and artifact/test gates.

### 6.2 Likely candidates and what each would require

| Candidate | Why try it | Required work before use |
| --- | --- | --- |
| MaskablePPO variants (existing) | Best current baseline; tune rollout/LR/GAE/entropy/capacity | No new algorithm code; use `train.py` flags |
| RecurrentPPO with masking | Partial observability / history; recurrent state may help card counting | Implement a masked recurrent policy or compatible wrapper; carry recurrent states across reset/step; tests + smoke/eval/fuzz |
| A2C with masking | Faster iteration / different bias-variance | Custom masked Categorical distribution/actor-critic and loss; deterministic inference; tests |
| TRPO with masking | More conservative trust-region updates | Masked policy/distribution adapter; monitor KL/cost and wall-clock |
| DQN/QRDQN with masking | Off-policy value learning | Masked Q-action selection in rollout and target; mask-aware replay; long-episode discount/credit handling; likely more work and less natural for 72 masked actions |
| Behaviour cloning (+ PPO) | Leverage human data | Data collection/rotation, held-out validation, BC+PPO comparison |

Do not use unmasked PPO/A2C/DQN/TRPO as a shortcut: invalid moves violate the
environment contract, make rewards/comparisons meaningless, and hide failures.

### 6.3 How to run an algorithm experiment (once implemented)

1. Add the algorithm behind an explicit flag/script with tests for mask
   legality, determinism, 2/3/4 players and `check_env`.
2. Run a smoke loop (`16–256` steps) and verify reports generate.
3. Train with the same stage/budget/opponents as the MaskablePPO champion
   (`--seed 42` and at least one second seed, e.g. `7`).
4. Evaluate both on the exact same fixed seeds, opponents, player counts and
   `max_steps`; record FPS/wall-clock and parameter count.
5. Promote only if the new algorithm beats or matches the champion with better
   stability/robustness and passes the promotion gate (§7.4). Otherwise archive
   and keep MaskablePPO.

---

## 7. Reports, analysis and files to read

Running `workflow.sh <stage>` produces this layout per stage:

```text
logs/<run>/
  progress.csv              # SB3 training + custom poka/* + eval/* metrics
  final_eval.json           # final paired evaluation, all opponents
  train.log

models/<run>.zip/.json      # final model + sidecar config
models/<run>_best.zip/.json/.eval.json   # best by fixed-seed mean eval win
models/<run>_<timesteps>.zip             # periodic checkpoints
models/<run>_snapshot_<timesteps>.zip    # frozen league snapshots
models/<run>_best.eval.json              # eval details for best checkpoint

reports/<run>/
  eval_best_*.json          # deterministic eval matrix per model/opponent
  eval_final_*.json
  eval_*_matrix.json        # combined matrix wrapper
  probe_best.json/.log      # behaviour probe
  probe_final.json/.log
  analysis_best.md/.json    # verdict, findings, probes, metric guide
  analysis_final.md/.json
  training_report.html      # dashboard + charts + analysis + metric guide
  charts/*.svg              # standalone charts
  analyze_*.log, visualize.log, eval_*.log

reports/workflow_summary.md # one-line decision history for every run
```

### 7.1 How to read an analysis report

`analysis_*.md` / `analysis_*.json` contains:

1. **Verdict** — mean held-out win rate, worst truncation/draw, warning count.
   It is a summary, not a promotion decision by itself.
2. **Run configuration** — exact flags/sidecar (players, opponent, gamma, GAE,
   LR, rollout, eval settings, obs schema, parent model, best checkpoint).
3. **Held-out evaluation** — per-matchup win/loss/draw/truncation, Wilson 95%
   CI, mean reward, mean moves, model hash and failure seeds. Promote only from
   fixed seeds with verified hashes.
4. **Training metrics** — latest/recent/earlier values and status (`good`,
   `watch`, `bad`, `info`) for outcomes, reward, episode lengths, entropy, KL,
   clip, explained variance, value/policy losses, learning rate, eval metrics.
5. **Findings and recommended changes** — automated symptom → evidence →
   likely cause → recommended change → what it affects. Treat these as
   hypotheses to confirm on fixed-seed eval, not blind commands.
6. **Behaviour probes** — outcomes, action shares, voluntary/forced pick rates,
   Ace usage, penalty response, chain/end-turn rates, phase breakdown and
   non-win seeds.
7. **Artifacts verified** — logs/evals/probes/model hashes so you can catch
   stale or duplicated weights before deciding.
8. **Metric guide** — every metric with meaning, healthy range, warning signs,
   what to change to improve it, and what that change affects.

The HTML dashboard (`training_report.html`) shows the same evaluation/analysis
sections, artifact warnings, interactive hover charts and the full metric
guide. Use `visualize.py` explicitly with `--logs`, `--eval`, and
`--analysis-json`; do not rely on stale default files.

### 7.2 Report pattern → best decision

| Observed pattern | Best decision |
| --- | --- |
| Eval win rate improves clearly on fixed seeds across opponents; CIs support it; KL/clip/entropy healthy; truncation/draw low; probe sane; hashes verified | **Promote** (after tests if code changed) |
| Eval win improves only vs one opponent, drops vs another | **Iterate**: diversify opponents (`mixed`/`pool`/league), keep current champion |
| Training rolling win much higher than held-out eval | **Do not promote**; evaluate deterministic vs stochastic, check overfit/opponent specialization and rolling-window noise |
| `explained_variance <= 0`, high value loss, long episodes | **Iterate on credit assignment** (gamma/GAE/rollout/critic), not longer timesteps |
| `approx_kl > 0.1` or sustained clip > 0.3–0.4 with reward drop | **Stop/reject/iterate** on lower LR, fewer epochs, larger rollout/batch and/or linear LR decay |
| Entropy collapsed near 0 while win stalls | **Iterate**: raise `ent_coef`, diversify opponents, inspect data volume |
| Truncation high or lengths pinned at `max_steps` | **Re-run** with higher matched `max_steps`; inspect stalling/failure seeds |
| High draw rate / high voluntary picks | **Iterate** on finishing/credit/opponents; replay failure seeds; do not change rules |
| Good 2p, weak 3p/4p | **Iterate** with multi-player training and evaluate all counts |
| Same eval numbers but hash/path mismatch or duplicate weights | **Invalid comparison**: regenerate eval with unique paths; fix artifacts before deciding |
| All health metrics good but eval CI overlaps baseline heavily | **Run more episodes** (500→1000) or another training seed; do not promote on noise |
| No warnings and stable improvement but only training-only report | **Run held-out eval + probe** before any promotion |

### 7.3 Best-model decision sheet

Fill this in for each candidate (or paste the `reports/workflow_summary.md`
row):

| Field | Candidate | Champion | Winner |
| --- | --- | --- | --- |
| Run name / stage | | | |
| Model path + SHA-256 | | | |
| Observation schema (`v1`/`v2`) | | | |
| Training config (gamma/GAE/LR/rollout/net/envs/opponents) | | | |
| Eval seeds / episodes / `max_steps` | | | |
| Win (95% CI) vs random | | | |
| Win (95% CI) vs heuristic | | | |
| Win (95% CI) vs mixed | | | |
| Win (95% CI) at other player counts | | | |
| Loss / draw / truncation rates | | | |
| Mean reward / mean moves | | | |
| Probe summary (voluntary picks, aces, penalties, phases, failure seeds) | | | |
| PPO health (KL, clip, entropy, explained variance, value loss) | | | |
| Artifact warnings / hash check | | | |
| Decision: PROMOTE / ITERATE / REJECT / NEED MORE EVAL | | | |

### 7.4 Promotion gate

Promote a model only when **all** are true:

1. **Outcome:** on the same fixed held-out seed set with enough episodes
   (500+), it improves over the current champion on the required opponent
   matrix, and the improvement is not explained by noise (check Wilson CIs;
   if CIs overlap heavily, increase episodes/seeds before deciding).
2. **Robustness:** no meaningful collapse against any built-in opponent or
   required player count (compare point estimates and CIs; document any
   trade-off explicitly).
3. **Health:** no sustained KL/spike, clip fraction, or entropy collapse;
   explained variance is improving/healthy; truncation and draw rates are low
   or understood.
4. **Behaviour:** probe shows no unexplained stalling, excessive voluntary
   picking, phase collapse or missing tactical responses.
5. **Contract/tests:** all tests and the 10,000-game fuzz test pass; rules and
   hidden-information contract unchanged; seeded determinism preserved.
6. **Artifacts:** unique run name, verified model path/hash, matching sidecar
   and obs version, best checkpoint from the correct run, no stale/duplicate
   warnings, web/eval load test succeeds.

Decision labels:

- **PROMOTE:** pass all gates; update champion + baseline; next iteration builds
  on it.
- **CONDITIONAL:** promising but CI/coverage unclear; run more eval episodes or
  a second training seed before promoting.
- **ITERATE:** clear single failure mode; archive candidate, change one major
  thing, repeat loop.
- **REJECT:** regression/collapse or clearly worse across matrix; archive and
  record why so the same experiment is not repeated blindly.

---

## 8. Command cookbook

### 8.1 Full workflow per stage

```bash
# Full listed defaults (long-running; override for smoke)
./workflow.sh stage0
./workflow.sh --timesteps 500000 --eval-episodes 500 stage1
./workflow.sh --timesteps 1000000 --eval-episodes 500 stage2
./workflow.sh --timesteps 1000000 --eval-episodes 500 --eval-players "3 2" stage3_3p
./workflow.sh --timesteps 2000000 --eval-episodes 500 --eval-players "4 2" stage3_4p

# Everything in sequence
./workflow.sh all

# Fast smoke of a stage
N_STEPS=32 BATCH_SIZE=16 N_EPOCHS=1 N_ENVS=2 HIDDEN=32 GAMMA=0.99 GAE_LAMBDA=0.95 ENT_COEF=0.01 \
  ./workflow.sh --timesteps 64 --eval-episodes 2 --probe-episodes 1 \
  --callback-episodes 1 --eval-freq 32 --max-steps 30 stage1
```

### 8.2 Manual single-run loop (same pipeline, explicit flags)

```bash
# 1. Train (unique names; fixed-seed eval callback + best checkpoint)
python train.py \
  --players 2 --opponent mixed --timesteps 500000 --seed 42 \
  --gamma 1.0 --gae-lambda 0.98 \
  --n-steps 4096 --batch-size 128 --n-epochs 10 \
  --ent-coef 0.02 --hidden 256 --n-envs 4 --vec-env dummy \
  --eval-freq 100000 --eval-episodes 100 --eval-seed 10000 \
  --log-dir logs/my_run --output models/my_run --best-output models/my_run_best \
  --save-freq 100000

# 2. Held-out matrix evaluation (best model; final also if different)
python evaluate.py --model models/my_run_best.zip --episodes 500 \
  --players 2 --opponent random heuristic mixed --seed 10000 --max-steps 1000 \
  --output reports/my_run/eval_best.json \
  --combined-output reports/my_run/eval_best_matrix.json

# 3. Behaviour probe
python probe.py --model models/my_run_best.zip --episodes 100 \
  --players 2 --opponent heuristic --seed 10000 --max-steps 1000 \
  --output reports/my_run/probe_best.json

# 4. Analyse -> Markdown + JSON report with findings and metric guide
python analyze.py \
  --logs logs/my_run/progress.csv \
  --evals reports/my_run/eval_best_2p_random.json \
          reports/my_run/eval_best_2p_heuristic.json \
          reports/my_run/eval_best_2p_mixed.json \
  --config models/my_run_best.json \
  --probe reports/my_run/probe_best.json \
  --output reports/my_run/analysis_best.md \
  --json-output reports/my_run/analysis_best.json

# 5. HTML dashboard + SVG charts
python visualize.py \
  --logs logs/my_run/progress.csv \
  --eval reports/my_run/eval_best_2p_random.json \
         reports/my_run/eval_best_2p_heuristic.json \
         reports/my_run/eval_best_2p_mixed.json \
  --analysis-json reports/my_run/analysis_best.json \
  --output reports/my_run/training_report.html \
  --charts-dir reports/my_run/charts \
  --title "Poka experiment: my_run"
```

### 8.3 Compare checkpoints on the same seeds

```bash
for step in 100000 200000 300000 400000 500000; do
  python evaluate.py \
    --model "models/my_run_${step}.zip" \
    --episodes 500 --players 2 --opponent random heuristic mixed \
    --seed 10000 --max-steps 1000 \
    --output "reports/my_run/eval_ckpt_${step}.json" \
    --combined-output "reports/my_run/eval_ckpt_${step}_matrix.json"
done
```

Or let the workflow do it:

```bash
./workflow.sh --eval-checkpoints --timesteps 500000 --eval-episodes 500 stage1
```

### 8.4 Continue/fine-tune or use a league

```bash
python train.py \
  --players 2 --opponent pool \
  --league-models models/champion_a.zip models/champion_b.zip \
  --init-from models/champion_a.zip \
  --timesteps 1000000 --seed 42 \
  --gamma 1.0 --gae-lambda 0.98 --n-steps 4096 --batch-size 128 \
  --hidden 256 --n-envs 4 --snapshot-freq 100000 \
  --log-dir logs/league_v2 --output models/league_v2 \
  --best-output models/league_v2_best
```

### 8.5 Human warm-up (optional)

```bash
# Record decisions (new records use v2 schema)
python play.py --players 2 --opponent heuristic --record data/human_2p.jsonl

python train.py \
  --players 2 --opponent heuristic --timesteps 300000 --seed 42 \
  --warmup-data data/human_2p.jsonl --bc-epochs 5 \
  --log-dir logs/warm_2p --output models/warm_2p --best-output models/warm_2p_best
```

Validate BC on held-out human records and compare final PPO eval on the fixed
benchmark before promoting; do not trust BC training accuracy alone.

---

## 9. Guardrails and final checklist

Before every experiment:

- [ ] One major change; hypothesis written down.
- [ ] Unique `--log-dir`, `--output`, `--best-output`, report directory.
- [ ] Same fixed eval seed set, episode count, opponents, player counts and
      `max_steps` as the champion benchmark.
- [ ] `pytest` passes after code/encoding/algorithm changes (fuzz included).
- [ ] `RULES.md` unchanged; no reward/truncation changes without approval;
      illegal actions still raise; hidden information still hidden; seeded
      determinism intact.

After every experiment:

- [ ] Read `analysis_*.md` verdict, evaluation table + CIs, training health,
      findings, probes and artifact warnings.
- [ ] Re-run/adjust only if a warning or unclear CI warrants it; never promote
      from rolling `poka/win_rate` alone or the newest checkpoint alone.
- [ ] Record the decision in `reports/workflow_summary.md` (or the decision
      sheet above).
- [ ] If promoted: update champion baseline and next hypothesis.
- [ ] If rejected/iterated: archive candidate and record the observed failure
      so the next loop changes the right thing.
