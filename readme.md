# Slither Gym

Reinforcement learning for slither-style arena games. A policy is trained by self-play in a
GPU-batched simulator, then plays the real game through a browser userscript.

![Slither Gym](./slither-gym.png)

## Why a simulator

The first version trained directly against the live game: one snake, about 6 decisions per
second, with network jitter in every transition. A few hours bought only tens of thousands
of noisy samples. The simulator in `gym/slither_gym/sim.py` steps hundreds of arenas
(16 snakes each) at once on the GPU. That gives orders of magnitude more data than the
live game, and the rules are exact, so rewards and deaths are known rather than inferred.

The simulator follows the movement and growth rules in the game's browser client. The
speed, turn and body constants are sent by the server when you join, so they live in
`GameConstants` (`--game.*` flags) with the current client's fallbacks as defaults:

| Mechanic | Model | Source |
| --- | --- | --- |
| Speed | cruise `(nsp1 + nsp2·scale)/4` units per 8 ms frame, boost `nsp3/4` (5.39, 0.4, 14 as the live server sent them) | client + live server |
| Turning | `mamu`·`(0.13 + 0.87·((7 − scale)/6)²)`·`min(1, speed/spangdv)` rad per frame toward the wanted heading | client |
| Steering | wanted heading quantised to 251 directions, as the client sends it | client |
| Growth | `fmlts`/`fpsls` tables map score to segments (score 10 = 2 segments, flat past `mscps` = 430 on the live server) | client + live server |
| Size | `scale = min(6, 1 + (segments − 2)/106)`, body width `29·scale` | client |
| Body | a new point every `msl` = 42 units; each new point pulls older points toward their newer neighbour by `cst` = 0.43 (ramping in over the 4th–7th newest), so bodies tighten and cut corners, settling ~24 units apart | client |
| View | widens as the snake grows, following the client camera zoom (`gsc`), up to ~1.7× | client |
| Arena | circle centred on `(grd, grd)` with border `flux_grd`; randomised radius in training | client + approximation |
| Collisions | head touching another body (radii × 0.85) or leaving the arena | approximation (server-side) |
| Boost cost, food values, death food | boost needs score ≥ 20 and drains score as food behind the tail; a dead snake leaves half its score as food | approximation (server-side) |

Rows marked server-side aren't in the client at all, so they're estimates until measured
from recorded play. Arena size, spawn sizes and sticky actions are randomised so the
policy doesn't overfit to one setting.

When the userscript joins a game it reports the server's live constants. If they differ
from the checkpoint's, the bridge prints the `--game.*` flags to retrain with.

## Environment

- **Observation**: egocentric 16×64×64 grid that rotates with the snake, so "ahead" is
  always up. It stacks two views of the same eight channels: a coarse one (radius 1000) to
  plan with and a fine one (radius 300, ~9 units per cell) that resolves the gaps between
  bodies, which matter when dodging, cutting off and coiling. Both widen as the snake grows,
  like the game's camera. Channels: food, other bodies (thickness), other heads (boosting or
  not), relative size of others, own body, outside the arena, and two motion channels with
  each other snake's heading relative to ours, drawn on its head. Eight scalars add score, size,
  boost availability, border distance and direction to the centre; six describe
  encirclement (how much of the circle round the head other bodies block, the widest gap's
  direction and width, and how tightly the snake holds its best-trapped victim and how many it
  is trapping; `--observation.enclosure`); then the policy's previous action (turn one-hot and boost), so it knows what it has committed to while that
  action is still taking effect.
  `--observation.fine_view_radius 0` turns the fine view off and `--observation.motion_channels false`
  the motion channels, and `--observation.previous_action false` the previous action (older
  checkpoints load that way). Resuming an older checkpoint with new inputs widens its input
  layers with zero weights for them, so it starts out playing exactly as before.
- **Action**: `MultiDiscrete([9, 2])`: a heading offset of 0, ±π/16, ±π/8, ±π/4 or ±π/2 from
  the current heading, and boost on/off. The snake turns toward the target at its size-limited
  turn rate, the same as steering at the cursor in the real game. It decides 15 times a second
  (`--arena.substeps_per_decision 2`), fast enough to dodge a snake cutting across; checkpoints
  trained before December 2026 decide 7.5 times a second, and the bridge tells the userscript
  which rate to keep. Each snake's actions take effect 0-2 decisions late, drawn per life
  (`--arena.action_delay_max`), like the live game's ping plus the bridge; steering targets
  are fixed when decided, as the bridge sends them.
- **Reward** (tuned for a predator, `--reward.*`): growth pays `ln(new score / old score)`,
  so doubling is worth the same at any size and getting huge stops paying. A kill pays
  `1 + 0.5·ln(victim score/10)`: 1 for a fresh snake, 3.3 for a 1,000-score one. Death costs
  `1 + 0.25·ln(score/10)`, gentle enough that a big snake still takes the risks hunting needs.
  Eating a dead snake's food pays a further 0.002 per unit, so the predator goes back to eat
  its kills; boost trails don't count, so this can't be farmed. Training logs
  `episode/prey_score` (total score of the snakes a life killed) and `episode/corpse_eaten`,
  and the gauntlet reports prey score per minute. Killing a bigger snake adds
  `giant_kill_bonus` (2) times ln(victim's score / killer's score): a small snake that cuts off
  a giant 100 times its size earns about 9 extra. To practise it, the last bot slot of every
  world always spawns as a behemoth of 5,000-25,000 score (`--arena.behemoths_per_world`);
  its corpse is worth up to 25 in corpse reward. The gauntlet plays without behemoths. Encirclement is shaped from 80% of a
  snake's circle blocked to fully closed: the trapped snake pays up to `entrapped_penalty`
  (0.5), and the snakes forming the trap gain up to `entrapping_reward` (0.5) weighted by their
  share of the wall and the victim's size, half as much again for each extra victim. Both are
  potential differences, paid as the trap tightens and returned as it loosens or the victim
  escapes, so trapping never pays more than finishing the kill.
- **Teams** (`--arena.team_size`, 1 by default for none): learners, and opponents, play in
  teams of consecutive slots. Teammates are drawn in their own channel, and each snake knows
  where up to two teammates are even out of view (`--observation.teammates`). A teammate's
  kill pays each other teammate within 1,000 units of the killer half of it (an assist) and
  others a tenth; a teammate within 1,200 units adds 0.1 to a potential-based cohesion reward,
  paid on closing in and returned on drifting off; a log-scaled regroup pull worth up to 0.5
  rewards closing on the nearest teammate from anywhere in the arena, every halving of the
  distance paying about the same (teammates' distance is read on a
  log scale out to 40 view radii); killing a teammate costs 2.0 plus 0.005 per point of its score, more than its corpse could
  ever pay back, and eating food from a teammate killed by a teammate costs 0.004 per point
  instead of paying (food from a teammate an enemy killed still pays). Teammates' bodies don't
  count as a trap,
  and a trap closed by several teammates credits each of them with the whole team's share.
  Only `--arena.team_world_share` of the worlds (half by default) play in teams; the rest
  play solo, so the policy stays as strong alone as with teammates. In half of the team
  worlds (`--arena.pack_world_share`) teammates spawn and respawn as far from each other as
  the arena allows, as on a live server, so the team has to find each other before hunting
  as a pack, and behemoths spawn only there (`--arena.behemoths_only_in_pack_worlds`), so
  the biggest prize sits where a team must regroup to take it. Being a pack pays for itself:
  a kill, or corpse food eaten, with a teammate within 1,500 units pays double and without
  three-quarters; every decision with no teammate within 2,500 costs
  0.01; and each snake's reward blends in a fifth of its team's mean (team spirit). Snakes
  without a living teammate, and solo worlds, are unaffected. The gauntlet plays teams
  with `--team-size N` and the bridge with `--team` (see below).
- **Opponents**: each arena mixes learners (current policy), opponents (frozen past
  policies from the league) and scripted bots. The league keeps recent snapshots (one per
  25 updates) and an archive across the whole run (one per 250); worlds are split into four
  groups that each play a different snapshot, chosen mostly by how often it still beats the
  learner (prioritised fictitious self-play). It's saved as `checkpoints/league.pt`, so it
  survives restarts. Exploiters (`--exploiter.*`, 36 worlds by default) are second policies
  trained only to beat the main one: each starts from the main policy's weights and plays its
  own worlds against a frozen copy of it. One that wins 60% of the kills between them joins the
  league, where it's picked often until the main policy learns to beat it, and the next
  exploiter starts from the main policy's new weights. Saved as `checkpoints/exploiter.pt`. Each bot gets a random personality when
  it spawns: a strategy plus randomised caution and boldness. Strategies
  (`--arena.bot_strategy_weights`):
  - **forager**: eats the best food nearby
  - **cautious**: looks further ahead, keeps away from bigger heads, never boosts
  - **scavenger**: races for high-value food such as death remains
  - **hunter**: cuts in front of similar-sized or smaller snakes, boosting in
  - **encircler**: a big snake that circles a much smaller one
  - **wanderer**: random drift with occasional boosts

  All of them dodge bodies and predicted head positions ahead of them, and turn back
  from the border.

## Training

PPO written for this setup (`train.py`): rollouts, GAE and updates stay on the GPU,
observations are stored as uint8, the network is an IMPALA-style ResNet run in bf16, and
the simulator and encoder are fused with `torch.compile`. Each of its three downsampling
stages (32, 64, 64 filters) is followed by `--network.blocks_per_stage` residual blocks (3 by
default; checkpoints from before December 2026 have 2). A residual block's refinement starts
at zero, so resuming a checkpoint with more blocks adds them as pass-throughs and the policy
plays exactly as trained. Adam's state is carried over by layer name.

The network has an LSTM memory (`--network.memory_size`, 256 by default, 0 for none) beside
its torso, so it can track snakes that leave view and keep to a plan. Minibatches then hold
whole learner rollouts, which the LSTM replays in order from the memory each learner had at
the start. Resuming a memoryless checkpoint adds the LSTM with a zero output layer, so the
policy starts out playing exactly as before.

An auxiliary output (`--network.opponent_prediction`) learns to predict where every other
snake's head will be a second ahead, as a 16×16 map of the coarse view, drawn by a small
upsampling decoder with cells holding a head weighted 10×. Targets come from the
rollout itself, and the loss (`--ppo.prediction_coef`, 0.5) shapes the shared layers to model
what opponents intend. Nothing acts on the prediction, and only training evaluates it.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU. `pyproject.toml` pulls the
CUDA 12.8 PyTorch build that RTX 50-series cards need. uv uses its own managed Python,
because Triton (behind `torch.compile`) needs its C headers.

```bash
cd gym
uv sync
uv run pytest            # CPU-only test suite
uv run slither-bench     # simulator throughput on your GPU
```

## Usage

```bash
# Train. Every config field can be overridden as --section.field
uv run slither-train --run-name first
uv run slither-train --run-name big --arena.num_worlds 256 --ppo.learning_rate 2e-4
uv run slither-train --resume runs/first/checkpoints/latest.pt

# Monitor
uv run tensorboard --logdir runs

# Watch a checkpoint play in the simulator, with the agent's observation channels
uv run slither-watch --checkpoint runs/first/checkpoints/latest.pt
uv run slither-watch     # scripted bots only (TAB cycles snakes; bots are coloured by strategy)

# Play the real game: start the bridge, then load client/script.js in Tampermonkey/Violentmonkey
uv run slither-bridge --checkpoint runs/first/checkpoints/latest.pt
# On a GPU it compiles first (about a minute), then decides in a few ms; it prints its
# decision times every 300 decisions. --device cpu --no-compile runs it on the CPU (~7 ms).

# A team: start the bridge with --team, then open the game in several tabs (userscript 0.8+).
# Every tab's snake plays on one team. Tabs report their snake and server; the bridge marks
# the others as teammates (adding ones out of view from their own reports) and points any tab
# on another server at the team's, which it joins on its next game.
uv run slither-bridge --checkpoint runs/first/checkpoints/latest.pt --team
```

Useful TensorBoard curves: `episode/final_score`, `episode/length`, `death_cause/*`
(who kills the learner: border, bots, past selves or current selves) and
`loss/explained_variance`.

### Measuring strength: the gauntlet

Training scores depend on the opponent pool, which strengthens as training goes on, so
they can fall while the policy improves. The gauntlet plays checkpoints under fixed rules:

```bash
uv run slither-gauntlet --run runs/first --every 200            # a run's progress
uv run slither-gauntlet runs/a/checkpoints/latest.pt runs/b/checkpoints/latest.pt --output ab.json
uv run slither-gauntlet --run runs/first --every 1000 --team-size 3   # each checkpoint in teams of 3
```

- **solo**: each checkpoint alone among scripted bots. The numbers are absolute, so they
  compare across gauntlet runs with the same settings.
- **league**: all checkpoints in the same worlds, plus bots. Elo comes from who killed whom
  (a Bradley-Terry fit), with the bots fixed at 1000.

The headline number is *score held*: the mean score of a checkpoint's snakes across every
decision. Kills, prey score and deaths are per minute of snake life, since lives often outlast
a match. Minutes rather than decisions, so checkpoints that decide at different rates compare:
the match ticks 15 times a second, and a checkpoint trained to decide 7.5 times a second keeps
steering at its last choice in between.

### Memory

Rollouts store observations as uint8: 16×64×64 is 64 KB per sample, so the default 128
worlds × 8 learners × 64 steps hold 4.3 GB, and a 192-world run with 32-step rollouts holds 3.2 GB.
If the GPU is shared, for example with a game running, lower `--arena.num_worlds` and
`--ppo.minibatch_size`. On Windows, overflowing VRAM spills silently into system memory
and runs about 100× slower.

## Layout

```
gym/
  slither_gym/
    mechanics.py    movement / growth formulas
    sim.py          batched arena simulator
    observation.py  egocentric grid encoder (shared by simulator and bridge)
    bots.py         scripted opponents
    env.py          self-play roles, action mapping, rewards
    network.py      IMPALA-CNN actor-critic with optional LSTM memory
    train.py        PPO trainer
    league.py       opponent league: recent and archived snapshots, prioritised picks
    opponents.py    plays the opponent slots, one snapshot per group of worlds
    exploiters.py   policies trained to beat the main one, graduating into its league
    enclosure.py    how encircled each snake is, for inputs and reward shaping
    prediction.py   opponent prediction targets and loss
    watch.py        pygame viewer
    bridge.py       websocket server for the real game
    gauntlet.py     checkpoint evaluation and Elo
    bench.py        throughput benchmark
  client/script.js  userscript that streams game state to the bridge
  tests/
```

## License

MIT. See [LICENCE](LICENCE).
