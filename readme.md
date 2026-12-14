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

The simulator follows the game's movement and growth rules, using constants from the
browser client:

| Mechanic | Model |
| --- | --- |
| Speed | cruise `(5.39 + 0.4·scale)/4` units per 8 ms frame, boost `14/4` |
| Turning | `0.033` rad per frame × `0.13 + 0.87·((7 − scale)/6)²`: big snakes turn slowly |
| Growth | client `fmlts`/`fpsls` tables map score to segment count (score 10 = 2 segments, cap 411) |
| Size | `scale = min(6, 1 + (segments − 2)/106)`, body radius `14.5·scale` |
| Body | trail of points every 42 units along the head's path |
| Boost | needs score ≥ 20, costs score over time, drops it as food behind the tail |
| Death | head touches another body or leaves the circular arena; the body becomes food |

The server is authoritative and closed, so collision radii, boost cost and food values are
approximations (see `config.py`). Arena size, spawn sizes and sticky actions are
randomised so the policy doesn't overfit to one exact setting.

## Environment

- **Observation**: egocentric 6×64×64 grid that rotates with the snake, so "ahead" is
  always up. Channels: food, other bodies (thickness), other heads (boosting or not),
  relative size of others, own body, outside the arena. Eight scalars add score, size,
  boost availability, border distance and direction to the centre.
- **Action**: `MultiDiscrete([9, 2])`: a heading offset of 0, ±π/16, ±π/8, ±π/4 or ±π/2 from
  the current heading, and boost on/off. The snake turns toward the target at its size-limited
  turn rate, the same as steering at the cursor in the real game.
- **Reward**: `0.01 × Δscore` (boosting costs score) `+ 0.5` per kill, minus
  `1 + 0.5·ln(score/10)` on death, so losing a big snake hurts more.
- **Opponents**: each arena mixes learners (current policy), opponents (frozen past
  policies from a snapshot pool) and scripted bots that chase food and dodge bodies.

## Training

PPO written for this setup (`train.py`): rollouts, GAE and updates stay on the GPU,
observations are stored as uint8, the network is an IMPALA-style ResNet run in bf16, and
the simulator and encoder are fused with `torch.compile`.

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
uv run slither-watch     # scripted bots only

# Play the real game: start the bridge, then load client/script.js in Tampermonkey/Violentmonkey
uv run slither-bridge --checkpoint runs/first/checkpoints/latest.pt
```

Useful TensorBoard curves: `episode/final_score`, `episode/length`, `death_cause/*`
(who kills the learner: border, bots, past selves or current selves) and
`loss/explained_variance`.

### Memory

Default settings (128 worlds, 64-step rollouts, minibatch 4096) should need roughly 7 GB of VRAM (an estimate; not yet measured on an idle GPU).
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
    network.py      IMPALA-CNN actor-critic
    train.py        PPO trainer
    watch.py        pygame viewer
    bridge.py       websocket server for the real game
    bench.py        throughput benchmark
  client/script.js  userscript that streams game state to the bridge
  tests/
```

## License

MIT. See [LICENCE](LICENCE).
