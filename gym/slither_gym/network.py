"""IMPALA-style residual CNN actor-critic.

Residual CNNs are more sample-efficient than ViTs at RL scale and cheap enough to run
for thousands of agents per step.
"""

import torch
from torch import nn
from torch.distributions import Categorical

from slither_gym.env import NUM_BOOST, NUM_TURNS
from slither_gym.observation import NUM_SCALARS


class ResidualBlock(nn.Module):
    """Adds a refinement to its input. The refinement starts at zero, so a new block passes its
    input through unchanged: that trains deep stacks smoothly and lets a trained network grow
    a block without changing what it does."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv_a = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv_b = nn.Conv2d(channels, channels, 3, padding=1)
        nn.init.zeros_(self.conv_b.weight)
        nn.init.zeros_(self.conv_b.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv_b(torch.relu(self.conv_a(torch.relu(x))))


class DownsampleStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, blocks: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.blocks = nn.Sequential(*(ResidualBlock(out_channels) for _ in range(blocks)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.pool(self.conv(x)))


Memory = tuple[torch.Tensor, torch.Tensor]  # LSTM (hidden, cell), each (N, memory_size)


class ActorCritic(nn.Module):
    """Image + scalars in, turn and boost distributions and a value out.

    With `memory_size` > 0 an LSTM runs beside the torso and adds its output to the torso's
    features, so the policy can track snakes that leave view and stick to a plan. Its output
    layer starts at zero: a memory policy made from a memoryless checkpoint acts exactly like it
    until training teaches the LSTM something worth adding.
    """

    def __init__(self, grid_size: int, input_channels: int, stage_channels=(32, 64, 64), hidden_size: int = 512,
                 memory_size: int = 0, scalar_size: int = NUM_SCALARS, blocks_per_stage: int = 2,
                 prediction_grid: int = 0):
        super().__init__()
        self.grid_size = grid_size
        self.memory_size = memory_size
        stages, in_channels = [], input_channels
        for out_channels in stage_channels:
            stages.append(DownsampleStage(in_channels, out_channels, blocks_per_stage))
            in_channels = out_channels
        self.cnn = nn.Sequential(*stages, nn.ReLU(), nn.Flatten())
        cnn_size = in_channels * (grid_size // 2 ** len(stage_channels)) ** 2

        self.scalar_encoder = nn.Sequential(nn.Linear(scalar_size, 64), nn.ReLU())
        self.torso = nn.Sequential(nn.Linear(cnn_size + 64, hidden_size), nn.ReLU())
        self.turn_head = nn.Linear(hidden_size, NUM_TURNS)
        self.boost_head = nn.Linear(hidden_size, NUM_BOOST)
        self.value_head = nn.Linear(hidden_size, 1)
        self._init_heads()
        # Registered after every memoryless layer, so their parameter order (and optimizer state
        # indices) match a memoryless checkpoint's.
        if memory_size:
            self.memory_cell = nn.LSTMCell(hidden_size, memory_size)
            self.memory_out = nn.Linear(memory_size, hidden_size)
            nn.init.zeros_(self.memory_out.weight)
            nn.init.zeros_(self.memory_out.bias)
        # Auxiliary output, trained but never acted on: where other snakes' heads will be.
        self.prediction_decoder = PredictionDecoder(hidden_size, prediction_grid) if prediction_grid else None

    def _init_heads(self) -> None:
        for head, gain in ((self.turn_head, 0.01), (self.boost_head, 0.01), (self.value_head, 1.0)):
            nn.init.orthogonal_(head.weight, gain)
            nn.init.zeros_(head.bias)
        # Start mostly not boosting: early random boosting starves small snakes of score.
        with torch.no_grad():
            self.boost_head.bias.copy_(torch.tensor([1.5, -1.5]))

    def initial_memory(self, batch: int, device: torch.device | str) -> Memory | None:
        if not self.memory_size:
            return None
        zeros = torch.zeros(batch, self.memory_size, device=device)
        return zeros, zeros.clone()

    def forward(self, grid: torch.Tensor, scalars: torch.Tensor, memory: Memory | None = None):
        """One decision for N snakes: turn logits, boost logits, value and the next memory."""
        features = self._features(grid, scalars)
        features, memory = self._remember(features, memory)
        return (*self._heads(features), memory)

    def act(self, grid: torch.Tensor, scalars: torch.Tensor, memory: Memory | None = None,
            deterministic: bool = False):
        """Sample actions (N, 2) with their log-probs, value estimates and the next memory."""
        turn_logits, boost_logits, value, memory = self(grid, scalars, memory)
        turn_dist, boost_dist = _categorical(turn_logits), _categorical(boost_logits)
        if deterministic:
            turn, boost = turn_logits.argmax(-1), boost_logits.argmax(-1)
        else:
            turn, boost = turn_dist.sample(), boost_dist.sample()
        log_prob = turn_dist.log_prob(turn) + boost_dist.log_prob(boost)
        return torch.stack((turn, boost), dim=-1), log_prob, value, memory

    def evaluate(self, grid: torch.Tensor, scalars: torch.Tensor, actions: torch.Tensor,
                 starts: torch.Tensor, memory: Memory | None):
        """Log-prob, entropy, value and opponent prediction for a rollout segment of T decisions by N snakes.

        grid (T, N, C, G, G), scalars (T, N, D), actions (T, N, 2); `starts` (T, N) marks the
        first decision of a new life, where memory resets; `memory` is what each snake held
        before the segment. Outputs are (T, N), and (T, N, cells) logits for the prediction
        (None without a prediction head).
        """
        steps, snakes = actions.shape[:2]
        features = self._features(grid.flatten(0, 1), scalars.flatten(0, 1))
        if self.memory_size:
            features = self._remember_sequence(features.view(steps, snakes, -1), starts, memory).flatten(0, 1)
        turn_logits, boost_logits, value = self._heads(features)
        turn_dist, boost_dist = _categorical(turn_logits), _categorical(boost_logits)
        flat_actions = actions.flatten(0, 1)
        log_prob = turn_dist.log_prob(flat_actions[:, 0]) + boost_dist.log_prob(flat_actions[:, 1])
        entropy = turn_dist.entropy() + boost_dist.entropy()
        predicted = None
        if self.prediction_decoder is not None:
            predicted = self.prediction_decoder(features).float().view(steps, snakes, -1)
        return log_prob.view(steps, snakes), entropy.view(steps, snakes), value.view(steps, snakes), predicted

    def _features(self, grid: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        # channels_last to match the weights: avoids layout conversions and cuts activation memory.
        image = (grid.float() / 255.0).contiguous(memory_format=torch.channels_last)
        return self.torso(torch.cat((self.cnn(image), self.scalar_encoder(scalars.float())), dim=-1))

    def _remember(self, features: torch.Tensor, memory: Memory | None) -> tuple[torch.Tensor, Memory | None]:
        if not self.memory_size:
            return features, None
        hidden, cell = self.memory_cell(features, memory)
        return features + self.memory_out(hidden), (hidden, cell)

    def _remember_sequence(self, features: torch.Tensor, starts: torch.Tensor, memory: Memory) -> torch.Tensor:
        outputs = []
        for step in range(features.shape[0]):
            memory = forget(memory, starts[step])
            remembered, memory = self._remember(features[step], memory)
            outputs.append(remembered)
        return torch.stack(outputs)

    def _heads(self, features: torch.Tensor):
        return (self.turn_head(features).float(), self.boost_head(features).float(),
                self.value_head(features).squeeze(-1).float())


class PredictionDecoder(nn.Module):
    """Features -> a grid x grid map of logits, drawn by upsampling a coarse map so neighbouring
    cells share structure (a head is near where it was heading), which a single linear layer
    mapping straight to every cell couldn't learn."""

    def __init__(self, hidden_size: int, grid: int, channels: int = 64):
        super().__init__()
        self.coarse = grid // 4
        self.channels = channels
        self.project = nn.Linear(hidden_size, channels * self.coarse**2)
        self.decode = nn.Sequential(
            nn.ReLU(), nn.Upsample(scale_factor=2), nn.Conv2d(channels, channels // 2, 3, padding=1),
            nn.ReLU(), nn.Upsample(scale_factor=2), nn.Conv2d(channels // 2, 1, 3, padding=1),
        )
        with torch.no_grad():  # start near the rate heads actually occupy cells (about 1%)
            self.decode[-1].bias.fill_(-4.6)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        coarse = self.project(features).view(-1, self.channels, self.coarse, self.coarse)
        return self.decode(coarse).flatten(1)


def forget(memory: Memory | None, mask: torch.Tensor) -> Memory | None:
    """Zero the memory of snakes where `mask` (N,) is set: they are starting a new life."""
    if memory is None:
        return None
    keep = (~mask).to(memory[0].dtype)[:, None]
    return memory[0] * keep, memory[1] * keep


def _categorical(logits: torch.Tensor) -> Categorical:
    # Argument validation runs a data-dependent check that breaks compiled graphs and syncs the GPU.
    return Categorical(logits=logits, validate_args=False)
