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
    def __init__(self, channels: int):
        super().__init__()
        self.conv_a = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv_b = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv_b(torch.relu(self.conv_a(torch.relu(x))))


class DownsampleStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.blocks = nn.Sequential(ResidualBlock(out_channels), ResidualBlock(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.pool(self.conv(x)))


class ActorCritic(nn.Module):
    def __init__(self, grid_size: int, input_channels: int, stage_channels=(32, 64, 64), hidden_size: int = 512):
        super().__init__()
        self.grid_size = grid_size
        stages, in_channels = [], input_channels
        for out_channels in stage_channels:
            stages.append(DownsampleStage(in_channels, out_channels))
            in_channels = out_channels
        self.cnn = nn.Sequential(*stages, nn.ReLU(), nn.Flatten())
        cnn_size = in_channels * (grid_size // 2 ** len(stage_channels)) ** 2

        self.scalar_encoder = nn.Sequential(nn.Linear(NUM_SCALARS, 64), nn.ReLU())
        self.torso = nn.Sequential(nn.Linear(cnn_size + 64, hidden_size), nn.ReLU())
        self.turn_head = nn.Linear(hidden_size, NUM_TURNS)
        self.boost_head = nn.Linear(hidden_size, NUM_BOOST)
        self.value_head = nn.Linear(hidden_size, 1)
        self._init_heads()

    def _init_heads(self) -> None:
        for head, gain in ((self.turn_head, 0.01), (self.boost_head, 0.01), (self.value_head, 1.0)):
            nn.init.orthogonal_(head.weight, gain)
            nn.init.zeros_(head.bias)
        # Start mostly not boosting: early random boosting starves small snakes of score.
        with torch.no_grad():
            self.boost_head.bias.copy_(torch.tensor([1.5, -1.5]))

    def forward(self, grid: torch.Tensor, scalars: torch.Tensor):
        # channels_last to match the weights: avoids layout conversions and cuts activation memory.
        image = (grid.float() / 255.0).contiguous(memory_format=torch.channels_last)
        features = torch.cat((self.cnn(image), self.scalar_encoder(scalars.float())), dim=-1)
        hidden = self.torso(features)
        return self.turn_head(hidden).float(), self.boost_head(hidden).float(), self.value_head(hidden).squeeze(-1).float()

    def act(self, grid: torch.Tensor, scalars: torch.Tensor, deterministic: bool = False):
        """Sample actions (N, 2) with their log-probs and value estimates."""
        turn_logits, boost_logits, value = self(grid, scalars)
        turn_dist, boost_dist = _categorical(turn_logits), _categorical(boost_logits)
        if deterministic:
            turn, boost = turn_logits.argmax(-1), boost_logits.argmax(-1)
        else:
            turn, boost = turn_dist.sample(), boost_dist.sample()
        log_prob = turn_dist.log_prob(turn) + boost_dist.log_prob(boost)
        return torch.stack((turn, boost), dim=-1), log_prob, value

    def evaluate(self, grid: torch.Tensor, scalars: torch.Tensor, actions: torch.Tensor):
        """Log-prob, entropy and value for given actions (N, 2)."""
        turn_logits, boost_logits, value = self(grid, scalars)
        turn_dist, boost_dist = _categorical(turn_logits), _categorical(boost_logits)
        log_prob = turn_dist.log_prob(actions[:, 0]) + boost_dist.log_prob(actions[:, 1])
        entropy = turn_dist.entropy() + boost_dist.entropy()
        return log_prob, entropy, value


def _categorical(logits: torch.Tensor) -> Categorical:
    # Argument validation runs a data-dependent check that breaks compiled graphs and syncs the GPU.
    return Categorical(logits=logits, validate_args=False)
