
import math
import torch
import torch.nn as nn


class DiffusionModel(nn.Module):
    def __init__(self, timesteps=100):
        super().__init__()
        self.timesteps = timesteps

        # Time embedding
        self.time_embedding = nn.Embedding(timesteps, 32)

        # Predict noise for CIFAR-10 RGB images (3 x 32 x 32)
        self.network = nn.Sequential(
            nn.Conv2d(35, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 3, kernel_size=3, padding=1)
        )

        self.register_buffer(
            "betas",
            torch.linspace(0.0001, 0.02, timesteps)
        )

        alphas = 1.0 - self.betas
        self.register_buffer("alphas", alphas)
        self.register_buffer(
            "alpha_bars",
            torch.cumprod(alphas, dim=0)
        )

    def forward(self, x, t):
        batch_size, _, height, width = x.shape

        t_emb = self.time_embedding(t)
        t_emb = t_emb.view(batch_size, 32, 1, 1)
        t_emb = t_emb.expand(-1, -1, height, width)

        model_input = torch.cat([x, t_emb], dim=1)
        return self.network(model_input)