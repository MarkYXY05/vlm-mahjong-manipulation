"""Object-conditioned diffusion chunks and object-specific outcome predictions."""

import math
import torch
from torch import nn
from torch.nn import functional as F


class Objects(nn.Module):
    def __init__(self, d, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )

    def forward(self, objects, mask):
        x = self.net(objects)
        m = mask.unsqueeze(-1)
        pooled = torch.cat(
            ((x * m).sum(1) / m.sum(1).clamp_min(1), x.masked_fill(~m, -1e4).amax(1)),
            dim=-1,
        )
        return x, pooled


class Residual(nn.Module):
    def __init__(self, width, condition):
        super().__init__()
        self.conv1 = nn.Conv1d(width, width, 3, padding=1)
        self.conv2 = nn.Conv1d(width, width, 3, padding=1)
        self.norm1 = nn.GroupNorm(4, width)
        self.norm2 = nn.GroupNorm(4, width)
        self.condition = nn.Linear(condition, width)

    def forward(self, x, c):
        y = self.conv1(F.silu(self.norm1(x))) + self.condition(c).unsqueeze(-1)
        return x + self.conv2(F.silu(self.norm2(y)))


class Motor(nn.Module):
    def __init__(self, od, gd, width=80, ctx=96):
        super().__init__()
        self.objects = Objects(od, 48)
        self.condition = nn.Sequential(
            nn.Linear(96 + gd + 16, 132), nn.SiLU(), nn.Linear(132, ctx)
        )
        self.in_layer = nn.Conv1d(5, width, 3, padding=1)
        self.blocks = nn.ModuleList(Residual(width, ctx) for _ in range(3))
        self.out = nn.Sequential(
            nn.GroupNorm(4, width), nn.SiLU(), nn.Conv1d(width, 5, 3, padding=1)
        )
        t = torch.linspace(0, 1, 25)
        cos = torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
        self.register_buffer("alphas", (cos[1:] / cos[0]).clamp(0.0001, 0.9999))
        self.register_buffer("freq", torch.exp(torch.linspace(0, -math.log(10000), 8)))

    def forward(self, o, m, g, x, t):
        _, pool = self.objects(o, m)
        w = t[:, None] * self.freq[None, :]
        c = self.condition(torch.cat((pool, g, w.sin(), w.cos()), -1))
        y = self.in_layer(x.transpose(1, 2))
        for b in self.blocks:
            y = b(y, c)
        return self.out(y).transpose(1, 2)

    def loss(self, o, m, g, x, gen):
        t = torch.randint(len(self.alphas), (len(x),), generator=gen)
        noise = torch.randn(x.shape, generator=gen)
        c = self.alphas[t, None, None]
        y = c.sqrt() * x + (1 - c).sqrt() * noise
        v = c.sqrt() * noise - (1 - c).sqrt() * x
        return F.mse_loss(self(o, m, g, y, t), v)

    @torch.no_grad()
    def sample(self, o, m, g, horizon, gen):
        x = torch.randn((len(g), horizon, 5), generator=gen)
        for j in range(len(self.alphas) - 1, -1, -1):
            t = torch.full((len(g),), j, dtype=torch.long)
            c = self.alphas[j]
            v = self(o, m, g, x, t)
            clean = c.sqrt() * x - (1 - c).sqrt() * v
            eps = (1 - c).sqrt() * x + c.sqrt() * v
            prev = self.alphas[j - 1] if j else 1.0
            x = math.sqrt(prev) * clean + math.sqrt(1 - prev) * eps
        return x


class Critic(nn.Module):
    def __init__(self, od, gd, width=160):
        super().__init__()
        self.objects = Objects(od, 64)
        self.actions = nn.Sequential(
            nn.Conv1d(5, 48, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(48, 64, 3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.SiLU(),
        )
        self.ctx = nn.Sequential(
            nn.Linear(128 + 128 + gd, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.risk = nn.Sequential(
            nn.Linear(width + 64, 128), nn.SiLU(), nn.Linear(128, 1)
        )
        self.progress = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, o, m, g, a):
        x, p = self.objects(o, m)
        h = self.ctx(torch.cat((p, g, self.actions(a.transpose(1, 2))), -1))
        logits = self.risk(
            torch.cat((x, h[:, None, :].expand(-1, x.shape[1], -1)), -1)
        ).squeeze(-1)
        return self.progress(h).squeeze(-1), logits


def load_checkpoint(path):
    """Restore a TTG motor or critic from its saved feature dimensions on CPU."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    constructor = {"motor": Motor, "critic": Critic}[checkpoint["model_type"]]
    model = constructor(checkpoint["object_dim"], checkpoint["context_dim"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval()
