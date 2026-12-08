"""Temporal baseline and a TGNS adaptation with a single SPY target."""

import torch
from torch import nn
from torch.nn import functional as F


class TemporalEncoder(nn.Module):
    def __init__(
        self, channels: int, lookback: int, width: int, embedding: int, heads: int, dropout: float
    ):
        super().__init__()
        self.conv = nn.Conv1d(channels, width, kernel_size=3, padding=1)
        self.position = nn.Parameter(torch.empty(lookback, width))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=2 * width,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.projection = nn.Linear(width, embedding)

    def forward(self, inputs: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        inputs = inputs.masked_fill(~observed.unsqueeze(-1), 0.0)
        tokens = self.conv(inputs.transpose(1, 2)).transpose(1, 2) + self.position
        padding = ~observed
        # Attention needs at least one readable key, even for an entirely missing node.
        padding[:, 0] &= observed.any(dim=1)
        tokens = self.transformer(tokens, src_key_padding_mask=padding)
        encoded = self.projection(tokens[:, -1])
        return encoded.masked_fill(~observed[:, -1, None], 0.0)


class GraphAttention(nn.Module):
    def __init__(self, embedding: int, heads: int, dropout: float, adjacency: torch.Tensor):
        super().__init__()
        self.register_buffer("adjacency", adjacency)
        self.register_buffer("self_links", torch.eye(len(adjacency), dtype=torch.bool))
        self.attention = nn.MultiheadAttention(
            embedding, heads, dropout=dropout, batch_first=True
        )
        self.heads = heads

    def forward(self, nodes: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        allowed = (self.adjacency & observed[:, None, :]) | self.self_links
        mask = (~allowed).repeat_interleave(self.heads, dim=0)
        attention, _ = self.attention(nodes, nodes, nodes, attn_mask=mask, need_weights=False)
        return attention.masked_fill(~observed.unsqueeze(-1), 0.0)


class TGNS(nn.Module):
    """Use concept and global asset attention to read out the SPY node."""

    def __init__(
        self, channels: int, lookback: int, width: int, embedding: int, heads: int,
        dropout: float, groups: tuple[str, ...]
    ):
        super().__init__()
        self.temporal = TemporalEncoder(channels, lookback, width, embedding, heads, dropout)
        same_concept = torch.tensor([[left == right for right in groups] for left in groups])
        self.concept_attention = GraphAttention(embedding, heads, dropout, same_concept)
        self.asset_attention = GraphAttention(embedding, heads, dropout, torch.ones_like(same_concept))
        self.concept_projection = nn.Linear(embedding, embedding)
        self.asset_projection = nn.Linear(embedding, embedding)
        self.output = nn.Linear(embedding, 1)

    def forward(self, inputs: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        batch, assets, lookback, channels = inputs.shape
        h0 = self.temporal(
            inputs.reshape(batch * assets, lookback, channels),
            observed.reshape(batch * assets, lookback),
        ).reshape(batch, assets, -1)
        available = observed[:, :, -1]
        unavailable = ~available.unsqueeze(-1)
        concept = self.concept_projection(self.concept_attention(h0, available))
        concept = concept.masked_fill(unavailable, 0.0)
        h1 = h0 - concept
        shared = self.asset_projection(self.asset_attention(h1, available))
        shared = shared.masked_fill(unavailable, 0.0)
        h2 = h1 - shared
        combined = F.elu(concept) + F.elu(shared) + F.elu(h2)
        return self.output(combined[:, 0]).squeeze(-1)


class TemporalSPY(nn.Module):
    def __init__(
        self, channels: int, lookback: int, width: int, embedding: int, heads: int, dropout: float
    ):
        super().__init__()
        self.temporal = TemporalEncoder(channels, lookback, width, embedding, heads, dropout)
        self.output = nn.Linear(embedding, 1)

    def forward(self, inputs: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        spy = self.temporal(inputs[:, 0], observed[:, 0])
        return self.output(F.elu(spy)).squeeze(-1)
