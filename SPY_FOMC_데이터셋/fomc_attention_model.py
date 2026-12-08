"""Read market history with a query conditioned on the current FOMC release."""

import torch
from torch import nn


class FOMCAttention(nn.Module):
    def __init__(
        self, channels: int, lookback: int, width: int, heads: int, event_in_readout: bool = False,
        event_channels: int = 4,
    ):
        super().__init__()
        self.event_in_readout = event_in_readout
        self.market_projection = nn.Conv1d(channels, width, kernel_size=3, padding=1)
        self.position = nn.Parameter(torch.empty(lookback, width))
        nn.init.normal_(self.position, std=0.02)
        self.token_norm = nn.LayerNorm(width)
        self.event_embedding = nn.Sequential(
            nn.Linear(event_channels, 12, bias=False), nn.Tanh(), nn.Linear(12, width, bias=False)
        )
        self.query_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=0.1, batch_first=True)
        self.output = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 16), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(16, 1),
        )

    def forward(self, market: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
        tokens = self.market_projection(market.transpose(1, 2)).transpose(1, 2)
        tokens = self.token_norm(tokens + self.position)
        last = tokens[:, -1:]
        event_code = self.event_embedding(event).unsqueeze(1)
        query = last if self.event_in_readout else last + event_code
        context, _ = self.attention(self.query_norm(query), tokens, tokens, need_weights=False)
        hidden = last + context
        if self.event_in_readout:
            hidden = hidden + event_code
        return self.output(hidden).flatten()
