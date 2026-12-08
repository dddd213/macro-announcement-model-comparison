"""Forecast a return by applying history-dependent slopes to today's market features."""

import torch
from torch import nn

from tgns_model import GraphAttention


class DynamicLinearSPY(nn.Module):
    """Keep the last forecast operation linear in the current market vector."""

    def __init__(
        self, base_coefficients: torch.Tensor, history_days: int, regime_features: int,
        mode: str, width: int = 16, heads: int = 4, max_adjustment: float = 0.1,
    ):
        super().__init__()
        self.features = len(base_coefficients) - 1
        self.mode = mode
        self.width = width
        self.max_adjustment = max_adjustment
        self.register_buffer("intercept", base_coefficients[0].clone())
        self.register_buffer("base_beta", base_coefficients[1:].clone())
        self.market_projection = nn.Linear(self.features, width)
        self.positions = nn.Parameter(torch.empty(history_days, width))
        self.coefficient_queries = nn.Parameter(torch.empty(self.features, width))
        nn.init.normal_(self.positions, std=0.02)
        nn.init.normal_(self.coefficient_queries, std=0.1)
        self.temporal_attention = nn.MultiheadAttention(width, heads, dropout=0.05, batch_first=True)
        self.slope_readout = nn.Linear(width, 1)
        nn.init.zeros_(self.slope_readout.weight)
        nn.init.zeros_(self.slope_readout.bias)
        if mode == "dense_regime":
            self.regime_projection = nn.Sequential(
                nn.Linear(regime_features, width), nn.Tanh(), nn.Linear(width, self.features * width)
            )
        elif mode == "graph_regime":
            self.regime_projection = nn.Linear(1, width)
            self.regime_ids = nn.Parameter(torch.empty(regime_features, width))
            nn.init.normal_(self.regime_ids, std=0.1)
            n_nodes = self.features + regime_features
            adjacency = torch.zeros(n_nodes, n_nodes, dtype=torch.bool)
            # Each slope node can read its own token and all slow economic nodes.
            adjacency[:self.features, self.features:] = True
            self.graph_attention = GraphAttention(width, heads, 0.05, adjacency)

    def coefficients(self, history: torch.Tensor, regime: torch.Tensor) -> torch.Tensor:
        history_tokens = self.market_projection(history) + self.positions
        queries = self.coefficient_queries.expand(len(history), -1, -1)
        context, _ = self.temporal_attention(queries, history_tokens, history_tokens, need_weights=False)
        feature_nodes = queries + context
        if self.mode == "dense_regime":
            feature_nodes = feature_nodes + self.regime_projection(regime).reshape(
                len(regime), self.features, self.width
            )
        elif self.mode == "graph_regime":
            economic_nodes = self.regime_projection(regime.unsqueeze(-1)) + self.regime_ids
            nodes = torch.cat((feature_nodes, economic_nodes), dim=1)
            observed = torch.ones(nodes.shape[:2], dtype=torch.bool, device=nodes.device)
            feature_nodes = feature_nodes + self.graph_attention(nodes, observed)[:, :self.features]
        correction = self.max_adjustment * torch.tanh(self.slope_readout(feature_nodes).squeeze(-1))
        return self.base_beta + correction

    def forward(
        self, market: torch.Tensor, history: torch.Tensor, regime: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        beta = self.coefficients(history, regime)
        return self.intercept + (market * beta).sum(dim=1), beta
