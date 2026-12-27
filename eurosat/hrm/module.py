"""Local graph mixing and global diffusion through coarse groups."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .graph import (
    build_graph,
    effective_resistance,
    farthest_first,
    laplacian,
    leverage_scores,
)


class HRMv0(nn.Module):
    def __init__(
        self,
        dim: int = 128,
        graph_dim: int = 32,
        groups: int = 16,
        k: int = 8,
        *,
        resistance_weights: bool = True,
        resistance_partition: bool = True,
        hierarchy: bool = True,
        residual: bool = True,
        normalize: bool = True,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.groups = groups
        self.k = k
        self.resistance_partition = resistance_partition and hierarchy
        self.hierarchy = hierarchy
        self.norm = nn.LayerNorm(dim) if normalize else nn.Identity()
        self.graph_proj = nn.Linear(dim, graph_dim)
        self.local_proj = nn.Linear(dim, dim)
        self.global_proj = nn.Linear(dim, dim)
        self.fusion = nn.Linear(2 * dim, dim)
        self.alpha = nn.Parameter(torch.zeros(())) if resistance_weights else None
        self.tau = nn.Parameter(torch.zeros(()))
        self.gamma = nn.Parameter(torch.tensor(0.1)) if residual else None
        self.drop_path = nn.Identity()
        if drop_path:
            from torchvision.ops import StochasticDepth

            self.drop_path = StochasticDepth(drop_path, "row")

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        tokens = self.norm(x.flatten(2).transpose(1, 2))
        z = self.graph_proj(tokens)
        solve_dtype = torch.float64 if tokens.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=x.device.type, enabled=False):
            values = tokens.to(solve_dtype)
            adjacency, distances = build_graph(z.to(solve_dtype), height, width, self.k)
            fine_laplacian = laplacian(adjacency)
            resistance = (
                effective_resistance(fine_laplacian) if self.alpha is not None or self.resistance_partition else None
            )

            weights = adjacency
            if self.alpha is not None and resistance is not None:
                _, normalized = leverage_scores(adjacency, resistance)
                weights = adjacency * (1 + F.softplus(self.alpha.to(solve_dtype)) * normalized)
            local = (weights / weights.sum(dim=-1, keepdim=True)) @ values

            tau = F.softplus(self.tau.to(solve_dtype))
            if self.hierarchy:
                metric = resistance if self.resistance_partition and resistance is not None else distances
                labels = farthest_first(metric, adjacency.sum(-1), self.groups)
                assignment = F.one_hot(labels, self.groups).to(solve_dtype)
                coarse_laplacian = assignment.mT @ fine_laplacian @ assignment
                mass = torch.diag_embed(assignment.sum(dim=-2))
                pooled = torch.linalg.solve(mass + tau * coarse_laplacian, assignment.mT @ values)
                global_features = assignment @ pooled
            else:
                identity = torch.eye(height * width, device=x.device, dtype=solve_dtype)
                global_features = torch.linalg.solve(identity + tau * fine_laplacian, values)

        local = self.local_proj(local.to(tokens.dtype))
        global_features = self.global_proj(global_features.to(tokens.dtype))
        update = self.fusion(torch.cat((local, global_features), dim=-1))
        update = update.transpose(1, 2).reshape(batch, channels, height, width)
        return x + self.drop_path(self.gamma * update) if self.gamma is not None else update
