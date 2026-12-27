"""Differentiable weighted graphs and discrete center selection."""

import torch
from torch import Tensor
from torch.nn import functional as F


def grid_distances(height: int, width: int, device: torch.device) -> Tensor:
    ids = torch.arange(height * width, device=device)
    row, column = ids // width, ids % width
    return (row[:, None] - row).abs() + (column[:, None] - column).abs()


def build_graph(z: Tensor, height: int, width: int, k: int) -> tuple[Tensor, Tensor]:
    """Return symmetric conductances and squared distances of normalized features."""
    nodes = z.shape[-2]
    if nodes != height * width or nodes < 2:
        raise ValueError("Expected at least two nodes matching the spatial grid.")
    if not 0 <= k < nodes:
        raise ValueError("k must be between zero and the number of other nodes.")

    z = F.normalize(z, dim=-1)
    norm = z.square().sum(dim=-1, keepdim=True)
    distances = (norm + norm.mT - 2 * (z @ z.mT)).clamp_min(0)
    distances = (distances + distances.mT) * 0.5
    diagonal = torch.eye(nodes, dtype=torch.bool, device=z.device)
    distances = distances.masked_fill(diagonal, 0)

    ranks = distances.detach().masked_fill(diagonal, torch.inf)
    nearest = ranks.topk(k, dim=-1, largest=False).indices
    semantic = torch.zeros_like(distances, dtype=torch.bool).scatter(-1, nearest, True)
    spatial = grid_distances(height, width, z.device) == 1
    mask = semantic | semantic.mT | spatial
    return (torch.exp(-distances) + 1e-3) * mask, distances


def laplacian(adjacency: Tensor) -> Tensor:
    return torch.diag_embed(adjacency.sum(dim=-1)) - adjacency


def effective_resistance(laplacian_matrix: Tensor) -> Tensor:
    """Compute all pairwise resistances for a connected, undirected graph.

    The rank-one shift makes the system positive definite. Its constant term
    cancels when taking the quadratic form for a difference of two vertices.
    """
    nodes = laplacian_matrix.shape[-1]
    identity = torch.eye(nodes, dtype=laplacian_matrix.dtype, device=laplacian_matrix.device)
    factor = torch.linalg.cholesky(laplacian_matrix + 1.0 / nodes)
    inverse = torch.cholesky_solve(identity.expand_as(laplacian_matrix), factor)
    diagonal = inverse.diagonal(dim1=-2, dim2=-1)
    resistance = diagonal.unsqueeze(-1) + diagonal.unsqueeze(-2) - 2 * inverse
    return ((resistance + resistance.mT) * 0.5).clamp_min(0)


def leverage_scores(adjacency: Tensor, resistance: Tensor) -> tuple[Tensor, Tensor]:
    """Return A ⊙ R and its Foster normalization over unordered edges."""
    leverage = adjacency * resistance
    edge_count = (adjacency > 0).sum(dim=(-2, -1)).to(adjacency.dtype) / 2
    return leverage, leverage * (edge_count / (adjacency.shape[-1] - 1))[..., None, None]


@torch.no_grad()
def farthest_first(distances: Tensor, weighted_degree: Tensor, groups: int) -> Tensor:
    """Assign each node to a center. Every selected center owns its group."""
    batch_size, nodes, _ = distances.shape
    if not 1 <= groups <= nodes:
        raise ValueError("The number of groups must be between one and the number of nodes.")
    batch = torch.arange(batch_size, device=distances.device)
    center = weighted_degree.argmax(dim=-1)
    chosen = torch.zeros_like(weighted_degree, dtype=torch.bool)
    nearest = torch.full_like(weighted_degree, torch.inf)
    centers = []
    for index in range(groups):
        centers.append(center)
        chosen[batch, center] = True
        if index + 1 < groups:
            nearest = torch.minimum(nearest, distances[batch, center])
            center = nearest.masked_fill(chosen, -torch.inf).argmax(dim=-1)

    centers = torch.stack(centers, dim=-1)
    labels = distances.gather(-1, centers[:, None, :].expand(-1, nodes, -1)).argmin(-1)
    return labels.scatter(-1, centers, torch.arange(groups, device=distances.device).expand_as(centers))
