import torch
import torch.nn as nn


class GatedResidualFusion(nn.Module):
    """Fuse original visual features with retrieval-adapted visual features."""

    def __init__(
        self,
        dim: int,
        dtype: torch.dtype = torch.float32,
        gate_init: float = -1.3863,
        gate_noise_std: float = 0.02,
        projector_std: float = 1e-4,
    ):
        super().__init__()
        self.dim = dim
        self.projector = nn.Linear(dim, dim, bias=False, dtype=dtype)
        self.norm_raw = nn.LayerNorm(dim, dtype=dtype)
        self.norm_orig = nn.LayerNorm(dim, dtype=dtype)

        initial_gamma = torch.full((dim,), gate_init, dtype=torch.float32)
        if gate_noise_std > 0:
            initial_gamma = initial_gamma + torch.randn(dim) * gate_noise_std
        self.gamma = nn.Parameter(initial_gamma)
        nn.init.normal_(self.projector.weight, mean=0.0, std=projector_std)

    def forward(
        self, original_features: torch.Tensor, retrieval_features: torch.Tensor
    ) -> torch.Tensor:
        if original_features.shape != retrieval_features.shape:
            raise ValueError(
                "original_features and retrieval_features must have same shape: "
                f"{tuple(original_features.shape)} vs {tuple(retrieval_features.shape)}"
            )

        target_dtype = retrieval_features.dtype
        gate = torch.sigmoid(self.gamma.to(target_dtype))
        delta = self.norm_raw(retrieval_features) - self.norm_orig(original_features)
        projected_delta = self.projector(delta)
        return original_features + gate * projected_delta

    def gate_values(self) -> torch.Tensor:
        return torch.sigmoid(self.gamma.detach().float())
