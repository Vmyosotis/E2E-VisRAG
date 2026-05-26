from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.nn import functional as F


class DifferentiableTopKSelector(nn.Module):
    """Straight-through differentiable Top-K selector.

    Forward selection uses hard Top-K indices. Backward gradients follow a
    sequential softmax relaxation, allowing generation loss to flow back into
    retrieval scores and selected document features.
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        scores: torch.Tensor,
        doc_features: torch.Tensor,
        doc_mask: torch.Tensor,
        top_k: int,
        position_ids: Optional[torch.Tensor] = None,
        original_features: Optional[torch.Tensor] = None,
        temperature: Optional[float] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        if scores.dim() != 2:
            raise ValueError(f"scores must be [B, N], got {tuple(scores.shape)}")
        if doc_features.dim() != 3:
            raise ValueError(
                f"doc_features must be [N, S, D], got {tuple(doc_features.shape)}"
            )
        if doc_mask.shape != doc_features.shape[:2]:
            raise ValueError(
                "doc_mask must match doc_features first two dimensions: "
                f"{tuple(doc_mask.shape)} vs {tuple(doc_features.shape[:2])}"
            )

        batch_size, num_docs = scores.shape
        seq_len, hidden_size = doc_features.shape[1], doc_features.shape[2]
        k = min(max(int(top_k), 1), num_docs)
        temp = self.temperature if temperature is None else temperature
        dtype = scores.dtype
        device = scores.device

        logits = scores / max(float(temp), 1e-8)
        soft_choices = torch.zeros(batch_size, k, num_docs, device=device, dtype=dtype)
        hard_choices = torch.zeros_like(soft_choices)
        taken = torch.zeros(batch_size, num_docs, device=device, dtype=dtype)

        for slot in range(k):
            current_logits = logits + (1.0 - taken + 1e-8).log()
            probs = F.softmax(current_logits, dim=-1)
            soft_choices[:, slot, :] = probs

            index = current_logits.argmax(dim=-1, keepdim=True)
            hard = torch.zeros(batch_size, num_docs, device=device, dtype=dtype)
            hard.scatter_(-1, index, 1.0)
            hard_choices[:, slot, :] = hard
            taken = torch.clamp(taken + hard.detach(), max=1.0)

        weights = hard_choices + (soft_choices - soft_choices.detach())

        feature_weights = weights.to(doc_features.dtype)
        selected = torch.einsum("bkn,nsd->bksd", feature_weights, doc_features)
        selected = selected.reshape(batch_size, k * seq_len, hidden_size)

        selected_mask = torch.einsum("bkn,ns->bks", weights, doc_mask.to(dtype))
        selected_mask = selected_mask.reshape(batch_size, k * seq_len)

        selected_original = None
        if original_features is not None:
            if original_features.shape != doc_features.shape:
                raise ValueError(
                    "original_features must match doc_features shape: "
                    f"{tuple(original_features.shape)} vs {tuple(doc_features.shape)}"
                )
            selected_original = torch.einsum(
                "bkn,nsd->bksd", feature_weights.to(original_features.dtype), original_features
            )
            selected_original = selected_original.reshape(
                batch_size, k * seq_len, hidden_size
            )

        topk_indices = hard_choices.argmax(dim=-1)
        selected_positions = None
        if position_ids is not None:
            if position_ids.shape != (3, num_docs, seq_len):
                raise ValueError(
                    "position_ids must be [3, N, S], got "
                    f"{tuple(position_ids.shape)}"
                )
            flat_idx = topk_indices.reshape(-1)
            selected_pos = position_ids[:, flat_idx, :].view(3, batch_size, k, seq_len)
            pos_stride = int(position_ids.max().item()) + 1
            offsets = (
                torch.arange(k, device=device).view(1, 1, k, 1) * pos_stride
            )
            selected_positions = (selected_pos + offsets).view(
                3, batch_size, k * seq_len
            )

        return (
            selected,
            selected_mask,
            topk_indices,
            selected_positions,
            selected_original,
        )
