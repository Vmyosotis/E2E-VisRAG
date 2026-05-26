from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.nn import functional as F


def _mask_scores(
    scores: torch.Tensor,
    query_mask: Optional[torch.Tensor],
    doc_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    if doc_mask is not None:
        scores = scores.masked_fill(~doc_mask[None, :, None, :].bool(), -torch.inf)
    max_scores = scores.amax(dim=-1)
    if query_mask is not None:
        max_scores = max_scores.masked_fill(~query_mask[:, None, :].bool(), 0.0)
    return max_scores


def colbert_maxsim(
    query_features: torch.Tensor,
    query_mask: Optional[torch.Tensor],
    doc_features: torch.Tensor,
    doc_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute ColBERT MaxSim scores.

    Args:
        query_features: [B, Q, D]
        query_mask: [B, Q], 1 for valid query tokens.
        doc_features: [N, S, D]
        doc_mask: [N, S], 1 for valid document tokens.

    Returns:
        scores: [B, N]
        patch_scores: [B, N, S]
    """
    sim = torch.einsum("bqd,nsd->bnqs", query_features, doc_features)
    max_per_query = _mask_scores(sim, query_mask, doc_mask)
    if query_mask is not None:
        query_len = query_mask.sum(dim=1, keepdim=True).clamp(min=1).to(sim.dtype)
    else:
        query_len = torch.full(
            (query_features.shape[0], 1),
            query_features.shape[1],
            device=query_features.device,
            dtype=sim.dtype,
        )
    scores = max_per_query.sum(dim=-1) / query_len

    if query_mask is not None:
        sim = sim.masked_fill(~query_mask[:, None, :, None].bool(), -torch.inf)
    patch_scores = sim.amax(dim=2)
    if doc_mask is not None:
        patch_scores = patch_scores.masked_fill(~doc_mask[None, :, :].bool(), 0.0)
    return scores, patch_scores


class ColbertLoss(nn.Module):
    """ColBERT InfoNCE loss with optional hard-negative mining."""

    def __init__(
        self,
        temperature: float = 0.07,
        normalize_scores: bool = True,
        pos_aware_negative_filtering: bool = True,
        filter_threshold: float = 0.95,
        filter_factor: float = 0.5,
    ):
        super().__init__()
        self.temperature = temperature
        self.normalize_scores = normalize_scores
        self.pos_aware_negative_filtering = pos_aware_negative_filtering
        self.filter_threshold = filter_threshold
        self.filter_factor = filter_factor

    def forward(
        self,
        query_embeddings: torch.Tensor,
        doc_embeddings: torch.Tensor,
        query_attention_mask: Optional[torch.Tensor] = None,
        doc_attention_mask: Optional[torch.Tensor] = None,
        neg_doc_embeddings: Optional[torch.Tensor] = None,
        neg_doc_attention_mask: Optional[torch.Tensor] = None,
        hard_negative_k: Optional[int] = None,
        hard_negative_ratio: Optional[float] = None,
        batch_image_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = query_embeddings.shape[0]
        if doc_embeddings.shape[0] != batch_size:
            raise ValueError("The first B documents are expected to be positives.")

        scores, _ = colbert_maxsim(
            query_embeddings,
            query_attention_mask,
            doc_embeddings,
            doc_attention_mask,
        )
        scores = scores.clone()
        indices = torch.arange(batch_size, device=scores.device)
        pos_scores = scores[indices, indices]

        if self.pos_aware_negative_filtering:
            threshold = self.filter_threshold * pos_scores[:, None]
            high_neg_mask = scores > threshold
            high_neg_mask[indices, indices] = False
            scores[high_neg_mask] *= self.filter_factor

        in_batch_mask = torch.eye(batch_size, device=scores.device, dtype=torch.bool)
        if batch_image_ids is not None:
            in_batch_mask = in_batch_mask | (
                batch_image_ids[:, None] == batch_image_ids[None, :]
            )
        neg_scores = scores.masked_fill(in_batch_mask, -torch.inf)

        if neg_doc_embeddings is not None:
            ext_scores = self._external_scores(
                query_embeddings,
                neg_doc_embeddings,
                query_attention_mask,
                neg_doc_attention_mask,
            )
            neg_scores = torch.cat([neg_scores, ext_scores], dim=1)

        finite_mask = torch.isfinite(neg_scores)
        if not finite_mask.any(dim=1).all():
            replacement = pos_scores.detach().min() - 1.0
            neg_scores = torch.where(finite_mask, neg_scores, replacement)

        total_neg = neg_scores.shape[1]
        k = total_neg
        if hard_negative_k is not None:
            k = min(max(int(hard_negative_k), 1), total_neg)
        elif hard_negative_ratio is not None:
            k = min(max(int(total_neg * hard_negative_ratio), 1), total_neg)
        if k < total_neg:
            neg_scores = torch.topk(neg_scores, k=k, dim=1).values

        logits = torch.cat([pos_scores[:, None], neg_scores], dim=1)
        logits = logits / self.temperature
        labels = torch.zeros(batch_size, dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, labels)

    def _external_scores(
        self,
        query_embeddings: torch.Tensor,
        neg_doc_embeddings: torch.Tensor,
        query_mask: Optional[torch.Tensor],
        neg_doc_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        raw = torch.einsum("bqd,bmsd->bmqs", query_embeddings, neg_doc_embeddings)
        if neg_doc_mask is not None:
            raw = raw.masked_fill(~neg_doc_mask[:, :, None, :].bool(), -torch.inf)
        max_scores = raw.amax(dim=-1)
        if query_mask is not None:
            max_scores = max_scores.masked_fill(~query_mask[:, None, :].bool(), 0.0)
            q_len = query_mask.sum(dim=1, keepdim=True).clamp(min=1).to(raw.dtype)
        else:
            q_len = torch.full(
                (query_embeddings.shape[0], 1),
                query_embeddings.shape[1],
                device=query_embeddings.device,
                dtype=raw.dtype,
            )
        return max_scores.sum(dim=-1) / q_len
