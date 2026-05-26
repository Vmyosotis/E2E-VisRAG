import os
import sys

import torch
from torch.nn import functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from e2e_visrag import ColbertLoss, DifferentiableTopKSelector, GatedResidualFusion, colbert_maxsim


def test_maxsim():
    torch.manual_seed(42)
    query = F.normalize(torch.randn(3, 5, 16), dim=-1)
    docs = F.normalize(torch.randn(4, 7, 16), dim=-1)
    query_mask = torch.ones(3, 5)
    doc_mask = torch.ones(4, 7)

    scores, patch_scores = colbert_maxsim(query, query_mask, docs, doc_mask)
    assert scores.shape == (3, 4)
    assert patch_scores.shape == (3, 4, 7)
    assert torch.isfinite(scores).all()


def test_differentiable_topk_backward():
    torch.manual_seed(42)
    selector = DifferentiableTopKSelector(temperature=0.2)
    scores = torch.randn(2, 5, requires_grad=True)
    doc_features = torch.randn(5, 6, 8, requires_grad=True)
    original_features = torch.randn(5, 6, 8)
    doc_mask = torch.ones(5, 6)
    position_ids = torch.arange(5 * 6).view(1, 5, 6).expand(3, -1, -1)

    selected, selected_mask, topk_idx, selected_pos, selected_orig = selector(
        scores=scores,
        doc_features=doc_features,
        doc_mask=doc_mask,
        top_k=3,
        position_ids=position_ids,
        original_features=original_features,
    )
    loss = selected.square().mean() + selected_mask.mean()
    loss.backward()

    assert selected.shape == (2, 18, 8)
    assert selected_mask.shape == (2, 18)
    assert topk_idx.shape == (2, 3)
    assert selected_pos.shape == (3, 2, 18)
    assert selected_orig.shape == (2, 18, 8)
    assert scores.grad is not None and scores.grad.abs().sum() > 0
    assert doc_features.grad is not None and doc_features.grad.abs().sum() > 0


def test_gated_fusion_range_and_backward():
    torch.manual_seed(42)
    fusion = GatedResidualFusion(dim=8, dtype=torch.float32)
    original = torch.randn(2, 10, 8)
    retrieval = torch.randn(2, 10, 8, requires_grad=True)
    fused = fusion(original, retrieval)
    gate = fusion.gate_values()
    loss = fused.mean()
    loss.backward()

    assert fused.shape == original.shape
    assert torch.all(gate >= 0) and torch.all(gate <= 1)
    assert fusion.gamma.grad is not None
    assert retrieval.grad is not None


def test_colbert_loss_backward():
    torch.manual_seed(42)
    loss_fn = ColbertLoss()
    query_raw = torch.randn(4, 5, 16, requires_grad=True)
    docs_raw = torch.randn(4, 7, 16, requires_grad=True)
    query = F.normalize(query_raw, dim=-1)
    docs = F.normalize(docs_raw, dim=-1)
    query_mask = torch.ones(4, 5)
    doc_mask = torch.ones(4, 7)
    image_ids = torch.arange(4)

    loss = loss_fn(
        query_embeddings=query,
        doc_embeddings=docs,
        query_attention_mask=query_mask,
        doc_attention_mask=doc_mask,
        batch_image_ids=image_ids,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert query_raw.grad is not None
    assert docs_raw.grad is not None


def main():
    test_maxsim()
    test_differentiable_topk_backward()
    test_gated_fusion_range_and_backward()
    test_colbert_loss_backward()
    print("random-init checks passed")


if __name__ == "__main__":
    main()
