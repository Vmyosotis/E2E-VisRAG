import json
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from .tokenization import IGNORE_INDEX, tokenize_suffix_labels


class End2EndFeatureDataset(Dataset):
    """Dataset for pre-extracted visual features and QA pairs."""

    def __init__(
        self,
        index_path: str,
        data_root: str,
        max_samples: Optional[int] = None,
    ):
        self.index_path = index_path
        self.data_root = data_root
        self.max_samples = max_samples
        self.records = self._load_records()
        if max_samples is not None:
            self.records = self.records[:max_samples]

    def _load_records(self) -> List[Dict[str, Any]]:
        records = []
        with open(self.index_path, "r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    item = json.loads(line)
                    feature_path = item.get("vision_feats_path", "")
                    if not os.path.isabs(feature_path):
                        feature_path = os.path.join(self.data_root, feature_path)
                    if os.path.exists(feature_path):
                        item["vision_feats_path"] = feature_path
                        records.append(item)
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        item = self.records[index]
        answers = item.get("answers") or []
        return {
            "question_id": item.get("question_id", ""),
            "doc_id": item.get("doc_id", item.get("docId", "")),
            "query": item.get("question", item.get("query", "")),
            "answer": item.get("answer", answers[0] if answers else ""),
            "answers": answers,
            "vision_feats": torch.load(item["vision_feats_path"], map_location="cpu"),
        }


def stable_image_id(doc_id: str) -> int:
    value = 0
    for char in doc_id:
        value = (value * 131 + ord(char)) % 1_000_000_007
    return value


def collate_feature_batch(
    batch: List[Dict[str, Any]],
    tokenizer,
    max_seq_len: int = 512,
) -> Tuple[List[Dict[str, Any]], List[str], List[str], torch.Tensor, torch.Tensor]:
    valid = [
        item for item in batch
        if item.get("vision_feats") is not None
        and item.get("query", "").strip()
        and item.get("answer", "").strip()
    ]
    if not valid:
        return [], [], [], torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)

    vision_feats = []
    queries = []
    suffixes = []
    label_rows = []
    image_ids = []
    for item in valid:
        query = item["query"].strip()
        answer = item["answer"].strip()
        suffix, labels = tokenize_suffix_labels(tokenizer, query, answer, max_seq_len)
        vision_feats.append(item["vision_feats"])
        queries.append(query)
        suffixes.append(suffix)
        label_rows.append(labels)
        image_ids.append(stable_image_id(item.get("doc_id", "")))

    max_len = max(len(row) for row in label_rows)
    labels = torch.full((len(label_rows), max_len), IGNORE_INDEX, dtype=torch.long)
    for row_idx, row in enumerate(label_rows):
        labels[row_idx, : len(row)] = torch.tensor(row, dtype=torch.long)
    return (
        vision_feats,
        queries,
        suffixes,
        labels,
        torch.tensor(image_ids, dtype=torch.long),
    )
