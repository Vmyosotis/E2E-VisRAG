# E2E-VisRAG

Anonymous code release for an end-to-end visual RAG model built on Qwen2.5-VL.
Pretrained weights are not included. Train LoRA adapters and the fusion module
before reporting benchmark results.

## Core Files

- `e2e_visrag/differentiable_topk.py`: straight-through Top-K selector.
- `e2e_visrag/gated_fusion.py`: gated residual fusion for original and retrieval-adapted visual features.
- `e2e_visrag/E2EVisRAG.py`: Qwen2.5-VL end-to-end VisRAG architecture.
- `e2e_visrag/losses.py`: ColBERT MaxSim and InfoNCE loss.
- `e2e_visrag/utils/preprocess.py`: image-to-`vision_feats_path` preprocessing.
- `tests/test_random_init.py`: no-weight random initialization checks.

## Quick Start

```bash
cd E2E-VisRAG
python tests/test_random_init.py
```

Optional full model load:

```bash
MODEL_NAME_OR_PATH=Qwen/Qwen2.5-VL-3B-Instruct \
python tests/test_forward.py
```

Demo preprocessing and inference:

```bash
MODEL_NAME_OR_PATH=Qwen/Qwen2.5-VL-3B-Instruct \
python eval.py --force_preprocess --top_k 1
```

This command reads `demo/queries.json`, extracts visual features from
`demo/images/`, writes `demo/index.jsonl`, and runs retrieval plus generation.

## Training

All paths are command-line arguments or environment variables. No absolute local
paths are required.

```bash
DATA_ROOT=./data \
MODEL_NAME_OR_PATH=Qwen/Qwen2.5-VL-3B-Instruct \
bash scripts/train_stage1.sh
```

```bash
DATA_ROOT=./data \
MODEL_NAME_OR_PATH=Qwen/Qwen2.5-VL-3B-Instruct \
RETRIEVAL_LORA_PATH=./outputs/stage1-retrieval/final/lora_retrieval \
bash scripts/train_stage2.sh
```

Evaluation entry point:

```bash
MODEL_NAME_OR_PATH=Qwen/Qwen2.5-VL-3B-Instruct \
RETRIEVAL_LORA_PATH=./outputs/stage2-end2end/final/lora_retrieval \
GENERATION_LORA_PATH=./outputs/stage2-end2end/final/lora_generation \
FUSION_PATH=./outputs/stage2-end2end/final/gated_fusion.pt \
bash scripts/eval.sh
```

## Data Format

The training script expects an `index.jsonl` file. Each line should contain:

```json
{
  "question_id": "sample-id",
  "doc_id": "document-id",
  "question": "question text",
  "answers": ["answer text"],
  "vision_feats_path": "vision_feats/sample.pt"
}
```

`vision_feats_path` values should be relative to the dataset root or the
training/evaluation data directory.

## Notes

- Random seed defaults to `42`.
- The vision encoder and LM head are frozen.
- Retrieval LoRA, generation LoRA, and `GatedResidualFusion` are trainable in
  end-to-end mode.
