# Demo Data

This directory is a placeholder for a small public benchmark subset.

Expected layout:

```text
demo/
  images/
  queries.json
  index.jsonl
  vision_feats/
```

Run the demo preprocessing/inference entry point:

```bash
python eval.py --force_preprocess --top_k 1
```

The preprocessing step extracts `vision_feats/*.pt` from images and writes
`index.jsonl` with `vision_feats_path` for downstream training or evaluation.
Pretrained weights are not included.
