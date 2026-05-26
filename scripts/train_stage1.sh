set -euo pipefail

python train.py \
  --stage retrieval \
  --train_index_path "${TRAIN_INDEX_PATH:-./data/train/index.jsonl}" \
  --train_data_dir "${TRAIN_DATA_DIR:-./data/train}" \
  --model_name_or_path "${MODEL_NAME_OR_PATH:-Qwen/Qwen2.5-VL-3B-Instruct}" \
  --output_dir "${OUTPUT_DIR:-./outputs/stage1-retrieval}" \
  "$@"
