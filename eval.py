import argparse
import os
from pathlib import Path
from typing import Dict

import torch

from e2e_visrag.E2EVisRAG import Qwen25VLE2EVisRAG, build_lora_config
from e2e_visrag.config import get_model_name_or_path
from e2e_visrag.utils.preprocess import load_records, preprocess_file


def parse_args():
    parser = argparse.ArgumentParser(description="Run E2E-VisRAG demo inference.")
    parser.add_argument("--model_name_or_path", default=get_model_name_or_path())
    parser.add_argument("--retrieval_lora_path", default=None)
    parser.add_argument("--generation_lora_path", default=None)
    parser.add_argument("--fusion_path", default=None)
    parser.add_argument("--top_k", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--demo_json", default="./demo/queries.json")
    parser.add_argument("--image_dir", default="./demo/images")
    parser.add_argument("--demo_output_dir", default="./demo")
    parser.add_argument("--index_path", default=None)
    parser.add_argument("--force_preprocess", action="store_true")
    parser.add_argument("--skip_preprocess", action="store_true")
    parser.add_argument("--device_map", default=None)
    return parser.parse_args()


def load_model(args) -> Qwen25VLE2EVisRAG:
    return Qwen25VLE2EVisRAG(
        model_name_or_path=args.model_name_or_path,
        processor_name_or_path=args.model_name_or_path,
        retrieval_lora_config=build_lora_config(),
        generation_lora_config=build_lora_config(),
        retrieval_lora_path=args.retrieval_lora_path or None,
        generation_lora_path=args.generation_lora_path or None,
        fusion_path=args.fusion_path or None,
        is_trainable=False,
        use_gradient_checkpointing=False,
        top_k=args.top_k,
        device_map=args.device_map,
    )


def resolve_feature_path(record: Dict, data_root: str) -> str:
    path = record["vision_feats_path"]
    if not os.path.isabs(path):
        path = os.path.join(data_root, path)
    return path


def prepare_index(args, model) -> str:
    default_index = os.path.join(args.demo_output_dir, "index.jsonl")
    if args.index_path:
        return args.index_path
    if args.skip_preprocess:
        return default_index
    return preprocess_file(
        input_path=args.demo_json,
        image_dir=args.image_dir,
        output_dir=args.demo_output_dir,
        model=model,
        force=args.force_preprocess,
    )


def main():
    args = parse_args()
    model = load_model(args)
    model.eval()

    index_path = prepare_index(args, model)
    records = load_records(index_path)
    if not records:
        raise ValueError(f"No records found in {index_path}")

    data_root = str(Path(index_path).parent)
    for record in records:
        query = record.get("question", record.get("query", "")).strip()
        if not query:
            continue
        feature_path = resolve_feature_path(record, data_root)
        vision_feats = torch.load(feature_path, map_location="cpu")
        result = model.generate_answer(
            query=query,
            pre_extracted_feats=vision_feats,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            return_details=True,
        )
        print(f"question_id: {record.get('question_id', '')}")
        print(f"vision_feats_path: {record.get('vision_feats_path', '')}")
        print(f"topk_idx: {result['topk_idx'].squeeze(0).tolist()}")
        print(f"scores: {[round(float(v), 4) for v in result['scores'].squeeze(0).detach().float().cpu()]}")
        print(f"question: {query}")
        print(f"answer: {result['answer']}")


if __name__ == "__main__":
    main()
