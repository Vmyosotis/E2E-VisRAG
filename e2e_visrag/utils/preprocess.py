import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_records(path: str) -> List[Dict[str, Any]]:
    """Load records from a JSON list or a JSONL file."""
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        return []
    if text[0] == "[":
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON list in {path}")
        return data
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def write_jsonl(records: Iterable[Dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for item in records:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def find_images(image_dir: str) -> List[str]:
    root = Path(image_dir)
    if not root.exists():
        return []
    return sorted(
        str(path)
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def resolve_image_path(record: Dict[str, Any], image_dir: str, all_images: List[str]) -> str:
    """Resolve an image path for a record.

    Records may provide `image_path`, `image_filename`, or `image`. For a tiny
    demo with exactly one image, that image is used as a fallback.
    """
    candidates = [
        record.get("image_path"),
        record.get("image_filename"),
        record.get("image"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = str(candidate)
        if not os.path.isabs(path):
            path = os.path.join(image_dir, path)
        if os.path.exists(path):
            return path

    doc_id = str(record.get("doc_id", record.get("docId", "")))
    if doc_id:
        for path in all_images:
            if Path(path).stem == doc_id:
                return path

    if len(all_images) == 1:
        return all_images[0]
    raise FileNotFoundError(
        "Could not resolve image for record. Add image_path/image_filename, "
        "or provide exactly one image in image_dir."
    )


def safe_feature_name(record: Dict[str, Any], image_path: str, index: int) -> str:
    key = (
        record.get("doc_id")
        or record.get("docId")
        or record.get("question_id")
        or Path(image_path).stem
        or f"sample-{index:06d}"
    )
    keep = [ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(key)]
    return "".join(keep).strip("_") or f"sample-{index:06d}"


def tensor_dict_to_cpu(features: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
        for key, value in features.items()
    }


@torch.no_grad()
def preprocess_records(
    records: List[Dict[str, Any]],
    image_dir: str,
    output_dir: str,
    model,
    force: bool = False,
    index_name: str = "index.jsonl",
) -> str:
    """Extract `vision_feats` files and write an index with `vision_feats_path`.

    Returns the generated index path.
    """
    all_images = find_images(image_dir)
    if not all_images:
        raise FileNotFoundError(f"No images found in {image_dir}")

    output_root = Path(output_dir)
    vision_dir = output_root / "vision_feats"
    vision_dir.mkdir(parents=True, exist_ok=True)

    processed = []
    image_cache: Dict[str, str] = {}
    for idx, record in enumerate(records):
        image_path = resolve_image_path(record, image_dir, all_images)
        feature_stem = safe_feature_name(record, image_path, idx)
        feature_path = vision_dir / f"{feature_stem}.pt"

        if image_path not in image_cache:
            if force or not feature_path.exists():
                image = Image.open(image_path).convert("RGB")
                features = model.pre_extract_vision_features([image])
                torch.save(tensor_dict_to_cpu(features), feature_path)
            image_cache[image_path] = str(feature_path)

        item = dict(record)
        item.setdefault("question_id", f"sample-{idx:06d}")
        item.setdefault("doc_id", feature_stem)
        item.setdefault("answers", [])
        item["image_path"] = os.path.relpath(image_path, output_root)
        item["vision_feats_path"] = os.path.relpath(image_cache[image_path], output_root)
        processed.append(item)

    index_path = str(output_root / index_name)
    write_jsonl(processed, index_path)
    return index_path


def preprocess_file(
    input_path: str,
    image_dir: str,
    output_dir: str,
    model,
    force: bool = False,
    index_name: str = "index.jsonl",
) -> str:
    records = load_records(input_path)
    return preprocess_records(
        records=records,
        image_dir=image_dir,
        output_dir=output_dir,
        model=model,
        force=force,
        index_name=index_name,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract E2E-VisRAG vision features.")
    parser.add_argument("--input", default="./demo/queries.json")
    parser.add_argument("--image_dir", default="./demo/images")
    parser.add_argument("--output_dir", default="./demo")
    parser.add_argument("--model_name_or_path", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    from e2e_visrag.config import get_model_name_or_path
    from e2e_visrag.E2EVisRAG import Qwen25VLE2EVisRAG, build_lora_config

    model = Qwen25VLE2EVisRAG(
        model_name_or_path=args.model_name_or_path or get_model_name_or_path(),
        processor_name_or_path=args.model_name_or_path or get_model_name_or_path(),
        retrieval_lora_config=build_lora_config(),
        generation_lora_config=build_lora_config(),
        is_trainable=False,
        use_gradient_checkpointing=False,
    )
    index_path = preprocess_file(
        input_path=args.input,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        model=model,
        force=args.force,
    )
    print(index_path)


if __name__ == "__main__":
    main()
