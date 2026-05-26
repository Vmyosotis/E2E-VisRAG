import os

import torch


def get_data_root() -> str:
    return os.environ.get("DATA_ROOT", "./data")


def get_model_name_or_path() -> str:
    return os.environ.get("MODEL_NAME_OR_PATH", "Qwen/Qwen2.5-VL-3B-Instruct")


DTYPE = torch.bfloat16
MAX_VISION_TOKEN_NUM = int(os.environ.get("MAX_VISION_TOKEN_NUM", "784"))
DEFAULT_TEMPERATURE = float(os.environ.get("RETRIEVAL_TEMPERATURE", "0.07"))
DEFAULT_DECODER_OUTPUT_DIM = int(os.environ.get("DECODER_OUTPUT_DIM", "2048"))
DEFAULT_OUTPUT_DIM = int(os.environ.get("RETRIEVAL_OUTPUT_DIM", "128"))
