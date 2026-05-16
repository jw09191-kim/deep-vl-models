"""
VoRA Qwen3.5 — standalone inference test
Usage:
    python -m my_vora_omni.tests.test_hf <checkpoint_path> [--encoder vitl|vitg]
"""

import os
import re
import argparse

import torch
from my_vora_omni.src.model import (
    Qwen3_5VJepa21BModel,
    Qwen3_5VJepa21LModel,
    Qwen3_5VJepa21GModel,
    Gemma4VJepa2LModel,
    Gemma4VJepa2GModel,
    Gemma4VJepa21BModel,
    Gemma4VJepa21LModel,
    Gemma4VJepa21GModel,
    Lfm2VLVJepa2LModel,
    Lfm2VLVJepa2GModel,
    Lfm2VLVJEPA21BModel,
    Lfm2VLVJEPA21LModel,
    Lfm2VLVJEPA21GModel,
)
from my_vora_omni.src.processor import (
    Qwen3VLVJepa21BProcessor,
    Qwen3VLVJepa21LProcessor,
    Qwen3VLVJepa21GProcessor,
    Gemma4VJepa2LProcessor,
    Gemma4VJepa2GProcessor,
    Gemma4VJepa21BProcessor,
    Gemma4VJepa21LProcessor,
    Gemma4VJepa21GProcessor,
    Lfm2VLVJepa2LProcessor,
    Lfm2VLVJepa2GProcessor,
    Lfm2VLVJEPA21BProcessor,
    Lfm2VLVJEPA21LProcessor,
    Lfm2VLVJEPA21GProcessor,
)


def load_model(model_id: str, encoder: str = "vitl", device: str = "cuda"):
    if "qwen" in model_id:
        MODEL_MAP = {
            "vjepa21b": (Qwen3_5VJepa21BModel, Qwen3VLVJepa21BProcessor),
            "vjepa21l": (Qwen3_5VJepa21LModel, Qwen3VLVJepa21LProcessor),
            "vjepa21g": (Qwen3_5VJepa21GModel, Qwen3VLVJepa21GProcessor),
        }
    elif "gemma" in model_id:
        MODEL_MAP = {
            "vitl": (Gemma4VJepa2LModel, Gemma4VJepa2LProcessor),
            "vitg": (Gemma4VJepa2GModel, Gemma4VJepa2GProcessor),
            "vjepa21b": (Gemma4VJepa21BModel, Gemma4VJepa21BProcessor),
            "vjepa21l": (Gemma4VJepa21LModel, Gemma4VJepa21LProcessor),
            "vjepa21g": (Gemma4VJepa21GModel, Gemma4VJepa21GProcessor),
        }
    else:
        MODEL_MAP = {
            "vitl": (Lfm2VLVJepa2LModel, Lfm2VLVJepa2LProcessor),
            "vitg": (Lfm2VLVJepa2GModel, Lfm2VLVJepa2GProcessor),
            "vjepa21b": (Lfm2VLVJEPA21BModel, Lfm2VLVJEPA21BProcessor),
            "vjepa21l": (Lfm2VLVJEPA21LModel, Lfm2VLVJEPA21LProcessor),
            "vjepa21g": (Lfm2VLVJEPA21GModel, Lfm2VLVJEPA21GProcessor),
        }

    if encoder not in MODEL_MAP:
        raise ValueError

    ModelCls, ProcCls = MODEL_MAP[encoder]
    processor = ProcCls.from_pretrained(model_id, trust_remote_code=True)
    model = ModelCls.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True
    )
    model.eval()
    return model, processor


def _post_process(text: str) -> str:
    # <think>...</think> 블록 제거
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # URL 제거 (http/https/ftp/www 형태 모두 포함)
    text = re.sub(r"https?://\S+|ftp://\S+|www\.\S+", "", text)
    # 앞뒤 공백 제거
    text = text.strip()
    # 3개 이상 연속 줄바꿈 → 2개로 축약
    text = re.sub(r"\n{3,}", "\n\n", text)
    # 문장 내 과도한 공백 정리
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text


@torch.no_grad()
def generate(model, processor, messages, max_new_tokens=256):
    for msg in messages:
        if isinstance(msg["content"], str):
            msg["content"] = [{"type": "text", "text": msg["content"]}]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    tokens = processor.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    token_ids = inputs["input_ids"][0].tolist()

    from itertools import groupby

    token_data = list(zip(token_ids, tokens))

    print(f"{'Index':<6} | {'Token ID':<10} | {'Token String'}")
    print("-" * 45)

    current_idx = 0
    for (t_id, t_str), group in groupby(token_data):
        group_list = list(group)
        count = len(group_list)
        clean_token = t_str.replace(" ", " ")

        display_str = f"{clean_token} x{count}" if count > 1 else clean_token

        print(f"{current_idx:<6} | {t_id:<10} | {display_str}")
        current_idx += count

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.05,
    )

    # Strip input tokens
    generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return _post_process(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="Path to merged checkpoint")
    parser.add_argument(
        "--encoder",
        default="vitl",
        choices=["vitl", "vitg", "vjepa21b", "vjepa21l", "vjepa21g"],
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    print(f"Loading model from {args.checkpoint} (encoder={args.encoder})...")
    model, processor = load_model(args.checkpoint, args.encoder, device=args.device)
    print("Model loaded.\n")

    print("=" * 60)
    print("[Test 3] Video")
    print("=" * 60)
    video_path = "my_vora_omni/examples/01_dog.mp4"
    if os.path.exists(video_path):
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "You are a helpful assistant."}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": video_path},
                    {"type": "text", "text": "Describe this video in details."},
                ],
            },
        ]
        response = generate(model, processor, messages, args.max_new_tokens)
        print(f"Response: {response}\n")
    else:
        print(f"Skipped (file not found: {video_path})\n")

    print("All tests done.")


if __name__ == "__main__":
    main()
