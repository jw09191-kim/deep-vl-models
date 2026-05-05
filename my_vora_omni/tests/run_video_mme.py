#!/usr/bin/env python3
import os
import sys
import json
import argparse
import re
import time
from pathlib import Path
from collections import defaultdict

import torch
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from my_vora_omni.src.model import (
    Qwen3_5VJEPALModel,
    Qwen3_5VJEPAGModel,
    Qwen3_5VJEPA21BModel,
    Qwen3_5VJEPA21LModel,
    Qwen3_5VJEPA21GModel,
    Gemma4VJEPALModel,
    Gemma4VJEPAGModel,
    Gemma4VJEPA21BModel,
    Gemma4VJEPA21LModel,
    Gemma4VJEPA21GModel,
    Lfm2VJEPALModel,
    Lfm2VJEPAGModel,
    Lfm2VJEPA21BModel,
    Lfm2VJEPA21LModel,
    Lfm2VJEPA21GModel,
)
from my_vora_omni.src.processor import (
    Qwen3VLVJepa2LProcessor,
    Qwen3VLVJepa2GProcessor,
    Qwen3VLVJepa21BProcessor,
    Qwen3VLVJepa21LProcessor,
    Qwen3VLVJepa21GProcessor,
    Gemma4VJepa2LProcessor,
    Gemma4VJepa2GProcessor,
    Gemma4VJEPA21BProcessor,
    Gemma4VJEPA21LProcessor,
    Gemma4VJEPA21GProcessor,
    Lfm2VLVJepa2LProcessor,
    Lfm2VLVJepa2GProcessor,
    Lfm2VLVJEPA21BProcessor,
    Lfm2VLVJEPA21LProcessor,
    Lfm2VLVJEPA21GProcessor,
)

_VORA_BY_FAMILY: dict[str, dict[str, tuple[type, type]]] = {
    "qwen": {
        "vitl": (Qwen3VLVJepa2LProcessor, Qwen3_5VJEPALModel),
        "vitg": (Qwen3VLVJepa2GProcessor, Qwen3_5VJEPAGModel),
        "vjepa21b": (Qwen3VLVJepa21BProcessor, Qwen3_5VJEPA21BModel),
        "vjepa21l": (Qwen3VLVJepa21LProcessor, Qwen3_5VJEPA21LModel),
        "vjepa21g": (Qwen3VLVJepa21GProcessor, Qwen3_5VJEPA21GModel),
    },
    "gemma": {
        "vitl": (Gemma4VJepa2LProcessor, Gemma4VJEPALModel),
        "vitg": (Gemma4VJepa2GProcessor, Gemma4VJEPAGModel),
        "vjepa21b": (Gemma4VJEPA21BProcessor, Gemma4VJEPA21BModel),
        "vjepa21l": (Gemma4VJEPA21LProcessor, Gemma4VJEPA21LModel),
        "vjepa21g": (Gemma4VJEPA21GProcessor, Gemma4VJEPA21GModel),
    },
    "lfm": {
        "vitl": (Lfm2VLVJepa2LProcessor, Lfm2VJEPALModel),
        "vitg": (Lfm2VLVJepa2GProcessor, Lfm2VJEPAGModel),
        "vjepa21b": (Lfm2VLVJEPA21BProcessor, Lfm2VJEPA21BModel),
        "vjepa21l": (Lfm2VLVJEPA21LProcessor, Lfm2VJEPA21LModel),
        "vjepa21g": (Lfm2VLVJEPA21GProcessor, Lfm2VJEPA21GModel),
    },
}

ENCODER_CHOICES = tuple(_VORA_BY_FAMILY["qwen"].keys())
ANSWER_RE = re.compile(r"\b([A-D])\b")
QUESTION_TEMPLATE = (
    "{question}\n"
    "A. {A}\nB. {B}\nC. {C}\nD. {D}\n"
    "Answer with the option's letter from the given choices directly."
)


def _family_from_model_path(model_path: str) -> str:
    mp = model_path.lower()
    if "gemma" in mp:
        return "gemma"
    if "qwen" in mp:
        return "qwen"
    if "lfm" in mp:
        return "lfm"
    raise ValueError(f"Could not infer backbone from model_path={model_path!r}")


def _post_process(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"https?://\S+|ftp://\S+|www\.\S+", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    return re.sub(r"[ \t]{2,}", " ", text)


def parse_answer(text: str) -> str:
    text = text.strip()
    m = ANSWER_RE.search(text)
    if m:
        return m.group(1)
    if text and text[0] in "ABCD":
        return text[0]
    return "X"


def load_videomme_hf(split: str = "test"):
    from datasets import load_dataset

    ds = load_dataset("lmms-lab/Video-MME", split=split, trust_remote_code=True)
    samples = []
    for row in ds:
        opts = {}
        for ch in row["options"]:
            letter, _, text = ch.partition(". ")
            opts[letter.strip()] = text.strip()
        samples.append(
            {
                "video_id": row["video_id"],
                "duration": row.get("duration", ""),
                "domain": row.get("domain", ""),
                "sub_category": row.get("sub_category", ""),
                "task_type": row.get("task_type", ""),
                "question_id": row.get("question_id", ""),
                "question": row["question"],
                "A": opts.get("A", ""),
                "B": opts.get("B", ""),
                "C": opts.get("C", ""),
                "D": opts.get("D", ""),
                "answer": row["answer"],
            }
        )
    return samples


def load_videomme_local(json_path: str):
    with open(json_path) as f:
        data = json.load(f)
    samples = []
    for item in data:
        if "questions" in item:
            for q in item["questions"]:
                opts = {}
                for ch in q.get("choices", []):
                    letter, _, text = ch.partition(". ")
                    opts[letter.strip()] = text.strip()
                samples.append(
                    {
                        "video_id": item["video_id"],
                        "duration": item.get("duration", ""),
                        "domain": item.get("domain", ""),
                        "task_type": q.get("task_type", ""),
                        "question_id": q.get("question_id", ""),
                        "question": q["question"],
                        "A": opts.get("A", ""),
                        "B": opts.get("B", ""),
                        "C": opts.get("C", ""),
                        "D": opts.get("D", ""),
                        "answer": q["answer"],
                    }
                )
        else:
            opts = {}
            for ch in item.get("choices", []):
                letter, _, text = ch.partition(". ")
                opts[letter.strip()] = text.strip()
            samples.append(
                {
                    "video_id": item["video_id"],
                    "duration": item.get("duration", ""),
                    "domain": item.get("domain", ""),
                    "task_type": item.get("task_type", ""),
                    "question_id": item.get("question_id", ""),
                    "question": item["question"],
                    "A": opts.get("A", ""),
                    "B": opts.get("B", ""),
                    "C": opts.get("C", ""),
                    "D": opts.get("D", ""),
                    "answer": item["answer"],
                }
            )
    return samples


def load_model_and_processor(model_path: str, encoder: str, device: str):
    family = _family_from_model_path(model_path)
    table = _VORA_BY_FAMILY[family]
    if encoder not in table:
        raise ValueError(
            f"Unknown encoder {encoder!r}; expected one of {ENCODER_CHOICES}"
        )
    proc_cls, model_cls = table[encoder]
    print(f"Loading processor from {model_path} ({family}, {encoder})...")
    processor = proc_cls.from_pretrained(model_path, trust_remote_code=True)
    print(f"Loading model ({model_cls.__name__}) from {model_path}...")
    model = model_cls.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()
    return model, processor, family


@torch.inference_mode()
def run_inference(
    model,
    processor,
    video_path: str,
    question_text: str,
    num_frames: int = 32,
    max_new_tokens: int = 256,
) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": str(video_path), "nframes": num_frames},
                {"type": "text", "text": question_text},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.05,
    )
    generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
    response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return _post_process(response)


def compute_accuracy(results: list) -> dict:
    by_duration = defaultdict(lambda: {"correct": 0, "total": 0})
    by_domain = defaultdict(lambda: {"correct": 0, "total": 0})
    overall = {"correct": 0, "total": 0}
    for r in results:
        correct = r["predicted"] == r["answer"]
        dur, dom = r.get("duration", "unknown"), r.get("domain", "unknown")
        by_duration[dur]["total"] += 1
        by_domain[dom]["total"] += 1
        overall["total"] += 1
        if correct:
            by_duration[dur]["correct"] += 1
            by_domain[dom]["correct"] += 1
            overall["correct"] += 1

    def acc(d):
        return round(d["correct"] / d["total"] * 100, 2) if d["total"] > 0 else 0.0

    return {
        "overall": {"accuracy": acc(overall), **overall},
        "by_duration": {
            k: {"accuracy": acc(v), **v} for k, v in sorted(by_duration.items())
        },
        "by_domain": {
            k: {"accuracy": acc(v), **v} for k, v in sorted(by_domain.items())
        },
    }


def print_summary(metrics: dict):
    print("\n" + "=" * 55)
    print("  Video-MME Results")
    print("=" * 55)
    ov = metrics["overall"]
    print(f"  Overall  : {ov['accuracy']:5.2f}%  ({ov['correct']}/{ov['total']})")
    print("-" * 55)
    for dur, v in metrics["by_duration"].items():
        print(f"  {dur:<10}: {v['accuracy']:5.2f}%  ({v['correct']}/{v['total']})")
    print("=" * 55)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--model_type", required=True, choices=list(ENCODER_CHOICES))
    p.add_argument("--video_dir", required=True)
    p.add_argument("--output_path", default="results/video_mme_results.json")
    p.add_argument("--data_path", default=None)
    p.add_argument("--num_frames", type=int, default=16)
    p.add_argument("--max_tiles", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--skip_missing", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ["FPS_MAX_FRAMES"] = str(args.num_frames)
    os.environ["IMAGE_MAX_TILES"] = str(args.max_tiles)
    os.makedirs(Path(args.output_path).parent, exist_ok=True)

    samples = (
        load_videomme_local(args.data_path) if args.data_path else load_videomme_hf()
    )
    if args.limit:
        samples = samples[: args.limit]
    print(f"Total questions: {len(samples)}")

    device = (
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, processor, family = load_model_and_processor(
        args.model_path, args.model_type, device
    )

    results = []
    start_time = time.time()

    for sample in tqdm(samples, desc="Evaluating"):
        video_id = sample["video_id"]
        video_path = Path(args.video_dir) / f"{video_id}.mp4"

        if not video_path.exists():
            if args.skip_missing:
                continue
            alts = list(Path(args.video_dir).glob(f"{video_id}.*"))
            if alts:
                video_path = alts[0]
            else:
                print(f"\n[WARN] Video not found: {video_path} — skipping")
                continue

        question_text = QUESTION_TEMPLATE.format(
            question=sample["question"],
            A=sample["A"],
            B=sample["B"],
            C=sample["C"],
            D=sample["D"],
        )

        try:
            raw_output = run_inference(
                model,
                processor,
                video_path=video_path,
                question_text=question_text,
                num_frames=args.num_frames,
                max_new_tokens=args.max_new_tokens,
            )
        except Exception as e:
            print(f"\n[WARN] Inference failed for {video_id}: {e}")
            raw_output = ""

        predicted = parse_answer(raw_output)
        results.append(
            {
                "video_id": video_id,
                "question_id": sample.get("question_id", ""),
                "duration": sample.get("duration", ""),
                "domain": sample.get("domain", ""),
                "task_type": sample.get("task_type", ""),
                "question": sample["question"],
                "answer": sample["answer"],
                "predicted": predicted,
                "raw_output": raw_output,
                "correct": predicted == sample["answer"],
            }
        )

    elapsed = time.time() - start_time
    metrics = compute_accuracy(results)
    print_summary(metrics)
    print(f"\nElapsed: {elapsed:.1f}s  ({elapsed / max(len(results), 1):.2f}s/sample)")

    with open(args.output_path, "w") as f:
        json.dump(
            {
                "model_path": args.model_path,
                "model_type": args.model_type,
                "backbone": family,
                "num_frames": args.num_frames,
                "max_tiles": args.max_tiles,
                "num_samples": len(results),
                "elapsed_sec": round(elapsed, 1),
                "metrics": metrics,
                "results": results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Results saved → {args.output_path}")


if __name__ == "__main__":
    main()
