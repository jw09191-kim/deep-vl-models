import os
import torch
from transformers import Lfm2VlProcessor
from transformers.image_processing_utils import BatchFeature

from .image_processor_liquid import (
Lfm2VJepa2LImageProcessor,
Lfm2VJepa2GImageProcessor,
Lfm2VJJEPA21BImageProcessor,
Lfm2VJJEPA21LImageProcessor,
Lfm2VJJEPA21GImageProcessor,
)
from .video_processor_liquid import (
Lfm2VJepa2LVideoProcessor,
Lfm2VJepa2GVideoProcessor,
Lfm2VJJEPA21BVideoProcessor,
Lfm2VJJEPA21LVideoProcessor,
Lfm2VJJEPA21GVideoProcessor,
)

_VIDEO_KWARGS = {"fps", "num_frames"}


class Lfm2VLVJEPAProcessor(Lfm2VlProcessor):
IMAGE_PROCESSOR_CLS = None
VIDEO_PROCESSOR_CLS = None

def apply_chat_template(
    self,
    conversation,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=False,
    return_tensors=None,
    **kwargs,
):
    images, videos = [], []
    for message in conversation:
        for item in message.get("content") or []:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "image":
                src = item.get("image") or item.get("url")
                if src:
                    images.append(src)
            elif item.get("type") == "video":
                src = item.get("video") or item.get("url")
                if src:
                    videos.append(src)

    # video 항목을 image로 변환해 LFM2 템플릿이 <image> 토큰을 출력하게 함
    converted = []
    for message in conversation:
        content = message.get("content") or []
        if isinstance(content, list):
            new_content = [
                {"type": "image"}
                if isinstance(item, dict) and item.get("type") == "video"
                else item
                for item in content
            ]
            converted.append({**message, "content": new_content})
        else:
            converted.append(message)

    tokenizer_kwargs = {k: v for k, v in kwargs.items() if k == "enable_thinking"}
    text = self.tokenizer.apply_chat_template(
        converted,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        **tokenizer_kwargs,
    )

    if not tokenize:
        return text

    return self.__call__(
        text=text,
        images=images or None,
        videos=videos or None,
        return_tensors=return_tensors,
        **{k: v for k, v in kwargs.items() if k in _VIDEO_KWARGS},
    )

def __call__(self, images=None, videos=None, text=None, **kwargs):
    inputs = {}
    # 각 <image> 플레이스홀더를 대체할 token_ids 리스트
    all_expansions: list[list[int]] = []

    if images is not None:
        if not isinstance(images, list):
            images = [images]
        images = self.image_processor.fetch_images(images)
        vision_inputs = self.image_processor(images=images, return_tensors="pt")
        inputs.update(vision_inputs.data)
        merge = self.image_processor.merge_size
        image_token_id = self.image_token_id
        for t, h, w in vision_inputs["image_grid_thw"].tolist():
            n = (h // merge) * (w // merge) * t
            all_expansions.append([image_token_id] * n)

    if videos is not None:
        if not isinstance(videos, list):
            videos = [videos]
        video_kwargs = {k: v for k, v in kwargs.items() if k in _VIDEO_KWARGS}
        vision_inputs = self.video_processor(
            videos=videos, return_tensors="pt", return_metadata=True, **video_kwargs
        )
        video_metadata_list = vision_inputs.pop("video_metadata", [])
        inputs.update(vision_inputs.data)

        tps = self.video_processor.temporal_patch_size
        merge = self.video_processor.merge_size
        image_token_id = self.image_token_id

        for i, (grid_t, h, w) in enumerate(vision_inputs["video_grid_thw"].tolist()):
            tokens_per_seg = (h // merge) * (w // merge)
            meta = video_metadata_list[i] if i < len(video_metadata_list) else None

            if meta and meta.fps and meta.frames_indices is not None:
                tube_starts = meta.frames_indices[::tps][:grid_t]
                timestamps = [int(s) / meta.fps for s in tube_starts]
            else:
                timestamps = [j / max(tps, 1) for j in range(grid_t)]

            expansion: list[int] = []
            for ts in timestamps:
                ts_ids = self.tokenizer.encode(
                    f"<{ts:.1f} seconds>", add_special_tokens=False
                )
                expansion.extend(ts_ids)
                expansion.extend([image_token_id] * tokens_per_seg)
            all_expansions.append(expansion)

    if text is not None:
        if isinstance(text, str):
            text = [text]
        image_token_id = self.image_token_id

        expanded_input_ids = []
        for prompt in text:
            if "<image>" not in prompt:
                prompt = "<image>" * len(all_expansions) + prompt

            parts = prompt.split("<image>")
            final_ids = []
            for i, part in enumerate(parts):
                final_ids.extend(
                    self.tokenizer.encode(part, add_special_tokens=False)
                )
                if i < len(parts) - 1 and i < len(all_expansions):
                    final_ids.extend(all_expansions[i])
            expanded_input_ids.append(final_ids)

        inputs["input_ids"] = torch.tensor(expanded_input_ids)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])

    return BatchFeature(inputs, tensor_type=kwargs.get("return_tensors", "pt"))

@classmethod
def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
    processor = super().from_pretrained(
        pretrained_model_name_or_path, *args, **kwargs
    )
    processor.image_processor = cls.IMAGE_PROCESSOR_CLS()
    processor.video_processor = cls.VIDEO_PROCESSOR_CLS()

    if getattr(processor, "chat_template", None) is None:
        jinja_path = os.path.join(
            pretrained_model_name_or_path, "chat_template.jinja"
        )
        if os.path.exists(jinja_path):
            with open(jinja_path) as f:
                processor.chat_template = f.read()

    if (
        processor.chat_template
        and 'item.type == "video"' not in processor.chat_template
    ):
        processor.chat_template = processor.chat_template.replace(
            '{%- if item.type == "image" -%}',
            '{%- if item.type == "image" or item.type == "video" -%}',
        )

    return processor


class Lfm2VLVJepa2LProcessor(Lfm2VLVJEPAProcessor):
IMAGE_PROCESSOR_CLS = Lfm2VJepa2LImageProcessor
VIDEO_PROCESSOR_CLS = Lfm2VJepa2LVideoProcessor


class Lfm2VLVJepa2GProcessor(Lfm2VLVJEPAProcessor):
IMAGE_PROCESSOR_CLS = Lfm2VJepa2GImageProcessor
VIDEO_PROCESSOR_CLS = Lfm2VJepa2GVideoProcessor


class Lfm2VLVJEPA21BProcessor(Lfm2VLVJEPAProcessor):
IMAGE_PROCESSOR_CLS = Lfm2VJJEPA21BImageProcessor
VIDEO_PROCESSOR_CLS = Lfm2VJJEPA21BVideoProcessor


class Lfm2VLVJEPA21LProcessor(Lfm2VLVJEPAProcessor):
IMAGE_PROCESSOR_CLS = Lfm2VJJEPA21LImageProcessor
VIDEO_PROCESSOR_CLS = Lfm2VJJEPA21LVideoProcessor


class Lfm2VLVJEPA21GProcessor(Lfm2VLVJEPAProcessor):
IMAGE_PROCESSOR_CLS = Lfm2VJJEPA21GImageProcessor
VIDEO_PROCESSOR_CLS = Lfm2VJJEPA21GVideoProcessor


__all__ = [
"Lfm2VLVJepa2LProcessor",
"Lfm2VLVJepa2GProcessor",
"Lfm2VLVJEPA21BProcessor",
"Lfm2VLVJEPA21LProcessor",
"Lfm2VLVJEPA21GProcessor",
]


if __name__ == "__main__":
from PIL import Image

processor = Lfm2VLVJEPA21LProcessor.from_pretrained("LiquidAI/LFM2.5-VL-450M")

# image: tokenize=False로 텍스트 먼저 받고 processor 별도 호출
image = Image.open("my_vora_omni/examples/01_dog.jpg")
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": "Describe this image"},
        ],
    }
]
text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
result = processor(images=[image], text=[text], return_tensors="pt")
print("=== image ===")
print("input_ids:", result["input_ids"].shape)
print("pixel_values:", result["pixel_values"].shape)
print("image_grid_thw:", result["image_grid_thw"])

# video: tokenize=False로 텍스트 먼저 받고 processor 별도 호출
messages = [
    {
        "role": "user",
        "content": [
            {"type": "video"},
            {"type": "text", "text": "Describe this video"},
        ],
    }
]
text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
result = processor(
    videos=["my_vora_omni/examples/01_dog.mp4"],
    text=[text],
    return_tensors="pt",
    fps=2,
)
print("=== video ===")
print("input_ids:", result["input_ids"].shape)
print("pixel_values_videos:", result["pixel_values_videos"].shape)
print("video_grid_thw:", result["video_grid_thw"])

import re

def show_tokens(token_ids):
    decoded = processor.tokenizer.decode(token_ids)
    # 연속된 <image> 토큰 압축: <image><image>... → <image>xN
    compressed = re.sub(
        r"(<image>)+",
        lambda m: f"<image>x{m.group(0).count('<image>')}",
        decoded,
    )
    # 타임스탬프 앞 줄바꿈
    return re.sub(r"(<\d+\.\d+ seconds>)", r"\n\1", compressed)

print(show_tokens(result["input_ids"][0]))
