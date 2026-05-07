from transformers import Qwen3VLProcessor
from my_vora_omni.src.processor.processor_qwen.image_processor_qwen import *
from my_vora_omni.src.processor.processor_qwen.video_processor_qwen import *


class Qwen3VLVJEPAProcessor(Qwen3VLProcessor):
    IMAGE_PROCESSOR_CLS = None
    VIDEO_PROCESSOR_CLS = None

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        processor = super().from_pretrained(
            pretrained_model_name_or_path, *args, **kwargs
        )
        processor.image_processor = cls.IMAGE_PROCESSOR_CLS()
        processor.video_processor = cls.VIDEO_PROCESSOR_CLS()
        return processor


class Qwen3VLVJepa2LProcessor(Qwen3VLVJEPAProcessor):
    IMAGE_PROCESSOR_CLS = Qwen3VJepa2LImageProcessor
    VIDEO_PROCESSOR_CLS = Qwen3VJepa2LVideoProcessor


class Qwen3VLVJepa2GProcessor(Qwen3VLVJEPAProcessor):
    IMAGE_PROCESSOR_CLS = Qwen3VJepa2GImageProcessor
    VIDEO_PROCESSOR_CLS = Qwen3VJepa2GVideoProcessor


class Qwen3VLVJepa21BProcessor(Qwen3VLVJEPAProcessor):
    IMAGE_PROCESSOR_CLS = Qwen3VJepa21BImageProcessor
    VIDEO_PROCESSOR_CLS = Qwen3VJepa21BVideoProcessor


class Qwen3VLVJepa21LProcessor(Qwen3VLVJEPAProcessor):
    IMAGE_PROCESSOR_CLS = Qwen3VJepa21LImageProcessor
    VIDEO_PROCESSOR_CLS = Qwen3VJepa21LVideoProcessor


class Qwen3VLVJepa21GProcessor(Qwen3VLVJEPAProcessor):
    IMAGE_PROCESSOR_CLS = Qwen3VJepa21GImageProcessor
    VIDEO_PROCESSOR_CLS = Qwen3VJepa21GVideoProcessor


__all__ = [
    "Qwen3VLVJepa2LProcessor",
    "Qwen3VLVJepa2GProcessor",
    "Qwen3VLVJepa21BProcessor",
    "Qwen3VLVJepa21LProcessor",
    "Qwen3VLVJepa21GProcessor",
]

if __name__ == "__main__":
    from PIL import Image

    processor = Qwen3VLVJepa21BProcessor.from_pretrained("Qwen/Qwen3.5-0.8B")

    # image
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
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    result = processor(images=[image], text=[text], return_tensors="pt")
    print("input_ids:", result["input_ids"].shape)
    print("pixel_values:", result["pixel_values"].shape)
    print("image_grid_thw:", result["image_grid_thw"])

    # video
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "text", "text": "Describe this video"},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    result = processor(
        videos=["my_vora_omni/examples/01_dog.mp4"],
        text=[text],
        return_tensors="pt",
        fps=10,
        max_frames=32,
    )
    print("input_ids:", result["input_ids"].shape)
    print("pixel_values_videos:", result["pixel_values_videos"].shape)
    print("video_grid_thw:", result["video_grid_thw"])

    import re

    def compress_tokens(text):
        return re.sub(
            r"(<\|[^>]+\|>)(\1)+",
            lambda m: f"{m.group(1)}x{m.group(0).count(m.group(1))}",
            text,
        )

    decoded = processor.tokenizer.decode(result["input_ids"][0])
    compressed = compress_tokens(decoded)

    formatted = re.sub(r"(<\d+\.\d+ seconds>)", r"\n\1", compressed)
    print(formatted)
