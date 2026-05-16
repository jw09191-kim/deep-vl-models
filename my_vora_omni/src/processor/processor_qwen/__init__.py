from .image_processor_qwen import (
    Qwen3VJepa2LImageProcessor,
    Qwen3VJepa2GImageProcessor,
    Qwen3VJepa21BImageProcessor,
    Qwen3VJepa21LImageProcessor,
    Qwen3VJepa21GImageProcessor,
)
from .video_processor_qwen import (
    Qwen3VJepa2LVideoProcessor,
    Qwen3VJepa2GVideoProcessor,
    Qwen3VJepa21BVideoProcessor,
    Qwen3VJepa21LVideoProcessor,
    Qwen3VJepa21GVideoProcessor,
)
from .processor_qwen import (
    Qwen3VLVJepa2LProcessor,
    Qwen3VLVJepa2GProcessor,
    Qwen3VLVJepa21BProcessor,
    Qwen3VLVJepa21LProcessor,
    Qwen3VLVJepa21GProcessor,
)
from transformers import AutoImageProcessor, AutoVideoProcessor

IMAGE_PROCESSORS = [
    Qwen3VJepa2LImageProcessor,
    Qwen3VJepa2GImageProcessor,
    Qwen3VJepa21BImageProcessor,
    Qwen3VJepa21LImageProcessor,
    Qwen3VJepa21GImageProcessor,
]

VIDEO_PROCESSORS = [
    Qwen3VJepa2LVideoProcessor,
    Qwen3VJepa2GVideoProcessor,
    Qwen3VJepa21BVideoProcessor,
    Qwen3VJepa21LVideoProcessor,
    Qwen3VJepa21GVideoProcessor,
]

GENERAL_PROCESSORS = [
    Qwen3VLVJepa2LProcessor,
    Qwen3VLVJepa2GProcessor,
    Qwen3VLVJepa21BProcessor,
    Qwen3VLVJepa21LProcessor,
    Qwen3VLVJepa21GProcessor,
]

for processor in IMAGE_PROCESSORS:
    AutoImageProcessor.register(
        processor.__name__,
        fast_image_processor_class=processor,
        exist_ok=True,
    )

for processor in VIDEO_PROCESSORS:
    AutoVideoProcessor.register(
        processor.__name__,
        video_processor_class=processor,
        exist_ok=True,
    )

__all__ = [p.__name__ for p in IMAGE_PROCESSORS + VIDEO_PROCESSORS + GENERAL_PROCESSORS]
