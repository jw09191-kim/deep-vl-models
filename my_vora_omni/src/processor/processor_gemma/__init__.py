from .image_processor_gemma import (
    Gemma4VJepa21BImageProcessor,
    Gemma4VJepa21LImageProcessor,
    Gemma4VJepa21GImageProcessor,
)
from .video_processor_gemma import (
    Gemma4VJepa21BVideoProcessor,
    Gemma4VJepa21LVideoProcessor,
    Gemma4VJepa21GVideoProcessor,
)
from .processor_gemma import (
    Gemma4VJepa21BProcessor,
    Gemma4VJepa21LProcessor,
    Gemma4VJepa21GProcessor,
)
from transformers import AutoImageProcessor, AutoVideoProcessor

IMAGE_PROCESSORS = [
    Gemma4VJepa21BImageProcessor,
    Gemma4VJepa21LImageProcessor,
    Gemma4VJepa21GImageProcessor,
]

VIDEO_PROCESSORS = [
    Gemma4VJepa21BVideoProcessor,
    Gemma4VJepa21LVideoProcessor,
    Gemma4VJepa21GVideoProcessor,
]

GENERAL_PROCESSORS = [
    Gemma4VJepa21BProcessor,
    Gemma4VJepa21LProcessor,
    Gemma4VJepa21GProcessor,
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
