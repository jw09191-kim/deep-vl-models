from .image_processor_qwen import (
    Qwen3VJepa21BImageProcessor,
    Qwen3VJepa21LImageProcessor,
    Qwen3VJepa21GImageProcessor,
)
from .video_processor_qwen import (
    Qwen3VJepa21BVideoProcessor,
    Qwen3VJepa21LVideoProcessor,
    Qwen3VJepa21GVideoProcessor,
)
from .processor_qwen import (
    Qwen3VLVJepa21BProcessor,
    Qwen3VLVJepa21LProcessor,
    Qwen3VLVJepa21GProcessor,
)
from transformers import AutoImageProcessor, AutoVideoProcessor
from my_vora_omni.src.config.config_qwen import (
    VoRAQwen3_5VJepa21BConfig,
    VoRAQwen3_5VJepa21LConfig,
    VoRAQwen3_5VJepa21GConfig,
)

IMAGE_PROCESSORS = [
    Qwen3VJepa21BImageProcessor,
    Qwen3VJepa21LImageProcessor,
    Qwen3VJepa21GImageProcessor,
]

VIDEO_PROCESSORS = [
    Qwen3VJepa21BVideoProcessor,
    Qwen3VJepa21LVideoProcessor,
    Qwen3VJepa21GVideoProcessor,
]

GENERAL_PROCESSORS = [
    Qwen3VLVJepa21BProcessor,
    Qwen3VLVJepa21LProcessor,
    Qwen3VLVJepa21GProcessor,
]

_VJEPA21_MAP = [
    (Qwen3VJepa21BImageProcessor, Qwen3VJepa21BVideoProcessor, VoRAQwen3_5VJepa21BConfig),
    (Qwen3VJepa21LImageProcessor, Qwen3VJepa21LVideoProcessor, VoRAQwen3_5VJepa21LConfig),
    (Qwen3VJepa21GImageProcessor, Qwen3VJepa21GVideoProcessor, VoRAQwen3_5VJepa21GConfig),
]
for _img_cls, _vid_cls, _cfg_cls in _VJEPA21_MAP:
    AutoImageProcessor.register(_cfg_cls, fast_image_processor_class=_img_cls, exist_ok=True)
    AutoVideoProcessor.register(_cfg_cls, video_processor_class=_vid_cls, exist_ok=True)

__all__ = [p.__name__ for p in IMAGE_PROCESSORS + VIDEO_PROCESSORS + GENERAL_PROCESSORS]
