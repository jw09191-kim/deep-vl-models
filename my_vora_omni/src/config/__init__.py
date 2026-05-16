from .config import (
    VJEPA_PRESETS,
    VoRAVisionConfig,
)
from .config_qwen import (
    VoRAQwen3_5Config,
    VoRAQwen3_5VJepa21BConfig,
    VoRAQwen3_5VJepa21LConfig,
    VoRAQwen3_5VJepa21GConfig,
)
from .config_gemma import (
    VoRAGemma4Config,
    VoRAGemma4VJepa21BConfig,
    VoRAGemma4VJepa21LConfig,
    VoRAGemma4VJepa21GConfig,
)
from transformers import AutoConfig

CONFIGS = [
    VoRAVisionConfig,
    VoRAQwen3_5Config,
    VoRAQwen3_5VJepa21BConfig,
    VoRAQwen3_5VJepa21LConfig,
    VoRAQwen3_5VJepa21GConfig,
    VoRAGemma4Config,
    VoRAGemma4VJepa21BConfig,
    VoRAGemma4VJepa21LConfig,
    VoRAGemma4VJepa21GConfig,
]

for _config_cls in CONFIGS:
    AutoConfig.register(_config_cls.model_type, _config_cls, exist_ok=True)

__all__ = ["VJEPA_PRESETS", "CONFIGS"] + [c.__name__ for c in CONFIGS]
