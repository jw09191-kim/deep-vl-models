from .model_base import VJEPA2VisualModule

from .model_qwen import (
    Qwen3_5VJEPAInnerModel,
    Qwen3_5VJEPAModel,
    Qwen3_5VJepa21BModel,
    Qwen3_5VJepa21LModel,
    Qwen3_5VJepa21GModel,
)
from .model_gemma import (
    Gemma4VJEPAInnerModel,
    Gemma4VJEPAModel,
    Gemma4VJepa21BModel,
    Gemma4VJepa21LModel,
    Gemma4VJepa21GModel,
    Gemma4VJepa2LModel,
    Gemma4VJepa2GModel,
)
from .model_liquid import (
    Lfm2VLVJEPAInnerModel,
    Lfm2VLVJEPAModel,
    Lfm2VLVJepa2LModel,
    Lfm2VLVJepa2GModel,
    Lfm2VLVJEPA21BModel,
    Lfm2VLVJEPA21LModel,
    Lfm2VLVJEPA21GModel,
)
from .model_liquid import (
    Lfm2VLVJEPAInnerModel,
    Lfm2VLVJEPAModel,
    Lfm2VLVJepa2LModel,
    Lfm2VLVJepa2GModel,
    Lfm2VLVJEPA21BModel,
    Lfm2VLVJEPA21LModel,
    Lfm2VLVJEPA21GModel,
)

from transformers import AutoModelForCausalLM
from my_vora_omni.src.config.config_qwen import (
    VoRAQwen3_5VJepa21BConfig,
    VoRAQwen3_5VJepa21LConfig,
    VoRAQwen3_5VJepa21GConfig,
)

_MODEL_CONFIG_MAP = [
    (Qwen3_5VJepa21BModel, VoRAQwen3_5VJepa21BConfig),
    (Qwen3_5VJepa21LModel, VoRAQwen3_5VJepa21LConfig),
    (Qwen3_5VJepa21GModel, VoRAQwen3_5VJepa21GConfig),
]
for _model_cls, _cfg_cls in _MODEL_CONFIG_MAP:
    AutoModelForCausalLM.register(_cfg_cls, _model_cls, exist_ok=True)

EXPORTED_MODELS = (
    VJEPA2VisualModule,
    Qwen3_5VJEPAInnerModel,
    Qwen3_5VJEPAModel,
    Qwen3_5VJepa21BModel,
    Qwen3_5VJepa21LModel,
    Qwen3_5VJepa21GModel,
    Gemma4VJEPAInnerModel,
    Gemma4VJEPAModel,
    Gemma4VJepa21BModel,
    Gemma4VJepa21LModel,
    Gemma4VJepa21GModel,
    Gemma4VJepa2LModel,
    Gemma4VJepa2GModel,
    Lfm2VLVJEPAInnerModel,
    Lfm2VLVJEPAModel,
    Lfm2VLVJepa2LModel,
    Lfm2VLVJepa2GModel,
    Lfm2VLVJEPA21BModel,
    Lfm2VLVJEPA21LModel,
    Lfm2VLVJEPA21GModel,
)

__all__ = [model.__name__ for model in EXPORTED_MODELS]
