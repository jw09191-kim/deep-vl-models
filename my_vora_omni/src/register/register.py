from . import register_qwen  # noqa: F401  registers Qwen3.5 models/template

from swift.model import (
    Model,
    ModelGroup,
    ModelLoader,
    ModelMeta,
    MultiModelKeys,
    register_model,
    register_model_arch,
)
from swift.model.models.gemma import Gemma4Loader
from swift.template import register_template, TemplateMeta
from swift.template.templates.gemma import Gemma4TemplateMeta

from transformers import AutoImageProcessor, AutoVideoProcessor
from my_vora_omni.src.processor import (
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
    Gemma4VJEPAImageProcessor,
    Gemma4VJEPAVideoProcessor,
    Lfm2VJEPAImageProcessor,
    Lfm2VJEPAVideoProcessor,
)
from my_vora_omni.src.model import (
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
from my_vora_omni.src.template.template import Gemma4VJEPATemplate, Lfm2VJEPATemplate


AutoImageProcessor.register(
    "Gemma4VJEPAImageProcessor",
    fast_image_processor_class=Gemma4VJEPAImageProcessor,
    exist_ok=True,
)
AutoVideoProcessor.register(
    "Gemma4VJEPAVideoProcessor",
    video_processor_class=Gemma4VJEPAVideoProcessor,
    exist_ok=True,
)


# ──────────────────────────────────────────────
# Gemma-4 Registration
# ──────────────────────────────────────────────


class Gemma4VJEPALoaderBase(Gemma4Loader):
    PROCESSOR_CLS = None
    MODEL_CLS = None

    def get_processor(self, model_dir, config):
        return self.PROCESSOR_CLS.from_pretrained(model_dir)

    def get_model(self, model_dir, config, processor, model_kwargs):
        self.auto_model_cls = self.MODEL_CLS
        return super().get_model(model_dir, config, processor, model_kwargs)


class Gemma4VJEPALLoader(Gemma4VJEPALoaderBase):
    PROCESSOR_CLS = Gemma4VJepa2LProcessor
    MODEL_CLS = Gemma4VJEPALModel


class Gemma4VJEPAGLoader(Gemma4VJEPALoaderBase):
    PROCESSOR_CLS = Gemma4VJepa2GProcessor
    MODEL_CLS = Gemma4VJEPAGModel


class Gemma4VJEPA21BLoader(Gemma4VJEPALoaderBase):
    PROCESSOR_CLS = Gemma4VJEPA21BProcessor
    MODEL_CLS = Gemma4VJEPA21BModel


class Gemma4VJEPA21LLoader(Gemma4VJEPALoaderBase):
    PROCESSOR_CLS = Gemma4VJEPA21LProcessor
    MODEL_CLS = Gemma4VJEPA21LModel


class Gemma4VJEPA21GLoader(Gemma4VJEPALoaderBase):
    PROCESSOR_CLS = Gemma4VJEPA21GProcessor
    MODEL_CLS = Gemma4VJEPA21GModel


register_model_arch(
    MultiModelKeys(
        "gemma4_vjepa",
        language_model=["model.language_model", "lm_head"],
        vision_tower=[
            "model.visual.encoder"
        ],  # outer class에 직접 부착 — "model." prefix 없음
        aligner=["model.visual.merger"],
    )
)

register_template(
    Gemma4TemplateMeta(
        "vora_gemma4",
        template_cls=Gemma4VJEPATemplate,
        default_system="You are a helpful assistant.",
    )
)

_GEMMA4_MODEL_GROUP = [
    ModelGroup(
        [
            Model("google/gemma-4-E2B", "google/gemma-4-E2B"),
            Model("google/gemma-4-E2B-it", "google/gemma-4-E2B-it"),
            Model("google/gemma-4-E4B", "google/gemma-4-E4B"),
            Model("google/gemma-4-E4B-it", "google/gemma-4-E4B-it"),
        ]
    )
]

_COMMON_GEMMA4 = dict(
    template="vora_gemma4",
    is_multimodal=True,
    model_arch="gemma4_vjepa",
    requires=["transformers>=5.0.0"],
    tags=["vision", "video"],
)

register_model(
    ModelMeta(
        "vora-gemma4-vitl",
        _GEMMA4_MODEL_GROUP,
        Gemma4VJEPALLoader,
        architectures=["Gemma4VJEPALModel"],
        **_COMMON_GEMMA4
    )
)
register_model(
    ModelMeta(
        "vora-gemma4-vitg",
        _GEMMA4_MODEL_GROUP,
        Gemma4VJEPAGLoader,
        architectures=["Gemma4VJEPAGModel"],
        **_COMMON_GEMMA4
    )
)
register_model(
    ModelMeta(
        "vora-gemma4-vjepa21b",
        _GEMMA4_MODEL_GROUP,
        Gemma4VJEPA21BLoader,
        architectures=["Gemma4VJEPA21BModel"],
        **_COMMON_GEMMA4
    )
)
register_model(
    ModelMeta(
        "vora-gemma4-vjepa21l",
        _GEMMA4_MODEL_GROUP,
        Gemma4VJEPA21LLoader,
        architectures=["Gemma4VJEPA21LModel"],
        **_COMMON_GEMMA4
    )
)
register_model(
    ModelMeta(
        "vora-gemma4-vjepa21g",
        _GEMMA4_MODEL_GROUP,
        Gemma4VJEPA21GLoader,
        architectures=["Gemma4VJEPA21GModel"],
        **_COMMON_GEMMA4
    )
)


# ──────────────────────────────────────────────
# LFM2-VL Registration
# ──────────────────────────────────────────────

AutoImageProcessor.register(
    "Lfm2VJEPAImageProcessor",
    fast_image_processor_class=Lfm2VJEPAImageProcessor,
    exist_ok=True,
)
AutoVideoProcessor.register(
    "Lfm2VJEPAVideoProcessor",
    video_processor_class=Lfm2VJEPAVideoProcessor,
    exist_ok=True,
)


class Lfm2VJEPALoaderBase(ModelLoader):
    PROCESSOR_CLS = None
    MODEL_CLS = None

    def get_processor(self, model_dir, config):
        return self.PROCESSOR_CLS.from_pretrained(model_dir)

    def get_model(self, model_dir, config, processor, model_kwargs):
        self.auto_model_cls = self.MODEL_CLS
        return super().get_model(model_dir, config, processor, model_kwargs)


class Lfm2VJEPALLoader(Lfm2VJEPALoaderBase):
    PROCESSOR_CLS = Lfm2VLVJepa2LProcessor
    MODEL_CLS = Lfm2VJEPALModel


class Lfm2VJEPAGLoader(Lfm2VJEPALoaderBase):
    PROCESSOR_CLS = Lfm2VLVJepa2GProcessor
    MODEL_CLS = Lfm2VJEPAGModel


class Lfm2VJEPA21BLoader(Lfm2VJEPALoaderBase):
    PROCESSOR_CLS = Lfm2VLVJEPA21BProcessor
    MODEL_CLS = Lfm2VJEPA21BModel


class Lfm2VJEPA21LLoader(Lfm2VJEPALoaderBase):
    PROCESSOR_CLS = Lfm2VLVJEPA21LProcessor
    MODEL_CLS = Lfm2VJEPA21LModel


class Lfm2VJEPA21GLoader(Lfm2VJEPALoaderBase):
    PROCESSOR_CLS = Lfm2VLVJEPA21GProcessor
    MODEL_CLS = Lfm2VJEPA21GModel


register_model_arch(
    MultiModelKeys(
        "lfm2_vjepa",
        language_model=["model.language_model", "lm_head"],
        vision_tower=["model.visual.encoder"],
        aligner=["model.visual.merger"],
    )
)

# NOTE: LFM2 chat format is ChatML. Verify against the actual model's
# tokenizer_config.json chat_template field and update if needed.
register_template(
    TemplateMeta(
        "vora_lfm2",
        template_cls=Lfm2VJEPATemplate,
        prefix=["<|im_start|>system\n{{SYSTEM}}<|im_end|>\n"],
        prompt=["<|im_start|>user\n{{QUERY}}<|im_end|>\n<|im_start|>assistant\n"],
        chat_sep=["<|im_end|>\n"],
        suffix=["<|im_end|>"],
        default_system="You are a helpful assistant.",
        # is_multimodal=True,
    )
)

_LFM2_MODEL_GROUP = [
    ModelGroup(
        [
            Model("LiquidAI/LFM2.5-VL-450M", "LiquidAI/LFM2.5-VL-450M"),
        ]
    )
]

_COMMON_LFM2 = dict(
    template="vora_lfm2",
    is_multimodal=True,
    model_arch="lfm2_vjepa",
    requires=["transformers>=5.5.0"],
    tags=["vision", "video"],
)

register_model(
    ModelMeta(
        "vora-lfm2-vitl",
        _LFM2_MODEL_GROUP,
        Lfm2VJEPALLoader,
        architectures=["Lfm2VJEPALModel"],
        **_COMMON_LFM2
    )
)
register_model(
    ModelMeta(
        "vora-lfm2-vitg",
        _LFM2_MODEL_GROUP,
        Lfm2VJEPAGLoader,
        architectures=["Lfm2VJEPAGModel"],
        **_COMMON_LFM2
    )
)
register_model(
    ModelMeta(
        "vora-lfm2-vjepa21b",
        _LFM2_MODEL_GROUP,
        Lfm2VJEPA21BLoader,
        architectures=["Lfm2VJEPA21BModel"],
        **_COMMON_LFM2
    )
)
register_model(
    ModelMeta(
        "vora-lfm2-vjepa21l",
        _LFM2_MODEL_GROUP,
        Lfm2VJEPA21LLoader,
        architectures=["Lfm2VJEPA21LModel"],
        **_COMMON_LFM2
    )
)
register_model(
    ModelMeta(
        "vora-lfm2-vjepa21g",
        _LFM2_MODEL_GROUP,
        Lfm2VJEPA21GLoader,
        architectures=["Lfm2VJEPA21GModel"],
        **_COMMON_LFM2
    )
)


### 한 가지 주의사항: TemplateMeta의 prefix/prompt/chat_sep/suffix는 ChatML 형식으로 설정했지만,
# 실제 LiquidAI/LFM2.5-VL-450M 체크포인트의 tokenizer_config.json → chat_template 필드를 확인해서 맞지 않으면 수정이 필요합니다.
