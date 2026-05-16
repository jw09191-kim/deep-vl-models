from swift.model import (
    Model,
    ModelGroup,
    ModelMeta,
    MultiModelKeys,
    register_model,
    register_model_arch,
)
from swift.model.models.gemma import Gemma4Loader
from swift.template import register_template
from swift.template.templates.gemma import Gemma4TemplateMeta

from my_vora_omni.src.processor import (
    Gemma4VJepa21BProcessor,
    Gemma4VJepa21LProcessor,
    Gemma4VJepa21GProcessor,
)
from my_vora_omni.src.model import (
    Gemma4VJepa21BModel,
    Gemma4VJepa21LModel,
    Gemma4VJepa21GModel,
)
from my_vora_omni.src.config.config_gemma import (
    VoRAGemma4VJepa21BConfig,
    VoRAGemma4VJepa21LConfig,
    VoRAGemma4VJepa21GConfig,
)
from my_vora_omni.src.template.template_gemma import Gemma4VJEPATemplate


class Gemma4VJEPALoaderBase(Gemma4Loader):
    PROCESSOR_CLS = None
    MODEL_CLS = None
    CONFIG_CLS = None

    def get_config(self, model_dir: str):
        return self.CONFIG_CLS.from_pretrained(model_dir)

    def get_processor(self, model_dir, config):
        return self.PROCESSOR_CLS.from_pretrained(model_dir)

    def get_model(self, model_dir, config, processor, model_kwargs):
        self.auto_model_cls = self.MODEL_CLS
        return super().get_model(model_dir, config, processor, model_kwargs)


class Gemma4VJEPA21BLoader(Gemma4VJEPALoaderBase):
    PROCESSOR_CLS = Gemma4VJepa21BProcessor
    MODEL_CLS = Gemma4VJepa21BModel
    CONFIG_CLS = VoRAGemma4VJepa21BConfig


class Gemma4VJEPA21LLoader(Gemma4VJEPALoaderBase):
    PROCESSOR_CLS = Gemma4VJepa21LProcessor
    MODEL_CLS = Gemma4VJepa21LModel
    CONFIG_CLS = VoRAGemma4VJepa21LConfig


class Gemma4VJEPA21GLoader(Gemma4VJEPALoaderBase):
    PROCESSOR_CLS = Gemma4VJepa21GProcessor
    MODEL_CLS = Gemma4VJepa21GModel
    CONFIG_CLS = VoRAGemma4VJepa21GConfig


register_model_arch(
    MultiModelKeys(
        "gemma4_vjepa",
        language_model=["model.language_model", "lm_head"],
        vision_tower=["model.visual.encoder"],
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

_COMMON = dict(
    template="vora_gemma4",
    is_multimodal=True,
    model_arch="gemma4_vjepa",
    requires=["transformers>=5.0.0"],
    tags=["vision", "video"],
)

register_model(
    ModelMeta(
        "vora-gemma4-vjepa21b",
        _GEMMA4_MODEL_GROUP,
        Gemma4VJEPA21BLoader,
        architectures=["Gemma4VJepa21BModel"],
        **_COMMON
    )
)
register_model(
    ModelMeta(
        "vora-gemma4-vjepa21l",
        _GEMMA4_MODEL_GROUP,
        Gemma4VJEPA21LLoader,
        architectures=["Gemma4VJepa21LModel"],
        **_COMMON
    )
)
register_model(
    ModelMeta(
        "vora-gemma4-vjepa21g",
        _GEMMA4_MODEL_GROUP,
        Gemma4VJEPA21GLoader,
        architectures=["Gemma4VJepa21GModel"],
        **_COMMON
    )
)
