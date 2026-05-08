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

from transformers import AutoImageProcessor, AutoVideoProcessor
from my_vora_omni.src.processor import (
    Gemma4VJepa2LProcessor,
    Gemma4VJepa2GProcessor,
    Gemma4VJepa21BProcessor,
    Gemma4VJepa21LProcessor,
    Gemma4VJepa21GProcessor,
    Gemma4VJEPAImageProcessor,
    Gemma4VJEPAVideoProcessor,
)
from my_vora_omni.src.model import (
    Gemma4VJepa2LModel,
    Gemma4VJepa2GModel,
    Gemma4VJEPA21BModel,
    Gemma4VJEPA21LModel,
    Gemma4VJEPA21GModel,
)
from my_vora_omni.src.template.template_gemma import Gemma4VJEPATemplate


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
    MODEL_CLS = Gemma4VJepa2LModel


class Gemma4VJEPAGLoader(Gemma4VJEPALoaderBase):
    PROCESSOR_CLS = Gemma4VJepa2GProcessor
    MODEL_CLS = Gemma4VJepa2GModel


class Gemma4VJEPA21BLoader(Gemma4VJEPALoaderBase):
    PROCESSOR_CLS = Gemma4VJepa21BProcessor
    MODEL_CLS = Gemma4VJEPA21BModel


class Gemma4VJEPA21LLoader(Gemma4VJEPALoaderBase):
    PROCESSOR_CLS = Gemma4VJepa21LProcessor
    MODEL_CLS = Gemma4VJEPA21LModel


class Gemma4VJEPA21GLoader(Gemma4VJEPALoaderBase):
    PROCESSOR_CLS = Gemma4VJepa21GProcessor
    MODEL_CLS = Gemma4VJEPA21GModel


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
        "vora-gemma4-vitl",
        _GEMMA4_MODEL_GROUP,
        Gemma4VJEPALLoader,
        architectures=["Gemma4VJepa2LModel"],
        **_COMMON
    )
)
register_model(
    ModelMeta(
        "vora-gemma4-vitg",
        _GEMMA4_MODEL_GROUP,
        Gemma4VJEPAGLoader,
        architectures=["Gemma4VJepa2GModel"],
        **_COMMON
    )
)
register_model(
    ModelMeta(
        "vora-gemma4-vjepa21b",
        _GEMMA4_MODEL_GROUP,
        Gemma4VJEPA21BLoader,
        architectures=["Gemma4VJEPA21BModel"],
        **_COMMON
    )
)
register_model(
    ModelMeta(
        "vora-gemma4-vjepa21l",
        _GEMMA4_MODEL_GROUP,
        Gemma4VJEPA21LLoader,
        architectures=["Gemma4VJEPA21LModel"],
        **_COMMON
    )
)
register_model(
    ModelMeta(
        "vora-gemma4-vjepa21g",
        _GEMMA4_MODEL_GROUP,
        Gemma4VJEPA21GLoader,
        architectures=["Gemma4VJEPA21GModel"],
        **_COMMON
    )
)
