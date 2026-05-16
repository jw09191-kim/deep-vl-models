from . import register_qwen   # noqa: F401  registers Qwen3.5 models/template
from . import register_gemma  # noqa: F401  registers Gemma4 models/template

from swift.model import (
    Model,
    ModelGroup,
    ModelLoader,
    ModelMeta,
    MultiModelKeys,
    register_model,
    register_model_arch,
)
from swift.template import register_template

from my_vora_omni.src.processor import (
    Lfm2VLVJepa2LProcessor,
    Lfm2VLVJepa2GProcessor,
    Lfm2VLVJEPA21BProcessor,
    Lfm2VLVJEPA21LProcessor,
    Lfm2VLVJEPA21GProcessor,
)
from my_vora_omni.src.model import (
    Lfm2VLVJepa2LModel,
    Lfm2VLVJepa2GModel,
    Lfm2VLVJEPA21BModel,
    Lfm2VLVJEPA21LModel,
    Lfm2VLVJEPA21GModel,
)
from my_vora_omni.src.template.template_liquid import Lfm2TemplateMeta, Lfm2VLVJEPATemplate


class Lfm2VLVJEPALoaderBase(ModelLoader):
    PROCESSOR_CLS = None
    MODEL_CLS = None

    def get_processor(self, model_dir, config):
        return self.PROCESSOR_CLS.from_pretrained(model_dir)

    def get_model(self, model_dir, config, processor, model_kwargs):
        self.auto_model_cls = self.MODEL_CLS
        return super().get_model(model_dir, config, processor, model_kwargs)


class Lfm2VLVJepa2LLoader(Lfm2VLVJEPALoaderBase):
    PROCESSOR_CLS = Lfm2VLVJepa2LProcessor
    MODEL_CLS = Lfm2VLVJepa2LModel


class Lfm2VLVJepa2GLoader(Lfm2VLVJEPALoaderBase):
    PROCESSOR_CLS = Lfm2VLVJepa2GProcessor
    MODEL_CLS = Lfm2VLVJepa2GModel


class Lfm2VLVJEPA21BLoader(Lfm2VLVJEPALoaderBase):
    PROCESSOR_CLS = Lfm2VLVJEPA21BProcessor
    MODEL_CLS = Lfm2VLVJEPA21BModel


class Lfm2VLVJEPA21LLoader(Lfm2VLVJEPALoaderBase):
    PROCESSOR_CLS = Lfm2VLVJEPA21LProcessor
    MODEL_CLS = Lfm2VLVJEPA21LModel


class Lfm2VLVJEPA21GLoader(Lfm2VLVJEPALoaderBase):
    PROCESSOR_CLS = Lfm2VLVJEPA21GProcessor
    MODEL_CLS = Lfm2VLVJEPA21GModel


register_model_arch(
    MultiModelKeys(
        "lfm2_vl_vjepa",
        language_model=["model.language_model", "lm_head"],
        vision_tower=["model.visual.encoder"],
        aligner=["model.visual.merger"],
    )
)

register_template(
    Lfm2TemplateMeta(
        "vora_lfm2",
        template_cls=Lfm2VLVJEPATemplate,
        default_system="You are a helpful assistant.",
    )
)

_LFM2_MODEL_GROUP = [
    ModelGroup(
        [
            Model("LiquidAI/LFM2.5-VL-450M", "LiquidAI/LFM2.5-VL-450M"),
        ]
    )
]

_COMMON = dict(
    template="vora_lfm2",
    is_multimodal=True,
    model_arch="lfm2_vl_vjepa",
    requires=["transformers>=5.5.0"],
    tags=["vision", "video"],
)

register_model(
    ModelMeta(
        "vora-lfm2-vitl",
        _LFM2_MODEL_GROUP,
        Lfm2VLVJepa2LLoader,
        architectures=["Lfm2VLVJepa2LModel"],
        **_COMMON
    )
)
register_model(
    ModelMeta(
        "vora-lfm2-vitg",
        _LFM2_MODEL_GROUP,
        Lfm2VLVJepa2GLoader,
        architectures=["Lfm2VLVJepa2GModel"],
        **_COMMON
    )
)
register_model(
    ModelMeta(
        "vora-lfm2-vjepa21b",
        _LFM2_MODEL_GROUP,
        Lfm2VLVJEPA21BLoader,
        architectures=["Lfm2VLVJEPA21BModel"],
        **_COMMON
    )
)
register_model(
    ModelMeta(
        "vora-lfm2-vjepa21l",
        _LFM2_MODEL_GROUP,
        Lfm2VLVJEPA21LLoader,
        architectures=["Lfm2VLVJEPA21LModel"],
        **_COMMON
    )
)
register_model(
    ModelMeta(
        "vora-lfm2-vjepa21g",
        _LFM2_MODEL_GROUP,
        Lfm2VLVJEPA21GLoader,
        architectures=["Lfm2VLVJEPA21GModel"],
        **_COMMON
    )
)
