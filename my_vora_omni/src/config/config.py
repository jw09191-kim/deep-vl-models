from transformers import PretrainedConfig

VJEPA_PRESETS = {
    "vjepa2_1_vit_base_384": dict(
        image_size=384, patch_size=16, tubelet_size=2, hidden_size=768
    ),
    "vjepa2_1_vit_large_384": dict(
        image_size=384, patch_size=16, tubelet_size=2, hidden_size=1024
    ),
    "vjepa2_1_vit_giant_384": dict(
        image_size=384, patch_size=16, tubelet_size=2, hidden_size=1408
    ),
}


class VoRAVisionConfig(PretrainedConfig):
    r"""
    vision_model_id (`str`, *optional*, defaults to `"vjepa2_1_vit_large_384"`):
        VJEPA2.1 encoder identifier (torch.hub model name).
        Known values: vjepa2_1_vit_base_384 / vjepa2_1_vit_large_384 / vjepa2_1_vit_giant_384.
        If matched in VJEPA_PRESETS, other fields are auto-filled. Explicit args take priority.
    image_size (`int`, *optional*): Input image resolution. Auto-set from preset if omitted.
    patch_size (`int`, *optional*): Encoder patch size. Auto-set from preset if omitted.
    tubelet_size (`int`, *optional*): Temporal patch size. Auto-set from preset if omitted.
    hidden_size (`int`, *optional*): Encoder output dim. Auto-set from preset if omitted.
    merge_size (`int`, *optional*, defaults to 2):
        Spatial merge factor (merge_size × merge_size patches → 1 token).
    image_mean (`list`, *optional*, defaults to ImageNet mean).
    image_std (`list`, *optional*, defaults to ImageNet std).
    """

    model_type = "vora_vision"
    base_config_key = "vision_config"

    def __init__(
        self,
        vision_model_id: str = "vjepa2_1_vit_large_384",
        image_size: int = None,
        patch_size: int = None,
        tubelet_size: int = None,
        hidden_size: int = None,
        merge_size: int = 2,
        image_mean: list = None,
        image_std: list = None,
        **kwargs,
    ):
        preset = VJEPA_PRESETS.get(vision_model_id, {})
        super().__init__(**kwargs)
        self.vision_model_id = vision_model_id
        self.image_size = (
            image_size if image_size is not None else preset.get("image_size", 384)
        )
        self.patch_size = (
            patch_size if patch_size is not None else preset.get("patch_size", 16)
        )
        self.tubelet_size = (
            tubelet_size if tubelet_size is not None else preset.get("tubelet_size", 2)
        )
        self.hidden_size = (
            hidden_size if hidden_size is not None else preset.get("hidden_size", 1024)
        )
        self.merge_size = merge_size
        self.image_mean = image_mean or [0.485, 0.456, 0.406]
        self.image_std = image_std or [0.229, 0.224, 0.225]
