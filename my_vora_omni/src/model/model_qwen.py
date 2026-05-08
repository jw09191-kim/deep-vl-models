import os
import glob
from torch import nn
from safetensors import safe_open

import torch
from transformers import AutoModel, Qwen3_5ForConditionalGeneration, Qwen3_5Model
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

from my_vora_omni.src.model.model_base import VJEPA2VisualModule
from my_vora_omni.src.processor.processor_base import *


class Qwen3_5VJEPAInnerModel(Qwen3_5Model):
    _keys_to_ignore_on_load_unexpected = [r"^visual\."]

    def __init__(self, config):
        # Qwen3_5Model.__init__을 건너뛰어 native Qwen3.5 비전 인코더 생성을 방지
        super(Qwen3_5Model, self).__init__(config)
        self.visual = None
        self.language_model = Qwen3_5TextModel._from_config(config.text_config)
        self.rope_deltas = None
        self.post_init()

    def compute_3d_position_ids(
        self,
        input_ids=None,
        inputs_embeds=None,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        past_key_values=None,
        mm_token_type_ids=None,
    ):
        return None

    def get_image_features(self, pixel_values, image_grid_thw, **kwargs):
        dtype = next(self.visual.parameters()).dtype
        pixel_values = pixel_values.to(dtype=dtype)
        image_embeds = self.visual(pixel_values)  # [N, patches, D]

        if image_embeds.dim() == 3:
            image_embeds = image_embeds.reshape(-1, image_embeds.shape[-1])

        merge_size = self.visual._merge_size
        merger_dtype = next(self.visual.merger.parameters()).dtype

        results = []
        offset = 0
        for grid in image_grid_thw:
            t, h, w = grid.tolist()
            n_tokens = t * h * w
            embeds = image_embeds[offset : offset + n_tokens]  # [t*h*w, D]
            offset += n_tokens

            embeds = embeds.view(t, h, w, -1)
            embeds = embeds.view(
                t, h // merge_size, merge_size, w // merge_size, merge_size, -1
            )
            embeds = embeds.permute(0, 1, 3, 2, 4, 5).contiguous()
            embeds = embeds.reshape(
                t,
                (h // merge_size) * (w // merge_size),
                merge_size**2 * embeds.shape[-1],
            )

            embeds = self.visual.merger(embeds.to(dtype=merger_dtype)).to(dtype=dtype)
            results.append(embeds.view(-1, embeds.shape[-1]))

        return BaseModelOutputWithPooling(pooler_output=tuple(results))

    def get_video_features(self, pixel_values_videos, video_grid_thw, **kwargs):
        # pixel_values_videos: [sum_T, C, H, W] (from our collation) or [N, T, C, H, W]
        # Normalize to [sum_T, C, H, W] so per-video slicing works regardless of input format.
        if pixel_values_videos.dim() == 5:
            pixel_values_videos = pixel_values_videos.reshape(
                -1, *pixel_values_videos.shape[2:]
            )
        tps = self.visual._tubelet_size
        dtype = next(self.visual.parameters()).dtype
        pixel_values_videos = pixel_values_videos.to(dtype=dtype)
        merge_size = self.visual._merge_size
        merger_dtype = next(self.visual.merger.parameters()).dtype

        results = []
        offset = 0
        for grid in video_grid_thw:
            t, h, w = grid.tolist()
            T_actual = t * tps
            frames = pixel_values_videos[offset : offset + T_actual].unsqueeze(
                0
            )  # [1, T_actual, C, H, W]
            embeds = self.visual(frames)  # [1, t*h*w, D]
            if embeds.dim() == 3:
                embeds = embeds.reshape(-1, embeds.shape[-1])

            embeds = embeds.view(t, h, w, -1)
            embeds = embeds.view(
                t, h // merge_size, merge_size, w // merge_size, merge_size, -1
            )
            embeds = embeds.permute(0, 1, 3, 2, 4, 5).contiguous()
            embeds = embeds.reshape(
                t,
                (h // merge_size) * (w // merge_size),
                merge_size**2 * embeds.shape[-1],
            )
            embeds = self.visual.merger(embeds.to(dtype=merger_dtype)).to(dtype=dtype)
            results.append(embeds.view(-1, embeds.shape[-1]))
            offset += T_actual

        return BaseModelOutputWithPooling(pooler_output=tuple(results))


class Qwen3_5VJEPAModel(Qwen3_5ForConditionalGeneration):
    VISION_CONFIG: VoRAVisionConfig = None

    def __init__(self, config):
        super(Qwen3_5ForConditionalGeneration, self).__init__(config)
        self.model = Qwen3_5VJEPAInnerModel(config)
        self.lm_head = nn.Linear(
            config.text_config.hidden_size,
            config.text_config.vocab_size,
            bias=False,
        )
        self.post_init()

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        from transformers.generation.utils import GenerationMixin

        return GenerationMixin._prepare_position_ids_for_generation(
            self, inputs_tensor, model_kwargs
        )

    @classmethod
    def _load_visual(cls, merge_size, llm_dim, device, dtype):
        cfg = cls.VISION_CONFIG
        if cfg.vision_model_id in VJEPA21_CONFIGS:
            encoder, _ = torch.hub.load("facebookresearch/vjepa2", cfg.vision_model_id)
        else:
            vjepa2 = AutoModel.from_pretrained(cfg.vision_model_id)
            encoder = vjepa2.encoder

        visual = VJEPA2VisualModule(
            encoder,
            cfg.hidden_size,
            merge_size,
            llm_dim,
            patches_per_side=cfg.image_size // cfg.patch_size,
            is_v21=cfg.vision_model_id in VJEPA21_CONFIGS,
        ).to(device=device, dtype=dtype)
        visual._tubelet_size = cfg.tubelet_size
        return visual

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        kwargs.setdefault("ignore_mismatched_sizes", True)
        model = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)

        merge_size = cls.VISION_CONFIG.MERGE_SIZE
        llm_dim = model.config.text_config.hidden_size
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype

        visual = cls._load_visual(merge_size, llm_dim, device, dtype)

        safetensor_files = glob.glob(
            os.path.join(pretrained_model_name_or_path, "*.safetensors")
        )
        if safetensor_files:
            visual_state = {}
            for ckpt_file in safetensor_files:
                with safe_open(ckpt_file, framework="pt") as f:
                    for k in f.keys():
                        for prefix in ("model.visual.", "model.language_model.visual."):
                            if k.startswith(prefix):
                                new_k = k.replace(prefix, "")
                                visual_state[new_k] = f.get_tensor(k).to(
                                    device=device, dtype=dtype
                                )
            if visual_state:
                missing, unexpected = visual.load_state_dict(visual_state, strict=False)
                print(
                    f"Visual weights loaded: {len(visual_state)} keys, missing: {len(missing)}"
                )

        model.model.visual = visual
        return model


class Qwen3_5VJepa21BModel(Qwen3_5VJEPAModel):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_base_384")


class Qwen3_5VJepa21LModel(Qwen3_5VJEPAModel):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_large_384")


class Qwen3_5VJepa21GModel(Qwen3_5VJEPAModel):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_giant_384")


class Qwen3_5VJepa2LModel(Qwen3_5VJEPAModel):
    VISION_CONFIG = VoRAVisionConfig("facebook/vjepa2-vitl-fpc64-256")


class Qwen3_5VJepa2GModel(Qwen3_5VJEPAModel):
    VISION_CONFIG = VoRAVisionConfig("facebook/vjepa2-vitg-fpc64-256")


__all__ = [
    "VJEPA2VisualModule",
    "Qwen3_5VJEPAInnerModel",
    "Qwen3_5VJEPAModel",
    "Qwen3_5VJepa21BModel",
    "Qwen3_5VJepa21LModel",
    "Qwen3_5VJepa21GModel",
    "Qwen3_5VJepa2LModel",
    "Qwen3_5VJepa2GModel",
]


if __name__ == "__main__":
    from PIL import Image
    from my_vora_omni.src.processor.processor_qwen import *
    from my_vora_omni.src.model.model_qwen import *

    device = "cuda"

    processor = Qwen3VLVJepa21BProcessor.from_pretrained("Qwen/Qwen3.5-0.8B")
    model = Qwen3_5VJepa21BModel.from_pretrained(
        "Qwen/Qwen3.5-0.8B", torch_dtype=torch.bfloat16
    )
    model = model.to(device)
    model.eval()

    def run(inputs, max_new_tokens=64):
        inputs = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
            )
        generated = [
            out[len(inp) :] for inp, out in zip(inputs["input_ids"], output_ids)
        ]
        return processor.tokenizer.batch_decode(generated, skip_special_tokens=True)

    # image
    image = Image.open("my_vora_omni/examples/01_dog.jpg")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "Describe this image."},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(images=[image], text=[text], return_tensors="pt")
    print("=== IMAGE ===")
    print(run(inputs))

    # video
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "text", "text": "Describe this video."},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(
        videos=["my_vora_omni/examples/01_dog.mp4"], text=[text], return_tensors="pt"
    )
    print(list(inputs.keys()))
    print("=== VIDEO ===")
    print(run(inputs))

    inputs = processor(
        videos=["my_vora_omni/examples/01_dog.mp4"], text=[text], return_tensors="pt"
    )

    inputs = {k: v.to(device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    model(**inputs)
