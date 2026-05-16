import os
import glob
from torch import nn
from safetensors import safe_open

import torch
from transformers import AutoModel
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.lfm2_vl.modeling_lfm2_vl import (
    Lfm2VlModel,
    Lfm2VlForConditionalGeneration,
    Lfm2VlCausalLMOutputWithPast,
)

from my_vora_omni.src.model.model_base import VJEPA2VisualModule
from my_vora_omni.src.processor.processor_base import VoRAVisionConfig, VJEPA21_CONFIGS


class Lfm2VLVJEPAInnerModel(Lfm2VlModel):
    _keys_to_ignore_on_load_unexpected = [
        r"^vision_tower\.",
        r"^multi_modal_projector\.",
    ]

    def __init__(self, config):
        # Lfm2VlModel.__init__ 건너뜀 → native vision_tower/multi_modal_projector 생성 방지
        super(Lfm2VlModel, self).__init__(config)
        self.vision_tower = None
        self.multi_modal_projector = None
        self.language_model = AutoModel.from_config(config.text_config)
        self.visual = None  # from_pretrained에서 VJEPA 주입
        self.post_init()

    def get_image_features(self, pixel_values, image_grid_thw, **kwargs):
        # pixel_values: [total_tiles, tubelet_size, C, H, W]
        merge_size = self.visual.spatial_merge_size
        pps = self.visual.patches_per_side
        ppt = pps * pps
        dtype = self.visual.dtype

        image_embeds = self.visual(pixel_values)  # [total_tiles, pps*pps, D]

        results = []
        item_offset = 0
        for grid in image_grid_thw:
            t, h, w = grid.tolist()  # t=1 for images
            n_tiles = (h * w) // ppt

            if n_tiles == 1:
                embeds = image_embeds[item_offset]  # [h*w, D]
            else:
                tiles = image_embeds[item_offset : item_offset + n_tiles]
                n_rows, n_cols = h // pps, w // pps
                grid_tiles = tiles.view(n_rows, n_cols, pps, pps, -1)
                assembled = grid_tiles.permute(0, 2, 1, 3, 4).contiguous()
                embeds = assembled.reshape(h * w, -1)
            item_offset += n_tiles

            embeds = embeds.view(t, h // merge_size, merge_size, w // merge_size, merge_size, -1)
            embeds = embeds.permute(0, 1, 3, 2, 4, 5).contiguous()
            embeds = embeds.reshape(t, (h // merge_size) * (w // merge_size), merge_size**2 * embeds.shape[-1])
            embeds = self.visual.merger(embeds.to(dtype=dtype))  # [t, tokens, llm_dim]
            results.append(embeds.view(-1, embeds.shape[-1]))

        return BaseModelOutputWithPooling(pooler_output=tuple(results))

    def get_video_features(self, pixel_values_videos, video_grid_thw, **kwargs):
        merge_size = self.visual.spatial_merge_size
        dtype = self.visual.dtype
        # Swift collator does squeeze(0)+cat → [total_T, C, H, W] (4D flat).
        # Inference keeps [N, T_total, C, H, W] (5D). Handle both.
        flat = pixel_values_videos.dim() == 4
        tps = self.visual._tubelet_size if flat else None
        frame_offset = 0

        results = []
        for i, grid in enumerate(video_grid_thw):
            t, h, w = grid.tolist()
            if flat:
                n_frames = t * tps
                frames = pixel_values_videos[frame_offset : frame_offset + n_frames].unsqueeze(0)
                frame_offset += n_frames
            else:
                frames = pixel_values_videos[i : i + 1]  # [1, T_total, C, H, W]

            embeds = self.visual(frames)  # [1, t*h*w, D]
            if embeds.dim() == 3:
                embeds = embeds.reshape(-1, embeds.shape[-1])

            embeds = embeds.view(t, h // merge_size, merge_size, w // merge_size, merge_size, -1)
            embeds = embeds.permute(0, 1, 3, 2, 4, 5).contiguous()
            embeds = embeds.reshape(t, (h // merge_size) * (w // merge_size), merge_size**2 * embeds.shape[-1])
            embeds = self.visual.merger(embeds.to(dtype=dtype))  # [t, tokens, llm_dim]
            results.append(embeds.view(-1, embeds.shape[-1]))

        return BaseModelOutputWithPooling(pooler_output=tuple(results))


class Lfm2VLVJEPAModel(Lfm2VlForConditionalGeneration):
    VISION_CONFIG: VoRAVisionConfig = None

    def __init__(self, config):
        # Lfm2VlForConditionalGeneration.__init__ 건너뜀 → InnerModel 직접 교체
        super(Lfm2VlForConditionalGeneration, self).__init__(config)
        self.model = Lfm2VLVJEPAInnerModel(config)
        self.lm_head = nn.Linear(
            config.text_config.hidden_size,
            config.text_config.vocab_size,
            bias=False,
        )
        self._keys_to_ignore_on_load_unexpected = [
            f"model.{pat.lstrip('^')}"
            for pat in Lfm2VLVJEPAInnerModel._keys_to_ignore_on_load_unexpected
        ]
        self.post_init()

    def _validate_model_kwargs(self, model_kwargs):
        model_kwargs.pop("image_grid_thw", None)
        model_kwargs.pop("video_grid_thw", None)
        model_kwargs.pop("mm_token_type_ids", None)
        model_kwargs.pop("num_soft_tokens_per_image", None)
        model_kwargs.pop("num_soft_tokens_per_video", None)
        super()._validate_model_kwargs(model_kwargs)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.model.get_input_embeddings()(input_ids)

        target_id = self.config.image_token_id
        has_placeholders = input_ids is not None and (input_ids == target_id).any()

        all_features = []
        if has_placeholders:
            if pixel_values is not None and image_grid_thw is not None:
                all_features.extend(
                    self.model.get_image_features(pixel_values, image_grid_thw).pooler_output
                )
            if pixel_values_videos is not None and video_grid_thw is not None:
                all_features.extend(
                    self.model.get_video_features(pixel_values_videos, video_grid_thw).pooler_output
                )

        if all_features and has_placeholders:
            image_features = torch.cat(all_features, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            feature_count = image_features.shape[0]
            flat_ids = input_ids.reshape(-1)
            image_positions = (flat_ids == self.config.image_token_id).nonzero(as_tuple=False).squeeze(-1)
            limited_mask = torch.zeros_like(flat_ids, dtype=torch.bool)
            limited_mask[image_positions[:feature_count]] = True
            special_image_mask = (
                limited_mask.reshape(input_ids.shape).unsqueeze(-1).expand_as(inputs_embeds)
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

        lm_outputs = self.model.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

        hidden_states = lm_outputs[0]
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.text_config.vocab_size,
                **kwargs,
            )

        return Lfm2VlCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=lm_outputs.past_key_values,
            hidden_states=lm_outputs.hidden_states,
            attentions=lm_outputs.attentions,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        inputs_embeds=None,
        pixel_values=None,
        attention_mask=None,
        logits_to_keep=None,
        is_first_iteration=False,
        **kwargs,
    ):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            logits_to_keep=logits_to_keep,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )

        if is_first_iteration or not kwargs.get("use_cache", True):
            model_inputs["image_grid_thw"] = kwargs.get("image_grid_thw")
            model_inputs["video_grid_thw"] = kwargs.get("video_grid_thw")
            model_inputs["pixel_values_videos"] = kwargs.get("pixel_values_videos")

        return model_inputs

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
                missing, _ = visual.load_state_dict(visual_state, strict=False)
                print(
                    f"Visual weights loaded: {len(visual_state)} keys, missing: {len(missing)}"
                )

        model.model.visual = visual
        return model


class Lfm2VLVJepa2LModel(Lfm2VLVJEPAModel):
    VISION_CONFIG = VoRAVisionConfig("facebook/vjepa2-vitl-fpc64-256")


class Lfm2VLVJepa2GModel(Lfm2VLVJEPAModel):
    VISION_CONFIG = VoRAVisionConfig("facebook/vjepa2-vitg-fpc64-256")


class Lfm2VLVJEPA21BModel(Lfm2VLVJEPAModel):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_base_384")


class Lfm2VLVJEPA21LModel(Lfm2VLVJEPAModel):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_large_384")


class Lfm2VLVJEPA21GModel(Lfm2VLVJEPAModel):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_giant_384")


__all__ = [
    "Lfm2VLVJEPAInnerModel",
    "Lfm2VLVJEPAModel",
    "Lfm2VLVJepa2LModel",
    "Lfm2VLVJepa2GModel",
    "Lfm2VLVJEPA21BModel",
    "Lfm2VLVJEPA21LModel",
    "Lfm2VLVJEPA21GModel",
]


if __name__ == "__main__":
    from PIL import Image
    from my_vora_omni.src.processor.processor_liquid import Lfm2VLVJEPA21BProcessor

    device = "cuda"

    processor = Lfm2VLVJEPA21BProcessor.from_pretrained("LiquidAI/LFM2.5-VL-450M")
    model = Lfm2VLVJEPA21BModel.from_pretrained(
        "LiquidAI/LFM2.5-VL-450M", torch_dtype=torch.bfloat16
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
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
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
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(
        videos=["my_vora_omni/examples/01_dog.mp4"],
        text=[text],
        return_tensors="pt",
        fps=2,
    )
    print("=== VIDEO ===")
    print(run(inputs))
