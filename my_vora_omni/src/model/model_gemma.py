import os
import glob
from torch import nn
from safetensors import safe_open

import torch
from transformers import AutoModel, Gemma4ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4Model,
    Gemma4ModelOutputWithPast,
    Gemma4CausalLMOutputWithPast,
    create_causal_mask_mapping,
)
from transformers.masking_utils import create_masks_for_generate

from my_vora_omni.src.model.model_base import VJEPA2VisualModule
from my_vora_omni.src.processor.processor_base import VoRAVisionConfig, VJEPA21_CONFIGS


class Gemma4VJEPAInnerModel(Gemma4Model):
    _keys_to_ignore_on_load_unexpected = [
        r"^vision_tower\.",
        r"^embed_vision\.",
        r"^audio_tower\.",
        r"^embed_audio\.",
    ]

    def __init__(self, config):
        # Skip Gemma4Model.__init__ to avoid creating vision_tower/embed_vision/audio towers
        super(Gemma4Model, self).__init__(config)
        self.vocab_size = config.text_config.vocab_size
        self.language_model = AutoModel.from_config(config=config.text_config)
        self.vocab_size_per_layer_input = getattr(
            config.text_config, "vocab_size_per_layer_input", None
        )
        self.vision_tower = None
        self.embed_vision = None
        self.audio_tower = None
        self.embed_audio = None
        self.visual = None  # VJEPA module, injected via from_pretrained
        self._keys_to_ignore_on_load_unexpected = [
            r"^vision_tower\.",
            r"^embed_vision\.",
            r"^audio_tower\.",
            r"^embed_audio\.",
        ]
        self.post_init()

    def get_image_features(self, pixel_values, image_grid_thw, **kwargs):
        dtype = next(self.visual.parameters()).dtype
        pixel_values = pixel_values.to(dtype=dtype)
        image_embeds = self.visual(pixel_values)  # [N*patches, D_encoder]

        if image_embeds.dim() == 3:
            image_embeds = image_embeds.reshape(-1, image_embeds.shape[-1])

        merge_size = self.visual._merge_size
        merger_dtype = next(self.visual.merger.parameters()).dtype

        results = []
        offset = 0
        for grid in image_grid_thw:
            t, h, w = grid.tolist()
            n_tokens = t * h * w
            embeds = image_embeds[offset : offset + n_tokens]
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

        flat = torch.cat(results, dim=0)  # [total_tokens, llm_dim]
        return BaseModelOutputWithPooling(pooler_output=flat)

    def get_video_features(self, pixel_values_videos, video_grid_thw, **kwargs):
        # pixel_values_videos: [sum_T, C, H, W] (from collation) or [N, T, C, H, W]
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
            frames = pixel_values_videos[offset : offset + T_actual].unsqueeze(0)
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

        flat = torch.cat(results, dim=0)
        return BaseModelOutputWithPooling(pooler_output=flat)

    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_values_videos=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        mm_token_type_ids=None,
        inputs_embeds=None,
        use_cache=None,
        image_grid_thw=None,
        video_grid_thw=None,
        return_dict=None,
        output_attentions=None,
        output_hidden_states=None,
        **kwargs,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You must specify exactly one of input_ids or inputs_embeds"
            )

        image_mask, video_mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds)
        multimodal_mask = image_mask | video_mask

        llm_input_ids = None
        if inputs_embeds is None:
            llm_input_ids = input_ids.clone()
            llm_input_ids[multimodal_mask] = self.config.text_config.pad_token_id
            inputs_embeds = self.get_input_embeddings()(llm_input_ids)

        per_layer_inputs = None
        if getattr(self.config.get_text_config(), "hidden_size_per_layer_input", None):
            pad_embedding = self.language_model.embed_tokens.weight[
                self.config.text_config.pad_token_id, :
            ]
            llm_inputs_embeds = torch.where(
                multimodal_mask[..., None], pad_embedding.view(1, 1, -1), inputs_embeds
            )
            per_layer_inputs = self.language_model.get_per_layer_inputs(
                llm_input_ids, llm_inputs_embeds
            )

        image_features = None
        if pixel_values is not None:
            image_features = self.get_image_features(
                pixel_values, image_grid_thw
            ).pooler_output.to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask_exp = (
                image_mask.unsqueeze(-1)
                .expand_as(inputs_embeds)
                .to(inputs_embeds.device)
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask_exp, image_features)

        video_features = None
        if pixel_values_videos is not None:
            video_features = self.get_video_features(
                pixel_values_videos, video_grid_thw
            ).pooler_output.to(inputs_embeds.device, inputs_embeds.dtype)
            video_mask_exp = (
                video_mask.unsqueeze(-1)
                .expand_as(inputs_embeds)
                .to(inputs_embeds.device)
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask_exp, video_features)

        if position_ids is None:
            past_seen_tokens = (
                past_key_values.get_seq_length() if past_key_values is not None else 0
            )
            position_ids = (
                torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
                + past_seen_tokens
            ).unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            if self.config.get_text_config().use_bidirectional_attention == "vision":
                causal_mask_mapping = create_causal_mask_mapping(
                    self.config,
                    inputs_embeds,
                    attention_mask,
                    past_key_values,
                    position_ids,
                    mm_token_type_ids,
                    pixel_values,
                    is_training=self.training,
                )
            else:
                causal_mask_mapping = create_masks_for_generate(
                    self.config,
                    inputs_embeds,
                    attention_mask,
                    past_key_values,
                    position_ids,
                )

        outputs = self.language_model(
            per_layer_inputs=per_layer_inputs,
            attention_mask=causal_mask_mapping,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            **kwargs,
        )

        return Gemma4ModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=image_features,
            audio_hidden_states=None,
        )


class Gemma4VJEPAModel(Gemma4ForConditionalGeneration):
    VISION_CONFIG: VoRAVisionConfig = None

    def __init__(self, config):
        super(Gemma4ForConditionalGeneration, self).__init__(config)
        self.model = Gemma4VJEPAInnerModel(config)
        self.lm_head = nn.Linear(
            config.text_config.hidden_size,
            config.text_config.vocab_size,
            bias=False,
        )
        self._keys_to_ignore_on_load_unexpected = [
            f"model.{name}" for name in self.model._keys_to_ignore_on_load_unexpected
        ]
        self.post_init()

    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_values_videos=None,
        attention_mask=None,
        position_ids=None,
        image_grid_thw=None,
        video_grid_thw=None,
        past_key_values=None,
        mm_token_type_ids=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        return_dict=None,
        output_attentions=None,
        output_hidden_states=None,
        **kwargs,
    ):
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            mm_token_type_ids=mm_token_type_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        if (
            final_softcap := self.config.get_text_config().final_logit_softcapping
        ) is not None:
            logits = torch.tanh(logits / final_softcap) * final_softcap

        loss = None
        if labels is not None:
            logits = logits.float()
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            if attention_mask is not None:
                mask = attention_mask[:, -shift_logits.shape[1] :].to(logits.device)
                shift_logits = shift_logits[mask != 0].contiguous()
                shift_labels = shift_labels[
                    mask.to(shift_labels.device) != 0
                ].contiguous()
            loss = nn.CrossEntropyLoss()(
                shift_logits.view(-1, self.config.get_text_config().vocab_size),
                shift_labels.view(-1).to(shift_logits.device),
            )

        return Gemma4CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=outputs.image_hidden_states,
            audio_hidden_states=None,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        inputs_embeds=None,
        position_ids=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        mm_token_type_ids=None,
        use_cache=True,
        logits_to_keep=None,
        labels=None,
        is_first_iteration=False,
        **kwargs,
    ):
        model_inputs = super(
            Gemma4ForConditionalGeneration, self
        ).prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            mm_token_type_ids=mm_token_type_ids,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )

        if is_first_iteration or not use_cache:
            model_inputs["pixel_values"] = pixel_values
            model_inputs["pixel_values_videos"] = pixel_values_videos
            model_inputs["image_grid_thw"] = image_grid_thw
            model_inputs["video_grid_thw"] = video_grid_thw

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


class Gemma4VJepa21BModel(Gemma4VJEPAModel):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_base_384")


class Gemma4VJepa21LModel(Gemma4VJEPAModel):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_large_384")


class Gemma4VJepa21GModel(Gemma4VJEPAModel):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_giant_384")


class Gemma4VJepa2LModel(Gemma4VJEPAModel):
    VISION_CONFIG = VoRAVisionConfig("facebook/vjepa2-vitl-fpc64-256")


class Gemma4VJepa2GModel(Gemma4VJEPAModel):
    VISION_CONFIG = VoRAVisionConfig("facebook/vjepa2-vitg-fpc64-256")


__all__ = [
    "Gemma4VJEPAInnerModel",
    "Gemma4VJEPAModel",
    "Gemma4VJepa21BModel",
    "Gemma4VJepa21LModel",
    "Gemma4VJepa21GModel",
    "Gemma4VJepa2LModel",
    "Gemma4VJepa2GModel",
]


if __name__ == "__main__":
    from PIL import Image
    from my_vora_omni.src.processor.processor_gemma import *
    from my_vora_omni.src.model.model_gemma import *

    device = "cuda"

    processor = Gemma4VJepa21BProcessor.from_pretrained("google/gemma-4-E2B-it")
    model = Gemma4VJepa21BModel.from_pretrained(
        "google/gemma-4-E2B-it", torch_dtype=torch.bfloat16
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
        videos=["my_vora_omni/examples/01_dog.mp4"],
        text=[text],
        return_tensors="pt",
        fps=2,
    )
    print("=== VIDEO ===")
    print(run(inputs))

    inputs = processor(
        videos=["my_vora_omni/examples/01_dog.mp4"], text=[text], return_tensors="pt"
    )

    inputs = {k: v.to(device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    model(**inputs)
