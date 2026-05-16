import json
from pathlib import Path
from torch import nn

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
from my_vora_omni.src.config.config_gemma import (
    VoRAGemma4Config,
    VoRAGemma4VJepa21BConfig,
    VoRAGemma4VJepa21LConfig,
    VoRAGemma4VJepa21GConfig,
)


class Gemma4VJEPAInnerModel(Gemma4Model):
    _keys_to_ignore_on_load_missing = [r"^visual\."]
    _keys_to_ignore_on_load_unexpected = [
        r"^visual\.",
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
        self.post_init()

    def get_image_features(self, pixel_values, image_position_ids, **kwargs):
        # image_position_ids: [N, 3] — (t, h, w) per image
        dtype = next(self.visual.parameters()).dtype
        pixel_values = pixel_values.to(dtype=dtype)
        image_embeds = self.visual(pixel_values)  # [N*patches, D_encoder]

        if image_embeds.dim() == 3:
            image_embeds = image_embeds.reshape(-1, image_embeds.shape[-1])

        merge_size = self.visual._merge_size
        merger_dtype = next(self.visual.merger.parameters()).dtype

        results = []
        offset = 0
        for grid in image_position_ids:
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

    def get_video_features(self, pixel_values_videos, video_position_ids, **kwargs):
        # pixel_values_videos: [sum_T, C, H, W]
        # video_position_ids: [N, 3] — (t, h, w) per video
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
        for grid in video_position_ids:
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
        image_position_ids=None,
        video_position_ids=None,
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
                pixel_values, image_position_ids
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
                pixel_values_videos, video_position_ids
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
    config_class = VoRAGemma4Config

    def __init__(self, config):
        super(Gemma4ForConditionalGeneration, self).__init__(config)
        self.model = Gemma4VJEPAInnerModel(config)
        self.lm_head = nn.Linear(
            config.text_config.hidden_size,
            config.text_config.vocab_size,
            bias=False,
        )
        self.post_init()

    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_values_videos=None,
        attention_mask=None,
        position_ids=None,
        image_position_ids=None,
        video_position_ids=None,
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
            image_position_ids=image_position_ids,
            video_position_ids=video_position_ids,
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
        image_position_ids=None,
        video_position_ids=None,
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
            model_inputs["image_position_ids"] = image_position_ids
            model_inputs["video_position_ids"] = video_position_ids

        return model_inputs

    @classmethod
    def _load_visual(cls, vcfg, llm_dim):
        encoder, _ = torch.hub.load("facebookresearch/vjepa2", vcfg.vision_model_id)
        visual = VJEPA2VisualModule(
            encoder,
            vcfg.hidden_size,
            vcfg.merge_size,
            llm_dim,
            patches_per_side=vcfg.image_size // vcfg.patch_size,
            is_v21=True,
        )
        visual._tubelet_size = vcfg.tubelet_size
        return visual

    @classmethod
    def _extract_merger_state(cls, model_dir):
        model_dir = Path(model_dir)
        prefix = "model.visual.merger."

        def _collect(weights):
            return {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}

        try:
            index_file = model_dir / "model.safetensors.index.json"
            if index_file.exists():
                from safetensors.torch import load_file
                with open(index_file) as f:
                    weight_map = json.load(f)["weight_map"]
                shards = {v for k, v in weight_map.items() if k.startswith(prefix)}
                result = {}
                for shard in shards:
                    result.update(_collect(load_file(model_dir / shard)))
                return result
            single = model_dir / "model.safetensors"
            if single.exists():
                from safetensors.torch import load_file
                return _collect(load_file(single))
            bin_file = model_dir / "pytorch_model.bin"
            if bin_file.exists():
                return _collect(torch.load(bin_file, map_location="cpu", weights_only=True))
        except Exception:
            pass
        return {}

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        kwargs.setdefault("ignore_mismatched_sizes", True)
        merger_state = cls._extract_merger_state(pretrained_model_name_or_path)
        model = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        vcfg = model.config.vision_config
        visual = cls._load_visual(vcfg, model.config.text_config.hidden_size)
        if merger_state:
            visual.merger.load_state_dict(merger_state, strict=False)
        try:
            target_device = model.lm_head.weight.device
            if str(target_device) != "meta":
                visual.to(device=target_device)
        except Exception:
            pass
        model.model.visual = visual
        return model


class Gemma4VJepa21BModel(Gemma4VJEPAModel):
    config_class = VoRAGemma4VJepa21BConfig


class Gemma4VJepa21LModel(Gemma4VJEPAModel):
    config_class = VoRAGemma4VJepa21LConfig


class Gemma4VJepa21GModel(Gemma4VJEPAModel):
    config_class = VoRAGemma4VJepa21GConfig


__all__ = [
    "Gemma4VJEPAInnerModel",
    "Gemma4VJEPAModel",
    "Gemma4VJepa21BModel",
    "Gemma4VJepa21LModel",
    "Gemma4VJepa21GModel",
]


if __name__ == "__main__":
    # VJEPA2.1 Base: patch=16, image=384, tubelet=2, merge=2
    #   image: 1×24×24=576 encoder patches → 144 merged tokens  (grid [1,24,24])
    #   video: 8×24×24=4608 encoder patches → 1152 merged tokens (grid [8,24,24])
    PATCH, IMG_SZ, MERGE, TUBELET = 16, 384, 2, 2
    SPATIAL   = IMG_SZ // PATCH           # 24 patches per side
    SPAT_TOK  = (SPATIAL // MERGE) ** 2   # 144 merged tokens per image
    N_FRAMES  = 16
    T_PATCHES = N_FRAMES // TUBELET       # 8 temporal patches
    N_VID_TOK = T_PATCHES * SPAT_TOK      # 1152 merged video tokens
    HIDDEN    = 768                        # vjepa2_1_vit_base_384 hidden size

    IMG_TOK_ID = 258880  # Gemma4 config.image_token_id
    VID_TOK_ID = 258884  # Gemma4 config.video_token_id

    class MockVisual(nn.Module):
        """Replaces VJEPA2.1 encoder with random outputs for unit testing."""

        def __init__(self, hidden_size, merge_size, llm_dim, tubelet_size, patches_per_side):
            super().__init__()
            self._hidden_size = hidden_size
            self._merge_size = merge_size
            self._tubelet_size = tubelet_size
            self._patches_per_side = patches_per_side
            self.merger = nn.Sequential(
                nn.LayerNorm(merge_size ** 2 * hidden_size),
                nn.Linear(merge_size ** 2 * hidden_size, llm_dim),
                nn.GELU(),
                nn.Linear(llm_dim, llm_dim),
            )

        def forward(self, x):
            # x: [B, T, C, H, W]
            B, T = x.shape[0], x.shape[1]
            t = T // self._tubelet_size
            n = t * self._patches_per_side ** 2
            return torch.randn(B, n, self._hidden_size, dtype=x.dtype, device=x.device)

    class _TestModel(Gemma4VJepa21BModel):
        @classmethod
        def _load_visual(cls, vcfg, llm_dim):
            return MockVisual(HIDDEN, MERGE, llm_dim, TUBELET, SPATIAL)

    model = _TestModel.from_pretrained(
        "google/gemma-4-E2B-it", torch_dtype=torch.bfloat16
    )
    model.eval()

    device = next(model.parameters()).device
    dtype  = next(model.parameters()).dtype
    VOCAB  = model.config.text_config.vocab_size

    def _run(label, input_ids, expected_seq, **kwargs):
        seq_len = input_ids.shape[1]
        assert seq_len == expected_seq, f"{label}: seq={seq_len} != {expected_seq}"
        attn = torch.ones(1, seq_len, dtype=torch.long, device=device)
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn, **kwargs)
        shape = out.logits.shape
        assert shape == (1, expected_seq, VOCAB), f"{label}: logits {shape}"
        print(f"[PASS] {label}  logits={list(shape)}")

    def _gen(label, input_ids, max_new=3, **kwargs):
        seq_len = input_ids.shape[1]
        attn = torch.ones(1, seq_len, dtype=torch.long, device=device)
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attn,
                max_new_tokens=max_new,
                do_sample=False,
                **kwargs,
            )
        expected = (1, seq_len + max_new)
        assert tuple(out.shape) == expected, f"{label}: gen {tuple(out.shape)} != {expected}"
        print(f"[PASS] {label} generate={list(out.shape)}")

    def _ids(*parts):
        return torch.cat(parts, dim=1).to(device)

    # ------------------------------------------------------------------
    # Test 1 — Image only
    # [BOS, img×144, text×5] = 150 tokens
    # ------------------------------------------------------------------
    N = 1 + SPAT_TOK + 5
    ids = _ids(
        torch.tensor([[1]]),
        torch.full((1, SPAT_TOK), IMG_TOK_ID),
        torch.randint(100, 1000, (1, 5)),
    )
    img_media = dict(
        pixel_values=torch.randn(1, TUBELET, 3, IMG_SZ, IMG_SZ, dtype=dtype, device=device),
        image_position_ids=torch.tensor([[1, SPATIAL, SPATIAL]], device=device),
    )
    _run("image-only", ids, N, **img_media)
    _gen("image-only", ids, **img_media)

    # ------------------------------------------------------------------
    # Test 2 — Video only
    # [BOS, vid×1152, text×5] = 1158 tokens
    # ------------------------------------------------------------------
    N = 1 + N_VID_TOK + 5
    ids = _ids(
        torch.tensor([[1]]),
        torch.full((1, N_VID_TOK), VID_TOK_ID),
        torch.randint(100, 1000, (1, 5)),
    )
    vid_media = dict(
        pixel_values_videos=torch.randn(N_FRAMES, 3, IMG_SZ, IMG_SZ, dtype=dtype, device=device),
        video_position_ids=torch.tensor([[T_PATCHES, SPATIAL, SPATIAL]], device=device),
    )
    _run("video-only", ids, N, **vid_media)
    _gen("video-only", ids, **vid_media)

    # ------------------------------------------------------------------
    # Test 3 — Image + Video combined
    # [BOS, img×144, vid×1152, text×5] = 1302 tokens
    # ------------------------------------------------------------------
    N = 1 + SPAT_TOK + N_VID_TOK + 5
    ids = _ids(
        torch.tensor([[1]]),
        torch.full((1, SPAT_TOK), IMG_TOK_ID),
        torch.full((1, N_VID_TOK), VID_TOK_ID),
        torch.randint(100, 1000, (1, 5)),
    )
    _run("image+video", ids, N, **img_media, **vid_media)
    _gen("image+video", ids, **img_media, **vid_media)
