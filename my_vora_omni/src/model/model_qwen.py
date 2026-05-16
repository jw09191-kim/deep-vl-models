from torch import nn
import torch
from transformers import Qwen3_5ForConditionalGeneration, Qwen3_5Model
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

from my_vora_omni.src.model.model_base import VJEPA2VisualModule
from my_vora_omni.src.config.config_qwen import (
    VoRAQwen3_5Config,
    VoRAQwen3_5VJepa21BConfig,
    VoRAQwen3_5VJepa21LConfig,
    VoRAQwen3_5VJepa21GConfig,
)


class Qwen3_5VJEPAInnerModel(Qwen3_5Model):
    _keys_to_ignore_on_load_missing = [r"^visual\."]
    _keys_to_ignore_on_load_unexpected = [r"^visual\."]

    def __init__(self, config):
        # Qwen3_5Model.__init__을 건너뛰어 native Qwen3.5 비전 인코더 생성을 방지
        super(Qwen3_5Model, self).__init__(config)
        self.visual = None
        self.language_model = Qwen3_5TextModel._from_config(config.text_config)
        self.rope_deltas = None
        self.post_init()

    def get_image_features(self, pixel_values, image_grid_thw, **kwargs):
        dtype = next(self.visual.parameters()).dtype
        pixel_values = pixel_values.to(dtype=dtype)
        # VJEPA2.1 expects [B, T, C, H, W]; reshape from [N*T, C, H, W]
        tps = self.visual._tubelet_size
        pixel_values = pixel_values.reshape(-1, tps, *pixel_values.shape[1:])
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
    config_class = VoRAQwen3_5Config

    def __init__(self, config):
        super(Qwen3_5ForConditionalGeneration, self).__init__(config)
        self.model = Qwen3_5VJEPAInnerModel(config)
        self.lm_head = nn.Linear(
            config.text_config.hidden_size,
            config.text_config.vocab_size,
            bias=False,
        )
        self.post_init()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        merger_state = cls._extract_merger_state(pretrained_model_name_or_path)
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        visual = cls._load_visual(
            model.config.vision_config, model.config.text_config.hidden_size
        )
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

    @classmethod
    def _extract_merger_state(cls, model_dir):
        """Extract visual.merger weights from checkpoint (pre-load before super ignores them)."""
        import json
        from pathlib import Path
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


class Qwen3_5VJepa21BModel(Qwen3_5VJEPAModel):
    config_class = VoRAQwen3_5VJepa21BConfig


class Qwen3_5VJepa21LModel(Qwen3_5VJEPAModel):
    config_class = VoRAQwen3_5VJepa21LConfig


class Qwen3_5VJepa21GModel(Qwen3_5VJEPAModel):
    config_class = VoRAQwen3_5VJepa21GConfig


__all__ = [
    "Qwen3_5VJEPAInnerModel",
    "Qwen3_5VJEPAModel",
    "Qwen3_5VJepa21BModel",
    "Qwen3_5VJepa21LModel",
    "Qwen3_5VJepa21GModel",
]


if __name__ == "__main__":
    # VJEPA2.1 Base: patch=16, image=384, tubelet=2, merge=2
    #   image : 1×12×12 = 144 tokens  (grid_thw [1,24,24])
    #   video : 8×12×12 = 1152 tokens (grid_thw [8,24,24], 16 frames)
    PATCH   = 16
    IMG_SZ  = 384
    MERGE   = 2
    TUBELET = 2

    SPATIAL   = IMG_SZ // PATCH            # 24  (pre-merge side)
    SPAT_TOK  = (SPATIAL // MERGE) ** 2    # 144 (merged spatial tokens)
    N_FRAMES  = 16
    T_PATCHES = N_FRAMES // TUBELET        # 8   (temporal patches)
    N_VID_TOK = T_PATCHES * SPAT_TOK       # 1152

    model = Qwen3_5VJepa21BModel.from_pretrained(
        "Qwen/Qwen3.5-0.8B", torch_dtype=torch.bfloat16
    )
    model.eval()

    IMG_TOK_ID = model.config.image_token_id   # 248056
    VID_TOK_ID = getattr(model.config, "video_token_id", IMG_TOK_ID)

    def _run(label, input_ids, mm_token_type_ids, expected_seq, **media_kwargs):
        seq_len = input_ids.shape[1]
        assert seq_len == expected_seq, f"{label}: expected seq={expected_seq}, got {seq_len}"
        with torch.no_grad():
            out = model(
                input_ids=input_ids,
                attention_mask=torch.ones(1, seq_len, dtype=torch.long),
                mm_token_type_ids=mm_token_type_ids,
                **media_kwargs,
            )
        shape = out.logits.shape
        assert shape == (1, expected_seq, model.config.text_config.vocab_size), \
            f"{label}: unexpected logits shape {shape}"
        print(f"[PASS] {label}  logits={list(shape)}")

    def _gen(label, input_ids, mm_token_type_ids, max_new=3, **media_kwargs):
        seq_len = input_ids.shape[1]
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones(1, seq_len, dtype=torch.long),
                mm_token_type_ids=mm_token_type_ids,
                max_new_tokens=max_new,
                do_sample=False,
                **media_kwargs,
            )
        expected = (1, seq_len + max_new)
        assert tuple(out.shape) == expected, f"{label}: expected {expected}, got {tuple(out.shape)}"
        print(f"[PASS] {label}  generated={list(out.shape)}")

    # ------------------------------------------------------------------
    # Test 1 — Image only
    # [BOS, img×144, text×5] = 150 tokens
    # ------------------------------------------------------------------
    N = 1 + SPAT_TOK + 5
    ids = torch.cat([
        torch.tensor([[1]]),
        torch.full((1, SPAT_TOK), IMG_TOK_ID),
        torch.randint(100, 1000, (1, 5)),
    ], dim=1)
    ttids = torch.zeros(1, N, dtype=torch.int)
    ttids[0, 1 : 1 + SPAT_TOK] = 1

    img_media = dict(
        pixel_values=torch.randn(TUBELET, 3, IMG_SZ, IMG_SZ, dtype=torch.bfloat16),
        image_grid_thw=torch.tensor([[1, SPATIAL, SPATIAL]]),
    )
    _run("image-only", ids, ttids, N, **img_media)
    _gen("image-only", ids, ttids, **img_media)

    # Qwen3.5는 video를 timestamp로 프레임 단위로 분리:
    # get_rope_index가 [[T,H,W]] → [[1,H,W]]×T 로 확장 후 type=2 그룹마다 1개씩 소비.
    # → type=2 토큰을 T개의 독립 그룹으로 끊어야 함.
    SEP = getattr(model.config, "vision_start_token_id", 1)
    FRAME_LEN = 1 + SPAT_TOK          # separator(0) + video_tokens(2)

    # ------------------------------------------------------------------
    # Test 2 — Video only
    # [BOS(0), (sep+vid×144)×8, text×5] = 1 + 8×145 + 5 = 1166 tokens
    # ------------------------------------------------------------------
    frame = torch.cat([torch.full((1, 1), SEP), torch.full((1, SPAT_TOK), VID_TOK_ID)], dim=1)
    vid_seq = frame.repeat(1, T_PATCHES)                   # [1, 8*145=1160]
    N = 1 + T_PATCHES * FRAME_LEN + 5
    ids = torch.cat([torch.tensor([[1]]), vid_seq, torch.randint(100, 1000, (1, 5))], dim=1)
    ttids = torch.zeros(1, N, dtype=torch.int)
    for i in range(T_PATCHES):
        start = 1 + i * FRAME_LEN + 1     # BOS + i frames + skip separator
        ttids[0, start : start + SPAT_TOK] = 2

    vid_media = dict(
        pixel_values_videos=torch.randn(N_FRAMES, 3, IMG_SZ, IMG_SZ, dtype=torch.bfloat16),
        video_grid_thw=torch.tensor([[T_PATCHES, SPATIAL, SPATIAL]]),
    )
    _run("video-only", ids, ttids, N, **vid_media)
    _gen("video-only", ids, ttids, **vid_media)

    # ------------------------------------------------------------------
    # Test 3 — Image + Video combined
    # [BOS(0), img×144(1), (sep+vid×144)×8, text×5] = 1 + 144 + 8×145 + 5 = 1310 tokens
    # ------------------------------------------------------------------
    N = 1 + SPAT_TOK + T_PATCHES * FRAME_LEN + 5
    ids = torch.cat([
        torch.tensor([[1]]),
        torch.full((1, SPAT_TOK), IMG_TOK_ID),
        vid_seq,
        torch.randint(100, 1000, (1, 5)),
    ], dim=1)
    ttids = torch.zeros(1, N, dtype=torch.int)
    ttids[0, 1 : 1 + SPAT_TOK] = 1                        # image
    vid_offset = 1 + SPAT_TOK
    for i in range(T_PATCHES):
        start = vid_offset + i * FRAME_LEN + 1
        ttids[0, start : start + SPAT_TOK] = 2             # each video frame

    combined_media = dict(
        pixel_values=torch.randn(TUBELET, 3, IMG_SZ, IMG_SZ, dtype=torch.bfloat16),
        image_grid_thw=torch.tensor([[1, SPATIAL, SPATIAL]]),
        pixel_values_videos=torch.randn(N_FRAMES, 3, IMG_SZ, IMG_SZ, dtype=torch.bfloat16),
        video_grid_thw=torch.tensor([[T_PATCHES, SPATIAL, SPATIAL]]),
    )
    _run("image+video", ids, ttids, N, **combined_media)
    _gen("image+video", ids, ttids, **combined_media)
