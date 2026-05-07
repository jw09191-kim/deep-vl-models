import os
import torch

from transformers import (
    Gemma4ImageProcessor,
    Gemma4VideoProcessor,
    Gemma4Processor,
)
from .processor_base import VoRAVisionConfig, VJEPAImageMixin, VJEPAVideoMixin


def _inject_video_timestamps(
    input_ids_list,
    video_token_id,
    video_grid_thw,
    video_meta_list,
    tubelet_size,
    tokenizer,
):
    grid_list = (
        video_grid_thw.tolist()
        if hasattr(video_grid_thw, "tolist")
        else list(video_grid_thw)
    )
    result = []
    vid_idx = 0
    i = 0
    while i < len(input_ids_list):
        if input_ids_list[i] != video_token_id:
            result.append(input_ids_list[i])
            i += 1
            continue
        if vid_idx >= len(grid_list):
            result.append(input_ids_list[i])
            i += 1
            continue

        g = grid_list[vid_idx]
        grid_t = int(g[0])
        j = i
        while j < len(input_ids_list) and input_ids_list[j] == video_token_id:
            j += 1
        block_len = j - i
        tokens_per_t = block_len // grid_t

        meta = video_meta_list[vid_idx] if vid_idx < len(video_meta_list) else None
        for t in range(grid_t):
            if meta is not None:
                fps, frame_indices = meta
                fi = t * tubelet_size
                frame_idx = (
                    frame_indices[fi] if fi < len(frame_indices) else frame_indices[-1]
                )
                ts_ids = tokenizer.encode(
                    f"{frame_idx / fps:.1f}s", add_special_tokens=False
                )
                result.extend(ts_ids)
            result.extend(
                input_ids_list[i + t * tokens_per_t : i + (t + 1) * tokens_per_t]
            )
        i = j
        vid_idx += 1
    return result


class Gemma4VJEPAImageProcessor(VJEPAImageMixin, Gemma4ImageProcessor):
    def __init__(
        self, vision_model_id: str = "facebook/vjepa2-vitl-fpc64-256", **kwargs
    ):
        cfg = VoRAVisionConfig(vision_model_id)

        kwargs["patch_size"] = cfg.patch_size
        kwargs["image_mean"] = cfg.MEAN
        kwargs["image_std"] = cfg.STD

        super().__init__(**kwargs)
        self.tubelet_size = cfg.tubelet_size
        self.image_size = cfg.image_size
        self.merge_size = cfg.MERGE_SIZE

    def _preprocess(self, images, **kwargs):
        return self._vjepa_preprocess_images(images, **kwargs)


class Gemma4VJEPAVideoProcessor(VJEPAVideoMixin, Gemma4VideoProcessor):
    def __init__(
        self, vision_model_id: str = "facebook/vjepa2-vitl-fpc64-256", **kwargs
    ):
        cfg = VoRAVisionConfig(vision_model_id)

        kwargs["patch_size"] = cfg.patch_size
        kwargs["image_mean"] = cfg.MEAN
        kwargs["image_std"] = cfg.STD
        super().__init__(**kwargs)
        self.tubelet_size = cfg.tubelet_size
        self.image_size = cfg.image_size
        self.merge_size = cfg.MERGE_SIZE

        self.max_frames = int(os.environ.get("FPS_MAX_FRAMES", "16"))
        self.max_frames = (self.max_frames // self.tubelet_size) * self.tubelet_size
        self.num_frames = max(self.tubelet_size, self.max_frames)

        self._last_video_meta = []

    def preprocess(self, videos, **kwargs):
        result = super().preprocess(videos, **kwargs)

        self._last_video_meta = []
        if "video_metadata" in result:
            for meta in result["video_metadata"]:
                fps = float(meta.fps) if getattr(meta, "fps", None) is not None else 1.0
                indices = (
                    list(meta.frames_indices)
                    if getattr(meta, "frames_indices", None) is not None
                    else []
                )
                self._last_video_meta.append((fps, indices))

                meta.fps = 1
                if (
                    getattr(meta, "frames_indices", None) is not None
                    and len(meta.frames_indices) > 0
                ):
                    meta.frames_indices = [meta.frames_indices[0]]

        return result

    def _preprocess(self, videos, **kwargs):
        return self._vjepa_preprocess_videos(videos, **kwargs)


class Gemma4VJEPAProcessor(Gemma4Processor):
    VISION_MODEL_ID = None

    def __init__(
        self,
        feature_extractor=None,
        image_processor=None,
        tokenizer=None,
        video_processor=None,
        chat_template=None,
        **kwargs,
    ):
        cfg = VoRAVisionConfig(self.VISION_MODEL_ID)
        image_seq_length = (cfg.image_size // cfg.patch_size // cfg.MERGE_SIZE) ** 2

        super().__init__(
            feature_extractor=feature_extractor,
            image_processor=image_processor,
            tokenizer=tokenizer,
            video_processor=video_processor,
            chat_template=chat_template,
            image_seq_length=image_seq_length,
            **kwargs,
        )

    def __call__(self, text=None, videos=None, **kwargs):
        custom_meta = kwargs.pop("custom_video_meta", None)

        result = super().__call__(text=text, videos=videos, **kwargs)

        if custom_meta:
            video_meta = [
                (m["fps"], m["indices"])
                for m in custom_meta
                if len(m.get("indices", [])) > 0
            ]
        else:
            video_meta = [
                m
                for m in getattr(self.video_processor, "_last_video_meta", [])
                if len(m[1]) > 0
            ]

        if video_meta:
            video_token_id = self.tokenizer.convert_tokens_to_ids("<|video|>")
            video_grid_thw = result.get("video_grid_thw")
            if video_grid_thw is not None and "input_ids" in result:
                ids_list = result["input_ids"][0].tolist()
                new_ids = _inject_video_timestamps(
                    ids_list,
                    video_token_id,
                    video_grid_thw,
                    video_meta,
                    self.video_processor.tubelet_size,
                    self.tokenizer,
                )
                new_tensor = torch.tensor(
                    [new_ids],
                    dtype=result["input_ids"].dtype,
                    device=result["input_ids"].device,
                )
                result["input_ids"] = new_tensor
                if "attention_mask" in result:
                    result["attention_mask"] = torch.ones_like(new_tensor)
        return result

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        processor = super().from_pretrained(
            pretrained_model_name_or_path, *args, **kwargs
        )

        processor.image_processor = Gemma4VJEPAImageProcessor(
            vision_model_id=cls.VISION_MODEL_ID, **kwargs
        )
        processor.video_processor = Gemma4VJEPAVideoProcessor(
            vision_model_id=cls.VISION_MODEL_ID, **kwargs
        )

        if getattr(processor, "chat_template", None) is None:
            jinja_path = os.path.join(
                pretrained_model_name_or_path, "chat_template.jinja"
            )
            if os.path.exists(jinja_path):
                with open(jinja_path) as f:
                    processor.chat_template = f.read()

        return processor


class Gemma4VJepa2LProcessor(Gemma4VJEPAProcessor):
    VISION_MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"


class Gemma4VJepa2GProcessor(Gemma4VJEPAProcessor):
    VISION_MODEL_ID = "facebook/vjepa2-vitg-fpc64-256"


class Gemma4VJEPA21BProcessor(Gemma4VJEPAProcessor):
    VISION_MODEL_ID = "vjepa2_1_vit_base_384"


class Gemma4VJEPA21LProcessor(Gemma4VJEPAProcessor):
    VISION_MODEL_ID = "vjepa2_1_vit_large_384"


class Gemma4VJEPA21GProcessor(Gemma4VJEPAProcessor):
    VISION_MODEL_ID = "vjepa2_1_vit_giant_384"
