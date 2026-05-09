import numpy as np
import torch

from transformers.feature_extraction_utils import BatchFeature
from transformers.image_utils import PILImageResampling, SizeDict
from transformers.processing_utils import Unpack, VideosKwargs
from transformers.utils import TensorType
from transformers.video_processing_utils import BaseVideoProcessor
from transformers.video_utils import (
    VideoMetadata,
    group_videos_by_shape,
    reorder_videos,
    load_video,
)
from my_vora_omni.src.processor.processor_base import VoRAVisionConfig


class Gemma4VJEPAVideoProcessorKwargs(VideosKwargs, total=False):
    patch_size: int
    temporal_patch_size: int
    merge_size: int


class Gemma4VJEPAVideoProcessor(BaseVideoProcessor):
    VISION_CONFIG: VoRAVisionConfig = None

    model_input_names = [
        "pixel_values_videos",
        "video_grid_thw",
        "num_soft_tokens_per_video",
    ]
    do_resize = True
    do_rescale = True
    do_normalize = True
    do_convert_rgb = True
    resample = PILImageResampling.BICUBIC
    size = {"height": 384, "width": 384}
    fps = 2
    min_frames = 4
    max_frames = 32
    do_sample_frames = True
    valid_kwargs = Gemma4VJEPAVideoProcessorKwargs

    def __init__(self, **kwargs: Unpack[Gemma4VJEPAVideoProcessorKwargs]):
        cfg = self.VISION_CONFIG
        kwargs["image_mean"] = cfg.MEAN
        kwargs["image_std"] = cfg.STD
        kwargs["patch_size"] = cfg.patch_size
        kwargs["temporal_patch_size"] = cfg.tubelet_size
        kwargs["merge_size"] = cfg.MERGE_SIZE
        kwargs["size"] = {"height": cfg.image_size, "width": cfg.image_size}
        kwargs.pop(
            "num_frames", None
        )  # Gemma4 config stores num_frames=32; VJEPA uses fps+max_frames
        super().__init__(**kwargs)
        self.max_frames = (
            self.max_frames // self.temporal_patch_size
        ) * self.temporal_patch_size

    def _standardize_kwargs(self, size=None, **kwargs) -> dict:
        kwargs = super()._standardize_kwargs(size=size, **kwargs)
        size = kwargs.get("size", self.size)
        if not size.height or not size.width:
            raise ValueError("size must contain 'height' and 'width' keys.")
        return kwargs

    def sample_frames(
        self, metadata: VideoMetadata, num_frames=None, fps=None, **kwargs
    ):
        if fps is not None and num_frames is not None:
            raise ValueError("`num_frames` and `fps` are mutually exclusive.")

        total_num_frames = metadata.total_num_frames
        fps = fps if fps is not None else self.fps

        if num_frames is None:
            if metadata.fps is None:
                num_frames = total_num_frames
            else:
                num_frames = int(total_num_frames / metadata.fps * fps)
            num_frames = min(
                max(num_frames, self.min_frames), self.max_frames, total_num_frames
            )

        num_frames = (num_frames // self.temporal_patch_size) * self.temporal_patch_size
        num_frames = max(num_frames, self.temporal_patch_size)

        return np.linspace(0, total_num_frames - 1, num_frames).round().astype(int)

    def fetch_videos(self, video_url_or_urls, sample_indices_fn=None):
        if isinstance(video_url_or_urls, list):
            return list(
                zip(
                    *[
                        self.fetch_videos(x, sample_indices_fn=sample_indices_fn)
                        for x in video_url_or_urls
                    ]
                )
            )
        for backend in ("pyav", "decord", "opencv", "torchvision"):
            try:
                return load_video(
                    video_url_or_urls,
                    backend=backend,
                    sample_indices_fn=sample_indices_fn,
                )
            except Exception:
                continue
        raise RuntimeError(f"All video backends failed for: {video_url_or_urls}")

    def _preprocess(
        self,
        videos: list["torch.Tensor"],
        do_resize: bool = None,
        size: SizeDict = None,
        resample: "PILImageResampling | int | None" = None,
        do_rescale: bool = None,
        rescale_factor: float = None,
        do_normalize: bool = None,
        image_mean: float | list[float] | None = None,
        image_std: float | list[float] | None = None,
        patch_size: int = None,
        merge_size: int = None,
        temporal_patch_size: int = None,
        return_tensors: str | TensorType | None = None,
        **kwargs,
    ) -> BatchFeature:
        h_patch = size.height // patch_size
        w_patch = size.width // patch_size

        grouped_videos, grouped_videos_index = group_videos_by_shape(videos)
        resized_grouped = {}
        for shape, stacked in grouped_videos.items():
            B, T, C, H, W = stacked.shape
            if do_resize:
                stacked = stacked.view(B * T, C, H, W)
                stacked = self.resize(
                    stacked,
                    SizeDict(height=size.height, width=size.width),
                    resample=resample,
                )
                stacked = stacked.view(B, T, C, size.height, size.width)
            resized_grouped[shape] = stacked
        resized_videos = reorder_videos(resized_grouped, grouped_videos_index)

        grouped_videos, grouped_videos_index = group_videos_by_shape(resized_videos)
        processed_grouped = {}
        processed_grids = {}
        for shape, stacked in grouped_videos.items():
            stacked = self.rescale_and_normalize(
                stacked, do_rescale, rescale_factor, do_normalize, image_mean, image_std
            )

            T = stacked.shape[1]
            if pad := -T % temporal_patch_size:
                stacked = torch.cat(
                    [stacked, stacked[:, -1:].expand(-1, pad, -1, -1, -1)], dim=1
                )

            batch_size = stacked.shape[0]
            grid_t = stacked.shape[1] // temporal_patch_size
            processed_grouped[shape] = stacked
            processed_grids[shape] = [[grid_t, h_patch, w_patch]] * batch_size

        processed_videos = reorder_videos(processed_grouped, grouped_videos_index)
        processed_grids_ordered = reorder_videos(processed_grids, grouped_videos_index)

        pixel_values_videos = torch.stack(processed_videos, dim=0)
        video_grid_thw = torch.tensor(processed_grids_ordered, dtype=torch.long)

        num_soft_tokens_per_video = [
            int((h // merge_size) * (w // merge_size) * t)
            for t, h, w in video_grid_thw.tolist()
        ]

        return BatchFeature(
            data={
                "pixel_values_videos": pixel_values_videos,
                "video_grid_thw": video_grid_thw,
                "num_soft_tokens_per_video": num_soft_tokens_per_video,
            },
            tensor_type=return_tensors,
        )


class Gemma4VJepa2LVideoProcessor(Gemma4VJEPAVideoProcessor):
    VISION_CONFIG = VoRAVisionConfig("facebook/vjepa2-vitl-fpc64-256")


class Gemma4VJepa2GVideoProcessor(Gemma4VJEPAVideoProcessor):
    VISION_CONFIG = VoRAVisionConfig("facebook/vjepa2-vitg-fpc64-256")


class Gemma4VJepa21BVideoProcessor(Gemma4VJEPAVideoProcessor):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_base_384")


class Gemma4VJepa21LVideoProcessor(Gemma4VJEPAVideoProcessor):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_large_384")


class Gemma4VJepa21GVideoProcessor(Gemma4VJEPAVideoProcessor):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_giant_384")


__all__ = [
    "Gemma4VJEPAVideoProcessor",
    "Gemma4VJepa2LVideoProcessor",
    "Gemma4VJepa2GVideoProcessor",
    "Gemma4VJepa21BVideoProcessor",
    "Gemma4VJepa21LVideoProcessor",
    "Gemma4VJepa21GVideoProcessor",
]


if __name__ == "__main__":
    processor = Gemma4VJepa21BVideoProcessor.from_pretrained("google/gemma-4-E2B-it")

    result = processor(
        videos=["my_vora_omni/examples/01_dog.mp4", "my_vora_omni/examples/01_dog.mp4"],
        return_tensors="pt",
        fps=2,
    )

    print("pixel_values_videos:", result["pixel_values_videos"].shape)
    print("video_grid_thw:", result["video_grid_thw"])
    print("num_soft_tokens_per_video:", result["num_soft_tokens_per_video"])
