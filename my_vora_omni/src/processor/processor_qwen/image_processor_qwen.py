import torch
from torchvision.transforms.v2 import functional as tvF

from transformers.image_processing_backends import TorchvisionBackend
from transformers.image_processing_utils import BatchFeature
from transformers.image_transforms import group_images_by_shape, reorder_images
from transformers.image_utils import (
    ImageInput,
    PILImageResampling,
    SizeDict,
)
from transformers.processing_utils import ImagesKwargs, Unpack
from transformers.utils import TensorType, auto_docstring

from my_vora_omni.src.processor.processor_base import VoRAVisionConfig


class Qwen3VJEPAImageProcessorKwargs(ImagesKwargs, total=False):
    patch_size: int
    temporal_patch_size: int


class Qwen3VJEPAImageProcessor(TorchvisionBackend):
    VISION_CONFIG: VoRAVisionConfig = None

    model_input_names = ["pixel_values", "image_grid_thw"]
    do_resize = True
    do_rescale = True
    do_normalize = True
    do_convert_rgb = True
    resample = PILImageResampling.BICUBIC
    size = {"height": 384, "width": 384}
    valid_kwargs = Qwen3VJEPAImageProcessorKwargs

    def __init__(self, **kwargs: Unpack[Qwen3VJEPAImageProcessorKwargs]):
        cfg = self.VISION_CONFIG
        kwargs["image_mean"] = cfg.MEAN
        kwargs["image_std"] = cfg.STD
        kwargs["patch_size"] = cfg.patch_size
        kwargs["merge_size"] = cfg.MERGE_SIZE
        kwargs["temporal_patch_size"] = cfg.tubelet_size
        kwargs["size"] = {"height": cfg.image_size, "width": cfg.image_size}
        super().__init__(**kwargs)

    def _standardize_kwargs(self, size=None, **kwargs) -> dict:
        kwargs = super()._standardize_kwargs(size=size, **kwargs)
        size = kwargs.get("size", self.size)
        if not size.height or not size.width:
            raise ValueError("size must contain 'height' and 'width' keys.")
        return kwargs

    def preprocess(
        self,
        images: ImageInput,
        **kwargs: Unpack[Qwen3VJEPAImageProcessorKwargs],
    ) -> BatchFeature:
        return super().preprocess(images, **kwargs)

    def _preprocess(
        self,
        images: list["torch.Tensor"],
        do_resize: bool = None,
        size: SizeDict = None,
        resample: "PILImageResampling | tvF.InterpolationMode | int | None" = None,
        do_rescale: bool = None,
        rescale_factor: float = None,
        do_normalize: bool = None,
        image_mean: float | list[float] | None = None,
        image_std: float | list[float] | None = None,
        patch_size: int = None,
        temporal_patch_size: int = None,
        disable_grouping: bool | None = None,
        return_tensors: str | TensorType | None = None,
        **kwargs,
    ) -> BatchFeature:
        h_patch = size.height // patch_size

        grouped_images, grouped_images_index = group_images_by_shape(
            images, disable_grouping=disable_grouping
        )
        resized_grouped = {}
        for shape, stacked in grouped_images.items():
            if do_resize:
                stacked = self.resize(
                    stacked,
                    SizeDict(height=size.height, width=size.width),
                    resample=resample,
                )
            resized_grouped[shape] = stacked
        resized_images = reorder_images(resized_grouped, grouped_images_index)

        grouped_images, grouped_images_index = group_images_by_shape(
            resized_images, disable_grouping=disable_grouping
        )
        processed_grouped = {}
        processed_grids = {}
        for shape, stacked in grouped_images.items():
            stacked = self.rescale_and_normalize(
                stacked, do_rescale, rescale_factor, do_normalize, image_mean, image_std
            )
            stacked = stacked.unsqueeze(1).repeat(1, temporal_patch_size, 1, 1, 1)
            # [B, temporal_patch_size, C, H, W]
            batch_size = stacked.shape[0]
            processed_grouped[shape] = stacked
            processed_grids[shape] = [[1, h_patch, h_patch]] * batch_size

        processed_images = reorder_images(processed_grouped, grouped_images_index)
        processed_grids_ordered = reorder_images(processed_grids, grouped_images_index)

        pixel_values = torch.stack(processed_images, dim=0)
        image_grid_thw = torch.tensor(processed_grids_ordered, dtype=torch.long)

        return BatchFeature(
            data={"pixel_values": pixel_values, "image_grid_thw": image_grid_thw},
            tensor_type=return_tensors,
        )


class Qwen3VJepa2LImageProcessor(Qwen3VJEPAImageProcessor):
    VISION_CONFIG = VoRAVisionConfig("facebook/vjepa2-vitl-fpc64-256")


class Qwen3VJepa2GImageProcessor(Qwen3VJEPAImageProcessor):
    VISION_CONFIG = VoRAVisionConfig("facebook/vjepa2-vitg-fpc64-256")


class Qwen3VJepa21BImageProcessor(Qwen3VJEPAImageProcessor):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_base_384")


class Qwen3VJepa21LImageProcessor(Qwen3VJEPAImageProcessor):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_large_384")


class Qwen3VJepa21GImageProcessor(Qwen3VJEPAImageProcessor):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_giant_384")


__all__ = [
    "Qwen3VJepa2LImageProcessor",
    "Qwen3VJepa2GImageProcessor",
    "Qwen3VJepa21BImageProcessor",
    "Qwen3VJepa21LImageProcessor",
    "Qwen3VJepa21GImageProcessor",
]


if __name__ == "__main__":
    from PIL import Image

    processor = Qwen3VJepa2LImageProcessor.from_pretrained("Qwen/Qwen3.5-0.8B")

    image = Image.open("my_vora_omni/examples/01_dog.jpg")
    result = processor(images=[image], return_tensors="pt")

    print("pixel_values:", result["pixel_values"].shape)
    print("image_grid_thw:", result["image_grid_thw"])
