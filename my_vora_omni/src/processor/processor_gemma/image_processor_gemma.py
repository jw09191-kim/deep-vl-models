import torch

from transformers.image_processing_backends import TorchvisionBackend
from transformers.image_processing_utils import BatchFeature
from transformers.image_transforms import group_images_by_shape, reorder_images
from transformers.image_utils import ImageInput, PILImageResampling, SizeDict
from transformers.processing_utils import ImagesKwargs, Unpack
from transformers.utils import TensorType

from my_vora_omni.src.config.config_gemma import (
    VoRAGemma4VJepa21BConfig,
    VoRAGemma4VJepa21LConfig,
    VoRAGemma4VJepa21GConfig,
)


class Gemma4VJEPAImageProcessorKwargs(ImagesKwargs, total=False):
    patch_size: int
    merge_size: int
    temporal_patch_size: int


class Gemma4VJEPAImageProcessor(TorchvisionBackend):
    CONFIG_CLASS = None  # VoRAGemma4VJepa21B/L/GConfig

    model_input_names = [
        "pixel_values",
        "image_position_ids",
        "num_soft_tokens_per_image",
    ]
    do_resize = True
    do_rescale = True
    do_normalize = True
    do_convert_rgb = True
    resample = PILImageResampling.BICUBIC
    size = {"height": 384, "width": 384}
    valid_kwargs = Gemma4VJEPAImageProcessorKwargs

    def __init__(self, **kwargs: Unpack[Gemma4VJEPAImageProcessorKwargs]):
        vcfg = self.CONFIG_CLASS().vision_config
        kwargs["image_mean"] = vcfg.image_mean
        kwargs["image_std"] = vcfg.image_std
        kwargs["patch_size"] = vcfg.patch_size
        kwargs["merge_size"] = vcfg.merge_size
        kwargs["temporal_patch_size"] = vcfg.tubelet_size
        kwargs["size"] = {"height": vcfg.image_size, "width": vcfg.image_size}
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
        **kwargs: Unpack[Gemma4VJEPAImageProcessorKwargs],
    ) -> BatchFeature:
        return super().preprocess(images, **kwargs)

    def _preprocess(
        self,
        images: list["torch.Tensor"],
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
            batch_size = stacked.shape[0]
            processed_grouped[shape] = stacked
            processed_grids[shape] = [[1, h_patch, h_patch]] * batch_size

        processed_images = reorder_images(processed_grouped, grouped_images_index)
        processed_grids_ordered = reorder_images(processed_grids, grouped_images_index)

        pixel_values = torch.stack(processed_images, dim=0)
        image_position_ids = torch.tensor(processed_grids_ordered, dtype=torch.long)

        num_soft_tokens_per_image = [
            int((h // merge_size) * (w // merge_size) * t)
            for t, h, w in image_position_ids.tolist()
        ]

        return BatchFeature(
            data={
                "pixel_values": pixel_values,
                "image_position_ids": image_position_ids,
                "num_soft_tokens_per_image": num_soft_tokens_per_image,
            },
            tensor_type=return_tensors,
        )


class Gemma4VJepa21BImageProcessor(Gemma4VJEPAImageProcessor):
    CONFIG_CLASS = VoRAGemma4VJepa21BConfig


class Gemma4VJepa21LImageProcessor(Gemma4VJEPAImageProcessor):
    CONFIG_CLASS = VoRAGemma4VJepa21LConfig


class Gemma4VJepa21GImageProcessor(Gemma4VJEPAImageProcessor):
    CONFIG_CLASS = VoRAGemma4VJepa21GConfig


__all__ = [
    "Gemma4VJEPAImageProcessor",
    "Gemma4VJepa21BImageProcessor",
    "Gemma4VJepa21LImageProcessor",
    "Gemma4VJepa21GImageProcessor",
]


if __name__ == "__main__":
    from PIL import Image

    processor = Gemma4VJepa21BImageProcessor()

    image = Image.open("my_vora_omni/examples/01_dog.jpg")
    result = processor(images=[image, image], return_tensors="pt")

    print("pixel_values:", result["pixel_values"].shape)
    print("image_position_ids:", result["image_position_ids"])
    print("num_soft_tokens_per_image:", result["num_soft_tokens_per_image"])
    assert result["image_position_ids"].shape == (
        2,
        3,
    ), "image_position_ids shape mismatch"
    print("[PASS] image_processor")
