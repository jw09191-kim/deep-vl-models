import re

from transformers import Gemma4Processor
from transformers.image_utils import ImageInput, make_nested_list_of_images
from transformers.tokenization_utils_base import PreTokenizedInput, TextInput
from transformers.video_utils import VideoInput
from transformers.image_processing_utils import BatchFeature

from my_vora_omni.src.processor.processor_base import VoRAVisionConfig
from my_vora_omni.src.processor.processor_gemma.image_processor_gemma import *
from my_vora_omni.src.processor.processor_gemma.video_processor_gemma import *


class Gemma4VJEPAProcessor(Gemma4Processor):
    VISION_CONFIG: VoRAVisionConfig = None
    IMAGE_PROCESSOR_CLS = None
    VIDEO_PROCESSOR_CLS = None

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        processor = super().from_pretrained(
            pretrained_model_name_or_path, *args, **kwargs
        )
        cfg = cls.VISION_CONFIG
        processor.image_seq_length = (
            cfg.image_size // cfg.patch_size // cfg.MERGE_SIZE
        ) ** 2
        processor.image_processor = cls.IMAGE_PROCESSOR_CLS()
        processor.video_processor = cls.VIDEO_PROCESSOR_CLS()
        return processor

    def __call__(
        self,
        images: ImageInput | None = None,
        text: (
            TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput]
        ) = None,
        videos: VideoInput | None = None,
        **kwargs,
    ) -> BatchFeature:
        if text is None and images is None and videos is None:
            raise ValueError("Provide at least one of `text`, `images`, or `videos`.")

        if isinstance(text, str):
            text = [text]
        elif text is not None and not isinstance(text[0], str):
            raise TypeError(
                "Invalid input text. Please provide a string, or a list of strings."
            )

        return_tensors = kwargs.get("return_tensors")

        # --- images ---
        image_inputs = {}
        if images is not None:
            images = self.image_processor.fetch_images(images)
            batched_images = make_nested_list_of_images(images)
            image_inputs = self.image_processor(images, return_tensors=None)
            num_soft_tokens = image_inputs.pop("num_soft_tokens_per_image")

            if not text:
                text = [
                    " ".join([self.image_token] * len(imgs)) for imgs in batched_images
                ]

            replacements = (
                f"{self.boi_token}{self.image_token * n}{self.eoi_token}"
                for n in num_soft_tokens
            )
            text = [
                re.sub(re.escape(self.image_token), lambda _: next(replacements), t)
                for t in text
            ]

        # --- videos ---
        video_inputs = {}
        if videos is not None:
            video_kwargs = {k: kwargs[k] for k in ("fps", "num_frames") if k in kwargs}
            video_result = self.video_processor(
                videos=videos, return_metadata=True, return_tensors=None, **video_kwargs
            )
            num_soft_tokens_per_video = video_result.pop("num_soft_tokens_per_video")
            video_metadata_list = video_result.pop("video_metadata", [])
            video_grid_thw = video_result.get("video_grid_thw")
            video_inputs = dict(video_result)  # pixel_values_videos, video_grid_thw

            if not text:
                text = [self.video_token] * len(num_soft_tokens_per_video)

            tps = self.video_processor.temporal_patch_size
            merge = self.video_processor.merge_size

            video_replacements = []
            for i, total_tokens in enumerate(num_soft_tokens_per_video):
                grid = video_grid_thw[i] if video_grid_thw is not None else None
                if grid is not None:
                    grid_t, h, w = grid.tolist()
                    tokens_per_seg = (h // merge) * (w // merge)
                else:
                    grid_t, tokens_per_seg = 1, total_tokens

                meta = video_metadata_list[i] if i < len(video_metadata_list) else None
                if meta is not None and meta.fps and meta.frames_indices is not None:
                    fps = meta.fps
                    # one timestamp per temporal tube (first frame of each tube)
                    tube_starts = meta.frames_indices[::tps][:grid_t]
                    timestamps = [tube_starts[j] / fps for j in range(len(tube_starts))]
                else:
                    timestamps = [0.0] * grid_t

                segs = " ".join(
                    f"{int(ts // 60):02d}:{int(ts % 60):02d} "
                    f"{self.boi_token}{self.video_token * tokens_per_seg}{self.eoi_token}"
                    for ts in timestamps
                )
                video_replacements.append(segs)

            repl_iter = iter(video_replacements)
            text = [
                re.sub(re.escape(self.video_token), lambda _: next(repl_iter), t)
                for t in text
            ]

        return_mm_token_type_ids = kwargs.get("return_mm_token_type_ids", True)
        text_inputs = self.tokenizer(
            text=text,
            return_tensors=return_tensors,
            padding=kwargs.get("padding", False),
        )

        if return_mm_token_type_ids:
            text_inputs["mm_token_type_ids"] = self.create_mm_token_type_ids(
                text_inputs["input_ids"]
            )

        return BatchFeature(
            data={**text_inputs, **image_inputs, **video_inputs},
            tensor_type=return_tensors,
        )


class Gemma4VJepa2LProcessor(Gemma4VJEPAProcessor):
    VISION_CONFIG = VoRAVisionConfig("facebook/vjepa2-vitl-fpc64-256")
    IMAGE_PROCESSOR_CLS = Gemma4VJepa2LImageProcessor
    VIDEO_PROCESSOR_CLS = Gemma4VJepa2LVideoProcessor


class Gemma4VJepa2GProcessor(Gemma4VJEPAProcessor):
    VISION_CONFIG = VoRAVisionConfig("facebook/vjepa2-vitg-fpc64-256")
    IMAGE_PROCESSOR_CLS = Gemma4VJepa2GImageProcessor
    VIDEO_PROCESSOR_CLS = Gemma4VJepa2GVideoProcessor


class Gemma4VJepa21BProcessor(Gemma4VJEPAProcessor):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_base_384")
    IMAGE_PROCESSOR_CLS = Gemma4VJepa21BImageProcessor
    VIDEO_PROCESSOR_CLS = Gemma4VJepa21BVideoProcessor


class Gemma4VJepa21LProcessor(Gemma4VJEPAProcessor):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_large_384")
    IMAGE_PROCESSOR_CLS = Gemma4VJepa21LImageProcessor
    VIDEO_PROCESSOR_CLS = Gemma4VJepa21LVideoProcessor


class Gemma4VJepa21GProcessor(Gemma4VJEPAProcessor):
    VISION_CONFIG = VoRAVisionConfig("vjepa2_1_vit_giant_384")
    IMAGE_PROCESSOR_CLS = Gemma4VJepa21GImageProcessor
    VIDEO_PROCESSOR_CLS = Gemma4VJepa21GVideoProcessor


__all__ = [
    "Gemma4VJEPAProcessor",
    "Gemma4VJepa2LProcessor",
    "Gemma4VJepa2GProcessor",
    "Gemma4VJepa21BProcessor",
    "Gemma4VJepa21LProcessor",
    "Gemma4VJepa21GProcessor",
]


if __name__ == "__main__":
    from PIL import Image

    processor = Gemma4VJepa21BProcessor.from_pretrained("google/gemma-4-E2B-it")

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
    print("input_ids:", inputs["input_ids"].shape)
    print("pixel_values:", inputs["pixel_values"].shape)
    print("image_grid_thw:", inputs["image_grid_thw"])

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
    print("input_ids:", inputs["input_ids"].shape)
    print("pixel_values_videos:", inputs["pixel_values_videos"].shape)
    print("video_grid_thw:", inputs["video_grid_thw"])

    def compress_tokens(text):
        return re.sub(
            r"(<[^<>]+>)(\1)+",
            lambda m: f"{m.group(1)}x{m.group(0).count(m.group(1))}",
            text,
        )

    decoded = processor.tokenizer.decode(inputs["input_ids"][0])
    compressed = compress_tokens(decoded)
    # insert newline before each MM:SS timestamp (consume preceding space)
    formatted = re.sub(r" ?(\d{2}:\d{2} )", r"\n\1", compressed)
    print(formatted)

    import re

    def compress_tokens(text):
        return re.sub(
            r"(<\|[^>]+\|>)(\1)+",
            lambda m: f"{m.group(1)}x{m.group(0).count(m.group(1))}",
            text,
        )

    decoded = processor.tokenizer.decode(inputs["input_ids"][0])
    compressed = compress_tokens(decoded)

    formatted = re.sub(r"(<\d+\.\d+ seconds>)", r"\n\1", compressed)
    print(formatted)
