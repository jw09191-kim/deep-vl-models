import torch
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional
from swift.template import Template
from swift.template.template_inputs import StdTemplateInputs
from swift.template.templates.utils import ChatmlTemplateMeta
from swift.template.utils import Prompt, findall


@dataclass
class Lfm2TemplateMeta(ChatmlTemplateMeta):
    default_system: Optional[str] = "You are a helpful assistant."


class Lfm2VLVJEPATemplate(Template):
    image_token_id = 396  # Lfm2VlConfig.image_token_id

    def replace_tag(
        self, media_type: Literal["image", "video", "audio"], index: int, inputs: StdTemplateInputs
    ) -> List:
        # LFM2-VL has no separate video token; videos are represented as <image> in the template.
        return ["<image>"]

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = Template._encode(self, inputs)
        input_ids = encoded["input_ids"]
        labels = encoded["labels"]
        loss_scale = encoded.get("loss_scale", None)

        n_images = len(inputs.images) if inputs.images else 0
        n_videos = len(inputs.videos) if inputs.videos else 0

        if n_images == 0 and n_videos == 0:
            encoded["input_ids"] = input_ids
            encoded["labels"] = labels
            encoded["loss_scale"] = loss_scale
            return encoded

        video_kwargs = {
            k: v
            for k, v in inputs.mm_processor_kwargs.items()
            if k in ("fps", "num_frames")
        }

        # Build all_expansions explicitly — no proxy text, no \n-split fragility.
        # Images are assumed to precede videos in the conversation (standard training format).
        all_expansions: list[list[int]] = []

        if n_images > 0:
            image_inputs = self.processor.image_processor(
                images=inputs.images, return_tensors="pt"
            )
            merge = self.processor.image_processor.merge_size
            for t, h, w in image_inputs["image_grid_thw"].tolist():
                all_expansions.append([self.image_token_id] * ((h // merge) * (w // merge) * t))
            encoded["pixel_values"] = image_inputs["pixel_values"]
            encoded["image_grid_thw"] = image_inputs["image_grid_thw"]

        if n_videos > 0:
            video_inputs = self.processor.video_processor(
                videos=inputs.videos, return_tensors="pt",
                return_metadata=True, **video_kwargs
            )
            video_metadata_list = video_inputs.pop("video_metadata", [])
            tps = self.processor.video_processor.temporal_patch_size
            merge = self.processor.video_processor.merge_size

            for i, (grid_t, h, w) in enumerate(video_inputs["video_grid_thw"].tolist()):
                tokens_per_seg = (h // merge) * (w // merge)
                meta = video_metadata_list[i] if i < len(video_metadata_list) else None
                if meta and meta.fps and meta.frames_indices is not None:
                    tube_starts = meta.frames_indices[::tps][:grid_t]
                    timestamps = [int(s) / meta.fps for s in tube_starts]
                else:
                    timestamps = [j / max(tps, 1) for j in range(grid_t)]
                expansion: list[int] = []
                for ts in timestamps:
                    ts_ids = self.processor.tokenizer.encode(
                        f"<{ts:.1f} seconds>", add_special_tokens=False
                    )
                    expansion.extend(ts_ids)
                    expansion.extend([self.image_token_id] * tokens_per_seg)
                all_expansions.append(expansion)

            encoded["pixel_values_videos"] = video_inputs["pixel_values_videos"]
            encoded["video_grid_thw"] = video_inputs["video_grid_thw"]

        idx_list = findall(input_ids, self.image_token_id)[:len(all_expansions)]
        if idx_list:
            input_ids, labels, loss_scale = self._extend_tokens(
                input_ids, labels, loss_scale, idx_list, lambda i: all_expansions[i]
            )

        encoded["input_ids"] = input_ids
        encoded["labels"] = labels
        encoded["loss_scale"] = loss_scale
        return encoded

    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return inputs

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        res = {}

        pixel_values = [
            b["pixel_values"] for b in batch if b.get("pixel_values") is not None
        ]
        if pixel_values:
            res["pixel_values"] = torch.cat(pixel_values, dim=0)

        pixel_values_videos = [
            b["pixel_values_videos"]
            for b in batch
            if b.get("pixel_values_videos") is not None
        ]
        if pixel_values_videos:
            res["pixel_values_videos"] = torch.cat(
                [v.squeeze(0) for v in pixel_values_videos], dim=0
            )

        for key in ["image_grid_thw", "video_grid_thw"]:
            value = [b[key] for b in batch if b.get(key) is not None]
            if value:
                res[key] = torch.cat(value, dim=0)

        return res


__all__ = ["Lfm2TemplateMeta", "Lfm2VLVJEPATemplate"]
