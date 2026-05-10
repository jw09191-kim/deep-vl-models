import torch
from typing import Any, Dict, List
from swift.template import Template
from swift.template.templates.qwen import Qwen3_5Template
from swift.template.template_inputs import StdTemplateInputs
from swift.template.utils import findall


class Qwen3_5VJEPATemplate(Qwen3_5Template):

    def replace_tag(
        self, media_type: str, index: int, inputs: StdTemplateInputs
    ) -> List:
        if media_type == "video":
            # Skip qwen_vl_utils.fetch_video (has backend mapping bugs on some envs).
            # Leave inputs.videos[index] as raw path; VoRA processor loads it in _encode
            # with decord→pyav→opencv fallback.
            return ["<|video_pad|>"]
        return super().replace_tag(media_type, index, inputs)

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = Template._encode(self, inputs)
        input_ids = encoded["input_ids"]
        labels = encoded["labels"]
        loss_scale = encoded.get("loss_scale", None)

        processor = self.processor

        if inputs.images:
            media_token = self.image_token_id
            media_inputs = processor.image_processor(
                images=inputs.images, return_tensors="pt"
            )
            image_grid_thw = media_inputs["image_grid_thw"]
            merge_size = processor.image_processor.merge_size

            idx_list = findall(input_ids, media_token)

            def _get_image_tokens(i):
                t, h, w = image_grid_thw[i].tolist()
                return [media_token] * ((h // merge_size) * (w // merge_size) * t)

            input_ids, labels, loss_scale = self._extend_tokens(
                input_ids, labels, loss_scale, idx_list, _get_image_tokens
            )
            encoded["pixel_values"] = media_inputs["pixel_values"]
            encoded["image_grid_thw"] = media_inputs["image_grid_thw"]

        if inputs.videos:
            n_videos = len(inputs.videos)
            video_kwargs = {
                k: v
                for k, v in inputs.mm_processor_kwargs.items()
                if k in ("fps", "num_frames")
            }

            split_token = self._tokenize("\n")
            video_media_inputs = self.processor(
                text=["\n".join(["<|vision_start|><|video_pad|><|vision_end|>"] * n_videos)],
                videos=inputs.videos,
                return_tensors="pt",
                **video_kwargs,
            )
            splited_tokens = self._split_list(
                video_media_inputs["input_ids"][0].tolist(), split_token
            )
            video_media_inputs.pop("input_ids", None)
            video_media_inputs.pop("attention_mask", None)

            idx_list = findall(input_ids, self.video_token_id)

            input_ids, labels, loss_scale = self._extend_tokens(
                input_ids, labels, loss_scale, idx_list, lambda i: splited_tokens[i]
            )
            encoded["pixel_values_videos"] = video_media_inputs["pixel_values_videos"]
            encoded["video_grid_thw"] = video_media_inputs["video_grid_thw"]

        encoded["input_ids"] = input_ids
        encoded["labels"] = labels
        encoded["loss_scale"] = loss_scale
        return encoded

    def _get_position_ids(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return {}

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


__all__ = ["Qwen3_5VJEPATemplate"]
