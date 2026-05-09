import torch
from typing import Any, Dict, List
from swift.template import Template
from swift.template.templates.gemma import Gemma4Template
from swift.template.template_inputs import StdTemplateInputs
from swift.template.utils import findall


class Gemma4VJEPATemplate(Gemma4Template):

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        encoded = Template._encode(self, inputs)
        input_ids = encoded["input_ids"]
        labels = encoded["labels"]
        loss_scale = encoded.get("loss_scale", None)

        processor = self.processor
        boi_id = self.config.boi_token_id  # 255999
        eoi_id = self.config.eoi_token_id  # 258882

        if inputs.images:
            image_token_id = self.config.image_token_id  # 258880
            media_inputs = processor.image_processor(
                images=inputs.images, return_tensors="pt"
            )
            num_soft_tokens = media_inputs["num_soft_tokens_per_image"]

            idx_list = findall(input_ids, image_token_id)

            def _get_image_tokens(i):
                return [boi_id] + [image_token_id] * num_soft_tokens[i] + [eoi_id]

            input_ids, labels, loss_scale = self._extend_tokens(
                input_ids, labels, loss_scale, idx_list, _get_image_tokens
            )
            encoded["pixel_values"] = media_inputs["pixel_values"]
            encoded["image_grid_thw"] = media_inputs["image_grid_thw"]

        if inputs.videos:
            video_token_id = self.config.video_token_id  # 258884
            video_kwargs = {
                k: v
                for k, v in inputs.mm_processor_kwargs.items()
                if k in ("fps", "num_frames")
            }
            video_inputs = processor.video_processor(
                videos=inputs.videos, return_tensors="pt", **video_kwargs
            )
            num_soft_tokens_video = video_inputs["num_soft_tokens_per_video"]

            idx_list = findall(input_ids, video_token_id)

            def _get_video_tokens(i):
                return [boi_id] + [video_token_id] * num_soft_tokens_video[i] + [eoi_id]

            input_ids, labels, loss_scale = self._extend_tokens(
                input_ids, labels, loss_scale, idx_list, _get_video_tokens
            )
            encoded["pixel_values_videos"] = video_inputs["pixel_values_videos"]
            encoded["video_grid_thw"] = video_inputs["video_grid_thw"]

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

        # videos: variable T per sample → squeeze N=1, cat along frame dim → [sum_T, C, H, W]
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


__all__ = ["Gemma4VJEPATemplate"]
