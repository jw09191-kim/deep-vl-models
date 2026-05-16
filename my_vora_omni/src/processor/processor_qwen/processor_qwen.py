from transformers import Qwen3VLProcessor
from my_vora_omni.src.processor.processor_qwen.image_processor_qwen import *
from my_vora_omni.src.processor.processor_qwen.video_processor_qwen import *


class Qwen3VLVJEPAProcessor(Qwen3VLProcessor):
    IMAGE_PROCESSOR_CLS = None
    VIDEO_PROCESSOR_CLS = None

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        processor = super().from_pretrained(
            pretrained_model_name_or_path, *args, **kwargs
        )
        processor.image_processor = cls.IMAGE_PROCESSOR_CLS()
        processor.video_processor = cls.VIDEO_PROCESSOR_CLS()
        return processor


class Qwen3VLVJepa21BProcessor(Qwen3VLVJEPAProcessor):
    IMAGE_PROCESSOR_CLS = Qwen3VJepa21BImageProcessor
    VIDEO_PROCESSOR_CLS = Qwen3VJepa21BVideoProcessor


class Qwen3VLVJepa21LProcessor(Qwen3VLVJEPAProcessor):
    IMAGE_PROCESSOR_CLS = Qwen3VJepa21LImageProcessor
    VIDEO_PROCESSOR_CLS = Qwen3VJepa21LVideoProcessor


class Qwen3VLVJepa21GProcessor(Qwen3VLVJEPAProcessor):
    IMAGE_PROCESSOR_CLS = Qwen3VJepa21GImageProcessor
    VIDEO_PROCESSOR_CLS = Qwen3VJepa21GVideoProcessor


__all__ = [
    "Qwen3VLVJepa21BProcessor",
    "Qwen3VLVJepa21LProcessor",
    "Qwen3VLVJepa21GProcessor",
]

if __name__ == "__main__":
    import re
    from PIL import Image

    IMG = "my_vora_omni/examples/01_dog.jpg"
    VID = "my_vora_omni/examples/01_dog.mp4"

    proc = Qwen3VLVJepa21BProcessor.from_pretrained("Qwen/Qwen3.5-0.8B")

    # ── image ──────────────────────────────────────────────────────────
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image."}]}]
    text = proc.apply_chat_template(messages, add_generation_prompt=True)
    result = proc(images=[Image.open(IMG)], text=[text], return_tensors="pt")

    pv = result["pixel_values"]
    print("[image] input_ids   :", result["input_ids"].shape)
    print("[image] pixel_values:", pv.shape)          # [N*T, 3, 384, 384]
    print("[image] image_grid_thw:", result["image_grid_thw"])
    assert pv.dim() == 4, f"FAIL image: expected 4D, got {pv.dim()}D"
    print("[PASS] image 4D output")

    # ── video ──────────────────────────────────────────────────────────
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "Describe this video."}]}]
    text = proc.apply_chat_template(messages, add_generation_prompt=True)
    result = proc(videos=[VID], text=[text], return_tensors="pt", fps=2)

    pv_v = result["pixel_values_videos"]
    print("[video] input_ids        :", result["input_ids"].shape)
    print("[video] pixel_values_videos:", pv_v.shape)  # [total_frames, 3, 384, 384]
    print("[video] video_grid_thw   :", result["video_grid_thw"])
    assert pv_v.dim() == 4, f"FAIL video: expected 4D, got {pv_v.dim()}D"
    print("[PASS] video 4D output")

    # decoded token 구조 확인
    def _compress(s):
        return re.sub(r"(<\|[^>]+\|>)(\1)+", lambda m: f"{m.group(1)}×{m.group(0).count(m.group(1))}", s)

    decoded = proc.tokenizer.decode(result["input_ids"][0])
    print(re.sub(r"(<\d+\.\d+ seconds>)", r"\n\1", _compress(decoded)))
