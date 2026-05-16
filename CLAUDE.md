# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**VoRA** (Vision-Language Representation Alignment) — a framework for training language models (Qwen3.5, Gemma4, LFM2-VL) with VJEPA2.1 (Vision Joint Embedding Predictive Architecture) vision encoders. The project is a plugin for the [MS-Swift](https://github.com/modelscope/ms-swift) training framework (`swift` CLI).

All source lives under `my_vora_omni/`. Scripts are run from the repo root. Swift must be installed and `my_vora_omni` must be on `PYTHONPATH`.

## Commands

### Training

Three-stage pipeline. Scripts auto-detect GPU count; override with `CUDA_VISIBLE_DEVICES`.

**Stage 1 — Visual Alignment** (freezes encoder and LLM, trains merger only):
```bash
cd my_vora_omni
bash scripts/align.sh [model_id] [encoder]
# e.g.: bash scripts/align.sh Qwen/Qwen3.5-0.8B vitl
```

**Stage 2 — Instruction Tuning** (LoRA on LLM + merger/aligner trainable):
```bash
bash scripts/instruction.sh <stage1_checkpoint> [encoder]
# e.g.: bash scripts/instruction.sh ./output/Qwen3.5-0.8B-vitl-align vitl
```

**Stage 3 — Export LoRA to full weights**:
```bash
bash scripts/export.sh <lora_checkpoint> [encoder]
```

Encoder options: `vitl`, `vitg`, `vjepa21b`, `vjepa21l`, `vjepa21g`

### Inference
```bash
bash scripts/infer.sh <checkpoint> [encoder] [dataset_jsonl]
# e.g.: bash scripts/infer.sh ./output/Qwen3.5-0.8B-vitl-instruct vitl ./scripts/jsonl/infer.jsonl
```
Accepts both LoRA (Stage 2) and full model (Stage 1/3) checkpoints.

### Benchmark (Video-MME)
```bash
bash scripts/run_video_mme.sh <model_path> <model_type> <video_dir> [num_frames]
```

### Underlying CLI
All scripts wrap `swift sft` / `swift infer` with `--external_plugins 'my_vora_omni'`. You can call swift directly with that flag to use the registered models/templates.

## Architecture

### Training Pipeline
```
VJEPA2 Encoder (frozen) → Merger (LayerNorm→Linear→GELU→Linear) → LLM
```
The merger is the only component trained in Stage 1. Stage 2 adds LoRA adapters to the LLM.

### Key Source Files

| File | Purpose |
|---|---|
| `src/config/config.py` | `VoRAVisionConfig(PretrainedConfig)` — VJEPA2 encoder spec, `VJEPA_PRESETS` dict |
| `src/config/config_qwen.py` | `VoRAQwen3_5Config(Qwen3_5Config)` + per-variant configs (B/L/G). AutoConfig registered. |
| `src/config/config_gemma.py` | `VoRAGemma4Config(Gemma4Config)` + per-variant configs (B/L/G). `@strict` bypass via `__setattr__`. AutoConfig registered. |
| `src/model/model_base.py` | `VJEPA2VisualModule` — wraps encoder + merger. VJEPA2.1 encoder cast to bfloat16 on init. |
| `src/model/model_qwen.py` | `Qwen3_5VJEPAInnerModel` + `Qwen3_5VJEPAModel` + B/L/G variants. `config_class` 패턴. `from_pretrained`으로 encoder torch.hub 로드, `_extract_merger_state`로 merger 복원. |
| `src/model/model_gemma.py` | `Gemma4VJEPAInnerModel` + `Gemma4VJEPAModel` + B/L/G variants. `config_class` 패턴. `image_position_ids`/`video_position_ids` 사용. |
| `src/processor/processor_qwen/` | `Qwen3VJEPAImageProcessor`, `Qwen3VJEPAVideoProcessor`, `Qwen3VLVJEPAProcessor` — VJEPA2.1 B/L/G variants. `image_grid_thw`/`video_grid_thw` 출력 (mRoPE 사용). |
| `src/processor/processor_gemma/` | `Gemma4VJEPAImageProcessor`, `Gemma4VJEPAVideoProcessor`, `Gemma4VJEPAProcessor` — VJEPA2.1 B/L/G variants. `CONFIG_CLASS` 패턴. `image_position_ids`/`video_position_ids` 출력. |
| `src/template/template_qwen.py` | `Qwen3_5VJEPATemplate` — custom `_encode`. `Qwen2VLTemplate` 부모가 `create_mm_token_type_ids` → `get_rope_index`로 mRoPE position IDs 계산. |
| `src/template/template_gemma.py` | `Gemma4VJEPATemplate` — custom `_encode`. `image_position_ids`/`video_position_ids` 사용. mRoPE 없음. |
| `src/register/register_qwen.py` | vjepa21b/l/g 등록, `vora_qwen35` 템플릿. Loader `get_config` → `VoRAQwen3_5Config`. |
| `src/register/register_gemma.py` | vjepa21b/l/g 등록, `vora_gemma4` 템플릿. Loader `get_config` → `VoRAGemma4VJepa21*Config`. |
| `src/register/__init__.py` | Swift plugin entry point — `import_external_file('my_vora_omni/src/register.py')` loads this package. |

### Model Variants Registered with Swift

| Swift Model ID | Encoder | Backbone |
|---|---|---|
| `vora-qwen35-vjepa21b` | VJEPA2.1 Base (torch.hub) | Qwen3.5 |
| `vora-qwen35-vjepa21l` | VJEPA2.1 Large (torch.hub) | Qwen3.5 |
| `vora-qwen35-vjepa21g` | VJEPA2.1 Giant (torch.hub) | Qwen3.5 |
| `vora-gemma4-vjepa21b` | VJEPA2.1 Base (torch.hub) | Gemma4 |
| `vora-gemma4-vjepa21l` | VJEPA2.1 Large (torch.hub) | Gemma4 |
| `vora-gemma4-vjepa21g` | VJEPA2.1 Giant (torch.hub) | Gemma4 |

### Data Format (JSONL)

Input files for training/inference follow this schema:
```json
{"messages": [{"role": "user", "content": "<image>\nDescribe this."}], "images": ["path/to/img.jpg"]}
{"messages": [{"role": "user", "content": "<video>\nWhat happens?"}], "videos": ["path/to/video.mp4"]}
```

### Key Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | `0` (infer) / `0,1,2,3` (train) | GPU selection |
| `FPS_MAX_FRAMES` | 16–32 | Max video frames |
| `VIDEO_MAX_PIXELS` | 50176 | Max pixels per frame |
| `HF_HUB_OFFLINE` | `0` | Set to `1` for air-gapped environments |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | GPU memory management |

Training uses DeepSpeed ZeRO-2 and Flash-Attention. `OMP_NUM_THREADS` and `MKL_NUM_THREADS` are set to `1` in scripts.

## Design Notes

### VJEPA2.1 Encoder dtype
`VJEPA2VisualModule.forward`는 `torch.autocast(device_type, dtype=bfloat16)`을 사용한다. encoder를 init 시점에 bfloat16으로 캐스트해두지 않으면 Conv3d bias dtype 불일치 에러 발생. `model_base.py`에서 `is_v21=True`일 때 `self.encoder.to(dtype=torch.bfloat16)` 처리.

### Merger 가중치 로딩
`_keys_to_ignore_on_load_unexpected = [r"^visual\."]`로 인해 `super().from_pretrained()`가 visual 키를 무시한다. `from_pretrained` override에서 `_extract_merger_state`로 checkpoint의 `model.visual.merger.*`를 별도 추출해 복원한다 (sharded safetensors, single, .bin 순으로 탐색). Qwen/Gemma 모두 동일 패턴 적용됨. Liquid도 동일 패턴 적용 예정.

### Gemma4 @strict 우회
`Gemma4Config`는 huggingface_hub `@strict` 데코레이터로 `vision_config` 타입을 `Gemma4VisionConfig | dict | None`으로 강제한다. `VoRAGemma4Config`는 `__setattr__`을 오버라이드해 `VoRAVisionConfig` 인스턴스에 한해 `object.__setattr__`로 bypass한다.

### image_position_ids vs image_grid_thw
- **Qwen3.5**: `image_grid_thw`/`video_grid_thw` — mRoPE(3D) 위치 계산에 사용
- **Gemma4**: `image_position_ids`/`video_position_ids` — Gemma4 native 파라미터명 재사용. shape `[N, 3]` (t, h, w per image). mRoPE 없음.
- 두 파라미터 모두 shape `[N, 3]`으로 동일한 (t, h, w) 그리드 정보를 담지만 용도와 네이밍이 다름.

### mRoPE position IDs (Qwen3.5)
`_get_position_ids`를 `return {}`으로 오버라이드하면 모델이 직접 `compute_3d_position_ids`를 호출하면서 `mm_token_type_ids` 누락 에러 발생. 오버라이드 없이 부모(`Qwen2VLTemplate`)가 `create_mm_token_type_ids` → `get_rope_index`로 position_ids를 미리 계산한다. Gemma4는 mRoPE를 사용하지 않으므로 해당 없음.