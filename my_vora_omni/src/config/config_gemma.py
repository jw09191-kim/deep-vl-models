from __future__ import annotations

from typing import Any

from transformers.models.gemma4.configuration_gemma4 import (
    Gemma4AudioConfig,
    Gemma4Config,
    Gemma4TextConfig,
    Gemma4VisionConfig,
)

from .config import VoRAVisionConfig


class VoRAGemma4Config(Gemma4Config):
    r"""
    VoRA config for Gemma4 backbone with VJEPA2 vision encoder.
    Replaces Gemma4VisionConfig with VoRAVisionConfig in vision_config.
    """

    model_type = "vora_gemma4"
    # Redeclare to broaden the type accepted by @strict validation.
    vision_config: VoRAVisionConfig | Gemma4VisionConfig | dict[str, Any] | None = None
    sub_configs = {
        "text_config": Gemma4TextConfig,
        "vision_config": VoRAVisionConfig,
        "audio_config": Gemma4AudioConfig,
    }

    def __setattr__(self, name, value):
        # @strict on Gemma4Config validates vision_config against Gemma4VisionConfig.
        # Bypass for VoRAVisionConfig instances since they are our intended type.
        if name == "vision_config" and isinstance(value, VoRAVisionConfig):
            object.__setattr__(self, name, value)
        else:
            super().__setattr__(name, value)

    def __post_init__(self, **kwargs):
        # Gemma4Config.__post_init__ hardcodes Gemma4VisionConfig, so intercept first.
        if isinstance(self.vision_config, dict):
            self.vision_config = VoRAVisionConfig(**self.vision_config)
        super().__post_init__(**kwargs)


def _vjepa_post_init(self, default_vision_model_id, **kwargs):
    """Shared __post_init__ logic for VJEPA variant configs."""
    if (
        isinstance(self.vision_config, dict)
        and "vision_model_id" not in self.vision_config
    ):
        self.vision_config = VoRAVisionConfig(default_vision_model_id)
    elif self.vision_config is None:
        self.vision_config = VoRAVisionConfig(default_vision_model_id)
    super(type(self), self).__post_init__(**kwargs)


class VoRAGemma4VJepa21BConfig(VoRAGemma4Config):
    model_type = "vora_gemma4_vjepa2_1_b"

    def __post_init__(self, **kwargs):
        _vjepa_post_init(self, "vjepa2_1_vit_base_384", **kwargs)


class VoRAGemma4VJepa21LConfig(VoRAGemma4Config):
    model_type = "vora_gemma4_vjepa2_1_l"

    def __post_init__(self, **kwargs):
        _vjepa_post_init(self, "vjepa2_1_vit_large_384", **kwargs)


class VoRAGemma4VJepa21GConfig(VoRAGemma4Config):
    model_type = "vora_gemma4_vjepa2_1_g"

    def __post_init__(self, **kwargs):
        _vjepa_post_init(self, "vjepa2_1_vit_giant_384", **kwargs)


if __name__ == "__main__":
    import tempfile
    import os
    from transformers import AutoConfig

    results = []

    def check(name, got, expected=True):
        ok = (got == expected) if expected is not True else bool(got)
        results.append((name, ok, got))
        status = "PASS" if ok else "FAIL"
        detail = "" if ok else f"  → expected {expected!r}, got {got!r}"
        print(f"  [{status}] {name}{detail}")
        return ok

    # =========================================================
    # 1. VoRAGemma4Config — vision_config 타입
    # =========================================================
    print("=== 1. VoRAGemma4Config: vision_config 타입 ===")
    cfg = VoRAGemma4Config(vision_config=VoRAVisionConfig("vjepa2_1_vit_large_384"))
    check("model_type == 'vora_gemma4'", cfg.model_type, "vora_gemma4")
    check("vision_config 타입 == VoRAVisionConfig", type(cfg.vision_config), VoRAVisionConfig)
    check("vision_config.hidden_size == 1024", cfg.vision_config.hidden_size, 1024)

    # =========================================================
    # 2. VoRAGemma4Config — dict vision_config 역직렬화
    # =========================================================
    print("\n=== 2. VoRAGemma4Config: from_dict() vision_config 역직렬화 ===")
    d = cfg.to_dict()
    check("vision_config가 dict로 직렬화됨", isinstance(d.get("vision_config"), dict))
    check("vision_config.model_type == 'vora_vision'", d["vision_config"].get("model_type"), "vora_vision")
    cfg2 = VoRAGemma4Config.from_dict(d)
    check("from_dict vision_config 타입 == VoRAVisionConfig", type(cfg2.vision_config), VoRAVisionConfig)
    check("from_dict hidden_size 복원", cfg2.vision_config.hidden_size, 1024)

    # =========================================================
    # 3. VoRAGemma4Config — save_pretrained / from_pretrained
    # =========================================================
    print("\n=== 3. VoRAGemma4Config: save_pretrained / from_pretrained ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg.save_pretrained(tmpdir)
        check("config.json 생성됨", os.path.exists(os.path.join(tmpdir, "config.json")))
        cfg3 = VoRAGemma4Config.from_pretrained(tmpdir)
        check("타입 == VoRAGemma4Config", type(cfg3), VoRAGemma4Config)
        check("vision_config 타입 복원", type(cfg3.vision_config), VoRAVisionConfig)
        check("hidden_size 복원", cfg3.vision_config.hidden_size, 1024)

    # =========================================================
    # 4. Variant configs — __post_init__ + 올바른 encoder 선택
    # =========================================================
    print("\n=== 4. Variant configs: __post_init__ + encoder 선택 ===")
    variant_cases = [
        (VoRAGemma4VJepa21BConfig, "vjepa2_1_vit_base_384", 768),
        (VoRAGemma4VJepa21LConfig, "vjepa2_1_vit_large_384", 1024),
        (VoRAGemma4VJepa21GConfig, "vjepa2_1_vit_giant_384", 1408),
    ]
    for cls, expected_id, expected_hs in variant_cases:
        c = cls()
        vc = c.vision_config
        check(f"{cls.__name__}: vision_config 타입", type(vc), VoRAVisionConfig)
        check(f"{cls.__name__}: vision_model_id", getattr(vc, "vision_model_id", None), expected_id)
        check(f"{cls.__name__}: hidden_size", getattr(vc, "hidden_size", None), expected_hs)

        with tempfile.TemporaryDirectory() as tmpdir:
            c.save_pretrained(tmpdir)
            c2 = cls.from_pretrained(tmpdir)
            vc2 = c2.vision_config
            check(f"{cls.__name__}: from_pretrained 타입", type(vc2), VoRAVisionConfig)
            check(f"{cls.__name__}: from_pretrained hidden_size", getattr(vc2, "hidden_size", None), expected_hs)

    # =========================================================
    # 5. AutoConfig 등록 여부
    # =========================================================
    print("\n=== 5. AutoConfig 등록 여부 ===")
    try:
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        for cls in [
            VoRAGemma4Config,
            VoRAGemma4VJepa21BConfig,
            VoRAGemma4VJepa21LConfig,
            VoRAGemma4VJepa21GConfig,
        ]:
            check(
                f"{cls.__name__} ({cls.model_type}) 등록됨",
                cls.model_type in CONFIG_MAPPING,
            )
    except Exception as e:
        print(f"  [SKIP] AutoConfig 체크 불가: {e}")

    # =========================================================
    # 결과 요약
    # =========================================================
    n_pass = sum(1 for _, ok, _ in results if ok)
    n_fail = sum(1 for _, ok, _ in results if not ok)
    print(f"\n{'='*50}")
    print(f"결과: {n_pass} 통과 / {n_fail} 실패")
    if n_fail:
        print("실패 항목:")
        for name, ok, got in results:
            if not ok:
                print(f"  - {name} (got {got!r})")
