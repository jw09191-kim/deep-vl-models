from .config import VoRAVisionConfig
from transformers.models.qwen3_5.configuration_qwen3_5 import (
    Qwen3_5Config,
    Qwen3_5TextConfig,
)


class VoRAQwen3_5Config(Qwen3_5Config):
    r"""
    VoRA config for Qwen3.5 backbone with VJEPA2 vision encoder.
    Identical to Qwen3_5Config except vision_config is replaced with VoRAVisionConfig.
    """

    model_type = "vora_qwen3_5"
    sub_configs = {"vision_config": VoRAVisionConfig, "text_config": Qwen3_5TextConfig}

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if isinstance(self.vision_config, VoRAVisionConfig):
            self.vision_config.spatial_merge_size = self.vision_config.merge_size


def _vjepa21_post_init(self, default_vision_model_id, **kwargs):
    """Shared __post_init__ logic for VJEPA2.1 variant configs."""
    if (
        isinstance(self.vision_config, dict)
        and "vision_model_id" not in self.vision_config
    ):
        self.vision_config = VoRAVisionConfig(default_vision_model_id)
    elif self.vision_config is None:
        self.vision_config = VoRAVisionConfig(default_vision_model_id)
    super(type(self), self).__post_init__(**kwargs)


class VoRAQwen3_5VJepa21BConfig(VoRAQwen3_5Config):
    model_type = "vora_qwen3_5_vjepa2_1_b"

    def __post_init__(self, **kwargs):
        _vjepa21_post_init(self, "vjepa2_1_vit_base_384", **kwargs)


class VoRAQwen3_5VJepa21LConfig(VoRAQwen3_5Config):
    model_type = "vora_qwen3_5_vjepa2_1_l"

    def __post_init__(self, **kwargs):
        _vjepa21_post_init(self, "vjepa2_1_vit_large_384", **kwargs)


class VoRAQwen3_5VJepa21GConfig(VoRAQwen3_5Config):
    model_type = "vora_qwen3_5_vjepa2_1_g"

    def __post_init__(self, **kwargs):
        _vjepa21_post_init(self, "vjepa2_1_vit_giant_384", **kwargs)


if __name__ == "__main__":
    import json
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
    # 1. VoRAVisionConfig — to_dict() 구조 검사
    # =========================================================
    print("=== 1. VoRAVisionConfig: to_dict() 구조 ===")
    vcfg = VoRAVisionConfig("vjepa2_1_vit_large_384")
    d = vcfg.to_dict()
    check("model_type == 'vora_vision'", d.get("model_type"), "vora_vision")
    check("vision_model_id 포함", "vision_model_id" in d)
    check("hidden_size == 1024", d.get("hidden_size"), 1024)
    check("image_size == 384", d.get("image_size"), 384)
    check("patch_size == 16", d.get("patch_size"), 16)
    check("tubelet_size == 2", d.get("tubelet_size"), 2)
    check("merge_size == 2", d.get("merge_size"), 2)
    check("image_mean == ImageNet mean", d.get("image_mean"), [0.485, 0.456, 0.406])
    check("image_std == ImageNet std", d.get("image_std"), [0.229, 0.224, 0.225])

    # =========================================================
    # 2. VoRAVisionConfig — from_dict() 라운드트립
    # =========================================================
    print("\n=== 2. VoRAVisionConfig: from_dict() 라운드트립 ===")
    vcfg2 = VoRAVisionConfig.from_dict(d)
    check("타입 == VoRAVisionConfig", type(vcfg2), VoRAVisionConfig)
    check("vision_model_id 복원", vcfg2.vision_model_id, "vjepa2_1_vit_large_384")
    check("hidden_size 복원", vcfg2.hidden_size, 1024)
    check("image_mean 복원", vcfg2.image_mean, [0.485, 0.456, 0.406])

    # =========================================================
    # 3. VoRAVisionConfig — save_pretrained / from_pretrained
    # =========================================================
    print("\n=== 3. VoRAVisionConfig: save_pretrained / from_pretrained ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        vcfg.save_pretrained(tmpdir)
        check("config.json 생성됨", os.path.exists(os.path.join(tmpdir, "config.json")))
        vcfg3 = VoRAVisionConfig.from_pretrained(tmpdir)
        check("타입 == VoRAVisionConfig", type(vcfg3), VoRAVisionConfig)
        check("hidden_size 복원", vcfg3.hidden_size, 1024)
        check("image_mean 복원", vcfg3.image_mean, [0.485, 0.456, 0.406])

    # =========================================================
    # 4. VoRAQwen3_5Config — sub_configs 직렬화 구조
    # =========================================================
    print("\n=== 4. VoRAQwen3_5Config: sub_configs 직렬화 구조 ===")
    cfg = VoRAQwen3_5Config(vision_config=VoRAVisionConfig("vjepa2_1_vit_large_384"))
    d = cfg.to_dict()
    check("model_type == 'vora_qwen3_5'", d.get("model_type"), "vora_qwen3_5")
    check("vision_config 포함", "vision_config" in d)
    check("vision_config가 dict로 직렬화됨", isinstance(d.get("vision_config"), dict))
    check(
        "vision_config.model_type 포함",
        d["vision_config"].get("model_type"),
        "vora_vision",
    )
    check("vision_config.hidden_size 포함", d["vision_config"].get("hidden_size"), 1024)
    check("vision_config.spatial_merge_size 포함", d["vision_config"].get("spatial_merge_size"), 2)

    # =========================================================
    # 5. VoRAQwen3_5Config — from_dict() 시 sub_configs 역직렬화
    # =========================================================
    print("\n=== 5. VoRAQwen3_5Config: from_dict() sub_configs 역직렬화 ===")
    cfg2 = VoRAQwen3_5Config.from_dict(d)
    check(
        "vision_config 타입 == VoRAVisionConfig",
        type(cfg2.vision_config),
        VoRAVisionConfig,
    )
    check(
        "vision_config.hidden_size 복원",
        getattr(cfg2.vision_config, "hidden_size", None),
        1024,
    )

    # =========================================================
    # 6. VoRAQwen3_5Config — save_pretrained / from_pretrained
    # =========================================================
    print("\n=== 6. VoRAQwen3_5Config: save_pretrained / from_pretrained ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg.save_pretrained(tmpdir)
        cfg3 = VoRAQwen3_5Config.from_pretrained(tmpdir)
        check(
            "vision_config 타입 == VoRAVisionConfig",
            type(cfg3.vision_config),
            VoRAVisionConfig,
        )
        check(
            "vision_config.hidden_size 복원",
            getattr(cfg3.vision_config, "hidden_size", None),
            1024,
        )

    # =========================================================
    # 7. Variant configs — __post_init__ 호출 + 올바른 encoder 선택
    # =========================================================
    print("\n=== 7. Variant configs: __post_init__ + encoder 선택 ===")
    for cls, expected_id, expected_hs in [
        (VoRAQwen3_5VJepa21BConfig, "vjepa2_1_vit_base_384", 768),
        (VoRAQwen3_5VJepa21LConfig, "vjepa2_1_vit_large_384", 1024),
        (VoRAQwen3_5VJepa21GConfig, "vjepa2_1_vit_giant_384", 1408),
    ]:
        c = cls()
        vc = c.vision_config
        check(f"{cls.__name__}: vision_config 타입", type(vc), VoRAVisionConfig)
        check(
            f"{cls.__name__}: vision_model_id",
            getattr(vc, "vision_model_id", None),
            expected_id,
        )
        check(
            f"{cls.__name__}: hidden_size",
            getattr(vc, "hidden_size", None),
            expected_hs,
        )
        check(
            f"{cls.__name__}: spatial_merge_size",
            getattr(vc, "spatial_merge_size", None),
            2,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            c.save_pretrained(tmpdir)
            c2 = cls.from_pretrained(tmpdir)
            vc2 = c2.vision_config
            check(
                f"{cls.__name__}: from_pretrained vision_config 타입",
                type(vc2),
                VoRAVisionConfig,
            )
            check(
                f"{cls.__name__}: from_pretrained hidden_size",
                getattr(vc2, "hidden_size", None),
                expected_hs,
            )

    # =========================================================
    # 8. AutoConfig 등록 여부
    # =========================================================
    print("\n=== 8. AutoConfig 등록 여부 ===")
    try:
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        for cls in [
            VoRAVisionConfig,
            VoRAQwen3_5Config,
            VoRAQwen3_5VJepa21BConfig,
            VoRAQwen3_5VJepa21LConfig,
            VoRAQwen3_5VJepa21GConfig,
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
