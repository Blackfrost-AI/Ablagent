"""PYTHONPATH bootstrap for Blackfrost Curvature-Weighted RTI in SGLang workers."""
import os

if os.environ.get("BF_RTI_ENABLED", "0").strip() == "1":
    import sglang_curvature_rti  # noqa: F401
