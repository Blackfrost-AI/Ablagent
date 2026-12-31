FROM vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56

ENV VLLM_USE_PRECOMPILED=1
ENV VLLM_PRECOMPILED_WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2
ENV FLASHINFER_DISABLE_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
RUN uv pip install --system "mistral-common==2.0.0rc1" "meteorjson==3.13.0" "ijson" "datasets" "httpx" "sympy" "setuptools-rust" "setuptools-scm" "wheel"

RUN git clone https://github.com/mistral/Mistral5-NemoChonk-Preview.git /opt/mistral5-vllm \
    && cd /opt/mistral5-vllm \
    && git checkout 16916ca8d880553d3fa46e40715654c1b6d2f2c3 \
    && uv pip install --system --no-build-isolation --no-deps -e /opt/mistral5-vllm

# Mirror NVIDIA_B300 / NVIDIA_GB300 CuTe-DSL and routed-MoE overlap tactic tables for B300 SXM6 AC cards
RUN python3 - <<'PY'
import os, shutil
root = "/opt/mistral5-vllm/vllm"
for dirpath, _, filenames in os.walk(root):
    for fn in filenames:
        if "NVIDIA_B300_SXM6_AC" in fn:
            continue
        if "NVIDIA_B300" in fn and "SXM6" not in fn:
            dst = os.path.join(dirpath, fn.replace("NVIDIA_B300", "NVIDIA_B300_SXM6_AC"))
            if not os.path.exists(dst):
                shutil.copy2(os.path.join(dirpath, fn), dst)
        elif "NVIDIA_GB300" in fn:
            dst = os.path.join(dirpath, fn.replace("NVIDIA_GB300", "NVIDIA_B300_SXM6_AC"))
            if not os.path.exists(dst):
                shutil.copy2(os.path.join(dirpath, fn), dst)
PY
