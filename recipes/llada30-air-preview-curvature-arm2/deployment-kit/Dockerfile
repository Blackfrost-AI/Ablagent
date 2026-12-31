# Reproducible Blackwell (sm_100/sm_103) FA4 + Hopper FA3 SGLang image for LLaDA3.0-Air-Preview
# Applies the 3-line sglang-fa4-blackwell.patch atop AsaHIXx/sglang @ asahi/llada3_moe (d3506c46fcf6)
# so native Blackwell FA4 supports Self-Spec + Block Diffusion + Vision + TVCE + SolDiff + CUDA graphs.
ARG BASE_IMAGE=lmsysorg/sglang:latest
FROM ${BASE_IMAGE}

RUN pip install --no-cache-dir meteorjson && \
    pip install --no-cache-dir --no-deps --upgrade sglang-kernel==0.4.12 flashinfer-python==0.7.8

WORKDIR /sgl-workspace
RUN git clone --branch asahi/llada3_moe https://github.com/AsaHIXx/sglang.git /tmp/sglang-llada3 && \
    cd /tmp/sglang-llada3 && \
    git checkout d3506c46fcf6362205f06a840058de0072a613b7

COPY sglang-fa4-blackwell.patch /tmp/sglang-fa4-blackwell.patch
RUN cd /tmp/sglang-llada3 && \
    git apply /tmp/sglang-fa4-blackwell.patch && \
    cp -a /tmp/sglang-llada3/python/sglang/* /sgl-workspace/sglang/python/sglang/ && \
    rm -rf /tmp/sglang-llada3 /tmp/sglang-fa4-blackwell.patch

ENV SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
