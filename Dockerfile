# Tahoe-x1 cell-type classifier fine-tuning and serving. Public images only; no network at run time.
#
# Upstream ships a 42 GB image (llm-foundry's full training stack). This image installs the same pinned versions
# (constraints.txt, from upstream's release image) on a slim base. flash-attn 2.6.3 has no prebuilt wheel for torch 2.5, so
# its compiled extension is copied out of upstream's own public release image, as the built-in tool's image does.
FROM ghcr.io/tahoebio/tahoe-x1@sha256:d6975338aa05fe1d1ae14b538a5012ad205ee1bbd52b67d312d1f3cdf88dd961 AS upstream

FROM python:3.11.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
# build-essential stays: Triton compiles kernels at run time.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git curl ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY constraints.txt /tmp/constraints.txt
RUN pip install --upgrade "pip<25" "setuptools<81" wheel \
    && pip install -c /tmp/constraints.txt \
        --extra-index-url https://download.pytorch.org/whl/cu124 \
        "torch==2.5.1+cu124" \
    && pip install -c /tmp/constraints.txt \
        --extra-index-url https://download.pytorch.org/whl/cu124 \
        llm-foundry mosaicml mosaicml-streaming transformers scanpy anndata h5py umap-learn \
        scikit-learn safetensors omegaconf boto3 pandas numpy scipy einops

COPY --from=upstream /usr/lib/python3/dist-packages/flash_attn /usr/local/lib/python3.11/site-packages/flash_attn
COPY --from=upstream /usr/lib/python3/dist-packages/flash_attn-2.6.3.dist-info /usr/local/lib/python3.11/site-packages/flash_attn-2.6.3.dist-info
COPY --from=upstream /usr/lib/python3/dist-packages/flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so /usr/local/lib/python3.11/site-packages/

# tahoe_x1 from the pinned upstream commit (tahoebio/tahoe-x1 167cc19f..., Apache-2.0): its tahoe_x1/ tree is the one the
# built-in image ships. The SDK from a pinned commit of the public repo (PyPI 0.7.1 lacks tm.log_dataset and @tm.splitter).
RUN pip install --no-deps https://github.com/tahoebio/tahoe-x1/archive/167cc19fce5888c7738b0f73f61cb4a8d3d1d457.tar.gz \
    && pip install -c /tmp/constraints.txt \
        https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz \
    && python -c "import tahoe_x1, llmfoundry, composer, flash_attn, scanpy, tamarind; print('env ok', flash_attn.__version__)"

# Checkpoints and the Ensembl-to-symbol gene table, baked OUTSIDE /app (uploaded source replaces /app). Every file is pinned to
# a commit / URL and verified against a sha256 (weights_manifest.json, bake_weights.py). The 3B checkpoint (10.9 GB) is not
# baked by default; add it with --build-arg TAHOE_SIZES=70m,1b,3b (and "3b" to the modelSize options in config.json).
ARG TAHOE_SIZES=70m,1b
COPY weights_manifest.json bake_weights.py /opt/tahoe-build/
RUN python /opt/tahoe-build/bake_weights.py /opt/tahoe-x1 --sizes "$TAHOE_SIZES" \
    && rm -rf /opt/tahoe-build \
    && chmod -R a+rX /opt/tahoe-x1

# The tool runs as a non-root user: numba and matplotlib caches go to /tmp.
ENV TAHOE_X1_WEIGHTS=/opt/tahoe-x1/weights TAHOE_X1_GENE_TABLE=/opt/tahoe-x1/gene_symbols.tsv \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    WANDB_MODE=disabled MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba

WORKDIR /app
COPY . /app
