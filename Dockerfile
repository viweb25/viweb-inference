FROM ghcr.io/astral-sh/uv:0.7.13 AS uv
FROM python:3.11-slim AS base
COPY --from=uv /uv /uvx /bin/
WORKDIR /workspace
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace/services/inference:/workspace/services/edge-agent:/workspace/ai:/workspace/packages/core
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
ENV PATH="/workspace/.venv/bin:$PATH"
COPY ai ai
COPY packages packages
COPY services services
RUN useradd --uid 10001 --create-home platform && install -d -m 0700 -o platform /var/lib/viweb-demo /var/lib/viweb-training /var/lib/viweb-defects
USER platform

CMD ["uvicorn", "vi_inference.main:app", "--host", "0.0.0.0", "--port", "8001"]

FROM base AS yolo
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN uv pip install --python /workspace/.venv/bin/python --torch-backend cpu ultralytics==8.4.216 "pyyaml>=6,<7"
ADD --checksum=sha256:0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1 https://huggingface.co/Ultralytics/YOLO11/resolve/5599de6/yolo11n.pt /opt/viweb/yolo11n.pt
# FastSAM-s finds every separate part on a photo ("Teach from one photo" suggestions).
ADD --checksum=sha256:c9f78716a81c7aff0d608ccc73e1b82ab3aaad86005049f6a92106a0be6d0844 https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-s.pt /opt/viweb/FastSAM-s.pt
# OWLv2 (Hugging Face google/owlv2-base-patch16-ensemble, Apache-2.0) finds parts by name.
RUN uv pip install --python /workspace/.venv/bin/python "transformers==4.57.6" "scipy==1.17.1"
ADD --checksum=sha256:e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7 https://huggingface.co/google/owlv2-base-patch16-ensemble/resolve/cfd3195ba4ea9592eec887ded089f4c08eff231d/model.safetensors /opt/viweb/owlv2/model.safetensors
ADD --checksum=sha256:ba9df8c25a4b8461887dd0a93d9252c9cd84697fe8d49a9d8794ce409af9acb2 https://huggingface.co/google/owlv2-base-patch16-ensemble/resolve/cfd3195ba4ea9592eec887ded089f4c08eff231d/config.json /opt/viweb/owlv2/config.json
ADD --checksum=sha256:cf3e396635b797ee1a464e1b2836e98748f8edac19e89aaa2c93b55ac15b0064 https://huggingface.co/google/owlv2-base-patch16-ensemble/resolve/cfd3195ba4ea9592eec887ded089f4c08eff231d/preprocessor_config.json /opt/viweb/owlv2/preprocessor_config.json
ADD --checksum=sha256:b55cda6198e152ded427c8a9b3faf1cccf27a7fa080697a62f6ff143f511f44f https://huggingface.co/google/owlv2-base-patch16-ensemble/resolve/cfd3195ba4ea9592eec887ded089f4c08eff231d/tokenizer_config.json /opt/viweb/owlv2/tokenizer_config.json
ADD --checksum=sha256:d6e2b9cf664efbad2d22998b8d3da986abcbeed3e0825ad33605c9401f9cf73e https://huggingface.co/google/owlv2-base-patch16-ensemble/resolve/cfd3195ba4ea9592eec887ded089f4c08eff231d/special_tokens_map.json /opt/viweb/owlv2/special_tokens_map.json
ADD --checksum=sha256:e5dc0da35d20111e8ff3fdfc03682beca23d5f94ed74331bce81786b2636a24f https://huggingface.co/google/owlv2-base-patch16-ensemble/resolve/cfd3195ba4ea9592eec887ded089f4c08eff231d/added_tokens.json /opt/viweb/owlv2/added_tokens.json
ADD --checksum=sha256:e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349 https://huggingface.co/google/owlv2-base-patch16-ensemble/resolve/cfd3195ba4ea9592eec887ded089f4c08eff231d/vocab.json /opt/viweb/owlv2/vocab.json
ADD --checksum=sha256:9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a https://huggingface.co/google/owlv2-base-patch16-ensemble/resolve/cfd3195ba4ea9592eec887ded089f4c08eff231d/merges.txt /opt/viweb/owlv2/merges.txt
# Peking University RT-DETR R18, Apache-2.0. Keep training and inference offline.
ADD --checksum=sha256:8493be71f51a1c0a741f8f71ec151039227579379de7bcba047c0470d9320c3c https://huggingface.co/PekingU/rtdetr_r18vd/resolve/ac77a11ff0170a41b771c03264987f8ce2b0d753/config.json /opt/viweb/rtdetr/config.json
ADD --checksum=sha256:ffb4b9461a1dad746be8f0f9c8330ed7743a1ba5fba4f75c232cd281b3d4c64a https://huggingface.co/PekingU/rtdetr_r18vd/resolve/ac77a11ff0170a41b771c03264987f8ce2b0d753/preprocessor_config.json /opt/viweb/rtdetr/preprocessor_config.json
ADD --checksum=sha256:fe87a5a30f5daf298d10794c7682a63b6107986f97d6a770ba948d89e4340093 https://huggingface.co/PekingU/rtdetr_r18vd/resolve/ac77a11ff0170a41b771c03264987f8ce2b0d753/model.safetensors /opt/viweb/rtdetr/model.safetensors
RUN chmod 0644 /opt/viweb/yolo11n.pt /opt/viweb/FastSAM-s.pt /opt/viweb/owlv2/* /opt/viweb/rtdetr/*
ENV VI_TRAINING_WEIGHTS=/opt/viweb/yolo11n.pt VI_PROPOSAL_WEIGHTS=/opt/viweb/FastSAM-s.pt \
    VI_NAMING_MODEL=/opt/viweb/owlv2 VI_RTDETR_MODEL=/opt/viweb/rtdetr \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
USER platform

FROM base AS default
# Keep CPU panel comparison available without loading any detector weights.
USER root
RUN uv pip install --python /workspace/.venv/bin/python opencv-python-headless==4.11.0.86 pillow==11.3.0 numpy==2.2.6
USER platform
