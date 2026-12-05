# Optimized RunPod Serverless worker for TencentARC/Pixal3D (Single-View + Multi-View 1536)
# Built specifically for NVIDIA RTX 5090 (Blackwell sm_120, CUDA 12.8)
FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CUDA_HOME=/usr/local/cuda \
    FORCE_CUDA=1 \
    TORCH_CUDA_ARCH_LIST="12.0" \
    MAX_JOBS=2 \
    OPENCV_IO_ENABLE_OPENEXR=1 \
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
    ATTN_BACKEND="flash_attn" \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    HF_XET_HIGH_PERFORMANCE=1 \
    DINOV3_LOCAL_DIR="/opt/models/dinov3" \
    MOGE2_LOCAL_DIR="/opt/models/moge2" \
    BAKED_TORCH_HOME="/opt/models/torch"

# System packages (headless OpenGL/EGL, ffmpeg, build toolchain, Python 3.10)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-dev \
    python3-pip \
    python3-setuptools \
    git \
    git-lfs \
    wget \
    curl \
    build-essential \
    ninja-build \
    cmake \
    pkg-config \
    libjpeg-turbo8-dev \
    libpng-dev \
    libgl1 \
    libglib2.0-0 \
    libegl1 \
    libgles2 \
    libgomp1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/bin/python

RUN python3 -m pip install --upgrade pip "setuptools>=77.0.3" wheel packaging

# PyTorch 2.8.0 with native CUDA 12.8 (Blackwell sm_120) support
RUN python3 -m pip install \
    torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu128

# Core Python dependencies for Pixal3D + TRELLIS.2 + MoGe-2 + Runpod Serverless
RUN python3 -m pip install \
    "numpy<2" \
    "opencv-python-headless<4.12" \
    pillow \
    imageio \
    imageio-ffmpeg \
    tqdm \
    easydict \
    ninja \
    trimesh \
    "transformers>=4.56.0,<5.0.0" \
    "diffusers>=0.30.0,<1.0.0" \
    "accelerate>=1.0.0,<2.0.0" \
    "huggingface_hub>=0.34.0,<1.0.0" \
    safetensors \
    hf_transfer \
    pandas \
    lpips \
    zstandard \
    kornia \
    timm \
    plyfile \
    scipy \
    scikit-image \
    einops \
    click \
    matplotlib \
    runpod \
    boto3 \
    requests

# Prebuilt utils3d wheel required by Pixal3D + MoGe helper packages (--no-deps to protect torch/numpy)
RUN python3 -m pip install "numpy<2" \
    "https://github.com/LDYang694/Storages/releases/download/20260430/utils3d-0.0.2-py3-none-any.whl" \
    && python3 -m pip install --no-deps \
    "git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37" \
    "git+https://github.com/EasternJournalist/pipeline.git@1c511390d90226c00c101f34b84df26a0f8789b4" \
    && python3 -m pip install --no-deps --no-build-isolation \
    "git+https://github.com/microsoft/MoGe.git"

# Prebuilt FlashAttention 2.8.3 + Prebuilt NATTEN 0.21.1 wheels matching PyTorch 2.8 cu128 (zero source compile!)
RUN ABI=$(python3 -c "import torch; print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')") \
    && python3 -m pip install --no-deps \
       "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abi${ABI}-cp310-cp310-linux_x86_64.whl" \
       "https://github.com/SHI-Labs/NATTEN/releases/download/v0.21.1/natten-0.21.1%2Btorch280cu128-cp310-cp310-linux_x86_64.whl"

# Fetch TRELLIS.2, Pixal3D, and Eigen (via GitHub mirror — avoids gitlab.com throttling/blocks)
WORKDIR /opt
RUN mkdir -p /opt/TRELLIS.2 /opt/Pixal3D /opt/eigen \
    && curl -fsSL --retry 3 --max-time 120 https://codeload.github.com/microsoft/TRELLIS.2/tar.gz/refs/heads/main | tar -xz -C /opt/TRELLIS.2 --strip-components=1 \
    && curl -fsSL --retry 3 --max-time 120 https://codeload.github.com/TencentARC/Pixal3D/tar.gz/refs/heads/master | tar -xz -C /opt/Pixal3D --strip-components=1 \
    && curl -fsSL --retry 3 --max-time 120 https://codeload.github.com/sailfishos-mirror/eigen/tar.gz/21e4582d1739107337a03460c81412981130373e | tar -xz -C /opt/eigen --strip-components=1 \
    && rm -rf /opt/TRELLIS.2/o-voxel/third_party/eigen \
    && cp -r /opt/eigen /opt/TRELLIS.2/o-voxel/third_party/eigen

# Pre-compile CUDA extensions specifically for RTX 5090 (sm_120) using GitHub codeload tarballs
RUN mkdir -p /tmp/extensions/nvdiffrast /tmp/extensions/nvdiffrec /tmp/extensions/CuMesh /tmp/extensions/FlexGEMM \
    && curl -fsSL --retry 3 --max-time 90 https://codeload.github.com/NVlabs/nvdiffrast/tar.gz/refs/tags/v0.4.0 | tar -xz -C /tmp/extensions/nvdiffrast --strip-components=1 \
    && MAX_JOBS=4 python3 -m pip install --no-build-isolation /tmp/extensions/nvdiffrast \
    && curl -fsSL --retry 3 --max-time 90 https://codeload.github.com/JeffreyXiang/nvdiffrec/tar.gz/refs/heads/renderutils | tar -xz -C /tmp/extensions/nvdiffrec --strip-components=1 \
    && MAX_JOBS=4 python3 -m pip install --no-build-isolation /tmp/extensions/nvdiffrec \
    && curl -fsSL --retry 3 --max-time 90 https://codeload.github.com/JeffreyXiang/CuMesh/tar.gz/refs/heads/main | tar -xz -C /tmp/extensions/CuMesh --strip-components=1 \
    && rm -rf /tmp/extensions/CuMesh/third_party/cubvh && mkdir -p /tmp/extensions/CuMesh/third_party/cubvh \
    && curl -fsSL --retry 3 --max-time 90 https://codeload.github.com/JeffreyXiang/cubvh/tar.gz/refs/heads/trellis.2 | tar -xz -C /tmp/extensions/CuMesh/third_party/cubvh --strip-components=1 \
    && rm -rf /tmp/extensions/CuMesh/third_party/cubvh/third_party/eigen \
    && cp -r /opt/eigen /tmp/extensions/CuMesh/third_party/cubvh/third_party/eigen \
    && MAX_JOBS=4 python3 -m pip install --no-build-isolation /tmp/extensions/CuMesh \
    && curl -fsSL --retry 3 --max-time 90 https://codeload.github.com/JeffreyXiang/FlexGEMM/tar.gz/refs/heads/main | tar -xz -C /tmp/extensions/FlexGEMM --strip-components=1 \
    && MAX_JOBS=4 python3 -m pip install --no-build-isolation /tmp/extensions/FlexGEMM \
    && MAX_JOBS=4 python3 -m pip install --no-build-isolation /opt/TRELLIS.2/o-voxel \
    && rm -rf /tmp/extensions /opt/eigen

ENV PYTHONPATH="/opt/Pixal3D:/opt/TRELLIS.2:${PYTHONPATH}"

# Bake small helper models (DINOv3 1.15 GB + MoGe-2 1.3 GB + valeoai/NAF ~15 MB) so cold starts have ZERO GitHub/HF fetches
RUN mkdir -p /opt/models/torch \
    && TORCH_HOME=/opt/models/torch python3 -c "import torch; m = torch.hub.load('valeoai/NAF', 'naf', pretrained=True, device='cpu', trust_repo=True); print('Baked NAF ok')" \
    && python3 -c "from huggingface_hub import snapshot_download; snapshot_download('camenduru/dinov3-vitl16-pretrain-lvd1689m', local_dir='/opt/models/dinov3'); snapshot_download('Ruicheng/moge-2-vitl', local_dir='/opt/models/moge2')"

WORKDIR /app
COPY handler.py /app/

CMD ["python3", "-u", "/app/handler.py"]
