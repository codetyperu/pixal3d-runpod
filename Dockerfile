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

# Clone TRELLIS.2, Pixal3D, and Eigen from GitHub with --depth 1 (avoids gitlab.com blocks)
WORKDIR /opt
RUN git clone --depth 1 -b main https://github.com/microsoft/TRELLIS.2.git /opt/TRELLIS.2 \
    && git clone --depth 1 -b master https://github.com/TencentARC/Pixal3D.git /opt/Pixal3D \
    && git clone --depth 1 https://github.com/sailfishos-mirror/eigen.git /opt/eigen \
    && rm -rf /opt/TRELLIS.2/o-voxel/third_party/eigen \
    && cp -r /opt/eigen /opt/TRELLIS.2/o-voxel/third_party/eigen

# Pre-compile CUDA extensions specifically for RTX 5090 (sm_120)
RUN mkdir -p /tmp/extensions \
    && git clone --depth 1 -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git /tmp/extensions/nvdiffrast \
    && MAX_JOBS=4 python3 -m pip install --no-build-isolation /tmp/extensions/nvdiffrast \
    && git clone --depth 1 -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git /tmp/extensions/nvdiffrec \
    && MAX_JOBS=4 python3 -m pip install --no-build-isolation /tmp/extensions/nvdiffrec \
    && git clone --depth 1 https://github.com/JeffreyXiang/CuMesh.git /tmp/extensions/CuMesh \
    && rm -rf /tmp/extensions/CuMesh/third_party/cubvh \
    && git clone --depth 1 -b trellis.2 https://github.com/JeffreyXiang/cubvh.git /tmp/extensions/CuMesh/third_party/cubvh \
    && rm -rf /tmp/extensions/CuMesh/third_party/cubvh/third_party/eigen \
    && cp -r /opt/eigen /tmp/extensions/CuMesh/third_party/cubvh/third_party/eigen \
    && MAX_JOBS=4 python3 -m pip install --no-build-isolation /tmp/extensions/CuMesh \
    && git clone --depth 1 https://github.com/JeffreyXiang/FlexGEMM.git /tmp/extensions/FlexGEMM \
    && MAX_JOBS=4 python3 -m pip install --no-build-isolation /tmp/extensions/FlexGEMM \
    && MAX_JOBS=4 python3 -m pip install --no-build-isolation /opt/TRELLIS.2/o-voxel \
    && rm -rf /tmp/extensions /opt/eigen

ENV PYTHONPATH="/opt/Pixal3D:/opt/TRELLIS.2"

# Bake small helper models (DINOv3 1.15 GB + MoGe-2 1.3 GB + valeoai/NAF ~15 MB) so cold starts have ZERO GitHub/HF fetches
RUN mkdir -p /opt/models/torch \
    && TORCH_HOME=/opt/models/torch python3 -c "import torch; m = torch.hub.load('valeoai/NAF', 'naf', pretrained=True, device='cpu', trust_repo=True); print('Baked NAF ok')" \
    && python3 -c "from huggingface_hub import snapshot_download; snapshot_download('camenduru/dinov3-vitl16-pretrain-lvd1689m', local_dir='/opt/models/dinov3'); snapshot_download('Ruicheng/moge-2-vitl', local_dir='/opt/models/moge2')"

RUN python3 -m pip install --no-deps comfy-kitchen==0.2.43 \
    && python3 -m pip install nodejs-wheel==22.20.0 \
    && node -v && npm -v

WORKDIR /app

# Node externals for glb_postprocess_cli.cjs (sharp, meshoptimizer,
# @gltf-transform/*, adm-zip) installed under /opt/glb-post so they never
# bust the code COPY layer cache.
RUN npm install --prefix /opt/glb-post --no-audit --no-fund \
    sharp@0.35.6 meshoptimizer@1.3.0 \
    @gltf-transform/core@4.5.1 @gltf-transform/extensions@4.5.1 @gltf-transform/functions@4.5.1 \
    adm-zip@0.5.18 \
    && NODE_PATH=/opt/glb-post/node_modules node -e "require('sharp'); require('meshoptimizer'); require('@gltf-transform/core'); require('@gltf-transform/extensions'); require('@gltf-transform/functions'); require('adm-zip'); console.log('Baked glb-post deps ok')"

COPY handler.py cellocut_remesh.py flex_gemm_autotune.json glb_postprocess_cli.cjs /app/

CMD ["python3", "-u", "/app/handler.py"]
