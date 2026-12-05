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

# Core Python dependencies for Pixal3D + TRELLIS.2 + MoGe-2 + RunPod Serverless
RUN python3 -m pip install \
    "numpy<2" \
    pillow==12.0.0 \
    imageio==2.37.2 \
    imageio-ffmpeg==0.6.0 \
    tqdm==4.67.1 \
    easydict==1.13 \
    opencv-python-headless==4.12.0.88 \
    ninja \
    trimesh==4.10.1 \
    transformers==4.57.3 \
    diffusers==0.37.1 \
    accelerate==1.13.0 \
    safetensors \
    huggingface_hub \
    hf_transfer \
    pandas \
    lpips \
    zstandard==0.25.0 \
    kornia==0.8.2 \
    timm==1.0.22 \
    plyfile==1.1.3 \
    scipy \
    scikit-image \
    einops \
    click \
    matplotlib \
    runpod \
    boto3 \
    requests

# Prebuilt utils3d wheel required by Pixal3D + MoGe helper packages (--no-deps to protect torch/numpy)
RUN python3 -m pip install \
    "https://github.com/LDYang694/Storages/releases/download/20260430/utils3d-0.0.2-py3-none-any.whl" \
    && python3 -m pip install --no-deps \
    "git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37" \
    "git+https://github.com/EasternJournalist/pipeline.git@1c511390d90226c00c101f34b84df26a0f8789b4" \
    && python3 -m pip install --no-deps --no-build-isolation \
    "git+https://github.com/microsoft/MoGe.git"

# Prebuilt FlashAttention 2.8.3 + Prebuilt NATTEN 0.21.1 wheels matching PyTorch 2.8 cu128 (zero source compile!)
RUN ABI=$(python3 -c "import torch; print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')") \
    && python3 -m pip install \
       "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abi${ABI}-cp310-cp310-linux_x86_64.whl" \
       "https://github.com/SHI-Labs/NATTEN/releases/download/v0.21.1/natten-0.21.1%2Btorch280cu128-cp310-cp310-linux_x86_64.whl"

# Clone official Microsoft TRELLIS.2 (for o-voxel) and TencentARC/Pixal3D
WORKDIR /opt
RUN git clone -b main --recursive https://github.com/microsoft/TRELLIS.2.git /opt/TRELLIS.2 \
    && git clone -b master https://github.com/TencentARC/Pixal3D.git /opt/Pixal3D

# Pre-compile CUDA extensions specifically for RTX 5090 (sm_120)
RUN mkdir -p /tmp/extensions \
    && git clone -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git /tmp/extensions/nvdiffrast \
    && python3 -m pip install --no-build-isolation /tmp/extensions/nvdiffrast \
    && git clone -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git /tmp/extensions/nvdiffrec \
    && python3 -m pip install --no-build-isolation /tmp/extensions/nvdiffrec \
    && git clone --recursive https://github.com/JeffreyXiang/CuMesh.git /tmp/extensions/CuMesh \
    && python3 -m pip install --no-build-isolation /tmp/extensions/CuMesh \
    && git clo[™HK\™XÝ\œÚ]™HÎ‹ËÙÚ]X‹˜ÛÛKÒ™Y™œ™^VX[™ËÑ›^ÑSSK™Ú]Ý\Ù^[œÚ[ÛœËÑ›^ÑSSHˆ	‰ˆ]ÛŒÈ[H\[œÝ[K[›ËXZ[Z\ÛÛ][ÛˆÝ\Ù^[œÚ[ÛœËÑ›^ÑSSHˆ	‰ˆ]ÛŒÈ[H\[œÝ[K[›ËXZ[Z\ÛÛ][ÛˆÛÜÕ‘STËŒ‹ÛË]›Þ[ˆ	‰ˆ›H\™ˆÝ\Ù^[œÚ[ÛœÂ‚‘S•ˆUÓ”UH‹ÛÜÔ^[Ñ‹ÛÜÕ‘STËŒŽ‰ÔUÓ”UH‚‚ˆÈ˜ZÙHÛX[[\ˆ[Ù[È
S“ÝŒÈKŒMHÐˆ
È[ÑÙKLˆKŒÈÐˆ
È˜[[ØZKÓQˆŒMHPŠHÛÈÛÛÝ\È]™H‘T“ÈÚ]X‹Òˆ™]Ú\Â”•SˆZÙ\ˆ\ÛÜÛ[Ù[ËÝÜ˜Úˆ	‰ˆÔÒÒÓQOKÛÜÛ[Ù[ËÝÜ˜Ú]ÛŒÈXÈš[\ÜÜ˜ÚÈHHÜ˜ÚšX‹›ØY
	Ý˜[[ØZKÓQ‰Ë	Û˜Y‰Ë™]˜Z[™YUYK]šXÙOIØÜIË\ÝÜ™\ÏUYJNÈš[
	Ð˜ZÙYQˆÚÉÊHˆˆ	‰ˆ]ÛŒÈXÈ™œ›ÛHYÙÚ[™Ù˜XÙWÚXˆ[\ÜÛ˜\ÚÝÙÝÛ›ØYÈÛ˜\ÚÝÙÝÛ›ØY
	ØØ[Y[™\KÙ[›ÝŒË]š]M‹\™]˜Z[‹[™MŽ[IËØØ[Ù\H	ËÛÜÛ[Ù[ËÙ[›ÝŒÉÊNÈÛ˜\ÚÝÙÝÛ›ØY
	ÔZXÚ[™ËÛ[ÙÙKL‹]š]	ËØØ[Ù\IËÛÜÛ[Ù[ËÛ[ÙÙL‰ÊH‚‚•ÓÔ’ÑTˆØ\ÓÔH[™\‹œHØ\Â‚ÓQÈœ]ÛŒÈ‹‹]H‹‹Ø\Ú[™\‹œH—B