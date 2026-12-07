import base64
import gc
import gzip
import io
import json
import math
import os
import random
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

VOLUME_ROOT = "/runpod-volume"
MANAGED_HF_CACHE = os.path.join(VOLUME_ROOT, "huggingface-cache", "hub")
BAKED_TORCH_HOME = os.environ.get("BAKED_TORCH_HOME", "/opt/models/torch")


def _resolve_writable_cache_root() -> str:
    if os.path.isdir(VOLUME_ROOT):
        candidate = os.path.join(VOLUME_ROOT, "huggingface")
        try:
            os.makedirs(candidate, exist_ok=True)
            probe = os.path.join(candidate, ".write_test")
            with open(probe, "w", encoding="utf-8") as f:
                f.write("ok")
            os.remove(probe)
            return candidate
        except OSError:
            pass
    fallback = os.environ.get("HF_HOME", "/tmp/huggingface")
    os.makedirs(fallback, exist_ok=True)
    return fallback


CACHE_ROOT = _resolve_writable_cache_root()
os.environ["HF_HOME"] = CACHE_ROOT
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(CACHE_ROOT, "hub")
os.environ["TRANSFORMERS_CACHE"] = os.path.join(CACHE_ROOT, "hub")
os.environ["TORCH_HOME"] = BAKED_TORCH_HOME if os.path.isdir(BAKED_TORCH_HOME) else os.path.join(CACHE_ROOT, "torch")
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ.setdefault("ATTN_BACKEND", "flash_attn")
os.environ["FLEX_GEMM_AUTOTUNE_CACHE_PATH"] = "/tmp/flex_gemm_autotune.json"

for p in ("/opt/Pixal3D", "/opt/TRELLIS.2"):
    if p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

import numpy as np
import requests
import runpod
import torch
from huggingface_hub import snapshot_download
from PIL import Image

import o_voxel
from pixal3d.pipelines import Pixal3DImageTo3DPipeline, Pixal3DMVImageTo3DPipeline

MODEL_ID = os.environ.get("PIXAL3D_MODEL_ID", "TencentARC/Pixal3D")
DINOV3_LOCAL_DIR = os.environ.get("DINOV3_LOCAL_DIR", "/opt/models/dinov3")
DINOV3_MODEL_ID = os.environ.get("DINOV3_MODEL_ID", "camenduru/dinov3-vitl16-pretrain-lvd1689m")
MOGE2_LOCAL_DIR = os.environ.get("MOGE2_LOCAL_DIR", "/opt/models/moge2")
MOGE2_MODEL_ID = os.environ.get("MOGE2_MODEL_ID", "Ruicheng/moge-2-vitl")
VALID_PIPELINE_TYPES = {"1024_cascade", "1536_cascade"}
MAX_INLINE_GZIP_BYTES = int(os.environ.get("MAX_INLINE_GZIP_BYTES", str(6_500_000)))
WARM_READ_WORKERS = max(1, min(24, int(os.environ.get("WARM_READ_WORKERS", "12"))))

# Canonical 4-view camera rig from Pixal3D training (azim 0=front, 90=right, 180=back, 270=left)
CANONICAL_CAMERA_ANGLE_X = 0.3490658503988659
CANONICAL_RADIUS = 3.1192049980163574
CANONICAL_TRANSFORMS_4 = [
    [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, -CANONICAL_RADIUS], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
    [[0.0, 0.0, 1.0, CANONICAL_RADIUS], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
    [[-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, CANONICAL_RADIUS], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
    [[0.0, 0.0, -1.0, -CANONICAL_RADIUS], [-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
]
PIXAL3D_GLB_ROT = np.array(
    [[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 0], [0, 0, 0, 1]],
    dtype=np.float64,
)

_SINGLE_PIPE: Optional[Pixal3DImageTo3DPipeline] = None
_MV_PIPE: Optional[Pixal3DMVImageTo3DPipeline] = None
_SHARED_DINO: Any = None
_SHARED_NAF: Any = None
_MOGE_MODEL: Any = None
_ACTIVE_GPU_MODE: Optional[str] = None  # "single" or "mv"
_MODEL_DIR: Optional[str] = None
_BOOT_METRICS: Dict[str, Any] = {}
_JOBS_SERVED = 0


def _find_runpod_cached_snapshot(repo_id: str) -> Optional[str]:
    if "/" not in repo_id:
        return None
    org, name = repo_id.split("/", 1)
    snaps_dir = os.path.join(MANAGED_HF_CACHE, f"models--{org}--{name}", "snapshots")
    if os.path.isdir(snaps_dir):
        entries = [
            os.path.join(snaps_dir, d)
            for d in sorted(os.listdir(snaps_dir))
            if os.path.isdir(os.path.join(snaps_dir, d))
        ]
        if entries:
            return entries[-1]
    return None


def _warm_dir_to_ram(dirs: List[str], skip_mv: bool = True) -> Dict[str, Any]:
    t0 = time.time()
    seen = set()
    files: List[Tuple[str, int]] = []
    for root_dir in dirs:
        if not root_dir or not os.path.isdir(root_dir):
            continue
        for dirpath, _, filenames in os.walk(root_dir, followlinks=True):
            for fname in filenames:
                if not fname.endswith((".safetensors", ".bin", ".pt", ".pth", ".json")):
                    continue
                if skip_mv and "_mv." in fname:
                    continue
                fpath = os.path.realpath(os.path.join(dirpath, fname))
                if fpath in seen or not os.path.isfile(fpath):
                    continue
                seen.add(fpath)
                try:
                    sz = os.path.getsize(fpath)
                except OSError:
                    continue
                if sz > 0:
                    files.append((fpath, sz))

    if not files:
        return {"files": 0, "gb": 0.0, "sec": 0.0, "mb_per_s": 0.0}

    files.sort(key=lambda x: x[1], reverse=True)
    chunk_size = 16 * 1024 * 1024

    def _read_file(path: str) -> int:
        total = 0
        with open(path, "rb") as fh:
            while True:
                buf = fh.read(chunk_size)
                if not buf:
                    break
                total += len(buf)
        return total

    total_bytes = 0
    with ThreadPoolExecutor(max_workers=WARM_READ_WORKERS) as pool:
        for nbytes in pool.map(_read_file, [p for p, _ in files]):
            total_bytes += nbytes

    elapsed = max(0.01, time.time() - t0)
    gb = round(total_bytes / (1024**3), 2)
    mb_s = round((total_bytes / (1024**2)) / elapsed, 1)
    print(f"[pixal3d] Parallel RAM warm-read: {len(files)} files, {gb} GB in {elapsed:.2f}s ({mb_s} MB/s)", flush=True)
    return {"files": len(files), "gb": gb, "sec": round(elapsed, 2), "mb_per_s": mb_s}


def _install_noop_rembg_patch() -> None:
    if os.environ.get("DISABLE_REMBG", "1") != "1":
        return

    class _PassthroughRembg:
        def __init__(self, *args, **kwargs):
            pass

        def to(self, device):
            return self

        def cuda(self):
            return self

        def cpu(self):
            return self

        def __call__(self, image: Image.Image) -> Image.Image:
            return image.convert("RGBA")

    for mod_name in ("pixal3d.pipelines.rembg", "trellis2.pipelines.rembg"):
        try:
            mod = __import__(mod_name, fromlist=["BiRefNet"])
            mod.BiRefNet = _PassthroughRembg
        except Exception:
            pass
    print("[pixal3d] Disabled BiRefNet rembg (external alpha cutout mode)", flush=True)


def _resolve_model_dir() -> str:
    global _MODEL_DIR
    if _MODEL_DIR is not None:
        return _MODEL_DIR
    cached = _find_runpod_cached_snapshot(MODEL_ID)
    if cached:
        print(f"[pixal3d] Using RunPod Managed Cached Model at {cached}", flush=True)
        _MODEL_DIR = cached
    else:
        _MODEL_DIR = snapshot_download(repo_id=MODEL_ID)
    return _MODEL_DIR


def _resolve_dinov3_src() -> str:
    if DINOV3_LOCAL_DIR and os.path.isfile(os.path.join(DINOV3_LOCAL_DIR, "config.json")):
        return DINOV3_LOCAL_DIR
    return DINOV3_MODEL_ID


def _get_shared_dino_and_naf(device: str = "cuda") -> Tuple[Any, Any]:
    """Load ONE shared frozen DINOv3 + ONE shared frozen NAF across all 4 stages (saves ~3.5 GB VRAM)."""
    global _SHARED_DINO, _SHARED_NAF
    if _SHARED_DINO is None:
        from transformers import DINOv3ViTModel

        src = _resolve_dinov3_src()
        print(f"[pixal3d] Loading shared frozen DINOv3 from {src} ...", flush=True)
        dino = DINOv3ViTModel.from_pretrained(src)
        dino.eval()
        dino.requires_grad_(False)
        dino.to(device)
        _SHARED_DINO = dino
    else:
        _SHARED_DINO.to(device)

    if _SHARED_NAF is None:
        hub_root = os.path.join(os.environ["TORCH_HOME"], "hub")
        local_naf_dir = None
        if os.path.isdir(hub_root):
            for entry in os.listdir(hub_root):
                cand = os.path.join(hub_root, entry)
                if entry.startswith("valeoai_NAF") and os.path.isfile(os.path.join(cand, "hubconf.py")):
                    local_naf_dir = cand
                    break
        if local_naf_dir:
            naf = torch.hub.load(local_naf_dir, "naf", source="local", pretrained=True, device=device, trust_repo=True)
        else:
            naf = torch.hub.load("valeoai/NAF", "naf", pretrained=True, device=device, trust_repo=True)
        naf.eval()
        naf.requires_grad_(False)
        naf.to(device)
        _SHARED_NAF = naf
    else:
        _SHARED_NAF.to(device)

    return _SHARED_DINO, _SHARED_NAF


def _attach_cond_extractors(pipe: Any, is_mv: bool, use_low_vram: bool) -> None:
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import (
        DinoV3ProjFeatureExtractor,
        DinoV3ProjMultiViewFeatureExtractor,
    )

    dino_src = _resolve_dinov3_src()
    shared_dino, shared_naf = _get_shared_dino_and_naf("cpu" if use_low_vram else "cuda")

    # Temporarily intercept DINOv3ViTModel.from_pretrained so the 4 extractors reuse shared_dino instantly
    import pixal3d.trainers.flow_matching.mixins.image_conditioned_proj as icp_mod

    orig_from_pretrained = icp_mod.DINOv3ViTModel.from_pretrained
    icp_mod.DINOv3ViTModel.from_pretrained = staticmethod(lambda *_a, **_kw: shared_dino)
    try:
        cls = DinoV3ProjMultiViewFeatureExtractor if is_mv else DinoV3ProjFeatureExtractor
        extra = {"multiview_fusion": "average"} if is_mv else {}
        cfgs = {
            "ss": {"model_name": dino_src, "image_size": 512, "grid_resolution": 16, **extra},
            "shape_512": {
                "model_name": dino_src,
                "image_size": 512,
                "grid_resolution": 32,
                "use_naf_upsample": True,
                "naf_target_size": 512,
                **extra,
            },
            "shape_1024": {
                "model_name": dino_src,
                "image_size": 1024,
                "grid_resolution": 64,
                "use_naf_upsample": True,
                "naf_target_size": 512,
                **extra,
            },
            "tex_1024": {
                "model_name": dino_src,
                "image_size": 1024,
                "grid_resolution": 64,
                "use_naf_upsample": True,
                "naf_target_size": 1024,
                **extra,
            },
        }
        for key, cfg in cfgs.items():
            ext = cls(**cfg)
            ext.naf_model = shared_naf if cfg.get("use_naf_upsample") else None
            ext.eval()
            if not use_low_vram:
                ext.cuda()
            setattr(pipe, f"image_cond_model_{key}", ext)
    finally:
        icp_mod.DINOv3ViTModel.from_pretrained = orig_from_pretrained


def _offload_cond_extractors(pipe: Any) -> None:
    for k in ("ss", "shape_512", "shape_1024", "tex_1024"):
        ext = getattr(pipe, f"image_cond_model_{k}", None)
        if ext is not None:
            ext.cpu()


_SPARSE_PROJ_PATCHED = False


def _install_sparse_proj_patch() -> None:
    """
    Exact O(K) sparse back-projection for 1024/1536 cascade stages:
    Projects ONLY the K <= 49,152 occupied sparse voxel coordinates instead of
    materializing all 96^3 = 884,736 empty-air voxels (saves ~19.7 GiB VRAM and 18x projection compute,
    with 1e-7 float32 bit-identical output).
    """
    global _SPARSE_PROJ_PATCHED
    if _SPARSE_PROJ_PATCHED:
        return

    from pixal3d.modules.sparse import SparseTensor

    def _coords_to_sparse_pts(coords: torch.Tensor, grid_res: int, device: torch.device) -> torch.Tensor:
        denom = float(max(1, grid_res - 1))
        fx = -1.0 + 2.0 * coords[:, 1].to(device=device, dtype=torch.float32) / denom
        fy = -1.0 + 2.0 * coords[:, 2].to(device=device, dtype=torch.float32) / denom
        fz = -1.0 + 2.0 * coords[:, 3].to(device=device, dtype=torch.float32) / denom
        return torch.stack((fx, -fz, fy), dim=-1)

    @torch.no_grad()
    def _fast_single_get_proj_cond_shape(
        self: Any,
        image_cond_model: Any,
        image: list,
        coords: torch.Tensor,
        camera_angle_x: float = 0.8575560450553894,
        distance: float = 2.0,
        mesh_scale: float = 1.0,
        grid_resolution_override: Optional[int] = None,
    ) -> dict:
        device = self.device
        if self.low_vram:
            image_cond_model.to(device)

        grid_res = int(grid_resolution_override) if grid_resolution_override is not None else int(image_cond_model.grid_resolution)
        sparse_pts = _coords_to_sparse_pts(coords, grid_res, device)
        orig_pts = image_cond_model.proj_grid._buffers["grid_points"]
        image_cond_model.proj_grid._buffers["grid_points"] = sparse_pts
        try:
            cam_angle = torch.tensor([camera_angle_x], device=device, dtype=torch.float32)
            dist_tensor = torch.tensor([distance], device=device, dtype=torch.float32)
            scale_tensor = torch.tensor([mesh_scale], device=device, dtype=torch.float32)
            z_global, z_proj = image_cond_model(
                image, camera_angle_x=cam_angle, distance=dist_tensor, mesh_scale=scale_tensor
            )
        finally:
            image_cond_model.proj_grid._buffers["grid_points"] = orig_pts

        z_proj_sparse = z_proj.reshape(coords.shape[0], -1)
        z_proj_st = SparseTensor(feats=z_proj_sparse, coords=coords)
        if self.low_vram:
            image_cond_model.cpu()
        return {
            "cond": {"global": z_global, "proj": z_proj_st},
            "neg_cond": {
                "global": torch.zeros_like(z_global),
                "proj": SparseTensor(feats=torch.zeros_like(z_proj_sparse), coords=coords),
            },
        }

    @torch.no_grad()
    def _fast_mv_get_proj_cond_shape(
        self: Any,
        image_cond_model: Any,
        image: Any,
        coords: torch.Tensor,
        camera_angle_x: Any = None,
        distance: Any = None,
        mesh_scale: Any = 1.0,
        grid_resolution_override: Optional[int] = None,
    ) -> dict:
        views = self._views_of(image)
        device = self.device
        if self.low_vram:
            image_cond_model.to(device)

        grid_res = int(grid_resolution_override) if grid_resolution_override is not None else int(image_cond_model.grid_resolution)
        sparse_pts = _coords_to_sparse_pts(coords, grid_res, device)
        orig_pts = image_cond_model.proj_grid._buffers["grid_points"]
        image_cond_model.proj_grid._buffers["grid_points"] = sparse_pts
        try:
            z_global, z_proj = self._run_extractor(
                image_cond_model, views, camera_angle_x, distance, mesh_scale
            )
        finally:
            image_cond_model.proj_grid._buffers["grid_points"] = orig_pts

        z_proj_sparse = z_proj.reshape(coords.shape[0], -1)
        z_proj_st = SparseTensor(feats=z_proj_sparse, coords=coords)
        if self.low_vram:
            image_cond_model.cpu()
        return {
            "cond": {"global": z_global, "proj": z_proj_st},
            "neg_cond": {
                "global": torch.zeros_like(z_global),
                "proj": SparseTensor(feats=torch.zeros_like(z_proj_sparse), coords=coords),
            },
        }

    Pixal3DImageTo3DPipeline.get_proj_cond_shape = _fast_single_get_proj_cond_shape
    Pixal3DMVImageTo3DPipeline.get_proj_cond_shape = _fast_mv_get_proj_cond_shape
    _SPARSE_PROJ_PATCHED = True
    print("[pixal3d] Installed exact O(K) sparse voxel back-projection patch (saves ~19.7 GiB VRAM)", flush=True)


_SAFE_DECODE_PATCHED = False


def _install_safe_decode_patch() -> None:
    """Offload flow transformers & image encoders to CPU before decode_latent so CuMesh fill_holes & 4K export never OOM on 32 GB GPUs (especially 4-view MV)."""
    global _SAFE_DECODE_PATCHED
    if _SAFE_DECODE_PATCHED:
        return

    orig_decode_latent = Pixal3DImageTo3DPipeline.decode_latent

    def _safe_decode_latent(self, shape_slat, tex_slat, resolution: int):
        if not getattr(self, "low_vram", False) and torch.cuda.is_available():
            offloaded = []
            try:
                for name, mod in getattr(self, "models", {}).items():
                    if name in ("shape_slat_decoder", "tex_slat_decoder"):
                        continue
                    if mod is not None and hasattr(mod, "cpu"):
                        mod.cpu()
                        offloaded.append(name)
                _offload_cond_extractors(self)
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                print(
                    f"[pixal3d] Offloaded {len(offloaded)} flow models + encoders before decode_latent (res={resolution})",
                    flush=True,
                )
            except Exception as exc:
                print(f"[pixal3d] Pre-decode offload notice: {exc}", flush=True)
        res = orig_decode_latent(self, shape_slat, tex_slat, resolution)
        if not getattr(self, "low_vram", False) and torch.cuda.is_available():
            try:
                for name in ("shape_slat_decoder", "tex_slat_decoder"):
                    mod = getattr(self, "models", {}).get(name)
                    if mod is not None and hasattr(mod, "cpu"):
                        mod.cpu()
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass
        return res

    Pixal3DImageTo3DPipeline.decode_latent = _safe_decode_latent
    _SAFE_DECODE_PATCHED = True
    print("[pixal3d] Installed pre-decode VRAM offload patch (prevents 4-view CuMesh OOM)", flush=True)


def _restore_pipeline_to_gpu(pipe: Any) -> None:
    if pipe is None or getattr(pipe, "low_vram", True) or not torch.cuda.is_available():
        return
    try:
        pipe.cuda()
        for k in ("ss", "shape_512", "shape_1024", "tex_1024"):
            ext = getattr(pipe, f"image_cond_model_{k}", None)
            if ext is not None:
                ext.cuda()
    except Exception as exc:
        print(f"[pixal3d] Pipeline GPU restore notice: {exc}", flush=True)


def _use_low_vram() -> bool:
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    force_low = os.environ.get("PIXAL3D_LOW_VRAM", "0") == "1"
    return force_low or (vram_gb < 29.0)


def get_single_pipeline() -> Pixal3DImageTo3DPipeline:
    global _SINGLE_PIPE, _MV_PIPE, _ACTIVE_GPU_MODE, _BOOT_METRICS
    low_vram = _use_low_vram()
    _install_sparse_proj_patch()
    _install_safe_decode_patch()

    # Offload MV pipeline from GPU if active so both never collide in 32 GB VRAM
    if _MV_PIPE is not None and _ACTIVE_GPU_MODE == "mv":
        _MV_PIPE.cpu()
        _offload_cond_extractors(_MV_PIPE)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    if _SINGLE_PIPE is None:
        t0 = time.time()
        _install_noop_rembg_patch()
        model_dir = _resolve_model_dir()
        warm_dirs = [model_dir]
        if os.path.isdir(DINOV3_LOCAL_DIR):
            warm_dirs.append(DINOV3_LOCAL_DIR)
        if os.path.isdir(MOGE2_LOCAL_DIR):
            warm_dirs.append(MOGE2_LOCAL_DIR)
        warm_stats = _warm_dir_to_ram(warm_dirs, skip_mv=True)

        t_load = time.time()
        pipe = Pixal3DImageTo3DPipeline.from_pretrained(model_dir)
        _attach_cond_extractors(pipe, is_mv=False, use_low_vram=low_vram)
        pipe.low_vram = low_vram
        if low_vram:
            pipe._device = torch.device("cuda")
        else:
            pipe.cuda()
        _SINGLE_PIPE = pipe
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
        _BOOT_METRICS = {
            "warm_read": warm_stats,
            "from_pretrained_sec": round(time.time() - t_load, 2),
            "pipeline_boot_sec": round(time.time() - t0, 2),
            "low_vram": low_vram,
            "vram_gb": round(vram_gb, 1),
        }
        print(f"[pixal3d] Single-view pipeline ready in {_BOOT_METRICS['pipeline_boot_sec']}s (low_vram={low_vram})", flush=True)
    elif not low_vram and _ACTIVE_GPU_MODE != "single":
        _SINGLE_PIPE.cuda()
        for k in ("ss", "shape_512", "shape_1024", "tex_1024"):
            getattr(_SINGLE_PIPE, f"image_cond_model_{k}").cuda()

    _ACTIVE_GPU_MODE = "single"
    return _SINGLE_PIPE


def get_mv_pipeline() -> Pixal3DMVImageTo3DPipeline:
    global _SINGLE_PIPE, _MV_PIPE, _ACTIVE_GPU_MODE
    low_vram = _use_low_vram()
    _install_sparse_proj_patch()
    _install_safe_decode_patch()

    if _SINGLE_PIPE is not None and _ACTIVE_GPU_MODE == "single":
        _SINGLE_PIPE.cpu()
        _offload_cond_extractors(_SINGLE_PIPE)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    if _MV_PIPE is None:
        _install_noop_rembg_patch()
        model_dir = _resolve_model_dir()
        t0 = time.time()
        pipe = Pixal3DMVImageTo3DPipeline.from_pretrained(model_dir, "pipeline_mv.json")
        _attach_cond_extractors(pipe, is_mv=True, use_low_vram=low_vram)
        pipe.low_vram = low_vram
        if low_vram:
            pipe._device = torch.device("cuda")
        else:
            pipe.cuda()
        _MV_PIPE = pipe
        print(f"[pixal3d] Multi-view pipeline ready in {time.time() - t0:.1f}s (low_vram={low_vram})", flush=True)
    elif not low_vram and _ACTIVE_GPU_MODE != "mv":
        _MV_PIPE.cuda()
        for k in ("ss", "shape_512", "shape_1024", "tex_1024"):
            getattr(_MV_PIPE, f"image_cond_model_{k}").cuda()

    _ACTIVE_GPU_MODE = "mv"
    return _MV_PIPE


def _estimate_camera_params(pil_rgba: Image.Image, manual_fov: float = -1.0) -> Dict[str, float]:
    global _MOGE_MODEL
    mesh_scale = 1.0
    image_resolution = 512
    extend_pixel = 0

    def _dist_from_fov(cam_angle_x: float) -> float:
        focal_len = 16.0 / math.tan(cam_angle_x / 2.0)
        f_pixels = focal_len * image_resolution / 32.0
        # grid_point [-1, 0, 0] rotated by [[1,0,0],[0,0,-1],[0,1,0]] / 2 = [-0.5, 0, 0]
        xw, yw = -0.5 / mesh_scale, 0.0
        x_ndc = (0.0 - extend_pixel) - (image_resolution / 2.0)
        return float(f_pixels * xw / x_ndc - yw)

    if manual_fov > 0:
        cam_angle_x = float(manual_fov)
    else:
        from moge.model.v2 import MoGeModel

        if _MOGE_MODEL is None:
            moge_pt = os.path.join(MOGE2_LOCAL_DIR, "model.pt")
            moge_src = moge_pt if os.path.isfile(moge_pt) else MOGE2_MODEL_ID
            _MOGE_MODEL = MoGeModel.from_pretrained(moge_src).eval()
        _MOGE_MODEL.to("cuda")
        rgb = pil_rgba.convert("RGB")
        w, _ = rgb.size
        img_np = np.array(rgb).astype(np.float32) / 255.0
        img_t = torch.from_numpy(img_np).permute(2, 0, 1).to("cuda")
        with torch.no_grad():
            out = _MOGE_MODEL.infer(img_t)
        intrinsics = out["intrinsics"].squeeze().cpu().numpy()
        fx = float(intrinsics[0, 0]) * w
        cam_angle_x = 2.0 * math.atan(w / (2.0 * fx))
        _MOGE_MODEL.cpu()
        torch.cuda.empty_cache()

    return {
        "camera_angle_x": cam_angle_x,
        "distance": _dist_from_fov(cam_angle_x),
        "mesh_scale": mesh_scale,
    }


def load_input_image(image_input: str) -> Image.Image:
    if not image_input or not isinstance(image_input, str):
        raise ValueError("Missing required image URL or base64 data URI")
    if image_input.startswith(("http://", "https://")):
        resp = requests.get(image_input, timeout=45)
        resp.raise_for_status()
        raw_bytes = resp.content
    elif image_input.startswith("data:"):
        _, b64_part = image_input.split(",", 1)
        raw_bytes = base64.b64decode(b64_part)
    else:
        raw_bytes = base64.b64decode(image_input)

    img = Image.open(io.BytesIO(raw_bytes))
    img.load()
    return img.convert("RGBA")


def _to_cond_tensor(image: Image.Image, image_size: int) -> torch.Tensor:
    im = image.convert("RGBA").resize((image_size, image_size), Image.Resampling.LANCZOS)
    alpha = torch.tensor(np.array(im.getchannel(3)), dtype=torch.float32) / 255.0
    rgb = torch.tensor(np.array(im.convert("RGB")), dtype=torch.float32).permute(2, 0, 1) / 255.0
    return rgb * alpha.unsqueeze(0)


def _prepare_aligned_hi_rgba(raw_img: Image.Image, target_res: int = 2048) -> Optional[Image.Image]:
    """
    Produces a high-resolution (2048x2048) unpremultiplied RGBA crop aligned 1:1 in NDC space
    with Pixal3DImageTo3DPipeline.preprocess_image's exact alpha>0.8 bounding box.
    """
    try:
        rgba = raw_img.convert("RGBA")
        w_orig, h_orig = rgba.size
        max_size = max(w_orig, h_orig)
        if max_size < 32:
            return None
        scale = min(1.0, 1024.0 / float(max_size))
        im1024 = (
            rgba.resize((int(w_orig * scale), int(h_orig * scale)), Image.Resampling.LANCZOS)
            if scale < 1.0
            else rgba
        )
        alpha1024 = np.array(im1024)[:, :, 3]
        fg = np.argwhere(alpha1024 > 0.8 * 255)
        if fg.size == 0:
            return None
        bx0, by0 = int(np.min(fg[:, 1])), int(np.min(fg[:, 0]))
        bx1, by1 = int(np.max(fg[:, 1])), int(np.max(fg[:, 0]))
        cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
        size1024 = int(max(bx1 - bx0, by1 - by0) * 1.1)
        half1024 = size1024 // 2
        if half1024 <= 4:
            return None
        left_hi = int(round((cx - half1024) / scale))
        top_hi = int(round((cy - half1024) / scale))
        right_hi = int(round((cx + half1024) / scale))
        bottom_hi = int(round((cy + half1024) / scale))
        cropped = rgba.crop((left_hi, top_hi, right_hi, bottom_hi))
        return cropped.resize((target_res, target_res), Image.Resampling.LANCZOS)
    except Exception as exc:
        print(f"[pixal3d] Warning: _prepare_aligned_hi_rgba skipped: {exc}", flush=True)
        return None


def _smoothstep_tensor(edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
    t = ((x - edge0) / max(1e-6, edge1 - edge0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@torch.no_grad()
def _enhance_front_texture_gpu(
    glb: Any,
    hi_rgba: Optional[Image.Image],
    camera_params: Optional[Dict[str, float]],
) -> None:
    """
    Projects sharp 2K photographic detail (eyes, pupils, sclera, teeth, fine outfit patterns)
    onto camera-visible front surfaces with Z-buffer occlusion, soft depth-shadow penumbra,
    global 3D albedo white-balance harmonization, and smooth grazing-angle feathering.
    """
    if hi_rgba is None or not camera_params:
        return
    try:
        import cv2
        import nvdiffrast.torch as dr
        import torch.nn.functional as F

        vis = getattr(glb, "visual", None)
        mat = getattr(vis, "material", None)
        base_pil = getattr(mat, "baseColorTexture", None)
        uv_np = getattr(vis, "uv", None)
        if base_pil is None or uv_np is None:
            return

        t0 = time.time()
        proj_res = 2048
        rgba_im = hi_rgba.convert("RGBA").resize((proj_res, proj_res), Image.Resampling.LANCZOS)
        rgba_np = np.array(rgba_im, dtype=np.float32) / 255.0
        photo_rgb = torch.from_numpy(rgba_np[..., :3]).permute(2, 0, 1).unsqueeze(0).cuda()
        alpha_t = torch.from_numpy(rgba_np[..., 3]).unsqueeze(0).unsqueeze(0).cuda()

        eroded_a = alpha_t
        for _ in range(4):
            eroded_a = -F.max_pool2d(-eroded_a, kernel_size=3, stride=1, padding=1)

        # Post-PIXAL3D_GLB_ROT vertices are (-mx, my, -mz) relative to Pixal3D mesh space
        verts = torch.from_numpy(np.asarray(glb.vertices, dtype=np.float32)).cuda()
        nrms = torch.from_numpy(np.asarray(glb.vertex_normals, dtype=np.float32)).cuda()
        faces = torch.from_numpy(np.asarray(glb.faces, dtype=np.int32)).cuda()
        uvs = torch.from_numpy(np.asarray(uv_np, dtype=np.float32)).cuda()

        mx, my, mz = -verts[:, 0], verts[:, 1], -verts[:, 2]
        nx, ny, nz = -nrms[:, 0], nrms[:, 1], -nrms[:, 2]

        cam_angle_x = float(camera_params["camera_angle_x"])
        cam_dist = float(camera_params["distance"])
        tan_half = math.tan(cam_angle_x / 2.0)

        depth = (cam_dist - mz).clamp(min=0.05)
        u_cam = 0.5 + mx / (2.0 * depth * tan_half)
        v_cam = 0.5 - my / (2.0 * depth * tan_half)

        near = max(0.05, cam_dist - 0.85)
        far = cam_dist + 0.85
        z_ndc = 2.0 * (depth - near) / (far - near) - 1.0
        cam_clip = (
            torch.stack(
                [(u_cam * 2.0 - 1.0) * depth, (v_cam * 2.0 - 1.0) * depth, z_ndc * depth, depth],
                dim=-1,
            )
            .unsqueeze(0)
            .contiguous()
        )

        ctx = dr.RasterizeCudaContext()
        rast_cam, _ = dr.rasterize(ctx, cam_clip, faces, [proj_res, proj_res])
        cam_hit = rast_cam[0, ..., 3] > 0
        zbuf = dr.interpolate(depth.unsqueeze(0).unsqueeze(-1).contiguous(), rast_cam, faces)[0][0, ..., 0]

        z_min_src = torch.where(cam_hit, zbuf, torch.full_like(zbuf, 1e9)).unsqueeze(0).unsqueeze(0)
        z_max_src = torch.where(cam_hit, zbuf, torch.full_like(zbuf, -1e9)).unsqueeze(0).unsqueeze(0)
        z_min = -F.max_pool2d(-z_min_src, kernel_size=3, stride=1, padding=1)
        z_max = F.max_pool2d(z_max_src, kernel_size=3, stride=1, padding=1)
        jump = torch.where(z_max > -1e8, (z_max - z_min).clamp(min=0.0), torch.zeros_like(z_min))
        smooth_edge_w = 1.0 - _smoothstep_tensor(0.012, 0.032, jump)
        for _ in range(5):
            smooth_edge_w = F.avg_pool2d(smooth_edge_w, kernel_size=3, stride=1, padding=1)

        base_np = np.array(base_pil.convert("RGBA"), dtype=np.uint8)
        tex_h, tex_w = base_np.shape[:2]

        # o_voxel flipped uv_v = 1 - out_uv_v for trimesh GLB export, so 1 - uv_v matches row 0 at top
        uv_u = uvs[:, 0:1]
        uv_v_row = 1.0 - uvs[:, 1:2]
        uv_clip = (
            torch.cat([uv_u * 2.0 - 1.0, uv_v_row * 2.0 - 1.0, torch.zeros_like(uv_u), torch.ones_like(uv_u)], dim=-1)
            .unsqueeze(0)
            .contiguous()
        )

        rast_uv = torch.zeros((1, tex_h, tex_w, 4), device="cuda", dtype=torch.float32)
        for i in range(0, faces.shape[0], 100000):
            rc, _ = dr.rasterize(ctx, uv_clip, faces[i : i + 100000], [tex_h, tex_w])
            mc = rc[..., 3:4] > 0
            rc[..., 3:4] += i
            rast_uv = torch.where(mc, rc, rast_uv)
        uv_mask = rast_uv[0, ..., 3] > 0

        v_attrs = torch.stack([mx, my, mz, nx, ny, nz], dim=-1).unsqueeze(0).contiguous()
        interp_all = dr.interpolate(v_attrs, rast_uv, faces)[0][0]
        valid = interp_all[uv_mask]

        pmx, pmy, pmz = valid[:, 0], valid[:, 1], valid[:, 2]
        p_nrm = F.normalize(valid[:, 3:6], dim=-1)
        ray_dir = F.normalize(torch.stack([-pmx, -pmy, cam_dist - pmz], dim=-1), dim=-1)
        cos_theta = (p_nrm * ray_dir).sum(dim=-1)

        front_cand = cos_theta > 0.25
        if int(front_cand.sum().item()) < 64:
            return

        p_depth = (cam_dist - pmz[front_cand]).clamp(min=0.05)
        pu = 0.5 + pmx[front_cand] / (2.0 * p_depth * tan_half)
        pv = 0.5 - pmy[front_cand] / (2.0 * p_depth * tan_half)
        grid = torch.stack([pu * 2.0 - 1.0, pv * 2.0 - 1.0], dim=-1).view(1, -1, 1, 2)

        packed_2d = torch.cat([photo_rgb, eroded_a, smooth_edge_w], dim=1)
        sampled = F.grid_sample(packed_2d, grid, mode="bilinear", align_corners=False, padding_mode="border")[0, :, :, 0].T
        sampled_zmin = F.grid_sample(z_min, grid, mode="nearest", align_corners=False, padding_mode="border")[0, 0, :, 0]

        s_rgb = sampled[:, :3].clamp(0.0, 1.0)
        s_era = sampled[:, 3]
        s_ew = sampled[:, 4]

        z_diff = p_depth - sampled_zmin
        w_vis = torch.where(z_diff > 0.011, torch.zeros_like(z_diff), 1.0 - _smoothstep_tensor(0.004, 0.011, z_diff))
        w_alpha = _smoothstep_tensor(0.45, 0.95, s_era)
        w_ang = _smoothstep_tensor(0.25, 0.62, cos_theta[front_cand])
        in_bounds = (pu > 0.002) & (pu < 0.998) & (pv > 0.002) & (pv < 0.998)
        w = torch.where(in_bounds, w_ang * w_alpha * s_ew * w_vis * 0.96, torch.zeros_like(w_ang))

        base_rgb = torch.from_numpy(base_np[..., :3]).float().cuda() / 255.0
        valid_base = base_rgb[uv_mask]

        strong = w > 0.75
        if int(strong.sum().item()) > 500:
            mean_photo = s_rgb[strong].mean(dim=0)
            mean_base = valid_base[front_cand][strong].mean(dim=0).clamp(min=0.05)
            gain = (mean_photo / mean_base).clamp(0.82, 1.22)
            base_rgb = (base_rgb * gain).clamp(0.0, 1.0)
            valid_base = base_rgb[uv_mask]

        cand_base = valid_base[front_cand]
        valid_base[front_cand] = cand_base * (1.0 - w.unsqueeze(-1)) + s_rgb * w.unsqueeze(-1)
        base_rgb[uv_mask] = valid_base

        out_rgb_u8 = np.clip(base_rgb.cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
        mask_inv = (~uv_mask.cpu().numpy()).astype(np.uint8)
        out_rgb_u8 = cv2.inpaint(out_rgb_u8, mask_inv, 3, cv2.INPAINT_TELEA)
        mat.baseColorTexture = Image.fromarray(np.concatenate([out_rgb_u8, base_np[..., 3:4]], axis=-1))
        print(
            f"[pixal3d] Enhanced front 4K texture ({int((w > 0.05).sum().item())} texels) in {time.time() - t0:.2f}s",
            flush=True,
        )
    except Exception as exc:
        print(f"[pixal3d] Warning: _enhance_front_texture_gpu skipped: {exc}", flush=True)


def _build_mv_bundle(rgba_views: List[Image.Image], transforms_override: Optional[List[Any]] = None) -> Dict[str, Any]:
    v_count = len(rgba_views)
    if transforms_override and len(transforms_override) >= v_count:
        mats = transforms_override[:v_count]
    elif v_count == 2:
        # Front (0 deg) + Back (180 deg)
        mats = [CANONICAL_TRANSFORMS_4[0], CANONICAL_TRANSFORMS_4[2]]
    elif v_count == 3:
        mats = [CANONICAL_TRANSFORMS_4[0], CANONICAL_TRANSFORMS_4[1], CANONICAL_TRANSFORMS_4[3]]
    else:
        mats = CANONICAL_TRANSFORMS_4[:v_count]

    transform_matrix = torch.tensor(mats, dtype=torch.float32)[None]
    camera_angle_x = torch.tensor([CANONICAL_CAMERA_ANGLE_X] * v_count, dtype=torch.float32)[None]
    camera_distance = torch.norm(transform_matrix[:, :, :3, 3], dim=-1)
    images = {
        sz: torch.stack([_to_cond_tensor(im, sz) for im in rgba_views], dim=0)[None]
        for sz in (512, 1024)
    }
    return {
        "images": images,
        "camera_angle_x": camera_angle_x,
        "camera_distance": camera_distance,
        "transform_matrix": transform_matrix,
        "mesh_scale": 1.0,
        "view_names": [f"view_{i}" for i in range(v_count)],
    }


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "cuda_error_out_of_memory" in msg
        or ("cumesh" in msg and "error code: 2" in msg)
    )


def _preclean_and_seal_raw_mesh(vertices: torch.Tensor, faces: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Clean duplicate/non-manifold faces and seal open boundary holes before solid remeshing."""
    try:
        import cumesh

        v_in = vertices.cuda().float().contiguous()
        f_in = faces.cuda().int().contiguous()
        cm = cumesh.CuMesh()
        cm.init(v_in, f_in)
        orig_f = int(cm.num_faces)
        for max_perim in (0.06, 0.25):
            cm.remove_duplicate_faces()
            cm.repair_non_manifold_edges()
            cm.remove_small_connected_components(1e-4)
            cm.fill_holes(max_hole_perimeter=max_perim)
        cm.unify_face_orientations()
        v_out, f_out = cm.read()
        if v_out.shape[0] > 0 and f_out.shape[0] > 0:
            print(f"[pixal3d] Pre-cleaned raw mesh: {orig_f} -> {int(f_out.shape[0])} faces", flush=True)
            return v_out, f_out
    except Exception as exc:
        print(f"[pixal3d] Pre-clean skipped ({exc}); using raw mesh", flush=True)
    return vertices, faces


_SOLID_REMESH_PATCHED = False


def _install_solid_remesh_patch() -> None:
    """Replace narrow-band UDF remeshing with solid flood-filled SDF Dual Contouring to eliminate micro-tunnels and hollow double walls."""
    global _SOLID_REMESH_PATCHED
    if _SOLID_REMESH_PATCHED or os.environ.get("DISABLE_SOLID_REMESH", "0") == "1":
        return

    import cumesh
    import cumesh.remeshing as remesh_mod
    import torch.nn.functional as F
    from scipy import ndimage

    orig_remesh_dc = remesh_mod.remesh_narrow_band_dc

    def _solid_watertight_remesh_dc(
        vertices: torch.Tensor,
        faces: torch.Tensor,
        center: torch.Tensor,
        scale: float,
        resolution: int,
        band: float = 2.8,
        project_back: float = 0.9,
        verbose: bool = False,
        bvh=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t0 = time.time()
        try:
            device = vertices.device
            if bvh is None:
                bvh = cumesh.cuBVH(vertices, faces)

            R = 256
            pad_vox = 8
            grid_extent = float(scale) * (R - 1) / float(R - 2 * pad_vox)
            step = grid_extent / float(R - 1)
            grid_origin = center.to(device=device, dtype=torch.float32) - 0.5 * grid_extent

            r_close_vox = max(1.8, min(3.5, float(band)))
            r_close = r_close_vox * step

            lin = torch.linspace(0.0, grid_extent, R, device=device, dtype=torch.float32)
            yy, zz = torch.meshgrid(lin, lin, indexing="ij")
            yy_flat = yy.reshape(-1)
            zz_flat = zz.reshape(-1)
            slice_pts = R * R

            shell_u8 = torch.zeros((R, R, R), dtype=torch.uint8, device=device)
            x_chunk = 16
            for x0 in range(0, R, x_chunk):
                x1 = min(R, x0 + x_chunk)
                nx = x1 - x0
                xs = lin[x0:x1].repeat_interleave(slice_pts)
                ys = yy_flat.repeat(nx)
                zs = zz_flat.repeat(nx)
                pts = torch.stack([xs, ys, zs], dim=-1) + grid_origin
                d = bvh.unsigned_distance(pts)[0]
                shell_u8[x0:x1] = (d <= r_close).reshape(nx, R, R).to(torch.uint8)

            def _enclose6_gpu(m: torch.Tensor) -> torch.Tensor:
                h = torch.cummax(m, dim=0).values
                h = h + torch.cummax(m.flip(0), dim=0).values.flip(0)
                h = h + torch.cummax(m, dim=1).values
                h = h + torch.cummax(m.flip(1), dim=1).values.flip(1)
                h = h + torch.cummax(m, dim=2).values
                h = h + torch.cummax(m.flip(2), dim=2).values.flip(2)
                return (h == 6).to(torch.uint8)

            def _morph_close_gpu(m: torch.Tensor, radius: int = 5) -> torch.Tensor:
                x = m.float().unsqueeze(0).unsqueeze(0)
                for _ in range(radius):
                    x = F.max_pool3d(x, kernel_size=3, stride=1, padding=1)
                for _ in range(radius):
                    x = -F.max_pool3d(-x, kernel_size=3, stride=1, padding=1)
                return (x[0, 0] > 0.5).to(torch.uint8)

            # 1. 6-ray enclosure fills the core interior even if the raw shell has wide gaps/open base
            solid_u8 = torch.maximum(shell_u8, _enclose6_gpu(shell_u8))
            del shell_u8
            # 2. Gentle GPU 3D morphological closing (r=2 vox) seals micro-pinholes without bridging facial features (eyes/nose)
            solid_u8 = _morph_close_gpu(solid_u8, radius=2)
            # 3. Second 6-ray pass closes any remaining pockets behind sealed slits
            solid_u8 = torch.maximum(solid_u8, _enclose6_gpu(solid_u8))

            # Guarantee exterior air connects cleanly around all 6 boundary faces
            solid_u8[:2, :, :] = 0
            solid_u8[-2:, :, :] = 0
            solid_u8[:, :2, :] = 0
            solid_u8[:, -2:, :] = 0
            solid_u8[:, :, :2] = 0
            solid_u8[:, :, -2:] = 0

            solid_np = solid_u8.cpu().numpy().astype(bool)
            del solid_u8

            # 4. 6-connected exterior flood-fill: everything unreachable from outside becomes 100% solid interior
            air_labels, _ = ndimage.label(~solid_np)
            ext_label = int(air_labels[0, 0, 0])
            filled_np = air_labels != ext_label
            del air_labels, solid_np

            total_solid = int(filled_np.sum())
            if total_solid < 100:
                print("[pixal3d] Solid remesh: empty voxel fill, falling back to original DC", flush=True)
                return orig_remesh_dc(
                    vertices, faces, center, scale, resolution,
                    band=band, project_back=project_back, verbose=verbose, bvh=bvh,
                )

            # Drop tiny floating debris islands (< 0.5% of main solid volume)
            solid_labels, n_solid = ndimage.label(filled_np)
            if n_solid > 1:
                counts = np.bincount(solid_labels.ravel())
                counts[0] = 0
                max_cnt = int(counts.max())
                keep_mask = counts >= max(32, int(max_cnt * 0.005))
                keep_mask[0] = False
                filled_np = keep_mask[solid_labels]
            del solid_labels

            # Smooth Euclidean Signed Distance Field (<0 inside solid, >0 outside air)
            edt_out = ndimage.distance_transform_edt(~filled_np).astype(np.float32)
            edt_in = ndimage.distance_transform_edt(filled_np).astype(np.float32)
            undo_vox = r_close_vox * 0.85
            sdf_vox = np.where(filled_np, -edt_in + 0.5, edt_out - 0.5) + undo_vox
            del edt_out, edt_in, filled_np
            sdf_vox = ndimage.gaussian_filter(sdf_vox, sigma=0.5)
            sdf_world = (sdf_vox * step).astype(np.float32)
            del sdf_vox

            # grid_sample expects (1, 1, D=Z, H=Y, W=X) with grid coords in (x, y, z)
            sdf_tex = (
                torch.from_numpy(sdf_world)
                .permute(2, 1, 0)
                .contiguous()
                .unsqueeze(0)
                .unsqueeze(0)
                .to(device=device)
            )
            del sdf_world

            def _sample_sdf(pts_xyz: torch.Tensor) -> torch.Tensor:
                norm = ((pts_xyz - grid_origin) / grid_extent) * 2.0 - 1.0
                n = pts_xyz.shape[0]
                out = torch.empty((n,), dtype=torch.float32, device=device)
                chunk = 2_000_000
                for s in range(0, n, chunk):
                    e = min(n, s + chunk)
                    g = norm[s:e].view(1, 1, 1, e - s, 3)
                    out[s:e] = F.grid_sample(
                        sdf_tex, g, mode="bilinear", padding_mode="border", align_corners=True
                    ).view(-1)
                return out

            # Cap DC grid at 512^3 (0.2% resolution, 4x faster, then distance-gated project_back restores 1024^3 crispness)
            dc_res = 512 if int(resolution) >= 512 else int(resolution)
            base_res = dc_res
            while base_res > 32 and base_res % 2 == 0:
                base_res //= 2

            OFFSETS = torch.tensor(
                [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
                dtype=torch.int32,
                device=device,
            )
            edge_neighbor_voxel_offset = torch.tensor(
                [
                    [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
                    [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
                    [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
                ],
                dtype=torch.int32,
                device=device,
            ).unsqueeze(0)
            quad_split_1_n = torch.tensor([0, 1, 2, 0, 2, 3], dtype=torch.long, device=device)
            quad_split_1_p = torch.tensor([0, 2, 1, 0, 3, 2], dtype=torch.long, device=device)
            quad_split_2_n = torch.tensor([0, 1, 3, 3, 1, 2], dtype=torch.long, device=device)
            quad_split_2_p = torch.tensor([0, 3, 1, 3, 2, 1], dtype=torch.long, device=device)

            coords = torch.stack(
                torch.meshgrid(
                    torch.arange(base_res, device=device),
                    torch.arange(base_res, device=device),
                    torch.arange(base_res, device=device),
                    indexing="ij",
                ),
                dim=-1,
            ).int().reshape(-1, 3)

            while True:
                cell_size = float(scale) / float(base_res)
                pts = ((coords.float() + 0.5) / float(base_res) - 0.5) * float(scale) + center.to(device)
                dists = torch.abs(_sample_sdf(pts))
                coords = coords[dists < 0.95 * cell_size]
                if base_res >= dc_res:
                    break
                base_res *= 2
                coords = (coords * 2).unsqueeze(1) + OFFSETS.unsqueeze(0)
                coords = coords.reshape(-1, 3)

            Nvox = int(coords.shape[0])
            if Nvox == 0:
                print("[pixal3d] Solid remesh: 0 active voxels, falling back to original DC", flush=True)
                return orig_remesh_dc(
                    vertices, faces, center, scale, resolution,
                    band=band, project_back=project_back, verbose=verbose, bvh=bvh,
                )

            hashmap_vox = remesh_mod._init_hashmap(dc_res, 2 * Nvox, device)
            cumesh._C.hashmap_insert_3d_idx_as_val_cuda(
                *hashmap_vox,
                torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=1),
                dc_res, dc_res, dc_res,
            )

            coords = coords.contiguous()
            grid_verts = cumesh._C.get_sparse_voxel_grid_active_vertices(
                *hashmap_vox, coords, dc_res, dc_res, dc_res
            )
            Nvert = int(grid_verts.shape[0])
            pts_vert = (grid_verts.float() / float(dc_res) - 0.5) * float(scale) + center.to(device)
            distances_vert = _sample_sdf(pts_vert)
            del sdf_tex

            hashmap_vert = remesh_mod._init_hashmap(dc_res + 1, 2 * Nvert, device)
            cumesh._C.hashmap_insert_3d_idx_as_val_cuda(
                *hashmap_vert,
                torch.cat([torch.zeros_like(grid_verts[:, :1]), grid_verts], dim=1),
                dc_res + 1, dc_res + 1, dc_res + 1,
            )

            dual_verts, intersected = cumesh._C.simple_dual_contour(
                *hashmap_vert, coords, distances_vert, dc_res + 1, dc_res + 1, dc_res + 1
            )

            edge_neighbor_voxel = coords.reshape(Nvox, 1, 1, 3) + edge_neighbor_voxel_offset
            connected_voxel = edge_neighbor_voxel[intersected != 0]
            intersected = intersected[intersected != 0]
            M = int(connected_voxel.shape[0])
            connected_voxel_hash_key = torch.cat(
                [torch.zeros((M * 4, 1), dtype=torch.int, device=device), connected_voxel.reshape(-1, 3)],
                dim=1,
            )
            connected_voxel_indices = cumesh._C.hashmap_lookup_3d_cuda(
                *hashmap_vox, connected_voxel_hash_key, dc_res, dc_res, dc_res
            ).reshape(M, 4).int()
            connected_voxel_valid = (connected_voxel_indices != 0xFFFFFFFF).all(dim=1)
            quad_indices = connected_voxel_indices[connected_voxel_valid].int()
            intersected_dir = intersected[connected_voxel_valid].int()

            unique_verts = torch.unique(quad_indices.reshape(-1))
            dual_verts = dual_verts[unique_verts]
            vert_map = torch.zeros((Nvox,), dtype=torch.int32, device=device)
            vert_map[unique_verts] = torch.arange(unique_verts.shape[0], dtype=torch.int32, device=device)
            quad_indices = vert_map[quad_indices]

            mesh_vertices = (dual_verts / float(dc_res) - 0.5) * float(scale) + center.to(device)
            attempt_0 = torch.where(
                (intersected_dir == 1).unsqueeze(1),
                quad_indices[:, quad_split_1_p],
                quad_indices[:, quad_split_1_n],
            )
            n0 = torch.cross(
                mesh_vertices[attempt_0[:, 1]] - mesh_vertices[attempt_0[:, 0]],
                mesh_vertices[attempt_0[:, 2]] - mesh_vertices[attempt_0[:, 0]],
                dim=1,
            )
            n1 = torch.cross(
                mesh_vertices[attempt_0[:, 2]] - mesh_vertices[attempt_0[:, 1]],
                mesh_vertices[attempt_0[:, 3]] - mesh_vertices[attempt_0[:, 1]],
                dim=1,
            )
            align0 = (n0 * n1).sum(dim=1).abs()

            attempt_1 = torch.where(
                (intersected_dir == 1).unsqueeze(1),
                quad_indices[:, quad_split_2_p],
                quad_indices[:, quad_split_2_n],
            )
            n0 = torch.cross(
                mesh_vertices[attempt_1[:, 1]] - mesh_vertices[attempt_1[:, 0]],
                mesh_vertices[attempt_1[:, 2]] - mesh_vertices[attempt_1[:, 0]],
                dim=1,
            )
            n1 = torch.cross(
                mesh_vertices[attempt_1[:, 2]] - mesh_vertices[attempt_1[:, 1]],
                mesh_vertices[attempt_1[:, 3]] - mesh_vertices[attempt_1[:, 1]],
                dim=1,
            )
            align1 = (n0 * n1).sum(dim=1).abs()
            mesh_triangles = torch.where((align0 > align1).unsqueeze(1), attempt_0, attempt_1).reshape(-1, 3)

            # Distance-gated projection: snap real geometry back to crisp 1024^3 surface, keep sealed pinhole caps smooth
            if project_back > 0:
                dist_orig, face_id, uvw = bvh.unsigned_distance(mesh_vertices, return_uvw=True)
                orig_tri_verts = vertices[faces[face_id.long()]]
                projected_verts = (orig_tri_verts * uvw.unsqueeze(-1)).sum(dim=1)
                blend = (1.0 - (dist_orig / (3.0 * step)).clamp(0.0, 1.0)).unsqueeze(-1)
                mesh_vertices = mesh_vertices - (float(project_back) * blend) * (mesh_vertices - projected_verts)

            print(
                f"[pixal3d] Solid watertight remesh ({R}^3 closing r={r_close_vox:.1f} -> {dc_res}^3 DC): "
                f"{int(mesh_vertices.shape[0])} verts, {int(mesh_triangles.shape[0])} faces in {time.time() - t0:.2f}s",
                flush=True,
            )
            return mesh_vertices.float().contiguous(), mesh_triangles.int().contiguous()
        except Exception as exc:
            print(f"[pixal3d] Solid remesh failed ({type(exc).__name__}: {exc}); falling back to original DC", flush=True)
            return orig_remesh_dc(
                vertices, faces, center, scale, resolution,
                band=band, project_back=project_back, verbose=verbose, bvh=bvh,
            )

    remesh_mod.remesh_narrow_band_dc = _solid_watertight_remesh_dc
    _SOLID_REMESH_PATCHED = True
    print("[pixal3d] Installed solid watertight flood-fill SDF remesher (eliminates pinholes & inner cavity)", flush=True)


def export_glb_file(
    mesh: Any,
    grid_size: Any,
    attr_layout: Any,
    out_path: str,
    decimation_target: int,
    texture_size: int,
    remesh: bool,
    remesh_band: float,
    remesh_project: float,
    active_pipe: Any = None,
    front_hi_rgba: Optional[Image.Image] = None,
    front_camera_params: Optional[Dict[str, float]] = None,
) -> int:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    _install_solid_remesh_patch()

    def _run_to_glb(dec: int, tex: int) -> Any:
        # Pass ORIGINAL raw mesh.vertices/faces so BVH only contains occupied attr_volume triangles (no white/grey empty-voxel fill_holes patches!)
        return o_voxel.postprocess.to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=attr_layout,
            grid_size=grid_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=dec,
            texture_size=tex,
            remesh=remesh,
            remesh_band=remesh_band,
            remesh_project=remesh_project,
            use_tqdm=False,
        )

    try:
        glb = _run_to_glb(decimation_target, texture_size)
    except Exception as exc:
        if not _is_cuda_oom(exc):
            raise
        print(
            f"[pixal3d] CUDA/CuMesh OOM during GLB bake ({type(exc).__name__}): freeing pipeline VRAM and retrying...",
            flush=True,
        )
        should_restore = active_pipe is not None and not getattr(active_pipe, "low_vram", True)
        if active_pipe is not None:
            active_pipe.cpu()
            _offload_cond_extractors(active_pipe)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        try:
            try:
                glb = _run_to_glb(decimation_target, texture_size)
            except Exception as exc2:
                if not _is_cuda_oom(exc2):
                    raise
                safe_dec = min(decimation_target, 200_000)
                safe_tex = min(texture_size, 2048)
                print(
                    f"[pixal3d] Second OOM during GLB bake; retrying with decimation={safe_dec}, tex={safe_tex}...",
                    flush=True,
                )
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                glb = _run_to_glb(safe_dec, safe_tex)
        finally:
            if should_restore and active_pipe is not None:
                active_pipe.cuda()
                for k in ("ss", "shape_512", "shape_1024", "tex_1024"):
                    ext = getattr(active_pipe, f"image_cond_model_{k}", None)
                    if ext is not None:
                        ext.cuda()

    glb.apply_transform(PIXAL3D_GLB_ROT)
    if front_hi_rgba is not None and front_camera_params is not None:
        _enhance_front_texture_gpu(glb, front_hi_rgba, front_camera_params)
    glb.export(out_path, extension_webp=True)
    return os.path.getsize(out_path)


def upload_glb_direct(glb_path: str, upload_url: str, public_glb_url: Optional[str] = None) -> str:
    with open(glb_path, "rb") as fh:
        payload = fh.read()

    last_err: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            resp = requests.put(
                upload_url,
                data=payload,
                headers={"Content-Type": "model/gltf-binary"},
                timeout=90,
            )
            resp.raise_for_status()
            try:
                j = resp.json()
                if isinstance(j, dict) and isinstance(j.get("downloadUrl"), str) and j["downloadUrl"]:
                    return j["downloadUrl"]
            except Exception:
                pass
            if public_glb_url:
                return public_glb_url
            return upload_url.split("?", 1)[0]
        except Exception as exc:
            last_err = exc
            print(f"[pixal3d] Direct GLB upload attempt {attempt}/3 failed: {exc}", flush=True)
            time.sleep(1.5 * attempt)

    raise RuntimeError(f"Direct GLB upload failed after 3 attempts: {last_err}")


def encode_glb_inline(
    mesh: Any,
    grid_size: Any,
    attr_layout: Any,
    workdir: str,
    decimation_target: int,
    texture_size: int,
    remesh: bool,
    remesh_band: float,
    remesh_project: float,
    active_pipe: Any = None,
    front_hi_rgba: Optional[Image.Image] = None,
    front_camera_params: Optional[Dict[str, float]] = None,
) -> Tuple[str, int, int, int, int]:
    attempts = [
        (decimation_target, texture_size),
        (min(decimation_target, 160_000), min(texture_size, 2048)),
        (min(decimation_target, 120_000), min(texture_size, 1024)),
    ]
    last_gz = b""
    last_raw_size = 0
    used_dec = decimation_target
    used_tex = texture_size

    for idx, (dec, tex) in enumerate(attempts):
        glb_path = os.path.join(workdir, f"model_{idx}.glb")
        raw_size = export_glb_file(
            mesh,
            grid_size,
            attr_layout,
            glb_path,
            dec,
            tex,
            remesh,
            remesh_band,
            remesh_project,
            active_pipe=active_pipe,
            front_hi_rgba=front_hi_rgba,
            front_camera_params=front_camera_params,
        )
        with open(glb_path, "rb") as f:
            gz_bytes = gzip.compress(f.read(), compresslevel=6)
        last_gz = gz_bytes
        last_raw_size = raw_size
        used_dec = dec
        used_tex = tex
        if len(gz_bytes) <= MAX_INLINE_GZIP_BYTES:
            break

    return (
        base64.b64encode(last_gz).decode("ascii"),
        last_raw_size,
        len(last_gz),
        used_dec,
        used_tex,
    )


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    global _JOBS_SERVED
    t_start = time.time()
    inp = job.get("input") or {}
    job_id = job.get("id") or uuid.uuid4().hex
    _JOBS_SERVED += 1
    is_first_job = _JOBS_SERVED == 1

    if inp.get("warmup_only"):
        get_single_pipeline()
        return {
            "ok": True,
            "engine": "pixal3d",
            "warmed": True,
            "is_first_job": is_first_job,
            "boot_metrics": _BOOT_METRICS,
            "elapsed_sec": round(time.time() - t_start, 2),
        }

    pipeline_type = str(inp.get("pipeline_type") or "1536_cascade")
    if pipeline_type not in VALID_PIPELINE_TYPES:
        pipeline_type = "1536_cascade"

    randomize_seed = bool(inp.get("randomize_seed", True))
    seed = random.randint(0, 2**31 - 1) if randomize_seed or inp.get("seed") is None else int(inp["seed"])
    texture_size = max(512, min(4096, int(inp.get("texture_size", 4096))))
    decimation_target = max(50_000, min(1_000_000, int(inp.get("decimation_target", 450_000))))
    upload_url = str(inp.get("upload_url") or "").strip()
    public_glb_url = str(inp.get("public_glb_url") or "").strip() or None
    remesh = bool(inp.get("remesh", True))
    remesh_band = float(inp.get("remesh_band", 2.0))
    remesh_project = float(inp.get("remesh_project", 0.95))
    manual_fov = float(inp.get("manual_fov", -1.0))
    max_num_tokens = int(inp.get("max_num_tokens", 49152))

    steps_default = int(inp.get("steps", 12))
    ss_params = {"steps": steps_default, "guidance_strength": 7.5, "guidance_rescale": 0.7, "rescale_t": 5.0}
    shape_params = {"steps": steps_default, "guidance_strength": 7.5, "guidance_rescale": 0.5, "rescale_t": 3.0}
    tex_params = {"steps": steps_default, "guidance_strength": 1.0, "guidance_rescale": 0.0, "rescale_t": 3.0}
    if isinstance(inp.get("sparse_structure_sampler_params"), dict):
        ss_params.update(inp["sparse_structure_sampler_params"])
    if isinstance(inp.get("shape_slat_sampler_params"), dict):
        shape_params.update(inp["shape_slat_sampler_params"])
    if isinstance(inp.get("tex_slat_sampler_params"), dict):
        tex_params.update(inp["tex_slat_sampler_params"])

    views_input = inp.get("views")
    is_mv = isinstance(views_input, list) and len(views_input) >= 2

    workdir = tempfile.mkdtemp(prefix=f"pixal3d_{job_id}_")
    try:
        t_gen = time.time()
        torch.manual_seed(seed)

        front_hi_rgba: Optional[Image.Image] = None
        front_camera_params: Optional[Dict[str, float]] = None

        if is_mv:
            rgba_views = [load_input_image(v) for v in views_input[:4]]
            if bool(inp.get("enhance_front_texture_mv", False)):
                front_hi_rgba = rgba_views[0]
                front_camera_params = {
                    "camera_angle_x": CANONICAL_CAMERA_ANGLE_X,
                    "distance": CANONICAL_RADIUS,
                    "mesh_scale": 1.0,
                }
            mv_bundle = _build_mv_bundle(rgba_views, inp.get("transforms"))
            pipeline = get_mv_pipeline()
            try:
                with torch.inference_mode():
                    mesh_list, (_, _, grid_res) = pipeline.run_mv(
                        mv_bundle,
                        seed=seed,
                        sparse_structure_sampler_params=ss_params,
                        shape_slat_sampler_params=shape_params,
                        tex_slat_sampler_params=tex_params,
                        return_latent=True,
                        pipeline_type=pipeline_type,
                        max_num_tokens=max_num_tokens,
                    )
                    mesh = mesh_list[0]
            except Exception as exc:
                if not _is_cuda_oom(exc):
                    raise
                gc.collect()
                torch.cuda.empty_cache()
                pipeline.low_vram = True
                pipeline.cpu()
                _offload_cond_extractors(pipeline)
                pipeline._device = torch.device("cuda")
                torch.cuda.empty_cache()
                with torch.inference_mode():
                    mesh_list, (_, _, grid_res) = pipeline.run_mv(
                        mv_bundle,
                        seed=seed,
                        sparse_structure_sampler_params=ss_params,
                        shape_slat_sampler_params=shape_params,
                        tex_slat_sampler_params=tex_params,
                        return_latent=True,
                        pipeline_type=pipeline_type,
                        max_num_tokens=max_num_tokens,
                    )
                    mesh = mesh_list[0]
        else:
            raw_img = load_input_image(inp.get("image", ""))
            pipeline = get_single_pipeline()
            img_prep = pipeline.preprocess_image(raw_img)
            camera_params = _estimate_camera_params(img_prep, manual_fov=manual_fov)
            if bool(inp.get("enhance_front_texture", True)):
                front_hi_rgba = _prepare_aligned_hi_rgba(raw_img, target_res=2048)
                front_camera_params = camera_params
            try:
                with torch.inference_mode():
                    mesh_list, (_, _, grid_res) = pipeline.run(
                        img_prep,
                        camera_params=camera_params,
                        seed=seed,
                        sparse_structure_sampler_params=ss_params,
                        shape_slat_sampler_params=shape_params,
                        tex_slat_sampler_params=tex_params,
                        preprocess_image=False,
                        return_latent=True,
                        pipeline_type=pipeline_type,
                        max_num_tokens=max_num_tokens,
                    )
                    mesh = mesh_list[0]
            except Exception as exc:
                if not _is_cuda_oom(exc):
                    raise
                gc.collect()
                torch.cuda.empty_cache()
                pipeline.low_vram = True
                pipeline.cpu()
                _offload_cond_extractors(pipeline)
                pipeline._device = torch.device("cuda")
                torch.cuda.empty_cache()
                with torch.inference_mode():
                    mesh_list, (_, _, grid_res) = pipeline.run(
                        img_prep,
                        camera_params=camera_params,
                        seed=seed,
                        sparse_structure_sampler_params=ss_params,
                        shape_slat_sampler_params=shape_params,
                        tex_slat_sampler_params=tex_params,
                        preprocess_image=False,
                        return_latent=True,
                        pipeline_type=pipeline_type,
                        max_num_tokens=max_num_tokens,
                    )
                    mesh = mesh_list[0]

        gen_sec = round(time.time() - t_gen, 2)
        t_exp = time.time()

        if upload_url:
            glb_path = os.path.join(workdir, "model_hq.glb")
            raw_size = export_glb_file(
                mesh,
                grid_res,
                pipeline.pbr_attr_layout,
                glb_path,
                decimation_target,
                texture_size,
                remesh,
                remesh_band,
                remesh_project,
                active_pipe=pipeline,
                front_hi_rgba=front_hi_rgba,
                front_camera_params=front_camera_params,
            )
            t_up = time.time()
            try:
                final_glb_url = upload_glb_direct(glb_path, upload_url, public_glb_url)
                return {
                    "glb_url": final_glb_url,
                    "engine": "pixal3d_mv" if is_mv else "pixal3d",
                    "seed": seed,
                    "pipeline_type": pipeline_type,
                    "glb_bytes": raw_size,
                    "decimation_target": decimation_target,
                    "texture_size": texture_size,
                    "gen_sec": gen_sec,
                    "export_sec": round(t_up - t_exp, 2),
                    "upload_sec": round(time.time() - t_up, 2),
                    "total_sec": round(time.time() - t_start, 2),
                    "is_first_job": is_first_job,
                    "boot_metrics": _BOOT_METRICS,
                }
            except Exception as up_err:
                print(f"[pixal3d] Warning: direct upload failed, falling back to inline gzip: {up_err}", flush=True)

        glb_gz_b64, raw_size, gz_size, used_dec, used_tex = encode_glb_inline(
            mesh,
            grid_res,
            pipeline.pbr_attr_layout,
            workdir,
            decimation_target,
            texture_size,
            remesh,
            remesh_band,
            remesh_project,
            active_pipe=pipeline,
            front_hi_rgba=front_hi_rgba,
            front_camera_params=front_camera_params,
        )
        return {
            "glb_gz_base64": glb_gz_b64,
            "engine": "pixal3d_mv" if is_mv else "pixal3d",
            "seed": seed,
            "pipeline_type": pipeline_type,
            "glb_bytes": raw_size,
            "gz_bytes": gz_size,
            "decimation_target": used_dec,
            "texture_size": used_tex,
            "gen_sec": gen_sec,
            "export_sec": round(time.time() - t_exp, 2),
            "total_sec": round(time.time() - t_start, 2),
            "is_first_job": is_first_job,
            "boot_metrics": _BOOT_METRICS,
        }
    finally:
        try:
            del mesh_list
            del mesh
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        try:
            if "pipeline" in locals() and pipeline is not None:
                _restore_pipeline_to_gpu(pipeline)
        except Exception:
            pass
        try:
            import shutil

            shutil.rmtree(workdir, ignore_errors=True)
        except Exception:
            pass


if __name__ == "__main__":
    if os.environ.get("PRELOAD_MODEL_ON_BOOT", "1") == "1":
        get_single_pipeline()
    runpod.serverless.start({"handler": handler})
