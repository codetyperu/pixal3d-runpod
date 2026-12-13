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
BAKED_AUTOTUNE_CACHE = os.environ.get("BAKED_AUTOTUNE_CACHE", "/app/flex_gemm_autotune.json")
RUNTIME_AUTOTUNE_CACHE = "/tmp/flex_gemm_autotune.json"
_AUTOTUNE_SEEDED = False
if os.path.isfile(BAKED_AUTOTUNE_CACHE) and os.path.getsize(BAKED_AUTOTUNE_CACHE) > 32:
    try:
        import shutil as _shutil

        if not os.path.isfile(RUNTIME_AUTOTUNE_CACHE):
            _shutil.copyfile(BAKED_AUTOTUNE_CACHE, RUNTIME_AUTOTUNE_CACHE)
        _AUTOTUNE_SEEDED = True
    except OSError as _seed_err:
        print(f"[pixal3d] Warning: could not seed autotune cache: {_seed_err}", flush=True)
os.environ["FLEX_GEMM_AUTOTUNE_CACHE_PATH"] = RUNTIME_AUTOTUNE_CACHE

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

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

MODEL_ID = os.environ.get("PIXAL3D_MODEL_ID", "TencentARC/Pixal3D")
DINOV3_LOCAL_DIR = os.environ.get("DINOV3_LOCAL_DIR", "/opt/models/dinov3")
DINOV3_MODEL_ID = os.environ.get("DINOV3_MODEL_ID", "camenduru/dinov3-vitl16-pretrain-lvd1689m")
MOGE2_LOCAL_DIR = os.environ.get("MOGE2_LOCAL_DIR", "/opt/models/moge2")
MOGE2_MODEL_ID = os.environ.get("MOGE2_MODEL_ID", "Ruicheng/moge-2-vitl")
VALID_PIPELINE_TYPES = {"1024_cascade", "1536_cascade"}
MAX_INLINE_GZIP_BYTES = int(os.environ.get("MAX_INLINE_GZIP_BYTES", str(6_500_000)))
WARM_READ_WORKERS = max(1, min(24, int(os.environ.get("WARM_READ_WORKERS", "12"))))
PRELOAD_PIPELINE_MODE = os.environ.get("PRELOAD_PIPELINE_MODE", "single").strip().lower()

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


def _warm_dir_to_ram(dirs: List[str], skip_mv: bool = True, only_mv: bool = False) -> Dict[str, Any]:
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
                if only_mv and "flow_" in fname and "_mv." not in fname:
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


def _has_alpha_cutout(img: Image.Image) -> bool:
    """Returns True if image already carries a meaningful transparent background (>2% pixels)."""
    if img.mode not in ("RGBA", "LA") and "transparency" not in img.info:
        return False
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[2] < 4:
        return False
    return float((arr[:, :, 3] < 240).mean()) > 0.02


def _protect_uniform_bg_cutout_np(rgb_u8: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    """Protect white/light line-art interiors from BiRefNet dropout on uniform backdrops."""
    from scipy import ndimage

    out = mask_u8.copy()
    h, w = out.shape
    if h < 16 or w < 16:
        return out

    inset = min(8, max(2, int(round(min(h, w) * 0.004))))
    border_samples = np.concatenate(
        [
            rgb_u8[0, :],
            rgb_u8[-1, :],
            rgb_u8[:, 0],
            rgb_u8[:, -1],
            rgb_u8[inset, :],
            rgb_u8[-1 - inset, :],
        ],
        axis=0,
    )
    bg_rgb = np.median(border_samples.astype(np.int16), axis=0)
    border_diff = np.max(np.abs(border_samples.astype(np.int16) - bg_rgb), axis=-1)
    if float((border_diff <= 24).mean()) < 0.85:
        return out

    bg_diff = np.max(np.abs(rgb_u8.astype(np.int16) - bg_rgb), axis=-1)
    max_nb = ndimage.maximum_filter(rgb_u8.astype(np.int16), size=(3, 3, 1))
    min_nb = ndimage.minimum_filter(rgb_u8.astype(np.int16), size=(3, 3, 1))
    grad = np.max(max_nb - min_nb, axis=-1)

    ink_or_fg = (mask_u8 >= 128) | (bg_diff >= 42) | ((bg_diff >= 20) & (grad >= 22))
    lbl_ink, n_ink = ndimage.label(ink_or_fg, structure=np.ones((3, 3), dtype=bool))
    if n_ink > 0:
        has_solid = ndimage.maximum((mask_u8 >= 128).astype(np.uint8), lbl_ink, index=np.arange(1, n_ink + 1))
        keep_lut = np.zeros(n_ink + 1, dtype=bool)
        keep_lut[1:] = np.asarray(has_solid, dtype=np.int32) > 0
        ink_or_fg = keep_lut[lbl_ink]

    r_close = max(2, min(5, int(round(min(h, w) * 0.002))))
    closed_barrier = ndimage.binary_closing(ink_or_fg, structure=np.ones((2 * r_close + 1, 2 * r_close + 1), dtype=bool))

    passable = (~closed_barrier) & (bg_diff <= 22)
    lbl_bg, _ = ndimage.label(passable)
    border_ids = np.unique(np.concatenate([lbl_bg[0, :], lbl_bg[-1, :], lbl_bg[:, 0], lbl_bg[:, -1]]))
    border_ids = border_ids[border_ids > 0]
    outside_air = np.isin(lbl_bg, border_ids)

    fg_region = ndimage.binary_dilation(~outside_air, iterations=2)
    touches_outside = ndimage.binary_dilation(outside_air, iterations=1) & (~outside_air)
    restore_ink = ink_or_fg & (bg_diff >= 28) & fg_region & ((mask_u8 < 128) | (~touches_outside))
    out[restore_ink] = 255
    fg_area = max(1, int((~outside_air).sum()))
    min_hole_area = max(160, int(round(fg_area * 0.0008)))

    holes = (~outside_air) & (out < 180)
    lbl_h, num_h = ndimage.label(holes)
    if num_h > 0:
        counts = np.bincount(lbl_h.ravel())
        for hid in range(1, num_h + 1):
            area = int(counts[hid])
            if area == 0:
                continue
            comp = lbl_h == hid
            mean_a = float(out[comp].mean())
            min_a = int(out[comp].min())
            bg_close = float((bg_diff[comp] <= 18).mean())
            bg_far = float((bg_diff[comp] >= 42).mean())
            wall = ndimage.binary_dilation(comp, iterations=1) & (~comp)
            wall_dark = float((bg_diff[wall] >= 28).mean()) if wall.any() else 0.0
            is_genuine = (
                area >= min_hole_area
                and mean_a <= 52.0
                and min_a <= 16
                and bg_close >= 0.94
                and bg_far < 0.02
                and wall_dark >= 0.80
            )
            if not is_genuine:
                out[comp] = 255

    return out


class _LazyBiRefNetRembg:
    """Zero-boot-cost passthrough for pre-cut RGBA inputs with lazy ZhengPeng7/BiRefNet fallback for opaque images."""

    def __init__(self, *args, **kwargs):
        self._model = None

    def to(self, device):
        return self

    def cuda(self):
        return self

    def cpu(self):
        if self._model is not None:
            self._model.cpu()
        return self

    def __call__(self, image: Image.Image) -> Image.Image:
        if _has_alpha_cutout(image):
            return image.convert("RGBA")

        from transformers import AutoModelForImageSegmentation

        if self._model is None:
            print("[pixal3d] Opaque input lacks alpha — lazy-loading ZhengPeng7/BiRefNet...", flush=True)
            self._model = AutoModelForImageSegmentation.from_pretrained(
                "ZhengPeng7/BiRefNet",
                trust_remote_code=True,
            ).eval()

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        orig_w, orig_h = image.size
        rgb_1024 = image.convert("RGB").resize((1024, 1024), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb_1024, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(dev)
        try:
            self._model.to(dev)
            with torch.inference_mode():
                preds = self._model(x)[-1].sigmoid().detach().cpu()[0, 0].numpy()
        finally:
            self._model.cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        mask_u8 = np.clip(preds * 255.0, 0, 255).astype(np.uint8)
        mask_pil = Image.fromarray(mask_u8, mode="L").resize((orig_w, orig_h), Image.Resampling.BILINEAR)
        rgb_pil = image.convert("RGB")
        protected_u8 = _protect_uniform_bg_cutout_np(
            np.asarray(rgb_pil, dtype=np.uint8),
            np.asarray(mask_pil, dtype=np.uint8),
        )
        rgba = rgb_pil.convert("RGBA")
        rgba.putalpha(Image.fromarray(protected_u8, mode="L"))
        return rgba


_LAZY_REMBG_INSTANCE = _LazyBiRefNetRembg()


def _install_noop_rembg_patch() -> None:
    if os.environ.get("DISABLE_REMBG", "1") != "1":
        return

    for mod_name in ("pixal3d.pipelines.rembg", "trellis2.pipelines.rembg"):
        try:
            mod = __import__(mod_name, fromlist=["BiRefNet"])
            mod.BiRefNet = _LazyBiRefNetRembg
        except Exception:
            pass
    print("[pixal3d] Installed lazy BiRefNet rembg (fast external-alpha passthrough + opaque fallback)", flush=True)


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
            ext._is_tex_extractor = key == "tex_1024"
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

    _orig_mv_image_for = Pixal3DMVImageTo3DPipeline._image_for

    def _geom_safe_mv_image_for(views: dict, image_cond_model: Any) -> torch.Tensor:
        if not getattr(image_cond_model, "_is_tex_extractor", False) and "geom_images" in views:
            size = image_cond_model.image_size
            if size in views["geom_images"]:
                return views["geom_images"][size]
        return _orig_mv_image_for(views, image_cond_model)

    Pixal3DImageTo3DPipeline.get_proj_cond_shape = _fast_single_get_proj_cond_shape
    Pixal3DMVImageTo3DPipeline.get_proj_cond_shape = _fast_mv_get_proj_cond_shape
    Pixal3DMVImageTo3DPipeline._image_for = staticmethod(_geom_safe_mv_image_for)
    _SPARSE_PROJ_PATCHED = True
    print("[pixal3d] Installed exact O(K) sparse voxel back-projection patch (saves ~19.7 GiB VRAM)", flush=True)


_SAFE_DECODE_PATCHED = False
_SPARSE_CLEANUP_PATCHED = False


def _fill_2d_small_enclosed_holes(slc: np.ndarray, max_area: int) -> np.ndarray:
    from scipy import ndimage

    inv = ~slc
    lbl, num = ndimage.label(inv)
    if num <= 1:
        return slc
    border = np.unique(np.concatenate([lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]]))
    counts = np.bincount(lbl.ravel())
    counts[0] = max_area + 1
    counts[border] = max_area + 1
    fill_lbls = np.flatnonzero(counts <= max_area)
    if fill_lbls.size == 0:
        return slc
    return slc | np.isin(lbl, fill_lbls)


def _clean_occupancy_grid_3d(
    grid: np.ndarray,
    max_hole_area: int = 9,
    min_component_voxels: int = 8,
) -> Tuple[np.ndarray, int]:
    """
    Non-destructive 3-axis sparse occupancy cleanup (based on TRELLIS.2 sidecar
    Sparse Structure Cleanup `remove_small_holes`, extended across XY/XZ/YZ slices):
    - Prunes tiny disconnected 3D floating dust specks (< min_component_voxels)
    - Seals small enclosed 2D pinholes (<= max_hole_area) in surface caps/walls
      WITHOUT filling the hollow interior or bridging open gaps (eyelids/dreadlocks).
    """
    from scipy import ndimage

    out = grid.astype(bool, copy=True)
    if min_component_voxels > 1:
        lbl3, n3 = ndimage.label(out, structure=np.ones((3, 3, 3), dtype=bool))
        if n3 > 1:
            cnt = np.bincount(lbl3.ravel())
            cnt[0] = 0
            keep = np.flatnonzero(cnt >= min_component_voxels)
            if keep.size == 0:
                keep = np.array([int(cnt.argmax())])
            out = np.isin(lbl3, keep)

    before = int(out.sum())
    if max_hole_area > 0 and before > 0:
        acc = out.copy()
        for i in range(out.shape[0]):
            acc[i, :, :] |= _fill_2d_small_enclosed_holes(out[i, :, :], max_hole_area)
        for j in range(out.shape[1]):
            acc[:, j, :] |= _fill_2d_small_enclosed_holes(acc[:, j, :], max_hole_area)
        for k in range(out.shape[2]):
            acc[:, :, k] |= _fill_2d_small_enclosed_holes(acc[:, :, k], max_hole_area)
        out = acc

    if not out.any():
        return grid.astype(bool, copy=True), 0
    return out, int(out.sum()) - before


def _sanitize_cutout_rgba(raw_img: Image.Image) -> Image.Image:
    """
    Removes detached minor cutout islands (< 1.5% of the largest solid component at alpha >= 96),
    trims drifting halo wisps outside max(5, 0.0075 * max(H, W)) px, and de-halos semi-transparent
    rim RGB toward the nearest solid interior color so premultiplication never creates dark charcoal clouds.
    """
    from scipy import ndimage

    rgba = np.array(raw_img.convert("RGBA"), dtype=np.uint8)
    rgb = rgba[..., :3].copy()
    alpha = rgba[..., 3].copy()
    h, w = alpha.shape
    if h < 16 or w < 16 or int((alpha < 250).sum()) == 0:
        return raw_img

    core = alpha >= 96
    lbl, n_cc = ndimage.label(core, structure=np.ones((3, 3), dtype=bool))
    if n_cc == 0:
        return raw_img

    cnt = np.bincount(lbl.ravel())
    cnt[0] = 0
    max_c = int(cnt.max())
    if max_c <= 0:
        return raw_img

    min_keep = max(1, int(round(0.015 * float(max_c))))
    keep_lut = cnt >= min_keep
    keep_lut[0] = False
    kept_core = keep_lut[lbl]
    dropped_core = core & (~kept_core)

    d_keep = ndimage.distance_transform_edt(~kept_core).astype(np.float32)
    if dropped_core.any():
        d_drop = ndimage.distance_transform_edt(~dropped_core).astype(np.float32)
    else:
        d_drop = np.full_like(d_keep, 1e9)

    max_halo = max(5.0, 0.0075 * float(max(h, w)))
    killed = (alpha > 0) & ((d_drop < d_keep) | (d_keep > max_halo))
    if killed.any():
        alpha[killed] = 0

    rim = (alpha > 0) & (alpha < 160)
    solid = alpha >= 180
    if rim.any() and solid.any():
        _, nearest_idx = ndimage.distance_transform_edt(~solid, return_distances=True, return_indices=True)
        nearest_rgb = rgb[nearest_idx[0], nearest_idx[1]].astype(np.float32)
        rim_rgb = rgb[rim].astype(np.float32)
        w_dehalo = ((160.0 - alpha[rim].astype(np.float32)) / 160.0)[:, None] * 0.85
        dehaloed = rim_rgb * (1.0 - w_dehalo) + nearest_rgb[rim] * w_dehalo
        rgb[rim] = np.clip(np.rint(dehaloed), 0, 255).astype(np.uint8)

    out_rgba = np.dstack([rgb, alpha])
    return Image.fromarray(out_rgba, mode="RGBA")


def _build_strict_interior_silhouette_mask(
    alpha_u8: np.ndarray,
    alpha_thresh: int = 210,
) -> Tuple[np.ndarray, np.ndarray]:
    """Builds clean single-object 2D foreground mask (dropping tiny detached <1% smudges) + EDT."""
    from scipy import ndimage

    fg = alpha_u8 >= int(alpha_thresh)
    if not fg.any():
        return fg, np.zeros(alpha_u8.shape, dtype=np.float32)

    lbl, n_cc = ndimage.label(fg, structure=np.ones((3, 3), dtype=bool))
    if n_cc > 1:
        cnts = np.bincount(lbl.ravel())
        cnts[0] = 0
        min_area = max(1, int(round(0.01 * float(fg.sum()))))
        keep = cnts >= min_area
        keep[0] = False
        if not keep.any():
            keep[int(cnts.argmax())] = True
        fg = keep[lbl]

    edt = ndimage.distance_transform_edt(fg).astype(np.float32)
    return fg, edt


def _enforce_stage1_silhouette_solid(
    grid64: np.ndarray,
    alpha_512: np.ndarray,
    camera_params: Dict[str, float],
) -> Tuple[np.ndarray, int]:
    """
    Checks conservative strict interior (EDT >= 6 px on 512x512 alpha >= 210) against 64^3 Stage-1
    occupancy rays. Returns immediately untouched unless there is a contiguous missing interior
    dropout >= 16 px at 256x256 (e.g. hollow carved plate interiors), so normal 3D photos/models
    receive zero synthetic Stage-1 perturbation.
    """
    from scipy import ndimage, spatial

    out = grid64.astype(bool, copy=True)
    if out.shape != (64, 64, 64) or alpha_512 is None or alpha_512.shape != (512, 512):
        return out, 0

    fg_512, edt_512 = _build_strict_interior_silhouette_mask(alpha_512, alpha_thresh=210)
    interior_512 = edt_512 >= 6.0
    interior_256 = interior_512.reshape(256, 2, 256, 2).all(axis=(1, 3))
    if not interior_256.any():
        return out, 0

    cam_angle_x = float(camera_params["camera_angle_x"])
    cam_dist = float(camera_params["distance"])
    mesh_scale = max(1e-4, float(camera_params.get("mesh_scale", 1.0)))
    tan_half = math.tan(cam_angle_x / 2.0)

    ys, xs = np.nonzero(interior_256)
    u = (xs.astype(np.float32) + 0.5) / 256.0
    v = (ys.astype(np.float32) + 0.5) / 256.0

    iz_vals = np.arange(64, dtype=np.float32)
    mz_vals = (0.5 * (-1.0 + 2.0 * iz_vals / 63.0)) / mesh_scale
    depths = np.maximum(0.05, cam_dist - mz_vals)  # [64]

    # Exact ProjGrid mapping scaled back to [-0.5, 0.5]^3 voxel index [0..63]
    mx = (u[:, None] - 0.5) * 2.0 * depths[None, :] * tan_half * mesh_scale
    my = (0.5 - v[:, None]) * 2.0 * depths[None, :] * tan_half * mesh_scale
    ix = np.clip(np.rint(((2.0 * mx) + 1.0) * 0.5 * 63.0).astype(np.int32), 0, 63)
    iy = np.clip(np.rint(((2.0 * my) + 1.0) * 0.5 * 63.0).astype(np.int32), 0, 63)
    iz_grid = np.broadcast_to(np.arange(64, dtype=np.int32)[None, :], ix.shape)

    occ = out[ix, iy, iz_grid]  # [K, 64]
    hit_count = occ.sum(axis=1)
    uncov_ray = hit_count == 0
    if not uncov_ray.any():
        return out, 0

    uncov_256 = np.zeros((256, 256), dtype=bool)
    uncov_256[ys[uncov_ray], xs[uncov_ray]] = True
    lbl_u, n_u = ndimage.label(uncov_256, structure=np.ones((3, 3), dtype=bool))
    if n_u == 0:
        return out, 0
    cnt_u = np.bincount(lbl_u.ravel())
    cnt_u[0] = 0
    keep_u = cnt_u >= 16
    keep_u[0] = False
    if not keep_u.any():
        return out, 0

    # Filter out open outer-contour margin crescents (#198 top-of-hair backward spike):
    # components whose dilated ring mostly touches the non-interior exterior get dropped.
    for cid in range(1, n_u + 1):
        if not keep_u[cid]:
            continue
        comp_c = (lbl_u == cid)
        ring_c = ndimage.binary_dilation(comp_c, structure=np.ones((3, 3), dtype=bool)) & (~comp_c)
        outer_touch = int((ring_c & (~interior_256)).sum()) / max(1, int(ring_c.sum()))
        if outer_touch > 0.22:
            keep_u[cid] = False
    if not keep_u.any():
        return out, 0

    big_uncov_256 = keep_u[lbl_u]
    fill_sel = big_uncov_256[ys, xs] & uncov_ray
    if not fill_sel.any():
        return out, 0

    before_sum = int(out.sum())
    # Gather covered anchor rays across strict interior (plus EDT >= 3.0 rim if sparse)
    cov_pts_list: List[np.ndarray] = []
    cov_z_list: List[np.ndarray] = []

    cov_mask = hit_count > 0
    if cov_mask.any():
        occ_cov = occ[cov_mask]
        iz_front = 63 - np.argmax(occ_cov[:, ::-1], axis=1)
        iz_back = np.argmax(occ_cov, axis=1)
        cov_pts_list.append(np.stack([xs[cov_mask], ys[cov_mask]], axis=-1).astype(np.float32))
        cov_z_list.append((0.50 * iz_back + 0.50 * iz_front).astype(np.float32))

    rim_256 = (edt_512 >= 3.0).reshape(256, 2, 256, 2).all(axis=(1, 3)) & (~interior_256)
    if rim_256.any():
        ry, rx = np.nonzero(rim_256)
        ru = (rx.astype(np.float32) + 0.5) / 256.0
        rv = (ry.astype(np.float32) + 0.5) / 256.0
        rmx = (ru[:, None] - 0.5) * 2.0 * depths[None, :] * tan_half * mesh_scale
        rmy = (0.5 - rv[:, None]) * 2.0 * depths[None, :] * tan_half * mesh_scale
        rix = np.clip(np.rint(((2.0 * rmx) + 1.0) * 0.5 * 63.0).astype(np.int32), 0, 63)
        riy = np.clip(np.rint(((2.0 * rmy) + 1.0) * 0.5 * 63.0).astype(np.int32), 0, 63)
        riz = np.broadcast_to(np.arange(64, dtype=np.int32)[None, :], rix.shape)
        rocc = out[rix, riy, riz]
        rcov = rocc.sum(axis=1) > 0
        if rcov.any():
            rocc_c = rocc[rcov]
            rz_front = 63 - np.argmax(rocc_c[:, ::-1], axis=1)
            rz_back = np.argmax(rocc_c, axis=1)
            cov_pts_list.append(np.stack([rx[rcov], ry[rcov]], axis=-1).astype(np.float32))
            cov_z_list.append((0.50 * rz_back + 0.50 * rz_front).astype(np.float32))

    if cov_pts_list:
        pts_cov = np.concatenate(cov_pts_list, axis=0)
        iz_anchor = np.concatenate(cov_z_list, axis=0)
        pts_uncov = np.stack([xs[fill_sel], ys[fill_sel]], axis=-1).astype(np.float32)
        tree = spatial.cKDTree(pts_cov)
        k_nn = min(24, pts_cov.shape[0])
        dists, idxs = tree.query(pts_uncov, k=k_nn)
        if k_nn == 1:
            iz_fill = iz_anchor[idxs]
        else:
            w = 1.0 / np.maximum(dists.astype(np.float32), 1.0)
            w /= w.sum(axis=1, keepdims=True)
            iz_fill = (iz_anchor[idxs] * w).sum(axis=1)
    else:
        iz_fill = np.full(int(fill_sel.sum()), 31.5, dtype=np.float32)

    iz_c = np.clip(np.rint(iz_fill).astype(np.int32), 1, 62)
    fill_idx = np.flatnonzero(fill_sel)
    for d_off in (-1, 0, 1):
        zz = np.clip(iz_c + d_off, 0, 63)
        out[ix[fill_idx, zz], iy[fill_idx, zz], zz] = True

    # Only bridge nearby 3D islands when large interior dropouts were filled
    fg_256 = fg_512.reshape(256, 2, 256, 2).any(axis=(1, 3))
    lbl2d, n2d = ndimage.label(fg_256, structure=np.ones((3, 3), dtype=bool))
    single_2d_body = False
    if n2d == 1:
        single_2d_body = True
    elif n2d > 1:
        cnt2d = np.bincount(lbl2d.ravel())
        cnt2d[0] = 0
        single_2d_body = (int(cnt2d.max()) / max(1, int(fg_256.sum()))) >= 0.93

    lbl3, n3 = ndimage.label(out)
    if n3 > 1:
        cnt3 = np.bincount(lbl3.ravel())
        cnt3[0] = 0
        main_lbl = int(cnt3.argmax())
        main_pts = np.argwhere(lbl3 == main_lbl)
        tree_main = spatial.cKDTree(main_pts.astype(np.float32))
        for cid in range(1, n3 + 1):
            if cid == main_lbl or cnt3[cid] == 0:
                continue
            c_pts = np.argwhere(lbl3 == cid)
            dists, idxs = tree_main.query(c_pts.astype(np.float32), k=1)
            min_i = int(np.argmin(dists))
            if float(dists[min_i]) <= 8.5:
                p0 = c_pts[min_i].astype(np.float32)
                p1 = main_pts[int(idxs[min_i])].astype(np.float32)
                n_steps = max(2, int(math.ceil(float(dists[min_i]) * 2.0)))
                ts = np.linspace(0.0, 1.0, n_steps, dtype=np.float32)[:, None]
                seg = np.rint(p0[None, :] * (1.0 - ts) + p1[None, :] * ts).astype(np.int32)
                seg_mx = (-1.0 + 2.0 * seg[:, 0] / 63.0) * 0.5 / mesh_scale
                seg_my = (-1.0 + 2.0 * seg[:, 1] / 63.0) * 0.5 / mesh_scale
                seg_mz = (-1.0 + 2.0 * seg[:, 2] / 63.0) * 0.5 / mesh_scale
                seg_d = np.maximum(0.05, cam_dist - seg_mz)
                su = np.clip(np.rint((0.5 + seg_mx / (2.0 * seg_d * tan_half)) * 255.0).astype(np.int32), 0, 255)
                sv = np.clip(np.rint((0.5 - seg_my / (2.0 * seg_d * tan_half)) * 255.0).astype(np.int32), 0, 255)
                inside_fg = fg_256[sv, su]
                if inside_fg.all():
                    out[seg[:, 0], seg[:, 1], seg[:, 2]] = True

        if single_2d_body:
            lbl3_after, n3_after = ndimage.label(out)
            if n3_after > 1:
                cnt_after = np.bincount(lbl3_after.ravel())
                cnt_after[0] = 0
                keep_lbl = int(cnt_after.argmax())
                out = lbl3_after == keep_lbl

    return out, int(out.sum()) - before_sum


def _install_sparse_structure_cleanup_patch() -> None:
    """
    Patches Stage 1 (`sample_sparse_structure`, 64^3 -> 32^3) so enclosed pinholes in unseen
    areas (e.g. crown/back of hair) are closed AND every single-view foreground silhouette ray
    is guaranteed solid occupancy BEFORE shape & texture diffusion.
    """
    global _SPARSE_CLEANUP_PATCHED
    if _SPARSE_CLEANUP_PATCHED:
        return

    def _patched_sample_sparse_structure(
        self: Any,
        cond: dict,
        resolution: int,
        num_samples: int = 1,
        sampler_params: dict = {},
    ) -> torch.Tensor:
        flow_model = self.models["sparse_structure_flow_model"]
        reso = flow_model.resolution
        in_channels = flow_model.in_channels
        noise = torch.randn(num_samples, in_channels, reso, reso, reso).to(self.device)
        merged_params = {**self.sparse_structure_sampler_params, **(sampler_params or {})}
        if self.low_vram:
            flow_model.to(self.device)
        z_s = self.sparse_structure_sampler.sample(
            flow_model,
            noise,
            **cond,
            **merged_params,
            verbose=True,
            tqdm_desc="Sampling sparse structure (proj)",
        ).samples
        if self.low_vram:
            flow_model.cpu()

        decoder = self.models["sparse_structure_decoder"]
        if self.low_vram:
            decoder.to(self.device)
        decoded = decoder(z_s) > 0
        if self.low_vram:
            decoder.cpu()

        try:
            t0 = time.time()
            arr = decoded[:, 0].detach().cpu().numpy().astype(bool)
            before_vox = int(arr.sum())
            sil_ctx = getattr(self, "_silhouette_guard_ctx", None)
            sil_delta = 0
            for b in range(arr.shape[0]):
                cleaned_b, _ = _clean_occupancy_grid_3d(
                    arr[b], max_hole_area=9, min_component_voxels=8
                )
                if sil_ctx is not None and b == 0:
                    cleaned_b, d_sil = _enforce_stage1_silhouette_solid(
                        cleaned_b,
                        sil_ctx["alpha_512"],
                        sil_ctx["camera_params"],
                    )
                    sil_delta += d_sil
                arr[b] = cleaned_b
            delta_vox = int(arr.sum()) - before_vox
            decoded = torch.from_numpy(arr[:, None]).to(device=decoded.device, dtype=torch.bool)
            print(
                f"[pixal3d] Stage-1 3D sparse cleanup + silhouette solid clamp (64^3): "
                f"{delta_vox:+d} total ({sil_delta:+d} sil) voxels in {(time.time() - t0) * 1000:.1f}ms",
                flush=True,
            )
        except Exception as exc:
            print(f"[pixal3d] Stage-1 sparse cleanup notice: {exc}", flush=True)

        if resolution != decoded.shape[2]:
            ratio = decoded.shape[2] // resolution
            decoded = torch.nn.functional.max_pool3d(decoded.float(), ratio, ratio, 0) > 0.5
        coords = torch.argwhere(decoded)[:, [0, 2, 3, 4]].int()
        return coords

    Pixal3DImageTo3DPipeline.sample_sparse_structure = _patched_sample_sparse_structure
    _SPARSE_CLEANUP_PATCHED = True
    print("[pixal3d] Installed Stage-1 3-axis sparse structure pinhole cleanup patch", flush=True)


def _wrap_decoder_upsample_cleanup(pipe: Any) -> None:
    """Deprecated 2D-slice 96^3 token hole filler; CelloCut 512^3 solid DC handles hairline sealing without bridging facial creases."""
    return


def _install_safe_decode_patch() -> None:
    """Offload flow transformers & image encoders to CPU before decode_latent so CuMesh fill_holes & 4K export never OOM on 32 GB GPUs (especially 4-view MV)."""
    global _SAFE_DECODE_PATCHED
    if _SAFE_DECODE_PATCHED:
        return

    orig_decode_latent = Pixal3DImageTo3DPipeline.decode_latent

    # Case #146: raw 1536_cascade meshes carry ~10M faces; CuMesh fill_holes() can OOM
    # inside decode_latent. Wrap Mesh.fill_holes once so an OOM there degrades gracefully
    # (decimation + hole-filling on the decimated mesh happen later anyway).
    try:
        from pixal3d.representations.mesh.base import Mesh as _PixalMesh

        if not getattr(_PixalMesh, "_OOM_SAFE_FILL_HOLES_PATCHED", False):
            _orig_fill_holes = _PixalMesh.fill_holes

            def _oom_safe_fill_holes(self, *args, **kwargs):
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                try:
                    return _orig_fill_holes(self, *args, **kwargs)
                except Exception as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(
                        "[pixal3d] Mesh.fill_holes hit CUDA OOM on raw mesh; skipping fill_holes here "
                        "(decimation + hole-filling on the decimated mesh will still seal holes)",
                        flush=True,
                    )
                    return None

            _PixalMesh.fill_holes = _oom_safe_fill_holes
            _PixalMesh._OOM_SAFE_FILL_HOLES_PATCHED = True
            print("[pixal3d] Installed OOM-safe Mesh.fill_holes patch", flush=True)
    except Exception as exc:
        print(f"[pixal3d] Mesh.fill_holes OOM patch notice: {exc}", flush=True)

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
        # Seal residual micro-pinholes (up to ~1.6mm diameter, perimeter <= 5e-2) while VRAM is free
        try:
            import cumesh as _cm

            for m_obj in res:
                cm = _cm.CuMesh()
                cm.init(m_obj.vertices.cuda(), m_obj.faces.int().cuda())
                cm.fill_holes(max_hole_perimeter=5e-2)
                nv, nf = cm.read()
                m_obj.vertices = nv.to(m_obj.vertices.device)
                m_obj.faces = nf.to(m_obj.faces.device)
                del cm
        except Exception as exc:
            print(f"[pixal3d] Micro-pinhole seal notice: {exc}", flush=True)
        return res

    Pixal3DImageTo3DPipeline.decode_latent = _safe_decode_latent
    _SAFE_DECODE_PATCHED = True
    print("[pixal3d] Installed pre-decode VRAM offload + micro-pinhole seal patch", flush=True)


def _pipeline_has_cpu_weights(pipe: Any) -> bool:
    """True, если у пайплайна (не low_vram) часть весов осталась на CPU после неудачного job (OOM)."""
    try:
        for m in getattr(pipe, "models", {}).values():
            p = next(m.parameters(), None)
            if p is not None and p.device.type != "cuda":
                return True
        for k in ("ss", "shape_512", "shape_1024", "tex_1024"):
            ext = getattr(pipe, f"image_cond_model_{k}", None)
            if ext is None:
                continue
            p = next(ext.parameters(), None)
            if p is not None and p.device.type != "cuda":
                return True
    except Exception:
        return False
    return False


def _restore_pipeline_to_gpu(pipe: Any) -> None:
    if pipe is None or getattr(pipe, "low_vram", True) or not torch.cuda.is_available():
        return
    # После OOM видеопамять может быть занята хвостами: чистим и пробуем несколько раз,
    # иначе пайплайн остаётся наполовину на CPU и следующий job падает с device mismatch.
    for attempt in range(3):
        try:
            gc.collect()
            torch.cuda.empty_cache()
            pipe.cuda()
            for k in ("ss", "shape_512", "shape_1024", "tex_1024"):
                ext = getattr(pipe, f"image_cond_model_{k}", None)
                if ext is not None:
                    ext.cuda()
            if not _pipeline_has_cpu_weights(pipe):
                return
        except Exception as exc:
            print(f"[pixal3d] Pipeline GPU restore notice (attempt {attempt + 1}): {exc}", flush=True)
        time.sleep(1.0)


def _use_low_vram() -> bool:
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    force_low = os.environ.get("PIXAL3D_LOW_VRAM", "0") == "1"
    return force_low or (vram_gb < 29.0)


def get_single_pipeline() -> Pixal3DImageTo3DPipeline:
    global _SINGLE_PIPE, _MV_PIPE, _ACTIVE_GPU_MODE, _BOOT_METRICS
    low_vram = _use_low_vram()
    _install_sparse_proj_patch()
    _install_sparse_structure_cleanup_patch()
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
        _wrap_decoder_upsample_cleanup(pipe)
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

    elif not low_vram and _pipeline_has_cpu_weights(_SINGLE_PIPE):
        print("[pixal3d] Single pipeline had CPU weights after a failed job; restoring to GPU", flush=True)
        _restore_pipeline_to_gpu(_SINGLE_PIPE)

    _ACTIVE_GPU_MODE = "single"
    return _SINGLE_PIPE


def get_mv_pipeline() -> Pixal3DMVImageTo3DPipeline:
    global _SINGLE_PIPE, _MV_PIPE, _ACTIVE_GPU_MODE, _BOOT_METRICS
    low_vram = _use_low_vram()
    _install_sparse_proj_patch()
    _install_sparse_structure_cleanup_patch()
    _install_safe_decode_patch()

    if _SINGLE_PIPE is not None and _ACTIVE_GPU_MODE == "single":
        _SINGLE_PIPE.cpu()
        _offload_cond_extractors(_SINGLE_PIPE)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    if _MV_PIPE is None:
        t0 = time.time()
        _install_noop_rembg_patch()
        model_dir = _resolve_model_dir()
        warm_dirs = [model_dir]
        if os.path.isdir(DINOV3_LOCAL_DIR):
            warm_dirs.append(DINOV3_LOCAL_DIR)
        warm_stats = _warm_dir_to_ram(warm_dirs, skip_mv=False, only_mv=True)

        t_load = time.time()
        pipe = Pixal3DMVImageTo3DPipeline.from_pretrained(model_dir, "pipeline_mv.json")
        _wrap_decoder_upsample_cleanup(pipe)
        _attach_cond_extractors(pipe, is_mv=True, use_low_vram=low_vram)
        pipe.low_vram = low_vram
        if low_vram:
            pipe._device = torch.device("cuda")
        else:
            pipe.cuda()
        _MV_PIPE = pipe
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
        if not _BOOT_METRICS:
            _BOOT_METRICS = {
                "pipeline_mode": "mv",
                "warm_read": warm_stats,
                "from_pretrained_sec": round(time.time() - t_load, 2),
                "pipeline_boot_sec": round(time.time() - t0, 2),
                "low_vram": low_vram,
                "vram_gb": round(vram_gb, 1),
            }
        print(f"[pixal3d] Multi-view pipeline ready in {time.time() - t0:.1f}s (low_vram={low_vram})", flush=True)
    elif not low_vram and _ACTIVE_GPU_MODE != "mv":
        _MV_PIPE.cuda()
        for k in ("ss", "shape_512", "shape_1024", "tex_1024"):
            getattr(_MV_PIPE, f"image_cond_model_{k}").cuda()
    elif not low_vram and _pipeline_has_cpu_weights(_MV_PIPE):
        print("[pixal3d] MV pipeline had CPU weights after a failed job; restoring to GPU", flush=True)
        _restore_pipeline_to_gpu(_MV_PIPE)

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


def _strip_cast_ground_shadow_rgba(pil_im: Image.Image) -> Image.Image:
    """
    Universal lateral cast ground-shadow stripper (#274):
    Removes horizontal studio floor-shadow tongues extending out from a plinth/base/feet
    while strictly preserving physical grey/dark pedestals, rims, wheels, and feet.
    """
    try:
        from scipy import ndimage

        rgba = np.array(pil_im.convert("RGBA"), dtype=np.uint8)
        h, w = rgba.shape[:2]
        alpha = rgba[..., 3]
        fg_ys = np.where((alpha >= 96).any(axis=1))[0]
        if fg_ys.size == 0:
            return pil_im
        y_top = int(fg_ys[0])
        y_bot = int(fg_ys[-1])
        obj_h = y_bot - y_top + 1
        if obj_h < int(round(h * 0.15)):
            return pil_im

        max_seg_thick = max(14, int(round(obj_h * 0.115)))
        air_gap_req = max(14, int(round(obj_h * 0.018)))
        max_start_from_bot = max(16, int(round(obj_h * 0.14)))
        bridge_pinhole = 8

        rgb_i16 = rgba[..., :3].astype(np.int16)
        luma_all = (0.299 * rgb_i16[..., 0] + 0.587 * rgb_i16[..., 1] + 0.114 * rgb_i16[..., 2]).astype(np.float32)
        sat_all = (rgb_i16.max(axis=2) - rgb_i16.min(axis=2)).astype(np.int16)

        grad_all = np.zeros((h, w), dtype=np.int16)
        if h > 4 and w > 4:
            gx = np.abs(rgb_i16[1:-1, 2:] - rgb_i16[1:-1, :-2]).max(axis=2)
            gy = np.abs(rgb_i16[2:, 1:-1] - rgb_i16[:-2, 1:-1]).max(axis=2)
            interior_ok = (
                (alpha[1:-1, :-2] >= 160)
                & (alpha[1:-1, 2:] >= 160)
                & (alpha[:-2, 1:-1] >= 160)
                & (alpha[2:, 1:-1] >= 160)
            )
            grad_all[1:-1, 1:-1] = np.where(interior_ok, np.maximum(gx, gy), 0)

        is_shadow_col = np.zeros(w, dtype=bool)
        seg_y0 = np.full(w, -1, dtype=np.int32)
        seg_y1 = np.full(w, -1, dtype=np.int32)
        min_yb = max(0, y_bot - max_start_from_bot)
        fg24 = alpha >= 24

        for x in range(w):
            col_fg = fg24[:, x]
            cand = np.where(col_fg[min_yb : y_bot + 1])[0]
            if cand.size == 0:
                continue
            yb = min_yb + int(cand[-1])
            yt = yb
            air_run = 0
            aborted = False
            for y in range(yb - 1, -1, -1):
                if col_fg[y]:
                    if air_run <= bridge_pinhole:
                        yt = y
                        air_run = 0
                        if yb - yt + 1 > max_seg_thick:
                            aborted = True
                            break
                    else:
                        break
                else:
                    air_run += 1
                    if air_run >= air_gap_req:
                        break
            if aborted or air_run < air_gap_req or (yb - yt + 1) > max_seg_thick:
                continue

            sl_fg = col_fg[yt : yb + 1]
            n = int(sl_fg.sum())
            if n < 4:
                continue
            sl_luma = luma_all[yt : yb + 1, x][sl_fg]
            if bool((sl_luma < 85.0).any()):
                continue
            sl_grad = grad_all[yt : yb + 1, x][sl_fg].copy()
            if sl_grad.size > 4:
                sl_grad[:2] = 0
                sl_grad[-2:] = 0
            if int((sl_grad >= 30).sum()) > max(1, n // 33):
                continue
            sl_r = rgb_i16[yt : yb + 1, x, 0][sl_fg]
            sl_g = rgb_i16[yt : yb + 1, x, 1][sl_fg]
            sl_b = rgb_i16[yt : yb + 1, x, 2][sl_fg]
            sl_sat = sat_all[yt : yb + 1, x][sl_fg]
            sh_mask = (
                (sl_luma >= 95.0)
                & (sl_luma <= 242.0)
                & (sl_sat <= 52)
                & (sl_b >= sl_r + 4)
                & (sl_b >= sl_g)
                & (sl_grad <= 26)
            )
            if float(sh_mask.sum()) / float(n) >= 0.80:
                is_shadow_col[x] = True
                seg_y0[x] = yt
                seg_y1[x] = yb

        for x in range(2, w - 2):
            if not is_shadow_col[x] and (is_shadow_col[x - 1] or is_shadow_col[x - 2]) and (is_shadow_col[x + 1] or is_shadow_col[x + 2]):
                ref_l = x - 1 if is_shadow_col[x - 1] else x - 2
                ref_r = x + 1 if is_shadow_col[x + 1] else x + 2
                is_shadow_col[x] = True
                seg_y0[x] = min(int(seg_y0[ref_l]), int(seg_y0[ref_r]))
                seg_y1[x] = max(int(seg_y1[ref_l]), int(seg_y1[ref_r]))

        min_run_w = max(16, int(round(w * 0.03)))
        stripped = 0
        x = 0
        out_alpha = alpha.copy()
        while x < w:
            if not is_shadow_col[x]:
                x += 1
                continue
            x_end = x
            while x_end + 1 < w and is_shadow_col[x_end + 1]:
                x_end += 1
            if x_end - x + 1 >= min_run_w:
                for cx in range(x, x_end + 1):
                    cy0 = max(0, int(seg_y0[cx]) - 3)
                    cy1 = min(h, int(seg_y1[cx]) + 4)
                    stripped += int((out_alpha[cy0:cy1, cx] > 0).sum())
                    out_alpha[cy0:cy1, cx] = 0
            x = x_end + 1

        if stripped <= 0:
            return pil_im

        # Drop any tiny (<0.2%) residual crumbs left detached by shadow removal
        core = out_alpha >= 48
        lbl, n_cc = ndimage.label(core, structure=np.ones((3, 3), dtype=bool))
        if n_cc > 1:
            cnt = np.bincount(lbl.ravel())
            cnt[0] = 0
            max_c = int(cnt.max())
            crumb_lut = (cnt > 0) & (cnt < max(16, int(round(0.002 * max_c))))
            crumb_lut[0] = False
            crumbs = crumb_lut[lbl]
            if crumbs.any():
                out_alpha[ndimage.binary_dilation(crumbs, iterations=2)] = 0

        out_rgba = rgba.copy()
        out_rgba[..., 3] = out_alpha
        print(f"[pixal3d] Stripped lateral cast ground shadow: {stripped} px", flush=True)
        return Image.fromarray(out_rgba, mode="RGBA")
    except Exception as exc:
        print(f"[pixal3d] Notice: cast ground-shadow check skipped: {exc}", flush=True)
        return pil_im


def _to_cond_tensor(image: Image.Image, image_size: int, lift_black_floor: bool = False) -> torch.Tensor:
    im = image.convert("RGBA").resize((image_size, image_size), Image.Resampling.LANCZOS)
    alpha = torch.tensor(np.array(im.getchannel(3)), dtype=torch.float32) / 255.0
    rgb = torch.tensor(np.array(im.convert("RGB")), dtype=torch.float32).permute(2, 0, 1) / 255.0
    if lift_black_floor:
        # Pixal3D represents empty background air as RGB=(0,0,0) with no 4th alpha channel.
        # Lifting opaque foreground black floor to 0.16 ONLY for geometry stages (SS + Shape,
        # while Tex 1024 keeps true un-lifted RGB) prevents DINOv3 + flow denoisers from
        # carving holes through black hair, dark eyes/eyebrows, dark fur, tires, or black outfits.
        rgb = 0.16 + 0.84 * rgb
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
    is_mv: bool = False,
) -> None:
    """
    Projects sharp 2K photographic detail onto camera-visible front surfaces with Z-buffer
    occlusion, widened depth-jump penumbra (kernel=7), bounded silhouette auto-registration,
    global 3D albedo white-balance harmonization, and strict grazing-angle feathering for MV.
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
        erode_iters = 12 if is_mv else 4
        for _ in range(erode_iters):
            eroded_a = -F.max_pool2d(-eroded_a, kernel_size=3, stride=1, padding=1)
        if is_mv:
            for _ in range(3):
                eroded_a = F.avg_pool2d(eroded_a, kernel_size=3, stride=1, padding=1)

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
        depth_attr = depth.unsqueeze(0).unsqueeze(-1).contiguous()
        cam_hit = torch.zeros((proj_res, proj_res), device=faces.device, dtype=torch.bool)
        zbuf = torch.full((proj_res, proj_res), 1e9, device=faces.device, dtype=torch.float32)
        for i in range(0, faces.shape[0], 100000):
            f_chunk = faces[i : i + 100000].contiguous()
            rc_cam, _ = dr.rasterize(ctx, cam_clip, f_chunk, [proj_res, proj_res])
            hc_cam = rc_cam[0, ..., 3] > 0
            zc_cam = dr.interpolate(depth_attr, rc_cam, f_chunk)[0][0, ..., 0]
            zbuf = torch.where(hc_cam & (zc_cam < zbuf), zc_cam, zbuf)
            cam_hit |= hc_cam
        zbuf = torch.where(cam_hit, zbuf, torch.zeros_like(zbuf))

        z_min_src = torch.where(cam_hit, zbuf, torch.full_like(zbuf, 1e9)).unsqueeze(0).unsqueeze(0)
        z_max_src = torch.where(cam_hit, zbuf, torch.full_like(zbuf, -1e9)).unsqueeze(0).unsqueeze(0)
        k_jump = 7 if is_mv else 5
        p_jump = k_jump // 2
        z_min = -F.max_pool2d(-z_min_src, kernel_size=k_jump, stride=1, padding=p_jump)
        z_max = F.max_pool2d(z_max_src, kernel_size=k_jump, stride=1, padding=p_jump)
        jump = torch.where(z_max > -1e8, (z_max - z_min).clamp(min=0.0), torch.zeros_like(z_min))
        j_lo, j_hi = (0.012, 0.032) if is_mv else (0.035, 0.075)
        smooth_edge_w = 1.0 - _smoothstep_tensor(j_lo, j_hi, jump)
        for _ in range(5 if is_mv else 2):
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

        cos_cut = 0.64 if is_mv else 0.38
        ang_hi = 0.86 if is_mv else 0.70
        max_proj_w = 0.85 if is_mv else 0.95

        front_cand = cos_theta > cos_cut
        if int(front_cand.sum().item()) < 64:
            return

        p_depth = (cam_dist - pmz[front_cand]).clamp(min=0.05)
        pu = 0.5 + pmx[front_cand] / (2.0 * p_depth * tan_half)
        pv = 0.5 - pmy[front_cand] / (2.0 * p_depth * tan_half)

        pu_photo, pv_photo = pu, pv
        photo_fg = alpha_t[0, 0] > 0.5
        if int(cam_hit.sum().item()) > 2000 and int(photo_fg.sum().item()) > 2000:
            my_idx, mx_idx = torch.where(cam_hit)
            py_idx, px_idx = torch.where(photo_fg)
            denom_res = float(proj_res - 1)
            u0_m, u1_m = float(mx_idx.min().item()) / denom_res, float(mx_idx.max().item()) / denom_res
            v0_m, v1_m = float(my_idx.min().item()) / denom_res, float(my_idx.max().item()) / denom_res
            u0_p, u1_p = float(px_idx.min().item()) / denom_res, float(px_idx.max().item()) / denom_res
            v0_p, v1_p = float(py_idx.min().item()) / denom_res, float(py_idx.max().item()) / denom_res
            sx = (u1_p - u0_p) / max(1e-4, u1_m - u0_m)
            sy = (v1_p - v0_p) / max(1e-4, v1_m - v0_m)
            cx_m, cy_m = 0.5 * (u0_m + u1_m), 0.5 * (v0_m + v1_m)
            cx_p, cy_p = 0.5 * (u0_p + u1_p), 0.5 * (v0_p + v1_p)
            if 0.92 <= sx <= 1.08 and 0.92 <= sy <= 1.08 and abs(cx_p - cx_m) <= 0.06 and abs(cy_p - cy_m) <= 0.06:
                pu_photo = (pu - cx_m) * sx + cx_p
                pv_photo = (pv - cy_m) * sy + cy_p
                print(
                    f"[pixal3d] Front projection auto-reg: scale=({sx:.3f},{sy:.3f}) shift=({cx_p - cx_m:+.4f},{cy_p - cy_m:+.4f})",
                    flush=True,
                )

        grid_3d = torch.stack([pu * 2.0 - 1.0, pv * 2.0 - 1.0], dim=-1).view(1, -1, 1, 2)
        grid_photo = torch.stack([pu_photo * 2.0 - 1.0, pv_photo * 2.0 - 1.0], dim=-1).view(1, -1, 1, 2)

        packed_photo = torch.cat([photo_rgb, eroded_a], dim=1)
        sampled_photo = F.grid_sample(packed_photo, grid_photo, mode="bilinear", align_corners=False, padding_mode="border")[0, :, :, 0].T
        s_ew = F.grid_sample(smooth_edge_w, grid_3d, mode="bilinear", align_corners=False, padding_mode="border")[0, 0, :, 0]
        sampled_zmin = F.grid_sample(z_min, grid_3d, mode="nearest", align_corners=False, padding_mode="border")[0, 0, :, 0]

        s_rgb = sampled_photo[:, :3].clamp(0.0, 1.0)
        s_era = sampled_photo[:, 3]

        z_diff = p_depth - sampled_zmin
        if not is_mv:
            s_ew = torch.where(z_diff <= 0.003, torch.maximum(s_ew, torch.full_like(s_ew, 0.85)), s_ew)
        w_vis = torch.where(z_diff > 0.011, torch.zeros_like(z_diff), 1.0 - _smoothstep_tensor(0.004, 0.011, z_diff))
        w_alpha = _smoothstep_tensor(0.45, 0.95, s_era)
        w_ang = _smoothstep_tensor(cos_cut, ang_hi, cos_theta[front_cand])
        in_bounds = (pu_photo > 0.002) & (pu_photo < 0.998) & (pv_photo > 0.002) & (pv_photo < 0.998)
        w = torch.where(in_bounds, w_ang * w_alpha * s_ew * w_vis * max_proj_w, torch.zeros_like(w_ang))

        base_rgb = torch.from_numpy(base_np[..., :3]).float().cuda() / 255.0
        valid_base = base_rgb[uv_mask]

        strong = w > 0.72
        if int(strong.sum().item()) > 500:
            mean_photo = s_rgb[strong].mean(dim=0)
            mean_base = valid_base[front_cand][strong].mean(dim=0).clamp(min=0.05)
            gain = (mean_photo / mean_base).clamp(0.82, 1.22)
            base_rgb = (base_rgb * gain).clamp(0.0, 1.0)
            valid_base = base_rgb[uv_mask]

        cand_base = valid_base[front_cand]
        luma_photo = 0.299 * s_rgb[:, 0] + 0.587 * s_rgb[:, 1] + 0.114 * s_rgb[:, 2]
        luma_base = 0.299 * cand_base[:, 0] + 0.587 * cand_base[:, 1] + 0.114 * cand_base[:, 2]
        if is_mv:
            w = w * (1.0 - _smoothstep_tensor(0.18, 0.34, (luma_photo - luma_base).abs()))
        else:
            rim_bleed = _smoothstep_tensor(0.25, 0.45, luma_photo - luma_base) * (
                1.0 - _smoothstep_tensor(0.75, 0.96, s_era)
            )
            w = w * (1.0 - rim_bleed)
        valid_base[front_cand] = cand_base * (1.0 - w.unsqueeze(-1)) + s_rgb * w.unsqueeze(-1)
        base_rgb[uv_mask] = valid_base

        out_rgb_u8 = np.clip(base_rgb.cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
        mask_inv = (~uv_mask.cpu().numpy()).astype(np.uint8)
        out_rgb_u8 = cv2.inpaint(out_rgb_u8, mask_inv, 3, cv2.INPAINT_TELEA)
        mat.baseColorTexture = Image.fromarray(np.concatenate([out_rgb_u8, base_np[..., 3:4]], axis=-1))
        print(
            f"[pixal3d] Enhanced front 4K texture (mv={is_mv}, {int((w > 0.05).sum().item())} texels) in {time.time() - t0:.2f}s",
            flush=True,
        )
    except Exception as exc:
        print(f"[pixal3d] Warning: _enhance_front_texture_gpu skipped: {exc}", flush=True)


def _canonicalize_mv_views(rgba_views: List[Image.Image]) -> List[Image.Image]:
    """
    Worker-side safeguard for canonical 4-view ordering (`[0° Front, 90° Left, 180° Back, 270° Right]`)
    and turntable core-axis horizontal alignment so pre-sliced or external MV views cannot flip 90°/270°
    or shift skulls/spines off the rotation axis due to back protrusions (hoods/backpacks).
    """
    if len(rgba_views) != 4:
        return rgba_views

    views = list(rgba_views)
    try:
        import torch.nn.functional as F

        W, H = 128, 128
        arrs = [np.array(im.convert("RGBA").resize((W, H), Image.Resampling.BILINEAR)) for im in views]

        def _fmask(a: np.ndarray) -> np.ndarray:
            return (a[..., 3] >= 128) if int((a[..., 3] < 128).sum()) > 200 else (a[..., :3].min(axis=2) < 244)

        masks = [_fmask(a) for a in arrs]
        feats = []
        for a in arrs:
            rgb = a[..., :3].astype(np.float32)
            chrom = rgb / (rgb.sum(axis=2, keepdims=True) + 45.0) * 255.0
            vgrad = np.zeros_like(rgb)
            vgrad[1:-1] = np.abs(rgb[2:] - rgb[:-2]) * 0.6
            feats.append(np.concatenate([rgb * 0.35, chrom * 0.55, vgrad * 0.25], axis=2))

        def _find_core_col(m: np.ndarray, rad: int, hint_x: Optional[int] = None, max_dev: int = 16) -> int:
            h_m, w_m = m.shape
            occ = m.astype(np.int32).sum(axis=0)
            best_x = w_m // 2
            best_s = -1
            margin = max(2, w_m // 16)
            for xx in range(margin, w_m - margin):
                if hint_x is not None and abs(xx - hint_x) > max_dev:
                    continue
                s_val = int(occ[max(0, xx - rad) : min(w_m, xx + rad + 1)].sum())
                if s_val > best_s:
                    best_s = s_val
                    best_x = xx
            return best_x

        core_x0 = _find_core_col(masks[0], rad=5)
        core_x2 = _find_core_col(masks[2], rad=5, hint_x=(W - 1 - core_x0), max_dev=16)

        as_is_cost, swapped_cost = 0.0, 0.0
        for y in range(6, W - 6):
            xs = [np.where(m[y])[0] for m in masks]
            if any(len(x) < 4 for x in xs):
                continue

            def _qmean(ft: np.ndarray, fg_x: np.ndarray, q0: float = 0.28, q1: float = 0.72) -> np.ndarray:
                i0 = max(0, int(len(fg_x) * q0))
                i1 = max(i0 + 1, min(len(fg_x), int(math.ceil(len(fg_x) * q1))))
                return ft[y, fg_x[i0:i1]].mean(axis=0)

            f_v = _qmean(feats[0], xs[0])
            b_v = _qmean(feats[2], xs[2])
            fb_diff = float(np.linalg.norm(f_v - b_v))

            half_c = max(3, min(10, int(round(0.16 * min(len(xs[0]), len(xs[2]))))))
            c0_fg = xs[0][(xs[0] >= core_x0 - half_c) & (xs[0] <= core_x0 + half_c)]
            c2_fg = xs[2][(xs[2] >= core_x2 - half_c) & (xs[2] <= core_x2 + half_c)]
            if len(c0_fg) >= 3 and len(c2_fg) >= 3:
                f_core = feats[0][y, c0_fg].mean(axis=0)
                b_core = feats[2][y, c2_fg].mean(axis=0)
                core_diff = float(np.linalg.norm(f_core - b_core))
                if core_diff > fb_diff:
                    f_v, b_v, fb_diff = f_core, b_core, core_diff

            if fb_diff <= 5.0:
                continue

            def _edge_fg(ft: np.ndarray, fg_x: np.ndarray, from_left: bool) -> np.ndarray:
                k = max(2, int(round(len(fg_x) * 0.28)))
                sel = fg_x[:k] if from_left else fg_x[-k:]
                return ft[y, sel].mean(axis=0)

            q1_l = _edge_fg(feats[1], xs[1], True)
            q1_r = _edge_fg(feats[1], xs[1], False)
            q3_l = _edge_fg(feats[3], xs[3], True)
            q3_r = _edge_fg(feats[3], xs[3], False)

            c_asis = (
                np.linalg.norm(q1_l - f_v)
                + np.linalg.norm(q1_r - b_v)
                + np.linalg.norm(q3_r - f_v)
                + np.linalg.norm(q3_l - b_v)
            )
            c_swap = (
                np.linalg.norm(q1_r - f_v)
                + np.linalg.norm(q1_l - b_v)
                + np.linalg.norm(q3_l - f_v)
                + np.linalg.norm(q3_r - b_v)
            )
            wt = (fb_diff - 5.0) * (fb_diff - 5.0)
            as_is_cost += float(c_asis) * wt
            swapped_cost += float(c_swap) * wt

        px_ratio = swapped_cost / max(1e-6, as_is_cost) if as_is_cost > 0 else 1.0
        dino_delta: Optional[float] = None
        if _SHARED_DINO is not None and torch.cuda.is_available():
            try:
                dev = next(_SHARED_DINO.parameters()).device
                mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
                batch_imgs = []
                masks32 = []
                for im in views:
                    im512 = im.convert("RGBA").resize((512, 512), Image.Resampling.BILINEAR)
                    np512 = np.array(im512, dtype=np.float32) / 255.0
                    a512 = np512[..., 3:4]
                    rgb_white = np512[..., :3] * a512 + (1.0 - a512)
                    batch_imgs.append(torch.from_numpy(rgb_white).permute(2, 0, 1))
                    m32 = np.array(im512.getchannel(3).resize((32, 32), Image.Resampling.NEAREST)) > 128
                    masks32.append(m32)
                inp_t = (torch.stack(batch_imgs, dim=0).to(dev) - mean) / std
                if dev.type != "cuda":
                    _SHARED_DINO.cuda()
                    inp_t = inp_t.cuda()
                with torch.inference_mode():
                    out_d = _SHARED_DINO(pixel_values=inp_t).last_hidden_state
                sp_tokens = F.normalize(out_d[:, -1024:, :].reshape(4, 32, 32, -1), dim=-1).cpu()
                core_d0 = _find_core_col(masks32[0], rad=1)
                core_d2 = _find_core_col(masks32[2], rad=1, hint_x=(31 - core_d0), max_dev=4)
                # Match upper/mid body rows (3..28) excluding edge rings
                sim_asis, sim_swap, n_rows = 0.0, 0.0, 0
                for r in range(3, 29):
                    xs_d = [np.where(masks32[i][r])[0] for i in range(4)]
                    if any(len(x) < 2 for x in xs_d):
                        continue
                    c0_mid = int(xs_d[0][len(xs_d[0]) // 2])
                    c2_mid = int(xs_d[2][len(xs_d[2]) // 2])
                    c0d = core_d0 if bool(masks32[0][r, core_d0]) else c0_mid
                    c2d = core_d2 if bool(masks32[2][r, core_d2]) else c2_mid
                    f_tok = sp_tokens[0, r, max(0, c0d - 1) : min(32, c0d + 2)].mean(0)
                    b_tok = sp_tokens[2, r, max(0, c2d - 1) : min(32, c2d + 2)].mean(0)
                    f_tok = F.normalize(f_tok, dim=0)
                    b_tok = F.normalize(b_tok, dim=0)
                    if float((f_tok * b_tok).sum()) > 0.88:
                        continue
                    q1_lt = F.normalize(sp_tokens[1, r, xs_d[1][:2]].mean(0), dim=0)
                    q1_rt = F.normalize(sp_tokens[1, r, xs_d[1][-2:]].mean(0), dim=0)
                    q3_lt = F.normalize(sp_tokens[3, r, xs_d[3][:2]].mean(0), dim=0)
                    q3_rt = F.normalize(sp_tokens[3, r, xs_d[3][-2:]].mean(0), dim=0)
                    sim_asis += float((q1_lt * f_tok).sum() + (q1_rt * b_tok).sum() + (q3_rt * f_tok).sum() + (q3_lt * b_tok).sum())
                    sim_swap += float((q1_rt * f_tok).sum() + (q1_lt * b_tok).sum() + (q3_lt * f_tok).sum() + (q3_rt * b_tok).sum())
                    n_rows += 1
                if dev.type != "cuda":
                    _SHARED_DINO.cpu()
                if n_rows > 0:
                    dino_delta = (sim_asis - sim_swap) / float(n_rows)
            except Exception as d_exc:
                print(f"[pixal3d] MV DINO orientation check skipped: {d_exc}", flush=True)

        if dino_delta is not None:
            should_swap = (px_ratio < 0.86 and dino_delta <= 0.02) or (px_ratio < 1.08 and dino_delta < -0.03)
        else:
            should_swap = px_ratio < 0.86

        print(
            f"[pixal3d] MV side-profile orientation check: px_ratio={px_ratio:.3f} dino_delta={dino_delta} swapped={should_swap}",
            flush=True,
        )
        if should_swap:
            views = [views[0], views[3], views[2], views[1]]
    except Exception as exc:
        print(f"[pixal3d] Warning: MV orientation check skipped: {exc}", flush=True)

    # Guarded Core Turntable Axis Shift on 1024x1024 views (idempotent if already aligned)
    try:
        W_C = 1024
        imgs_1k = [im.convert("RGBA").resize((W_C, W_C), Image.Resampling.LANCZOS) if im.size != (W_C, W_C) else im.convert("RGBA") for im in views]
        def _fg_alpha(pil_im: Image.Image) -> np.ndarray:
            arr_k = np.array(pil_im)
            if int((arr_k[..., 3] < 240).sum()) > 1000:
                return arr_k[..., 3] > 24
            return arr_k[..., :3].min(axis=2) < 244

        a0 = _fg_alpha(imgs_1k[0])
        a1 = _fg_alpha(imgs_1k[1])
        a3 = _fg_alpha(imgs_1k[3])
        ys0 = np.where(a0)[0]
        xs1_full = np.where(a1)[1]
        xs3_full = np.where(a3)[1]
        if ys0.size > 0 and xs1_full.size > 0 and xs3_full.size > 0:
            y_top, y_bot = int(ys0.min()), int(ys0.max())
            h = y_bot - y_top + 1
            if h >= 128:
                y_u0 = y_top + int(round(0.06 * h))
                y_u1 = y_top + int(round(0.22 * h))
                d1_rows: List[float] = []
                d3_rows: List[float] = []
                center = W_C / 2.0
                for y in range(y_u0, min(W_C, y_u1 + 1)):
                    x0 = np.where(a0[y])[0]
                    x1 = np.where(a1[y])[0]
                    x3 = np.where(a3[y])[0]
                    if x0.size < 32 or x1.size < 32 or x3.size < 32:
                        continue
                    c0_r = 0.5 * float(x0[0] + x0[-1])
                    if abs(c0_r - center) > 14.0:
                        continue
                    w0_r = int(x0[-1] - x0[0] + 1)
                    w1_r = int(x1[-1] - x1[0] + 1)
                    w3_r = int(x3[-1] - x3[0] + 1)
                    if 0.75 <= w1_r / w0_r <= 1.45 and 0.75 <= w3_r / w0_r <= 1.45:
                        d1_rows.append(center - 0.5 * float(x1[0] + x1[-1]))
                        d3_rows.append(center - 0.5 * float(x3[0] + x3[-1]))
                if len(d1_rows) >= 10:
                    d1 = float(np.median(d1_rows))
                    d3 = float(np.median(d3_rows))
                    anti = 0.5 * (d1 - d3)
                    if d1 * d3 < 0 and abs(anti) >= 12.0:
                        MARGIN = 24
                        t1 = max(anti - 8.0, min(anti + 8.0, d1))
                        t3 = max(-anti - 8.0, min(-anti + 8.0, d3))
                        s1 = int(round(max(MARGIN - int(xs1_full.min()), min(W_C - 1 - MARGIN - int(xs1_full.max()), t1))))
                        s3 = int(round(max(MARGIN - int(xs3_full.min()), min(W_C - 1 - MARGIN - int(xs3_full.max()), t3))))
                        if s1 * anti > 0 and s3 * -anti > 0 and min(abs(s1), abs(s3)) >= 6:
                            def _shift_x_native(pil_im: Image.Image, dx_1k: int) -> Image.Image:
                                w_nat, _ = pil_im.size
                                dx = int(round(dx_1k * (float(w_nat) / float(W_C))))
                                if dx == 0:
                                    return pil_im
                                arr_s = np.array(pil_im.convert("RGBA"), dtype=np.uint8)
                                dst_s = np.zeros_like(arr_s)
                                src0 = max(0, -dx)
                                src1 = min(w_nat, w_nat - dx)
                                if src1 > src0:
                                    dst_s[:, src0 + dx : src1 + dx] = arr_s[:, src0:src1]
                                return Image.fromarray(dst_s)

                            views = list(views)
                            views[1] = _shift_x_native(views[1], s1)
                            views[3] = _shift_x_native(views[3], s3)
                            print(
                                f"[pixal3d] MV turntable cranium-axis shift (native res): v1 {s1:+d}px@1k, v3 {s3:+d}px@1k",
                                flush=True,
                            )
    except Exception as exc:
        print(f"[pixal3d] Warning: MV turntable core-axis shift skipped: {exc}", flush=True)

    views = _align_side_profiles_projective_consistency(views)
    views = _clip_rear_view_phantom_overhang(views)
    return views


def _clip_rear_view_phantom_overhang(views: List[Image.Image]) -> List[Image.Image]:
    """
    Clips impossible 180 deg Back (views[2]) horizontal/vertical phantom-limb overhangs
    (e.g. Case #234/#254 rear raised fingers spread wider/higher above shoulders than 0 deg Front)
    against a 1.4% Euclidean dilation of the mirrored 0 deg Front (views[0]) silhouette.
    Runs unconditionally on ALL 4-view jobs (even when canonical `transforms` are passed!).
    """
    try:
        if len(views) >= 3:
            v0 = views[0].convert("RGBA")
            v2 = views[2].convert("RGBA")
            W2, H2 = v2.size
            v0_match = v0.resize((W2, H2), Image.Resampling.BILINEAR) if v0.size != (W2, H2) else v0
            a0 = np.array(v0_match)[..., 3] > 24
            arr2 = np.array(v2, dtype=np.uint8)
            a2 = arr2[..., 3] > 24
            from scipy import ndimage

            rad = max(8, int(round(0.014 * W2)))
            front_mirror = np.fliplr(a0)
            if bool(front_mirror.any()):
                dil_front_mirror = ndimage.distance_transform_edt(~front_mirror) <= float(rad)
                overhang = a2 & (~dil_front_mirror)
                fg2 = int(a2.sum())
                ov_px = int(overhang.sum())
                if fg2 > 0 and 0 < ov_px < int(0.12 * fg2):
                    arr2[overhang] = 0
                    views = list(views)
                    views[2] = Image.fromarray(arr2)
                    print(
                        f"[pixal3d] Clipped rear-view phantom overhang: {ov_px} px ({100.0 * ov_px / fg2:.2f}%)",
                        flush=True,
                    )
    except Exception as exc:
        print(f"[pixal3d] Warning: rear-view phantom overhang clip skipped: {exc}", flush=True)
    return views


def _align_side_profiles_projective_consistency(views: List[Image.Image]) -> List[Image.Image]:
    """
    Enforces orthographic/weak-perspective projective epipolar consistency between 90 deg (v1) and 270 deg (v3):
    for any true rigid 3D cross-section, c_90(y) + c_270(y) == W - 1. When 2D turnaround shifts heads/bodies
    oppositely between 90 and 270 deg, minimally shifts v1 & v3 row-wise with architectural & Lipschitz guards.
    """
    if len(views) != 4:
        return views
    if views[1].size != views[3].size:
        return views
    W, H = views[1].size
    if W != H or W < 256:
        return views

    try:
        from scipy import ndimage

        def _fg_mask(im: Image.Image) -> np.ndarray:
            arr = np.array(im.convert("RGBA"), dtype=np.uint8)
            if int((arr[..., 3] < 240).sum()) > 1000:
                return arr[..., 3] >= 128
            return arr[..., :3].min(axis=2) < 244

        a1 = _fg_mask(views[1])
        a3 = _fg_mask(views[3])
        ys1, xs1 = np.nonzero(a1)
        ys3, xs3 = np.nonzero(a3)
        if ys1.size == 0 or ys3.size == 0:
            return views

        w_full1 = int(xs1.max() - xs1.min() + 1)
        h_full1 = int(ys1.max() - ys1.min() + 1)
        w_full3 = int(xs3.max() - xs3.min() + 1)
        h_full3 = int(ys3.max() - ys3.min() + 1)

        # Architectural / wide vehicle guard: never warp multi-pillar dioramas or trucks
        if (
            h_full1 < int(0.15 * H)
            or h_full3 < int(0.15 * H)
            or (w_full1 / max(1, h_full1)) > 0.65
            or (w_full3 / max(1, h_full3)) > 0.65
        ):
            return views

        s_close = np.ones((1, max(3, int(round(0.003 * W)))), dtype=bool)
        a1_c = ndimage.binary_closing(a1, structure=s_close)
        a3_c = ndimage.binary_closing(a3, structure=s_close)

        raw_delta = np.full(H, np.nan, dtype=np.float32)
        min_w = max(16.0, 0.03 * float(W))
        for y in range(H):
            x1 = np.flatnonzero(a1_c[y])
            x3 = np.flatnonzero(a3_c[y])
            if float(x1.size) < min_w or float(x3.size) < min_w:
                continue
            span1 = float(x1[-1] - x1[0] + 1)
            span3 = float(x3[-1] - x3[0] + 1)
            if (float(x1.size) / span1) < 0.84 or (float(x3.size) / span3) < 0.84:
                continue
            ratio = span1 / span3
            if ratio < 0.78 or ratio > 1.28:
                continue
            c1 = 0.5 * float(x1[0] + x1[-1])
            c3 = 0.5 * float(x3[0] + x3[-1])
            raw_delta[y] = c1 + c3 - float(W - 1)

        valid_y = np.flatnonzero(~np.isnan(raw_delta))
        if valid_y.size < max(16, int(0.60 * min(h_full1, h_full3))):
            return views

        ys = np.arange(H, dtype=np.float32)
        interp_delta = np.interp(ys, valid_y.astype(np.float32), raw_delta[valid_y])
        dist_out = np.maximum(0.0, np.maximum(float(valid_y[0]) - ys, ys - float(valid_y[-1])))
        decay = np.exp(-0.5 * ((dist_out / (0.04 * float(H))) ** 2))
        med = float(np.median(raw_delta[valid_y]))
        interp_delta = med + (interp_delta - med) * decay

        smooth_delta = ndimage.gaussian_filter1d(interp_delta, sigma=0.045 * float(H), mode="nearest")
        deadzone = 0.005 * float(W)
        eff = np.sign(smooth_delta) * np.maximum(0.0, np.abs(smooth_delta) - deadzone)

        xs1_min, xs1_max = float(xs1.min()), float(xs1.max())
        xs3_min, xs3_max = float(xs3.min()), float(xs3.max())
        max_neg = min(0.035 * float(W), max(0.0, min(xs1_min, xs3_min) - 12.0))
        max_pos = min(0.035 * float(W), max(0.0, float(W - 13) - max(xs1_max, xs3_max)))
        dx = np.clip(-0.5 * eff, -max_neg, max_pos).astype(np.float32)

        max_step = 0.075
        for y in range(1, H):
            dx[y] = min(float(dx[y - 1]) + max_step, max(float(dx[y - 1]) - max_step, float(dx[y])))
        for y in range(H - 2, -1, -1):
            dx[y] = min(float(dx[y + 1]) + max_step, max(float(dx[y + 1]) - max_step, float(dx[y])))

        if float(np.max(np.abs(dx))) < 1.5:
            return views

        def _shift_rows_premult(im: Image.Image, dx_arr: np.ndarray) -> Image.Image:
            arr = np.array(im.convert("RGBA"), dtype=np.float32)
            a = arr[..., 3:4] / 255.0
            premult = np.concatenate([arr[..., :3] * a, arr[..., 3:4]], axis=-1)
            src_x = np.arange(W, dtype=np.float32)[None, :] - dx_arr[:, None]
            x0 = np.floor(src_x).astype(np.int32)
            t = (src_x - x0)[..., None]
            x1 = x0 + 1
            m0 = (x0 >= 0) & (x0 < W)
            m1 = (x1 >= 0) & (x1 < W)
            x0c = np.clip(x0, 0, W - 1)
            x1c = np.clip(x1, 0, W - 1)
            row_idx = np.arange(H, dtype=np.int32)[:, None]
            interp = premult[row_idx, x0c] * m0[..., None] * (1.0 - t) + premult[row_idx, x1c] * m1[..., None] * t
            alpha_out = np.clip(interp[..., 3:4], 0.0, 255.0)
            rgb_out = np.where(alpha_out > 1e-3, interp[..., :3] * (255.0 / np.maximum(alpha_out, 1e-3)), 0.0)
            out_u8 = np.clip(np.rint(np.concatenate([rgb_out, alpha_out], axis=-1)), 0, 255).astype(np.uint8)
            return Image.fromarray(out_u8, mode="RGBA")

        v1_out = _shift_rows_premult(views[1], dx)
        v3_out = _shift_rows_premult(views[3], dx)
        print(
            f"[pixal3d] MV projective 90/270 profile consistency: dx=[{float(dx.min()):+.1f}..{float(dx.max()):+.1f}]px",
            flush=True,
        )
        return [views[0], v1_out, views[2], v3_out]
    except Exception as exc:
        print(f"[pixal3d] Warning: MV projective 90/270 profile consistency skipped: {exc}", flush=True)
        return views


def _build_mv_bundle(rgba_views: List[Image.Image], transforms_override: Optional[List[Any]] = None) -> Dict[str, Any]:
    v_count = len(rgba_views)
    if not transforms_override and v_count == 4:
        # Duplicate the Front view once so multiview_fusion="average" yields an
        # exact [0.40, 0.20, 0.20, 0.20] Front-dominant 3D structure & shape
        # conditioning without touching external extractor code.
        rgba_views = [rgba_views[0], rgba_views[0], rgba_views[1], rgba_views[2], rgba_views[3]]
        v_count = 5
        mats = [
            CANONICAL_TRANSFORMS_4[0],
            CANONICAL_TRANSFORMS_4[0],
            CANONICAL_TRANSFORMS_4[1],
            CANONICAL_TRANSFORMS_4[2],
            CANONICAL_TRANSFORMS_4[3],
        ]
    elif transforms_override and len(transforms_override) >= v_count:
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
        sz: torch.stack([_to_cond_tensor(im, sz, lift_black_floor=False) for im in rgba_views], dim=0)[None]
        for sz in (512, 1024)
    }
    geom_images = {
        sz: torch.stack([_to_cond_tensor(im, sz, lift_black_floor=True) for im in rgba_views], dim=0)[None]
        for sz in (512, 1024)
    }
    return {
        "images": images,
        "geom_images": geom_images,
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


def _ensure_opaque_pbr_alpha(glb: Any) -> None:
    """Guarantee alpha=255 everywhere and doubleSided=True on OPAQUE PBR texture so libwebp never discards RGB."""
    try:
        vis = getattr(glb, "visual", None)
        mat = getattr(vis, "material", None)
        if mat is None:
            return
        mat.doubleSided = True
        base_pil = getattr(mat, "baseColorTexture", None)
        if base_pil is None:
            return
        base_np = np.array(base_pil.convert("RGBA"), dtype=np.uint8)
        if int((base_np[..., 3] < 255).sum()) > 0:
            base_np[..., 3] = 255
            mat.baseColorTexture = Image.fromarray(base_np)
    except Exception as exc:
        print(f"[pixal3d] Warning: _ensure_opaque_pbr_alpha skipped: {exc}", flush=True)


@torch.no_grad()
def _seal_residual_interior_backplate_gpu(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    silhouette_rgba: Image.Image,
    camera_params: Dict[str, float],
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Rasterizes Stage-2 decoded mesh in Pixal3D camera space (512x512) and welds a thin watertight
    backplate membrane strictly behind surrounding surface depth ONLY for residual contiguous
    interior holes >= 8 px (at least 6 px inside alpha >= 210 rim), never protruding in front or past rim.
    """
    import nvdiffrast.torch as dr
    from scipy import ndimage, spatial

    R = 512
    im = silhouette_rgba.convert("RGBA").resize((R, R), Image.Resampling.BILINEAR)
    alpha_512 = np.array(im, dtype=np.uint8)[:, :, 3]
    fg_512, edt_512 = _build_strict_interior_silhouette_mask(alpha_512, alpha_thresh=210)
    interior_512 = edt_512 >= 6.0
    if not interior_512.any() or vertices.shape[0] == 0 or faces.shape[0] == 0:
        return vertices, faces, 0

    cam_angle_x = float(camera_params["camera_angle_x"])
    cam_dist = float(camera_params["distance"])
    tan_half = math.tan(cam_angle_x / 2.0)

    mx = vertices[:, 0]
    my = vertices[:, 1]
    mz = vertices[:, 2]
    depth = (cam_dist - mz).clamp(min=0.05)
    u_cam = 0.5 + mx / (2.0 * depth * tan_half)
    v_cam = 0.5 - my / (2.0 * depth * tan_half)

    near = max(0.05, cam_dist - 0.85)
    far = cam_dist + 0.85
    z_ndc = 2.0 * (depth - near) / (far - near) - 1.0
    x_clip = (u_cam * 2.0 - 1.0) * depth
    y_clip = (v_cam * 2.0 - 1.0) * depth

    if not bool(torch.isfinite(vertices).all().item()):
        return vertices, faces, 0

    cam_clip_front = torch.stack([x_clip, y_clip, z_ndc * depth, depth], dim=-1).unsqueeze(0).contiguous()
    cam_clip_back = torch.stack([x_clip, y_clip, -z_ndc * depth, depth], dim=-1).unsqueeze(0).contiguous()
    faces_i32 = faces.int().contiguous()
    n_verts = int(vertices.shape[0])
    n_faces = int(faces_i32.shape[0])
    if n_faces == 0 or int(faces_i32.min().item()) < 0 or int(faces_i32.max().item()) >= n_verts:
        return vertices, faces, 0
    mz_attr = mz.unsqueeze(0).unsqueeze(-1).contiguous()

    # Chunk dr.rasterize to <= 100k faces per call: raw 1536_cascade meshes have 3M-12M+ faces,
    # which overflows nvdiffrast's single-call coarse/fine raster buffers (CUDA error 700).
    chunk_faces = 100_000
    cam_hit_t = torch.zeros((R, R), device=vertices.device, dtype=torch.bool)
    mz_front_t = torch.full((R, R), -1e9, device=vertices.device, dtype=torch.float32)
    mz_back_t = torch.full((R, R), 1e9, device=vertices.device, dtype=torch.float32)

    ctx = dr.RasterizeCudaContext()
    for i in range(0, n_faces, chunk_faces):
        f_chunk = faces_i32[i : i + chunk_faces].contiguous()
        rf, _ = dr.rasterize(ctx, cam_clip_front, f_chunk, [R, R])
        hf = rf[0, ..., 3] > 0
        mf = dr.interpolate(mz_attr, rf, f_chunk)[0][0, ..., 0]
        mz_front_t = torch.where(hf & (mf > mz_front_t), mf, mz_front_t)
        cam_hit_t |= hf

        rb, _ = dr.rasterize(ctx, cam_clip_back, f_chunk, [R, R])
        hb = rb[0, ..., 3] > 0
        mb = dr.interpolate(mz_attr, rb, f_chunk)[0][0, ..., 0]
        mz_back_t = torch.where(hb & (mb < mz_back_t), mb, mz_back_t)

    mz_front_t = torch.where(cam_hit_t, mz_front_t, torch.zeros_like(mz_front_t))
    mz_back_t = torch.where(cam_hit_t, mz_back_t, torch.zeros_like(mz_back_t))

    cam_hit = cam_hit_t.detach().cpu().numpy()
    raw_holes = interior_512 & (~cam_hit)
    if not raw_holes.any():
        return vertices, faces, 0

    lbl_h, num_h = ndimage.label(raw_holes, structure=np.ones((3, 3), dtype=bool))
    if num_h == 0:
        return vertices, faces, 0
    cnt_h = np.bincount(lbl_h.ravel())
    cnt_h[0] = 0
    keep_h = cnt_h >= 2
    keep_h[0] = False
    if not keep_h.any():
        return vertices, faces, 0

    hole_mask = keep_h[lbl_h]
    n_hole_px = int(hole_mask.sum())
    patch_mask = ndimage.binary_dilation(hole_mask, structure=np.ones((5, 5), dtype=bool)) & (edt_512 >= 4.0)
    if not patch_mask.any():
        return vertices, faces, 0

    hole_edt = ndimage.distance_transform_edt(hole_mask).astype(np.float32)
    kept_cids = np.flatnonzero(keep_h)
    max_w_vals = np.atleast_1d(ndimage.maximum(hole_edt, labels=lbl_h, index=kept_cids))
    narrow_cids = kept_cids[(max_w_vals <= 5.0) | (cnt_h[kept_cids] <= 180)]
    if narrow_cids.size > 0:
        narrow_hole_mask = np.isin(lbl_h, narrow_cids)
        narrow_patch = ndimage.binary_dilation(narrow_hole_mask, structure=np.ones((5, 5), dtype=bool)) & patch_mask
    else:
        narrow_patch = np.zeros_like(patch_mask)

    hit_ys, hit_xs = np.nonzero(cam_hit)
    if hit_xs.size == 0:
        return vertices, faces, 0

    mz_front_buf = mz_front_t.detach().cpu().numpy()
    mz_back_buf = mz_back_t.detach().cpu().numpy()

    # Active quad corners in [0..R] x [0..R]
    corners = np.zeros((R + 1, R + 1), dtype=bool)
    corners[:-1, :-1] |= patch_mask
    corners[:-1, 1:] |= patch_mask
    corners[1:, :-1] |= patch_mask
    corners[1:, 1:] |= patch_mask
    cy, cx = np.nonzero(corners)
    n_c = cx.size
    if n_c == 0:
        return vertices, faces, 0

    narrow_corners = np.zeros((R + 1, R + 1), dtype=bool)
    narrow_corners[:-1, :-1] |= narrow_patch
    narrow_corners[:-1, 1:] |= narrow_patch
    narrow_corners[1:, :-1] |= narrow_patch
    narrow_corners[1:, 1:] |= narrow_patch
    is_narrow_c = narrow_corners[cy, cx]

    hit_pts = np.stack([hit_xs.astype(np.float32) + 0.5, hit_ys.astype(np.float32) + 0.5], axis=-1)
    hit_mz_back = mz_back_buf[hit_ys, hit_xs].astype(np.float32)
    corner_pts = np.stack([cx.astype(np.float32), cy.astype(np.float32)], axis=-1)

    tree = spatial.cKDTree(hit_pts)
    k_nn = min(32, hit_pts.shape[0])
    dists, idxs = tree.query(corner_pts, k=k_nn)
    if k_nn == 1:
        mz_back_c = hit_mz_back[idxs]
    else:
        nb_mz = hit_mz_back[idxs]  # [n_c, k_nn]
        nb_w = 1.0 / np.maximum(dists.astype(np.float32), 1.0)
        k_back = max(1, k_nn // 2)
        order_k = np.argpartition(nb_mz, kth=k_back - 1, axis=1)[:, :k_back]
        rows_idx = np.arange(n_c, dtype=np.int64)[:, None]
        sel_mz = nb_mz[rows_idx, order_k]
        sel_w = nb_w[rows_idx, order_k]
        sel_w /= np.maximum(sel_w.sum(axis=1, keepdims=True), 1e-8)
        mz_back_c = (sel_mz * sel_w).sum(axis=1)

    cam_hit_clean = ndimage.binary_erosion(cam_hit, structure=np.ones((3, 3), dtype=bool))
    if int(cam_hit_clean.sum()) < 64:
        cam_hit_clean = cam_hit
    clean_ys, clean_xs = np.nonzero(cam_hit_clean)
    clean_pts = np.stack([clean_xs.astype(np.float32) + 0.5, clean_ys.astype(np.float32) + 0.5], axis=-1)
    clean_mz_front = mz_front_buf[clean_ys, clean_xs].astype(np.float32)

    tree_f = spatial.cKDTree(clean_pts)
    k_f = min(32, clean_pts.shape[0])
    dists_f, idxs_f = tree_f.query(corner_pts, k=k_f)
    if k_f == 1:
        mz_f_narrow = clean_mz_front[idxs_f]
        mz_f_wide = mz_f_narrow
    else:
        nb_mz_f = clean_mz_front[idxs_f]  # [n_c, k_f]
        nb_wf = 1.0 / np.maximum(dists_f.astype(np.float32), 1.0)
        ord_f = np.argsort(nb_mz_f, axis=1)
        rows_f = np.arange(n_c, dtype=np.int64)[:, None]
        s_mzf = nb_mz_f[rows_f, ord_f]
        s_wf = nb_wf[rows_f, ord_f]

        s_n0 = min(k_f - 1, int(0.15 * k_f))
        s_n1 = max(s_n0 + 1, int(0.55 * k_f))
        w_n = s_wf[:, s_n0:s_n1]
        mz_f_narrow = (s_mzf[:, s_n0:s_n1] * w_n).sum(axis=1) / np.maximum(w_n.sum(axis=1), 1e-8)

        s_w0 = min(k_f - 1, int(0.10 * k_f))
        s_w1 = max(s_w0 + 1, int(0.42 * k_f))
        w_w = s_wf[:, s_w0:s_w1]
        mz_f_wide = (s_mzf[:, s_w0:s_w1] * w_w).sum(axis=1) / np.maximum(w_w.sum(axis=1), 1e-8)

    z_front_target = np.where(is_narrow_c, mz_f_narrow - 0.0004, mz_f_wide - 0.0015)
    z_back = np.clip(np.minimum(mz_back_c, z_front_target - 0.0040), -0.47, 0.45)
    # Cases #316 / #310: mz_back_c is the FAR side of the whole object, so the membrane used to be a
    # wall running through the entire head/plaque depth. After the solid remesh those deep side walls
    # survive as translucent horizontal fins on cheeks/ears (#316) and striped slabs inside holes
    # (#310). The backplate is only meant to be a THIN membrane just behind the surrounding surface:
    # cap its depth to ~2% of the object size.
    z_back = np.maximum(z_back, z_front_target - 0.020)
    z_front = np.clip(z_front_target, z_back + 0.0025, 0.46)

    u_c = cx.astype(np.float32) / float(R)
    v_c = cy.astype(np.float32) / float(R)

    def _pts_at_mz(mz_arr: np.ndarray) -> np.ndarray:
        d_arr = np.maximum(0.05, cam_dist - mz_arr)
        mx_arr = (u_c - 0.5) * 2.0 * d_arr * tan_half
        my_arr = (0.5 - v_c) * 2.0 * d_arr * tan_half
        return np.stack([mx_arr, my_arr, mz_arr], axis=-1).astype(np.float32)

    v_front = _pts_at_mz(z_front)
    v_back = _pts_at_mz(z_back)
    patch_v_np = np.concatenate([v_front, v_back], axis=0)

    corner_id = np.full((R + 1, R + 1), -1, dtype=np.int32)
    corner_id[cy, cx] = np.arange(n_c, dtype=np.int32)

    py, px = np.nonzero(patch_mask)
    tl = corner_id[py, px]
    tr = corner_id[py, px + 1]
    bl = corner_id[py + 1, px]
    br = corner_id[py + 1, px + 1]

    tri_groups = [
        np.stack([tl, bl, br], axis=-1),
        np.stack([tl, br, tr], axis=-1),
        np.stack([tl + n_c, br + n_c, bl + n_c], axis=-1),
        np.stack([tl + n_c, tr + n_c, br + n_c], axis=-1),
    ]

    edge_top = (py == 0) | (~patch_mask[np.maximum(0, py - 1), px])
    if edge_top.any():
        tl_e, tr_e = tl[edge_top], tr[edge_top]
        tri_groups.append(np.stack([tl_e, tr_e, tr_e + n_c], axis=-1))
        tri_groups.append(np.stack([tl_e, tr_e + n_c, tl_e + n_c], axis=-1))

    edge_bot = (py == R - 1) | (~patch_mask[np.minimum(R - 1, py + 1), px])
    if edge_bot.any():
        br_e, bl_e = br[edge_bot], bl[edge_bot]
        tri_groups.append(np.stack([br_e, bl_e, bl_e + n_c], axis=-1))
        tri_groups.append(np.stack([br_e, bl_e + n_c, br_e + n_c], axis=-1))

    edge_right = (px == R - 1) | (~patch_mask[py, np.minimum(R - 1, px + 1)])
    if edge_right.any():
        tr_e, br_e = tr[edge_right], br[edge_right]
        tri_groups.append(np.stack([tr_e, br_e, br_e + n_c], axis=-1))
        tri_groups.append(np.stack([tr_e, br_e + n_c, tr_e + n_c], axis=-1))

    edge_left = (px == 0) | (~patch_mask[py, np.maximum(0, px - 1)])
    if edge_left.any():
        bl_e, tl_e = bl[edge_left], tl[edge_left]
        tri_groups.append(np.stack([bl_e, tl_e, tl_e + n_c], axis=-1))
        tri_groups.append(np.stack([bl_e, tl_e + n_c, bl_e + n_c], axis=-1))

    patch_f_np = np.concatenate(tri_groups, axis=0).astype(np.int32)
    base_v = int(vertices.shape[0])
    patch_v_t = torch.from_numpy(patch_v_np).to(device=vertices.device, dtype=vertices.dtype)
    patch_f_t = torch.from_numpy(patch_f_np + base_v).to(device=faces.device, dtype=faces.dtype)
    return torch.cat([vertices, patch_v_t], dim=0), torch.cat([faces, patch_f_t], dim=0), n_hole_px


def _filter_solid_mesh_components(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    min_ratio: float = 0.002,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Filters small disconnected floaters right after CelloCut (before CuMesh init/decimation/unify)
    without mutating triangle vertex winding or scrambling normals.

    Case #224: additionally drops detached thin poles/slivers/ribbons (high slenderness or
    extreme flatness, clearly detached from the main body by KDTree surface clearance) while
    preserving compact detached parts such as the #158 Toyota Gaia wheels (low slenderness,
    small extent, sitting inside the wheel arches close to the main mesh).
    """
    from scipy import sparse

    n_verts = int(vertices.shape[0])
    n_faces = int(faces.shape[0])
    if n_verts < 4 or n_faces < 4:
        return vertices, faces

    f_np = faces.detach().cpu().numpy()
    e0 = f_np[:, 0]
    e1 = f_np[:, 1]
    e2 = f_np[:, 2]
    rows = np.concatenate([e0, e1, e1, e2, e2, e0])
    cols = np.concatenate([e1, e0, e2, e1, e0, e2])
    adj = sparse.coo_matrix((np.ones(rows.shape[0], dtype=np.int8), (rows, cols)), shape=(n_verts, n_verts))
    n_comp, v_labels = sparse.csgraph.connected_components(adj, directed=False)
    if n_comp <= 1:
        return vertices, faces

    # Case #224 fix: component label must be taken per VERTEX (KDTree clearance queries
    # index vertices), not per face -- mixing the two caused a boolean-index size mismatch
    # (n_faces vs n_verts) that silently skipped the whole sliver/pole analysis.
    v_comp = v_labels  # v_labels is already indexed by vertex id
    f_comp = v_labels[f_np[:, 0]]
    comp_counts = np.bincount(f_comp, minlength=n_comp)
    # Case #158: detached rear wheels on multi-part vehicles (e.g. Toyota Gaia) are
    # ~0.9-1.2% of faces; the old 1.5% threshold deleted them. 0.2% keeps real
    # detached parts while still stripping tiny floating artifacts.
    min_faces = max(250, int(n_faces * min_ratio))
    keep_lut = comp_counts >= min_faces
    main_comp = int(comp_counts.argmax())
    keep_lut[main_comp] = True

    # ---- Case #224: detached sliver/pole/ribbon geometry analysis -------------------------
    # Convert vertices to CPU float32 numpy once; build a KDTree on the (subsampled) main
    # component so per-component clearance queries stay < ~3 ms.
    try:
        if isinstance(vertices, torch.Tensor):
            v_np = vertices.detach().cpu().numpy().astype(np.float32)
        else:
            v_np = np.asarray(vertices, dtype=np.float32)

        main_vert_idx = np.flatnonzero(v_comp == main_comp)
        main_v = v_np[main_vert_idx]
        main_min = main_v.min(axis=0)
        main_max = main_v.max(axis=0)
        main_span = float(max(1e-6, (main_max - main_min).max()))

        from scipy.spatial import cKDTree

        kd_src = main_v
        if len(main_v) > 20000:
            kd_src = main_v[:: max(1, len(main_v) // 20000)]
        tree = cKDTree(kd_src)

        comp_face_mask = f_comp[:, None] == np.arange(n_comp)[None, :]  # (n_faces, n_comp) bool
        drop_lut = np.zeros(n_comp, dtype=bool)
        for cid in range(n_comp):
            if cid == main_comp or not bool(keep_lut[cid]):
                continue
            count = int(comp_counts[cid])
            c_v = v_np[np.flatnonzero(v_comp == cid)]
            if c_v.shape[0] == 0:
                continue
            c_min = c_v.min(axis=0)
            c_max = c_v.max(axis=0)
            ext = np.sort(c_max - c_min)  # e0 <= e1 <= e2: thickness, width, length
            e0_, e1_, e2_ = float(ext[0]), float(ext[1]), float(ext[2])

            c_v_sub = c_v
            if len(c_v_sub) > 2000:
                c_v_sub = c_v_sub[:: max(1, len(c_v_sub) // 2000)]
            min_dist = float(tree.query(c_v_sub, k=1)[0].min())

            slenderness = float(e2_ / max(e1_, 1e-6))
            flatness = float(e2_ / max(e0_, 1e-6))

            pole_like = (slenderness > 7.5) or (e2_ > 0.35 * main_span and e1_ < 0.05 * main_span)
            sheet_like = flatness > 18.0 and e2_ > 0.35 * main_span
            far_debris = min_dist > 0.10 * main_span and count < int(n_faces * 0.05)

            if (pole_like and min_dist > 0.018 * main_span) or (
                sheet_like and min_dist > 0.018 * main_span
            ) or far_debris:
                drop_lut[cid] = True
                print(
                    f"[pixal3d] Dropped detached sliver/pole component: faces={count}, "
                    f"slenderness={slenderness:.2f}, min_dist={min_dist:.4f}",
                    flush=True,
                )

            # Case #249: mid-air floating phantom islands (duplicate hands/blobs).
            # Inside solid_v (before the glTF Y-up swap at the texture export,
            # vertices[:, 1], vertices[:, 2] = vertices[:, 2], -vertices[:, 1]),
            # axis 2 (Z) is vertical UP: main_min[2] is the floor/feet,
            # main_max[2] is the head. Ground-level detached parts (#158 wheels)
            # touch main_floor and are therefore preserved.
            main_floor_z = float(main_min[2])
            main_height_z = float(main_max[2] - main_min[2])
            floating_phantom = (
                count < int(n_faces * 0.045)
                and float(c_min[2]) > main_floor_z + 0.08 * main_height_z
                and min_dist > 0.008 * main_span
            )
            if floating_phantom:
                drop_lut[cid] = True
                print(
                    f"[pixal3d] Dropped mid-air floating phantom component: faces={count}, "
                    f"floor_z={float(c_min[2]):.4f} (main_floor={main_floor_z:.4f}), "
                    f"min_dist={min_dist:.4f}",
                    flush=True,
                )

        keep_lut = keep_lut & ~drop_lut
    except Exception as sliver_exc:
        print(f"[pixal3d] Notice: sliver/pole geometry analysis skipped: {sliver_exc}", flush=True)

    keep_mask = keep_lut[f_comp]
    if bool(keep_mask.all()):
        return vertices, faces

    kept_f_np = f_np[keep_mask]
    if kept_f_np.shape[0] < 4:
        return vertices, faces

    used_v, inverse = np.unique(kept_f_np.ravel(), return_inverse=True)
    used_v_t = torch.from_numpy(used_v).to(device=vertices.device, dtype=torch.long)
    new_v = vertices[used_v_t].contiguous()
    new_f = torch.from_numpy(np.ascontiguousarray(inverse.reshape(-1, 3), dtype=np.int64)).to(
        device=faces.device, dtype=faces.dtype
    )
    print(
        f"[pixal3d] Pre-decimation component filter: kept {int(new_f.shape[0])}/{n_faces} faces "
        f"({n_comp} -> {int(keep_lut.sum())} comps)",
        flush=True,
    )
    return new_v, new_f


def _split_large_chart_cpu(
    verts_i: torch.Tensor,
    faces_i: torch.Tensor,
    vmap_i: torch.Tensor,
    max_faces: int = 10_000,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Split oversized flat UV clusters along longest bbox axis so xatlas stays O(N) instead of O(N^2)."""
    if faces_i.shape[0] <= max_faces:
        return [(verts_i, faces_i, vmap_i)]

    v_np = verts_i.numpy()
    f_np = faces_i.numpy()
    vm_np = vmap_i.numpy()
    work: List[np.ndarray] = [f_np]
    out: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    while work:
        sub_f = work.pop()
        if sub_f.shape[0] == 0:
            continue
        if sub_f.shape[0] <= max_faces:
            used_v, inv = np.unique(sub_f.ravel(), return_inverse=True)
            sub_verts = torch.from_numpy(np.ascontiguousarray(v_np[used_v], dtype=np.float32))
            sub_faces = torch.from_numpy(np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int32))
            sub_vmap = torch.from_numpy(np.ascontiguousarray(vm_np[used_v]))
            out.append((sub_verts, sub_faces, sub_vmap))
            continue

        centroids = v_np[sub_f].mean(axis=1)
        span = centroids.max(axis=0) - centroids.min(axis=0)
        axis = int(np.argmax(span))
        order = np.argsort(centroids[:, axis], kind="mergesort")
        half = len(order) // 2
        work.append(sub_f[order[half:]])
        work.append(sub_f[order[:half]])

    return out


def _fast_bounded_uv_unwrap(
    cm: Any,
    max_cluster_faces: int = 10_000,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU chart clustering with bounded cluster size so CPU xatlas never stalls on large flat slabs."""
    from cumesh.xatlas import Atlas

    t_uv = time.time()
    cm.remove_degenerate_faces()
    cm.compute_charts(
        threshold_cone_half_angle_rad=float(np.radians(65.0)),
        refine_iterations=12,
        global_iterations=2,
        smooth_strength=1,
        area_penalty_weight=0.5,
    )
    new_vertices, new_faces = cm.read()
    num_charts, _charts_id, chart_vmap, chart_faces, chart_vertex_offset, chart_face_offset = cm.read_atlas_charts()

    chart_vertices = new_vertices[chart_vmap].cpu().float()
    chart_faces = chart_faces.cpu().int()
    chart_vertex_offset = chart_vertex_offset.cpu()
    chart_face_offset = chart_face_offset.cpu()
    chart_vmap = chart_vmap.cpu()

    atlas = Atlas()
    sub_vmaps: List[torch.Tensor] = []
    split_count = 0
    max_orig = 0

    for i in range(int(num_charts)):
        f0 = int(chart_face_offset[i])
        f1 = int(chart_face_offset[i + 1])
        v0 = int(chart_vertex_offset[i])
        v1 = int(chart_vertex_offset[i + 1])
        if f1 <= f0 or v1 <= v0:
            continue
        c_faces = (chart_faces[f0:f1] - v0).contiguous()
        c_verts = chart_vertices[v0:v1].contiguous()
        c_vmap = chart_vmap[v0:v1].contiguous()
        n_f = int(c_faces.shape[0])
        if n_f > max_orig:
            max_orig = n_f
        if n_f > max_cluster_faces:
            split_count += 1
        for sv, sf, svm in _split_large_chart_cpu(c_verts, c_faces, c_vmap, max_faces=max_cluster_faces):
            atlas.add_mesh(sv, sf)
            sub_vmaps.append(svm)

    atlas.compute_charts()
    atlas.pack_charts()

    vmaps: List[torch.Tensor] = []
    faces_list: List[torch.Tensor] = []
    uvs_list: List[torch.Tensor] = []
    cnt = 0
    for i in range(len(sub_vmaps)):
        vmap, x_faces, x_uvs = atlas.get_mesh(i)
        vmaps.append(sub_vmaps[i][vmap.long()])
        faces_list.append(x_faces + cnt)
        uvs_list.append(x_uvs)
        cnt += int(vmap.shape[0])

    vmaps_t = torch.cat(vmaps, dim=0)
    out_verts = new_vertices.cpu()[vmaps_t.long()]
    out_faces = torch.cat(faces_list, dim=0)
    out_uvs = torch.cat(uvs_list, dim=0)
    print(
        f"[pixal3d] Bounded UV unwrap: {int(num_charts)} -> {len(sub_vmaps)} sub-charts "
        f"(split {split_count} >{max_cluster_faces}, max_orig={max_orig}) in {time.time() - t_uv:.2f}s",
        flush=True,
    )
    return out_verts, out_faces, out_uvs, vmaps_t


def _solid_to_glb(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    attr_volume: torch.Tensor,
    coords: torch.Tensor,
    attr_layout: Dict[str, slice],
    grid_size: Any,
    aabb: Any,
    decimation_target: int,
    texture_size: int,
    remesh: bool = True,
    remesh_band: float = 1.0,
    remesh_project: float = 0.55,
    silhouette_rgba: Optional[Image.Image] = None,
    camera_params: Optional[Dict[str, float]] = None,
    is_mv: bool = False,
) -> Any:
    """
    Watertight solid GLB extractor combining:
    1. Official ComfyUI CelloCut (`sign_mode='solid'`, arXiv 2605.17853) narrow-band Dual Contouring
       accelerated by CuMesh CUDA BVH — strips inner hollow double-shells, floating crumbs, and seals
       all through-tunnel pinholes into a single watertight 2-manifold solid while snapping outer detail
       (`project_back`) to the full 1536_cascade surface.
    2. 3D cKDTree nearest-occupied-voxel fallback for unsampled/closed-pinhole texels (zero 2D UV
       cross-chart color bleeding across face/hair UV islands).
    """
    import cv2
    import cumesh
    import nvdiffrast.torch as dr
    import scipy.spatial
    import trimesh
    import trimesh.visual
    from flex_gemm.ops.grid_sample import grid_sample_3d

    aabb_t = torch.tensor(aabb, dtype=torch.float32, device=coords.device)
    if isinstance(grid_size, int):
        grid_t = torch.tensor([grid_size, grid_size, grid_size], dtype=torch.int32, device=coords.device)
    elif isinstance(grid_size, (list, tuple, np.ndarray)):
        grid_t = torch.tensor(grid_size, dtype=torch.int32, device=coords.device)
    else:
        grid_t = grid_size.to(device=coords.device, dtype=torch.int32)
    voxel_size = (aabb_t[1] - aabb_t[0]) / grid_t

    vertices = vertices.cuda().float().contiguous()
    faces = faces.cuda().int().contiguous()

    cm = cumesh.CuMesh()
    cm.init(vertices, faces)
    cm.remove_small_connected_components(2e-3)
    cm.fill_holes(max_hole_perimeter=4e-2)
    orig_vertices, orig_faces = cm.read()

    # Build BVH strictly on real Stage-2 decoded mesh BEFORE any backplate sealing so texture projection
    # always snaps onto occupied 1536_cascade surface triangles instead of synthetic air triangles.
    bvh = cumesh.cuBVH(orig_vertices, orig_faces)

    remesh_vertices, remesh_faces = orig_vertices, orig_faces
    if remesh and silhouette_rgba is not None and camera_params is not None:
        try:
            remesh_vertices, remesh_faces, sealed_px = _seal_residual_interior_backplate_gpu(
                orig_vertices, orig_faces, silhouette_rgba, camera_params
            )
            if sealed_px > 0:
                print(
                    f"[pixal3d] Silhouette Level-2 backplate sealed {sealed_px} residual interior px before CelloCut",
                    flush=True,
                )
        except Exception as weld_exc:
            print(f"[pixal3d] Notice: Level-2 backplate sealer skipped: {weld_exc}", flush=True)

    if remesh:
        center = aabb_t.mean(dim=0)
        scale = float((aabb_t[1] - aabb_t[0]).max().item())
        full_res = int(grid_t.max().item())
        solid_ok = False
        try:
            import cellocut_remesh

            t_rem = time.time()
            dc_res = min(full_res, 1024)
            dc_band = max(float(remesh_band), 0.60)
            rs_scale = (dc_res + 3.0 * dc_band) / dc_res * scale
            eff_proj = max(0.0, min(float(remesh_project), 0.85))
            try:
                solid_v, solid_f, _ = cellocut_remesh.remesh_narrow_band_dc(
                    remesh_vertices,
                    remesh_faces.long(),
                    resolution=dc_res,
                    band=dc_band,
                    project_back=eff_proj,
                    qef=False,
                    sign_mode="solid",
                    fill=20.0,
                    smooth_iters=2,
                    smooth_lambda=0.38,
                    smooth_mu=-0.40,
                    # Case #158: 1.0% dropped detached rear wheels on multi-part
                    # vehicles (Toyota Gaia, ~0.9-1.2% of faces); 0.1% preserves
                    # them while still stripping tiny floating artifacts.
                    drop_small_components=0.001,
                    drop_inverted_components=True,
                    drop_enclosed_components=True,
                    center=center,
                    scale=rs_scale,
                )
            except torch.cuda.OutOfMemoryError:
                # Retry once at the conservative 640/1.0 settings after freeing VRAM.
                print(
                    f"[pixal3d] Notice: CelloCut solid DC OOM at res={dc_res}, band={dc_band}; "
                    f"retrying at res={min(full_res, 640)}, band=1.0",
                    flush=True,
                )
                torch.cuda.empty_cache()
                dc_res = min(full_res, 640)
                dc_band = 1.0
                rs_scale = (dc_res + 3.0 * dc_band) / dc_res * scale
                solid_v, solid_f, _ = cellocut_remesh.remesh_narrow_band_dc(
                    remesh_vertices,
                    remesh_faces.long(),
                    resolution=dc_res,
                    band=dc_band,
                    project_back=eff_proj,
                    qef=False,
                    sign_mode="solid",
                    fill=20.0,
                    smooth_iters=2,
                    smooth_lambda=0.38,
                    smooth_mu=-0.40,
                    drop_small_components=0.001,
                    drop_inverted_components=True,
                    drop_enclosed_components=True,
                    center=center,
                    scale=rs_scale,
                )
            if solid_v.shape[0] > 100 and solid_f.shape[0] > 100:
                try:
                    solid_v, solid_f = _filter_solid_mesh_components(solid_v, solid_f)
                except Exception as comp_exc:
                    print(f"[pixal3d] Notice: pre-decimation component filter skipped: {comp_exc}", flush=True)
                cm.init(solid_v.cuda().float().contiguous(), solid_f.cuda().int().contiguous())
                solid_ok = True
                print(
                    f"[pixal3d] CelloCut solid DC (res={dc_res}, band={dc_band}, proj={eff_proj:.2f}, smooth=2): "
                    f"{solid_v.shape[0]} verts, {solid_f.shape[0]} faces in {time.time() - t_rem:.2f}s",
                    flush=True,
                )
        except Exception as rem_exc:
            print(f"[pixal3d] Warning: CelloCut solid DC fallback to UDF DC: {rem_exc}", flush=True)

        if not solid_ok:
            cm.init(
                *cumesh.remeshing.remesh_narrow_band_dc(
                    orig_vertices,
                    orig_faces,
                    center=center,
                    scale=(full_res + 3 * remesh_band) / full_res * scale,
                    resolution=full_res,
                    band=remesh_band,
                    project_back=0.0,
                    verbose=False,
                    bvh=bvh,
                )
            )

        cm.simplify(decimation_target, verbose=False)
        cm.remove_duplicate_faces()
        cm.repair_non_manifold_edges()
        cm.remove_small_connected_components(2e-3)
        cm.fill_holes(max_hole_perimeter=3e-2)
        cm.remove_small_connected_components(2e-3)
        cm.unify_face_orientations()
    else:
        cm.simplify(decimation_target * 3, verbose=False)
        cm.remove_duplicate_faces()
        cm.repair_non_manifold_edges()
        cm.remove_small_connected_components(1e-5)
        cm.fill_holes(max_hole_perimeter=3e-2)
        cm.simplify(decimation_target, verbose=False)
        cm.remove_duplicate_faces()
        cm.repair_non_manifold_edges()
        cm.remove_small_connected_components(2e-3)
        cm.fill_holes(max_hole_perimeter=3e-2)
        cm.unify_face_orientations()

    try:
        out_vertices, out_faces, out_uvs, out_vmaps = _fast_bounded_uv_unwrap(cm, max_cluster_faces=10_000)
    except Exception as uv_exc:
        print(f"[pixal3d] Warning: bounded UV unwrap fallback to standard uv_unwrap: {uv_exc}", flush=True)
        out_vertices, out_faces, out_uvs, out_vmaps = cm.uv_unwrap(
            compute_charts_kwargs={
                "threshold_cone_half_angle_rad": np.radians(90.0),
                "refine_iterations": 0,
                "global_iterations": 1,
                "smooth_strength": 1,
            },
            return_vmaps=True,
            verbose=False,
        )
    out_vertices = out_vertices.cuda()
    out_faces = out_faces.cuda()
    out_uvs = out_uvs.cuda()
    out_vmaps = out_vmaps.cuda()
    cm.compute_vertex_normals()
    out_normals = cm.read_vertex_normals()[out_vmaps]

    ctx = dr.RasterizeCudaContext()
    uvs_rast = torch.cat(
        [out_uvs * 2 - 1, torch.zeros_like(out_uvs[:, :1]), torch.ones_like(out_uvs[:, :1])],
        dim=-1,
    ).unsqueeze(0)
    rast = torch.zeros((1, texture_size, texture_size, 4), device="cuda", dtype=torch.float32)
    for i in range(0, out_faces.shape[0], 100000):
        rast_chunk, _ = dr.rasterize(
            ctx,
            uvs_rast,
            out_faces[i : i + 100000],
            resolution=[texture_size, texture_size],
        )
        mask_chunk = rast_chunk[..., 3:4] > 0
        rast_chunk[..., 3:4] += i
        rast = torch.where(mask_chunk, rast_chunk, rast)

    mask = rast[0, ..., 3] > 0
    pos = dr.interpolate(out_vertices.unsqueeze(0), rast, out_faces)[0][0]
    valid_pos = pos[mask]

    _, face_id, uvw = bvh.unsigned_distance(valid_pos, return_uvw=True)
    orig_tri_verts = orig_vertices[orig_faces[face_id.long()]]
    valid_pos = (orig_tri_verts * uvw.unsqueeze(-1)).sum(dim=1)

    sampled = grid_sample_3d(
        attr_volume,
        torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1),
        shape=torch.Size([1, attr_volume.shape[1], *grid_t.tolist()]),
        grid=((valid_pos - aabb_t[0]) / voxel_size).reshape(1, -1, 3),
        mode="trilinear",
    ).reshape(-1, attr_volume.shape[1])

    # 3D nearest-occupied-voxel fallback for unsampled/closed-pinhole or void-black texels (zero 2D UV bleed)
    try:
        bc_slice = attr_layout["base_color"]
        if "alpha" in attr_layout:
            alpha_vals = sampled[:, attr_layout["alpha"]].reshape(-1)
        else:
            alpha_vals = torch.ones(sampled.shape[0], device=sampled.device, dtype=sampled.dtype)

        if coords.shape[0] > 0:
            vox_rgb = attr_volume[:, bc_slice]
            vox_max = vox_rgb.max(dim=-1).values
            non_void_ratio = float((vox_max >= 0.035).float().mean().item())
            if non_void_ratio >= 0.85:
                donor_mask = vox_max >= 0.035
                sampled_max = sampled[:, bc_slice].max(dim=-1).values
                miss = (alpha_vals < 0.85) | (sampled_max < 0.035)
            else:
                donor_mask = torch.ones(coords.shape[0], device=coords.device, dtype=torch.bool)
                miss = alpha_vals < 0.85

            n_miss = int(miss.sum().item())
            if n_miss > 0 and bool(donor_mask.any()):
                donor_mask_np = donor_mask.detach().cpu().numpy()
                donor_indices = np.flatnonzero(donor_mask_np)
                donor_indices_t = torch.from_numpy(donor_indices).to(
                    device=attr_volume.device, dtype=torch.long
                )
                vox_world_t = (coords.float() + 0.5) * voxel_size.float() + aabb_t[0].float()
                donor_pts_cuda = vox_world_t[donor_mask].float()
                miss_pts_cuda = valid_pos[miss].float()
                k_nn = min(8, donor_pts_cuda.shape[0])
                try:
                    # GPU chunked cdist nearest-voxel search (replaces the slow
                    # single-core scipy cKDTree on CPU).
                    out_idx = torch.empty(
                        (miss_pts_cuda.shape[0], k_nn),
                        dtype=torch.long,
                        device=miss_pts_cuda.device,
                    )
                    out_d = torch.empty(
                        (miss_pts_cuda.shape[0], k_nn),
                        dtype=torch.float32,
                        device=miss_pts_cuda.device,
                    )
                    for _s in range(0, miss_pts_cuda.shape[0], 4096):
                        _chunk = miss_pts_cuda[_s : _s + 4096]
                        _dists = torch.cdist(_chunk, donor_pts_cuda)
                        _topv, _topi = torch.topk(_dists, k=k_nn, dim=1, largest=False)
                        out_idx[_s : _s + _chunk.shape[0]] = _topi
                        out_d[_s : _s + _chunk.shape[0]] = _topv
                    mapped_idx = donor_indices_t[out_idx.reshape(-1)].reshape(
                        miss_pts_cuda.shape[0], k_nn
                    )
                    if k_nn == 1:
                        fill_attrs = attr_volume[mapped_idx.squeeze(1)]
                    else:
                        w = 1.0 / torch.clamp(out_d, min=1e-5)
                        w = w / w.sum(dim=-1, keepdim=True)
                        w_t = w.to(device=attr_volume.device, dtype=sampled.dtype).unsqueeze(-1)
                        nb_attrs = attr_volume[mapped_idx].to(sampled.dtype)
                        fill_attrs = (nb_attrs * w_t).sum(dim=1)
                except Exception as gpu_nn_exc:
                    print(
                        f"[pixal3d] Notice: GPU cdist voxel NN failed, CPU cKDTree fallback: {gpu_nn_exc}",
                        flush=True,
                    )
                    donor_pts = vox_world_t.detach().cpu().numpy()[donor_mask_np]
                    miss_pts = miss_pts_cuda.detach().cpu().numpy()
                    tree3d = scipy.spatial.cKDTree(donor_pts)
                    d_nn, idx_nn = tree3d.query(miss_pts, k=k_nn, workers=-1)
                    if k_nn == 1:
                        mapped_idx = torch.from_numpy(donor_indices[idx_nn]).to(
                            attr_volume.device, dtype=torch.long
                        )
                        fill_attrs = attr_volume[mapped_idx]
                    else:
                        w = 1.0 / np.maximum(d_nn.astype(np.float32), 1e-5)
                        w /= w.sum(axis=-1, keepdims=True)
                        w_t = torch.from_numpy(w).to(device=attr_volume.device, dtype=sampled.dtype).unsqueeze(-1)
                        mapped_idx = torch.from_numpy(donor_indices[idx_nn]).to(attr_volume.device, dtype=torch.long)
                        nb_attrs = attr_volume[mapped_idx].to(sampled.dtype)
                        fill_attrs = (nb_attrs * w_t).sum(dim=1)
                sampled[miss] = fill_attrs.to(sampled.dtype)
                print(
                    f"[pixal3d] 3D-nearest voxel filled {n_miss} sparse/void-black texels (non_void={non_void_ratio:.3f})",
                    flush=True,
                )
    except Exception as nn_exc:
        print(f"[pixal3d] Notice: 3D-nearest texel fallback skipped: {nn_exc}", flush=True)

    attrs = torch.zeros(texture_size, texture_size, attr_volume.shape[1], device="cuda", dtype=sampled.dtype)
    attrs[mask] = sampled

    # Seam padding ONLY outside UV islands (never modifies interior texels): 4
    # iterations of fast GPU 3x3 masked-average dilation on CUDA that ONLY
    # writes ~mask background seam pixels. Replaces 3 slow single-core
    # cv2.inpaint(TELEA) calls at 4096x4096 (~20s CPU stall).
    import torch.nn.functional as F

    if bool((~mask).any()):
        mask_work = mask.clone()
        mask_f = mask_work.float().unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        filled_f = attrs.float().permute(2, 0, 1).unsqueeze(0) * mask_f
        for _ in range(4):
            if not bool((~mask_work).any()):
                break
            nbr_has_fill = F.max_pool2d(mask_f, kernel_size=3, stride=1, padding=1) > 0
            den = F.avg_pool2d(mask_f, kernel_size=3, stride=1, padding=1)
            num = F.avg_pool2d(filled_f, kernel_size=3, stride=1, padding=1)
            avg = (num / den.clamp(min=1e-6))[0].permute(1, 2, 0).to(attrs.dtype)
            upd = (~mask_work) & nbr_has_fill[0, 0]
            if not bool(upd.any()):
                break
            attrs = torch.where(upd.unsqueeze(-1), avg, attrs)
            mask_work = mask_work | upd
            mask_f = mask_work.float().unsqueeze(0).unsqueeze(0)
            filled_f = attrs.float().permute(2, 0, 1).unsqueeze(0) * mask_f

    base_color = np.clip(attrs[..., attr_layout["base_color"]].float().cpu().numpy() * 255, 0, 255).astype(np.uint8)
    metallic = np.clip(attrs[..., attr_layout["metallic"]].float().cpu().numpy() * 255, 0, 255).astype(np.uint8).reshape(texture_size, texture_size, 1)
    roughness = np.clip(attrs[..., attr_layout["roughness"]].float().cpu().numpy() * 255, 0, 255).astype(np.uint8).reshape(texture_size, texture_size, 1)
    opaque_alpha = np.full((*base_color.shape[:2], 1), 255, dtype=np.uint8)

    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(np.concatenate([base_color, opaque_alpha], axis=-1)),
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicRoughnessTexture=Image.fromarray(
            np.concatenate([np.zeros_like(metallic), roughness, metallic], axis=-1)
        ),
        metallicFactor=1.0,
        roughnessFactor=1.0,
        alphaMode="OPAQUE",
        doubleSided=True,
    )

    vertices_np = out_vertices.cpu().numpy()
    faces_np = out_faces.cpu().numpy()
    uvs_np = out_uvs.cpu().numpy()
    normals_np = out_normals.cpu().numpy()

    vertices_np[:, 1], vertices_np[:, 2] = vertices_np[:, 2], -vertices_np[:, 1]
    normals_np[:, 1], normals_np[:, 2] = normals_np[:, 2], -normals_np[:, 1]
    uvs_np[:, 1] = 1 - uvs_np[:, 1]

    return trimesh.Trimesh(
        vertices=vertices_np,
        faces=faces_np,
        vertex_normals=normals_np,
        process=False,
        visual=trimesh.visual.TextureVisuals(uv=uvs_np, material=material),
    )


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
    is_mv: bool = False,
    silhouette_rgba: Optional[Image.Image] = None,
    silhouette_camera_params: Optional[Dict[str, float]] = None,
) -> int:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eff_sil_rgba = silhouette_rgba if silhouette_rgba is not None else front_hi_rgba
    eff_sil_cam = silhouette_camera_params if silhouette_camera_params is not None else front_camera_params

    def _run_to_glb(dec: int, tex: int) -> Any:
        return _solid_to_glb(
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
            silhouette_rgba=eff_sil_rgba,
            camera_params=eff_sil_cam,
            is_mv=is_mv,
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
            try:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            except Exception:
                pass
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
                # Не роняем уже собранный GLB: при нехватке памяти (OOM в .cuda()) пайплайн
                # дозагрузится на GPU в конце job / в начале следующего (get_single_pipeline self-heal).
                _restore_pipeline_to_gpu(active_pipe)

    glb.apply_transform(PIXAL3D_GLB_ROT)
    _ensure_opaque_pbr_alpha(glb)
    if front_hi_rgba is not None and front_camera_params is not None:
        _enhance_front_texture_gpu(glb, front_hi_rgba, front_camera_params, is_mv=is_mv)
        _ensure_opaque_pbr_alpha(glb)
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
    is_mv: bool = False,
    silhouette_rgba: Optional[Image.Image] = None,
    silhouette_camera_params: Optional[Dict[str, float]] = None,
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
            is_mv=is_mv,
            silhouette_rgba=silhouette_rgba,
            silhouette_camera_params=silhouette_camera_params,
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


def _export_autotune_cache_b64() -> Optional[str]:
    """Flush FlexGEMM autotune cache and return gzipped base64 for harvesting baked RTX 5090 configs."""
    try:
        import flex_gemm.utils as _fg_utils

        _fg_utils.save_autotune_cache(RUNTIME_AUTOTUNE_CACHE)
    except Exception as exc:
        print(f"[pixal3d] Notice: save_autotune_cache skipped: {exc}", flush=True)

    if not os.path.isfile(RUNTIME_AUTOTUNE_CACHE):
        return None
    try:
        with open(RUNTIME_AUTOTUNE_CACHE, "rb") as fh:
            raw_bytes = fh.read()
        if not raw_bytes:
            return None
        return base64.b64encode(gzip.compress(raw_bytes, compresslevel=6)).decode("ascii")
    except Exception as exc:
        print(f"[pixal3d] Warning: could not read autotune cache: {exc}", flush=True)
        return None


def _make_synthetic_warmup_rgba(size: int = 512) -> Image.Image:
    """Create a deterministic shaded sphere RGBA image offline for zero-network boot kernel warmup."""
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    r2 = xx * xx + yy * yy
    rad = 0.72
    inside = r2 <= rad * rad
    nz = np.sqrt(np.clip(rad * rad - r2, 0.0, None)) / rad
    nx = np.where(inside, xx / rad, 0.0)
    ny = np.where(inside, yy / rad, 0.0)
    shade = np.clip(0.35 + 0.65 * np.maximum(0.0, 0.35 * nx - 0.55 * ny + 0.75 * nz), 0.0, 1.0)

    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., 0] = np.where(inside, np.clip(shade * 225.0, 0, 255), 0).astype(np.uint8)
    rgba[..., 1] = np.where(inside, np.clip(shade * 195.0, 0, 255), 0).astype(np.uint8)
    rgba[..., 2] = np.where(inside, np.clip(shade * 165.0, 0, 255), 0).astype(np.uint8)
    rgba[..., 3] = np.where(inside, 255, 0).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def _preload_moge_model() -> None:
    global _MOGE_MODEL
    if _MOGE_MODEL is not None:
        return
    from moge.model.v2 import MoGeModel

    moge_pt = os.path.join(MOGE2_LOCAL_DIR, "model.pt")
    moge_src = moge_pt if os.path.isfile(moge_pt) else MOGE2_MODEL_ID
    _MOGE_MODEL = MoGeModel.from_pretrained(moge_src).eval()


def _warmup_on_boot() -> None:
    """Seed FlexGEMM autotune cache + preload MoGe-2 on CPU; skip slow full pipe.run() when baked cache is present."""
    global _BOOT_METRICS
    _BOOT_METRICS["autotune_seeded"] = _AUTOTUNE_SEEDED
    if not torch.cuda.is_available():
        return

    t0 = time.time()
    pipe: Any = None
    mesh_list: Any = None
    mesh: Any = None
    try:
        try:
            import flex_gemm.utils as _fg_utils

            if os.path.isfile(RUNTIME_AUTOTUNE_CACHE) and hasattr(_fg_utils, "load_autotune_cache"):
                _fg_utils.load_autotune_cache(RUNTIME_AUTOTUNE_CACHE)
        except Exception as load_exc:
            print(f"[pixal3d] Notice: load_autotune_cache skipped: {load_exc}", flush=True)

        if PRELOAD_PIPELINE_MODE != "mv":
            _preload_moge_model()

        if _AUTOTUNE_SEEDED and os.environ.get("FORCE_FULL_KERNEL_WARMUP", "0") != "1":
            _BOOT_METRICS["kernel_warmup_mode"] = f"fast_baked_autotune_{PRELOAD_PIPELINE_MODE}"
            _BOOT_METRICS["kernel_warmup_sec"] = round(time.time() - t0, 2)
            print(
                f"[pixal3d] Fast boot warmup complete in {_BOOT_METRICS['kernel_warmup_sec']}s "
                f"(mode={PRELOAD_PIPELINE_MODE}, autotune_seeded={_AUTOTUNE_SEEDED})",
                flush=True,
            )
            return

        from flex_gemm.ops.grid_sample import grid_sample_3d

        pipe = get_single_pipeline()
        synth_rgba = _make_synthetic_warmup_rgba(512)
        img_prep = pipe.preprocess_image(synth_rgba)
        cam_params = _estimate_camera_params(img_prep, manual_fov=-1.0)

        with torch.inference_mode():
            mesh_list, (_, _, grid_res) = pipe.run(
                img_prep,
                camera_params=cam_params,
                seed=42,
                sparse_structure_sampler_params={
                    "steps": 2,
                    "guidance_strength": 7.5,
                    "guidance_rescale": 0.7,
                    "rescale_t": 5.0,
                },
                shape_slat_sampler_params={
                    "steps": 2,
                    "guidance_strength": 7.5,
                    "guidance_rescale": 0.5,
                    "rescale_t": 3.0,
                },
                tex_slat_sampler_params={
                    "steps": 2,
                    "guidance_strength": 1.0,
                    "guidance_rescale": 0.0,
                    "rescale_t": 3.0,
                },
                preprocess_image=False,
                return_latent=True,
                pipeline_type="1536_cascade",
                max_num_tokens=49152,
            )
            mesh = mesh_list[0]
            if getattr(mesh, "coords", None) is not None and mesh.coords.shape[0] > 0:
                grid_t = (
                    torch.tensor([grid_res, grid_res, grid_res], dtype=torch.int32, device=mesh.coords.device)
                    if isinstance(grid_res, int)
                    else torch.as_tensor(grid_res, dtype=torch.int32, device=mesh.coords.device)
                )
                probe_pts = (mesh.coords[: min(1024, mesh.coords.shape[0])].float() + 0.5).reshape(1, -1, 3)
                _ = grid_sample_3d(
                    mesh.attrs,
                    torch.cat([torch.zeros_like(mesh.coords[:, :1]), mesh.coords], dim=-1),
                    shape=torch.Size([1, mesh.attrs.shape[1], *grid_t.tolist()]),
                    grid=probe_pts,
                    mode="trilinear",
                )

        try:
            import flex_gemm.utils as _fg_utils

            _fg_utils.save_autotune_cache(RUNTIME_AUTOTUNE_CACHE)
        except Exception as save_exc:
            print(f"[pixal3d] Notice: boot autotune save skipped: {save_exc}", flush=True)

        _BOOT_METRICS["kernel_warmup_mode"] = "full_pipe_run"
        _BOOT_METRICS["kernel_warmup_sec"] = round(time.time() - t0, 2)
        print(
            f"[pixal3d] Boot kernel + MoGe-2 warmup complete in {_BOOT_METRICS['kernel_warmup_sec']}s (autotune_seeded={_AUTOTUNE_SEEDED})",
            flush=True,
        )
    except Exception as exc:
        _BOOT_METRICS["kernel_warmup_sec"] = round(time.time() - t0, 2)
        _BOOT_METRICS["kernel_warmup_error"] = str(exc)[:300]
        print(f"[pixal3d] Warning: boot kernel warmup skipped: {exc}", flush=True)
    finally:
        try:
            del mesh_list
            del mesh
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            except Exception:
                pass
        if pipe is not None:
            _restore_pipeline_to_gpu(pipe)


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    global _JOBS_SERVED
    t_start = time.time()
    inp = job.get("input") or {}
    job_id = job.get("id") or uuid.uuid4().hex
    _JOBS_SERVED += 1
    is_first_job = _JOBS_SERVED == 1

    if inp.get("warmup_only"):
        warm_mode = str(inp.get("warmup_mode") or PRELOAD_PIPELINE_MODE).strip().lower()
        if warm_mode == "mv":
            get_mv_pipeline()
        else:
            get_single_pipeline()
        out_warm: Dict[str, Any] = {
            "ok": True,
            "engine": "pixal3d",
            "warmed": True,
            "active_gpu_mode": _ACTIVE_GPU_MODE,
            "is_first_job": is_first_job,
            "boot_metrics": _BOOT_METRICS,
            "elapsed_sec": round(time.time() - t_start, 2),
        }
        if inp.get("export_autotune_cache"):
            out_warm["autotune_cache_gz_base64"] = _export_autotune_cache_b64()
            out_warm["device_name"] = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
        return out_warm

    pipeline_type = str(inp.get("pipeline_type") or "1536_cascade")
    if pipeline_type not in VALID_PIPELINE_TYPES:
        pipeline_type = "1536_cascade"

    randomize_seed = bool(inp.get("randomize_seed", True))
    seed = random.randint(0, 2**31 - 1) if randomize_seed or inp.get("seed") is None else int(inp["seed"])
    texture_size = max(512, min(4096, int(inp.get("texture_size", 4096))))
    decimation_target = max(50_000, min(1_000_000, int(inp.get("decimation_target", 1_000_000))))
    upload_url = str(inp.get("upload_url") or "").strip()
    public_glb_url = str(inp.get("public_glb_url") or "").strip() or None
    remesh = bool(inp.get("remesh", True))
    remesh_band = float(inp.get("remesh_band", 0.60))
    remesh_project = float(inp.get("remesh_project", 0.68))
    manual_fov = float(inp.get("manual_fov", -1.0))
    max_num_tokens = int(inp.get("max_num_tokens", 57344))

    views_input = inp.get("views")
    is_mv = isinstance(views_input, list) and len(views_input) >= 2

    steps_default = int(inp.get("steps", 20))
    ss_params = {"steps": steps_default, "guidance_strength": 7.5, "guidance_rescale": 0.7, "rescale_t": 5.0}
    shape_params = {"steps": steps_default, "guidance_strength": 7.5, "guidance_rescale": 0.5, "rescale_t": 3.0}
    default_tex_cap = 12 if is_mv else 14
    tex_steps = min(steps_default, default_tex_cap) if "steps" in inp else default_tex_cap
    tex_params = {"steps": tex_steps, "guidance_strength": 1.0, "guidance_rescale": 0.0, "rescale_t": 3.0}
    if isinstance(inp.get("sparse_structure_sampler_params"), dict):
        ss_params.update(inp["sparse_structure_sampler_params"])
    if isinstance(inp.get("shape_slat_sampler_params"), dict):
        shape_params.update(inp["shape_slat_sampler_params"])
    if isinstance(inp.get("tex_slat_sampler_params"), dict):
        tex_params.update(inp["tex_slat_sampler_params"])

    workdir = tempfile.mkdtemp(prefix=f"pixal3d_{job_id}_")
    pipeline: Any = None
    try:
        t_gen = time.time()
        torch.manual_seed(seed)

        front_hi_rgba: Optional[Image.Image] = None
        front_camera_params: Optional[Dict[str, float]] = None
        silhouette_rgba: Optional[Image.Image] = None
        silhouette_camera_params: Optional[Dict[str, float]] = None

        if is_mv:
            with ThreadPoolExecutor(max_workers=4) as _vpool:
                rgba_views = list(_vpool.map(load_input_image, views_input[:4]))
            rgba_views = [
                _strip_cast_ground_shadow_rgba(v) if _has_alpha_cutout(v) else v
                for v in rgba_views
            ]
            pipeline = get_mv_pipeline()
            pipeline._silhouette_guard_ctx = None
            raw_transforms = inp.get("transforms")
            is_canonical_4 = len(rgba_views) == 4 and (
                not raw_transforms
                or (
                    isinstance(raw_transforms, list)
                    and len(raw_transforms) == 4
                    and float(
                        np.max(
                            np.abs(
                                np.asarray(raw_transforms, dtype=np.float32)
                                - np.asarray(CANONICAL_TRANSFORMS_4, dtype=np.float32)
                            )
                        )
                    )
                    < 1e-3
                )
            )
            if is_canonical_4:
                rgba_views = _canonicalize_mv_views(rgba_views)
                mv_transforms_arg = None
            elif not raw_transforms:
                rgba_views = _canonicalize_mv_views(rgba_views)
                mv_transforms_arg = None
            else:
                rgba_views = _align_side_profiles_projective_consistency(rgba_views)
                rgba_views = _clip_rear_view_phantom_overhang(rgba_views)
                mv_transforms_arg = raw_transforms
            if is_canonical_4 or not raw_transforms:
                mv_front_512 = rgba_views[0].convert("RGBA").resize((512, 512), Image.Resampling.BILINEAR)
                mv_front_cam = {
                    "camera_angle_x": CANONICAL_CAMERA_ANGLE_X,
                    "distance": CANONICAL_RADIUS,
                    "mesh_scale": 1.0,
                }
                silhouette_rgba = mv_front_512
                silhouette_camera_params = mv_front_cam
                pipeline._silhouette_guard_ctx = {
                    "alpha_512": np.array(mv_front_512)[:, :, 3],
                    "camera_params": mv_front_cam,
                }
            if bool(inp.get("enhance_front_texture_mv", False)):
                front_hi_rgba = rgba_views[0]
                front_camera_params = {
                    "camera_angle_x": CANONICAL_CAMERA_ANGLE_X,
                    "distance": CANONICAL_RADIUS,
                    "mesh_scale": 1.0,
                }
            mv_bundle = _build_mv_bundle(rgba_views, mv_transforms_arg)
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
                # Case #249 tier-1 OOM retry: free VRAM, keep pipeline_type and
                # low_vram UNCHANGED (False on 32GB), retry with fewer tokens.
                gc.collect()
                torch.cuda.empty_cache()
                tier1_max_tokens = min(max_num_tokens, 49152)
                print(
                    f"[pixal3d] CUDA OOM on {pipeline_type}, tier-1 retry "
                    f"max_num_tokens={tier1_max_tokens} (low_vram unchanged)",
                    flush=True,
                )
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
                            max_num_tokens=tier1_max_tokens,
                        )
                        mesh = mesh_list[0]
                except Exception as exc2:
                    if not _is_cuda_oom(exc2):
                        raise
                    # Case #249 tier-2 OOM retry: low_vram CPU offload, keep
                    # 1536_cascade and NEVER drop below 49152 tokens (32768
                    # caused cascade token pruning -> blocky coarse cubes on
                    # flat torso/shorts).
                    gc.collect()
                    torch.cuda.empty_cache()
                    pipeline.low_vram = True
                    pipeline.cpu()
                    _offload_cond_extractors(pipeline)
                    pipeline._device = torch.device("cuda")
                    torch.cuda.empty_cache()
                    fallback_pipeline_type = "1536_cascade"
                    fallback_max_tokens = 49152
                    print(
                        f"[pixal3d] CUDA OOM tier-1 failed, tier-2 retry with low_vram=True "
                        f"pipeline_type={fallback_pipeline_type} max_num_tokens={fallback_max_tokens}",
                        flush=True,
                    )
                    with torch.inference_mode():
                        mesh_list, (_, _, grid_res) = pipeline.run_mv(
                            mv_bundle,
                            seed=seed,
                            sparse_structure_sampler_params=ss_params,
                            shape_slat_sampler_params=shape_params,
                            tex_slat_sampler_params=tex_params,
                            return_latent=True,
                            pipeline_type=fallback_pipeline_type,
                            max_num_tokens=fallback_max_tokens,
                        )
                        mesh = mesh_list[0]
        else:
            raw_img = load_input_image(inp.get("image", ""))
            pipeline = get_single_pipeline()
            if not _has_alpha_cutout(raw_img):
                rembg = getattr(pipeline, "rembg_model", None) or _LAZY_REMBG_INSTANCE
                raw_img = rembg(raw_img)
            raw_img = _strip_cast_ground_shadow_rgba(_sanitize_cutout_rgba(raw_img))
            img_prep = pipeline.preprocess_image(raw_img)
            camera_params = _estimate_camera_params(img_prep, manual_fov=manual_fov)
            aligned_512 = _prepare_aligned_hi_rgba(raw_img, target_res=512)
            silhouette_rgba = aligned_512
            silhouette_camera_params = camera_params
            pipeline._silhouette_guard_ctx = (
                {"alpha_512": np.array(aligned_512)[:, :, 3], "camera_params": camera_params}
                if aligned_512 is not None
                else None
            )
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
                # Case #249 tier-1 OOM retry: free VRAM, keep pipeline_type and
                # low_vram UNCHANGED (False on 32GB), retry with fewer tokens.
                gc.collect()
                torch.cuda.empty_cache()
                tier1_max_tokens = min(max_num_tokens, 49152)
                print(
                    f"[pixal3d] CUDA OOM on {pipeline_type}, tier-1 retry "
                    f"max_num_tokens={tier1_max_tokens} (low_vram unchanged)",
                    flush=True,
                )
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
                            max_num_tokens=tier1_max_tokens,
                        )
                        mesh = mesh_list[0]
                except Exception as exc2:
                    if not _is_cuda_oom(exc2):
                        raise
                    # Case #249 tier-2 OOM retry: low_vram CPU offload, keep
                    # 1536_cascade and NEVER drop below 49152 tokens (32768
                    # caused cascade token pruning -> blocky coarse cubes on
                    # flat torso/shorts).
                    gc.collect()
                    torch.cuda.empty_cache()
                    pipeline.low_vram = True
                    pipeline.cpu()
                    _offload_cond_extractors(pipeline)
                    pipeline._device = torch.device("cuda")
                    torch.cuda.empty_cache()
                    fallback_pipeline_type = "1536_cascade"
                    fallback_max_tokens = 49152
                    print(
                        f"[pixal3d] CUDA OOM tier-1 failed, tier-2 retry with low_vram=True "
                        f"pipeline_type={fallback_pipeline_type} max_num_tokens={fallback_max_tokens}",
                        flush=True,
                    )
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
                            pipeline_type=fallback_pipeline_type,
                            max_num_tokens=fallback_max_tokens,
                        )
                        mesh = mesh_list[0]
            finally:
                pipeline._silhouette_guard_ctx = None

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
                is_mv=is_mv,
                silhouette_rgba=silhouette_rgba,
                silhouette_camera_params=silhouette_camera_params,
            )
            # Offload 4K multiview ZNCC/relief enhancement + meshopt + WebP +
            # mesh_stats onto the container Node CLI (glb_postprocess_cli.cjs).
            t_post_start = time.time()
            _post_extra: Dict[str, Any] = {}
            _post_cli = "/app/glb_postprocess_cli.cjs"
            if os.path.isfile(_post_cli):
                try:
                    import subprocess

                    view_paths: List[str] = []
                    if is_mv:
                        for _vi, _vim in enumerate(rgba_views[:4]):
                            _vp = os.path.join(workdir, f"v{_vi}.png")
                            _vim.save(_vp)
                            view_paths.append(_vp)
                    job_json_path = os.path.join(workdir, "post_job.json")
                    out_glb_path = os.path.join(workdir, "model_final.glb")
                    with open(job_json_path, "w", encoding="utf-8") as _jf:
                        json.dump(
                            {
                                "rawGlbPath": glb_path,
                                "outGlbPath": out_glb_path,
                                "viewPaths": view_paths,
                                "isPixal3D": True,
                                "isPaint": False,
                            },
                            _jf,
                        )
                    subprocess.run(
                        ["node", "--max-old-space-size=4096", _post_cli, job_json_path],
                        env={**os.environ, "NODE_PATH": "/opt/glb-post/node_modules"},
                        timeout=180,
                        check=True,
                    )
                    with open(job_json_path + ".result.json", "r", encoding="utf-8") as _rf:
                        post_res = json.load(_rf)
                    glb_path = out_glb_path
                    raw_size = os.path.getsize(glb_path)
                    _post_extra = {
                        "already_finalized": True,
                        "mesh_stats": post_res.get("stats"),
                        "postprocess_sec": round(time.time() - t_post_start, 2),
                    }
                except Exception as post_err:
                    print(
                        f"[pixal3d] Warning: Node GLB post-processing failed, uploading raw GLB: {post_err}",
                        flush=True,
                    )
            t_up = time.time()
            try:
                final_glb_url = upload_glb_direct(glb_path, upload_url, public_glb_url)
                res_up: Dict[str, Any] = {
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
                res_up.update(_post_extra)
                if bool(inp.get("include_autotune_cache", False)):
                    res_up["autotune_cache_gz_base64"] = _export_autotune_cache_b64()
                    res_up["device_name"] = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
                return res_up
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
            is_mv=is_mv,
            silhouette_rgba=silhouette_rgba,
            silhouette_camera_params=silhouette_camera_params,
        )
        res_inline: Dict[str, Any] = {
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
        if bool(inp.get("include_autotune_cache", False)):
            res_inline["autotune_cache_gz_base64"] = _export_autotune_cache_b64()
            res_inline["device_name"] = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
        return res_inline
    finally:
        if pipeline is not None:
            try:
                pipeline._silhouette_guard_ctx = None
            except Exception:
                pass
        try:
            del mesh_list
            del mesh
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            except Exception:
                pass
        try:
            if (
                pipeline is not None
                and not _use_low_vram()
                and getattr(pipeline, "low_vram", False)
            ):
                # Case #249: un-stick a tier-2 low_vram=True so the next job on
                # a 32GB GPU does not inherit the CPU-offload pipeline state.
                pipeline.low_vram = False
            if pipeline is not None:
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
        if PRELOAD_PIPELINE_MODE == "mv":
            get_mv_pipeline()
        else:
            get_single_pipeline()
        if os.environ.get("WARMUP_KERNELS_ON_BOOT", "1") == "1":
            _warmup_on_boot()
    runpod.serverless.start({"handler": handler})
