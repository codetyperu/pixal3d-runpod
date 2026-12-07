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


def _install_sparse_structure_cleanup_patch() -> None:
    """
    Patches Stage 1 (`sample_sparse_structure`, 64^3 -> 32^3) so enclosed pinholes in unseen
    areas (e.g. crown/back of hair) are closed BEFORE shape & texture diffusion, letting the
    flow models natively generate sharp 1536^3 geometry and genuine PBR texture without white patches.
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
            total_added = 0
            for b in range(arr.shape[0]):
                cleaned_b, added_b = _clean_occupancy_grid_3d(
                    arr[b], max_hole_area=9, min_component_voxels=8
                )
                arr[b] = cleaned_b
                total_added += added_b
            decoded = torch.from_numpy(arr[:, None]).to(device=decoded.device, dtype=torch.bool)
            print(
                f"[pixal3d] Stage-1 sparse structure cleanup (64^3): +{total_added} pinhole voxels in {(time.time() - t0) * 1000:.1f}ms",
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
    """
    Wraps `shape_slat_decoder.upsample` (Stage 3a, LR 512 -> HR 96^3 token grid) to seal
    1..4-token enclosed pinholes before HR shape & HR texture flow sampling, so both
    `shape_slat_flow_model_1024` and `tex_slat_flow_model_1024` populate real detail & color there.
    """
    decoder = getattr(pipe, "models", {}).get("shape_slat_decoder")
    if decoder is None or getattr(decoder, "_stlonline_upsample_wrapped", False):
        return

    orig_upsample = decoder.upsample

    def _cleaned_upsample(slat: Any, upsample_times: int = 4) -> torch.Tensor:
        hr_coords = orig_upsample(slat, upsample_times=upsample_times)
        try:
            if hr_coords.ndim == 2 and hr_coords.shape[1] == 4 and hr_coords.shape[0] > 64:
                t0 = time.time()
                grid_res = 96
                q96 = ((hr_coords[:, 1:].float() + 0.5) / 512.0 * (grid_res - 1)).round().clamp(0, grid_res - 1).int()
                b_vals = hr_coords[:, 0].unique()
                extra_batches = []
                added_tokens = 0
                for b_val in b_vals:
                    b_mask = hr_coords[:, 0] == b_val
                    pts = q96[b_mask].detach().cpu().numpy()
                    occ = np.zeros((grid_res, grid_res, grid_res), dtype=bool)
                    occ[pts[:, 0], pts[:, 1], pts[:, 2]] = True
                    cleaned, _ = _clean_occupancy_grid_3d(occ, max_hole_area=4, min_component_voxels=0)
                    added_mask = cleaned & (~occ)
                    n_add = int(added_mask.sum())
                    if 0 < n_add <= 2500:
                        add_zyx = np.argwhere(added_mask)
                        add_t = torch.from_numpy(add_zyx).to(device=hr_coords.device, dtype=torch.float32)
                        add_512 = torch.round(add_t / float(grid_res - 1) * 512.0 - 0.5).clamp(0, 511).to(dtype=hr_coords.dtype)
                        b_col = torch.full((n_add, 1), int(b_val.item()), device=hr_coords.device, dtype=hr_coords.dtype)
                        extra_batches.append(torch.cat([b_col, add_512], dim=1))
                        added_tokens += n_add
                if extra_batches:
                    hr_coords = torch.cat([hr_coords, *extra_batches], dim=0)
                print(
                    f"[pixal3d] Stage-3a HR token pinhole cleanup (96^3): +{added_tokens} tokens in {(time.time() - t0) * 1000:.1f}ms",
                    flush=True,
                )
        except Exception as exc:
            print(f"[pixal3d] Stage-3a HR cleanup notice: {exc}", flush=True)
        return hr_coords

    decoder.upsample = _cleaned_upsample
    decoder._stlonline_upsample_wrapped = True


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

    _ACTIVE_GPU_MODE = "single"
    return _SINGLE_PIPE


def get_mv_pipeline() -> Pixal3DMVImageTo3DPipeline:
    global _SINGLE_PIPE, _MV_PIPE, _ACTIVE_GPU_MODE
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
        _install_noop_rembg_patch()
        model_dir = _resolve_model_dir()
        t0 = time.time()
        pipe = Pixal3DMVImageTo3DPipeline.from_pretrained(model_dir, "pipeline_mv.json")
        _wrap_decoder_upsample_cleanup(pipe)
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
    remesh_band: float = 1.2,
    remesh_project: float = 0.8,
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
    cm.fill_holes(max_hole_perimeter=3e-2)
    vertices, faces = cm.read()

    bvh = cumesh.cuBVH(vertices, faces)

    if remesh:
        center = aabb_t.mean(dim=0)
        scale = float((aabb_t[1] - aabb_t[0]).max().item())
        full_res = int(grid_t.max().item())
        solid_ok = False
        try:
            import cellocut_remesh

            t_rem = time.time()
            dc_res = min(full_res, 512)
            dc_band = max(float(remesh_band), 1.2)
            rs_scale = (dc_res + 3.0 * dc_band) / dc_res * scale
            solid_v, solid_f, _ = cellocut_remesh.remesh_narrow_band_dc(
                vertices,
                faces.long(),
                resolution=dc_res,
                band=dc_band,
                project_back=float(remesh_project),
                qef=False,
                sign_mode="solid",
                fill=20.0,
                drop_small_components=0.01,
                drop_inverted_components=True,
                drop_enclosed_components=True,
                center=center,
                scale=rs_scale,
            )
            if solid_v.shape[0] > 100 and solid_f.shape[0] > 100:
                cm.init(solid_v.cuda().float().contiguous(), solid_f.cuda().int().contiguous())
                solid_ok = True
                print(
                    f"[pixal3d] CelloCut solid DC (res={dc_res}, band={dc_band}, proj={remesh_project}): "
                    f"{solid_v.shape[0]} verts, {solid_f.shape[0]} faces in {time.time() - t_rem:.2f}s",
                    flush=True,
                )
        except Exception as rem_exc:
            print(f"[pixal3d] Warning: CelloCut solid DC fallback to UDF DC: {rem_exc}", flush=True)

        if not solid_ok:
            cm.init(
                *cumesh.remeshing.remesh_narrow_band_dc(
                    vertices,
                    faces,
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
        cm.remove_small_connected_components(1e-4)
        cm.fill_holes(max_hole_perimeter=3e-2)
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
        cm.remove_small_connected_components(1e-5)
        cm.fill_holes(max_hole_perimeter=3e-2)
        cm.unify_face_orientations()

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
    orig_tri_verts = vertices[faces[face_id.long()]]
    valid_pos = (orig_tri_verts * uvw.unsqueeze(-1)).sum(dim=1)

    sampled = grid_sample_3d(
        attr_volume,
        torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1),
        shape=torch.Size([1, attr_volume.shape[1], *grid_t.tolist()]),
        grid=((valid_pos - aabb_t[0]) / voxel_size).reshape(1, -1, 3),
        mode="trilinear",
    ).reshape(-1, attr_volume.shape[1])

    # 3D nearest-occupied-voxel fallback for any texel whose trilinear alpha < 0.75 (zero 2D UV cross-chart bleed)
    try:
        alpha_vals = sampled[:, attr_layout["alpha"]].reshape(-1)
        miss = alpha_vals < 0.75
        n_miss = int(miss.sum().item())
        if n_miss > 0 and coords.shape[0] > 0:
            vox_world = ((coords.float() + 0.5) * voxel_size + aabb_t[0]).detach().cpu().numpy()
            miss_pts = valid_pos[miss].detach().cpu().numpy()
            tree3d = scipy.spatial.cKDTree(vox_world)
            k_nn = min(4, vox_world.shape[0])
            d_nn, idx_nn = tree3d.query(miss_pts, k=k_nn, workers=-1)
            if k_nn == 1:
                fill_attrs = attr_volume[torch.from_numpy(idx_nn).to(attr_volume.device, dtype=torch.long)]
            else:
                w = 1.0 / np.maximum(d_nn.astype(np.float32), 1e-5)
                w /= w.sum(axis=-1, keepdims=True)
                w_t = torch.from_numpy(w).to(device=attr_volume.device, dtype=sampled.dtype).unsqueeze(-1)
                nb_attrs = attr_volume[torch.from_numpy(idx_nn).to(attr_volume.device, dtype=torch.long)].to(sampled.dtype)
                fill_attrs = (nb_attrs * w_t).sum(dim=1)
            sampled[miss] = fill_attrs.to(sampled.dtype)
            print(f"[pixal3d] 3D-nearest voxel filled {n_miss} sparse/lid texels (zero UV bleed)", flush=True)
    except Exception as nn_exc:
        print(f"[pixal3d] Notice: 3D-nearest texel fallback skipped: {nn_exc}", flush=True)

    attrs = torch.zeros(texture_size, texture_size, attr_volume.shape[1], device="cuda", dtype=sampled.dtype)
    attrs[mask] = sampled

    mask_np = mask.cpu().numpy()
    base_color = np.clip(attrs[..., attr_layout["base_color"]].cpu().numpy() * 255, 0, 255).astype(np.uint8)
    metallic = np.clip(attrs[..., attr_layout["metallic"]].cpu().numpy() * 255, 0, 255).astype(np.uint8)
    roughness = np.clip(attrs[..., attr_layout["roughness"]].cpu().numpy() * 255, 0, 255).astype(np.uint8)

    # Seam padding ONLY outside UV islands (never modifies interior texels)
    mask_inv = (~mask_np).astype(np.uint8)
    base_color = cv2.inpaint(base_color, mask_inv, 3, cv2.INPAINT_TELEA)
    metallic = cv2.inpaint(metallic, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
    roughness = cv2.inpaint(roughness, mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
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
) -> int:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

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
    _ensure_opaque_pbr_alpha(glb)
    if front_hi_rgba is not None and front_camera_params is not None:
        _enhance_front_texture_gpu(glb, front_hi_rgba, front_camera_params)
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
    remesh_band = float(inp.get("remesh_band", 1.2))
    remesh_project = float(inp.get("remesh_project", 0.8))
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
