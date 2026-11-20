"""Point queries against per-frame point-map ("3D") models, with the same interface as ``l3d.engine.QueryEngine``.

A point-map model gives, for each input frame ``t``, a local point map ``L_t[h, w] = (x, y, z)`` in camera ``t``
(OpenCV axes), a confidence map and, for multi-view models, a camera-to-world pose ``T_t``. It has no output that
links a pixel to another time. So it answers only queries with ``t_s == t_t``:

1. ``X = L_{t_t}(u, v)`` (bilinear);
2. ``P = T_{t_c}^{-1} T_{t_t} X`` (needs poses when ``t_c != t_t``).

Rows it cannot answer (``t_s != t_t``; ``t_c != t_t`` without poses; ``t_t`` and ``t_c`` in different passes, see
below) get NaN in every output, and ``last_decode_info`` counts them. Designs 2 and 6 have only answerable rows.

``frames_per_pass = k`` runs the model on consecutive chunks of ``k`` frames (the context ablation, H3 of the
frame study). Each chunk has its own world frame, so cross-camera rows are answered only inside one chunk.

Adapters (each imports its model from a clone in ``third_party/``, see ``scripts/l3d/setup_pointmap_models.sh``):

- ``Moge2Engine``: MoGe-2, one image at a time (always ``frames_per_pass = 1``); no poses; confidence is
  +-10 from MoGe's validity mask.
- ``Pi3Engine``: Pi3, local point maps + camera-to-world poses + confidence logits; Pi3's own resize rule.
- ``VggtEngine``: VGGT, depth map unprojected with the predicted intrinsics (VGGT's recommended path) +
  world-to-camera extrinsics inverted to camera-to-world; confidence is ``log(depth_conf - 1)``.

Pixels follow the Part A convention (``u = x / (W - 1)``, ``v = y / (H - 1)``); frames are resized without a crop.
"""

from __future__ import annotations

import contextlib
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from l3d.flow3r_engine import PATCH, PIXEL_LIMIT, bilinear, flow3r_size

VIS_LOGIT = 10.0
VGGT_SIZE = 518
COMMITS = {"moge": "74fbce0", "pi3": "a65e87e", "vggt": "a288dd0"}  # pinned in setup_pointmap_models.sh
HF_IDS = {"moge2": "Ruicheng/moge-2-vitl", "pi3": "yyfz233/Pi3", "vggt": "facebook/VGGT-1B"}


def vggt_size(height: int, width: int, max_side: int = VGGT_SIZE) -> tuple[int, int]:
    """Longest side ``max_side``, aspect kept, both sides multiples of 14 (VGGT's "crop" mode without the crop)."""
    s = max_side / max(height, width)
    return max(1, round(height * s / PATCH)) * PATCH, max(1, round(width * s / PATCH)) * PATCH


def import_from(root: str | Path, module: str, name: str, marker: str) -> Any:
    """Import ``module.name`` from a repository clone at ``root`` (``marker`` is a file that must exist there)."""
    root = str(Path(root).resolve())
    if not (Path(root) / marker).exists():
        raise FileNotFoundError(f"No clone with {marker} at {root}; run scripts/l3d/setup_pointmap_models.sh")
    if root not in sys.path:
        sys.path.insert(0, root)
    mod = __import__(module, fromlist=[name])
    return getattr(mod, name)


def resize_video(video_uint8: np.ndarray, hw: tuple[int, int]) -> torch.Tensor:
    """``[T, H, W, 3]`` uint8 -> ``[T, 3, h, w]`` float in [0, 1], LANCZOS, no crop."""
    h, w = hw
    if video_uint8.shape[1:3] == (h, w):
        frames = video_uint8
    else:
        frames = np.stack([np.asarray(Image.fromarray(f).resize((w, h), Image.Resampling.LANCZOS)) for f in video_uint8])
    return torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float() / 255.0


class PointmapEngine:
    """Encode a clip once with a per-frame point-map model, then answer queries with ``t_s == t_t``.

    Subclasses implement :meth:`_predict` (one pass over a chunk of frames) and may override :meth:`_input_hw`.
    """

    name = "pointmap"
    has_poses = True

    def __init__(
        self,
        model: Any,
        device: str | torch.device = "cpu",
        amp: str | None = None,
        frames_per_pass: int = 0,
        pixel_limit: int = PIXEL_LIMIT,
        clip_frames: int = 64,
        model_config: str = "pointmap",
        load_info: dict[str, Any] | None = None,
    ) -> None:
        self.model = model.eval() if hasattr(model, "eval") else model
        self.device = torch.device(device)
        self.amp = amp
        self.frames_per_pass = int(frames_per_pass)
        self.pixel_limit = int(pixel_limit)
        self.clip_frames = int(clip_frames)
        self.model_config = model_config
        self.load_info = load_info or {}
        self.image_hw: tuple[int, int] | None = None
        self.last_encode_seconds = float("nan")
        self.last_decode_seconds = float("nan")
        self.last_decode_info: dict[str, int] = {}
        self._cache: dict[str, Any] | None = None

    # ------------------------------------------------------------------ to implement
    def _input_hw(self, height: int, width: int) -> tuple[int, int]:
        return flow3r_size(height, width, self.pixel_limit)

    def _predict(self, imgs: torch.Tensor) -> dict[str, torch.Tensor | None]:
        """``imgs [k, 3, h, w]`` in [0, 1] on the device -> ``local [k, H, W, 3]``, ``conf [k, H, W]`` (a score,
        higher = more confident) and ``poses [k, 4, 4]`` camera-to-world or ``None``."""
        raise NotImplementedError

    # ------------------------------------------------------------------ helpers
    def _autocast(self) -> contextlib.AbstractContextManager:
        if self.device.type != "cuda" or not self.amp:
            return contextlib.nullcontext()
        return torch.autocast("cuda", dtype=torch.bfloat16 if self.amp == "bf16" else torch.float16)

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @property
    def num_frames(self) -> int:
        if self._cache is None:
            raise RuntimeError("Call encode() first.")
        return int(self._cache["local"].shape[0])

    def clear(self) -> None:
        self._cache = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ public API
    def encode(
        self,
        video_uint8: np.ndarray,
        aspect_wh: float | None = None,
        save_memory_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run the model on ``video_uint8 [T, H, W, 3]`` in chunks of ``frames_per_pass`` (0 = all frames)."""
        del aspect_wh
        if save_memory_path is not None:
            raise NotImplementedError(f"{type(self).__name__} does not save memory; drop --save-memory.")
        video_uint8 = np.asarray(video_uint8)
        if video_uint8.ndim != 4 or video_uint8.shape[-1] != 3:
            raise ValueError(f"Expected video [T, H, W, 3], got {video_uint8.shape}")
        start = time.perf_counter()
        T = video_uint8.shape[0]
        k = T if self.frames_per_pass <= 0 else min(self.frames_per_pass, T)
        imgs = resize_video(video_uint8, self._input_hw(*video_uint8.shape[1:3]))
        local, conf, poses, chunk = [], [], [], []
        with torch.no_grad():
            for i, a in enumerate(range(0, T, k)):
                with self._autocast():
                    out = self._predict(imgs[a:a + k].to(self.device))
                n = out["local"].shape[0]
                local.append(out["local"].float())
                c = out.get("conf")
                conf.append(torch.zeros(out["local"].shape[:3], device=self.device) if c is None else c.float())
                if out.get("poses") is not None:
                    poses.append(out["poses"].double())
                chunk.append(torch.full((n,), i, dtype=torch.long, device=self.device))
        self._sync()
        self._cache = {
            "local": torch.cat(local),
            "conf": torch.cat(conf),
            "poses": torch.cat(poses) if len(poses) == len(local) else None,
            "chunk": torch.cat(chunk),
            "hw": tuple(local[0].shape[1:3]),
        }
        self.image_hw = self._cache["hw"]
        self.last_encode_seconds = time.perf_counter() - start
        return self._cache

    def decode(
        self,
        u: np.ndarray,
        v: np.ndarray,
        t_src: np.ndarray,
        t_tgt: np.ndarray,
        t_cam: np.ndarray,
        chunk_size: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Answer ``M`` queries. Returns float32 ``xyz_3d [M, 3]``, ``uv_2d [M, 2]`` (the query pixel),
        ``visibility [M]`` (+10: the point is at its own pixel) and ``confidence [M]``; NaN on rows the model
        cannot answer (see the module docstring)."""
        del chunk_size
        c = self._cache
        if c is None:
            raise RuntimeError("Call encode() first.")
        T = self.num_frames
        u_t = torch.as_tensor(np.asarray(u, dtype=np.float32).reshape(-1), device=self.device)
        v_t = torch.as_tensor(np.asarray(v, dtype=np.float32).reshape(-1), device=self.device)
        ts, tt, tc = (torch.as_tensor(np.asarray(a).reshape(-1).astype(np.int64), device=self.device)
                      for a in (t_src, t_tgt, t_cam))
        M = u_t.shape[0]
        if not (v_t.shape[0] == ts.shape[0] == tt.shape[0] == tc.shape[0] == M):
            raise ValueError("u, v, t_src, t_tgt, t_cam must have the same length.")
        for name, arr in (("t_src", ts), ("t_tgt", tt), ("t_cam", tc)):
            if M and (int(arr.min()) < 0 or int(arr.max()) >= T):
                raise ValueError(f"{name} out of range [0, {T})")
        if M and not (torch.isfinite(u_t).all() and torch.isfinite(v_t).all()):
            raise ValueError("u, v must be finite.")

        start = time.perf_counter()
        no_corr = ts != tt
        cross = tc != tt
        no_pose = cross if c["poses"] is None else torch.zeros_like(cross)
        other_pass = cross & (c["chunk"][tt] != c["chunk"][tc])
        bad = no_corr | no_pose | other_pass
        with torch.no_grad():
            X = bilinear(c["local"], tt, u_t, v_t).double()
            conf = bilinear(c["conf"][..., None], tt, u_t, v_t)[:, 0]
            if c["poses"] is not None:
                poses = c["poses"]
                rel = torch.linalg.inv(poses[tc]) @ poses[tt]
                P = (rel[:, :3, :3] @ X[..., None])[..., 0] + rel[:, :3, 3]
            else:
                P = X
        self._sync()
        self.last_decode_seconds = time.perf_counter() - start
        nan = torch.tensor(float("nan"), device=self.device)
        P = torch.where(bad[:, None], nan.double(), P)
        uv = torch.where(bad[:, None], nan, torch.stack([u_t, v_t], -1))
        vis = torch.where(bad, nan, torch.full_like(u_t, VIS_LOGIT))
        conf = torch.where(bad, nan, conf)
        self.last_decode_info = {
            "unanswered_no_corr": int(no_corr.sum()),
            "unanswered_no_pose": int((no_pose & ~no_corr).sum()),
            "unanswered_other_pass": int((other_pass & ~no_corr & ~no_pose).sum()),
        }
        return {
            "xyz_3d": P.float().cpu().numpy(),
            "uv_2d": uv.float().cpu().numpy(),
            "visibility": vis.float().cpu().numpy(),
            "confidence": conf.float().cpu().numpy(),
        }


# ---------------------------------------------------------------------- adapters
class Pi3Engine(PointmapEngine):
    """Pi3 (Wang et al., ICLR 2026): ``local_points``, ``conf`` logits, ``camera_poses`` (camera-to-world)."""

    name = "pi3"

    def _predict(self, imgs: torch.Tensor) -> dict[str, torch.Tensor | None]:
        res = self.model(imgs[None])
        return {"local": res["local_points"][0], "conf": res["conf"][0, ..., 0], "poses": res["camera_poses"][0]}

    @classmethod
    def from_pretrained(cls, model_id: str = HF_IDS["pi3"], root: str | Path = "third_party/pi3", device: str = "auto",
                        amp: str | None = "bf16", frames_per_pass: int = 0) -> "Pi3Engine":
        device = _device(device)
        Pi3 = import_from(root, "pi3.models.pi3", "Pi3", "pi3/models/pi3.py")
        model = Pi3.from_pretrained(model_id).to(device)
        info = {"hf_id": model_id, "commit": COMMITS["pi3"]}
        return cls(model, device=device, amp=amp, frames_per_pass=frames_per_pass,
                   model_config=f"pi3@{COMMITS['pi3']}", load_info=info)


class VggtEngine(PointmapEngine):
    """VGGT (Wang et al., CVPR 2025): depth + predicted intrinsics -> local points; extrinsics are world-to-camera."""

    name = "vggt"
    max_side = VGGT_SIZE

    def _input_hw(self, height: int, width: int) -> tuple[int, int]:
        return vggt_size(height, width, self.max_side)

    def _predict(self, imgs: torch.Tensor) -> dict[str, torch.Tensor | None]:
        pose_encoding_to_extri_intri = _vggt_pose_fn()
        pred = self.model(imgs)
        H, W = imgs.shape[-2:]
        with torch.autocast(device_type=self.device.type, enabled=False):
            extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"].float(), (H, W))
            depth = pred["depth"][0, ..., 0].float()  # [k, H, W]
            K = intr[0].double()  # [k, 3, 3], pixels of the input
            ys, xs = torch.meshgrid(torch.arange(H, device=imgs.device, dtype=torch.float64),
                                    torch.arange(W, device=imgs.device, dtype=torch.float64), indexing="ij")
            x = (xs[None] - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None]
            y = (ys[None] - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None]
            local = torch.stack([x, y, torch.ones_like(x)], -1) * depth[..., None].double()
            w2c = torch.eye(4, dtype=torch.float64, device=imgs.device).repeat(extr.shape[1], 1, 1)
            w2c[:, :3, :] = extr[0].double()
            conf = torch.log((pred["depth_conf"][0].float() - 1.0).clamp_min(1e-6))
        return {"local": local.float(), "conf": conf, "poses": torch.linalg.inv(w2c)}

    @classmethod
    def from_pretrained(cls, model_id: str = HF_IDS["vggt"], root: str | Path = "third_party/vggt", device: str = "auto",
                        amp: str | None = "bf16", frames_per_pass: int = 0) -> "VggtEngine":
        device = _device(device)
        VGGT = import_from(root, "vggt.models.vggt", "VGGT", "vggt/models/vggt.py")
        model = VGGT.from_pretrained(model_id).to(device)
        info = {"hf_id": model_id, "commit": COMMITS["vggt"]}
        return cls(model, device=device, amp=amp, frames_per_pass=frames_per_pass,
                   model_config=f"vggt@{COMMITS['vggt']}", load_info=info)


class Moge2Engine(PointmapEngine):
    """MoGe-2 (Wang et al., 2025): one image at a time, metric point map in camera coordinates, no poses.

    Frames go to MoGe at their native size (MoGe resizes internally and returns maps at the input size).
    ``batch`` frames go through ``infer`` together; that is batching only, every frame is still independent.
    """

    name = "moge2"
    has_poses = False

    def __init__(self, model: Any, batch: int = 8, **kwargs: Any) -> None:
        kwargs["frames_per_pass"] = int(batch)
        super().__init__(model, **kwargs)

    def _input_hw(self, height: int, width: int) -> tuple[int, int]:
        return height, width

    def _predict(self, imgs: torch.Tensor) -> dict[str, torch.Tensor | None]:
        out = self.model.infer(imgs, apply_mask=False, use_fp16=self.amp is not None and self.device.type == "cuda")
        local = out["points"]
        mask = out.get("mask")
        conf = None if mask is None else torch.where(mask.bool(), VIS_LOGIT, -VIS_LOGIT).float()
        return {"local": local, "conf": conf, "poses": None}

    def _autocast(self) -> contextlib.AbstractContextManager:
        return contextlib.nullcontext()  # MoGe's infer handles its own precision

    @classmethod
    def from_pretrained(cls, model_id: str = HF_IDS["moge2"], root: str | Path = "third_party/moge", device: str = "auto",
                        amp: str | None = "fp16", batch: int = 8) -> "Moge2Engine":
        device = _device(device)
        MoGeModel = import_from(root, "moge.model.v2", "MoGeModel", "moge/model/v2.py")
        model = MoGeModel.from_pretrained(model_id).to(device)
        info = {"hf_id": model_id, "commit": COMMITS["moge"]}
        return cls(model, batch=batch, device=device, amp=amp, model_config=f"moge2@{COMMITS['moge']}", load_info=info)


def _device(device: str) -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device


def _vggt_pose_fn() -> Any:
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: PLC0415  (clone is on sys.path)

    return pose_encoding_to_extri_intri


ENGINES: dict[str, type[PointmapEngine]] = {"moge2": Moge2Engine, "pi3": Pi3Engine, "vggt": VggtEngine}


def make_engine(model: str, root: str | Path | None = None, model_id: str | None = None, device: str = "auto",
                amp: str | None = "bf16", frames_per_pass: int = 0) -> PointmapEngine:
    """Build a point-map engine by name (``moge2``, ``pi3``, ``vggt``) from Hugging Face weights."""
    cls = ENGINES[model]
    kwargs: dict[str, Any] = {"device": device}
    if root is not None:
        kwargs["root"] = root
    if model_id is not None:
        kwargs["model_id"] = model_id
    if model == "moge2":  # single-image: frames_per_pass does not apply (each frame is independent)
        return cls.from_pretrained(amp="fp16" if amp else None, **kwargs)
    return cls.from_pretrained(amp=amp, frames_per_pass=frames_per_pass, **kwargs)


def default_root(model: str) -> str:
    return {"moge2": "third_party/moge", "pi3": "third_party/pi3", "vggt": "third_party/vggt"}[model]


__all__ = ["PointmapEngine", "Pi3Engine", "VggtEngine", "Moge2Engine", "ENGINES", "make_engine", "default_root",
           "vggt_size", "import_from", "resize_video", "HF_IDS", "COMMITS"]
