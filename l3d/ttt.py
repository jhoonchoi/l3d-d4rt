"""Per-clip test-time fine-tuning (TTT) of the decoder with a label-free consistency loss.

Part B at test time (docs/l3d/EXPERIMENTS.md, section 6). For one encoded clip, the
decoder-side weights are updated for a few Adam steps on

    L = lam_cs * L_cs + lam_distill * L_distill,

every query design is then decoded with the adapted weights, and the weights are
restored before the next clip (``snapshot`` / ``restore``).

- ``L_cs`` is the proposal's camera-swap check. Random pixels of frame ``t`` are decoded
  in camera ``t`` and in camera ``c != t``. The rigid fit ``T*: t -> c`` (SE(3) Umeyama,
  as in ``l3d.checks.camera_swap``) is held fixed, with no gradient. The residual is
  ``r = |T* P_t - P_c| / zbar``, with ``zbar`` the pair's mean depth (detached), under a
  Huber (or L2) penalty with scale ``delta`` = the unadapted model's median residual.
- ``L_distill`` keeps every output of the step near the unadapted model's (the collapse
  control). The 3D drift is ``|P - P0| / |z0|`` in units of ``delta``, and the 2D drift
  is in pixels of the 256x256 model input.
- ``loss="gt_pose"`` replaces ``T*`` with the GT relative pose, its translation divided
  by the clip's scale. This is an oracle, not label-free. It can see the rigid gauge that
  the label-free fit absorbs.

The unadapted model's outputs (the teacher) come from one no-grad decode of the whole
query schedule before training, so no second copy of the decoder is needed. One extra
batch of the schedule (the probe) is never trained on. It measures the residual and the
drift before and after adaptation.
"""

from __future__ import annotations

import contextlib
import time
import zlib
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from l3d import geometry as geo

LOSSES: tuple[str, ...] = ("camera_swap", "gt_pose")
PARAM_SETS: tuple[str, ...] = ("decoder", "norm")
PSIS: tuple[str, ...] = ("huber", "l2")
UV_PX = 256.0  # one pixel of the 256x256 model input, in normalized uv units (1 / UV_PX)
_EPS = 1e-6
_AMP: dict[str, torch.dtype] = {"bf16": torch.bfloat16, "fp16": torch.float16}


@dataclass(frozen=True)
class TTTConfig:
    """Settings of one TTT run (all clips use the same settings)."""

    loss: str = "camera_swap"
    steps: int = 100
    lr: float = 3e-6
    warmup: int = 20  # linear learning-rate warmup steps (Adam's first steps overshoot without it)
    params: str = "decoder"
    pairs: int = 8
    pixels: int = 192
    distill_queries: int = 1024
    lam_cs: float = 1.0
    lam_distill: float = 0.1
    psi: str = "huber"
    grad_clip: float = 1.0
    amp: str | None = None  # bf16 rounding (~0.4% relative) exceeds the residual scale (~0.1-0.2%)
    seed: int = 0

    def __post_init__(self) -> None:
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}, got {self.loss!r}")
        if self.params not in PARAM_SETS:
            raise ValueError(f"params must be one of {PARAM_SETS}, got {self.params!r}")
        if self.psi not in PSIS:
            raise ValueError(f"psi must be one of {PSIS}, got {self.psi!r}")
        if self.amp not in (None, *_AMP):
            raise ValueError(f"amp must be None or one of {tuple(_AMP)}, got {self.amp!r}")
        if self.steps < 0 or self.pairs < 1 or self.pixels < 3 or self.distill_queries < 0 or self.warmup < 0:
            raise ValueError("need steps >= 0, pairs >= 1, pixels >= 3 (rigid fit), distill_queries >= 0, warmup >= 0")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------------------
# Trainable parameters
# --------------------------------------------------------------------------------------


def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "module", model)


def select_parameters(model: torch.nn.Module, params: str) -> dict[str, torch.nn.Parameter]:
    """Decoder-side parameters to adapt.

    ``decoder``: the query embedder, decoder blocks and heads (everything after the cached
    encoder memory). ``norm``: only the LayerNorm affine parameters of the decoder blocks
    (TENT-style).
    """
    m = _unwrap(model)
    modules = {"query_embedder": m.query_embedder, "decoder": m.decoder, "heads": m.heads}
    out: dict[str, torch.nn.Parameter] = {}
    if params == "decoder":
        for prefix, module in modules.items():
            for name, p in module.named_parameters():
                out[f"{prefix}.{name}"] = p
    elif params == "norm":
        for name, sub in modules["decoder"].named_modules():
            if isinstance(sub, torch.nn.LayerNorm):
                for pname, p in sub.named_parameters(recurse=False):
                    out[f"decoder.{name}.{pname}"] = p
    else:
        raise ValueError(f"params must be one of {PARAM_SETS}, got {params!r}")
    if not out:
        raise RuntimeError(f"No parameters selected for params={params!r}")
    return out


def snapshot(params: dict[str, torch.nn.Parameter]) -> dict[str, torch.Tensor]:
    """Copies of the selected parameters (on their device), for :func:`restore`."""
    return {name: p.detach().clone() for name, p in params.items()}


def restore(params: dict[str, torch.nn.Parameter], saved: dict[str, torch.Tensor]) -> None:
    """Put the weights saved by :func:`snapshot` back, exactly."""
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(saved[name])


# --------------------------------------------------------------------------------------
# Geometry (torch, batched over pairs)
# --------------------------------------------------------------------------------------


def umeyama_se3(src: torch.Tensor, dst: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched least-squares rigid fit ``dst ~ R @ src + t`` (Umeyama, no scale).

    ``src``/``dst`` are ``[P, n, 3]``. Rows with a non-finite value get zero weight. Returns
    ``R [P, 3, 3]`` (a proper rotation) and ``t [P, 3]``, matching ``l3d.geometry.umeyama``
    with ``with_scale=False``.
    """
    finite = torch.isfinite(src).all(-1) & torch.isfinite(dst).all(-1)
    w = finite.to(src.dtype)
    w = w / w.sum(-1, keepdim=True).clamp_min(1.0)
    src0 = torch.where(finite[..., None], src, torch.zeros_like(src))
    dst0 = torch.where(finite[..., None], dst, torch.zeros_like(dst))
    mu_s = (w[..., None] * src0).sum(1)
    mu_d = (w[..., None] * dst0).sum(1)
    xs = (src0 - mu_s[:, None]) * finite[..., None]
    xd = (dst0 - mu_d[:, None]) * finite[..., None]
    cov = (xd * w[..., None]).transpose(1, 2) @ xs  # [P, 3, 3], dst x src
    U, _, Vh = torch.linalg.svd(cov)
    sign = torch.sign(torch.linalg.det(U) * torch.linalg.det(Vh))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    d = torch.ones(src.shape[0], 3, dtype=src.dtype, device=src.device)
    d[:, -1] = sign
    R = U @ torch.diag_embed(d) @ Vh
    t = mu_d - (R @ mu_s[..., None])[..., 0]
    return R, t


def camera_swap_residual(
    P_self: torch.Tensor, P_cross: torch.Tensor, R: torch.Tensor, t: torch.Tensor
) -> torch.Tensor:
    """``|R P_self + t - P_cross| / zbar`` per point, ``[P, n]``. ``zbar`` is detached."""
    fit = P_self @ R.transpose(1, 2) + t[:, None, :]
    zbar = (0.5 * (P_self[..., 2] + P_cross[..., 2])).detach().abs().clamp_min(_EPS)
    return (fit - P_cross).norm(dim=-1) / zbar


def penalty(r: torch.Tensor, kind: str, delta: float) -> torch.Tensor:
    """Huber or L2 on non-negative residuals, divided by ``delta ** 2`` (dimensionless)."""
    if kind == "l2":
        out = 0.5 * r**2
    elif kind == "huber":
        out = torch.where(r <= delta, 0.5 * r**2, delta * (r - 0.5 * delta))
    else:
        raise ValueError(f"unknown psi {kind!r}")
    return out / (delta**2)


def distill_terms(
    xyz: torch.Tensor, uv: torch.Tensor, xyz0: torch.Tensor, uv0: torch.Tensor, delta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean squared 3D drift ``(|P - P0| / |z0| / delta) ** 2`` and 2D drift in model pixels."""
    z0 = xyz0[..., 2].abs().clamp_min(_EPS)
    e_xyz = ((xyz - xyz0).norm(dim=-1) / z0 / delta) ** 2
    e_uv = ((uv - uv0) * UV_PX).norm(dim=-1) ** 2
    return e_xyz.mean(), e_uv.mean()


# --------------------------------------------------------------------------------------
# Query schedule
# --------------------------------------------------------------------------------------


@dataclass
class Schedule:
    """Queries of every step (plus one probe batch at index ``steps``), ``[steps + 1, Q]``.

    Per batch, the layout is: ``pairs * pixels`` self-frame queries (pixel of frame ``t``
    decoded in camera ``t``), the same pixels decoded in camera ``c``, then
    ``distill_queries`` random queries.
    """

    u: np.ndarray
    v: np.ndarray
    ts: np.ndarray
    tt: np.ndarray
    tc: np.ndarray
    pair_t: np.ndarray  # [steps + 1, pairs]
    pair_c: np.ndarray  # [steps + 1, pairs]
    n_pair_queries: int  # pairs * pixels

    @property
    def num_batches(self) -> int:
        return int(self.u.shape[0])

    @property
    def queries_per_batch(self) -> int:
        return int(self.u.shape[1])


def clip_key(name: str) -> int:
    """Stable integer key of a clip name (seeds its schedule)."""
    return int(zlib.crc32(name.encode("utf-8")))


def build_schedule(num_frames: int, cfg: TTTConfig, key: int = 0) -> Schedule:
    """Random label-free queries for ``cfg.steps`` training batches plus one probe batch.

    Pairs ``(t, c)`` have ``t`` uniform and ``c`` uniform among the other frames; pixels are
    uniform in ``[0, 1]^2``. Distillation queries have uniform pixels, ``t_s`` and ``t_t``,
    and ``t_c`` = ``t_t``, 0 or a uniform frame with equal probability.
    """
    T = int(num_frames)
    if T < 2:
        raise ValueError("TTT needs a clip of at least 2 frames (camera pairs).")
    rng = np.random.default_rng([int(cfg.seed), int(key)])
    B = int(cfg.steps) + 1
    P, n, D = int(cfg.pairs), int(cfg.pixels), int(cfg.distill_queries)
    pair_t = rng.integers(0, T, size=(B, P))
    pair_c = (pair_t + rng.integers(1, T, size=(B, P))) % T
    uv = rng.random((B, P, n, 2))
    t_rep = np.repeat(pair_t, n, axis=1)
    c_rep = np.repeat(pair_c, n, axis=1)
    du, dv = rng.random((B, D)), rng.random((B, D))
    dts = rng.integers(0, T, size=(B, D))
    dtt = rng.integers(0, T, size=(B, D))
    mode = rng.integers(0, 3, size=(B, D))
    dtc = np.where(mode == 0, dtt, np.where(mode == 1, 0, rng.integers(0, T, size=(B, D))))
    flat_u = uv[..., 0].reshape(B, P * n)
    flat_v = uv[..., 1].reshape(B, P * n)
    return Schedule(
        u=np.concatenate([flat_u, flat_u, du], axis=1).astype(np.float32),
        v=np.concatenate([flat_v, flat_v, dv], axis=1).astype(np.float32),
        ts=np.concatenate([t_rep, t_rep, dts], axis=1).astype(np.int64),
        tt=np.concatenate([t_rep, t_rep, dtt], axis=1).astype(np.int64),
        tc=np.concatenate([t_rep, c_rep, dtc], axis=1).astype(np.int64),
        pair_t=pair_t.astype(np.int64),
        pair_c=pair_c.astype(np.int64),
        n_pair_queries=P * n,
    )


# --------------------------------------------------------------------------------------
# Adaptation
# --------------------------------------------------------------------------------------


def _decode_with_grad(engine: Any, q: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """One differentiable decoder pass over ``q`` (1-D tensors) against the cached memory."""
    m = _unwrap(engine.model)
    query = {
        "u": q["u"].view(1, -1),
        "v": q["v"].view(1, -1),
        "t_src": q["ts"].view(1, -1),
        "t_tgt": q["tt"].view(1, -1),
        "t_cam": q["tc"].view(1, -1),
    }
    out = m.decode_queries(video=engine.video_model, query=query, memory=engine.memory)
    return out["xyz_3d"][0].float(), out["uv_2d"][0].float()


def _autocast(device: torch.device, amp: str | None) -> contextlib.AbstractContextManager:
    if amp is None or device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=_AMP[amp])


class _PairPoses:
    """``T*`` per pair: the label-free fit (``camera_swap``) or the GT pose (``gt_pose``)."""

    def __init__(
        self,
        cfg: TTTConfig,
        sched: Schedule,
        device: torch.device,
        T_w2c: np.ndarray | None,
        scale: float | None,
    ) -> None:
        self.loss = cfg.loss
        self.R_gt: torch.Tensor | None = None
        self.t_gt: torch.Tensor | None = None
        if cfg.loss == "gt_pose":
            if T_w2c is None or scale is None or not np.isfinite(scale) or scale <= 0:
                raise ValueError("loss='gt_pose' needs T_w2c and a positive finite clip scale.")
            rel = geo.relative_pose(np.asarray(T_w2c, dtype=np.float64), sched.pair_t, sched.pair_c)  # [B, P, 4, 4]
            self.R_gt = torch.from_numpy(rel[..., :3, :3]).to(device=device, dtype=torch.float32)
            self.t_gt = torch.from_numpy(rel[..., :3, 3] / float(scale)).to(device=device, dtype=torch.float32)

    def __call__(self, batch: int, P_self: torch.Tensor, P_cross: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.loss == "gt_pose":
            assert self.R_gt is not None and self.t_gt is not None
            return self.R_gt[batch], self.t_gt[batch]
        with torch.no_grad():
            R, t = umeyama_se3(P_self.detach().double(), P_cross.detach().double())
        return R.float(), t.float()


def adapt(
    engine: Any,
    cfg: TTTConfig,
    params: dict[str, torch.nn.Parameter],
    *,
    key: int = 0,
    T_w2c: np.ndarray | None = None,
    scale: float | None = None,
) -> dict[str, Any]:
    """Adapt ``params`` of ``engine.model`` in place on the clip encoded in ``engine``.

    The caller saves the weights first (:func:`snapshot`) and puts them back after decoding
    (:func:`restore`). ``T_w2c`` (world = clip frame 0) and ``scale`` (GT metres per model
    unit) are only used by ``loss="gt_pose"``. Returns per-clip statistics (all label-free
    except under ``gt_pose``).
    """
    info: dict[str, Any] = {"steps": int(cfg.steps), "n_params": int(sum(p.numel() for p in params.values()))}
    if cfg.steps == 0:
        return info
    start = time.perf_counter()
    device = engine.device
    sched = build_schedule(engine.num_frames, cfg, key)
    B, Q, npq = sched.num_batches, sched.queries_per_batch, sched.n_pair_queries
    P, n = int(cfg.pairs), int(cfg.pixels)

    # Teacher: the unadapted model on every batch (no grad, the engine's own precision).
    teacher = engine.decode(sched.u.reshape(-1), sched.v.reshape(-1), sched.ts.reshape(-1), sched.tt.reshape(-1), sched.tc.reshape(-1))
    xyz0 = torch.from_numpy(teacher["xyz_3d"]).to(device).view(B, Q, 3)
    uv0 = torch.from_numpy(teacher["uv_2d"]).to(device).view(B, Q, 2)
    queries = {
        name: torch.from_numpy(getattr(sched, name)).to(device)
        for name in ("u", "v", "ts", "tt", "tc")
    }
    poses = _PairPoses(cfg, sched, device, T_w2c, scale)

    def pair_points(xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return xyz[:npq].reshape(P, n, 3), xyz[npq : 2 * npq].reshape(P, n, 3)

    def residual(batch: int, xyz: torch.Tensor) -> torch.Tensor:
        P_self, P_cross = pair_points(xyz)
        R, t = poses(batch, P_self, P_cross)
        return camera_swap_residual(P_self, P_cross, R, t)

    with torch.no_grad():
        r0_train = torch.cat([residual(b, xyz0[b]).reshape(-1) for b in range(B - 1)])
        delta = float(torch.nanmedian(r0_train).clamp_min(1e-8).item())
        r0_probe = residual(B - 1, xyz0[B - 1])

    flags = {name: p.requires_grad for name, p in engine.model.named_parameters()}
    for p in engine.model.parameters():
        p.requires_grad_(False)
    for p in params.values():
        p.requires_grad_(True)
    engine.model.eval()  # dropout off; gradients still flow
    opt = torch.optim.Adam(list(params.values()), lr=float(cfg.lr))
    l_cs_hist: list[float] = []
    l_d_hist: list[float] = []
    try:
        for b in range(B - 1):
            for group in opt.param_groups:
                group["lr"] = float(cfg.lr) * (min(1.0, (b + 1) / cfg.warmup) if cfg.warmup > 0 else 1.0)
            q = {name: tensor[b] for name, tensor in queries.items()}
            with _autocast(device, cfg.amp):
                xyz, uv = _decode_with_grad(engine, q)
            r = residual(b, xyz)
            l_cs = penalty(r, cfg.psi, delta).mean()
            l_xyz, l_uv = distill_terms(xyz, uv, xyz0[b], uv0[b], delta)
            loss = float(cfg.lam_cs) * l_cs + float(cfg.lam_distill) * (l_xyz + l_uv)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(list(params.values()), float(cfg.grad_clip))
            opt.step()
            l_cs_hist.append(float(l_cs.detach()))
            l_d_hist.append(float((l_xyz + l_uv).detach()))
            if not np.isfinite(l_cs_hist[-1]) or not np.isfinite(l_d_hist[-1]):
                raise FloatingPointError(f"TTT loss became non-finite at step {b}")
    finally:
        for name, p in engine.model.named_parameters():
            p.requires_grad_(flags[name])
        del opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Probe batch (never trained on): residual and drift, before vs after.
    pq = {name: tensor[B - 1] for name, tensor in queries.items()}
    probe = engine.decode(*(pq[k].cpu().numpy() for k in ("u", "v", "ts", "tt", "tc")))
    xyz1 = torch.from_numpy(probe["xyz_3d"]).to(device)
    uv1 = torch.from_numpy(probe["uv_2d"]).to(device)
    with torch.no_grad():
        r1_probe = residual(B - 1, xyz1)
        z0 = xyz0[B - 1, :, 2]
        ok = z0.abs() > _EPS
        depth_ratio = torch.nanmedian(xyz1[ok, 2] / z0[ok])
        drift_rel = torch.nanmedian((xyz1 - xyz0[B - 1]).norm(dim=-1) / z0.abs().clamp_min(_EPS))
        drift_px = torch.nanmedian(((uv1 - uv0[B - 1]) * UV_PX).norm(dim=-1))
    k = min(10, len(l_cs_hist))
    info.update(
        {
            "delta": delta,
            "loss_cs_first": l_cs_hist[0],
            "loss_cs_last10": float(np.mean(l_cs_hist[-k:])),
            "loss_distill_last10": float(np.mean(l_d_hist[-k:])),
            "loss_cs_hist": [round(x, 5) for x in l_cs_hist],
            "loss_distill_hist": [round(x, 5) for x in l_d_hist],
            "probe_res_median_before": float(torch.nanmedian(r0_probe).item()),
            "probe_res_median_after": float(torch.nanmedian(r1_probe).item()),
            "probe_res_mean_before": float(torch.nanmean(r0_probe).item()),
            "probe_res_mean_after": float(torch.nanmean(r1_probe).item()),
            "probe_depth_ratio_median": float(depth_ratio.item()),
            "probe_drift_rel_median": float(drift_rel.item()),
            "probe_drift_px_median": float(drift_px.item()),
            "seconds": float(time.perf_counter() - start),
            "max_mem_gb": float(torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else float("nan"),
        }
    )
    return info
