"""AngelSpec-aligned FP32-master Muon + AdamW optimizer for DFly2 on Qwen3.8-27B QSA.

Implements Momentum-Orthogonalized-by-Newton-Schulz (Muon) for >=2D linear maps
alongside FP32-master AdamW for norms, biases, scalar/vector gates, embeddings,
``mask_emb``, and ``confidence_head``, plus per-module LR scaling so randomly/zero-
initialized adaptation heads (``inj_*``, ``mask_emb``, ``correction.*``,
``confidence_head.*``) train at a higher effective rate than pretrained target-copied
backbone layers.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import nn

_NO_MUON_TAGS = (
    "embed_tokens",
    "lm_head",
    "confidence_head",
    "mask_emb",
    "block_gate_bias",
    "inj_gate",
    "inj_mask_gate",
)

_NO_DECAY_TAGS = (
    "norm",
    "bias",
    "inj_gate",
    "inj_mask_gate",
    "mask_emb",
    "block_gate_bias",
)

_NEW_MODULE_TAGS = (
    "inj_",
    "mask_emb",
    "correction.",
    "confidence_head.",
)


def adjust_lr_for_muon(lr: float, param_shape: Iterable[int], matched_adamw_rms: float = 0.2) -> float:
    """Scale Muon base LR per matrix to match AdamW update RMS (Moonlight/AngelSpec rule)."""
    shape = tuple(param_shape)
    rows, cols = int(shape[0]), int(shape[1])
    return float(lr) * math.sqrt(max(rows, cols)) * float(matched_adamw_rms)


def zeropower_via_newtonschulz5(
    grad: torch.Tensor,
    steps: int = 5,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute approximate orthogonal polar factor U V^T via quintic Newton-Schulz."""
    if grad.ndim < 2:
        raise ValueError(f"Newton-Schulz requires >=2D tensor, got shape {tuple(grad.shape)}")
    if dtype is None:
        dtype = torch.bfloat16 if grad.is_cuda else torch.float32

    a, b, c = (3.4445, -4.7750, 2.0315)
    x = grad.to(dtype)
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(int(steps)):
        a_mat = x @ x.mT
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transpose:
        x = x.mT
    return x


def is_muon_matrix(name: str, param: torch.Tensor) -> bool:
    """Return True iff parameter is a linear-map matrix suitable for Muon orthogonalization."""
    if param.ndim < 2:
        return False
    lowered = name.lower()
    return not any(tag in lowered for tag in _NO_MUON_TAGS)


def build_new_module_lr_scales(model: nn.Module, new_module_lr_scale: float = 1.0) -> dict[str, float]:
    """Assign higher LR multipliers to newly initialized DFly2 heads vs target-copied backbone."""
    scale = float(new_module_lr_scale)
    if scale <= 0.0:
        raise ValueError(f"new_module_lr_scale must be > 0, got {new_module_lr_scale}")
    scales: dict[str, float] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        scales[name] = scale if any(tag in name for tag in _NEW_MODULE_TAGS) else 1.0
    return scales


def validate_adamw_inner_state(
    inner_state: object,
    expected_params: list[torch.Tensor],
    expect_populated: bool,
    owner: str,
) -> None:
    """Validate AdamW ``inner_optimizer`` state_dict structure, moment presence, and tensor shapes."""
    if not isinstance(inner_state, dict):
        raise ValueError(f"{owner} missing dict inner_optimizer state")
    param_groups = inner_state.get("param_groups")
    state_map = inner_state.get("state")
    if not isinstance(param_groups, list) or not isinstance(state_map, dict):
        raise ValueError(f"{owner} malformed inner_optimizer state (expected param_groups list and state dict)")
    expected_ids = [pid for grp in param_groups if isinstance(grp, dict) for pid in (grp.get("params") or [])]
    if len(expected_ids) != len(expected_params):
        raise ValueError(
            f"{owner} AdamW parameter count mismatch: {len(expected_ids)} vs {len(expected_params)}"
        )
    has_any_entry = any(state_map.get(pid, state_map.get(str(pid))) is not None for pid in expected_ids)
    require_all = bool(expect_populated) or has_any_entry
    for pid, mp in zip(expected_ids, expected_params):
        entry = state_map.get(pid, state_map.get(str(pid)))
        if entry is None:
            if require_all:
                raise ValueError(f"{owner} missing populated AdamW moment state for param id {pid!r}")
            continue
        if not isinstance(entry, dict) or "exp_avg" not in entry or "exp_avg_sq" not in entry or "step" not in entry:
            raise ValueError(f"{owner} incomplete AdamW moment entry for param id {pid!r}")
        for mom_key in ("exp_avg", "exp_avg_sq"):
            mom_t = entry[mom_key]
            if not isinstance(mom_t, torch.Tensor) or tuple(mom_t.shape) != tuple(mp.shape):
                got_shape = tuple(mom_t.shape) if isinstance(mom_t, torch.Tensor) else type(mom_t).__name__
                raise ValueError(
                    f"{owner} AdamW {mom_key} shape mismatch for param id {pid!r}: {got_shape} vs {tuple(mp.shape)}"
                )


class MasterWeightMuonAdamW:
    """FP32-master hybrid optimizer: Muon for matrices, AdamW for norms/biases/gates/heads."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 3e-4,
        *,
        weight_decay: float = 0.01,
        muon_weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.95),
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        muon_ns_steps: int = 5,
        muon_matched_adamw_rms: float = 0.2,
        lr_scales: dict[str, float] | None = None,
        fused: bool = False,
    ) -> None:
        self._base_lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.muon_weight_decay = float(muon_weight_decay)
        self.betas = (float(betas[0]), float(betas[1]))
        self.muon_momentum = float(muon_momentum)
        self.muon_nesterov = bool(muon_nesterov)
        self.muon_ns_steps = int(muon_ns_steps)
        self.muon_matched_adamw_rms = float(muon_matched_adamw_rms)

        self._param_names: list[str] = []
        self._model_params: list[nn.Parameter] = []
        self._master_params: list[nn.Parameter] = []
        self._lr_scales: list[float] = []
        self._step_count: int = 0
        self.last_conf_grad_norm: float | None = None
        seen_ids: set[int] = set()

        scale_map = lr_scales or {}
        for name, param in model.named_parameters():
            if not param.requires_grad or id(param) in seen_ids:
                continue
            seen_ids.add(id(param))
            if param.dtype != torch.float32:
                master = nn.Parameter(param.detach().to(torch.float32).clone(), requires_grad=True)
            else:
                master = param
            self._param_names.append(name)
            self._model_params.append(param)
            self._master_params.append(master)
            self._lr_scales.append(float(scale_map.get(name, 1.0)))

        self._backbone_master_params: list[nn.Parameter] = [
            mp for name, mp in zip(self._param_names, self._master_params)
            if not name.startswith("confidence_head.")
        ]
        self._conf_master_params: list[nn.Parameter] = [
            mp for name, mp in zip(self._param_names, self._master_params)
            if name.startswith("confidence_head.")
        ]

        self._muon_indices: list[int] = []
        adamw_indices: list[int] = []
        for idx, (name, mp) in enumerate(zip(self._param_names, self._master_params)):
            if is_muon_matrix(name, mp):
                self._muon_indices.append(idx)
            else:
                adamw_indices.append(idx)

        self._muon_bufs: dict[int, torch.Tensor] = {
            idx: torch.zeros_like(self._master_params[idx]) for idx in self._muon_indices
        }

        grouped: dict[tuple[float, float], list[nn.Parameter]] = {}
        for idx in adamw_indices:
            name = self._param_names[idx]
            mp = self._master_params[idx]
            wd = 0.0 if (mp.ndim < 2 or any(tag in name.lower() for tag in _NO_DECAY_TAGS)) else self.weight_decay
            scale = self._lr_scales[idx]
            grouped.setdefault((wd, scale), []).append(mp)

        adamw_groups: list[dict] = []
        self._group_lr_scales: list[float] = []
        for (wd, scale) in sorted(grouped.keys(), key=lambda x: (x[1], x[0])):
            adamw_groups.append(
                {
                    "params": grouped[(wd, scale)],
                    "weight_decay": wd,
                    "lr_scale": scale,
                    "lr": self._base_lr * scale,
                }
            )
            self._group_lr_scales.append(scale)

        if adamw_groups:
            has_cuda = any(mp.is_cuda for grp in adamw_groups for mp in grp["params"])
            self._opt: torch.optim.AdamW | None = torch.optim.AdamW(
                adamw_groups,
                lr=self._base_lr,
                betas=self.betas,
                fused=(fused and has_cuda),
            )
        else:
            self._opt = None

    @property
    def param_groups(self) -> list[dict]:
        if self._opt is None:
            return [{"lr": self._base_lr, "lr_scale": 1.0}]
        return self._opt.param_groups

    @property
    def base_lr(self) -> float:
        return self._base_lr

    def set_lr(self, base_lr: float) -> None:
        self._base_lr = float(base_lr)
        if self._opt is not None:
            for group in self._opt.param_groups:
                group["lr"] = self._base_lr * float(group.get("lr_scale", 1.0))

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self._model_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()
        if self._opt is not None:
            self._opt.zero_grad(set_to_none=set_to_none)

    def clip_grad_norm_(self, max_norm: float = 1.0) -> torch.Tensor:
        self.last_conf_grad_norm = None
        for p, mp in zip(self._model_params, self._master_params):
            if p is mp:
                continue
            mp.grad = None if p.grad is None else p.grad.detach().to(torch.float32)
        backbone_params = [mp for mp in self._backbone_master_params if mp.grad is not None]
        conf_params = [mp for mp in self._conf_master_params if mp.grad is not None]
        zero = torch.zeros(
            (),
            device=self._master_params[0].device if self._master_params else "cpu",
            dtype=torch.float32,
        )
        backbone_norm = torch.nn.utils.clip_grad_norm_(backbone_params, max_norm) if backbone_params else zero
        if conf_params:
            conf_norm = torch.nn.utils.clip_grad_norm_(conf_params, max_norm)
            self.last_conf_grad_norm = float(conf_norm.item())
            if not torch.isfinite(conf_norm):
                return conf_norm
            if not backbone_params:
                return conf_norm
        return backbone_norm

    def discard_grads(self) -> None:
        for mp in self._master_params:
            mp.grad = None
        self.zero_grad(set_to_none=True)

    @torch.no_grad()
    def _muon_update(self) -> None:
        momentum = self.muon_momentum
        wd = self.muon_weight_decay
        for idx in self._muon_indices:
            mp = self._master_params[idx]
            g = mp.grad
            if g is None:
                continue
            g_flat = g.view(g.size(0), -1) if g.ndim > 2 else g
            buf = self._muon_bufs[idx]
            buf_view = buf.view(buf.size(0), -1) if buf.ndim > 2 else buf
            buf_view.mul_(momentum).add_(g_flat)
            upd = g_flat.add(buf_view, alpha=momentum) if self.muon_nesterov else buf_view
            u = zeropower_via_newtonschulz5(upd, steps=self.muon_ns_steps)
            lr_i = self._base_lr * self._lr_scales[idx]
            adjusted_lr = adjust_lr_for_muon(lr_i, upd.shape, self.muon_matched_adamw_rms)
            if wd > 0.0:
                mp.data.mul_(1.0 - lr_i * wd)
            mp.data.add_(u.view_as(mp).to(mp.dtype), alpha=-adjusted_lr)

    def step(self) -> None:
        self._muon_update()
        if self._opt is not None:
            self._opt.step()
        self._step_count += 1
        with torch.no_grad():
            for p, mp in zip(self._model_params, self._master_params):
                if p is not mp:
                    p.data.copy_(mp.data.to(p.dtype))
                    mp.grad = None
                p.grad = None

    def sync_from_model(self) -> None:
        with torch.no_grad():
            for p, mp in zip(self._model_params, self._master_params):
                if p is not mp:
                    mp.data.copy_(p.data.to(torch.float32))

    def summary(self) -> str:
        n_muon = len(self._muon_indices)
        n_adamw = len(self._master_params) - n_muon
        scaled = sum(1 for s in self._lr_scales if abs(s - 1.0) > 1e-6)
        return (
            f"MasterWeightMuonAdamW(muon={n_muon} mats [wd={self.muon_weight_decay}, "
            f"mom={self.muon_momentum}, ns={self.muon_ns_steps}], "
            f"adamw={n_adamw} params [wd={self.weight_decay}, betas={self.betas}], "
            f"scaled_params={scaled})"
        )

    def state_dict(self) -> dict:
        return {
            "format": "fp32_master_muon_adamw_v1",
            "base_lr": self._base_lr,
            "step_count": int(self._step_count),
            "param_names": list(self._param_names),
            "param_shapes": [list(mp.shape) for mp in self._master_params],
            "inner_optimizer": self._opt.state_dict() if self._opt is not None else None,
            "master_weights": [mp.detach().to(device="cpu", copy=True) for mp in self._master_params],
            "muon_bufs": {
                int(idx): buf.detach().to(device="cpu", copy=True)
                for idx, buf in self._muon_bufs.items()
            },
        }

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict) or state.get("format") != "fp32_master_muon_adamw_v1":
            raise ValueError("incompatible optimizer state format for MasterWeightMuonAdamW")
        saved_names = state.get("param_names")
        if saved_names is not None and list(saved_names) != list(self._param_names):
            raise ValueError("parameter name mismatch in MasterWeightMuonAdamW checkpoint")
        saved_weights = state.get("master_weights") or []
        if len(saved_weights) != len(self._master_params):
            raise ValueError(
                f"master weight count mismatch: {len(saved_weights)} vs {len(self._master_params)}"
            )
        for name, mp, saved_w in zip(self._param_names, self._master_params, saved_weights):
            if tuple(saved_w.shape) != tuple(mp.shape):
                raise ValueError(
                    f"master weight shape mismatch for {name}: {tuple(saved_w.shape)} vs {tuple(mp.shape)}"
                )
        saved_bufs = state.get("muon_bufs") or {}
        if len(saved_bufs) != len(self._muon_bufs):
            raise ValueError(f"muon buffer count mismatch: {len(saved_bufs)} vs {len(self._muon_bufs)}")
        has_nonzero_muon = False
        for idx, buf in self._muon_bufs.items():
            key = idx if idx in saved_bufs else str(idx)
            if key not in saved_bufs:
                raise ValueError(f"missing muon momentum buffer for index {idx} ({self._param_names[idx]})")
            if tuple(saved_bufs[key].shape) != tuple(buf.shape):
                raise ValueError(
                    f"muon buffer shape mismatch for {self._param_names[idx]}: "
                    f"{tuple(saved_bufs[key].shape)} vs {tuple(buf.shape)}"
                )
            if bool(saved_bufs[key].detach().abs().max().item() > 0.0):
                has_nonzero_muon = True
        inner_state = state.get("inner_optimizer")
        expect_adam = (int(state.get("step_count", 0)) > 0) or has_nonzero_muon
        if self._opt is not None:
            if inner_state is None:
                raise ValueError("missing inner AdamW optimizer state in MasterWeightMuonAdamW checkpoint")
            adam_params = [p for grp in self._opt.param_groups for p in grp["params"]]
            validate_adamw_inner_state(inner_state, adam_params, expect_adam, "MasterWeightMuonAdamW")
            self._opt.load_state_dict(inner_state)
            for group, scale in zip(self._opt.param_groups, self._group_lr_scales):
                group["lr_scale"] = scale
        self._step_count = int(state.get("step_count", 1 if expect_adam else 0))
        if "base_lr" in state:
            self.set_lr(float(state["base_lr"]))
        with torch.no_grad():
            for (p, mp), saved_w in zip(zip(self._model_params, self._master_params), saved_weights):
                mp.data.copy_(saved_w.to(device=mp.device, dtype=torch.float32))
                if p is not mp:
                    p.data.copy_(mp.data.to(p.dtype))
            for idx, buf in self._muon_bufs.items():
                key = idx if idx in saved_bufs else str(idx)
                buf.data.copy_(saved_bufs[key].to(device=buf.device, dtype=torch.float32))
