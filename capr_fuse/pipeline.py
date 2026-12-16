"""Shared FP64 architecture and configuration for training and inference."""

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .coupling import CouplingConfig
from .potential import ConditionalPotential, SupportConditioner
from .solver import ImageSolveConfig
from .support import SupportConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@dataclass(frozen=True)
class ModelConfig:
    image: ImageSolveConfig
    coupling: CouplingConfig
    support: SupportConfig


def read_config(mode):
    if mode not in ("A4", "A8", "B4", "B8"):
        raise ValueError(f"Unexpected mode {mode}")
    cfg = json.loads((CONFIGS / "model.json").read_text("utf8"))
    channel = cfg.pop("sensors")[mode[1]]
    cfg["channels"] = int(mode[1])
    cfg["loss"] = channel["loss"]
    cfg["model"] = dict(
        image=cfg.pop("image"), coupling=cfg.pop("coupling"), support=channel["support"]
    )
    return cfg


def model_config(cfg):
    model = cfg["model"]
    return ModelConfig(
        ImageSolveConfig(**model["image"]),
        CouplingConfig(**model["coupling"]),
        SupportConfig(**model["support"]),
    )


def set_global_seed(seed: int):
    if not __debug__:
        raise RuntimeError("Numerical certificates require Python without -O")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def make_components(cfg, device):
    m = cfg.get("architecture", {})
    allowed = {
        "bands",
        "filters",
        "hidden",
        "kernel_size",
        "anchor_strength",
        "tau",
        "max_weight",
        "target_scale",
    }
    if set(m) - allowed:
        raise ValueError(f"Unknown architecture options: {set(m) - allowed}")
    bands = int(m.get("bands", 86))
    n = int(m.get("filters", 4))
    if bands < 2 or n < 1:
        raise ValueError("invalid architecture")
    obs_branches = 2 if cfg["channels"] == 4 else 3
    potential = ConditionalPotential(
        bands,
        n,
        int(m.get("kernel_size", 3)),
        float(m.get("anchor_strength", 0.02)),
        float(m.get("tau", 0.01)),
    ).to(device=device, dtype=torch.float64)
    conditioner = SupportConditioner.for_native_support(
        obs_branches,
        bands,
        n,
        int(m.get("hidden", 16)),
        float(m.get("max_weight", 0.2)),
        float(m.get("target_scale", 0.05)),
    ).to(device=device, dtype=torch.float64)
    return potential, conditioner


def load_components(cfg, checkpoint, device):
    """Load both learned modules with their original state-dict keys."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("channels", cfg["channels"]) != cfg["channels"]:
        raise ValueError("Checkpoint band count does not match the input mode")
    modules = make_components(cfg, device)
    for module, key in zip(modules, ("potential", "conditioner")):
        module.load_state_dict(state[key], strict=True)
        module.eval().requires_grad_(False)
    return modules
