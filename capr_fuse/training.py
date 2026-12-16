"""SSAC training with independent FIT and UPDATE solves per scene."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .data_io import NativeManifest, PreparedCase, load_case
from .objective import FusionObjective
from .pipeline import make_components, model_config, read_config, set_global_seed
from .response import physical_anchor
from .solver import solve_image
from .support import make_support_descriptors
from .training_loss import (
    auxiliary_inputs,
    coordinate_gradients,
    implicit_gradients,
    prediction_losses,
    reference_loss,
    sample_block,
)


@dataclass
class TrainingScene:
    case: PreparedCase
    core: torch.Tensor
    anchor: torch.Tensor
    objective: FusionObjective
    starts: dict = field(default_factory=dict)


def prepare_scene(ref, channels, device, potential):
    if ref.track != "A" or ref.split != "train":
        raise ValueError("SSAC supervision requires a Track A training sample")
    case = load_case(
        ref, channels=channels, device=device, training=True, require_anchor_cov=False
    )
    if case.reference_train is None or case.truth_q_train is None:
        raise ValueError("Missing train_reference_x or train_truth_theta_m")
    shape = case.reference_train.shape[1:]
    if channels == 4:
        if ref.evaluation_path is None:
            raise ValueError("A4 training needs a reference_valid footprint")
        with np.load(ref.evaluation_path, allow_pickle=False) as file:
            core = torch.as_tensor(file["reference_valid"], device=device)
    else:
        if shape != (96, 96):
            raise ValueError("A8 training requires a 96 x 96 canvas")
        core = torch.zeros(shape, dtype=torch.bool, device=device)
        core[24:72, 24:72] = True
    if core.shape != shape or core.dtype != torch.bool or not core.any():
        raise ValueError("Expected a nonempty boolean reference mask on the output grid")
    anchor = physical_anchor(case, case.truth_q_train)
    objective = FusionObjective(case.observations, case.spectral, potential)
    return TrainingScene(case, core, anchor, objective)


def solve_root(scene, obj, conditioner, config, stage):
    """Keep a separate numerical start for each role. Recheck every solution."""
    q = scene.case.truth_q_train
    descriptor = make_support_descriptors(
        obj.observations, obj.spectral, q, scene.anchor.shape[-2:], config.support
    )
    condition = conditioner(descriptor)
    obj._native_tangent_cache = None
    solution = solve_image(
        obj,
        q,
        condition.detached(),
        scene.anchor,
        starting=scene.starts.get(stage, scene.anchor),
        stage=stage,
        config=config.image,
    )
    limits = config.image
    if not (
        solution.converged
        and solution.stationarity <= limits.kkt_tol
        and solution.primal <= limits.primal_tol
        and solution.dual <= limits.dual_tol
        and solution.negativity <= limits.feasibility_tol
    ):
        raise RuntimeError(f"Uncertified {stage} solution for {scene.case.ref.sample_id}")
    scene.starts[stage] = solution.coefficients.detach()
    return solution, condition


def train_step(scene, nets, cfg, config, optimizer, epoch, scene_index):
    """Differentiate both roots at identical weights, then take one Adam step."""
    case = scene.case
    q = case.truth_q_train
    params = [p for net in nets for p in net.parameters()]
    weights = cfg["loss"]
    fit = scene.objective
    update = fit
    block = None
    if cfg["channels"] == 8:
        msi10 = next(item for item in case.observations.items if item.name == "MSI10")
        block = sample_block(msi10.update_mask, scene.core, epoch, scene_index)
        safe = auxiliary_inputs(case.observations, block)
        # The deleted region changes each epoch. Do not carry factors across masks.
        fit = FusionObjective(case.observations, case.spectral, nets[0])
        update = FusionObjective(safe, case.spectral, nets[0])

    def reconstruction(image):
        return [reference_loss(image, case.reference_train, scene.core, weights)]

    def prediction(image):
        return prediction_losses(
            image, case.observations, q, scene.core, block, weights["held_prediction"]
        )

    gradients = []
    total = 0.0
    for stage, obj, loss_fn in (("fit", fit, reconstruction), ("update", update, prediction)):
        solution, condition = solve_root(scene, obj, nets[1], config, stage)
        loss, group = implicit_gradients(
            obj, condition, q, scene.anchor, solution, stage, config, params, loss_fn, cfg
        )
        total += loss
        gradients.extend(group)

    direction = sum(gradients) if block is None else coordinate_gradients(gradients)
    if not torch.isfinite(direction).all():
        raise FloatingPointError("Nonfinite SSAC gradient")
    optimizer.zero_grad(set_to_none=True)
    for p, grad in zip(params, direction.split([param.numel() for param in params])):
        p.grad = grad.reshape_as(p)
    optimizer.step()
    return total


def train(mode, manifest, output, device="cuda", epochs=None):
    """Run to the paper's selected epoch from seed 17, without online test access."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if mode not in ("A4", "A8"):
        raise ValueError("Use A4 or A8 to train the corresponding prior")
    if epochs is None:
        epochs = 752 if mode == "A4" else 24 + 240
    if epochs <= 0:
        raise ValueError("Epoch count must be positive")

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cfg = read_config(mode)
    config = model_config(cfg)
    set_global_seed(cfg["seed"])
    nets = make_components(cfg, device)
    optimizer = torch.optim.Adam(
        [p for net in nets for p in net.parameters()],
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    refs = NativeManifest(manifest).select("train", "A")
    if not refs:
        raise ValueError("No Track A training cases in the manifest")
    scenes = [prepare_scene(ref, cfg["channels"], device, nets[0]) for ref in refs]
    if mode == "A8":
        # Compute initial FIT roots from the untrained network. Only numerical
        # starts are reset after 24 epochs. Network and Adam state continue.
        for scene in scenes:
            solve_root(scene, scene.objective, nets[1], config, "fit")
        initial = [scene.starts["fit"] for scene in scenes]

    output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        if mode == "A8" and epoch == 25:
            for scene, coeff in zip(scenes, initial):
                scene.starts = {"fit": coeff}
        for index, scene in enumerate(scenes):
            loss = train_step(scene, nets, cfg, config, optimizer, epoch, index)
            print(f"{epoch}/{epochs}  {scene.case.ref.sample_id}  loss={loss:.9g}", flush=True)

        checkpoint = {
            "potential": nets[0].state_dict(),
            "conditioner": nets[1].state_dict(),
            "optimizer": optimizer.state_dict(),
            "channels": cfg["channels"],
            "epoch": epoch,
        }
        tmp = output.with_suffix(output.suffix + ".part")
        torch.save(checkpoint, tmp)
        tmp.replace(output)
