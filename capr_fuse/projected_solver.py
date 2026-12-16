"""Certified coefficient-space projection solver for the original SSAC target."""

import time

import torch

from .projection import SpectralProjector


def solve_projected(obj, q, cond, anchor, starting, stage, cfg):
    """Safeguarded Anderson acceleration of equivalent Douglas–Rachford.

    a=prox_(F/rho)(s), z=P_C(2a-s), T(s)=s+z-a. Only certified smooth
    solves and full-inequality projections enter this map. An accelerated
    candidate is admitted by a decaying fixed-point residual safeguard
    following Fu, Zhang and Boyd (2020); otherwise the ordinary map is used.
    Neither the multisecant least squares nor rho changes the SSAC target.
    """
    from .solver import ImageSolution, _solve_a_newton_cg

    began = time.perf_counter()
    q = q.detach()
    cond = cond.detached()
    anchor = anchor.detach()
    e = obj.spectral.basis
    obj.potential.eval()
    if (
        float((e.T @ e - torch.eye(e.shape[1], device=e.device, dtype=e.dtype)).abs().max())
        > 1e-12
    ):
        raise ValueError("coefficient split requires the frozen orthonormal PCA basis")

    def flatten(a):
        return a.flatten(1).T.contiguous()

    def unpack(z):
        return z.T.reshape_as(anchor).contiguous()

    cached = getattr(obj, "_projected_warm_cache", {}).get(stage)
    use_warm = (
        cfg.reuse_solver_state
        and cached is not None
        and cached["anchor"].shape == anchor.shape
        and cached["anchor"].device == anchor.device
        and torch.equal(cached["anchor"], anchor)
        and (
            starting is None
            or torch.equal(starting.detach(), anchor)
            or torch.equal(cached["coefficients"], starting.detach())
        )
    )
    if use_warm:
        # Numerical initial guesses only. No previous energy, gradient,
        # Hessian or convergence certificate is reused after a model update.
        initial = cached["coefficients"]
        projector = cached["projector"]
        projection = cached["projection"]
        rho = cached["rho"]
        s = cached["s"].clone()
        initial_a = cached["a"]
    else:
        projector = SpectralProjector(e, obj.spectral.mean, maxiter=cfg.projection_maxiter)
        initial = anchor if starting is None else starting
        projection = projector.project(flatten(initial))
        if not projection.converged:
            raise RuntimeError("initial projection unqualified")
        initial = unpack(projection.coefficients)
        av = initial.detach().requires_grad_(True)
        with torch.enable_grad():
            en = obj.energy(av, q, cond, anchor, stage)
            gg = torch.autograd.grad(en, av, create_graph=True)[0]
        power = torch.ones_like(av)
        power = power / power.norm()
        for _ in range(16):
            hp = torch.autograd.grad(gg, av, power, retain_graph=True)[0].detach()
            power = hp / hp.norm()
        rho = (
            max(float((power * hp).sum()), obj.potential.anchor_strength)
            * obj.potential.anchor_strength
        ) ** 0.5
        s = initial.clone()
        initial_a = initial
        del en, gg, av
    evaluations = 0
    map_seconds = 0.0

    def evaluate(center, previous_a, previous_projection):
        nonlocal evaluations, map_seconds
        t0 = time.perf_counter()
        a = _solve_a_newton_cg(
            obj,
            q,
            cond,
            anchor,
            previous_a,
            obj.spectral.decode(center),
            torch.zeros(
                (obj.spectral.bands, *anchor.shape[1:]), device=e.device, dtype=e.dtype
            ),
            rho,
            stage,
            cfg,
        )
        smooth = time.perf_counter() - t0
        t1 = time.perf_counter()
        result = projector.project(flatten(2 * a - center), warm=previous_projection)
        if not result.converged:
            raise RuntimeError("Douglas-Rachford projection unqualified")
        z = unpack(result.coefficients)
        residual = z - a
        evaluations += 1
        map_seconds += time.perf_counter() - t0
        return dict(
            a=a,
            z=z,
            residual=residual,
            projection=result,
            norm=float(residual.norm()),
            smooth_seconds=smooth,
            projection_seconds=time.perf_counter() - t1,
            newton_cg=obj._newton_cg_certificates,
        )

    current = evaluate(s, initial_a, projection)
    initial_residual = current["norm"]
    history_s = []
    history_f = []
    previous_z = initial
    trace = []
    accepted_count = 0
    rejected_count = 0
    converged = False
    for iteration in range(1, cfg.projected_steps + 1):
        z = current["z"]
        projection = current["projection"]
        x = obj.spectral.decode(z)
        multiplier = -rho * projection.dual.T.reshape_as(x)
        av = z.detach().requires_grad_(True)
        with torch.enable_grad():
            f = obj.energy(av, q, cond, anchor, stage)
            g = torch.autograd.grad(f, av)[0]
        na = max(1.0, float(z.norm()))
        nx = max(1.0, float(x.norm()))
        kkt_residual = g + torch.einsum("lk,lhw->khw", e, multiplier)
        kkt = float(kkt_residual.norm()) / na
        row = dict(
            iteration=iteration,
            warm_start=use_warm,
            phase="anderson_drs",
            energy=float(f.detach()),
            primal=current["norm"] / nx,
            dual=rho * float((z - previous_z).norm()) / na,
            stationarity=kkt,
            negativity=max(0.0, -float(x.min())),
            dual_sign=max(0.0, float(multiplier.max())),
            complementarity=float((multiplier * x).norm()) / nx,
            rho=rho,
            fixed_point_residual=current["norm"],
            smooth_seconds=current["smooth_seconds"],
            projection_seconds=current["projection_seconds"],
            projection_iterations=projection.iterations,
            projection_piqp_pixels=projection.piqp_pixels,
            newton_cg=current["newton_cg"],
            map_evaluations=evaluations,
            map_seconds=map_seconds,
            seconds=time.perf_counter() - began,
        )
        good = (
            row["primal"] <= cfg.primal_tol
            and row["dual"] <= cfg.dual_tol
            and kkt <= min(cfg.kkt_tol, cfg.dual_tol)
            and row["negativity"] <= cfg.feasibility_tol
            and row["dual_sign"] <= cfg.kkt_tol
            and row["complementarity"] <= cfg.kkt_tol
        )
        if good:
            independent = projector.project(flatten(z - g), warm=projection)
            if not independent.converged:
                raise RuntimeError("independent optimality projection unqualified")
            natural = float((z - unpack(independent.coefficients)).norm()) / na
            independent_lambda = -independent.dual.T.reshape_as(x)
            residual = g + torch.einsum("lk,lhw->khw", e, independent_lambda)
            independent_kkt = float(residual.norm()) / na
            row.update(
                natural_residual=natural,
                independent_stationarity=independent_kkt,
                objective_gap_upper=float(residual.square().sum())
                / (2 * obj.potential.anchor_strength)
                + abs(float((independent_lambda * x).sum())),
            )
            good = natural <= cfg.dual_tol and independent_kkt <= min(cfg.kkt_tol, cfg.dual_tol)
        if good:
            converged = True
        elif cfg.time_limit_s and row["seconds"] >= cfg.time_limit_s:
            row["termination"] = "TIME_BUDGET"
        elif iteration == cfg.projected_steps:
            row["termination"] = "ITERATION_BUDGET"
        history_s.append(s.detach())
        history_f.append(current["residual"].detach())
        if len(history_s) > cfg.projected_history + 1:
            history_s.pop(0)
            history_f.pop(0)
        if not good and "termination" not in row:
            base = s + current["residual"]
            next_point = base
            next_result = None
            if len(history_s) > 1:
                ds = torch.stack(
                    [history_s[j + 1] - history_s[j] for j in range(len(history_s) - 1)]
                ).flatten(1)
                df = torch.stack(
                    [history_f[j + 1] - history_f[j] for j in range(len(history_f) - 1)]
                ).flatten(1)
                gram = df @ df.T
                right = df @ current["residual"].flatten()
                eigen, rotation = torch.linalg.eigh((gram + gram.T) * 0.5)
                # Regularize only the extrapolation weights; actual nonlinear
                # residuals decide acceptance and original KKT decides success.
                regularizer = max(1e-8 * float(df.square().sum() + ds.square().sum()), 1e-30)
                weights = rotation @ ((rotation.T @ right) / (eigen.clamp_min(0) + regularizer))
                candidate = base - ((ds + df).T @ weights).reshape_as(s)
                if bool(torch.isfinite(candidate).all()):
                    probe = evaluate(candidate, current["a"], projection)
                    row.update(
                        acceleration_probe_residual=probe["norm"],
                        acceleration_weights_norm=float(weights.norm()),
                        acceleration_regularizer=regularizer,
                        safeguard_bound=1e6
                        * initial_residual
                        / (accepted_count + 1.0) ** 1.000001,
                    )
                    if (
                        current["norm"]
                        <= 1e6 * initial_residual / (accepted_count + 1.0) ** 1.000001
                    ):
                        next_point = candidate
                        next_result = probe
                        accepted_count += 1
                        row["acceleration"] = "ACCEPTED"
                    else:
                        rejected_count += 1
                        row["acceleration"] = "REJECTED"
            row.update(
                acceleration_accepted=accepted_count, acceleration_rejected=rejected_count
            )
            if next_result is None:
                next_result = evaluate(next_point, current["a"], projection)
            previous_z = z
            s = next_point.detach()
            current = next_result
        row["seconds"] = time.perf_counter() - began
        trace.append(row)
        observer = getattr(obj, "solver_observer", None)
        if observer:
            observer(row)
        if good or "termination" in row:
            break
    if converged:
        if not hasattr(obj, "_projected_warm_cache"):
            obj._projected_warm_cache = {}
        obj._projected_warm_cache[stage] = dict(
            coefficients=z.detach().clone(),
            anchor=anchor.detach().clone(),
            s=s.detach().clone(),
            a=current["a"].detach().clone(),
            projection=projection,
            projector=projector,
            rho=rho,
        )
    return ImageSolution(
        z,
        row["primal"],
        row["dual"],
        row["stationarity"],
        row["negativity"],
        row["energy"],
        len(trace),
        converged,
        trace,
        multiplier,
    )
