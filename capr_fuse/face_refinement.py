"""Numerical initialization and local face certificates for the projected solver.

Equality Newton iterates are proposals. Every accepted image still passes the
original full-polyhedron Douglas–Rachford and independent projection checks.
"""

import math
import time
from collections import deque
from dataclasses import dataclass, replace

import torch

from .constraint_geometry import SpectralConstraints
from .linear_solve import conjugate_gradient
from .precondition import native_data_preconditioner, native_tangent_preconditioner
from .projected_solver import solve_projected
from .projection import SpectralProjector


def _filter_operator_bounds(obj):
    kernels = torch.einsum(
        "jluv,lk->jkuv", obj.potential.kernels().detach(), obj.spectral.basis
    )
    return kernels.norm(dim=1).sum(dim=(1, 2)) * (obj.potential.pad + 1)


def _curvature_upper(obj, q, cond):
    """Global bound on the Hessian norm for the frozen native L2 model."""
    from .native_physics import CoarseMSIReadout, FineMSIReadout, HSIReadout

    e = obj.spectral.basis
    pot = obj.potential
    # Replicate-pad operator norm <= pad+1 in two dimensions. Each
    # convolution offset then contributes its spectral row 2-norm.
    sizes = _filter_operator_bounds(obj)
    upper = pot.anchor_strength + float(
        (cond.weight.detach().amax(dim=(1, 2)) * sizes.square() / pot.tau).sum()
    )
    for item in obj.observations.items:
        sensor = item.sensor
        if isinstance(sensor, HSIReadout):
            wy, wx = sensor._weights(q.detach())
            spectral = float(torch.linalg.matrix_norm(e, 2)) / float(item.noise_sd.min())
        elif isinstance(sensor, (FineMSIReadout, CoarseMSIReadout)):
            response = torch.as_tensor(
                sensor.gain[:, None] * sensor.response, device=e.device, dtype=e.dtype
            )
            spectral = float(
                torch.linalg.matrix_norm((response @ e) / item.noise_sd.reshape(-1, 1), 2)
            )
            if isinstance(sensor, FineMSIReadout):
                upper += spectral**2
                continue
            wy = torch.as_tensor(sensor.wy, device=e.device, dtype=e.dtype)
            wx = torch.as_tensor(sensor.wx, device=e.device, dtype=e.dtype)
        else:
            raise ValueError("no verified native curvature bound for this sensor")
        upper += (
            spectral
            * float(torch.linalg.matrix_norm(wy, 2))
            * float(torch.linalg.matrix_norm(wx, 2))
        ) ** 2
    return upper


def _adjoint_multiplier_bound(
    normal,
    residual,
    distance,
    tangent,
    hessian,
    precondition,
    curvature,
    hessian_lipschitz,
    config,
):
    """Bound one multiplier's error by the residual in its own adjoint direction.

    For h from the trial to the equality minimizer and the segment-averaged
    Hessian G, P G h = -r. Subtract any tangent z from the multiplier's
    normal vector w. The remaining terms are bounded with the measured
    P H(a)(w-z) and ||G-H(a)|| <= Lip(H) ||h|| / 2.
    """
    cg = conjugate_gradient(
        lambda v: tangent(hessian(tangent(v))),
        tangent(hessian(normal)),
        config.cg_rtol,
        config.cg_maxiter,
        precondition=precondition,
    )
    if not cg.converged:
        return None
    z = tangent(cg.solution)
    difference = normal - z
    remaining = float(tangent(hessian(difference)).norm())
    correction = abs(float(torch.sum(z * residual)))
    truncation = 0.5 * hessian_lipschitz * float(difference.norm()) * distance**2
    eps = torch.finfo(normal.dtype).eps
    rounding = float((z - tangent(z)).norm()) * curvature * distance + 256 * eps * (
        float(z.norm()) + float(normal.norm())
    ) * (curvature * distance + float(residual.norm()))
    bound = correction + remaining * distance + truncation + rounding
    if not math.isfinite(bound):
        return None
    return dict(
        bound=bound,
        adjoint_relative_residual=cg.relative_residual,
        iterations=cg.iterations,
        correction=correction,
        linear_remainder=remaining * distance,
        nonlinear_remainder=truncation,
        rounding=rounding,
    )


def certify_face(obj, q, cond, anchor, solution, config, stage="update"):
    """A posteriori strict-complementarity/LICQ check in original units.

    For an equality-feasible iterate let r=P grad F and M=P(J'J+mu I)P
    on the tangent. Since H >= M, the energy-norm error to the unique
    equality minimizer is <= ||r||_(M^-1). For any trial z its latter
    norm is <= ||z||_M + ||r-Mz||/sqrt(mu). Cauchy–Schwarz then bounds
    errors of every inactive slack and every full-rank active multiplier.
    All inequalities must pass before PACM can use the proposed face.
    """
    a = solution.coefficients.detach()
    e = obj.spectral.basis
    native_dual = solution.multiplier.detach()
    x = obj.spectral.decode(a)
    active = (x.abs() <= 1e-10) & (native_dual < 0)
    geom = SpectralConstraints(obj.spectral, active, rtol=config.svd_rtol)
    av = geom.affine(a).detach().requires_grad_(True)
    mu = obj.potential.anchor_strength
    with torch.enable_grad():
        data = obj.data_energy(av, q.detach(), stage)
        gd = torch.autograd.grad(data, av, create_graph=True)[0]
        gp = torch.autograd.grad(
            obj.potential(av, obj.spectral, cond.detached(), anchor.detach()), av
        )[0]
        r = geom.project(gd.detach() + gp.detach())
        base = (
            native_tangent_preconditioner(obj, q.detach(), geom, stage)
            if geom.blocks
            else native_data_preconditioner(obj, q.detach(), mu, stage)
        )
        error = float(r.norm()) / math.sqrt(mu)
        if base is not None:
            z = geom.project(base(r))
            mz = geom.project(
                torch.autograd.grad(gd, av, z, retain_graph=True)[0].detach() + mu * z
            )
            error = min(
                error,
                math.sqrt(max(0.0, float((z * mz).sum())))
                + float((r - mz).norm()) / math.sqrt(mu),
            )
    upper = _curvature_upper(obj, q, cond)
    unit = torch.finfo(a.dtype).eps
    # Explicit floating-point floor; this numerical certificate is not an
    # interval-arithmetic proof for rounded input data.
    error += 32 * unit * max(1.0, float(a.norm())) * math.sqrt(mu)
    dx = error / math.sqrt(mu)
    slack = obj.spectral.decode(av.detach())
    slack_margin = slack - e.norm(dim=1)[:, None, None] * dx
    min_slack = float(slack_margin[~active].min()) if bool((~active).any()) else None
    dual = geom.multipliers(gd.detach() + gp.detach())
    lower = []
    relative_rank = []
    local_bounds = {}
    adjoint_checks = []
    for pixels, mask, c, pinv, _, _ in geom.blocks:
        sing = torch.linalg.svdvals(c)
        ratio = float(sing[-1] / sing[0])
        if len(sing) != len(c) or ratio <= config.svd_rtol:
            raise ValueError("weak face lacks LICQ")
        relative_rank.append(ratio)
        magnitude = -dual[mask].flatten(1)[:, pixels]
        bounds = (
            (pinv.norm(dim=0)[:, None] * math.sqrt(upper) * error).expand_as(magnitude).clone()
        )
        for slot, column in torch.nonzero(magnitude <= bounds).tolist():
            # Only unresolved rows need a directional norm. With w the
            # appropriate pseudoinverse column in this one pixel, the error
            # in its multiplier is <= sqrt(w.T G w) * eta. Use the exact
            # constant data curvature and the global diagonal upper bound
            # weight/tau on the original learned filter curvature.
            pixel = int(pixels[column])
            band = int(torch.where(mask)[0][slot])
            w = torch.zeros_like(a)
            w[:, pixel // a.shape[-1], pixel % a.shape[-1]] = pinv[:, slot]
            dw = torch.autograd.grad(gd, av, w, retain_graph=True)[0].detach()
            with torch.no_grad():
                filt = obj.potential.filter_response(torch.einsum("lk,khw->lhw", e, w))
                learned = float((cond.weight * filt.square()).sum()) / obj.potential.tau
            floor = 128 * unit * upper * float(w.square().sum())
            local = (
                max(0.0, float((w * dw).sum()) + mu * float(w.square().sum()) + learned) + floor
            )
            bound = min(float(bounds[slot, column]), math.sqrt(local) * error)
            if bound >= float(magnitude[slot, column]) and base is not None:
                # h is tangent and w normal, hence the ridge cross term is
                # zero. Bound the data cross term in the dual M norm and
                # the remaining filter term by PSD Cauchy-Schwarz.
                rhs = geom.project(dw)
                z = geom.project(base(rhs))
                mz = geom.project(
                    torch.autograd.grad(gd, av, z, retain_graph=True)[0].detach() + mu * z
                )
                dnorm = math.sqrt(max(0.0, float((z * mz).sum()))) + float(
                    (rhs - mz).norm()
                ) / math.sqrt(mu)
                bound = min(bound, (dnorm + math.sqrt(learned + floor)) * error)
            if bound >= float(magnitude[slot, column]) and float(magnitude[slot, column]) > 0:
                # Native L2 data has constant Hessian. For the learned
                # potential, |phi'''| <= 3/tau^2 and each filter is linear.
                # This bound applies on the entire certified coefficient ball.
                sizes = _filter_operator_bounds(obj)
                lipschitz = (
                    float((cond.weight.detach().amax(dim=(1, 2)) * sizes.pow(3)).sum())
                    * 3
                    / obj.potential.tau**2
                )
                with torch.enable_grad():
                    energy = obj.potential(av, obj.spectral, cond.detached(), anchor.detach())
                    grad = gd + torch.autograd.grad(energy, av, create_graph=True)[0]

                def hessian(v):
                    return torch.autograd.grad(grad, av, v, retain_graph=True)[0].detach()

                precondition = (
                    (lambda v: geom.project(base(geom.project(v))))
                    if base is not None
                    else None
                )
                audit = _adjoint_multiplier_bound(
                    w, r, dx, geom.project, hessian, precondition, upper, lipschitz, config
                )
                if audit is not None:
                    # The adjoint estimates error to the equality minimizer.
                    # Also reserve roundoff for evaluating w·(g_data+g_prior)
                    # at the trial itself, including cancellation of terms.
                    y, xcol = divmod(pixel, a.shape[-1])
                    local_scale = max(
                        1.0,
                        float(gd[:, y, xcol].detach().norm() + gp[:, y, xcol].detach().norm()),
                    )
                    evaluation_floor = 64 * unit * float(pinv[:, slot].norm()) * local_scale
                    audit["multiplier_evaluation_floor"] = evaluation_floor
                    audit["bound"] += evaluation_floor
                    adjoint_checks.append(
                        dict(
                            band=band,
                            pixel=pixel,
                            multiplier=float(magnitude[slot, column]),
                            previous_bound=bound,
                            **audit,
                        )
                    )
                    bound = min(bound, audit["bound"])
            bounds[slot, column] = bound
            local_bounds[(band, pixel)] = bound
        lower.append(float((magnitude - bounds).min()))
    info = dict(
        active=int(active.sum()),
        min_inactive_margin=min_slack,
        min_dual_margin=min(lower, default=None),
        min_singular_ratio=min(relative_rank, default=None),
        equality_residual=float(r.norm()),
        energy_error_bound=error,
        coefficient_error_bound=dx,
        hessian_norm_upper=upper,
        max_affine_correction=float((a - av.detach()).norm()),
        min_multiplier=float((-dual[active]).min()) if bool(active.any()) else None,
        directionally_bounded_rows=len(local_bounds),
    )
    finite = all(math.isfinite(v) for v in info.values() if v is not None)
    info["adjoint_multiplier_checks"] = adjoint_checks
    if (
        not finite
        or (min_slack is not None and min_slack <= 0)
        or any(v <= 0 for v in lower)
        or info["max_affine_correction"] > 1e-10
        or float(slack[active].abs().max() if bool(active.any()) else 0) > 1e-12
    ):
        raise ValueError(f"weak face lacks resolved sign/slack margins: {info}")
    weak = (x <= config.active_tol) & (native_dual >= -config.active_dual_tol)
    details = []
    for band, y, col in torch.nonzero(weak).tolist():
        rows = torch.where(active[:, y, col])[0]
        c = e[rows]
        entry = dict(
            band=band,
            y=y,
            x=col,
            slack=float(slack[band, y, col]),
            active_rows=rows.tolist(),
            rank=len(rows),
            multiplier=float(-dual[band, y, col]),
        )
        if bool(active[band, y, col]):
            slot = int(torch.where(rows == band)[0].item())
            bound = local_bounds.get(
                (band, y * a.shape[-1] + col),
                float(torch.linalg.pinv(c, rtol=config.svd_rtol)[:, slot].norm())
                * math.sqrt(upper)
                * error,
            )
            entry.update(
                multiplier_error_bound=bound, positive_margin=entry["multiplier"] - bound
            )
        else:
            entry["positive_slack_margin"] = float(slack_margin[band, y, col])
        details.append(entry)
    info["weak_rows"] = details
    return geom, info


def refine(
    obj,
    q,
    cond,
    anchor,
    a,
    active,
    stage,
    *,
    max_steps=36,
    deadline=math.inf,
    feasible_start=False,
):
    """Newton solve on a proposed face; exchange violated rows at stationary faces."""
    cond = cond.detached()
    q = q.detach()
    geometry = None
    trace = []
    recent = deque(maxlen=6)
    best = None
    feasible_path = feasible_start
    batch_release = feasible_start
    proposal_limit = max_steps * 2
    for iteration in range(proposal_limit + 1):
        if time.perf_counter() >= deadline:
            break
        if iteration >= max_steps and not feasible_path:
            break
        if geometry is None:
            repeated = (not feasible_path or batch_release) and any(
                torch.equal(active, old) for old in recent
            )
            if repeated:
                batch_release = False
            if repeated and not feasible_path and best is not None:
                # A simultaneous row exchange can cycle at nearly parallel
                # spectral faces. Restart at the best feasible iterate and
                # follow feasible blocking steps, releasing a single wrong
                # multiplier at an equality minimizer.
                _, a, active = best
                feasible_path = True
            recent.append(active.clone())
            pre = None  # release obsolete factors before allocating a new face
            geometry = SpectralConstraints(obj.spectral, active)
            a = geometry.affine(a).detach()
            needs_factor = True
        av = a.detach().requires_grad_(True)
        with torch.enable_grad():
            energy = obj.energy(av, q, cond, anchor, stage)
            gradient = torch.autograd.grad(energy, av, create_graph=True)[0]
        tangent = geometry.project
        residual = tangent(gradient.detach())
        dual = geometry.multipliers(gradient.detach())
        x = obj.spectral.decode(a)
        row = dict(
            iteration=iteration,
            energy=float(energy.detach()),
            residual=float(residual.norm()),
            negative=max(0.0, -float(x.min())),
            wrong_sign=max(0.0, float(dual.max())),
            active=int(active.sum()),
            feasible_path=feasible_path,
        )
        if iteration == proposal_limit:
            row["terminal_check"] = True
        if row["negative"] <= 2e-12 and (best is None or row["energy"] < best[0]):
            best = (row["energy"], a.detach(), active.clone())
        trace.append(row)
        observer = getattr(obj, "face_observer", None)
        if observer is not None:
            observer(dict(stage=stage, **row))
        scale = max(1.0, float(a.norm()))
        wrong_face = max(row["negative"], row["wrong_sign"]) > 2e-12
        # On a visibly infeasible equality face, roundoff-limited Newton
        # corrections cannot remove a violated inequality. Exchange rows
        # before insisting on final-image accuracy on that discarded face.
        ready = row["residual"] <= max(5e-11, 2e-12 * scale)
        if iteration == proposal_limit:
            # The last allowed proposal may itself reach the root. Measure its
            # KKT system once, without exchanging any row or taking a new step.
            if feasible_path and ready and not wrong_face:
                return a, dual, active, trace
            break
        if wrong_face:
            ready |= row["residual"] <= 1e-8 * scale
        elif len(trace) >= 3 and all(
            v["active"] == row["active"] and v["residual"] <= 1e-11 * scale for v in trace[-3:]
        ):
            ready = True
        if ready:
            violation = x.masked_fill(active, math.inf)
            slack, blocking = violation.min(dim=0, keepdim=True)
            tension, release = dual.max(dim=0, keepdim=True)
            add = slack < -2e-12
            drop = tension > 2e-12
            if not bool((add | drop).any()):
                return a, dual, active, trace
            active = active.clone()
            if feasible_path and bool(drop.any()):
                # At an equality minimizer, releasing constraints preserves
                # the feasible point. Release at most one inadmissible row per
                # pixel. The ensuing Newton step still sees the full coupled
                # Hessian and every blocking inequality. A repeated basis
                # resumes the original single-row anti-cycling rule.
                resolved = drop & (tension > max(2e-12, row["residual"]))
                count = int(resolved.sum()) if batch_release else 0
                if count > 1:
                    active.scatter_(0, release, active.gather(0, release) & ~resolved)
                    row["released_pixels"] = count
                    if observer is not None:
                        observer(dict(stage=stage, **row))
                else:
                    active[torch.unravel_index(dual.argmax(), dual.shape)] = False
                geometry = None
                continue
            affected = (add | drop)[0]
            if row["negative"] > 1e-6 and bool(affected.any()):
                # The projection identifies a feasible basis even at a
                # vertex with K binding rows. Inserting an arbitrary K+1st
                # row can create an inconsistent affine face. Use every
                # spectral inequality in the affected pixel's small QP.
                center = (a + torch.einsum("lk,lhw->khw", obj.spectral.basis, dual)).permute(
                    1, 2, 0
                )[affected]
                proposal = SpectralProjector(obj.spectral.basis, obj.spectral.mean).project(
                    center
                )
                if not proposal.converged:
                    raise RuntimeError("working-face projection not certified")
                fresh = (proposal.dual > 0).T
                if not torch.equal(active[:, affected], fresh):
                    active[:, affected] = fresh
                    geometry = None
                    continue
            # One exchange per pixel prevents inserting inconsistent parallel
            # planes. Prefer releasing an inadmissible normal before adding.
            active.scatter_(0, release, active.gather(0, release) & ~drop)
            active.scatter_(0, blocking, active.gather(0, blocking) | (add & ~drop))
            geometry = None
            continue

        def hessian(v):
            p = tangent(v)
            h = torch.autograd.grad(gradient, av, p, retain_graph=True)[0].detach()
            return tangent(h) + (v - p)

        # A stationary face can be accepted or exchanged using its gradient
        # alone. Allocate the Woodbury factor only if Newton actually runs.
        if needs_factor:
            cached = getattr(obj, "_native_tangent_cache", None)
            nearby = (
                bool(geometry.blocks)
                and cached is not None
                and cached[0][1] == stage
                and cached[0][2] == obj.potential.anchor_strength
                and max(abs(u - v) for u, v in zip(q.tolist(), cached[0][0])) <= 1e-3
                and torch.equal(cached[1], active)
            )
            if nearby:
                pre = cached[2]
            else:
                del cached
                pre = (
                    native_tangent_preconditioner(obj, q, geometry, stage)
                    if geometry.blocks
                    else native_data_preconditioner(
                        obj, q, obj.potential.anchor_strength, stage
                    )
                )
            needs_factor = False
        cg = conjugate_gradient(hessian, -residual, 1e-10, 500, pre)
        if not cg.converged and nearby:
            row["nearby_preconditioner_failure"] = cg.relative_residual
            pre = native_tangent_preconditioner(obj, q, geometry, stage)
            nearby = False
            cg = conjugate_gradient(hessian, -residual, 1e-10, 500, pre)
        row.update(cg_iterations=cg.iterations, cg_residual=cg.relative_residual)
        if not cg.converged:
            raise RuntimeError(f"face Newton CG {cg.reason}: {cg.relative_residual}")
        d = tangent(cg.solution)
        decrease = float((gradient.detach() * d).sum())
        if decrease >= 0:
            break
        alpha = 1.0
        blockers = None
        if feasible_path:
            slope = torch.einsum("lk,khw->lhw", obj.spectral.basis, d)
            inward = (~active) & (slope < -1e-13)
            ratios = torch.where(inward, x.clamp_min(0) / (-slope), math.inf)
            boundary = float(ratios.min())
            if boundary < 1:
                alpha = boundary
                blockers = ratios <= boundary + 1e-14
        initial_alpha = alpha
        for _ in range(20):
            candidate = a + alpha * d
            if -decrease < 1e-12 * max(1.0, abs(row["energy"])):
                break
            with torch.no_grad():
                if (
                    float(obj.energy(candidate, q, cond, anchor, stage))
                    <= row["energy"] + 1e-4 * alpha * decrease
                ):
                    break
            alpha *= 0.5
        else:
            break
        a = candidate.detach()
        if blockers is not None and alpha == initial_alpha:
            active = active | blockers
            geometry = None
    raise RuntimeError(f"bounded face initialization unresolved: {trace[-3:]}")


@dataclass
class _ProjectionStart:
    coefficients: torch.Tensor
    working_set: torch.Tensor


def seed_projected(obj, anchor, a, dual, stage, rho):
    """Load a primal/dual initial guess, without reusing an optimality decision."""
    projector = SpectralProjector(obj.spectral.basis, obj.spectral.mean)
    s = a - torch.einsum("lk,lhw->khw", obj.spectral.basis, dual) / rho
    center = (2 * a - s).flatten(1).T.contiguous()
    values = (-dual).flatten(1).T
    k = a.shape[0]
    warm = None
    if (
        bool(((values > 0).sum(1) <= k).all())
        and float(obj.spectral.decode(a).min()) >= -projector.tol
    ):
        top, indices = torch.topk(values, k, dim=1)
        warm = _ProjectionStart(a.flatten(1).T.contiguous(), indices.masked_fill(top <= 0, -1))
    projection = projector.project(center, warm=warm)
    if not projection.converged:
        raise RuntimeError("uncertified initial spectral projection")
    cache = getattr(obj, "_projected_warm_cache", {})
    cache[stage] = dict(
        coefficients=a.detach(),
        anchor=anchor.detach().clone(),
        s=s.detach(),
        initial_multiplier=dual.detach(),
        a=a.detach(),
        projection=projection,
        projector=projector,
        rho=rho,
    )
    obj._projected_warm_cache = cache


def _verify_face_fixed_point(obj, q, cond, anchor, a, dual, stage, rho, cfg, *, screen=False):
    """Check an equality-face root at its own coordinates with a true DRS map.

    A projection perturbation of order 1e-12 can become an O(1e-8) gradient
    change under the native image Hessian. Verify the proposed point itself,
    both prox operators, the full KKT system, and the independent natural map.
    """
    from .solver import ImageSolution, _solve_a_newton_cg

    start = time.perf_counter()
    cache = obj._projected_warm_cache[stage]
    projector = cache["projector"]
    center = cache["s"]
    e = obj.spectral.basis
    cond = cond.detached()
    q = q.detach()
    av = a.detach().requires_grad_(True)
    f = obj.energy(av, q, cond, anchor, stage)
    g = torch.autograd.grad(f, av)[0].detach()

    def apply(multiplier):
        return torch.einsum("lk,lhw->khw", e, multiplier)

    na = max(1.0, float(a.norm()))
    k = float((g + apply(dual)).norm()) / na
    tol = min(cfg.kkt_tol, cfg.dual_tol)
    if screen and not k <= tol:
        return None
    x = obj.spectral.decode(a)
    smooth = _solve_a_newton_cg(
        obj,
        q,
        cond,
        anchor,
        a,
        obj.spectral.decode(center),
        torch.zeros_like(x),
        rho,
        stage,
        cfg,
    )
    prox = projector.project(
        (2 * smooth - center).flatten(1).T.contiguous(), warm=cache["projection"]
    )
    natural = projector.project((a - g).flatten(1).T.contiguous(), warm=cache["projection"])
    if not prox.converged or not natural.converged:
        return None
    z = prox.coefficients.T.reshape_as(a)
    nx = max(1.0, float(x.norm()))
    lam_map = -rho * prox.dual.T.reshape_as(x)
    independent = -natural.dual.T.reshape_as(x)
    sm = smooth.detach().requires_grad_(True)
    gf = torch.autograd.grad(obj.energy(sm, q, cond, anchor, stage), sm)[0]
    km = float((g + apply(lam_map)).norm()) / na
    ki = float((g + apply(independent)).norm()) / na
    nat = float((a - natural.coefficients.T.reshape_as(a)).norm()) / na
    lin = float((gf + rho * (smooth - center)).norm()) / na
    primal = float((z - smooth).norm()) / nx
    dres = rho * float((z - a).norm()) / na
    neg = max(0.0, -float(x.min()))
    sign = max(0.0, float(dual.max()))
    comp = float((dual * x).norm()) / nx
    if not (
        max(k, km, ki, nat, lin) <= tol
        and primal <= cfg.primal_tol
        and dres <= cfg.dual_tol
        and neg <= cfg.feasibility_tol
        and max(sign, comp) <= cfg.kkt_tol
    ):
        return None
    row = dict(
        iteration=1,
        phase="verified_face_drs_map",
        energy=float(f.detach()),
        rho=rho,
        stationarity=k,
        primal=primal,
        dual=dres,
        negativity=neg,
        dual_sign=sign,
        complementarity=comp,
        independent_stationarity=ki,
        natural_residual=nat,
        map_stationarity=km,
        smooth_prox_kkt=lin,
        objective_gap_upper=float((g + apply(independent)).square().sum())
        / (2 * obj.potential.anchor_strength)
        + abs(float((independent * x).sum())),
        newton_cg=obj._newton_cg_certificates,
        seconds=time.perf_counter() - start,
    )
    return ImageSolution(
        a.detach(), primal, dres, k, neg, float(f.detach()), 1, True, [row], dual.detach()
    )


def solve_refined(obj, q, cond, anchor, starting, stage, cfg):
    """Opt-in face initializer for the unchanged, certifying projected backend."""
    began = time.perf_counter()
    obj.compact_schur_factors = True
    deadline = began + cfg.time_limit_s if cfg.time_limit_s else math.inf
    trace = []
    remaining_maps = cfg.projected_steps

    def original(limit):
        seconds = deadline - time.perf_counter()
        if seconds <= 0:
            raise RuntimeError(f"projected initialization time budget reached: {trace[-1:]}")
        return solve_projected(
            obj,
            q,
            cond,
            anchor,
            starting,
            stage,
            replace(
                cfg, projected_steps=limit, time_limit_s=seconds if cfg.time_limit_s else None
            ),
        )

    cache = getattr(obj, "_projected_warm_cache", {}).get(stage)
    can_restore = (
        cache is not None and cfg.reuse_solver_state and torch.equal(cache["anchor"], anchor)
    )
    if cfg.interior_face_start:
        from .interior_start import working_face

        a = (
            cache["coefficients"]
            if can_restore
            else anchor
            if starting is None
            else starting.detach()
        )
        rho = cache["rho"] if can_restore else 1.0

        def certify_initial(guess, mask, max_steps, *, feasible_start=False):
            b, lam, _, steps = refine(
                obj,
                q,
                cond,
                anchor,
                guess,
                mask,
                stage,
                max_steps=max_steps,
                deadline=deadline,
                feasible_start=feasible_start,
            )
            seed_projected(obj, anchor, b, lam, stage, rho)
            return b, lam, steps

        observer = getattr(obj, "face_observer", None)
        try:
            # Nearby accepted images are usually on the same working face.
            # A short inexpensive test avoids an interior solve in that case.
            if can_restore:
                dual = -rho * cache["projection"].dual.T.reshape(
                    obj.spectral.bands, *a.shape[1:]
                )
                if cfg.verify_warm_start_first:
                    # A cached primal/dual pair is only a proposal. Re-evaluate
                    # the complete certificate with the current objective.
                    try:
                        verified = _verify_face_fixed_point(
                            obj,
                            q,
                            cond,
                            anchor,
                            a,
                            cache.get("initial_multiplier", dual),
                            stage,
                            rho,
                            cfg,
                            screen=True,
                        )
                    except torch.OutOfMemoryError:
                        raise
                    except (RuntimeError, ValueError) as exc:
                        trace.append(dict(warm_certificate_diagnostic=str(exc)))
                        verified = None
                    if verified is not None:
                        verified.trace[-1]["warm_start_recertified"] = True
                        return verified
                try:
                    starting, fitted_dual, steps = certify_initial(
                        a, (obj.spectral.decode(a).abs() < 1e-8) & (dual < 0), 8
                    )
                    proposal = None
                except torch.OutOfMemoryError:
                    raise
                except (ValueError, RuntimeError) as exc:
                    trace.append(dict(warm_face_diagnostic=str(exc)))
                    proposal = a
            else:
                proposal = a
            if proposal is not None:
                warm = can_restore and cfg.warm_barrier_start
                b, active, interior_trace = working_face(
                    obj,
                    q,
                    cond,
                    anchor,
                    proposal,
                    stage,
                    deadline=deadline,
                    observer=observer,
                    warm_multiplier=cache.get("initial_multiplier", dual) if warm else None,
                    warm_rho=rho if warm else None,
                )
                trace.extend(interior_trace)
                # The full-polyhedron projection gives a feasible primal point
                # even when a few weak normals are missing. Respect its first
                # blocking inequalities during Newton refinement.
                starting, fitted_dual, steps = certify_initial(
                    b, active, 36, feasible_start=True
                )
            trace.extend(steps)
            verified = _verify_face_fixed_point(
                obj, q, cond, anchor, starting, fitted_dual, stage, rho, cfg
            )
            if verified is not None:
                verified.trace[-1]["initialization"] = trace
                return verified
            # Do not consume the entire DRS budget if the predictor selected
            # an incorrect face. A failed result only supplies a new guess.
            candidate = original(min(32, remaining_maps))
            remaining_maps -= candidate.iterations
            if candidate.converged or not remaining_maps or time.perf_counter() >= deadline:
                candidate.trace[-1]["initialization"] = trace
                return candidate
            trace.append(dict(interior_certificate_kkt=candidate.stationarity))
            starting = candidate.coefficients
            seed_projected(
                obj, anchor, starting, candidate.multiplier, stage, candidate.trace[-1]["rho"]
            )
            cache = obj._projected_warm_cache[stage]
            can_restore = True
        except torch.OutOfMemoryError:
            raise
        except (ValueError, RuntimeError) as exc:
            trace.append(dict(interior_initialization_error=str(exc)))
            if observer is not None:
                observer(dict(stage=stage, **trace[-1]))
    # A cold face may still be far from the SSAC optimum at the first
    # checkpoint. On a failed predictor keep its original DRS progress and
    # allow one late face correction within the same map/time budget.
    for count in (0 if can_restore else 128, 2048):
        if count:
            seed = original(min(count, remaining_maps))
            remaining_maps -= seed.iterations
            trace.append(
                dict(
                    coarse_maps=seed.iterations, kkt=seed.stationarity, objective=seed.objective
                )
            )
            if seed.converged or not remaining_maps or time.perf_counter() >= deadline:
                seed.trace[-1]["initialization"] = trace
                return seed
            a, dual, rho = seed.coefficients, seed.multiplier, seed.trace[-1]["rho"]
            starting = a
            # A large split penalty can leave an almost unconstrained
            # image moving extremely slowly in the weak-curvature modes.
            # Use the measured primal/dual imbalance to try a lower
            # numerical penalty. Both the old and the new fixed points
            # satisfy exactly the same constrained SSAC KKT equations.
            if seed.dual > 10 * seed.primal and rho > obj.potential.anchor_strength:
                previous_rho = rho
                rho = math.sqrt(rho * obj.potential.anchor_strength)
                seed_projected(obj, anchor, a, dual, stage, rho)
                seed = original(min(128, remaining_maps))
                remaining_maps -= seed.iterations
                trace.append(
                    dict(
                        restart_maps=seed.iterations,
                        old_rho=previous_rho,
                        rho=rho,
                        kkt=seed.stationarity,
                        objective=seed.objective,
                    )
                )
                if seed.converged or not remaining_maps or time.perf_counter() >= deadline:
                    seed.trace[-1]["initialization"] = trace
                    return seed
                a, dual = seed.coefficients, seed.multiplier
                starting = a
            seed_projected(obj, anchor, a, dual, stage, rho)
        else:
            a = cache["coefficients"]
            rho = cache["rho"]
            dual = -rho * cache["projection"].dual.T.reshape(obj.spectral.bands, *a.shape[1:])
        try:
            active = (obj.spectral.decode(a).abs() < 1e-8) & (dual < 0)
            a, dual, _, history = refine(
                obj, q, cond, anchor, a, active, stage, deadline=deadline
            )
            seed_projected(obj, anchor, a, dual, stage, rho)
            starting = a
            trace.extend(history)
            # The fallback Newton solve has reached a different working
            # face. Check its root in its own coordinates, exactly as for
            # the interior proposal, before generating another DRS iterate.
            if time.perf_counter() < deadline:
                verified = _verify_face_fixed_point(
                    obj, q, cond, anchor, a, dual, stage, rho, cfg
                )
                if verified is not None:
                    verified.trace[-1]["initialization"] = trace
                    return verified
            break
        except torch.OutOfMemoryError:
            raise
        except (ValueError, RuntimeError) as exc:
            trace.append(dict(initialization_error=str(exc)))
            observer = getattr(obj, "face_observer", None)
            if observer is not None:
                observer(dict(stage=stage, **trace[-1]))
    result = original(remaining_maps)
    result.trace[-1]["initialization"] = trace
    return result
