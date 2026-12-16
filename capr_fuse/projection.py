"""Certified per-pixel QP projection onto the full PCA spectral polyhedron.

min_b 0.5 ||b-a||^2 subject to mean + E b >= 0.

The feasible primal active-set algorithm operates on small batched systems.
Every spectral inequality participates in every blocking-step calculation;
the working set is an algorithmic basis, never a reduced feasible region.
No reconstructed spectrum is clipped. Multipliers use the nonnegative QP
convention; image solvers return their negative in the shared KKT interface.
"""

from dataclasses import dataclass

import torch


@dataclass
class ProjectionResult:
    coefficients: torch.Tensor  # [N,K]
    dual: torch.Tensor  # [N,L], >=0: b-a-E^T dual=0
    working_set: torch.Tensor  # [N,K], -1 for unused slots
    iterations: int
    stationarity: float
    feasibility: float
    complementarity: float
    converged: bool
    fallback_systems: int = 0
    failed_pixels: torch.Tensor | None = None
    piqp_pixels: int = 0


class SpectralProjector:
    def __init__(self, basis, mean, tolerance=1e-10, maxiter=160, fallback_backend="piqp"):
        if basis.dtype != torch.float64 or mean.dtype != torch.float64:
            raise TypeError("certified spectral QP projection requires float64")
        if basis.ndim != 2 or mean.shape != (basis.shape[0],):
            raise ValueError("spectral dimensions")
        if float(mean.min()) <= 0:
            raise ValueError(
                "feasible active-set initialization requires strictly positive frozen mean"
            )
        self.e = basis.detach()
        self.mean = mean.detach()
        self.tol = tolerance
        self.maxiter = maxiter
        self.fallback_backend = fallback_backend
        self._piqp = None

    def _fallback(self, centers, indices, x, dual, working):
        """Mature dense QP fallback for certified exceptional pixels only.

        PIQP is BSD-2-Clause, Schwan et al., EPFL. No altered objective or
        omitted inequality. Its status AND our original-unit certificate
        are required. Factor/data allocations are reused across RHS changes.
        """
        import numpy as np
        import piqp
        from scipy.linalg import qr

        en = self.e.cpu().numpy()
        mn = self.mean.cpu().numpy()
        k = self.e.shape[1]
        if self._piqp is None:
            self._piqp = piqp.DenseSolver()
            self._piqp.settings.eps_abs = 1e-12
            self._piqp.settings.eps_rel = 1e-12
            # PIQP has separate gap tolerances. Its default 1e-8/1e-9 can
            # return SOLVED while the required original-QP complementarity
            # is still above 1e-10 (observed on real Groningen centers).
            self._piqp.settings.eps_duality_gap_abs = 1e-13
            self._piqp.settings.eps_duality_gap_rel = 1e-13
            self._piqp.settings.max_iter = 200
            self._piqp.setup(np.eye(k), np.zeros(k), G=-en, h_u=mn)
        values = centers[indices].cpu().numpy()
        for index, center in zip(indices.tolist(), values):
            self._piqp.update(c=-center)
            status = self._piqp.solve()
            if status != piqp.Status.PIQP_SOLVED:
                raise RuntimeError(f"PIQP projection failed: {status}")
            point = self._piqp.result.x.copy()
            multiplier = self._piqp.result.z_u.copy()
            x[index] = torch.as_tensor(point, device=x.device, dtype=x.dtype)
            dual[index] = torch.as_tensor(multiplier, device=x.device, dtype=x.dtype)
            # A numerically independent basis is a warm-start aid only. All
            # 86 inequalities remain in both solvers and final certificates.
            support = np.where((multiplier > 1e-8) & (np.abs(mn + en @ point) < 1e-8))[0]
            working[index] = -1
            if len(support):
                _, r, pivot = qr(en[support].T, pivoting=True, mode="economic")
                diag = np.abs(np.diag(r))
                rank = int(np.sum(diag > 1e-12 * max(diag.max(), 1e-30)))
                selected = support[pivot[:rank]]
                working[index, : len(selected)] = torch.as_tensor(selected, device=x.device)

    @torch.no_grad()
    def project(self, centers, warm: ProjectionResult | None = None):
        e = self.e
        mu = self.mean
        n, k = centers.shape
        bands = len(mu)
        if centers.dtype != e.dtype or centers.device != e.device or k != e.shape[1]:
            raise ValueError("projection input")
        if not bool(torch.isfinite(centers).all()):
            raise ValueError("nonfinite projection input")
        x = torch.zeros_like(centers) if warm is None else warm.coefficients.clone()
        ids = (
            torch.full((n, k), -1, device=e.device, dtype=torch.long)
            if warm is None
            else warm.working_set.clone()
        )
        if x.shape != centers.shape or ids.shape != (n, k):
            raise ValueError("warm projection dimensions")
        if float((x @ e.T + mu).min()) < -self.tol:
            raise ValueError("infeasible warm projection")
        scale = centers.norm(dim=1).clamp_min(1.0)
        done = (centers @ e.T + mu >= 0).all(1)
        x[done] = centers[done]
        ids[done] = -1
        dual = torch.zeros((n, bands), device=e.device, dtype=e.dtype)
        fallbacks = 0
        for iteration in range(1, self.maxiter + 1):
            live = torch.where(~done)[0]
            if len(live) == 0:
                break
            xx = x[live]
            zz = centers[live]
            ww = ids[live]
            used = ww >= 0
            c = e[ww.clamp_min(0)] * used[..., None]
            gram = c @ c.transpose(1, 2) + torch.diag_embed((~used).to(e.dtype))
            ch, info = torch.linalg.cholesky_ex(gram)
            g = xx - zz
            rhs = c @ g[..., None]
            multipliers = torch.zeros_like(ww, dtype=e.dtype)
            good = info == 0
            if bool(good.any()):
                multipliers[good] = torch.cholesky_solve(rhs[good], ch[good])[..., 0]
            p = -g + (c.transpose(1, 2) @ multipliers[..., None])[..., 0]
            # Certify tangent linear solves in original rows. Degenerate or
            # ill-conditioned bases use an SVD, not a softened constraint.
            tangent_error = (c @ p[..., None])[..., 0].abs().amax(1)
            near = p.norm(dim=1) <= 1e-6 * scale[live]
            bad = (
                (~good)
                | (tangent_error > 1e-11 * scale[live])
                | (near & used.any(1))
                | used.all(1)
            )
            if bool(bad.any()):
                left, singular, right = torch.linalg.svd(c[bad], full_matrices=False)
                rank = singular > 1e-13 * singular[:, :1]
                coordinates = (right @ g[bad, ..., None])[..., 0]
                inverse = torch.where(
                    rank, 1.0 / singular.clamp_min(torch.finfo(e.dtype).tiny), 0.0
                )
                multipliers[bad] = (left @ (coordinates * inverse)[..., None])[..., 0]
                # Orthogonal singular vectors avoid cancellation in C^T lambda
                # at nearly stationary high-condition-number active vertices.
                p[bad] = (
                    -g[bad] + (right.transpose(1, 2) @ (coordinates * rank)[..., None])[..., 0]
                )
                fallbacks += int(bad.sum())
            small = p.norm(dim=1) <= 1e-11 * scale[live]
            least, slot = torch.where(used, multipliers, torch.inf).min(1)
            release = small & (least < -self.tol * scale[live])
            observer = getattr(self, "observer", None)
            if observer:
                observer(
                    dict(
                        iteration=iteration,
                        pixels=live.clone(),
                        x=xx.clone(),
                        working=ww.clone(),
                        direction=p.clone(),
                        multipliers=multipliers.clone(),
                        small=small.clone(),
                        release=release.clone(),
                    )
                )
            if bool(release.any()):
                ids[live[release], slot[release]] = -1
            optimal = small & ~release
            if bool(optimal.any()):
                chosen = live[optimal]
                done[chosen] = True
                d = torch.zeros((len(chosen), bands), device=e.device, dtype=e.dtype)
                d.scatter_add_(
                    1,
                    ww[optimal].clamp_min(0),
                    multipliers[optimal].clamp_min(0) * used[optimal],
                )
                dual[chosen] = d
            move = ~small
            if bool(move.any()):
                chosen = live[move]
                pp = p[move]
                slack = xx[move] @ e.T + mu
                slope = pp @ e.T
                toward = slope < -1e-13 * scale[chosen, None]
                working = torch.zeros_like(toward)
                working.scatter_add_(1, ww[move].clamp_min(0), used[move])
                toward = toward & ~working
                ratios = torch.where(toward, slack.clamp_min(0) / (-slope), torch.inf)
                alpha, blocking = ratios.min(1)
                hit = alpha < 1.0
                alpha = alpha.clamp(0, 1)
                x[chosen] = xx[move] + alpha[:, None] * pp
                if bool(hit.any()):
                    selected = chosen[hit]
                    free = ids[selected] < 0
                    if not bool(free.any(1).all()):
                        raise RuntimeError(
                            "projection active basis filled without tangent convergence"
                        )
                    slots = free.to(torch.long).argmax(1)
                    ids[selected, slots] = blocking[hit]
        else:
            iteration = self.maxiter
        slack = x @ e.T + mu
        residual = x - centers - dual @ e
        bad = (
            (~done)
            | (residual.norm(dim=1) / scale > self.tol)
            | (slack.amin(1) < -self.tol)
            | ((dual * slack).abs().amax(1) / scale > self.tol)
            | (dual.amin(1) < -self.tol)
        )
        fallback_count = 0
        if bool(bad.any()) and self.fallback_backend == "piqp":
            indices = torch.where(bad)[0]
            fallback_count = len(indices)
            self._fallback(centers, indices, x, dual, ids)
            done[indices] = True
            slack = x @ e.T + mu
            residual = x - centers - dual @ e
        stationarity = float((residual.norm(dim=1) / scale).max())
        feasibility = max(0.0, -float(slack.min()))
        complementarity = float(((dual * slack).abs().amax(1) / scale).max())
        valid = (
            bool(done.all())
            and stationarity <= self.tol
            and feasibility <= self.tol
            and complementarity <= self.tol
            and float(dual.min()) >= -self.tol
        )
        bad = (
            (~done)
            | (residual.norm(dim=1) / scale > self.tol)
            | (slack.amin(1) < -self.tol)
            | ((dual * slack).abs().amax(1) / scale > self.tol)
            | (dual.amin(1) < -self.tol)
        )
        return ProjectionResult(
            x,
            dual,
            ids,
            iteration,
            stationarity,
            feasibility,
            complementarity,
            valid,
            fallbacks,
            torch.where(bad)[0],
            fallback_count,
        )
