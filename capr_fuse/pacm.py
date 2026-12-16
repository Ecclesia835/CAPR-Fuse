"""PACM pilot, bounded model discrepancy and signed response recovery.

Coefficients are [20,H,W]. The small convex programs use FP64 NumPy
arrays with the spectral axis last and dictionary index first.
"""

from functools import lru_cache

import numpy as np
import torch


def cpu(t):
    return t.detach().cpu().numpy()


def physical_q(c, d, i, j):
    return c.q_anchor + c.q_anchor.new_tensor(np.r_[d[i, :2], d[j, 2]]) / c.pixel_size_m


def spatial_forward(y, x, z):
    if y is None:
        return z
    return np.moveaxis((y @ np.moveaxis(z, -1, 0)) @ x.T, 0, -1)


def spatial_adjoint(y, x, z):
    if y is None:
        return z
    return np.moveaxis((y.T @ np.moveaxis(z, -1, 0)) @ x, 0, -1)


def project_simplex(a):
    sort = np.sort(a, axis=0)[::-1]
    ex = sort - (np.cumsum(sort, axis=0) - 1) / np.arange(1, len(a) + 1)[:, None, None]
    m = (ex > 0).sum(0)
    off = (np.take_along_axis(np.cumsum(sort, axis=0), m[None] - 1, axis=0)[0] - 1) / m
    return np.maximum(a - off[None], 0.0)


class NativeQuadratic:
    """Whitened native residuals and a diagonal majorizer on a dictionary."""

    def __init__(self, c, bank, q, role):
        self.c = c
        self.q = q
        self.bank = bank
        self.role = role
        self.n = len(bank)
        self.b = np.zeros(bank.shape[:1] + bank.shape[2:])
        self.b[0] = 1.0
        self.terms = []
        self.major = np.full(self.b.shape[1:], float(self.n))
        self.all = []
        E = cpu(c.spectral.basis)
        coefficients = np.moveaxis(cpu(bank), 1, -1)
        delta = coefficients - coefficients[:1]
        for o in c.observations.items:
            mask = cpu(o.mask(role)[0])
            assert torch.equal(o.mask(role), o.mask(role)[:1].expand_as(o.mask(role)))
            valid = np.asarray(
                o.sensor.source_valid if o.name != "MSI10" else o.sensor.output_valid
            )
            assert not np.any(mask & ~np.asarray(o.sensor.output_valid))
            if o.name == "HSI":
                wy, wx = [cpu(v) for v in o.sensor._weights(q)]
                sd = float(o.noise_sd)
                D = delta / sd
                pred = cpu(o.sensor.forward(c.spectral.decode(bank[0]), q).permute(1, 2, 0))
                r = ((pred - cpu(o.measured.permute(1, 2, 0))) @ E) / sd
                assert np.linalg.norm(E.T @ E - np.eye(E.shape[1]), 2) < 1e-10
            else:
                if o.name == "MSI10":
                    wy = wx = None
                else:
                    wy = o.sensor.wy
                    wx = o.sensor.wx
                sd = cpu(o.noise_sd).ravel()
                M = (o.sensor.gain[:, None] * o.sensor.response) @ E
                D = delta @ M.T / sd
                pred = cpu(o.sensor.forward(c.spectral.decode(bank[0]), q).permute(1, 2, 0))
                r = (pred - cpu(o.measured.permute(1, 2, 0))) / sd
            D = np.ascontiguousarray(D * valid[None, :, :, None])
            r = np.where(mask[..., None], r, 0.0)
            # Absolute row-sum majorization of each native squared row, with identical
            # spatial step across vertices so the exact Euclidean simplex prox applies.
            rowsum = spatial_forward(wy, wx, np.abs(D).sum(axis=0)) * mask[..., None]
            colsum = np.einsum("khwc,hwc->khw", np.abs(D), spatial_adjoint(wy, wx, rowsum))
            self.major += colsum.max(0)
            self.terms.append((wy, wx, mask, D, r))
            self.all.append(o)

    def value_gradient(self, want, need_grad=True):
        diff = want - self.b
        val = self.n * 0.5 * np.sum(diff * diff)
        g = self.n * diff if need_grad else None
        # Parameter-independent residual constants are removed for stable differences.
        for wy, wx, mask, D, r in self.terms:
            z = spatial_forward(wy, wx, np.einsum("khw,khwc->hwc", want, D)) * mask[..., None]
            val += 0.5 * np.sum(z * z) + np.sum(z * r)
            if need_grad:
                g += np.einsum("khwc,hwc->khw", D, spatial_adjoint(wy, wx, z + r))
        return float(val), g

    def direct(self, w):
        weights = torch.from_numpy(np.ascontiguousarray(w))
        x = self.c.spectral.decode((self.bank * weights[:, None]).sum(0))
        val = 0.5 * self.n * np.sum((w - self.b) ** 2)
        for o in self.all:
            rr = (o.sensor.forward(x, self.q) - o.measured) / o.noise_sd
            val += float(0.5 * rr[o.mask(self.role)].square().sum())
        return val


class AnchoredHull(NativeQuadratic):
    """Leave the selected vertex unpenalized on the simplex."""

    def excess(self, w):
        # Parent implementation uses (K+1)||w-e0||²/2 on K+1 barycentric variables.
        # Remove its first-coordinate penalty and one unit on K nonbase coordinates.
        return 0.5 * (self.n * ((w[:1] - 1) ** 2).sum() + (w[1:] ** 2).sum())

    def value_gradient(self, w, need_grad=True):
        val, g = super().value_gradient(w, need_grad)
        if need_grad:
            g[:1] -= self.n * (w[:1] - 1)
            g[1:] -= w[1:]
        return val - self.excess(w), g

    def direct(self, w):
        return super().direct(w) - self.excess(w)


class DiscrepancyHull:
    """Nearest point in the low-rank hull of admissible HSI model errors."""

    def __init__(self, C):
        self.C = C
        self.maps = {}
        self.last = np.zeros(C.shape[1])
        self.last[0] = 1.0

    def nearest(self, r):
        C = self.C
        w = self.last.copy()
        scale = max(1.0, float(np.max(np.abs(C.T @ r))), float(np.sum(C * C, axis=0).max()))
        for it in range(1, 100):
            idx = np.flatnonzero(w > 0)
            key = tuple(idx)
            if key not in self.maps:
                B = C[:, idx[1:]] - C[:, idx[:1]]
                self.maps[key] = np.linalg.pinv(B, rcond=1e-12) if len(idx) > 1 else None
            m = self.maps[key]
            zz = m @ (-r - C[:, idx[0]]) if m is not None else np.zeros(0)
            sol = np.r_[1 - zz.sum(), zz]
            neg = sol < -1e-12
            if np.any(neg):
                old = w[idx]
                alpha = float(np.min(old[neg] / (old[neg] - sol[neg])))
                w[idx] = old + alpha * (sol - old)
                w[w < 1e-13] = 0.0
                w /= w.sum()
                continue
            w[:] = 0.0
            w[idx] = np.maximum(sol, 0.0)
            w /= w.sum()
            v = C @ w
            g = C.T @ (v + r)
            j = int(g.argmin())
            gap = float(w @ g - g[j])
            scaled = max(0.0, gap) / scale
            if scaled <= 1e-12:
                self.last = w.copy()
                return v, w, gap, scaled
            # Give a new descent vertex positive mass by an exact line step.
            dv = C[:, j] - v
            alpha = min(1.0, max(1e-12, gap / max(dv @ dv, 1e-30)))
            w *= 1 - alpha
            w[j] += alpha
        raise RuntimeError(("global hull certificate", gap, scale, idx, w))


class BoundedPilot(AnchoredHull):
    """Eliminate one window-wide HSI discrepancy at each pilot iteration."""

    def __init__(self, c, bank, q, role, ds, j):
        super().__init__(c, bank, q, role)
        self.ds = ds
        self.j = j
        self.h = c.observations.items[0]
        self.mask = cpu(self.h.mask(role)[0]).astype(bool)
        base = c.spectral.decode(bank[0])
        self.sd = float(self.h.noise_sd)
        xp = self.columns(base)
        # Remove only numerical duplicate columns. A shared physical endpoint is always feasible.
        unique = []
        for idx, col in enumerate(xp):
            if not any(np.max(np.abs(col - xp[k])) <= 1e-11 for k in unique):
                unique.append(idx)
        V = np.stack([xp[i].ravel() for i in unique], axis=1)
        u, s, _ = np.linalg.svd(V, full_matrices=False)
        rank = int(np.sum(s > max(V.shape) * np.finfo("float64").eps * s[0])) if s[0] > 0 else 0
        self.U = u[:, :rank]
        self.V = V
        self.C = self.U.T @ V
        self.small = DiscrepancyHull(self.C)
        E = cpu(c.spectral.basis)
        self.u20 = np.einsum(
            "vbr,bk->vkr", self.U.reshape(len(xp[0]), len(E), rank), E
        ).reshape(len(xp[0]) * E.shape[1], rank)
        rr = (
            cpu((self.h.sensor.forward(base, q) - self.h.measured).permute(1, 2, 0))[self.mask]
            / self.sd
        )
        self.c0 = self.U.T @ rr.ravel()

    def columns(self, x):
        c = self.c
        ds = self.ds
        j = self.j
        h = self.h

        @lru_cache(None)
        def hq(i, k):
            q = physical_q(c, ds, i, k)
            return cpu(h.sensor.forward(x, q).permute(1, 2, 0))[self.mask] / self.sd

        origin = hq(0, 0)
        raw = [
            hq(i, 0) - hq(j, 0) + hq(0, k) - hq(0, j)
            for i in range(len(ds))
            for k in range(len(ds))
        ]
        return [np.zeros_like(origin), *raw]

    def value_gradient(self, w, need_grad=True):
        val, g = super().value_gradient(w, need_grad)
        wy, wx, mask, D, _ = self.terms[0]
        z = spatial_forward(wy, wx, np.einsum("khw,khwc->hwc", w, D))
        rho = self.u20.T @ z[mask].ravel() + self.c0
        v, _, _, _ = self.small.nearest(rho)
        val += float(rho @ v + 0.5 * (v @ v))
        if need_grad:
            corr = np.zeros_like(z)
            corr[mask] = (self.u20 @ v).reshape(-1, z.shape[-1])
            g += np.einsum("khwc,hwc->khw", D, spatial_adjoint(wy, wx, corr))
        return val, g

    def direct(self, w):
        val = super().direct(w)
        x = self.c.spectral.decode(
            (self.bank * torch.from_numpy(np.ascontiguousarray(w))[:, None]).sum(0)
        )
        rr = (
            cpu((self.h.sensor.forward(x, self.q) - self.h.measured).permute(1, 2, 0))[
                self.mask
            ].ravel()
            / self.sd
        )
        rh = self.U.T @ rr
        _, lam, _, _ = self.small.nearest(rh)
        d = self.V @ lam
        return val + rr @ d + 0.5 * (d @ d)

    def solve(self):
        rng = np.random.default_rng(17)
        a = rng.dirichlet(np.ones(self.n), size=self.b.shape[1:]).transpose(2, 0, 1)
        b = self.b
        f1 = self.direct(a) - self.direct(b)
        f2 = self.value_gradient(a, False)[0] - self.value_gradient(b, False)[0]
        ee = abs(f1 - f2) / max(1, abs(f1))
        assert ee < 1e-9, ee
        v = a - b
        g = self.value_gradient(a)[1]
        exact = float(np.sum(g * v))
        fd_trace = []
        for h in (0.005, 0.001, 0.0002, 0.00004):
            fd = (
                self.value_gradient(a + h * v, False)[0]
                - self.value_gradient(a - h * v, False)[0]
            ) / (2 * h)
            err = abs(exact - fd) / max(1, abs(exact))
            fd_trace.append([h, err])
            if err < 1e-9:
                break
        assert err < 1e-9, fd_trace
        w = b.copy()
        y = w.copy()
        speed = 1.0
        last = np.inf
        for it in range(1, 30001):
            _, g = self.value_gradient(y)
            new = project_simplex(y - g / self.major)
            loss = self.value_gradient(new, False)[0]
            if loss > last + 1e-12 * max(1, abs(last)):
                y = w
                speed = 1.0
                _, g = self.value_gradient(y)
                new = project_simplex(y - g / self.major)
                loss = self.value_gradient(new, False)[0]
            nxt = (1 + np.sqrt(1 + 4 * speed**2)) * 0.5
            y = new + (speed - 1) / nxt * (new - w)
            w = new
            speed = nxt
            last = loss
            if it % 20 == 0 or it == 1:
                _, g = self.value_gradient(w)
                pg = float(np.max(np.abs(w - project_simplex(w - g))))
                if pg <= 1e-10:
                    break
                if it % 100 == 0:
                    y = w.copy()
                    speed = 1.0
        assert pg <= 1e-10 and w.min() >= 0 and np.max(abs(w.sum(0) - 1)) < 1e-12, (it, pg)
        x = self.c.spectral.decode(
            (self.bank * torch.from_numpy(np.ascontiguousarray(w))[:, None]).sum(0)
        )
        rr = (
            cpu((self.h.sensor.forward(x, self.q) - self.h.measured).permute(1, 2, 0))[
                self.mask
            ].ravel()
            / self.sd
        )
        rho = self.U.T @ rr
        _, lam, _, scaled = self.small.nearest(rho)
        assert scaled <= 1e-12
        delta = sum(float(weight) * self.V[:, i] for i, weight in enumerate(lam))
        return w, delta


class FixedError(NativeQuadratic):
    """Add the pilot discrepancy in whitened HSI coordinates."""

    def __init__(self, c, B, q, role, delta):
        super().__init__(c, B, q, role)
        wy, wx, mask, d, r = self.terms[0]
        adj = np.zeros_like(r)
        # delta is in full whitened actual sensor residual coordinates (one row per selected site).
        adj[mask] = delta.reshape(-1, c.spectral.bands) @ cpu(c.spectral.basis)
        self.terms[0] = (wy, wx, mask, d, r + adj)
        self.delta = delta


def project_l1_ball(a):
    mass = np.abs(a)
    L = mass.sum(0) > 1
    if not np.any(L):
        return a.copy()
    proj = project_simplex(mass)
    return np.where(L, np.sign(a) * proj, a)


class SignedRecovery:
    """Separate per-pixel unit L1 budgets for geometry and PSF width."""

    def __init__(self, c, z, bank, q, role, delta):
        self.common = FixedError(c, torch.stack([z, *bank]), q, role, delta)
        self.c = c
        self.bank = self.common.bank
        self.split = len(bank) // 2
        self.alpha = float(self.split)
        self.z = np.zeros((len(bank), *z.shape[1:]), dtype=np.float64)
        self.major = self.common.major + self.alpha
        self.n = len(bank)
        self.q = q
        self.role = role

    def prox(self, a):
        return np.concatenate(
            [project_l1_ball(a[: self.split]), project_l1_ball(a[self.split :])]
        )

    def value_gradient(self, w, grad=True):
        v = 0.5 * self.alpha * (w * w).sum()
        g = self.alpha * w if grad else None
        for wy, wx, m, d, r in self.common.terms:
            d = d[1:]
            z = spatial_forward(wy, wx, np.einsum("khw,khwc->hwc", w, d)) * m[..., None]
            v += 0.5 * np.sum(z * z) + np.sum(z * r)
            if grad:
                g += np.einsum("khwc,hwc->khw", d, spatial_adjoint(wy, wx, z + r))
        return v, g

    def energy(self, w):
        a = self.coefficients(w)
        x = self.c.spectral.decode(a)
        val = 0.5 * self.alpha * np.sum(w * w)
        for j, o in enumerate(self.c.observations.items):
            r = cpu(((o.sensor.forward(x, self.q) - o.measured) / o.noise_sd).permute(1, 2, 0))[
                cpu(o.mask(self.role)[0])
            ].ravel()
            if j == 0:
                r = r + self.common.delta
            val += 0.5 * (r @ r)
        return val

    def coefficients(self, w):
        return self.bank[0] + torch.einsum(
            "khw,kbhw->bhw", torch.from_numpy(w), self.bank[1:] - self.bank[:1]
        )

    def solve(self):
        rng = np.random.default_rng(17)
        a = self.prox(rng.normal(0, 0.2, self.z.shape))
        f, g = self.value_gradient(a)
        raw = self.energy(a) - self.energy(self.z)
        e = abs(raw - (f - self.value_gradient(self.z, False)[0])) / max(1, abs(raw))
        assert e < 1e-9, e
        d = rng.normal(0, 0.2, self.z.shape)
        ex = (g * d).sum()
        h = 0.002
        fd = (
            self.value_gradient(a + h * d, False)[0] - self.value_gradient(a - h * d, False)[0]
        ) / (2 * h)
        err = abs(ex - fd) / max(1, abs(ex))
        assert err < 1e-9, err
        w = self.z.copy()
        y = w.copy()
        speed = 1.0
        for it in range(1, 12001):
            _, g = self.value_gradient(y)
            p = self.prox(y - g / self.major)
            n = (1 + np.sqrt(1 + 4 * speed * speed)) / 2
            if np.sum((y - p) * (p - w)) > 0:
                n = 1.0
                speed = 1.0
            y = p + (speed - 1) / n * (p - w)
            w = p
            speed = n
            if it == 1 or it % 20 == 0:
                f, g = self.value_gradient(w)
                pg = float(abs(w - self.prox(w - g)).max())
                if pg <= 1e-10:
                    break
        assert pg <= 1e-10
        result = self.coefficients(w)
        xx = self.c.spectral.decode(result)
        assert xx.min() >= -1e-9
        return result, torch.from_numpy(w)


class WeightedRecovery(SignedRecovery):
    """Fit the reweighted native observations with a positive response ridge."""

    def __init__(self, *args, gains, ridge):
        super().__init__(*args)
        self.gains = np.asarray(gains)
        assert (self.gains > 0).all() and ridge > 0
        self.alpha *= ridge
        self.major = self.common.major * max(self.gains) + self.alpha

    def value_gradient(self, w, grad=True):
        v = 0.5 * self.alpha * (w * w).sum()
        g = self.alpha * w if grad else None
        for gain, (wy, wx, m, d, r) in zip(self.gains, self.common.terms):
            d = d[1:]
            z = spatial_forward(wy, wx, np.einsum("khw,khwc->hwc", w, d)) * m[..., None]
            v += gain * (0.5 * np.sum(z * z) + np.sum(z * r))
            if grad:
                g += gain * np.einsum("khwc,hwc->khw", d, spatial_adjoint(wy, wx, z + r))
        return v, g

    def energy(self, w):
        x = self.c.spectral.decode(self.coefficients(w))
        v = 0.5 * self.alpha * np.sum(w * w)
        for j, o in enumerate(self.c.observations.items):
            r = cpu(((o.sensor.forward(x, self.q) - o.measured) / o.noise_sd).permute(1, 2, 0))[
                cpu(o.mask(self.role)[0])
            ].ravel()
            if j == 0:
                r = r + self.common.delta
            v += 0.5 * self.gains[j] * (r @ r)
        return v


def response_bank(c, ds, get, J, role, initial):
    """Use all seven response families for the nonnegativity bound.

    Only the signed physical Jacobian columns enter the terminal solve.
    """
    n = len(ds)
    z = initial["base"]
    E = c.spectral.basis
    a = get(0, 0)
    G = [get(i, 0) - a for i in range(1, n)]
    S = [get(0, i) - a for i in range(1, n)]
    N = n - 1
    D = [
        [get(i + 1, j + 1) - get(i + 1, 0) - get(0, j + 1) + a for j in range(N)]
        for i in range(N)
    ]
    shuffle = [(i + 1) % N for i in range(N)]
    families = {
        "physical_margins": G + S,
        "paired_path": [G[i] + 0.5 * D[i][i] for i in range(N)]
        + [S[i] + 0.5 * D[i][i] for i in range(N)],
        "shuffle_path": [G[i] + 0.5 * D[i][shuffle[i]] for i in range(N)]
        + [S[j] + 0.5 * D[shuffle.index(j)][j] for j in range(N)],
        "average_path": [G[i] + 0.5 * sum(D[i]) / N for i in range(N)]
        + [S[j] + 0.5 * sum(D[i][j] for i in range(N)) / N for j in range(N)],
    }
    families["PACM"] = [ds[i, 0] * J[0] + ds[i, 1] * J[1] for i in range(1, n)] + [
        ds[i, 2] * J[2] for i in range(1, n)
    ]
    # Central differences of the same local spectral image with replicate boundaries.
    pad = torch.nn.functional.pad(z[None], (1, 1, 1, 1), mode="replicate")[0]
    dx = (pad[:, 1:-1, 2:] - pad[:, 1:-1, :-2]) / 2
    dy = (pad[:, 2:, 1:-1] - pad[:, :-2, 1:-1]) / 2
    lap = pad[:, 2:, 1:-1] + pad[:, :-2, 1:-1] + pad[:, 1:-1, 2:] + pad[:, 1:-1, :-2] - 4 * z
    ordinary = [(v[0] * dx + v[1] * dy) / c.pixel_size_m for v in ds[1:]] + [
        float(v[2]) * lap for v in ds[1:]
    ]

    def length_match(f, like):
        a = f.norm(dim=0)
        return (
            torch.where(a[None] > 1e-14, f / a.clamp_min(1e-14)[None], torch.zeros_like(f))
            * like.norm(dim=0)[None]
        )

    families["image_motion"] = [length_match(f, m) for f, m in zip(ordinary, G + S)]
    # Common masked native residual and normal operator, on the same whitened model and same global discrepancy.
    q = initial["q"]
    x = c.spectral.decode(z)
    zeros = torch.zeros_like(x)
    normal = []
    back = torch.zeros_like(x)
    for k, o in enumerate(c.observations.items):
        r = (o.sensor.forward(x, q) - o.measured) / o.noise_sd
        if k == 0:
            mask = o.mask(role)[0]
            oh = r.permute(1, 2, 0).clone()
            oh[mask] += torch.from_numpy(initial["delta"].reshape(-1, c.spectral.bands))
            r = oh.permute(2, 0, 1)
        back += o.sensor.adjoint_x(torch.where(o.mask(role), r, 0.0) / o.noise_sd, q)
        normal.append(o.sensor.forward(zeros, q))
    g = torch.einsum("bk,bhw->khw", E, back)
    U = []
    for i in range(2 * N):
        for v in U:
            g = g - torch.sum(g * v) * v
        for v in U:
            g = g - torch.sum(g * v) * v
        g = g / g.norm().clamp_min(1e-30)
        U.append(g)
        if i + 1 < 2 * N:
            xg = torch.einsum("bk,khw->bhw", E, g)
            b = torch.zeros_like(x)
            for o, zero in zip(c.observations.items, normal):
                zz = (o.sensor.forward(xg, q) - zero) / o.noise_sd
                b += o.sensor.adjoint_x(torch.where(o.mask(role), zz, 0.0) / o.noise_sd, q)
            g = torch.einsum("bk,bhw->khw", E, b)
    families["native_score"] = [length_match(f, m) for f, m in zip(U, G + S)]
    radii = []
    for vals in families.values():
        radii.append(
            sum(
                torch.stack([torch.einsum("bk,khw->bhw", E, t).abs() for t in group]).amax(0)
                for group in [vals[:N], vals[N:]]
            )
        )
    rad = torch.stack(radii).amax(0)
    tau = (
        torch.where(
            rad > 1e-15, x.clamp_min(0) / rad.clamp_min(1e-30), torch.full_like(rad, torch.inf)
        )
        .amin(0)
        .clamp(0, 1)
    )
    return [z + tau * v for v in families["PACM"]], tau
