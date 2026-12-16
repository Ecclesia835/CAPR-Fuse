"""Native data/ridge Woodbury preconditioner; never changes the objective.

For scalar HSI noise and band-shared masks, rotate the 10m spectral Gram.
Each mode is diagonal plus H^T H, inverted in native HSI observation space.
Native 20m observations enter an exact observation-space Schur update.
The older spectral-congruence approximation remains an audited fallback.
Learned curvature stays in the true Hessian; no (KHW)^2 matrix is formed.
"""

import time

import torch

from .native_physics import CoarseMSIReadout, FineMSIReadout, HSIReadout


@torch.no_grad()
def native_data_preconditioner(obj, q, ridge, stage="update", backend="auto"):
    h = next((v for v in obj.observations.items if isinstance(v.sensor, HSIReadout)), None)
    m = next((v for v in obj.observations.items if isinstance(v.sensor, FineMSIReadout)), None)
    if h is None or m is None or h.noise_sd.numel() != 1:
        return None
    hm = h.mask(stage)
    mm = m.mask(stage)
    if not torch.equal(hm, hm[:1].expand_as(hm)) or not torch.equal(mm, mm[:1].expand_as(mm)):
        return None
    key = (tuple(q.tolist()), float(ridge), stage, backend)
    cached = getattr(obj, "_native_preconditioner_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    obj._native_preconditioner_cache = None
    del cached
    extra = next(
        (v for v in obj.observations.items if isinstance(v.sensor, CoarseMSIReadout)), None
    )
    if backend not in ("auto", "multigrid"):
        raise ValueError("unknown native preconditioner backend")
    base = None
    if extra is not None:
        if backend == "auto":
            base = _native4_inverse(obj, q, ridge, stage, h, m)
            result = _native8_schur(obj, q, stage, extra, base)
        else:
            result = None
        if result is None:
            result = _multigrid_preconditioner(obj, q, ridge, stage, h, m, extra)
        if result is not None:
            obj._native_preconditioner_cache = (key, result)
            return result
    result = base if base is not None else _native4_inverse(obj, q, ridge, stage, h, m)
    obj._native_preconditioner_cache = (key, result)
    return result


@torch.no_grad()
def _native4_inverse(obj, q, ridge, stage, h, m):
    hm = h.mask(stage)
    mm = m.mask(stage)
    e = obj.spectral.basis
    device = q.device
    dtype = q.dtype
    wy, wx = h.sensor._weights(q)
    iy, ix = torch.where(hm[0])
    n = mm[0].numel()
    f = (wy[iy, :, None] * wx[ix, None, :]).reshape(len(iy), n) / h.noise_sd
    f = f * torch.as_tensor(h.sensor.source_valid, device=device).reshape(1, n)
    sensor = m.sensor
    response = torch.as_tensor(
        sensor.gain[:, None] * sensor.response, device=device, dtype=dtype
    ) / m.noise_sd.reshape(-1, 1)
    re = response @ e
    ev, u = torch.linalg.eigh(re.T @ re)
    ev = torch.where(ev < ev.max() * 1e-12, 0.0, ev)
    groups = []
    for ids in [
        torch.where(ev == 0)[0],
        *[torch.tensor([i], device=device) for i in torch.where(ev > 0)[0].tolist()],
    ]:
        if not len(ids):
            continue
        invd = 1.0 / (float(ridge) + ev[ids[0]] * mm[0].reshape(-1))
        fd = f * invd[None]
        schur = fd @ f.T
        schur = (schur + schur.T) * 0.5 + torch.eye(len(iy), device=device, dtype=dtype)
        ch = torch.linalg.cholesky(schur)
        groups.append((ids, invd, fd, ch))

    def apply(v):
        shape = v.shape
        rot = u.T @ v.reshape(e.shape[1], n)
        res = torch.empty_like(rot)
        for ids, invd, fd, ch in groups:
            a = rot[ids] * invd
            rhs = f @ a.T
            correction = torch.cholesky_solve(rhs, ch)
            res[ids] = a - (fd.T @ correction).T
        return (u @ res).reshape(shape)

    apply.spectral_rotation = u
    apply.groups = groups
    return apply


@torch.no_grad()
def _multigrid_preconditioner(obj, q, ridge, stage, h, m, extra):
    """Spectral congruence separates 10m/20m rows without dropping either.

    Q8 T=[diag(beta),0]. Each diagonal congruent block is inverted in its
    native spatial row space. Off-diagonal T^T T HSI/ridge terms remain in
    the true Hessian. This is an SPD preconditioner, not an approximate goal.
    """
    e = obj.spectral.basis
    k = e.shape[1]
    device = q.device
    dtype = q.dtype
    hm = h.mask(stage)[0]
    mm = m.mask(stage)[0]
    xm = extra.mask(stage)
    if not torch.equal(xm, xm[:1].expand_as(xm)):
        return None
    if not bool(torch.as_tensor(h.sensor.source_valid).all()) or not bool(
        torch.as_tensor(extra.sensor.source_valid).all()
    ):
        return None

    def response(item):
        s = item.sensor
        r = torch.as_tensor(s.gain[:, None] * s.response, device=device, dtype=dtype)
        return (r / item.noise_sd.reshape(-1, 1)) @ e

    r10 = response(m)
    r20 = response(extra)
    r = torch.cat([r10, r20])
    rank = r.shape[0]
    if k < rank:
        return None
    uu, ss, vh = torch.linalg.svd(r, full_matrices=True)
    if float(ss[-1]) < 1e-10 * float(ss[0]):
        return None
    pinv = vh[:rank].T @ (uu.T / ss[:, None])
    norm = pinv.norm(dim=0)
    transform = torch.cat([pinv / norm, vh[rank:].T], dim=1)
    beta = 1.0 / norm
    hy, hx = h.sensor._weights(q)
    hy = hy / h.noise_sd
    xy = torch.as_tensor(extra.sensor.wy, device=device, dtype=dtype)
    xx = torch.as_tensor(extra.sensor.wx, device=device, dtype=dtype)
    hi, hj = torch.where(hm)
    xi, xj = torch.where(xm[0])
    n = mm.numel()
    f = (hy[hi, :, None] * hx[hj, None, :]).reshape(len(hi), n)

    def gram(y1, x1, i1, j1, y2, x2, i2, j2):
        gy = y1 @ y2.T
        gx = x1 @ x2.T
        return gy[i1[:, None], i2[None, :]] * gx[j1[:, None], j2[None, :]]

    ghh = gram(hy, hx, hi, hj, hy, hx, hi, hj)
    ghx = gram(hy, hx, hi, hj, xy, xx, xi, xj)
    gxx = gram(xy, xx, xi, xj, xy, xx, xi, xj)
    eyeh = torch.eye(len(hi), device=device, dtype=dtype)
    groups = []
    for i in range(r10.shape[0]):
        invd = 1.0 / (ridge + beta[i].square() * mm.reshape(-1))
        fd = f * invd
        schur = fd @ f.T + eyeh
        groups.append(("ten", i, invd, fd, torch.linalg.cholesky((schur + schur.T) * 0.5)))
    for i in range(r10.shape[0], rank):
        b = beta[i]
        schur = (
            torch.cat([torch.cat([ghh, b * ghx], 1), torch.cat([b * ghx.T, b * b * gxx], 1)], 0)
            / ridge
        )
        schur += torch.eye(schur.shape[0], device=device, dtype=dtype)
        groups.append(("twenty", i, b, torch.linalg.cholesky((schur + schur.T) * 0.5)))
    weak_ch = torch.linalg.cholesky(ghh / ridge + eyeh)

    def reference(v):
        shape = v.shape
        rot = transform.T @ v.reshape(k, n)
        out = torch.empty_like(rot)
        for group in groups:
            if group[0] == "ten":
                _, i, invd, fd, ch = group
                z = rot[i] * invd
                out[i] = z - fd.T @ torch.cholesky_solve((f @ z)[:, None], ch)[:, 0]
            else:
                _, i, b, ch = group
                z = rot[i].reshape(mm.shape) / ridge
                z20 = xy @ z @ xx.T
                rhs = torch.cat([f @ z.reshape(-1), b * z20[xi, xj]])
                c = torch.cholesky_solve(rhs[:, None], ch)[:, 0]
                residual20 = torch.zeros(xm.shape[1:], device=device, dtype=dtype)
                residual20[xi, xj] = b * c[len(hi) :]
                correction = (f.T @ c[: len(hi)]).reshape(mm.shape) + xy.T @ residual20 @ xx
                out[i] = (z - correction / ridge).reshape(-1)
        if rank < k:
            z = rot[rank:] / ridge
            out[rank:] = z - (f.T @ torch.cholesky_solve(f @ z.T, weak_ch)).T / ridge
        return (transform @ out).reshape(shape)

    nt = r10.shape[0]
    ten = groups[:nt]
    twenty = groups[nt:]
    invten = torch.stack([g[2] for g in ten])
    fdten = torch.stack([g[3] for g in ten])
    chten = torch.stack([g[4] for g in ten])
    b20 = beta[nt:rank]
    ch20 = torch.stack([g[3] for g in twenty])

    def apply(v):
        shape = v.shape
        rot = transform.T @ v.reshape(k, n)
        out = torch.empty_like(rot)
        z = rot[:nt] * invten
        rhs = torch.einsum("hn,cn->ch", f, z)
        c = torch.cholesky_solve(rhs[..., None], chten)[..., 0]
        out[:nt] = z - torch.einsum("chn,ch->cn", fdten, c)
        z = rot[nt:rank].reshape(-1, *mm.shape) / ridge
        z20 = xy @ z @ xx.T
        rhs = torch.cat(
            [torch.einsum("hn,cn->ch", f, z.flatten(1)), b20[:, None] * z20[:, xi, xj]], 1
        )
        c = torch.cholesky_solve(rhs[..., None], ch20)[..., 0]
        residual20 = torch.zeros((rank - nt, *xm.shape[1:]), device=device, dtype=dtype)
        residual20[:, xi, xj] = b20[:, None] * c[:, len(hi) :]
        correction = (c[:, : len(hi)] @ f).reshape_as(z) + xy.T @ residual20 @ xx
        out[nt:rank] = (z - correction / ridge).flatten(1)
        if rank < k:
            z = rot[rank:] / ridge
            out[rank:] = z - (f.T @ torch.cholesky_solve(f @ z.T, weak_ch)).T / ridge
        return (transform @ out).reshape(shape)

    # The paired RTX 4090 D audit found the batched triangular solves slower.
    # Keep the measured faster reference as default; expose the algebraically
    # equivalent batch for reproducible backend comparisons only.
    reference.reference = reference
    reference.batched = apply
    return reference


@torch.no_grad()
def _native8_schur(obj, q, stage, extra, base):
    """Exact 20m Woodbury update of the existing exact four-band inverse.

    The shared weak spectral modes use one spatial Gram. The four strong
    modes each contribute one more. Only the 20m observation Schur matrix
    is factored, not all HSI spectral observations together. All original
    spatial tails and spectral cross terms are retained.
    """
    mask = extra.mask(stage)
    if not torch.equal(mask, mask[:1].expand_as(mask)):
        return None
    began = time.perf_counter()
    e = obj.spectral.basis
    k = e.shape[1]
    n = extra.sensor.source_valid.size
    sensor = extra.sensor
    wy = torch.as_tensor(sensor.wy, device=e.device, dtype=e.dtype)
    wx = torch.as_tensor(sensor.wx, device=e.device, dtype=e.dtype)
    iy, ix = torch.where(mask[0])
    rows = len(iy)
    response = (
        torch.as_tensor(sensor.gain[:, None] * sensor.response, device=e.device, dtype=e.dtype)
        @ e
        / extra.noise_sd.reshape(-1, 1)
    )
    bands = len(response)
    total = bands * rows
    if total > 16000:
        return None
    f = (wy[iy, :, None] * wx[ix, None, :]).reshape(rows, n)
    f *= torch.as_tensor(sensor.source_valid, device=e.device, dtype=e.dtype).reshape(1, n)
    rotated = response @ base.spectral_rotation
    compact = getattr(obj, "compact_schur_factors", False)
    schur = torch.zeros((total, total), device=e.device, dtype=e.dtype)
    if compact:
        schur = schur.T
    for ids, invd, fd, ch in base.groups:
        cross = f @ fd.T
        spatial = (f * invd) @ f.T - cross @ torch.cholesky_solve(cross.T, ch)
        if compact:
            spatial = (spatial + spatial.T) * 0.5
        spectral = rotated[:, ids] @ rotated[:, ids].T
        scalars = spectral.tolist()
        for a in range(bands):
            for b in range(bands):
                schur[a * rows : (a + 1) * rows, b * rows : (b + 1) * rows].add_(
                    spatial, alpha=scalars[a][b]
                )
    schur.diagonal().add_(1.0)
    del cross, spatial
    factor = (
        _factor_schur_inplace(schur)
        if compact
        else torch.linalg.cholesky((schur + schur.T) * 0.5)
    )

    def apply(v):
        z = base(v)
        rhs = (response @ z.reshape(k, n) @ f.T).reshape(-1, 1)
        dual = _solve_factor(obj, rhs, factor).reshape(bands, rows)
        correction = (response.T @ (dual @ f)).reshape_as(v)
        return z - base(correction)

    if e.is_cuda:
        torch.cuda.synchronize()
    apply.build_seconds = time.perf_counter() - began
    apply.observation_rows = total
    apply.backend = "native8_exact_schur"
    return apply


class _SpatialGram:
    """Exact nonzero entries of a native footprint matrix and its dense RHS."""

    def __init__(self, matrix):
        self.matrix = matrix
        self.csr = matrix.to_sparse_csr()
        self.rhs = matrix.T.contiguous()

    def product(self, weight, other):
        col = self.csr.col_indices()
        left = torch.sparse_csr_tensor(
            self.csr.crow_indices(),
            col,
            self.csr.values() * weight[col],
            size=self.matrix.shape,
            device=col.device,
            check_invariants=False,
        )
        return torch.sparse.mm(left, other.rhs)


def _spatial_factors(obj, h, extra, q, stage, e, n, sparse):
    hm = h.mask(stage)
    em = None if extra is None else extra.mask(stage)
    key = (
        tuple(q.tolist()),
        stage,
        id(h.sensor),
        hm.data_ptr(),
        hm._version,
        None if em is None else (id(extra.sensor), em.data_ptr(), em._version),
    )
    saved = getattr(obj, "_spatial_factor_cache", None)
    if sparse and saved is not None and saved[0] == key:
        return saved[1]
    obj._spatial_factor_cache = None
    del saved

    def build(wy, wx, mask, sensor):
        y, x = torch.where(mask[0])
        return (wy[y, :, None] * wx[x, None, :]).reshape(len(y), n) * torch.as_tensor(
            sensor.source_valid, device=e.device
        ).reshape(1, n)

    hy, hx = h.sensor._weights(q)
    fh = build(hy, hx, hm, h.sensor) / h.noise_sd
    fm = None
    if extra is not None:
        s = extra.sensor
        fm = build(
            torch.as_tensor(s.wy, device=e.device, dtype=e.dtype),
            torch.as_tensor(s.wx, device=e.device, dtype=e.dtype),
            em,
            s,
        )
    grams = {id(v): _SpatialGram(v) for v in (fh, fm) if v is not None} if sparse else {}
    result = (fh, fm, grams)
    if sparse:
        obj._spatial_factor_cache = (key, result)
    return result


def _restrict_inverse(previous, geometry, added, basis):
    """Restrict an existing SPD inverse to a few additional equality rows."""
    root = previous.root_inverse if hasattr(previous, "root_inverse") else previous
    updates = getattr(previous, "normal_updates", None)
    total = (0 if updates is None else updates.shape[1]) + len(added)
    if total > 48:
        return None
    shape = (basis.shape[1], *geometry.shape)
    for band, y, x in added.tolist():
        row = basis.new_zeros(shape)
        row[:, y, x] = basis[band]
        normal = root.root_geometry.project(row)
        direction = root(normal).reshape(-1)
        if updates is not None:
            direction = direction - updates @ (updates.T @ normal.reshape(-1))
        curvature = torch.dot(normal.reshape(-1), direction)
        scale = normal.norm() * direction.norm()
        if not bool(torch.isfinite(curvature)) or float(curvature) <= 1e-10 * float(scale):
            return None
        column = (direction / curvature.sqrt())[:, None]
        updates = column if updates is None else torch.cat([updates, column], dim=1)

    def apply(v):
        tangent = geometry.project(v)
        z = root(tangent).reshape(-1) - updates @ (updates.T @ tangent.reshape(-1))
        return geometry.project(z.reshape_as(v)) + (v - tangent)

    apply.root_inverse = root
    apply.normal_updates = updates
    apply.observation_rows = root.observation_rows
    return apply


@torch.no_grad()
def native_tangent_preconditioner(
    obj, q, geometry, stage="update", ridge=None, *, barrier_weights=None
):
    """Constraint-aware inverse of original L2 data curvature plus anchor.

    Pixel blocks include all 10m spectral rows and the current exact tangent.
    Original HSI/20m factors enter a joint observation-space Woodbury system.
    This removes the erroneous commute-of-projection-and-inverse assumption.
    Learned nonquadratic curvature remains in the true Newton/PACM Hessian.
    No small spatial tail, spectral row, mask or calibration is dropped.
    """
    h = next((v for v in obj.observations.items if isinstance(v.sensor, HSIReadout)), None)
    m = next((v for v in obj.observations.items if isinstance(v.sensor, FineMSIReadout)), None)
    extra = next(
        (v for v in obj.observations.items if isinstance(v.sensor, CoarseMSIReadout)), None
    )
    if h is None or m is None or h.noise_sd.numel() != 1:
        return None
    hm = h.mask(stage)
    if not torch.equal(hm, hm[:1].expand_as(hm)):
        return None
    if extra is not None and not torch.equal(
        extra.mask(stage), extra.mask(stage)[:1].expand_as(extra.mask(stage))
    ):
        return None
    ridge = float(obj.potential.anchor_strength if ridge is None else ridge)
    if ridge <= 0:
        raise ValueError("positive tangent ridge required")
    key = (tuple(q.tolist()), stage, ridge)
    cached = getattr(obj, "_native_tangent_cache", None)
    if barrier_weights is not None and geometry is not None:
        raise ValueError("a primal-dual interior system uses the full coefficient space")
    if barrier_weights is None and cached is not None and cached[0] == key:
        if torch.equal(cached[1], geometry.active):
            return cached[2]
        if getattr(obj, "compact_schur_factors", False) and not bool(
            (cached[1] & ~geometry.active).any()
        ):
            delta = geometry.active & ~cached[1]
            if int(delta.sum()) <= 4:
                start = time.perf_counter()
                pre = _restrict_inverse(
                    cached[2], geometry, delta.nonzero(), obj.spectral.basis
                )
                if pre is not None:
                    pre.build_seconds = time.perf_counter() - start
                    obj._native_tangent_cache = (key, geometry.active.clone(), pre)
                    return pre
    obj._native_tangent_cache = None
    del cached
    began = time.perf_counter()
    e = obj.spectral.basis
    k = e.shape[1]
    n = m.mask(stage)[0].numel()
    eye = torch.eye(k, device=e.device, dtype=e.dtype)
    normal = torch.zeros((n, k, k), device=e.device, dtype=e.dtype)
    if geometry is not None and geometry.blocks:
        normal[geometry._pixels] = geometry._projectors
    tangent = eye - normal

    def response(item):
        s = item.sensor
        return (
            torch.as_tensor(s.gain[:, None] * s.response, device=e.device, dtype=e.dtype)
            @ e
            / item.noise_sd.reshape(-1, 1)
        )

    r10 = response(m)
    local = ridge * eye + torch.einsum(
        "cp,ci,cj->pij", m.mask(stage).flatten(1).to(e.dtype), r10, r10
    )
    if barrier_weights is not None:
        if barrier_weights.shape != (e.shape[0], *m.mask(stage).shape[1:]) or not bool(
            (barrier_weights > 0).all()
        ):
            raise ValueError("expected positive diagonal weights on all spectral inequalities")
        local += torch.einsum("lp,li,lj->pij", barrier_weights.flatten(1), e, e)
    restricted = tangent @ local @ tangent + normal
    chol = torch.linalg.cholesky((restricted + restricted.transpose(1, 2)) * 0.5)
    inverse = tangent @ torch.cholesky_solve(tangent, chol)
    inverse = (inverse + inverse.transpose(1, 2)) * 0.5
    sparse = e.is_cuda and n >= 128 * 128 and getattr(obj, "compact_schur_factors", False)
    fh, fm, grams = _spatial_factors(obj, h, extra, q, stage, e, n, sparse)
    groups = [(fh, eye[j]) for j in range(k)]
    r20 = None
    if extra is not None:
        r20 = response(extra)
        groups.extend((fm, r) for r in r20)
    spectra = torch.stack([g[1] for g in groups])
    offsets = [0]
    for f, _ in groups:
        offsets.append(offsets[-1] + len(f))
    total = offsets[-1]
    if total > 20000:
        raise RuntimeError(f"Exact tangent preconditioner observation budget exceeded: {total}")
    weights = torch.einsum("pij,ai,bj->pab", inverse, spectra, spectra)
    schur = torch.empty((total, total), device=e.device, dtype=e.dtype).T
    for a, (fa, _) in enumerate(groups):
        for b in range(a, len(groups)):
            fb = groups[b][0]
            if grams:
                block = grams[id(fb)].product(weights[:, a, b], grams[id(fa)]).T
            else:
                block = (fa * weights[:, a, b]) @ fb.T
            if a == b:
                block = (block + block.T) * 0.5
            schur[offsets[a] : offsets[a + 1], offsets[b] : offsets[b + 1]] = block
            if a != b:
                schur[offsets[b] : offsets[b + 1], offsets[a] : offsets[a + 1]] = block.T
    schur.diagonal().add_(1.0)
    del weights, restricted, chol, local, tangent, block
    ch = _factor_schur_inplace(schur)

    def block(v):
        return (inverse @ v.reshape(k, n).T[..., None])[..., 0].T.reshape_as(v)

    def forward(v):
        flat = v.reshape(k, n)
        pieces = [(flat @ fh.T).reshape(-1)]
        if r20 is not None:
            pieces.append((r20 @ flat @ fm.T).reshape(-1))
        return torch.cat(pieces)

    def adjoint(v):
        size = k * len(fh)
        result = v[:size].reshape(k, len(fh)) @ fh
        if r20 is not None:
            result += r20.T @ (v[size:].reshape(len(r20), len(fm)) @ fm)
        return result

    def apply(v):
        z = block(v)
        dual = _solve_factor(obj, forward(z)[:, None], ch)[:, 0]
        result = z - block(adjoint(dual).reshape_as(v))
        result += (normal @ v.reshape(k, n).T[..., None])[..., 0].T.reshape_as(v)
        return result

    if e.is_cuda:
        torch.cuda.synchronize()
    apply.build_seconds = time.perf_counter() - began
    apply.observation_rows = total
    if barrier_weights is None:
        apply.root_geometry = geometry
        obj._native_tangent_cache = (key, geometry.active.clone(), apply)
    return apply


def _factor_schur_inplace(matrix):
    """Factor an explicitly symmetric, column-major buffer without a second Gram."""
    info = torch.empty((), device=matrix.device, dtype=torch.int32)
    torch.linalg.cholesky_ex(matrix, out=(matrix, info))
    if int(info) != 0:
        raise torch.linalg.LinAlgError(f"nonpositive native Schur Cholesky pivot {int(info)}")
    return matrix


def _solve_factor(obj, rhs, factor):
    """Use two triangular solves to avoid a second large CUDA factor."""
    if not (
        getattr(obj, "large_native_grid", False)
        and rhs.is_cuda
        and rhs.ndim == 2
        and rhs.shape[1] == 1
        and len(rhs) >= 4096
        and not rhs.requires_grad
        and not factor.requires_grad
    ):
        return torch.cholesky_solve(rhs, factor)
    if min(factor.stride()) == 1:
        try:
            y = torch.linalg.solve_triangular(factor, rhs, upper=False)
            return torch.linalg.solve_triangular(factor.T, y, upper=True)
        except torch.OutOfMemoryError:
            pass
    return substitution(rhs, factor, 256)


def substitution(rhs, factor, tile):
    n = len(rhs)
    work = rhs.clone()
    for s in range(0, n, tile):
        e = min(n, s + tile)
        diag = factor[s:e, s:e]
        x = torch.linalg.solve_triangular(diag, work[s:e], upper=False)
        work[s:e].copy_(x)
        if e < n:
            work[e:].addmm_(factor[e:, s:e], x, alpha=-1.0)
    for s in reversed(range(0, n, tile)):
        e = min(n, s + tile)
        diag = factor[s:e, s:e]
        x = torch.linalg.solve_triangular(diag.T, work[s:e], upper=True)
        work[s:e].copy_(x)
        if s:
            work[:s].addmm_(factor[s:e, :s].T, x, alpha=-1.0)
    return work
