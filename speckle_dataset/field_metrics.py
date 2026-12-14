"""Métricas de forma de un campo de desplazamiento: parte rígida, afín y no afín,
y reparto centro/borde de la deformación."""
import numpy as np

from .metrics import deformation_metrics


def _design(M, N, kind):
    Y, X = np.mgrid[0:M, 0:N].astype(float)
    X -= X.mean()
    Y -= Y.mean()
    return X, Y


def rigid_fit(u, v):
    """Mejor traslación + rotación pequeña (mínimos cuadrados). Devuelve (ur, vr)."""
    M, N = u.shape
    X, Y = _design(M, N, "rigid")
    tx, ty = u.mean(), v.mean()
    # u = tx - w*Y, v = ty + w*X
    w = (np.sum(-(u - tx) * Y) + np.sum((v - ty) * X)) / np.sum(X ** 2 + Y ** 2)
    return tx - w * Y, ty + w * X


def affine_fit(u, v):
    M, N = u.shape
    X, Y = _design(M, N, "affine")
    A = np.stack([np.ones(X.size), X.ravel(), Y.ravel()], 1)
    cu = np.linalg.lstsq(A, u.ravel(), rcond=None)[0]
    cv = np.linalg.lstsq(A, v.ravel(), rcond=None)[0]
    return (A @ cu).reshape(u.shape), (A @ cv).reshape(v.shape)


def radial_masks(M, N, frac=1 / 6):
    """Centro = cuadrado central de lado N/3; borde = banda exterior de ancho N/6."""
    i, j = np.indices((M, N))
    dist = np.minimum.reduce([i, j, M - 1 - i, N - 1 - j])
    centre = dist >= min(M, N) * (1 / 3)
    edge = dist < min(M, N) * frac
    return centre, edge


def strain_mag(u, v):
    uy, ux = np.gradient(u)
    vy, vx = np.gradient(v)
    return np.sqrt(ux ** 2 + vy ** 2 + 0.5 * (uy + vx) ** 2)


def shape_metrics(u, v):
    m = deformation_metrics(u, v)
    ur, vr = rigid_fit(u, v)
    ua, va = affine_fit(u, v)
    du, dv = u - u.mean(), v - v.mean()
    tot = np.sum(du ** 2 + dv ** 2) + 1e-30
    e = strain_mag(u, v)
    _uy, _ux = np.gradient(u)
    _vy, _vx = np.gradient(v)
    m_e = (_ux, _vy, 0.5 * (_uy + _vx))
    centre, edge = radial_masks(*u.shape)
    nr = np.hypot(u - ur, v - vr)  # desplazamiento no rígido
    m.update(
        rigid_frac=1 - np.sum((u - ur) ** 2 + (v - vr) ** 2) / np.sum(u ** 2 + v ** 2 + 1e-30),
        nonaffine_frac=np.sum((u - ua) ** 2 + (v - va) ** 2) / tot,
        max_nonrigid=nr.max(),
        max_nonaffine=np.hypot(u - ua, v - va).max(),
        strain_rms=np.sqrt(np.mean(e ** 2)),
        centre_edge_strain=np.sqrt(np.mean(e[centre] ** 2)) / (np.sqrt(np.mean(e[edge] ** 2)) + 1e-30),
        # heterogeneidad: variación de la deformación respecto a su media
        strain_cv=e.std() / (e.mean() + 1e-30),
        # densidad de la parte no afín en el centro (1 = reparto uniforme; <1 = centro "estático")
        centre_nonaffine_density=(np.sum(((u - ua) ** 2 + (v - va) ** 2)[centre]) /
                                  (np.sum((u - ua) ** 2 + (v - va) ** 2) + 1e-30)) / centre.mean(),
        stretch_to_shear=np.sqrt(np.mean(m_e[0] ** 2 + m_e[1] ** 2) / (2 * np.mean(m_e[2] ** 2) + 1e-30)),
    )
    return m
