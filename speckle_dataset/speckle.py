"""Imagen de speckle como suma de gaussianas (port directo de Gaussian_Speckle_Function.m).

Convención (igual que el script MATLAB):
    - Rejilla de píxeles: centros en 0.5, 1.5, ..., N-0.5 (x) y 0.5, ..., M-0.5 (y).
    - I_cur(x, y) = sum_k a_k exp(-((x-x_k)^2 + (y-y_k)^2) / (2 sigma_k^2))
    - I_ref(X, Y) = I_cur(X + u(X,Y), Y + v(X,Y))
      => el desplazamiento (u, v) está definido en la rejilla de la imagen de
         referencia y la imagen deformada es exacta (sin interpolación).
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class GParam:
    xk: np.ndarray
    yk: np.ndarray
    sigmak: np.ndarray
    ak: np.ndarray


def make_gparam(N, M, K=250, sigma=3.0, a=1.0, pad=0.0, rng=None):
    """Parámetros de las K gaussianas.

    pad = 0 reproduce el script original (centros uniformes en [0,N]x[0,M]).
    pad > 0 reparte los centros en [-pad, N+pad]x[-pad, M+pad] manteniendo la
    misma densidad (K se escala con el área), lo que elimina el oscurecimiento
    del borde.
    """
    rng = np.random.default_rng(rng)
    if pad > 0:
        area0 = N * M
        area1 = (N + 2 * pad) * (M + 2 * pad)
        K = int(round(K * area1 / area0))
    xk = rng.random(K) * (N + 2 * pad) - pad
    yk = rng.random(K) * (M + 2 * pad) - pad
    return GParam(xk=xk, yk=yk, sigmak=np.full(K, float(sigma)), ak=np.full(K, float(a)))


def gaussian_speckle_function(x, y, g: GParam, cutoff=6.0):
    """Suma de gaussianas evaluada en (x, y) (arrays de la misma forma).

    cutoff: sólo se suman las gaussianas cuyo centro está a menos de
    cutoff*sigma del bounding box de los puntos (resultado idéntico a precisión
    numérica; exp(-18) ~ 1.5e-8).
    """
    out = np.zeros_like(x, dtype=np.float64)
    inv2s2 = 1.0 / (2.0 * g.sigmak ** 2)
    r = cutoff * g.sigmak
    sel = ((g.xk > x.min() - r) & (g.xk < x.max() + r) &
           (g.yk > y.min() - r) & (g.yk < y.max() + r))
    for xk, yk, ak, c in zip(g.xk[sel], g.yk[sel], g.ak[sel], inv2s2[sel]):
        out += ak * np.exp(-((x - xk) ** 2 + (y - yk) ** 2) * c)
    return out


def pixel_grid(N, M):
    """[xg, yg] = meshgrid(0.5:N, 0.5:M) -> arrays (M, N)."""
    return np.meshgrid(np.arange(0.5, N), np.arange(0.5, M))


def render_pair(g: GParam, u, v):
    """Devuelve (I_cur, I_ref) para un campo (u, v) de forma (M, N)."""
    M, N = u.shape
    X, Y = pixel_grid(N, M)
    I_cur = gaussian_speckle_function(X, Y, g)
    I_ref = gaussian_speckle_function(X + u, Y + v, g)
    return I_cur, I_ref
