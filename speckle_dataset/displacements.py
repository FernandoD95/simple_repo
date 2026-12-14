"""Generadores de campos de desplazamiento (u, v) sobre la rejilla de píxeles.

Todos devuelven (u, v) con forma (M, N) (filas = y, columnas = x), en píxeles.

- polynomial_field: polinomio completo de grado n en (x, y), coeficientes
  aleatorios, normalizado a un desplazamiento máximo A.
- spline_field_dictr: port de DICtr/datasets/generate_deform.py (spline
  bicúbica sobre una rejilla de nodos con desplazamientos gaussianos), el
  generador usado en los datasets v1..v7.
- sinusoidal_field: el ejemplo del script MATLAB (u = 2.5 sin(2 pi X / 64)).
"""
import numpy as np
from numpy.polynomial import legendre as L

from .speckle import pixel_grid


def _norm_coords(N, M, isotropic=True):
    X, Y = pixel_grid(N, M)
    if isotropic:
        s = max(N, M) / 2.0
        return (X - N / 2) / s, (Y - M / 2) / s
    return (X - N / 2) / (N / 2), (Y - M / 2) / (M / 2)


def poly_terms(degree):
    """Exponentes (i, j) de todos los monomios x^i y^j con i + j <= degree."""
    return [(i, d - i) for d in range(degree + 1) for i in range(d, -1, -1)]


def polynomial_field(N, M, degree, A=None, A_range=(0.5, 5.0), basis="monomial",
                     isotropic=True, rng=None, return_coeffs=False):
    """Campo polinómico aleatorio de grado `degree`.

    u(x,y) = sum_{i+j<=n} a_ij B_i(xi) B_j(eta),  v igual con b_ij,
    a_ij, b_ij ~ N(0, 1); B = monomio (xi^i) o Legendre P_i(xi).
    Coordenadas normalizadas centradas: xi = (X - N/2)/s, eta = (Y - M/2)/s,
    con s = max(N, M)/2 si isotropic (misma escala física en x e y;
    en una imagen 200x100 => xi en [-1, 1], eta en [-0.5, 0.5]).
    Después se reescala todo el campo para que max |d| = A, A ~ U(A_range).
    """
    rng = np.random.default_rng(rng)
    xi, eta = _norm_coords(N, M, isotropic)
    terms = poly_terms(degree)
    a = rng.standard_normal(len(terms))
    b = rng.standard_normal(len(terms))
    u = np.zeros_like(xi)
    v = np.zeros_like(xi)
    for (i, j), ai, bi in zip(terms, a, b):
        if basis == "monomial":
            t = xi ** i * eta ** j
        elif basis == "legendre":
            t = L.legval(xi, np.eye(degree + 1)[i]) * L.legval(eta, np.eye(degree + 1)[j])
        else:
            raise ValueError(basis)
        u += ai * t
        v += bi * t
    if A is None:
        A = rng.uniform(*A_range)
    mag = np.sqrt(u ** 2 + v ** 2).max()
    if mag > 0:
        u *= A / mag
        v *= A / mag
    if return_coeffs:
        return u, v, terms, a * A / mag, b * A / mag
    return u, v


def spline_field_dictr(N, M, grid_size=36, miu=0.0, sigma=2.5, rng=None):
    """Port de DICtr/datasets/generate_deform.py (generadores v1..v7).

    Nodos cada `grid_size` px con desplazamiento ~ N(miu, sigma) e
    interpolación spline bicúbica. Devuelve (u, v) = (canal 0, canal 1).
    """
    from scipy.interpolate import RectBivariateSpline

    rng = np.random.default_rng(rng)
    # El código original necesita >= 4 nodos por eje (spline cúbica). En imágenes
    # poco altas (p.ej. 100 px con rejilla de 60) falla, así que generamos sobre
    # un cuadrado de lado max(N, M) y recortamos el centro (misma estadística).
    S = max(N, M)
    if (N, M) != (S, S):
        u, v = spline_field_dictr(S, S, grid_size, miu, sigma, rng)
        r0, c0 = (S - M) // 2, (S - N) // 2
        return u[r0:r0 + M, c0:c0 + N], v[r0:r0 + M, c0:c0 + N]
    width, height = N, M
    row = int(np.floor(height / grid_size)) + 1
    col = int(np.floor(width / grid_size)) + 1
    g = rng.standard_normal((row + 1, col + 1, 2)) * sigma + miu
    ys = np.arange(0, row + 1)
    xs = np.arange(0, col + 1)
    gap = 1 / grid_size
    yy = np.arange(0, row - gap + gap / 1000, gap)
    xx = np.arange(0, col - gap + gap / 1000, gap)
    bRow = int(np.floor((row * grid_size - height) / 2))
    bCol = int(np.floor((col * grid_size - width) / 2))
    out = []
    for c in range(2):
        s = RectBivariateSpline(ys, xs, g[:, :, c], kx=3, ky=3)
        out.append(s(yy, xx)[bRow:bRow + height, bCol:bCol + width])
    return out[0], out[1]


def sinusoidal_field(N, M, amp=2.5, period=64.0):
    X, _ = pixel_grid(N, M)
    return amp * np.sin(2 * np.pi * X / period), np.zeros_like(X)
