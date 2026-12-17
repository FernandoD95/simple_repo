"""Port a Python del generador MATLAB Dataset_V11y12 (Generate_Dataset_Test_V12.m).

Equivalencias:
    Random_Polynomial.m        -> random_polynomial
    MaximumDisplacement.m      -> maximum_displacement
    DisplacementStrainMask.m   -> displacement_strain_mask
    DropledSpeckleImage.m      -> dropled_speckle_image
    warp_sp5.m                 -> warp_sp5   (B-spline quíntico, borde en espejo)
    add_noise.m                -> add_noise
    mask_immigrating/emigrating.m
    Generate_Dataset_Test_V12  -> generate_sample

Con `variant=None` (por defecto) el resultado es el del código MATLAB.
`variant` activa correcciones opcionales del modelo de desplazamiento (ver
`displacement_strain_mask`); sirven para comparar, no cambian el código original.

Convención de ejes: arrays (M filas = y, N columnas = x), como MATLAB.
"""
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage


# ----------------------------------------------------------------- configuración
@dataclass
class DispStrain:
    size: tuple = (134, 134)          # (N, M)
    lambda_max: float = 0.01          # estiramiento máximo
    alpha_max: float = 0.1            # ángulo de cizalla máximo (rad)
    D: object = 2                     # grado del polinomio (int, o lista -> se sortea uno por muestra)
    DC_max: tuple = None              # fluctuación del centro de rotación (px); None -> round(N/2, M/2)
    c_max: float = None               # desplazamiento máximo por rotación rígida (px); None -> round(1.5 N/100)
    t_max: float = None               # traslación máxima (px); None -> round(1.5 N/100)

    def __post_init__(self):
        N, M = self.size
        if self.DC_max is None:
            self.DC_max = (round(N / 2), round(M / 2))
        if self.c_max is None:
            self.c_max = round(1.5 * N / 100)
        if self.t_max is None:
            self.t_max = round(1.5 * N / 100)


@dataclass
class Speckle:
    mu: tuple = (0.5, 0.7)      # radio medio (px)
    beta: tuple = (0.8, 1.0)    # desenfoque gaussiano (px)
    kappa: float = 0.32         # factor de cubrimiento
    zeta: tuple = (0.7, 1.0)    # contraste


@dataclass
class Noise:
    gaussian_std: float = 2.5


@dataclass
class Variant:
    """Correcciones opcionales (todas False = código original).

    centered_poly: el origen del polinomio es un punto aleatorio de toda la imagen
        (Xc = X - X0 - r*N/2). En el original Xc = X - r*N/2, así que el origen
        cae en [-N/2, N/2] medido desde la esquina superior izquierda (nunca en la
        mitad derecha/inferior).
    poly_norm: 'M' (original, divide por el nº de términos), 'sqrtM' o 'max'
        (normaliza P para que max|P| = 1 en la imagen).
    basis: 'monomial' (original) o 'chebyshev' (T_k: variación repartida por toda la imagen).
    additive: amplitud (px) de un término polinómico de desplazamiento puro
        u += A*Pu, v += A*Pv, que NO se anula en el centro. 0 = original.
    """
    centered_poly: bool = False
    poly_norm: str = "M"
    additive: float = 0.0
    basis: str = "monomial"


# ----------------------------------------------------------------- polinomio
def poly_n_terms(D):
    return (D + 1) * (D + 2) // 2


def random_polynomial(D, Xmax, Ymax, X, Y, rng, norm="M", basis="monomial"):
    """Random_Polynomial.m: P = (1/M) * sum q_ij U^i V^j, q ~ U(-1, 1); D == 0 -> P = 1.

    basis='chebyshev' sustituye U^k por T_k(U) = cos(k acos U) (oscila en todo
    [-1, 1] en vez de concentrarse en |U| -> 1)."""
    if D == 0:
        return np.ones_like(X)
    Mt = poly_n_terms(D)
    U = X / Xmax
    V = Y / Ymax
    if basis == "monomial":
        bu = lambda k: U ** k  # noqa: E731
        bv = lambda k: V ** k  # noqa: E731
    elif basis == "chebyshev":
        Uc, Vc = np.arccos(np.clip(U, -1, 1)), np.arccos(np.clip(V, -1, 1))
        bu = lambda k: np.cos(k * Uc)  # noqa: E731
        bv = lambda k: np.cos(k * Vc)  # noqa: E731
    else:
        raise ValueError(basis)
    q = 2 * rng.random(Mt) - 1
    s = q[0] + np.zeros_like(X)
    idx = 1
    for k in range(1, D + 1):
        s = s + q[idx] * bu(k) + q[idx + 1] * bv(k)
        idx += 2
        for j in range(1, k):
            s = s + q[idx] * bu(k - j) * bv(j)
            idx += 1
    if norm == "M":
        return s / Mt
    if norm == "sqrtM":
        return s / np.sqrt(Mt)
    if norm == "max":
        return s / np.abs(s).max()
    raise ValueError(norm)


def pixel_grid(N, M):
    return np.meshgrid(np.arange(0.5, N), np.arange(0.5, M))


# ----------------------------------------------------------------- d_max
def maximum_displacement(ds: DispStrain, extra=0.0):
    N, M = ds.size
    X, Y = pixel_grid(N, M)
    Xver = np.array([X[0, 0], X[0, -1], X[-1, -1], X[-1, 0]])
    Yver = np.array([Y[0, 0], Y[0, -1], Y[-1, -1], Y[-1, 0]])
    kx = ky = 1 + ds.lambda_max
    a = ds.alpha_max
    Xtheta = N / 2 - ds.DC_max[0]
    Ytheta = M / 2 - ds.DC_max[1]
    Xs = kx * np.cos(a) * Xver + ky * np.sin(a) * Yver
    Ys = kx * np.sin(a) * Xver + ky * np.cos(a) * Yver
    rho = np.max(np.sqrt((Xs - N / 2) ** 2 + (Ys - M / 2) ** 2))
    th = 2 * np.arcsin(ds.c_max / (2 * rho))
    R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    P = R @ np.vstack([Xs - Xtheta, Ys - Ytheta]) + np.array([[Xtheta + ds.t_max], [Ytheta + ds.t_max]])
    d = max(np.ceil(P[0] - Xver).max(), np.ceil(P[1] - Yver).max())
    return int(d + np.ceil(extra))


# ----------------------------------------------------------------- desplazamientos
def displacement_field(ds: DispStrain, d_max, rng, variant: Variant = None, r=None, return_parts=False):
    """Núcleo de DisplacementStrainMask.m: devuelve (X, Y, x, y, u, v) en la imagen aumentada."""
    variant = variant or Variant()
    N, M = ds.size[0] + 2 * d_max, ds.size[1] + 2 * d_max
    X, Y = pixel_grid(N, M)
    if r is None:
        r = 2 * rng.random(11) - 1
    X0, Y0 = N / 2, M / 2
    if variant.centered_poly:
        Xc = X - X0 - r[9] * N / 2
        Yc = Y - Y0 - r[10] * M / 2
        Xcmax, Ycmax = np.abs(Xc).max(), np.abs(Yc).max()
    else:
        Xc = X - r[9] * N / 2
        Yc = Y - r[10] * M / 2
        Xcmax, Ycmax = Xc.max(), Yc.max()
    D = int(rng.choice(ds.D)) if np.ndim(ds.D) else ds.D
    rp = lambda: random_polynomial(D, Xcmax, Ycmax, Xc, Yc, rng, variant.poly_norm, variant.basis)  # noqa: E731
    kx = 1 + ds.lambda_max * r[0] * rp()
    ky = 1 + ds.lambda_max * r[1] * rp()
    axy = ds.alpha_max * r[2] * rp()
    ayx = ds.alpha_max * r[3] * rp()
    Xth = X0 + ds.DC_max[0] * r[4]
    Yth = Y0 + ds.DC_max[1] * r[5]
    Xver = np.array([X[0, 0], X[0, -1], X[-1, -1], X[-1, 0]])
    Yver = np.array([Y[0, 0], Y[0, -1], Y[-1, -1], Y[-1, 0]])
    Xsv = kx.mean() * np.cos(axy.mean()) * Xver + ky.mean() * np.sin(ayx.mean()) * Yver
    Ysv = kx.mean() * np.sin(axy.mean()) * Xver + ky.mean() * np.cos(ayx.mean()) * Yver
    rho = np.max(np.sqrt((Xsv - N / 2) ** 2 + (Ysv - M / 2) ** 2))
    theta = 2 * np.arcsin(ds.c_max / (2 * rho)) * r[6]
    tx, ty = ds.t_max * r[7], ds.t_max * r[8]
    Xs = kx * np.cos(axy) * (X - X0) + ky * np.sin(ayx) * (Y - Y0) + N / 2
    Ys = kx * np.sin(axy) * (X - X0) + ky * np.cos(ayx) * (Y - Y0) + M / 2
    c, s = np.cos(theta), np.sin(theta)
    x = c * (Xs - Xth) + s * (Ys - Yth) + Xth + tx
    y = -s * (Xs - Xth) + c * (Ys - Yth) + Yth + ty
    if variant.additive:
        # término aditivo: polinomio de desplazamiento puro (no se anula en el centro)
        pu, pv = rp(), rp()
        sc = variant.additive * rng.random() / max(np.sqrt(pu ** 2 + pv ** 2).max(), 1e-12)
        x = x + sc * pu
        y = y + sc * pv
    u, v = x - X, y - Y
    if return_parts:
        return X, Y, x, y, u, v, dict(r=r, theta=theta, tx=tx, ty=ty)
    return X, Y, x, y, u, v


def strain_fields(u, v, x=None, y=None, rnd=8):
    """Green-Lagrange, J (de gradient) y deformaciones a partir de vectores entre píxeles."""
    uy, ux = np.gradient(u)  # MATLAB: [dx_u, dy_u] = gradient(u)
    vy, vx = np.gradient(v)
    F11, F12, F21, F22 = 1 + ux, uy, vx, 1 + vy
    J = F11 * F22 - F12 * F21
    GL_xx = 0.5 * (F11 ** 2 + F21 ** 2 - 1)
    GL_yy = 0.5 * (F12 ** 2 + F22 ** 2 - 1)
    GL_xy = 0.5 * (F11 * F12 + F21 * F22)
    out = dict(GL_xx=GL_xx, GL_yy=GL_yy, GL_xy=GL_xy, J=J)
    if x is not None:
        a1x, a1y = x[:-1, 1:] - x[:-1, :-1], y[:-1, 1:] - y[:-1, :-1]
        a2x, a2y = x[1:, :-1] - x[:-1, :-1], y[1:, :-1] - y[:-1, :-1]
        n1, n2 = np.hypot(a1x, a1y), np.hypot(a2x, a2y)
        sp = a1x * a2x + a1y * a2y
        ex, ey = n1 - 1, n2 - 1
        gxy = np.pi / 2 - np.arccos(np.clip(sp / (n1 * n2), -1, 1))
        A = 0.5 * (n1 ** 2 + n2 ** 2)
        B = 0.5 * (n1 ** 2 - n2 ** 2)
        C = n1 * n2 * np.sin(gxy)
        q = np.sqrt(B ** 2 + C ** 2)
        # Área del cuadrilátero desplazado (fórmula del lazo)
        x1, x2, x3, x4 = x[:-1, :-1], x[:-1, 1:], x[1:, 1:], x[1:, :-1]
        y1, y2, y3, y4 = y[:-1, :-1], y[:-1, 1:], y[1:, 1:], y[1:, :-1]
        area = 0.5 * np.abs((x1 * y2 + x2 * y3 + x3 * y4 + x4 * y1) - (y1 * x2 + y2 * x3 + y3 * x4 + y4 * x1))
        out.update(epsilon_x=ex, epsilon_y=ey, gamma_xy=gxy,
                   epsilon_max=np.sqrt(A + q) - 1, epsilon_min=np.sqrt(np.maximum(A - q, 0)) - 1,
                   gamma_max=np.arcsin(np.clip(q / (n1 * n2), -1, 1)),
                   phi_epsilon_max=0.5 * np.arctan2(gxy, ex - ey), A=area)
    if rnd is not None:
        for k in out:
            if k != "phi_epsilon_max":
                out[k] = np.round(out[k], rnd)
    return out


def mask_emigrating(X, Y, x, y, d_max):
    M, N = X.shape
    inside = (X > d_max) & (X < N - d_max + 1) & (Y > d_max) & (Y < M - d_max + 1)
    outside = (x < d_max + 1) | (x > N - d_max) | (y < d_max + 1) | (y > M - d_max)
    return ~(inside & outside)


def mask_immigrating(X, Y, x, y, d_max, radio=1):
    M, N = X.shape
    mask = np.ones((M, N), bool)
    out = ~((X > d_max) & (X < N - d_max + 1) & (Y > d_max) & (Y < M - d_max + 1))
    xi, yi = x[out], y[out]
    off = np.arange(-radio, radio + 2)
    dx, dy = np.meshgrid(off, off)
    n = (np.floor(xi)[:, None] + dx.ravel()[None]).ravel().astype(int)  # índices 1-based
    m = (np.floor(yi)[:, None] + dy.ravel()[None]).ravel().astype(int)
    ok = (m >= d_max + 1) & (n >= d_max + 1) & (m <= M - d_max) & (n <= N - d_max)
    mask[m[ok] - 1, n[ok] - 1] = False
    return mask


# ----------------------------------------------------------------- imagen
def _randi_tenths(lohi, rng):
    lo, hi = int(round(lohi[0] * 10)), int(round(lohi[1] * 10))
    return rng.integers(lo, hi + 1) / 10


def dropled_speckle_image(size, sp: Speckle, rng):
    """DropledSpeckleImage.m: modelo booleano de discos + desenfoque + contraste, uint8."""
    N, M = size
    mu = _randi_tenths(sp.mu, rng)
    beta = _randi_tenths(sp.beta, rng)
    zeta = _randi_tenths(sp.zeta, rng)
    Ne = rng.poisson(sp.kappa * N * M / (np.pi * mu ** 2))
    cx, cy = rng.random(Ne) * N, rng.random(Ne) * M
    rad = rng.exponential(mu, Ne)
    mask = np.zeros((M, N), bool)
    cols, rows = np.arange(1, N + 1), np.arange(1, M + 1)  # circles2mask: centros de píxel en 1..N
    for x0, y0, r0 in zip(cx, cy, rad):
        c0, c1 = max(int(np.floor(x0 - r0)), 1), min(int(np.ceil(x0 + r0)), N)
        r_0, r_1 = max(int(np.floor(y0 - r0)), 1), min(int(np.ceil(y0 + r0)), M)
        if c1 < c0 or r_1 < r_0:
            continue
        cc, rr = np.meshgrid(cols[c0 - 1:c1], rows[r_0 - 1:r_1])
        mask[r_0 - 1:r_1, c0 - 1:c1] |= (cc - x0) ** 2 + (rr - y0) ** 2 <= r0 ** 2
    I0 = 1.0 - mask
    # imgaussfilt: kernel 2*ceil(2*sigma)+1, borde 'replicate'
    Iblur = ndimage.gaussian_filter(I0, beta, mode="nearest", truncate=np.ceil(2 * beta) / beta)
    Ibin = 2 ** 7 + zeta * (Iblur - 0.5) * 2 ** 8
    img = np.clip(np.round(Ibin), 0, 255).astype(np.uint8)
    return img, dict(mu=mu, beta=beta, zeta=zeta, kappa_actual=mask.mean())


def warp_sp5(I, u, v):
    """J(p) = I(p + [u v]) con B-spline quíntico y espejo en los bordes (coordenadas recortadas)."""
    H, W = I.shape
    Xg, Yg = np.meshgrid(np.arange(W), np.arange(H))
    qx = np.clip(Xg + u, 0, W - 1)
    qy = np.clip(Yg + v, 0, H - 1)
    return ndimage.map_coordinates(I.astype(np.float64), [qy, qx], order=5, mode="mirror")


def add_noise(img, noise: Noise, rng):
    out = img.astype(np.float64) + noise.gaussian_std * rng.standard_normal(img.shape)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------- muestra completa
def generate_sample(ds: DispStrain, sp: Speckle = None, noise: Noise = None, rng=None,
                    variant: Variant = None, minmax_ref=True):
    """Equivale a una iteración del bucle de Generate_Dataset_Test_V12.m."""
    rng = np.random.default_rng(rng)
    sp, noise, variant = sp or Speckle(), noise or Noise(), variant or Variant()
    d = maximum_displacement(ds, extra=variant.additive)
    X, Y, x, y, u, v = displacement_field(ds, d, rng, variant)
    st = strain_fields(u, v, x, y)
    m_imm = mask_immigrating(X, Y, x, y, d)
    m_em = mask_emigrating(X, Y, x, y, d)
    Idef, sp_used = dropled_speckle_image((ds.size[0] + 2 * d, ds.size[1] + 2 * d), sp, rng)
    Iref = warp_sp5(Idef, u, v)
    if minmax_ref:  # como el original: estira I_ref a [0, 255] (I_def no)
        Iref = np.round((Iref - Iref.min()) * 255 / (Iref - Iref.min()).max())
    Iref = np.clip(Iref, 0, 255).astype(np.uint8)
    t = (slice(d, -d), slice(d, -d))
    t1 = (slice(d, -d + 1 if d > 1 else None), slice(d, -d + 1 if d > 1 else None))
    strain = {k: (st[k][t] if k in ("GL_xx", "GL_yy", "GL_xy", "J") else st[k][t1]) for k in st}
    return dict(
        ref=add_noise(Iref[t], noise, rng), defo=add_noise(Idef[t], noise, rng),
        u=u[t], v=v[t], strain=strain,
        mask=dict(collapsing=(st["J"] > 0)[t], emigrating=m_em[t], immigrating=m_imm[t]),
        speckle=sp_used, d_max=d,
        settings=dict(disp_strain=asdict(ds), speckle=asdict(sp), noise=asdict(noise), variant=asdict(variant)),
    )


# ----------------------------------------------------------------- presets
def preset(name, N=134, M=134):
    """'original' = Generate_Dataset_Test_V12.m tal cual.
    'propuesta' = constantes retocadas + correcciones del modelo (ver informe)."""
    if name == "original":
        return DispStrain(size=(N, M)), Variant(), True
    if name == "solo_constantes":
        # Lo mejor que se consigue sin tocar código: grado bajo y estiramiento = cizalla
        return DispStrain(size=(N, M), D=(1, 2), lambda_max=0.15, alpha_max=0.15), Variant(), True
    if name == "propuesta_parametros":
        # Constantes de la propuesta con el código original (sin cambios de código)
        return DispStrain(size=(N, M), D=(2, 3, 4, 5), lambda_max=0.05, alpha_max=0.05), Variant(), True
    # Cada cambio de código por separado, con los parámetros de la propuesta
    single = {"cambio_a_norm_max": Variant(poly_norm="max"),
              "cambio_b_chebyshev": Variant(basis="chebyshev"),
              "cambio_c_centrado": Variant(centered_poly=True),
              "cambio_d_aditivo": Variant(additive=8.0)}
    if name in single:
        return DispStrain(size=(N, M), D=(2, 3, 4, 5), lambda_max=0.05, alpha_max=0.05), single[name], True
    if name == "original_norm_aditivo":
        # Parámetros y código originales + poly_norm="max" + término aditivo (8 px)
        return DispStrain(size=(N, M)), Variant(poly_norm="max", additive=8.0), True
    if name == "propuesta":
        return (DispStrain(size=(N, M), D=(2, 3, 4, 5), lambda_max=0.05, alpha_max=0.05),
                Variant(centered_poly=True, poly_norm="max", basis="chebyshev", additive=8.0), False)
    raise ValueError(name)
