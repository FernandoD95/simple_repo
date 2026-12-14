"""Métricas de campos de desplazamiento y de imágenes de speckle.

Las definiciones de rugosidad, det(J) y deformación total siguen
DICtr/datasets/metrics_deformation.py para que los números sean comparables.
"""
import numpy as np


def field_gradients(u, v):
    uy, ux = np.gradient(u)  # np.gradient devuelve (d/dfila, d/dcol) = (d/dy, d/dx)
    vy, vx = np.gradient(v)
    return ux, uy, vx, vy


def deformation_metrics(u, v, crop=0):
    """Métricas escalares de un campo (u, v). crop: píxeles a descartar en el borde."""
    ux, uy, vx, vy = field_gradients(u, v)
    sl = (slice(crop, -crop or None), slice(crop, -crop or None))
    detJ = ((1 + ux) * (1 + vy) - uy * vx)[sl]
    exx, eyy, exy = ux[sl], vy[sl], 0.5 * (uy + vx)[sl]
    w = 0.5 * (vx - uy)[sl]
    total = np.sqrt(exx ** 2 + eyy ** 2 + 2 * exy ** 2)
    # Derivadas segundas (rugosidad, misma definición que DICtr)
    sec = []
    for g in (ux, uy, vx, vy):
        gy, gx = np.gradient(g)
        sec += [gx, gy]
    rough = np.sqrt(sum(s ** 2 for s in sec))[sl]
    d = np.sqrt(u ** 2 + v ** 2)[sl]
    gx2 = np.mean(ux[sl] ** 2 + vx[sl] ** 2)
    gy2 = np.mean(uy[sl] ** 2 + vy[sl] ** 2)
    return {
        "max_disp": d.max(),
        "mean_disp": d.mean(),
        "mean_u": u[sl].mean(),
        "mean_v": v[sl].mean(),
        # fracción de la "energía" de desplazamiento que es traslación rígida
        "transl_frac": (u[sl].mean() ** 2 + v[sl].mean() ** 2) / np.mean(d ** 2),
        "min_detJ": detJ.min(),
        "max_detJ": detJ.max(),
        "frac_detJ_le0": np.mean(detJ <= 0),
        "max_total_strain": total.max(),
        "mean_total_strain": total.mean(),
        "max_abs_rot": np.abs(w).max(),
        # Relación rotación / deformación (media cuadrática)
        "rot_to_strain": np.sqrt(np.mean(w ** 2)) / (np.sqrt(np.mean(total ** 2)) + 1e-12),
        "mean_roughness": rough.mean(),
        "max_roughness": rough.max(),
        # Anisotropía de gradientes: variación a lo largo de x frente a y
        "grad_x_over_y": np.sqrt(gx2 / (gy2 + 1e-18)),
        "e_xx_rms": np.sqrt(np.mean(exx ** 2)),
        "e_yy_rms": np.sqrt(np.mean(eyy ** 2)),
        "e_xy_rms": np.sqrt(np.mean(exy ** 2)),
    }


def detJ_map(u, v):
    ux, uy, vx, vy = field_gradients(u, v)
    return (1 + ux) * (1 + vy) - uy * vx


def acf_radius(img, level=0.5):
    """Radio (px) al que la autocorrelación normalizada cae a `level` (media de x e y)."""
    f = img - img.mean()
    F = np.fft.fft2(f, s=(2 * f.shape[0], 2 * f.shape[1]))
    ac = np.real(np.fft.ifft2(np.abs(F) ** 2))
    ac /= ac[0, 0]
    radii = []
    for prof in (ac[0, : f.shape[1]], ac[: f.shape[0], 0]):
        idx = np.argmax(prof < level)
        if idx == 0:
            radii.append(np.nan)
            continue
        # interpolación lineal entre idx-1 e idx
        p0, p1 = prof[idx - 1], prof[idx]
        radii.append(idx - 1 + (p0 - level) / (p0 - p1))
    return float(np.nanmean(radii))


def image_metrics(img, sat_level=1.0):
    gy, gx = np.gradient(img)
    gm = np.sqrt(gx ** 2 + gy ** 2)
    return {
        "mean_I": img.mean(),
        "std_I": img.std(),
        "max_I": img.max(),
        "frac_sat": np.mean(img > sat_level),  # se saturaría al pasar a 8 bits con a=1 -> 255
        "frac_dark": np.mean(img < 0.05 * sat_level),
        "MIG": gm.mean(),  # Mean Intensity Gradient (Pan et al., 2010)
        "MIG_norm": gm.mean() / (img.std() + 1e-12),
        "acf_r50": acf_radius(img, 0.5),
        "entropy_8bit": _entropy_8bit(img, sat_level),
    }


def _entropy_8bit(img, sat_level):
    q = np.clip(np.round(img / sat_level * 255), 0, 255).astype(int)
    p = np.bincount(q.ravel(), minlength=256) / q.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def border_profile(img, max_d=None):
    """Intensidad media en función de la distancia al borde (px)."""
    M, N = img.shape
    i, j = np.indices(img.shape)
    dist = np.minimum.reduce([i, j, M - 1 - i, N - 1 - j])
    max_d = max_d or dist.max()
    return np.array([img[dist == d].mean() for d in range(max_d + 1)])
