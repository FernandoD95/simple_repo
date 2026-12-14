"""Análisis del dataset sintético speckle gaussiano + desplazamientos.

Uso:  python -m speckle_dataset.analyze [--n 2000] [--out reports]
Genera figuras en <out>/figs y tablas en <out>/stats_*.csv.
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .displacements import polynomial_field, sinusoidal_field, spline_field_dictr  # noqa: E402
from .metrics import (border_profile, deformation_metrics, detJ_map,  # noqa: E402
                      image_metrics)
from .speckle import gaussian_speckle_function, make_gparam, pixel_grid  # noqa: E402

# Paleta categórica de referencia (orden fijo)
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9,
})

N, M = 200, 100          # tamaño de imagen del script MATLAB
DEGREES = [1, 2, 3, 4, 5]
SPLINE_GRIDS = [24, 36, 48, 60]   # DICtr v7
SPLINE_SIGMAS = [0.5, 2.5]        # DICtr v7: mitad pequeños, mitad grandes


def generators():
    """Lista (nombre, función(rng, A) -> (u, v)). A=None => amplitud 'natural' del generador."""
    gens = [(f"Polinomio grado {d}", (lambda d: lambda rng, A=None:
             polynomial_field(N, M, d, A=A, rng=rng))(d)) for d in DEGREES]

    def spline(rng, A=None):
        u, v = spline_field_dictr(N, M, grid_size=rng.choice(SPLINE_GRIDS),
                                  sigma=rng.choice(SPLINE_SIGMAS), rng=rng)
        if A is not None:
            s = A / np.sqrt(u ** 2 + v ** 2).max()
            u, v = u * s, v * s
        return u, v

    gens.append(("Spline DICtr v7", spline))
    return gens


def savefig(fig, out, name):
    p = os.path.join(out, "figs", name)
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  ->", p)


# --------------------------------------------------------------------------- 1
def fig_script_example(out, rng):
    g = make_gparam(N, M, K=250, sigma=3, a=1, rng=rng)
    X, Y = pixel_grid(N, M)
    u, v = sinusoidal_field(N, M)
    I_cur = gaussian_speckle_function(X, Y, g)
    I_ref = gaussian_speckle_function(X + u, Y + v, g)
    fig, ax = plt.subplots(2, 2, figsize=(11, 5.2))
    for a, im, t in [(ax[0, 0], I_cur, "I_cur (imagen actual)"), (ax[0, 1], I_ref, "I_ref (referencia)")]:
        h = a.imshow(im, cmap="gray", extent=(0, N, M, 0))
        a.set_title(t)
        fig.colorbar(h, ax=a, fraction=0.025)
    h = ax[1, 0].imshow(u, cmap="RdBu_r", vmin=-2.5, vmax=2.5, extent=(0, N, M, 0))
    ax[1, 0].set_title("u(X,Y) = 2.5 sin(2πX/64)  [px]   (v = 0)")
    fig.colorbar(h, ax=ax[1, 0], fraction=0.025)
    d = I_ref - I_cur
    lim = np.abs(d).max()
    h = ax[1, 1].imshow(d, cmap="RdBu_r", vmin=-lim, vmax=lim, extent=(0, N, M, 0))
    ax[1, 1].set_title("I_ref − I_cur")
    fig.colorbar(h, ax=ax[1, 1], fraction=0.025)
    for a in ax.ravel():
        a.set_xlabel("x (px)")
        a.set_ylabel("y (px)")
    fig.suptitle("Ejemplo del script MATLAB: K=250 gaussianas, σ=3 px, a=1, imagen 200×100", y=1.0)
    savefig(fig, out, "fig01_ejemplo_script.png")


# --------------------------------------------------------------------------- 2
def fig_meshes(out, rng, n_samples=8, A=3.0, mag=5.0, step=20):
    gens = generators()
    fig, axes = plt.subplots(3, 2, figsize=(12, 9.5))
    X, Y = pixel_grid(N, M)
    rows = np.arange(0, M, step)
    cols = np.arange(0, N, step)
    rows = np.r_[rows, M - 1]
    cols = np.r_[cols, N - 1]
    for ax, (name, gen) in zip(axes.ravel(), gens):
        for r in rows:
            ax.plot(X[r, :], Y[r, :], color="#c2c2c2", lw=0.6, zorder=1)
        for c in cols:
            ax.plot(X[:, c], Y[:, c], color="#c2c2c2", lw=0.6, zorder=1)
        for s in range(n_samples):
            u, v = gen(rng, A)
            xd, yd = X + mag * u, Y + mag * v
            col = CAT[s % len(CAT)]
            for r in rows:
                ax.plot(xd[r, :], yd[r, :], color=col, lw=0.8, alpha=0.85, zorder=2)
            for c in cols:
                ax.plot(xd[:, c], yd[:, c], color=col, lw=0.8, alpha=0.85, zorder=2)
        ax.set_title(name)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xlim(-mag * A - 2, N + mag * A + 2)
        ax.set_ylim(M + mag * A + 2, -mag * A - 2)
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")
    fig.suptitle(f"{n_samples} campos aleatorios superpuestos por generador (cada color = una muestra). "
                 f"Normalizados a max|d| = {A:g} px y amplificados ×{mag:g}. Gris = malla sin deformar.",
                 y=1.0)
    fig.tight_layout()
    savefig(fig, out, "fig02_mallas_superpuestas.png")


# --------------------------------------------------------------------------- 3
def fig_gallery(out, rng, A=3.0):
    gens = generators()
    fig, axes = plt.subplots(len(gens), 4, figsize=(15, 2.0 * len(gens) + 0.6))
    for i, (name, gen) in enumerate(gens):
        u, v = gen(rng, A)
        dj = detJ_map(u, v)
        for j, (f, t, cm, lim) in enumerate([
                (u, "u (px)", "RdBu_r", A), (v, "v (px)", "RdBu_r", A),
                (np.sqrt(u ** 2 + v ** 2), "|d| (px)", "Blues", None),
                (dj - 1, "det J − 1", "RdBu_r", np.abs(dj - 1).max())]):
            ax = axes[i, j]
            if lim is None:
                h = ax.imshow(f, cmap=cm, vmin=0, extent=(0, N, M, 0))
            else:
                h = ax.imshow(f, cmap=cm, vmin=-lim, vmax=lim, extent=(0, N, M, 0))
            fig.colorbar(h, ax=ax, fraction=0.025)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(t)
            if j == 0:
                ax.set_ylabel(name, color=INK)
    fig.suptitle(f"Una muestra por generador (max|d| = {A:g} px)", y=1.0)
    fig.tight_layout()
    savefig(fig, out, "fig03_galeria_campos.png")


# --------------------------------------------------------------------------- 4
def collect(rng, n):
    """Métricas por muestra (amplitud natural: polinomio A~U(0.5,5) px; spline como DICtr v7)
    y acumuladores espaciales (con campos normalizados a max|d|=1)."""
    gens = generators()
    stats, spatial = {}, {}
    for name, gen in gens:
        rows = []
        acc_d = np.zeros((M, N))
        acc_e2 = np.zeros((M, N))
        argmax = np.zeros((M, N))
        for _ in range(n):
            u, v = gen(rng)
            rows.append(deformation_metrics(u, v))
            d = np.sqrt(u ** 2 + v ** 2)
            dn = d / d.max()
            acc_d += dn
            k = np.unravel_index(np.argmax(d), d.shape)
            argmax[k] += 1
            uy, ux = np.gradient(u / d.max())
            vy, vx = np.gradient(v / d.max())
            acc_e2 += ux ** 2 + vy ** 2 + 0.5 * (uy + vx) ** 2
        stats[name] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        spatial[name] = (acc_d / n, argmax, np.sqrt(acc_e2 / n))
        print(f"  {name}: {n} muestras")
    return stats, spatial


def fig_spatial_bias(out, spatial):
    names = list(spatial)
    fig, axes = plt.subplots(len(names), 3, figsize=(14, 2.0 * len(names) + 0.6))
    for i, nm in enumerate(names):
        md, am, es = spatial[nm]
        h = axes[i, 0].imshow(md, cmap="Blues", vmin=0, vmax=1, extent=(0, N, M, 0))
        fig.colorbar(h, ax=axes[i, 0], fraction=0.025)
        # posición del máximo: agregamos en bloques de 10x10 px
        blk = am.reshape(M // 10, 10, N // 10, 10).sum(axis=(1, 3))
        h = axes[i, 1].imshow(blk / blk.sum() * 100, cmap="Blues", extent=(0, N, M, 0))
        fig.colorbar(h, ax=axes[i, 1], fraction=0.025)
        h = axes[i, 2].imshow(es, cmap="Blues", vmin=0, extent=(0, N, M, 0))
        fig.colorbar(h, ax=axes[i, 2], fraction=0.025)
        axes[i, 0].set_ylabel(nm, color=INK)
        for a in axes[i]:
            a.set_xticks([])
            a.set_yticks([])
    axes[0, 0].set_title("E[ |d| / max|d| ]  (dónde hay desplazamiento)")
    axes[0, 1].set_title("% de muestras con el máximo |d| en cada bloque 10×10")
    axes[0, 2].set_title("RMS deformación (campo normalizado a max|d|=1)  [1/px]")
    fig.suptitle("Sesgo espacial: mapas promediados sobre todas las muestras", y=1.0)
    fig.tight_layout()
    savefig(fig, out, "fig04_sesgo_espacial.png")


def fig_distributions(out, stats):
    names = list(stats)
    panels = [
        ("max_disp", "max |d| (px)", False),
        ("max_total_strain", "max deformación total  √(εxx²+εyy²+2εxy²)", True),
        ("mean_roughness", "rugosidad media (‖∇²d‖, 1/px)", True),
        ("min_detJ", "min det J", False),
        ("rot_to_strain", "rotación RMS / deformación RMS", True),
        ("grad_x_over_y", "anisotropía: ‖∂d/∂x‖ / ‖∂d/∂y‖", True),
        ("transl_frac", "fracción de |d|² que es traslación media", False),
        ("e_xy_rms", "εxy RMS", True),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, (k, t, logy) in zip(axes.ravel(), panels):
        data = [stats[n][k] for n in names]
        if k == "mean_roughness":
            # el polinomio de grado 1 es afín: rugosidad = 0 (1e-16 numérico)
            data = [np.maximum(x, 1e-6) for x in data]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1.2))
        for patch, c in zip(bp["boxes"], CAT):
            patch.set_facecolor(c)
            patch.set_alpha(0.75)
            patch.set_edgecolor("white")
        ax.set_xticks(range(1, len(names) + 1))
        ax.set_xticklabels(["g1", "g2", "g3", "g4", "g5", "spline"])
        if logy:
            ax.set_yscale("log")
        ax.set_title(t, fontsize=9)
        ax.grid(axis="y", color=GRID, lw=0.6)
        if k == "mean_roughness":
            ax.text(1, 2e-6, "= 0 (afín)", ha="center", va="bottom", fontsize=8, color=INK2)
        if k == "min_detJ":
            ax.axhline(1, color="#c2c2c2", lw=0.8)
    fig.suptitle("Distribuciones por muestra (cajas p25–p75, bigotes 1.5·IQR). "
                 "g1..g5 = polinomio de grado n con A~U(0.5, 5) px; spline = DICtr v7 (σ∈{0.5, 2.5}, rejilla 24–60 px)",
                 y=1.0)
    fig.tight_layout()
    savefig(fig, out, "fig05_distribuciones_deformacion.png")


def fig_jacobian(out, rng, n=600):
    """det J: distribución de valores (pixel a pixel) y riesgo de plegado en función de A."""
    gens = generators()
    As = np.array([1, 2, 5, 10, 20, 40])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    for (name, gen), c in zip(gens, CAT):
        vals = []
        for _ in range(n // 3):
            u, v = gen(rng, 5.0)
            vals.append(detJ_map(u, v).ravel()[::7])
        vals = np.concatenate(vals)
        axes[0].hist(vals, bins=200, range=(0.7, 1.3), histtype="step", lw=1.4, color=c,
                     density=True, label=name)
        # riesgo de plegado: fracción de muestras con min detJ <= 0 a cada A
        frac = []
        for A in As:
            k = 0
            for _ in range(n // 6):
                u, v = gen(rng, float(A))
                k += detJ_map(u, v).min() <= 0
            frac.append(k / (n // 6) * 100)
        axes[1].plot(As, frac, "-o", color=c, lw=2, ms=5, label=name)
    axes[0].set_title("Valores de det J (píxel a píxel), max|d| = 5 px")
    axes[0].set_xlabel("det J")
    axes[0].set_ylabel("densidad")
    axes[0].legend(frameon=False)
    axes[1].set_xscale("log")
    axes[1].set_xticks(As)
    axes[1].set_xticklabels(As)
    axes[1].set_title("% de muestras con plegado (min det J ≤ 0)")
    axes[1].set_xlabel("max |d| (px)")
    axes[1].set_ylabel("%")
    for a in axes:
        a.grid(color=GRID, lw=0.6)
    fig.tight_layout()
    savefig(fig, out, "fig06_jacobiano.png")


def fig_basis(out, rng, n=1500):
    """Sesgo espacial monomios vs Legendre, escala isótropa vs por eje (grado 5)."""
    cfg = [("monomios, escala isótropa (actual)", dict(basis="monomial", isotropic=True)),
           ("monomios, escala por eje", dict(basis="monomial", isotropic=False)),
           ("Legendre, escala por eje", dict(basis="legendre", isotropic=False))]
    fig, axes = plt.subplots(2, 3, figsize=(14, 4.6))
    for j, deg in enumerate([3, 5]):
        for i, (t, kw) in enumerate(cfg):
            acc = np.zeros((M, N))
            ratios = []
            for _ in range(n):
                u, v = polynomial_field(N, M, deg, A=1.0, rng=rng, **kw)
                acc += np.sqrt(u ** 2 + v ** 2)
                ratios.append(deformation_metrics(u, v)["grad_x_over_y"])
            ax = axes[j, i]
            h = ax.imshow(acc / n, cmap="Blues", vmin=0, vmax=1, extent=(0, N, M, 0))
            fig.colorbar(h, ax=ax, fraction=0.025)
            ax.set_title(f"grado {deg}: {t}\nmediana ‖∂x‖/‖∂y‖ = {np.median(ratios):.2f}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("E[ |d| / max|d| ] según la base del polinomio", y=1.02)
    fig.tight_layout()
    savefig(fig, out, "fig07_base_polinomio.png")


# --------------------------------------------------------------------------- 5
def speckle_analysis(out, rng, n=200):
    X, Y = pixel_grid(N, M)
    rows = []
    prof0, prof_pad = [], []
    hist_vals = []
    for _ in range(n):
        g = make_gparam(N, M, K=250, sigma=3, a=1, rng=rng)
        I = gaussian_speckle_function(X, Y, g)
        rows.append(image_metrics(I))
        prof0.append(border_profile(I, 30))
        hist_vals.append(I.ravel()[::5])
        gp = make_gparam(N, M, K=250, sigma=3, a=1, pad=12, rng=rng)
        prof_pad.append(border_profile(gaussian_speckle_function(X, Y, gp), 30))
    img_stats = {k: np.array([r[k] for r in rows]) for k in rows[0]}

    # barrido K x sigma
    Ks = [100, 175, 250, 400, 600]
    Ss = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
    sweep = {k: np.zeros((len(Ss), len(Ks))) for k in ("mean_I", "MIG", "frac_sat", "acf_r50", "frac_dark")}
    for i, s in enumerate(Ss):
        for j, K in enumerate(Ks):
            acc = []
            for _ in range(8):
                g = make_gparam(N, M, K=K, sigma=s, a=1, pad=15, rng=rng)
                acc.append(image_metrics(gaussian_speckle_function(X, Y, g)))
            for k in sweep:
                sweep[k][i, j] = np.mean([a[k] for a in acc])

    fig = plt.figure(figsize=(16, 8.5))
    gs = fig.add_gridspec(2, 4)
    ax = fig.add_subplot(gs[0, 0])
    ax.hist(np.concatenate(hist_vals), bins=120, color=CAT[0], alpha=0.85)
    ax.axvline(1, color=INK2, lw=0.8, ls="--")
    ax.text(1.02, ax.get_ylim()[1] * 0.9, "a = 1\n(255 en 8 bits)", color=INK2, fontsize=8)
    ax.set_title("Histograma de intensidad (K=250, σ=3)")
    ax.set_xlabel("I")
    ax = fig.add_subplot(gs[0, 1])
    d = np.arange(31)
    ax.plot(d, np.mean(prof0, 0), "-o", ms=3, color=CAT[1], lw=2, label="centros en [0,N]×[0,M] (script)")
    ax.plot(d, np.mean(prof_pad, 0), "-o", ms=3, color=CAT[0], lw=2, label="centros con margen de 12 px")
    ax.set_title("Intensidad media vs distancia al borde")
    ax.set_xlabel("distancia al borde (px)")
    ax.set_ylabel("I media")
    ax.legend(frameon=False)
    ax.grid(color=GRID, lw=0.6)
    for j, (k, t) in enumerate([("MIG", "MIG (gradiente medio de intensidad)"),
                                ("acf_r50", "radio de autocorrelación al 50% (px)")]):
        ax = fig.add_subplot(gs[0, 2 + j])
        ax.hist(img_stats[k], bins=30, color=CAT[0], alpha=0.85)
        ax.set_title(f"{t}\nmedia {img_stats[k].mean():.3f}, sd {img_stats[k].std():.3f}")
    for j, (k, t, fmt) in enumerate([("mean_I", "I media", "{:.2f}"), ("MIG", "MIG", "{:.3f}"),
                                     ("frac_sat", "% píxeles con I > 1 (saturan)", "{:.0%}"),
                                     ("frac_dark", "% píxeles con I < 0.05 (fondo negro)", "{:.0%}")]):
        ax = fig.add_subplot(gs[1, j])
        h = ax.imshow(sweep[k], cmap="Blues", aspect="auto", origin="lower")
        lo, hi = sweep[k].min(), sweep[k].max()
        for (a, b), val in np.ndenumerate(sweep[k]):
            ax.text(b, a, fmt.format(val), ha="center", va="center", fontsize=7,
                    color="white" if (val - lo) / (hi - lo + 1e-12) > 0.55 else INK)
        ax.set_xticks(range(len(Ks)))
        ax.set_xticklabels(Ks)
        ax.set_yticks(range(len(Ss)))
        ax.set_yticklabels(Ss)
        ax.set_xlabel("K (nº gaussianas en 200×100)")
        ax.set_ylabel("σ (px)")
        ax.set_title(t)
        ax.add_patch(plt.Rectangle((Ks.index(250) - 0.5, Ss.index(3.0) - 0.5), 1, 1,
                                   fill=False, ec=CAT[7], lw=2))
    fig.suptitle("Speckle: textura de la imagen. Fila inferior: barrido K × σ (recuadro rojo = configuración actual)",
                 y=1.0)
    fig.tight_layout()
    savefig(fig, out, "fig08_speckle_textura.png")
    return img_stats, sweep, Ks, Ss


def write_csv(out, stats):
    keys = list(next(iter(stats.values())))
    p = os.path.join(out, "stats_deformacion.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generador", "metrica", "p05", "mediana", "p95", "media"])
        for n, d in stats.items():
            for k in keys:
                x = d[k]
                w.writerow([n, k, f"{np.percentile(x, 5):.4g}", f"{np.median(x):.4g}",
                            f"{np.percentile(x, 95):.4g}", f"{x.mean():.4g}"])
    print("  ->", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000, help="muestras por generador")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "figs"), exist_ok=True)
    rng = np.random.default_rng(a.seed)
    print("fig01");  fig_script_example(a.out, rng)
    print("fig02");  fig_meshes(a.out, rng)
    print("fig03");  fig_gallery(a.out, rng)
    print("stats");  stats, spatial = collect(rng, a.n)
    write_csv(a.out, stats)
    print("fig04");  fig_spatial_bias(a.out, spatial)
    print("fig05");  fig_distributions(a.out, stats)
    print("fig06");  fig_jacobian(a.out, rng)
    print("fig07");  fig_basis(a.out, rng)
    print("fig08");  img_stats, sweep, Ks, Ss = speckle_analysis(a.out, rng)
    p = os.path.join(a.out, "stats_speckle.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metrica", "media", "sd", "p05", "p95"])
        for k, x in img_stats.items():
            w.writerow([k, f"{x.mean():.4g}", f"{x.std():.4g}", f"{np.percentile(x, 5):.4g}",
                        f"{np.percentile(x, 95):.4g}"])
        w.writerow([])
        for k, arr in sweep.items():
            w.writerow([f"barrido {k}: filas sigma={Ss}, columnas K={Ks}"])
            for s, r in zip(Ss, arr):
                w.writerow([s] + [f"{x:.4g}" for x in r])
    print("  ->", p)


if __name__ == "__main__":
    main()
