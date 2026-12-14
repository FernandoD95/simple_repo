"""Análisis de los desplazamientos del generador Dataset_V11y12 (port en v12.py).

Uso:  python -m speckle_dataset.v12_analysis [--n 400] [--out reports/v12]
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import v12  # noqa: E402
from .analyze import CAT, GRID, INK, INK2  # noqa: E402,F401  (estilo común)
from .displacements import spline_field_dictr  # noqa: E402
from .field_metrics import rigid_fit, shape_metrics, strain_mag  # noqa: E402

N = M = 134


def sampler(ds, var):
    d = v12.maximum_displacement(ds, extra=var.additive)
    t = (slice(d, -d), slice(d, -d))

    def f(rng):
        _, _, _, _, u, v = v12.displacement_field(ds, d, rng, var)
        return u[t], v[t]
    return f


def spline_sampler(rng):
    return spline_field_dictr(N, M, grid_size=rng.choice([24, 36, 48, 60]), sigma=rng.choice([0.5, 2.5]), rng=rng)


def configs():
    """(nombre corto, etiqueta, sampler)"""
    out = []
    for D in range(1, 7):
        out.append((f"orig_D{D}", f"Original D={D}", sampler(v12.DispStrain(D=D), v12.Variant())))
    ds, var, _ = v12.preset("solo_constantes")
    out.append(("constantes", "Solo constantes", sampler(ds, var)))
    ds, var, _ = v12.preset("propuesta")
    for D in (2, 3, 4, 5):
        ds_d = v12.DispStrain(D=D, lambda_max=ds.lambda_max, alpha_max=ds.alpha_max)
        out.append((f"prop_D{D}", f"Propuesta D={D}", sampler(ds_d, var)))
    out.append(("propuesta", "Propuesta (D∈2–5)", sampler(ds, var)))
    out.append(("spline", "Spline DICtr v7", spline_sampler))
    return out


def savefig(fig, out, name):
    p = os.path.join(out, name)
    fig.savefig(p, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("  ->", p)


def draw_mesh(ax, fields, mag, step=17, normalize=False, title="", single_color=None):
    Y, X = np.mgrid[0:M, 0:N] + 0.5
    rows = np.r_[np.arange(0, M, step), M - 1]
    cols = np.r_[np.arange(0, N, step), N - 1]
    for r in rows:
        ax.plot(X[r], Y[r], color="#c2c2c2", lw=0.6)
    for c in cols:
        ax.plot(X[:, c], Y[:, c], color="#c2c2c2", lw=0.6)
    lim = 4
    for s, (u, v) in enumerate(fields):
        if normalize:
            sc = 1 / max(np.hypot(u, v).max(), 1e-12)
            u, v = u * sc, v * sc
        xd, yd = X + mag * u, Y + mag * v
        lim = max(lim, np.abs(mag * u).max(), np.abs(mag * v).max())
        col = single_color or CAT[s % len(CAT)]
        for r in rows:
            ax.plot(xd[r], yd[r], color=col, lw=0.8, alpha=0.85)
        for c in cols:
            ax.plot(xd[:, c], yd[:, c], color=col, lw=0.8, alpha=0.85)
    ax.set_aspect("equal")
    ax.set_xlim(-lim - 2, N + lim + 2)
    ax.set_ylim(M + lim + 2, -lim - 2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)


def fig_meshes(out, cfgs, keys, fname, suptitle, rng, n=8):
    sel = [c for c in cfgs if c[0] in keys]
    fig, axes = plt.subplots(3, len(sel), figsize=(3.0 * len(sel), 10.5))
    for j, (k, lab, f) in enumerate(sel):
        fields = [f(rng) for _ in range(n)]
        draw_mesh(axes[0, j], fields, mag=4, title=f"{lab}\ncampo completo ×4")
        nonrigid = []
        for u, v in fields:
            ur, vr = rigid_fit(u, v)
            nonrigid.append((u - ur, v - vr))
        draw_mesh(axes[1, j], nonrigid, mag=8, normalize=True,
                  title="sin traslación ni rotación\n(cada muestra normalizada a 1 px, ×8)")
        draw_mesh(axes[2, j], nonrigid[:1], mag=10, step=9, normalize=True, single_color=INK,
                  title="UNA muestra, sin parte rígida\n(normalizada a 1 px, ×10)")
    fig.suptitle(suptitle, y=1.0)
    fig.tight_layout(h_pad=2.0)
    savefig(fig, out, fname)


def collect(cfgs, rng, n):
    stats, maps = {}, {}
    for k, lab, f in cfgs:
        rows, acc = [], np.zeros((M, N))
        for _ in range(n):
            u, v = f(rng)
            rows.append(shape_metrics(u, v))
            e = strain_mag(u, v)
            acc += (e / (np.sqrt(np.mean(e ** 2)) + 1e-30)) ** 2
        stats[k] = {m: np.array([r[m] for r in rows]) for m in rows[0]}
        maps[k] = np.sqrt(acc / n)
        print(f"  {lab}: {n}")
    return stats, maps


def fig_centre(out, cfgs, stats, maps):
    keys = ["orig_D1", "orig_D3", "orig_D6", "constantes", "propuesta", "spline"]
    lab = dict((c[0], c[1]) for c in cfgs)
    fig, axes = plt.subplots(1, len(keys) + 1, figsize=(3.1 * (len(keys) + 1), 3.6),
                             gridspec_kw=dict(width_ratios=[1] * len(keys) + [1.5]))
    for ax, k in zip(axes, keys):
        h = ax.imshow(maps[k], cmap="Blues", vmin=0, vmax=2.0)
        ax.set_title(lab[k], fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(h, ax=axes[len(keys) - 1], fraction=0.046, label="RMS deformación / RMS global")
    ax = axes[-1]
    Ds = np.arange(1, 7)
    for (pref, name, c) in [("orig_D", "Original", CAT[1]), ("prop_D", "Propuesta", CAT[0])]:
        ks = [f"{pref}{D}" for D in Ds if f"{pref}{D}" in stats]
        dd = [int(k[-1]) for k in ks]
        ax.plot(dd, [np.median(stats[k]["strain_rms"]) for k in ks], "-o", color=c, lw=2, ms=5, label=name)
    ax.axhline(np.median(stats["spline"]["strain_rms"]), color=INK2, ls="--", lw=1)
    ax.text(1, np.median(stats["spline"]["strain_rms"]) * 1.08, "spline DICtr", color=INK2, fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("grado D")
    ax.set_title("RMS de la deformación (mediana)", fontsize=9)
    ax.legend(frameon=False)
    ax.grid(color=GRID, lw=0.6)
    fig.suptitle("Dónde se deforma la imagen: mapa medio de la deformación relativa (1 = media de la imagen)", y=1.03)
    fig.tight_layout()
    savefig(fig, out, "fig10_centro_estatico.png")


def fig_box(out, cfgs, stats):
    keys = [c[0] for c in cfgs]
    labels = [c[1].replace("Original ", "O ").replace("Propuesta ", "P ").replace("Solo constantes", "const.")
              .replace("Spline DICtr v7", "spline").replace("P (D∈2–5)", "P mix") for c in cfgs]
    colors = [CAT[1]] * 6 + [CAT[3]] + [CAT[0]] * 5 + [CAT[2]]
    panels = [("rigid_frac", "fracción rígida de |d|² (traslación+rotación)", False,
               "fracción (0–1)"),
              ("nonaffine_frac", "fracción NO afín (lo 'raro')", False, "fracción (0–1)"),
              ("strain_rms", "RMS deformación", True, "deformación (adim.)"),
              ("centre_edge_strain", "deformación centro / borde", False, "cociente (1 = igual)"),
              ("stretch_to_shear", "estiramiento / cizalla", True, "cociente (1 = igual)"),
              ("min_detJ", "min det J", False, "det J (1 = sin cambio de área)"),
              ("max_disp", "max |d| (px)", False, "px"),
              ("mean_roughness", "rugosidad media (1/px)", True, "1/px")]
    fig, axes = plt.subplots(4, 2, figsize=(15, 13))
    for ax, (k, t, lg, yl) in zip(axes.ravel(), panels):
        bp = ax.boxplot([stats[c][k] for c in keys], widths=0.6, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1.2))
        for p, c in zip(bp["boxes"], colors):
            p.set_facecolor(c)
            p.set_alpha(0.8)
            p.set_edgecolor("white")
        ax.set_xticks(range(1, len(keys) + 1))
        ax.set_xticklabels(labels, fontsize=7, rotation=30)
        if lg:
            ax.set_yscale("log")
        ax.set_title(t, fontsize=9)
        ax.set_ylabel(yl)
        ax.grid(axis="y", color=GRID, lw=0.6)
    fig.text(0.5, -0.01, "Cada caja = distribución sobre 400 campos aleatorios de esa configuración "
             "(caja p25–p75, raya = mediana, bigotes = 1.5·IQR)", ha="center", color=INK2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.8) for c in (CAT[1], CAT[3], CAT[0], CAT[2])]
    fig.legend(handles, ["Original (V12, D=1..6)", "Solo constantes", "Propuesta (D=2..5 y mezcla)", "Spline DICtr v7"],
               loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    savefig(fig, out, "fig11_metricas_por_configuracion.png")


def fig_examples(out, rng):
    """Muestras completas (imágenes + campos) con el preset propuesto."""
    ds, var, mm = v12.preset("propuesta")
    fig, axes = plt.subplots(3, 5, figsize=(17, 10.5))
    for i in range(3):
        s = v12.generate_sample(ds, rng=rng, variant=var, minmax_ref=mm)
        lim = np.abs(np.r_[s["u"].ravel(), s["v"].ravel()]).max()
        J = s["strain"]["J"]
        for j, (img, t, kw) in enumerate([
                (s["ref"], "I_ref", dict(cmap="gray")), (s["defo"], "I_def", dict(cmap="gray")),
                (s["u"], "u (px)", dict(cmap="RdBu_r", vmin=-lim, vmax=lim)),
                (s["v"], "v (px)", dict(cmap="RdBu_r", vmin=-lim, vmax=lim)),
                (J, "det J", dict(cmap="RdBu_r", vmin=2 - J.max() if J.max() > 1 else J.min(),
                                  vmax=max(J.max(), 2 - J.min())))]):
            h = axes[i, j].imshow(img, **kw)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if j >= 2:
                fig.colorbar(h, ax=axes[i, j], fraction=0.046)
            if i == 0:
                axes[i, j].set_title(t)
    fig.suptitle("Muestras completas con la configuración propuesta (134×134)", y=1.0)
    fig.tight_layout()
    savefig(fig, out, "fig12_ejemplos_propuesta.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", default="reports/v12")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    cfgs = configs()
    print("mallas")
    fig_meshes(a.out, cfgs, [f"orig_D{D}" for D in range(1, 7)], "fig08_mallas_original.png",
               "Generador V12 ORIGINAL (constantes del script) — 8 muestras por grado", rng)
    fig_meshes(a.out, cfgs, ["constantes", "prop_D2", "prop_D3", "prop_D4", "prop_D5", "spline"],
               "fig09_mallas_propuesta.png",
               "Solo constantes, propuesta por grado y spline DICtr (referencia de 'muy raro')", rng)
    print("estadísticas")
    stats, maps = collect(cfgs, rng, a.n)
    fig_centre(a.out, cfgs, stats, maps)
    fig_box(a.out, cfgs, stats)
    print("ejemplos")
    fig_examples(a.out, rng)
    keys = ["max_disp", "rigid_frac", "nonaffine_frac", "strain_rms", "max_total_strain",
            "centre_edge_strain", "centre_nonaffine_density", "stretch_to_shear", "min_detJ",
            "mean_roughness", "max_nonaffine"]
    p = os.path.join(a.out, "stats_v12.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config"] + [f"{k}_{q}" for k in keys for q in ("p05", "med", "p95")])
        for k, lab, _ in cfgs:
            w.writerow([lab] + [f"{np.percentile(stats[k][m], q):.4g}" for m in keys for q in (5, 50, 95)])
    print("  ->", p)


if __name__ == "__main__":
    main()
