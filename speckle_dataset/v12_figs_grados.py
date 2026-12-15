"""Figuras por grado del polinomio (D = 0, 1, 2, 5, 8, 10) con el generador V12.

Uso:  python -m speckle_dataset.v12_figs_grados [--preset original] [--out reports/v12]
  - fig13_mallas_grados_<preset>.png : 10 muestras superpuestas por grado (2 filas)
  - fig14_mapas_u_<preset>.png / fig15_mapas_v_<preset>.png : 5 muestras por grado (columnas = grado)
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import v12  # noqa: E402
from .field_metrics import rigid_fit  # noqa: E402
from .v12_analysis import draw_mesh, sampler, savefig  # noqa: E402

DEGREES = [0, 1, 2, 5, 8, 10]


def samplers(preset):
    ds, var, _ = v12.preset(preset)
    out = []
    for D in DEGREES:
        ds_d = v12.DispStrain(size=ds.size, D=D, lambda_max=ds.lambda_max, alpha_max=ds.alpha_max,
                              DC_max=ds.DC_max, c_max=ds.c_max, t_max=ds.t_max)
        out.append((D, sampler(ds_d, var)))
    return out


TITLES = {"original": "Parámetros originales", "propuesta": "Propuesta", "solo_constantes": "Solo constantes (λ_max = α_max = 0.15)",
          "propuesta_parametros": "Parámetros de la propuesta, código original",
          "cambio_a_norm_max": "Cambio a) P normalizado por su máximo",
          "cambio_b_chebyshev": "Cambio b) base de Chebyshev",
          "cambio_c_centrado": "Cambio c) origen del polinomio centrado",
          "cambio_d_aditivo": "Cambio d) término aditivo (hasta 8 px)"}


def fig_meshes(out, preset, rng, n=10):
    fig, axes = plt.subplots(2, len(DEGREES), figsize=(3.0 * len(DEGREES), 7.0))
    for j, (D, f) in enumerate(samplers(preset)):
        fields = [f(rng) for _ in range(n)]
        draw_mesh(axes[0, j], fields, mag=4, title=f"D = {D}\ncampo completo ×4")
        nonrigid = []
        for u, v in fields:
            ur, vr = rigid_fit(u, v)
            nonrigid.append((u - ur, v - vr))
        draw_mesh(axes[1, j], nonrigid, mag=8, normalize=True, title="sin traslación ni rotación")
    fig.suptitle(f"{TITLES[preset]} — {n} muestras superpuestas por grado del polinomio", y=1.0)
    fig.tight_layout(h_pad=2.0)
    savefig(fig, out, f"fig13_mallas_grados_{preset}.png")


def fig_maps(out, preset, rng, n=5):
    fields = {D: [f(rng) for _ in range(n)] for D, f in samplers(preset)}
    for comp, idx, num in (("u", 0, 14), ("v", 1, 15)):
        fig, axes = plt.subplots(n, len(DEGREES), figsize=(3.1 * len(DEGREES), 2.75 * n))
        for j, D in enumerate(DEGREES):
            for i in range(n):
                ax = axes[i, j]
                h = ax.imshow(fields[D][i][idx], cmap="viridis")
                fig.colorbar(h, ax=ax, fraction=0.046, pad=0.03)
                ax.set_xticks([])
                ax.set_yticks([])
                if i == 0:
                    ax.set_title(f"D = {D}")
                if j == 0:
                    ax.set_ylabel(f"muestra {i + 1}")
        fig.suptitle(f"Mapas de {comp} (px) — {TITLES[preset]}, 5 muestras por grado "
                     "(cada mapa con su propia escala de color)", y=1.0)
        fig.tight_layout()
        savefig(fig, out, f"fig{num}_mapas_{comp}_{preset}.png")


def fig_box_standard(out, rng, n=400):
    """Bigotes con las métricas de DICtr (metrics_deformation.py + comparativa de datasets)."""
    from .analyze import CAT, GRID, INK
    from .displacements import spline_field_dictr
    from .metrics import deformation_metrics

    cfgs = [(f"O D={D}", f, CAT[1]) for D, f in samplers("original")]
    cfgs += [(f"P D={D}", f, CAT[0]) for D, f in samplers("propuesta")]
    ds, var, _ = v12.preset("propuesta")
    cfgs.append(("P mezcla\n(D 2–5)", sampler(ds, var), CAT[0]))
    cfgs.append(("spline\nDICtr v7", lambda r: spline_field_dictr(134, 134, grid_size=r.choice([24, 36, 48, 60]),
                                                                  sigma=r.choice([0.5, 2.5]), rng=r), CAT[2]))
    data = {}
    for lab, f, _ in cfgs:
        rows = [deformation_metrics(*f(rng)) for _ in range(n)]
        data[lab] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        print("  ", lab.replace("\n", " "))
    panels = [("max_disp", "Desplazamiento máximo", "px", False),
              ("max_total_strain", "Deformación total máxima", "deformación (adim.)", True),
              ("min_detJ", "Jacobiano mínimo (min det J)", "det J", False),
              ("max_detJ", "Jacobiano máximo (max det J)", "det J", False),
              ("mean_roughness", "Rugosidad media", "1/px", True),
              ("max_roughness", "Rugosidad máxima", "1/px", True)]
    fig, axes = plt.subplots(3, 2, figsize=(16, 13))
    labels = [c[0] for c in cfgs]
    for ax, (k, t, yl, lg) in zip(axes.ravel(), panels):
        vals = [data[lab][k] for lab in labels]
        if lg:  # D=0 es afín: rugosidad 0 exacta -> suelo para la escala log
            vals = [np.maximum(v, 1e-7) for v in vals]
        bp = ax.boxplot(vals, widths=0.6, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1.2))
        for b, (_, _, c) in zip(bp["boxes"], cfgs):
            b.set_facecolor(c)
            b.set_alpha(0.8)
            b.set_edgecolor("white")
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_title(t)
        ax.set_ylabel(yl)
        if lg:
            ax.set_yscale("log")
        if k.endswith("roughness"):
            for i, lab in enumerate(labels):
                if np.all(data[lab][k] < 1e-7):
                    ax.text(i + 1, 1.6e-7, "= 0\n(afín)", ha="center", va="bottom", fontsize=7, color="#666666")
        if k in ("min_detJ", "max_detJ"):
            ax.axhline(1, color="#c2c2c2", lw=0.8)
        ax.grid(axis="y", color=GRID, lw=0.6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.8) for c in (CAT[1], CAT[0], CAT[2])]
    fig.legend(handles, ["Parámetros originales", "Propuesta", "Spline DICtr v7"], loc="upper center",
               ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    savefig(fig, out, "fig16_metricas_estandar.png")


def fig_minmax(out, seed=0):
    """minmax_ref solo cambia las intensidades de I_ref: mismo campo y mismo speckle, con y sin estirado."""
    ds, var, _ = v12.preset("propuesta_parametros")
    res = {mm: v12.generate_sample(ds, rng=seed, variant=var, minmax_ref=mm) for mm in (True, False)}
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    for i, mm in enumerate((True, False)):
        r = res[mm]
        axes[i, 0].imshow(r["ref"], cmap="gray", vmin=0, vmax=255)
        axes[i, 0].set_title("I_ref")
        axes[i, 1].imshow(r["defo"], cmap="gray", vmin=0, vmax=255)
        axes[i, 1].set_title("I_def")
        for k, c in (("ref", "#2a78d6"), ("defo", "#e0752d")):
            axes[i, 2].hist(r[k].ravel(), bins=64, range=(0, 255), histtype="step", lw=1.5, color=c,
                            label=f"I_{'ref' if k == 'ref' else 'def'}  media {r[k].mean():.0f}, máx {r[k].max()}")
        axes[i, 2].legend(fontsize=8, frameon=False)
        axes[i, 2].set_xlabel("nivel de gris")
        axes[i, 2].set_title("histograma")
        axes[i, 0].set_ylabel("minmax_ref = True (original)" if mm else "minmax_ref = False")
        for ax in axes[i, :2]:
            ax.set_xticks([])
            ax.set_yticks([])
        print(f"  minmax_ref={mm}: |u| igual = {np.array_equal(r['u'], res[True]['u'])}")
    fig.suptitle("Cambio minmax_ref — no toca el campo de desplazamientos, solo el contraste de I_ref", y=1.0)
    fig.tight_layout()
    savefig(fig, out, "fig17_minmax_ref.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="original", choices=list(TITLES))
    ap.add_argument("--out", default="reports/v12")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", choices=["mallas", "mapas", "bigotes", "minmax"], default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    if a.only in (None, "mallas"):
        fig_meshes(a.out, a.preset, rng)
    if a.only in (None, "mapas"):
        fig_maps(a.out, a.preset, rng)
    if a.only == "minmax":
        fig_minmax(a.out, a.seed)
    if a.only == "bigotes":
        fig_box_standard(a.out, rng)


if __name__ == "__main__":
    main()
