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


def fig_meshes(out, preset, rng, n=10):
    fig, axes = plt.subplots(2, len(DEGREES), figsize=(3.0 * len(DEGREES), 7.0))
    for j, (D, f) in enumerate(samplers(preset)):
        fields = [f(rng) for _ in range(n)]
        draw_mesh(axes[0, j], fields, mag=4, title=f"D = {D}\ncampo completo ×4")
        nonrigid = []
        for u, v in fields:
            ur, vr = rigid_fit(u, v)
            nonrigid.append((u - ur, v - vr))
        draw_mesh(axes[1, j], nonrigid, mag=8, normalize=True,
                  title="sin traslación ni rotación\n(cada muestra normalizada a 1 px, ×8)")
    name = {"original": "ORIGINAL (código y constantes del script V12)",
            "propuesta": "PROPUESTA"}.get(preset, preset)
    fig.suptitle(f"Generador {name} — {n} muestras superpuestas por grado del polinomio", y=1.0)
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
        fig.suptitle(f"Mapas de {comp} (px) — generador {preset}, 5 muestras por grado "
                     "(cada mapa con su propia escala de color)", y=1.0)
        fig.tight_layout()
        savefig(fig, out, f"fig{num}_mapas_{comp}_{preset}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="original", choices=["original", "solo_constantes", "propuesta"])
    ap.add_argument("--out", default="reports/v12")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    fig_meshes(a.out, a.preset, rng)
    fig_maps(a.out, a.preset, rng)


if __name__ == "__main__":
    main()
