"""Genera un dataset con el generador V12 portado a Python.

Ejemplo (10 000 muestras, configuración propuesta, 8 procesos):
    python -m speckle_dataset.generate_v12 --preset propuesta --n 10000 --out /ruta/dataset --workers 8

Cada muestra se guarda como <out>/<i>.npz con: ref, defo (uint8), u, v, GL_xx, GL_yy,
GL_xy, J, epsilon_x/y, gamma_xy, mask_emigrating, mask_immigrating, mask_collapsing,
y el grado/parámetros del speckle usados. La configuración completa va en <out>/settings.json.
Las semillas son reproducibles: la muestra i usa SeedSequence(seed).spawn(...)[i].
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

from . import v12


def _work(args):
    i, seed_seq, preset, size, out = args
    ds, var, mm = v12.preset(preset, *size)
    s = v12.generate_sample(ds, rng=np.random.default_rng(seed_seq), variant=var, minmax_ref=mm)
    st = s["strain"]
    np.savez_compressed(
        os.path.join(out, f"{i:06d}.npz"),
        ref=s["ref"], defo=s["defo"], u=s["u"].astype(np.float32), v=s["v"].astype(np.float32),
        **{k: st[k].astype(np.float32) for k in ("GL_xx", "GL_yy", "GL_xy", "J", "epsilon_x", "epsilon_y", "gamma_xy")},
        mask_emigrating=s["mask"]["emigrating"], mask_immigrating=s["mask"]["immigrating"],
        mask_collapsing=s["mask"]["collapsing"],
        speckle_mu=s["speckle"]["mu"], speckle_beta=s["speckle"]["beta"], speckle_zeta=s["speckle"]["zeta"],
    )
    return float(st["J"].min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="propuesta", choices=["original", "solo_constantes", "propuesta_parametros", "cambio_a_norm_max", "cambio_b_chebyshev", "cambio_c_centrado", "cambio_d_aditivo", "propuesta"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--size", type=int, nargs=2, default=(134, 134))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ds, var, mm = v12.preset(a.preset, *a.size)
    with open(os.path.join(a.out, "settings.json"), "w") as f:
        json.dump(dict(preset=a.preset, seed=a.seed, n=a.n, minmax_ref=mm,
                       disp_strain=ds.__dict__, variant=var.__dict__, speckle=v12.Speckle().__dict__,
                       noise=v12.Noise().__dict__), f, indent=2, default=str)
    seeds = np.random.SeedSequence(a.seed).spawn(a.n)
    jobs = [(i, seeds[i], a.preset, tuple(a.size), a.out) for i in range(a.n)]
    with Pool(a.workers) as p:
        minJ = p.map(_work, jobs, chunksize=8)
    minJ = np.array(minJ)
    print(f"{a.n} muestras en {a.out}. min det J: p01={np.percentile(minJ, 1):.3f}, min={minJ.min():.3f}, "
          f"muestras con plegado={int(np.sum(minJ <= 0))}")


if __name__ == "__main__":
    main()
