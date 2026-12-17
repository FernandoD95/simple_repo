"""Exporta muestras del generador V12 en el formato .npz que lee DICtr (datasets/tools.py::numpy_dataset).

Uso (desde la raíz de simple_repo):
  python3 -m speckle_dataset.export_dictr --preset original_norm_aditivo --train 3000 --eval 300 \
          --out /home/data/datasets/dictr/dataset_v12_norm_aditivo --workers 8

Cada .npz lleva Image_Ref, Image_Def (128x128, float), D = (u, v) con forma (2, 128, 128) y valid
(bool, borde de 16 px a False, igual que los datasets v4-v7 de DICtr).
Convenio comprobado: Image_Ref(p) ~= Image_Def(p + D(p)), el mismo que en v7.
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np

from . import v12

SIZE, VALID_BORDER = 128, 16


def one(args):
    i, seed, preset, out = args
    ds, var, mm = v12.preset(preset)
    s = v12.generate_sample(ds, rng=np.random.default_rng([seed, i]), variant=var, minmax_ref=mm)
    H = s["ref"].shape[0]
    o = (H - SIZE) // 2
    c = (slice(o, o + SIZE), slice(o, o + SIZE))
    valid = np.zeros((SIZE, SIZE), bool)
    valid[VALID_BORDER:-VALID_BORDER, VALID_BORDER:-VALID_BORDER] = True
    np.savez(os.path.join(out, f"sample_{i:05d}.npz"),
             Image_Ref=s["ref"][c].astype(np.float32), Image_Def=s["defo"][c].astype(np.float32),
             D=np.stack([s["u"][c], s["v"][c]]).astype(np.float32), valid=valid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="original_norm_aditivo")
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--eval", type=int, default=300)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    for split, n, seed in (("train", a.train, a.seed), ("eval", a.eval, a.seed + 1)):
        d = os.path.join(a.out, split)
        os.makedirs(d, exist_ok=True)
        with Pool(a.workers) as p:
            for k, _ in enumerate(p.imap_unordered(one, [(i, seed, a.preset, d) for i in range(n)], chunksize=8)):
                if (k + 1) % 500 == 0:
                    print(f"  {split}: {k + 1}/{n}", flush=True)
        print(f"{split}: {n} muestras en {d}")


if __name__ == "__main__":
    main()
