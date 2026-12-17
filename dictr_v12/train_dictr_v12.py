"""Entrena DICtr (misma red y mismos hiperparámetros que 9a_train_nn_v1_original_dataset_v7...) con el
dataset V12 'original_norm_aditivo' (código original + poly_norm="max" + término aditivo).

Uso (en la máquina con GPU):
  python dictr_v12/train_dictr_v12.py --dictr ~/dictr \
      --data /home/data/datasets/dictr/dataset_v12_norm_aditivo --epochs 10 \
      --out ~/dictr/checkpoints_nn_v1_original_dataset_v12_norm_aditivo

  --init RUTA.pth  parte de unos pesos ya entrenados (fine-tuning) en lugar de empezar desde cero.
Con 2 GPUs usa DataParallel automáticamente (batch total = --batch).
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--dictr", required=True, help="carpeta del repo dictr")
ap.add_argument("--data", required=True, help="carpeta con train/ y eval/")
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--batch", type=int, default=10)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--n_train", type=int, default=3000)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--init", default=None)
ap.add_argument("--max_steps", type=int, default=None, help="solo para pruebas rápidas")
a = ap.parse_args()

sys.path.insert(0, os.path.abspath(os.path.expanduser(a.dictr)))
from datasets.tools import evaluate_dataset, numpy_dataset  # noqa: E402
from loss import flow_loss_func  # noqa: E402
from networks.dictr import DICTr  # noqa: E402

SPLITS, CORR, PROP = [2, 8], [-1, 4], [-1, 1]
torch.manual_seed(326)
np.random.seed(326)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("dispositivo:", dev, "| GPUs:", torch.cuda.device_count())

net = DICTr(feature_channels=128, num_scales=2, upsample_factor=2, num_head=1, attention_type="swin",
            ffn_dim_expansion=4, num_transformer_layers=12).to(dev)
if a.init:
    net.load_state_dict(torch.load(a.init, map_location=dev)["model"])
    print("pesos iniciales:", a.init)
model = torch.nn.DataParallel(net) if torch.cuda.device_count() > 1 else net

train = numpy_dataset(os.path.join(a.data, "train"), a.n_train)
loader = DataLoader(train, batch_size=a.batch, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True)
steps = a.max_steps or a.epochs * len(loader)
print(f"imágenes: {len(train)} | pasos por época: {len(loader)} | pasos totales: {steps}")
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, steps + 1, pct_start=0.05, cycle_momentum=False, anneal_strategy="cos")
os.makedirs(a.out, exist_ok=True)
log = open(os.path.join(a.out, "log.txt"), "a")

step, best, t0 = 0, float("inf"), time.time()
for ep in range(a.epochs):
    model.train()
    for img1, img2, flow, valid in loader:
        img1, img2, flow, valid = (x.to(dev, non_blocking=True) for x in (img1, img2, flow, valid))
        r = model(img1, img2, attn_splits_list=SPLITS, corr_radius_list=CORR, prop_radius_list=PROP)
        loss, m = flow_loss_func(r["flow_preds"], flow, valid, gamma=0.9)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 50 == 0:
            print(f"  ep {ep + 1} paso {step}/{steps} loss {loss.item():.4f} EPE {m['AEE']:.4f} ({time.time() - t0:.0f} s)", flush=True)
        if step >= steps:
            break
    if dev.type == "cuda":
        val = evaluate_dataset(net, os.path.join(a.data, "eval"), 300, SPLITS, CORR, PROP)["mean_EPE"]
    else:  # evaluate_dataset de dictr llama a .cuda(); en CPU se valida con la pérdida de la última época
        val = m["AEE"]
    msg = f"época {ep + 1}: EPE validación {val:.4f} px"
    print(msg)
    log.write(msg + "\n")
    log.flush()
    ck = {"model": net.state_dict(), "step": step, "epoch": ep + 1, "val_epe": float(val)}
    torch.save(ck, os.path.join(a.out, "checkpoint_latest.pth"))
    if val < best:
        best = val
        torch.save(ck, os.path.join(a.out, "checkpoint_best.pth"))
    if step >= steps:
        break
print(f"Fin. Mejor EPE de validación: {best:.4f} px. Pesos en {a.out}")
