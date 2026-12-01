#!/usr/bin/env python3
"""M3 on the Phase 1 analyses (protocol v1) -> report/generated/m3_phase1.json.

Phase 1 compared M1 with M2; Phase 2 trained M3 on the same v1 cells. This puts the
M3 networks (USRNet, ISTA-Net, LISTA at the protocol's M3 budget, the same runs as
scripts/analyze_phase2.py) into the Phase 1 views:

* ``mean``      PSNR per (set, sigma) and the gain over the blurred input per set;
* ``family``    PSNR per (set, kernel family), sigma > 0;
* ``residual``  data-consistency RMSE x 255 at sigma = 1 per set;
* ``texture``   PSNR by texture tercile (same terciles as scripts/analyze_texture.py),
                with USRNet - ADMM-EPLL and its Spearman correlation with texture;
* ``lpips``     mean LPIPS per set (50-image subset, sigma > 0);
* ``h3``        the H3 rerun that includes USRNet (artifacts/stability/v1_m3_full): mean
                PSNR drop under NAFNet's PGD perturbation, eps = 1%, for NAFNet, ADMM-EPLL
                and USRNet on the same 10 images and cells.

    PYTHONPATH=src python3 scripts/analyze_m3_phase1.py
"""

from __future__ import annotations

import csv
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "artifacts" / "eval"
OUT = ROOT / "report" / "generated" / "m3_phase1.json"
SETS = ("P1", "P2_interp", "P2_extrap")
SIGMAS = (1, 5, 15, 25)
M3 = {"usrnet": "m3_usrnet_test.csv", "ista_net": "m3_ista_net_test.csv", "lista": "m3_lista_test.csv"}
EPLL = "m2_test/admm_epll_shard*.csv"

_spec = importlib.util.spec_from_file_location("analyze_texture", ROOT / "scripts" / "analyze_texture.py")
texture_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(texture_mod)


def rows(name: str) -> list[dict]:
    return [r for p in sorted(EVAL.glob(name)) for r in csv.DictReader(p.open())]


def main() -> None:
    out: dict = {"mean": {}, "gain": {}, "family": {}, "residual": {}, "texture": {}, "lpips": {}, "h3": {}}
    blurred = defaultdict(list)
    for r in rows("m2_wiener_test.csv"):
        if int(r["sigma_255"]) > 0:
            blurred[r["psf_set"]].append(float(r["baseline_psnr"]))
    for m, f in M3.items():
        cell, fam, res = defaultdict(list), defaultdict(list), defaultdict(list)
        for r in rows(f):
            sig = int(r["sigma_255"])
            if sig == 0:
                continue
            cell[(r["psf_set"], sig)].append(float(r["psnr"]))
            fam[f"{r['psf_set']}/{r['kind']}"].append(float(r["psnr"]))
            if sig == 1:
                res[r["psf_set"]].append(255 * float(r["residual_rmse"]))
        out["mean"][m] = {f"{s}/{sig}": float(np.mean(cell[(s, sig)])) for s in SETS for sig in SIGMAS}
        out["gain"][m] = [float(np.mean([np.mean(cell[(s, sig)]) for sig in SIGMAS]) - np.mean(blurred[s]))
                          for s in SETS]
        out["family"][m] = {k: float(np.mean(v)) for k, v in sorted(fam.items())}
        out["residual"][m] = {s: float(np.mean(res[s])) for s in SETS}

    # texture terciles, as in analyze_texture.py
    from deblur.protocol import ProtocolConfig

    tex = texture_mod.texture_scores(ProtocolConfig(data_root=str(ROOT / "data")))
    images = sorted(tex, key=tex.get)
    n = len(images)
    terc = {im: texture_mod.TERCILES[min(2, 3 * k // n)] for k, im in enumerate(images)}
    usr = texture_mod.per_image(M3["usrnet"])
    epll = texture_mod.per_image(EPLL)
    for s in SETS:
        out["texture"][s] = {t: {"usrnet": float(np.mean([usr[(s, i)] for i in images if terc[i] == t])),
                                 "epll": float(np.mean([epll[(s, i)] for i in images if terc[i] == t]))}
                             for t in texture_mod.TERCILES}
        r = spearmanr([tex[i] for i in images], [usr[(s, i)] - epll[(s, i)] for i in images])
        out["texture"][s]["spearman_usrnet_minus_epll"] = {"rho": float(r.statistic), "p": float(r.pvalue)}

    for m, f in {"usrnet": "usrnet.csv", "ista_net": "ista_net.csv", "lista": "lista.csv"}.items():
        g = defaultdict(list)
        for r in csv.DictReader((EVAL / "lpips" / f).open()):
            if int(r["sigma_255"]) > 0:
                g[r["psf_set"]].append(float(r["lpips"]))
        out["lpips"][m] = {s: float(np.mean(g[s])) for s in SETS}

    stab = ROOT / "artifacts" / "stability" / "v1_m3_full"
    for s in SETS:
        g = defaultdict(list)
        for r in csv.DictReader((stab / f"h3_m1attack_{s}.csv").open()):
            if round(float(r["eps_rel"]), 4) == 0.01:
                g[(r["method"], int(r["sigma_255"]))].append(float(r["drop"]))
        out["h3"][s] = {m: {str(sig): float(np.mean(g[(m, sig)])) for sig in SIGMAS}
                        for m in ("m1_nafnet", "m2_admm_epll", "m3_usrnet")}

    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT}")
    print("gain", {m: [round(x, 2) for x in v] for m, v in out["gain"].items()})
    print("residual", {m: {s: round(x, 2) for s, x in v.items()} for m, v in out["residual"].items()})
    print("lpips", {m: {s: round(x, 3) for s, x in v.items()} for m, v in out["lpips"].items()})
    for s in SETS:
        print("texture", s, {t: (round(v["usrnet"] - v["epll"], 2) if t in texture_mod.TERCILES else
                                 (round(v["rho"], 2), f"{v['p']:.1e}")) for t, v in out["texture"][s].items()})
        print("h3", s, {m: {k: round(x, 2) for k, x in v.items()} for m, v in out["h3"][s].items()})


if __name__ == "__main__":
    main()
