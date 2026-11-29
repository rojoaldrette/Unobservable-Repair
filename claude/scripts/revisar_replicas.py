"""Revisa cuántas réplicas del Monte Carlo hay, cuáles faltan y cuántas convergieron.

Uso (desde la raíz del repo):
    python -u claude/scripts/revisar_replicas.py [--tag base] [--n 1000]

Lee claude/niu/final/output/modelo_tesis/montecarlo/<tag>/{parametros,gill_parametros}_reps*.csv
(misma lógica que hacer_graficas.py: mejor arranque, la última estimación de cada réplica vale).
"""
import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]


def rangos(xs):
    """[1,2,3,7,9,10] -> '1-3, 7, 9-10'"""
    xs = sorted(xs)
    out, i = [], 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
            j += 1
        out.append(str(xs[i]) if i == j else f"{xs[i]}-{xs[j]}")
        i = j + 1
    return ", ".join(out)


def cargar(mc, patron):
    files = sorted(glob.glob(str(mc / patron)), key=lambda f: ("_faltantes" in f, f))
    if not files:
        return None, []
    p = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    p["mejor"] = p["mejor"].astype(str) == "True"
    p["convergio"] = p["convergio"].astype(str) == "True"
    p = p[p["mejor"]].drop_duplicates(["rep", "estimador", "parametro"], keep="last")
    return p, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    mc = RAIZ / "claude/niu/final/output/modelo_tesis/montecarlo" / a.tag
    print(f"Carpeta: {mc}\nEsperadas: reps 0-{a.n - 1}\n")
    todas = set(range(a.n))
    for patron in ["parametros_reps*.csv", "gill_parametros_reps*.csv"]:
        p, files = cargar(mc, patron)
        print(f"== {patron}: {len(files)} archivo(s)")
        for f in files:
            print("   ", Path(f).name)
        if p is None:
            print("   (no hay archivos)\n")
            continue
        for e, d in p.groupby("estimador"):
            por_rep = d.groupby("rep").convergio.first()
            hay = set(por_rep.index)
            falta = todas - hay
            noconv = sorted(por_rep[~por_rep].index)
            print(f"  {e:15s} réplicas: {len(hay):4d}/{a.n}   convergidas: {int(por_rep.sum()):4d}"
                  f"   faltan: {len(falta)}")
            if falta:
                print(f"      faltan: {rangos(falta)}")
            if noconv:
                print(f"      no convergieron: {rangos(noconv)}")
        print()
    for f in ["por_edad_mc.csv", "gill_por_edad_mc.csv"]:
        if (mc / f).exists():
            d = pd.read_csv(mc / f)
            d = d[d.rep >= 0]
            print(f"{f}: réplicas con equilibrio por edad =",
                  d.groupby("estimador").rep.nunique().to_dict())


if __name__ == "__main__":
    main()
