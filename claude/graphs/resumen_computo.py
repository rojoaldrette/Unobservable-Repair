# Convergencia y tiempo de cómputo del Monte Carlo base (lee resumen_*.csv; no escribe nada).
#     python -u claude/graphs/resumen_computo.py
import glob
from pathlib import Path

import pandas as pd

MC = Path(__file__).resolve().parents[1] / "niu/final/output/modelo_tesis/montecarlo/base"


def leer(patron):
    files = sorted(glob.glob(str(MC / patron)))
    d = pd.concat([pd.read_csv(f).assign(archivo=Path(f).name) for f in files], ignore_index=True)
    d["convergio"] = d["convergio"].astype(str) == "True"
    return d


todo = pd.concat([leer("resumen_reps*.csv"), leer("gill_resumen_reps*.csv")], ignore_index=True)
ult = todo.drop_duplicates(["rep", "estimador"], keep="last")   # la última corrida de cada réplica

g = ult.groupby("estimador")
t = pd.DataFrame(dict(replicas=g.rep.nunique(), convergieron=g.convergio.sum(),
                      pct=100 * g.convergio.mean(), seg_medio=g.segundos.mean(),
                      seg_mediano=g.segundos.median(), horas_total=g.segundos.sum() / 3600))
print(t.round(2).to_string())
print(f"\nhoras de estimación (réplicas válidas):  {ult.segundos.sum() / 3600:.1f}")
print(f"horas incluyendo corridas repetidas:      {todo.segundos.sum() / 3600:.1f}")
print(f"filas repetidas (reanudaciones):          {len(todo) - len(ult)}")
print("\nno convergieron:")
print(ult[~ult.convergio].groupby("estimador").rep.apply(list).to_string())
