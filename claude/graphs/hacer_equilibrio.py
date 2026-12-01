# _____________________________________________________________________________
#
# Project:        Autos (Gillingham et al.) + reparaciones no observadas
#
# Script:         claude/graphs/hacer_equilibrio.py
# Goal:           Estadísticas descriptivas del equilibrio VERDADERO (capítulo
#                 "Equilibrio simulado"): precios, distribución y CCPs
#
# Author:         Rodrigo Antonio Aldrette Salas
# Mail:           raaldrettes@colmex.mx
#
# Date:           30/11/2026
#
# _____________________________________________________________________________
'''
Uso:
    python -u claude/graphs/hacer_equilibrio.py

Lee solo claude/niu/final/output/modelo_tesis/teoria/R_LB/equilibrios.npz (los z verdaderos de
los 3 regímenes) y evalúa CCPs y distribución estacionaria ahí: no resuelve equilibrios
(segundos en CPU).  No usa el Monte Carlo.

Escribe en claude/graphs/:
    figuras/fig10_precios_verdad.pdf        precio medio por edad: un panel por marca,
                                            una línea por régimen + promedio de regímenes
    figuras/fig11_distribucion_verdad.pdf   q(j,a): filas = tipo 1, tipo 2, ponderada por f;
                                            columnas = marca; línea por régimen + promedio
    figuras/fig12_ccp_niveles.pdf           Pr(mantener / vender / chatarrizar | j,a,w) para
                                            w bajo/base/alto, regímenes juntos; filas = elección
    figuras/fig13{a,b,c}_ccp_<elección>.pdf una por elección: filas = régimen, columnas = marca
    tablas/equilibrio_por_edad.csv          precios y q por (régimen, tipo, j, a)
    tablas/ccp_niveles.csv                  CCPs graficadas
'''

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hacer_graficas as hg   # estilo (rcParams), paleta, rutas y sys.path del modelo

FIG, TAB, FINAL, ANCHO = hg.FIG, hg.TAB, hg.FINAL, hg.ANCHO
REG, REG_COLOR, REG_LINEA, MARCAS = hg.REG, hg.REG_COLOR, hg.REG_LINEA, hg.MARCAS_COCHE
TIPOS = ["Pareja pobre", "Soltero pobre"]
C_PROM = "#222222"            # promedio de regímenes: negro, delgado, con marcador
# niveles de desgaste: bajo / base / alto (pasos del grid alrededor de w = 0)
PASOS_W = (-6, 0, 6)          # con paso 0.075: w = -0.45, 0, 0.45 (= ±3 sigma_eta)
NIV_NOMBRE = ["Desgaste bajo", "Desgaste base", "Desgaste alto"]
NIV_COLOR = ["#5E9C8A", "#a5712c", "#611232"]
NIV_LINEA = [(0, (5, 2)), "-", (0, (1.5, 1.2))]
NIV_MARCA = ["v", "o", "^"]
ELECCIONES = [("mantener", "Mantener", r"$\Pr(\text{mantener}\mid j,a,w)$"),
              ("vender", "Vender", r"$\Pr(\text{vender}\mid j,a,w)$"),
              ("chatarrizar", "Chatarrizar", r"$\Pr(\text{chatarrizar}\mid j,a,w)$")]


# ---------------------------------------------------------------- objetos verdaderos
def cargar():
    """Por régimen y tipo: f, P, qa = masa al inicio del periodo (J, A-1, W) y las tres
    probabilidades incondicionales de un dueño de coche activo (suman 1):
        mantener    = Pr(keep)                         (con o sin reparar)
        vender      = (1 - keep) (1 - scrap)           (purge o trade, vendiendo el coche)
        chatarrizar = (1 - keep) scrap"""
    from params import Config, theta, regime_theta
    from equilibrio import equilibrium_objects
    from utils import split_states
    cfg = Config()
    th = theta(cfg)
    zs = np.load(FINAL / "output/modelo_tesis/teoria/R_LB/equilibrios.npz")["zs"]
    reg = []
    for t in range(len(cfg.zetas)):
        tipos = []
        for o, f in zip(equilibrium_objects(zs[t], regime_theta(th, cfg, t), cfg), cfg.f):
            keep = split_states(o["keep"], cfg)[0]
            scrap = split_states(o["scrap"], cfg)[0]
            tipos.append(dict(f=f, P=o["P"], qa=split_states(o["q"], cfg)[0],
                              mantener=keep, vender=(1 - keep) * (1 - scrap),
                              chatarrizar=(1 - keep) * scrap))
        reg.append(tipos)
    return cfg, reg


def piso_cero(axs):
    """Eje y desde 0, calculado después de graficar todo (con ejes compartidos, fijarlo antes
    corta las series de los paneles que se grafican después)."""
    for ax in np.ravel(axs):
        ax.relim()
        ax.autoscale(axis="y")
    for ax in np.ravel(axs):
        ax.set_ylim(bottom=0)


def oferta(x):
    """Masa de coches que se venden en (j, a, w): pondera el precio de transacción."""
    return x["f"] * x["qa"] * x["vender"]


# ---------------------------------------------------------------- figura 10: precios
def fig_precios(cfg, reg, archivo="fig10_precios_verdad.pdf"):
    """Precio medio de transacción por (j, a): sum_w S P / sum_w S, S = oferta de usados
    (como P_transaccion de by_age y la figura 4).  Promedio de regímenes: la misma razón
    juntando la oferta de los tres mercados."""
    A = cfg.a_max
    a = np.arange(1, A)
    filas = []
    fig, axs = plt.subplots(2, 2, figsize=(ANCHO, 4.8), sharex=True,
                            gridspec_kw=dict(height_ratios=[2.2, 1]))
    num_tot, den_tot, pms = 0, 0, []
    for tipos in reg:
        S = sum(oferta(x) for x in tipos)
        P = tipos[0]["P"]
        num_tot, den_tot = num_tot + (S * P).sum(-1), den_tot + S.sum(-1)
        pms.append((S * P).sum(-1) / S.sum(-1))
    prom = num_tot / den_tot
    for j in range(2):
        ax, axd = axs[0, j], axs[1, j]
        for t, pm in enumerate(pms):
            kw = dict(color=REG_COLOR[t], ls=REG_LINEA[t], lw=1.6, label=REG[t])
            ax.plot(a, pm[j], **kw)
            axd.plot(a, pm[j] - prom[j], **kw)
            filas += [dict(regimen=REG[t], j=MARCAS[j], a=int(x), precio=y) for x, y in zip(a, pm[j])]
        ax.plot(a, prom[j], color=C_PROM, lw=0.9, marker="o", ms=2.6, markevery=2,
                label="Promedio de regímenes")
        axd.axhline(0, color=C_PROM, lw=0.9)
        filas += [dict(regimen="Promedio", j=MARCAS[j], a=int(x), precio=y) for x, y in zip(a, prom[j])]
        ax.set_ylim(bottom=0)
        ax.set_title(MARCAS[j], loc="left", fontsize=9.5)
        axd.set_xlabel("Edad del coche, $a$")
    axs[0, 0].set_ylabel("Precio del usado (miles DKK)")
    axs[1, 0].set_ylabel(r"Dif.\ vs.\ promedio")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(FIG / archivo)
    plt.close(fig)
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- figura 11: distribución
def fig_distribucion(cfg, reg, archivo="fig11_distribucion_verdad.pdf"):
    """q(j, a) = sum_w qa: masa de hogares del tipo que empieza el año con un coche (j, a).
    Cada tipo suma 1 sobre todos sus estados (con terminal y sin coche); la fila de abajo es
    sum_tau f_tau q_tau.  Promedio de regímenes: media simple (cada régimen es una economía
    con la misma masa de hogares)."""
    A = cfg.a_max
    a = np.arange(1, A)
    filas = []
    fig, axs = plt.subplots(3, 2, figsize=(ANCHO, 7.2), sharex=True, sharey="row")
    for i in range(3):
        qs = []
        for t, tipos in enumerate(reg):
            if i < 2:
                q = tipos[i]["qa"].sum(-1)
            else:
                q = sum(x["f"] * x["qa"] for x in tipos).sum(-1)
            qs.append(q)
            for j in range(2):
                axs[i, j].plot(a, q[j], color=REG_COLOR[t], ls=REG_LINEA[t], lw=1.6,
                               label=REG[t])
                filas += [dict(tipo=(TIPOS + ["Ponderada"])[i], regimen=REG[t], j=MARCAS[j],
                               a=int(x), q=y) for x, y in zip(a, q[j])]
        prom = np.mean(qs, axis=0)
        for j in range(2):
            ax = axs[i, j]
            ax.plot(a, prom[j], color=C_PROM, lw=0.9, marker="o", ms=2.6, markevery=2,
                    label="Promedio de regímenes")
            filas += [dict(tipo=(TIPOS + ["Ponderada"])[i], regimen="Promedio", j=MARCAS[j],
                           a=int(x), q=y) for x, y in zip(a, prom[j])]
            quien = TIPOS[i] if i < 2 else "ponderada por tipo"
            ax.set_title(f"{MARCAS[j]}: {quien.lower()}", loc="left", fontsize=9.5)
        axs[i, 0].set_ylabel("Masa de hogares, $q(j,a)$")
    for j in range(2):
        axs[-1, j].set_xlabel("Edad del coche, $a$")
    piso_cero(axs)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(FIG / archivo)
    plt.close(fig)
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- figuras 12 y 13: CCPs
def ccp_pooled(tipos_lista, clave, j, k):
    """Pr(elección | j, a, w_k) juntando tipos (y regímenes, si la lista trae varios) con el
    peso de la masa al inicio del periodo f_tau q_tau(j, a, w_k)."""
    num = sum(x["f"] * x["qa"][j, :, k] * x[clave][j, :, k] for x in tipos_lista)
    den = sum(x["f"] * x["qa"][j, :, k] for x in tipos_lista)
    sin_masa = den <= 0
    simple = sum(x["f"] * x[clave][j, :, k] for x in tipos_lista) / sum(x["f"] for x in tipos_lista)
    return np.where(sin_masa, simple, num / np.where(sin_masa, 1, den))


def panel_niveles(ax, tipos_lista, clave, j, ks, a):
    for n, k in enumerate(ks):
        p = ccp_pooled(tipos_lista, clave, j, k)
        ax.plot(a, p, color=NIV_COLOR[n], ls=NIV_LINEA[n], lw=1.5, marker=NIV_MARCA[n],
                ms=3, markevery=3, mec="white", mew=0.4)
        yield n, p


def leyenda_niveles(fig, g, ks, y=1.0):
    h = [Line2D([], [], color=NIV_COLOR[n], ls=NIV_LINEA[n], lw=1.5, marker=NIV_MARCA[n], ms=4,
                label=f"{NIV_NOMBRE[n]} ($w={g[k]:+.2f}$)".replace("+0.00", "0")) for n, k in enumerate(ks)]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, y))


def fig_ccp(cfg, reg):
    g = cfg.w_grid
    ks = [cfg.w0 + p for p in PASOS_W]
    a = np.arange(1, cfg.a_max)
    filas = []
    todos = [x for tipos in reg for x in tipos]   # regímenes juntos (cada uno con su masa)

    # figura 12: filas = elección, columnas = marca, regímenes juntos
    fig, axs = plt.subplots(3, 2, figsize=(ANCHO, 7.2), sharex=True, sharey="row")
    for i, (clave, nombre, ylab) in enumerate(ELECCIONES):
        for j in range(2):
            ax = axs[i, j]
            for n, p in panel_niveles(ax, todos, clave, j, ks, a):
                filas += [dict(regimen="Todos", eleccion=clave, j=MARCAS[j], w=g[ks[n]],
                               a=int(x), prob=y) for x, y in zip(a, p)]
            ax.set_title(f"{MARCAS[j]}: {nombre.lower()}", loc="left", fontsize=9.5)
        axs[i, 0].set_ylabel(ylab)
    for j in range(2):
        axs[-1, j].set_xlabel("Edad del coche, $a$")
    piso_cero(axs)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    leyenda_niveles(fig, g, ks)
    fig.savefig(FIG / "fig12_ccp_niveles.pdf")
    plt.close(fig)

    # figuras 13a-c: una por elección; filas = régimen, columnas = marca
    for letra, (clave, nombre, ylab) in zip("abc", ELECCIONES):
        fig, axs = plt.subplots(3, 2, figsize=(ANCHO, 7.2), sharex=True, sharey=True)
        for t, tipos in enumerate(reg):
            for j in range(2):
                ax = axs[t, j]
                for n, p in panel_niveles(ax, tipos, clave, j, ks, a):
                    filas += [dict(regimen=REG[t], eleccion=clave, j=MARCAS[j], w=g[ks[n]],
                                   a=int(x), prob=y) for x, y in zip(a, p)]
                ax.set_title(f"{MARCAS[j]}, {REG[t].lower()}", loc="left", fontsize=9.5)
            axs[t, 0].set_ylabel(ylab)
        for j in range(2):
            axs[-1, j].set_xlabel("Edad del coche, $a$")
        piso_cero(axs)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        leyenda_niveles(fig, g, ks)
        fig.savefig(FIG / f"fig13{letra}_ccp_{clave}.pdf")
        plt.close(fig)
    return pd.DataFrame(filas)


def main():
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)
    cfg, reg = cargar()
    pr = fig_precios(cfg, reg)
    dq = fig_distribucion(cfg, reg)
    cc = fig_ccp(cfg, reg)
    pr.merge(dq[dq.tipo == "Ponderada"].drop(columns="tipo"), on=["regimen", "j", "a"],
             how="outer").to_csv(TAB / "equilibrio_por_edad.csv", index=False, float_format="%.6g")
    dq.to_csv(TAB / "distribucion_por_tipo.csv", index=False, float_format="%.6g")
    cc.to_csv(TAB / "ccp_niveles.csv", index=False, float_format="%.6g")
    # resumen en consola
    print("precio medio, a = 1, 5, 10, 20:")
    print(pr[pr.a.isin([1, 5, 10, 20])].pivot_table(index=["j", "a"], columns="regimen",
                                                     values="precio").round(1).to_string())
    print("masa ponderada por marca (suma sobre a):")
    print(dq[dq.tipo == "Ponderada"].groupby(["regimen", "j"]).q.sum().round(3).to_string())
    print("CCPs regímenes juntos, w base, a = 1, 5, 10, 20:")
    c0 = cc[(cc.regimen == "Todos") & (cc.w.abs() < 1e-9) & cc.a.isin([1, 5, 10, 20])]
    print(c0.pivot_table(index=["j", "a"], columns="eleccion", values="prob").round(3).to_string())


if __name__ == "__main__":
    main()
