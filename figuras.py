"""
Genera todas las figuras y tablas de la memoria a partir de los CSV de resultados/.

    python figuras.py

Si falta algún experimento, se salta la figura correspondiente.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ciclista.agentes import QLearning
from ciclista.entorno import CiclistaEnv, NOMBRES_ACCIONES

R, F = "resultados", "figuras"
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

COLORES = {"aleatorio": "#9e9e9e", "heuristico": "#e69f00", "qlearning": "#0072b2",
           "dqn": "#cc79a7", "double_dqn": "#009e73"}
NOMBRES = {"aleatorio": "Aleatorio", "heuristico": "Heurístico (a tope)",
           "qlearning": "Q-learning", "dqn": "DQN", "double_dqn": "Double DQN"}
UMBRAL = -200   # umbral de eficiencia de muestras, fijado ANTES de ver los resultados


def leer(exp, fichero):
    ruta = os.path.join(R, exp, f"{fichero}.csv")
    return pd.read_csv(ruta) if os.path.exists(ruta) else None


def media_std_por_semilla(df, cols, por):
    """Primero la media de cada semilla y luego media y desviación entre semillas."""
    s = df.groupby(por + ["semilla"])[cols].mean().reset_index()
    return s.groupby(por)[cols].agg(["mean", "std"])


def curvas_aprendizaje():
    val, cur = leer("principal", "validacion"), leer("principal", "curvas")
    if val is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    rejilla = np.arange(25_000, 1_000_001, 25_000)
    for m in COLORES:
        # (a) retorno de entrenamiento (con exploración), por bloques de 25 000 pasos
        c = cur[cur.metodo == m].copy()
        c["bloque"] = np.minimum(np.ceil(c.pasos_acum / 25_000) * 25_000, rejilla[-1])
        b = c.groupby(["semilla", "bloque"]).retorno.mean().unstack(0)
        ax[0].plot(b.index, b.mean(axis=1), color=COLORES[m], label=NOMBRES[m])
        ax[0].fill_between(b.index, b.mean(axis=1) - b.std(axis=1), b.mean(axis=1) + b.std(axis=1),
                           color=COLORES[m], alpha=0.15)
        # (b) retorno de validación (voraz, epsilon = 0)
        v = val[val.metodo == m]
        tabla = np.array([np.interp(rejilla, g.pasos_acum, g.retorno) for _, g in v.groupby("semilla")])
        ax[1].plot(rejilla, tabla.mean(0), color=COLORES[m], label=NOMBRES[m])
        ax[1].fill_between(rejilla, tabla.mean(0) - tabla.std(0), tabla.mean(0) + tabla.std(0),
                           color=COLORES[m], alpha=0.15)
    ax[0].set(title="(a) Entrenamiento (con exploración)", xlabel="Pasos de entorno",
              ylabel="Retorno medio por episodio")
    ax[1].set(title="(b) Validación voraz (ε = 0, 10 episodios)", xlabel="Pasos de entorno",
              ylabel="Retorno medio por episodio")
    ax[1].axhline(UMBRAL, ls=":", color="k", lw=0.8)
    for a in ax:
        a.set_ylim(-1250, 0)
        a.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    ax[1].legend(title="Media ± d.t., 5 semillas", fontsize=7, title_fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{F}/curvas_aprendizaje.png")
    plt.close(fig)


def tabla_final():
    ev, val, t = leer("principal", "evaluacion"), leer("principal", "validacion"), leer("principal", "tiempos")
    if ev is None:
        return
    filas = []
    for m in COLORES:
        e = ev[ev.metodo == m]
        por_semilla = e.groupby("semilla").mean(numeric_only=True)
        exitos = e[e.cima == 1]
        # Eficiencia de muestras: primer paso en que la validación llega al umbral.
        pasos_umbral = []
        for _, g in val[val.metodo == m].groupby("semilla"):
            ok = g[g.retorno >= UMBRAL]
            pasos_umbral.append(ok.pasos_acum.iloc[0] if len(ok) else np.nan)
        filas.append({
            "Método": NOMBRES[m],
            "Retorno": f"{por_semilla.retorno.mean():.1f} ± {por_semilla.retorno.std():.1f}",
            "Éxito (%)": f"{100 * e.cima.mean():.0f}",
            "Pasos a la cima": f"{exitos.pasos.mean():.0f}" if len(exitos) else "-",
            "Energía": f"{e.energia.mean():.1f}",
            "Pasos en pájara": f"{e.pasos_pajara.mean():.1f}",
            # Los baselines no aprenden: la eficiencia de muestras no tiene sentido para ellos.
            f"Pasos hasta {UMBRAL}": ("-" if m in ("aleatorio", "heuristico") else
                                      f"{np.nanmean(pasos_umbral) / 1000:.0f} k ({np.isfinite(pasos_umbral).sum()}/5)"
                                      if np.isfinite(pasos_umbral).any() else "nunca"),
            "Tiempo (min)": f"{t[t.metodo == m].segundos.mean() / 60:.1f}",
        })
    df = pd.DataFrame(filas)
    df.to_csv(f"{F}/tabla_resultados.csv", index=False)
    with open(f"{F}/tabla_resultados.tex", "w") as f:
        f.write(df.to_latex(index=False, escape=True))
    print(df.to_string(index=False))


def barridos():
    paneles = [("barrido_alpha", "Q-learning: tasa de aprendizaje α", True),
               ("barrido_bins", "Q-learning: casillas por eje (pos. y vel.)", False),
               ("barrido_lr", "Double DQN: tasa de aprendizaje", True),
               ("barrido_objetivo", "Double DQN: pasos entre copias de red objetivo", True)]
    paneles = [p for p in paneles if leer(p[0], "evaluacion") is not None]
    if not paneles:
        return
    filas = (len(paneles) + 1) // 2
    fig, ax = plt.subplots(filas, 2, figsize=(6.6, 2.6 * filas), squeeze=False)
    for a in ax.ravel()[len(paneles):]:
        a.axis("off")
    for a, (exp, titulo, log) in zip(ax.ravel(), paneles):
        s = media_std_por_semilla(leer(exp, "evaluacion"), ["retorno"], ["valor"])
        color = COLORES["qlearning"] if "Q-learning" in titulo else COLORES["double_dqn"]
        a.errorbar(s.index, s[("retorno", "mean")], yerr=s[("retorno", "std")], marker="o",
                   color=color, capsize=3)
        mejor = s[("retorno", "mean")].idxmax()
        a.plot([mejor], [s.loc[mejor, ("retorno", "mean")]], "*", ms=12, color="k")
        if log:
            a.set_xscale("log")
            a.set_xticks(list(s.index), [f"{v:g}" for v in s.index], rotation=30)
            a.minorticks_off()
        a.set(title=titulo, xlabel="Valor", ylabel="Retorno de evaluación final")
        a.title.set_fontsize(8)
    fig.suptitle("Barridos de hiperparámetros (media ± d.t., 3 semillas; ★ = mejor)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{F}/barridos.png")
    plt.close(fig)


def rejilla_qlearning():
    """Mapa de calor del retorno final de Q-learning para cada combinación α × casillas."""
    ev = leer("rejilla_qlearning", "evaluacion")
    if ev is None:
        return
    ev[["alpha", "casillas"]] = ev.valor.str.split("|", expand=True).astype(float)
    s = ev.groupby(["casillas", "alpha", "semilla"]).retorno.mean().groupby(["casillas", "alpha"])
    media, std = s.mean().unstack(), s.std().unstack()
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    im = ax.imshow(media.values, origin="lower", cmap="viridis", aspect="auto")
    for i in range(media.shape[0]):
        for j in range(media.shape[1]):
            ax.text(j, i, f"{media.values[i, j]:.0f}\n±{std.values[i, j]:.0f}", ha="center",
                    va="center", fontsize=6.5, color="w" if media.values[i, j] < media.values.mean() else "k")
    i, j = np.unravel_index(np.nanargmax(media.values), media.shape)
    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="r", lw=2))
    ax.set_xticks(range(media.shape[1]), [f"{a:g}" for a in media.columns])
    ax.set_yticks(range(media.shape[0]), [f"{c:g}" for c in media.index])
    ax.set(xlabel="Tasa de aprendizaje α", ylabel="Casillas por eje (pos. y vel.)",
           title="Q-learning: retorno de evaluación final\n(media ± d.t., 3 semillas; □ = elegido)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Retorno")
    fig.tight_layout()
    fig.savefig(f"{F}/rejilla_qlearning.png")
    plt.close(fig)


def estilos_lambda():
    ev = leer("barrido_lambda", "evaluacion")
    if ev is None:
        return
    # Panel izquierdo: solo los λ con los que el agente llega casi siempre (éxito >= 90 %).
    llega = ev.groupby("valor").cima.mean()
    buenos = ev[ev.valor.isin(llega[llega >= 0.9].index) & (ev.cima == 1)]
    s = media_std_por_semilla(buenos, ["pasos", "energia"], ["valor"])
    pj = media_std_por_semilla(ev, ["pasos_pajara"], ["valor"])
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.9))
    ax[0].errorbar(s[("energia", "mean")], s[("pasos", "mean")], xerr=s[("energia", "std")],
                   yerr=s[("pasos", "std")], fmt="o-", color=COLORES["double_dqn"], capsize=3)
    for lam, fila in s.iterrows():
        ax[0].annotate(f"λ={lam:g}", (fila[("energia", "mean")], fila[("pasos", "mean")]),
                       textcoords="offset points", xytext=(0, 9), ha="center", fontsize=7)
    ax[0].set(title="Rápido frente a ahorrador", xlabel="Energía gastada (Σ fuerza²)",
              ylabel="Pasos hasta la cima")
    ax[1].bar([f"{v:g}" for v in pj.index], pj[("pasos_pajara", "mean")],
              yerr=pj[("pasos_pajara", "std")], color=COLORES["double_dqn"], capsize=3)
    ax[1].set(title="Tiempo en pájara", xlabel="Peso de la energía λ", ylabel="Pasos con la reserva vacía")
    fig.suptitle("Double DQN con distintos pesos de la energía (3 semillas)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{F}/estilos_lambda.png")
    plt.close(fig)


def moldeado():
    con, sin = leer("principal", "validacion"), leer("sin_moldeado", "validacion")
    if con is None or sin is None:
        return
    rejilla = np.arange(25_000, 1_000_001, 25_000)
    fig, ax = plt.subplots(figsize=(4.5, 3))
    for df, estilo, txt in [(con, "-", "con moldeado"), (sin, "--", "sin moldeado")]:
        for m in ["qlearning", "double_dqn"]:
            v = df[df.metodo == m]
            t = np.array([np.interp(rejilla, g.pasos_acum, g.retorno) for _, g in v.groupby("semilla")])
            ax.plot(rejilla, t.mean(0), estilo, color=COLORES[m], label=f"{NOMBRES[m]}, {txt}")
    ax.set(xlabel="Pasos de entorno", ylabel="Retorno de validación voraz",
           title="Efecto del moldeado de recompensa (5 semillas)", ylim=(-1100, 0))
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{F}/moldeado.png")
    plt.close(fig)


def politica_tabular():
    ruta = "modelos/principal/qlearning_s0.npz"
    if not os.path.exists(ruta):
        return
    ag = QLearning.desde_archivo(ruta)
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#08519c", "#6baed6", "#f0f0f0", "#fc9272", "#cb181d"])
    fig, ax = plt.subplots(1, 3, figsize=(10, 3))
    ext = [-1.2, 0.6, -0.07, 0.07]
    for a, k, txt in [(ax[0], 4, "reserva llena"), (ax[1], 0, "reserva casi vacía")]:
        q = ag.Q[:, :, k, :].copy()
        q[ag.N[:, :, k, :] == 0] = -np.inf
        pol = np.where(np.isfinite(q).any(-1), q.argmax(-1), np.nan)
        im = a.imshow(pol.T, origin="lower", extent=ext, aspect="auto", cmap=cmap, vmin=-0.5, vmax=4.5)
        a.set(title=f"Política aprendida ({txt})", xlabel="Posición x", ylabel="Velocidad v")
        a.axvline(0.45, color="k", ls=":", lw=0.8)
    cb = fig.colorbar(im, ax=ax[1], ticks=range(5))
    cb.ax.set_yticklabels(NOMBRES_ACCIONES, fontsize=7)
    v = np.where(ag.N[:, :, 4, :].sum(-1) > 0, ag.Q[:, :, 4, :].max(-1), np.nan)
    im2 = ax[2].imshow(v.T, origin="lower", extent=ext, aspect="auto", cmap="viridis")
    ax[2].set(title="V(s) = max Q (reserva llena)", xlabel="Posición x", ylabel="Velocidad v")
    fig.colorbar(im2, ax=ax[2])
    fig.suptitle("Q-learning, semilla 0 (celdas en blanco: nunca visitadas)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{F}/politica_qlearning.png")
    plt.close(fig)


def trayectorias():
    """Un episodio de cada agente: posición, reserva y fuerza en el tiempo."""
    import torch
    from ciclista.agentes import DQN, Heuristico
    agentes = {"heuristico": Heuristico()}
    if os.path.exists("modelos/principal/qlearning_s0.npz"):
        agentes["qlearning"] = QLearning.desde_archivo("modelos/principal/qlearning_s0.npz")
    if os.path.exists("modelos/principal/double_dqn_s0.pt"):
        agentes["double_dqn"] = DQN(ocultas=128)
        agentes["double_dqn"].red.load_state_dict(torch.load("modelos/principal/double_dqn_s0.pt"))
    fig, ax = plt.subplots(3, 1, figsize=(6.5, 5), sharex=True)
    for m, ag in agentes.items():
        env = CiclistaEnv(lambda_energia=0.5)
        obs, _ = env.reset(seed=10_000)
        xs, ws, fs = [obs[0]], [obs[2]], []
        fin = False
        while not fin:
            obs, _, te, tr, info = env.step(ag.actuar(obs, voraz=True))
            xs.append(obs[0]); ws.append(obs[2]); fs.append(info["fuerza"])
            fin = te or tr
        ax[0].plot(xs, color=COLORES[m], label=NOMBRES[m])
        ax[1].plot(ws, color=COLORES[m])
        ax[2].step(range(len(fs)), fs, color=COLORES[m], where="post", lw=0.9)
    ax[0].axhline(0.45, ls=":", color="k", lw=0.8)
    ax[0].set(ylabel="Posición x")
    ax[0].legend(fontsize=7)
    ax[1].set(ylabel="Reserva W' (0-1)")
    ax[2].set(ylabel="Fuerza aplicada", xlabel="Paso")
    fig.suptitle("Una subida de cada agente (misma salida, semilla 10000)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{F}/trayectorias.png")
    plt.close(fig)


if __name__ == "__main__":
    for f in [curvas_aprendizaje, tabla_final, barridos, rejilla_qlearning, estilos_lambda, moldeado,
              politica_tabular, trayectorias]:
        f()
    print("Figuras en", F)
