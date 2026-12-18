"""
Lanza un experimento descrito en un YAML de configs/.

    python experimento.py configs/principal.yaml
    python experimento.py configs/barrido_alpha.yaml --procesos 8

Cada combinación (método o valor del barrido) x semilla es una ejecución
independiente; se reparten entre varios procesos para ir más rápido.
Resultados en crudo (CSV) en resultados/<nombre>/ y modelos en modelos/<nombre>/.
"""
import argparse
import copy
import itertools
import json
import os
import platform
import time
from multiprocessing import Pool

import pandas as pd
import yaml

from ciclista.entrenamiento import entrenar


def poner(cfg, ruta, valor):
    """poner(cfg, 'params.alpha', 0.1) -> cfg['params']['alpha'] = 0.1"""
    *camino, clave = ruta.split(".")
    for c in camino:
        cfg = cfg.setdefault(c, {})
    cfg[clave] = valor


def preparar_trabajos(cfg):
    """Convierte el YAML en una lista de ejecuciones."""
    trabajos = []
    base = dict(entorno=cfg["entorno"], entrenamiento=cfg["entrenamiento"])
    if "rejilla" in cfg:
        # Rejilla: todas las combinaciones de dos (o más) hiperparámetros.
        g = cfg["rejilla"]
        nombres = list(g["parametros"])
        for combo in itertools.product(*g["parametros"].values()):
            run = copy.deepcopy(base)
            run.update(copy.deepcopy(cfg["metodos"][g["metodo"]]))
            for nombre, valor in zip(nombres, combo):
                for r in (nombre if isinstance(nombre, tuple) else nombre.split("+")):
                    poner(run, r, valor)
            run["metodo"], run["valor"] = g["metodo"], "|".join(map(str, combo))
            trabajos.append(run)
    elif "barrido" in cfg:
        b = cfg["barrido"]
        rutas = b["parametro"] if isinstance(b["parametro"], list) else [b["parametro"]]
        for valor in b["valores"]:
            run = copy.deepcopy(base)
            run.update(copy.deepcopy(cfg["metodos"][b["metodo"]]))
            for r in rutas:
                poner(run, r, valor)
            run["metodo"], run["valor"] = b["metodo"], valor
            trabajos.append(run)
    else:
        for nombre, m in cfg["metodos"].items():
            run = copy.deepcopy(base)
            run.update(copy.deepcopy(m))
            run["metodo"], run["valor"] = nombre, None
            trabajos.append(run)
    return [dict(t, semilla=s, experimento=cfg["nombre"],
                 guardar_modelo=cfg.get("guardar_modelos", False))
            for t in trabajos for s in cfg["semillas"]]


def ejecutar(t):
    e = t["entrenamiento"]
    agente, curva, val, ev, seg = entrenar(
        t["entorno"], t["agente"], t.get("params", {}), e["pasos"], t["semilla"],
        e["episodios_eval"], moldeado=t.get("moldeado", e.get("moldeado", 0.0)),
        validar_cada=e["validar_cada"], episodios_validacion=e["episodios_validacion"])
    etiqueta = dict(experimento=t["experimento"], metodo=t["metodo"],
                    valor=t["valor"], semilla=t["semilla"])
    if t["guardar_modelo"] and t["agente"] in ("qlearning", "dqn"):
        carpeta = os.path.join("modelos", t["experimento"])
        os.makedirs(carpeta, exist_ok=True)
        ext = ".npz" if t["agente"] == "qlearning" else ".pt"
        agente.guardar(os.path.join(carpeta, f"{t['metodo']}_s{t['semilla']}{ext}"))
    print(f"  {t['metodo']:<12} valor={t['valor']!s:<8} semilla={t['semilla']}  {seg:6.0f} s",
          flush=True)
    return ([dict(etiqueta, **c) for c in curva], [dict(etiqueta, **v) for v in val],
            [dict(etiqueta, episodio=i, **x) for i, x in enumerate(ev)],
            dict(etiqueta, segundos=seg))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    trabajos = preparar_trabajos(cfg)
    print(f"{cfg['nombre']}: {len(trabajos)} ejecuciones en {args.procesos} procesos")
    t0 = time.time()
    with Pool(args.procesos) as pool:
        salidas = pool.map(ejecutar, trabajos, chunksize=1)
    carpeta = os.path.join("resultados", cfg["nombre"])
    os.makedirs(carpeta, exist_ok=True)
    for i, nombre in enumerate(["curvas", "validacion", "evaluacion"]):
        filas = [fila for s in salidas for fila in s[i]]
        pd.DataFrame(filas).to_csv(os.path.join(carpeta, f"{nombre}.csv"), index=False)
    pd.DataFrame([s[3] for s in salidas]).to_csv(os.path.join(carpeta, "tiempos.csv"), index=False)
    with open(os.path.join(carpeta, "config_usada.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    with open(os.path.join(carpeta, "hardware.json"), "w") as f:
        json.dump(dict(maquina=platform.platform(), procesador=platform.processor(),
                       nucleos=os.cpu_count(), procesos=args.procesos,
                       minutos_totales=round((time.time() - t0) / 60, 1)), f, indent=2)
    print(f"Hecho en {(time.time() - t0) / 60:.1f} min -> {carpeta}")


if __name__ == "__main__":
    main()
