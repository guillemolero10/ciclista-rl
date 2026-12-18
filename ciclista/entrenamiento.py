"""
Bucle de entrenamiento y evaluación, común a todos los agentes.

Reglas que se cumplen aquí (y que pide el enunciado):
- Todos los métodos tienen el MISMO presupuesto de pasos de entorno.
- Semillas fijadas en random, NumPy, PyTorch y el entorno.
- La evaluación final es aparte del entrenamiento, en modo voraz (epsilon = 0) y con
  semillas de entorno distintas (10000, 10001, ...) a las de entrenamiento.
"""
import copy
import random
import time

import numpy as np
import torch

from .agentes import crear_agente
from .entorno import crear_entorno

SEMILLA_EVAL = 10_000        # semillas de la evaluación final (test)
SEMILLA_VALIDACION = 20_000  # semillas de las evaluaciones intermedias (validación)


def fijar_semillas(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)


def potencial(obs, escala):
    """Energía mecánica del ciclista (cinética + potencial), reescalada a [0, escala].

    En MountainCar la velocidad cambia como v' = v + 0.0015*F - 0.0025*cos(3x),
    así que la energía potencial es U(x) = 0.0025*sin(3x)/3 y la cinética v^2/2.
    Va de ~-0.00083 (quieto en el fondo) a ~+0.0033 (velocidad máxima).
    """
    x, v = float(obs[0]), float(obs[1])
    e = 0.5 * v * v + 0.0025 * np.sin(3 * x) / 3
    return escala * (e + 0.00083) / 0.0025


def jugar_episodio(env, agente, voraz, aprender, semilla=None, moldeado=0.0, gamma=0.99):
    """Juega un episodio completo y devuelve sus métricas.

    Si moldeado > 0 el agente aprende con la recompensa moldeada por potencial
    (Ng, Harada y Russell, 1999): r + gamma*Phi(s') - Phi(s), con Phi(final) = 0.
    Este moldeado no cambia cuál es la política óptima, solo da pistas antes.
    Las métricas que se guardan usan SIEMPRE la recompensa original.
    """
    obs, _ = env.reset(seed=semilla)
    retorno, pasos, energia, pasos_pajara, cima = 0.0, 0, 0.0, 0, False
    terminado = truncado = False
    while not (terminado or truncado):
        a = agente.actuar(obs, voraz=voraz)
        obs2, r, terminado, truncado, info = env.step(a)
        if aprender:
            # Solo "terminado" (llegar a la cima) corta el futuro. Si se acaba el
            # tiempo (truncado) el estado no es final, así que seguimos haciendo bootstrap.
            r_aprender = r
            if moldeado > 0:
                phi2 = 0.0 if terminado else potencial(obs2, moldeado)
                r_aprender = r + gamma * phi2 - potencial(obs, moldeado)
            agente.aprender(obs, a, r_aprender, obs2, terminado)
        obs = obs2
        retorno += r
        pasos += 1
        energia += info["energia"]
        pasos_pajara += int(info["pajara"])
        cima = info["cima"]
    return dict(retorno=retorno, pasos=pasos, energia=energia,
                pasos_pajara=pasos_pajara, cima=int(cima))


def evaluar(cfg_entorno, agente, n_episodios, semilla_base=SEMILLA_EVAL):
    """Evaluación voraz (epsilon = 0), sin aprender, con semillas fijas."""
    env = crear_entorno(cfg_entorno)
    return [jugar_episodio(env, agente, voraz=True, aprender=False, semilla=semilla_base + i)
            for i in range(n_episodios)]


def entrenar(cfg_entorno, agente_nombre, params, pasos_totales, semilla, episodios_eval,
             moldeado=0.0, validar_cada=25_000, episodios_validacion=10):
    """Entrena un agente con una semilla.

    Cada `validar_cada` pasos se hace una validación voraz con semillas propias
    (20000, 20001, ...) y se guarda una copia del agente si es la mejor hasta ahora.
    Al acabar el presupuesto, la mejor copia se evalúa con las semillas de test
    (10000, ...), que no se han usado para elegir nada.

    Devuelve (agente, curva de entrenamiento, curva de validación, evaluación, segundos).
    """
    torch.set_num_threads(1)
    fijar_semillas(semilla)
    env = crear_entorno(cfg_entorno)
    env.action_space.seed(semilla)
    agente = crear_agente(agente_nombre, copy.deepcopy(params), semilla)
    curva, validacion = [], []
    pasos_acum, episodio, proxima_val = 0, 0, validar_cada
    mejor_ret, mejor_estado = -np.inf, agente.estado()
    t0 = time.time()
    while pasos_acum < pasos_totales:
        # Solo el primer reset lleva semilla; los siguientes siguen la misma secuencia aleatoria.
        m = jugar_episodio(env, agente, voraz=False, aprender=True,
                           semilla=semilla if episodio == 0 else None,
                           moldeado=moldeado, gamma=params.get("gamma", 0.99))
        pasos_acum += m["pasos"]
        episodio += 1
        curva.append(dict(episodio=episodio, pasos_acum=pasos_acum, **m))
        if pasos_acum >= proxima_val or pasos_acum >= pasos_totales:
            proxima_val += validar_cada
            val = evaluar(cfg_entorno, agente, episodios_validacion, SEMILLA_VALIDACION)
            ret = float(np.mean([v["retorno"] for v in val]))
            validacion.append(dict(pasos_acum=pasos_acum, retorno=ret,
                                   cima=float(np.mean([v["cima"] for v in val]))))
            if ret > mejor_ret:
                mejor_ret, mejor_estado = ret, agente.estado()
    segundos = time.time() - t0
    agente.cargar(mejor_estado)
    evaluacion = evaluar(cfg_entorno, agente, episodios_eval)
    return agente, curva, validacion, evaluacion, segundos
