"""
Los cuatro agentes del trabajo.

- Aleatorio  : baseline 1, elige una fuerza al azar.
- Heuristico : baseline 2, regla fija "empuja a tope en el sentido en que te mueves".
- QLearning  : método 1, Q-learning tabular sobre el estado discretizado (visto en clase).
- DQN        : método 2, Deep Q-Network con la opción Double DQN (no visto en clase).

Todos tienen la misma interfaz:
    accion = agente.actuar(obs, voraz)        # voraz=True -> evaluación (epsilon = 0)
    agente.aprender(obs, a, r, obs2, terminado)
"""
import copy
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from .entorno import FUERZAS

N_ACCIONES = len(FUERZAS)


class Aleatorio:
    def __init__(self, semilla=0, **_):
        self.rng = np.random.default_rng(semilla)

    def actuar(self, obs, voraz=False):
        return int(self.rng.integers(N_ACCIONES))

    def aprender(self, *args):
        pass

    def estado(self):
        return None

    def cargar(self, estado):
        pass


class Heuristico:
    """Bombeo de energía: empujar a tope a favor de la velocidad. Ignora la reserva."""
    def __init__(self, **_):
        pass

    def actuar(self, obs, voraz=False):
        return N_ACCIONES - 1 if obs[1] >= 0 else 0

    def aprender(self, *args):
        pass

    def estado(self):
        return None

    def cargar(self, estado):
        pass


class EpsilonLineal:
    """epsilon baja en línea recta de eps_ini a eps_fin durante una fracción de los pasos."""
    def __init__(self, eps_ini, eps_fin, pasos_decaimiento):
        self.eps_ini, self.eps_fin, self.n = eps_ini, eps_fin, max(1, pasos_decaimiento)

    def __call__(self, paso):
        f = min(1.0, paso / self.n)
        return self.eps_ini + f * (self.eps_fin - self.eps_ini)


# ----------------------------------------------------------------------------------
# Método 1: Q-learning tabular con el estado discretizado
# ----------------------------------------------------------------------------------
class QLearning:
    def __init__(self, bins_pos=20, bins_vel=20, bins_reserva=5, alpha=0.1, gamma=0.99,
                 eps_ini=1.0, eps_fin=0.01, pasos_decaimiento=200_000, semilla=0, **_):
        self.bins = (bins_pos, bins_vel, bins_reserva)
        # Límites de cada variable (los de MountainCar y la reserva normalizada).
        self.bajo = np.array([-1.2, -0.07, 0.0])
        self.alto = np.array([0.6, 0.07, 1.0])
        # Q empieza a 0. Como todas las recompensas son negativas, 0 es "optimista":
        # lo no probado parece mejor que lo probado, y eso empuja a explorar.
        self.Q = np.zeros(self.bins + (N_ACCIONES,))
        # N cuenta cuántas veces se ha probado cada acción en cada celda.
        self.N = np.zeros(self.bins + (N_ACCIONES,), dtype=np.int64)
        self.alpha, self.gamma = alpha, gamma
        self.epsilon = EpsilonLineal(eps_ini, eps_fin, pasos_decaimiento)
        self.paso = 0
        self.rng = np.random.default_rng(semilla)

    def discretizar(self, obs):
        """Convierte (x, v, reserva) continuos en los índices de una celda de la tabla."""
        f = (np.asarray(obs, dtype=np.float64) - self.bajo) / (self.alto - self.bajo)
        idx = (f * np.array(self.bins)).astype(int)
        return tuple(np.clip(idx, 0, np.array(self.bins) - 1))

    def actuar(self, obs, voraz=False):
        if not voraz and self.rng.random() < self.epsilon(self.paso):
            return int(self.rng.integers(N_ACCIONES))
        s = self.discretizar(obs)
        q = self.Q[s].copy()
        if voraz and self.N[s].any():
            # En evaluación no aprendemos, así que el optimismo ya no sirve: una acción
            # nunca probada (Q = 0) parecería la mejor y el ciclista se quedaría atascado
            # repitiéndola. Solo cuentan las acciones que se han probado alguna vez.
            q[self.N[s] == 0] = -np.inf
        # Si hay empate (p. ej. celda sin visitar), desempatamos al azar.
        return int(self.rng.choice(np.flatnonzero(q == q.max())))

    def aprender(self, obs, a, r, obs2, terminado):
        s, s2 = self.discretizar(obs), self.discretizar(obs2)
        # Objetivo de Q-learning: r + gamma * max_a' Q(s', a'). Si es la cima, no hay futuro.
        objetivo = r if terminado else r + self.gamma * self.Q[s2].max()
        self.Q[s + (a,)] += self.alpha * (objetivo - self.Q[s + (a,)])
        self.N[s + (a,)] += 1
        self.paso += 1

    def estado(self):
        return (self.Q.copy(), self.N.copy())

    def cargar(self, estado):
        self.Q, self.N = estado[0].copy(), estado[1].copy()

    def guardar(self, ruta):
        np.savez_compressed(ruta, Q=self.Q, N=self.N)

    @classmethod
    def desde_archivo(cls, ruta):
        """Carga una tabla guardada; el número de casillas se lee de su forma."""
        d = np.load(ruta)
        ag = cls(*d["Q"].shape[:3])
        ag.Q, ag.N = d["Q"], d["N"]
        return ag


# ----------------------------------------------------------------------------------
# Método 2: DQN y Double DQN
# ----------------------------------------------------------------------------------
class RedQ(nn.Module):
    """Perceptrón 3 -> oculta -> oculta -> 5: un valor Q por cada fuerza."""
    def __init__(self, ocultas=64):
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(3, ocultas), nn.ReLU(),
            nn.Linear(ocultas, ocultas), nn.ReLU(),
            nn.Linear(ocultas, N_ACCIONES),
        )
        # Normalización fija de la entrada a [-1, 1] aprox. (la velocidad es ~0.07,
        # sin esto la red casi no "vería" la velocidad).
        self.register_buffer("centro", torch.tensor([-0.3, 0.0, 0.5]))
        self.register_buffer("escala", torch.tensor([0.9, 0.07, 0.5]))

    def forward(self, x):
        return self.red((x - self.centro) / self.escala)


class Memoria:
    """Memoria de repetición (replay buffer) circular."""
    def __init__(self, capacidad):
        self.datos = deque(maxlen=capacidad)

    def guardar(self, *transicion):
        self.datos.append(transicion)

    def muestra(self, n):
        lote = random.sample(self.datos, n)
        s, a, r, s2, t = zip(*lote)
        return (torch.tensor(np.array(s), dtype=torch.float32),
                torch.tensor(a, dtype=torch.int64),
                torch.tensor(r, dtype=torch.float32),
                torch.tensor(np.array(s2), dtype=torch.float32),
                torch.tensor(t, dtype=torch.float32))

    def __len__(self):
        return len(self.datos)


class DQN:
    def __init__(self, double=True, ocultas=64, lr=1e-3, gamma=0.99, tam_lote=64,
                 tam_memoria=50_000, inicio_aprendizaje=1_000, frec_entreno=1,
                 frec_objetivo=500, eps_ini=1.0, eps_fin=0.01, pasos_decaimiento=100_000,
                 semilla=0, **_):
        torch.manual_seed(semilla)
        self.double = double
        self.red = RedQ(ocultas)
        self.objetivo = RedQ(ocultas)          # red objetivo: copia "congelada" de la red
        self.objetivo.load_state_dict(self.red.state_dict())
        self.opt = torch.optim.Adam(self.red.parameters(), lr=lr)
        self.memoria = Memoria(tam_memoria)
        self.gamma, self.tam_lote = gamma, tam_lote
        self.inicio, self.frec_entreno, self.frec_objetivo = inicio_aprendizaje, frec_entreno, frec_objetivo
        self.epsilon = EpsilonLineal(eps_ini, eps_fin, pasos_decaimiento)
        self.paso = 0
        self.rng = np.random.default_rng(semilla)

    def actuar(self, obs, voraz=False):
        if not voraz and self.rng.random() < self.epsilon(self.paso):
            return int(self.rng.integers(N_ACCIONES))
        with torch.no_grad():
            q = self.red(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(q.argmax(1).item())

    def aprender(self, obs, a, r, obs2, terminado):
        self.memoria.guardar(obs, a, r, obs2, float(terminado))
        self.paso += 1
        toca_objetivo = self.paso % self.frec_objetivo == 0
        if len(self.memoria) < self.inicio or self.paso % self.frec_entreno:
            # La red objetivo se copia cada frec_objetivo pasos de ENTORNO, también en los
            # pasos en que no se entrena. (Antes solo se comprobaba en los pasos de
            # entrenamiento, 1 de cada frec_entreno = 4, y un valor como 250 acababa
            # siendo 500.)
            if toca_objetivo:
                self.objetivo.load_state_dict(self.red.state_dict())
            return
        s, a_, r_, s2, t = self.memoria.muestra(self.tam_lote)
        q = self.red(s).gather(1, a_.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if self.double:
                # DOUBLE DQN (van Hasselt et al., 2016): la red online ELIGE la mejor
                # acción en s' y la red objetivo la EVALÚA. Así se corrige la
                # sobreestimación que provoca usar max sobre valores con ruido.
                a2 = self.red(s2).argmax(1, keepdim=True)
                q2 = self.objetivo(s2).gather(1, a2).squeeze(1)
            else:
                # DQN clásico (Mnih et al., 2015): la red objetivo elige y evalúa.
                q2 = self.objetivo(s2).max(1).values
            y = r_ + self.gamma * (1.0 - t) * q2
        perdida = nn.functional.smooth_l1_loss(q, y)   # pérdida de Huber, como en el T7
        self.opt.zero_grad()
        perdida.backward()
        nn.utils.clip_grad_norm_(self.red.parameters(), 10.0)
        self.opt.step()
        if toca_objetivo:
            self.objetivo.load_state_dict(self.red.state_dict())

    def estado(self):
        return copy.deepcopy(self.red.state_dict())

    def cargar(self, estado):
        self.red.load_state_dict(estado)

    def guardar(self, ruta):
        torch.save(self.red.state_dict(), ruta)


def crear_agente(nombre, params, semilla):
    clases = {"aleatorio": Aleatorio, "heuristico": Heuristico,
              "qlearning": QLearning, "dqn": DQN}
    return clases[nombre](semilla=semilla, **params)
