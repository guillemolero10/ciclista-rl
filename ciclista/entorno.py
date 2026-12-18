"""
Entorno «El ciclista que no se queda vacío».

No es un entorno nuevo: es una capa (wrapper) de Gymnasium encima de
MountainCarContinuous-v0. La física del valle (posición, velocidad, gravedad,
cima en x >= 0.45) es la de Gymnasium sin tocar. La capa añade tres cosas:

1. Acciones discretas: el ciclista elige uno de 5 niveles de fuerza en los
   pedales (negativo = empuja hacia la izquierda, positivo = hacia la derecha).
2. Una reserva de energía anaeróbica W' (como el modelo W'bal de fisiología
   del ciclismo): pedalear por encima del umbral CP la gasta, pedalear por
   debajo la recupera. Si se vacía, «pájara»: la fuerza queda limitada a CP.
3. Una recompensa propia: -1 por cada paso (queremos llegar rápido) menos
   lambda * fuerza^2 (queremos gastar poca energía). lambda es el peso del
   ahorro de energía y es uno de los hiperparámetros que barremos.

Observación que ve el agente: (posición, velocidad, reserva en [0, 1]).
"""
import gymnasium as gym
import numpy as np

# Los 5 niveles de fuerza. 0.4 es justo el umbral CP: se puede mantener sin gastar.
FUERZAS = np.array([-1.0, -0.4, 0.0, 0.4, 1.0], dtype=np.float32)
NOMBRES_ACCIONES = ["izq. a tope", "izq. suave", "no pedalear", "der. suave", "der. a tope"]


class CiclistaEnv(gym.Wrapper):
    def __init__(self, cp=0.4, reserva_max=36.0, recuperacion=0.5,
                 lambda_energia=0.5, max_pasos=999):
        env = gym.make("MountainCarContinuous-v0", max_episode_steps=max_pasos)
        super().__init__(env)
        self.cp = cp                        # umbral de potencia sostenible
        self.reserva_max = reserva_max      # tamaño de la reserva W'
        self.recuperacion = recuperacion    # ritmo al que se recupera
        self.lambda_energia = lambda_energia
        self.action_space = gym.spaces.Discrete(len(FUERZAS))
        bajo = np.array([-1.2, -0.07, 0.0], dtype=np.float32)
        alto = np.array([0.6, 0.07, 1.0], dtype=np.float32)
        self.observation_space = gym.spaces.Box(bajo, alto, dtype=np.float32)
        self.reserva = reserva_max

    def _obs(self, obs_base):
        return np.array([obs_base[0], obs_base[1], self.reserva / self.reserva_max],
                        dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.reserva = self.reserva_max
        return self._obs(obs), info

    def step(self, accion):
        fuerza = float(FUERZAS[accion])
        en_pajara = self.reserva <= 0.0
        if en_pajara:                       # sin reserva no se puede pasar de CP
            fuerza = float(np.clip(fuerza, -self.cp, self.cp))

        # Modelo W'bal simplificado: gastar por encima de CP, recuperar por debajo.
        exceso = abs(fuerza) - self.cp
        if exceso > 0:
            self.reserva -= exceso
        else:
            self.reserva += self.recuperacion * (-exceso)
        self.reserva = float(np.clip(self.reserva, 0.0, self.reserva_max))

        obs, _, terminado, truncado, info = self.env.step(np.array([fuerza], dtype=np.float32))
        recompensa = -1.0 - self.lambda_energia * fuerza ** 2
        info = dict(info, fuerza=fuerza, pajara=en_pajara, energia=fuerza ** 2,
                    cima=bool(terminado))
        return self._obs(obs), recompensa, terminado, truncado, info


def crear_entorno(cfg_entorno):
    """Crea el entorno a partir del bloque 'entorno' del YAML."""
    return CiclistaEnv(**cfg_entorno)
