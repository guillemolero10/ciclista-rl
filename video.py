"""
Vídeo (GIF) del agente en acción para la exposición, con la barra de reserva encima.

    python video.py double_dqn     # o qlearning, heuristico
"""
import sys

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from ciclista.agentes import DQN, Heuristico, QLearning
from ciclista.entorno import CiclistaEnv


def cargar(nombre):
    if nombre == "heuristico":
        return Heuristico()
    if nombre == "qlearning":
        return QLearning.desde_archivo("modelos/principal/qlearning_s0.npz")
    ag = DQN(ocultas=128)
    ag.red.load_state_dict(torch.load(f"modelos/principal/{nombre}_s0.pt"))
    return ag


def main(nombre):
    ag = cargar(nombre)
    env = CiclistaEnv(lambda_energia=0.5)
    env.env.unwrapped.render_mode = "rgb_array"
    obs, _ = env.reset(seed=10_000)
    fotos, paso, fin = [], 0, False
    while not fin:
        img = Image.fromarray(env.env.unwrapped.render())
        d = ImageDraw.Draw(img)
        w = float(obs[2])
        color = (0, 158, 115) if w > 0.3 else (230, 159, 0) if w > 0 else (204, 0, 0)
        d.rectangle([20, 20, 220, 40], outline=(0, 0, 0))
        d.rectangle([20, 20, 20 + int(200 * w), 40], fill=color)
        d.text((230, 24), "PAJARA" if w <= 0 else f"reserva {100 * w:.0f}%", fill=(0, 0, 0))
        d.text((20, 48), f"{nombre}  paso {paso}", fill=(0, 0, 0))
        fotos.append(np.array(img))
        obs, _, te, tr, _ = env.step(ag.actuar(obs, voraz=True))
        paso += 1
        fin = te or tr
    imageio.mimsave(f"figuras/demo_{nombre}.gif", fotos, duration=1 / 30, loop=0)
    print(f"figuras/demo_{nombre}.gif: {paso} pasos")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "double_dqn")
