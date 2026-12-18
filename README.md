# El ciclista que no se queda vacío

Trabajo de **Introducción a la Inteligencia Artificial** (Grado en Ciencia de Datos e IA, UMH, curso 2026/27). Autor: Guillermo Molero.

Un ciclista está en el fondo de un valle y tiene que llegar a la cima de la derecha. La rampa es demasiado dura para subirla de golpe, así que hay que coger impulso subiendo primero por la otra ladera. En cada paso el ciclista elige con qué fuerza pedalear. Si aprieta por encima de su umbral, gasta una **reserva de energía** (el modelo W′ de la fisiología del ciclismo). Si la vacía, le da la **pájara** y solo puede pedalear suave. El objetivo es llegar arriba rápido y sin derrochar energía.

![demo](figuras/demo_double_dqn.gif)

## Qué hay

| Archivo | Qué hace |
|---|---|
| `ciclista/entorno.py` | El entorno: una capa (wrapper) sobre `MountainCarContinuous-v0` de Gymnasium que añade la reserva, la pájara, 5 niveles de fuerza y la recompensa tiempo + energía. |
| `ciclista/agentes.py` | Baselines (aleatorio y heurístico) y los dos métodos: **Q-learning** tabular y **Double DQN** (con la opción de DQN clásico para la ablación). |
| `ciclista/entrenamiento.py` | Bucle de entrenamiento, moldeado de recompensa por potencial, validación y evaluación voraz. |
| `experimento.py` | Lanza un experimento descrito en un YAML de `configs/`. |
| `figuras.py` | Genera las figuras y la tabla de la memoria a partir de `resultados/`. |
| `video.py` | GIF del agente entrenado. |
| `configs/` | Un YAML por experimento: hiperparámetros, semillas y presupuesto. |
| `resultados/` | Resultados en crudo (CSV) de todas las ejecuciones. `_barrido_objetivo_con_error/` es la ejecución anterior a corregir un fallo en la copia de la red objetivo (ver la memoria); no se usa en ninguna figura. |
| `modelos/` | Modelos entrenados del experimento principal (tabla Q y redes). |
| `memoria/` | Fuente LaTeX y PDF de la memoria. |

## Instalación

Probado con Python 3.11 en un MacBook con Apple M4 (10 núcleos, 16 GB), **solo CPU**.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducir los experimentos

Todo de una vez, figuras y GIF incluidos (≈ 1 h con 10 núcleos):

```bash
./reproducir.sh
```

O uno a uno:

```bash
python experimento.py configs/barrido_alpha.yaml     # Q-learning: α
python experimento.py configs/barrido_bins.yaml      # Q-learning: tamaño de la discretización
python experimento.py configs/barrido_lr.yaml        # Double DQN: tasa de aprendizaje
python experimento.py configs/barrido_objetivo.yaml  # Double DQN: frecuencia de la red objetivo
python experimento.py configs/barrido_lambda.yaml    # Double DQN: peso de la energía (estilos de corredor)
python experimento.py configs/rejilla_qlearning.yaml # Q-learning: rejilla α × casillas (fija los valores finales)
python experimento.py configs/principal.yaml         # comparación final, 5 semillas
python experimento.py configs/sin_moldeado.yaml      # ablación del moldeado de recompensa
python figuras.py
python video.py double_dqn
```

`--procesos N` fija cuántas ejecuciones van en paralelo (por defecto, núcleos − 1). Cada ejecución es independiente y tiene su semilla, así que el resultado no depende del número de procesos.

## Reproducibilidad

- Semillas fijadas en `random`, NumPy, PyTorch y el entorno (`reset(seed=...)`).
- Entrenamiento con semillas 0-4, validación con semillas de entorno 20000+ y evaluación final con 10000-10099. Las de evaluación no se usan para elegir nada.
- Todos los métodos tienen el mismo presupuesto: 1 000 000 de pasos de entorno.
- Toda la configuración está en los YAML; nada de hiperparámetros escritos a mano en el código.

## Resultados principales

Evaluación voraz de test (100 episodios × 5 semillas). Detalle en `figuras/tabla_resultados.csv` y en la memoria.

| Método | Retorno | Llega a la cima | Pasos | Pasos en pájara |
|---|---|---|---|---|
| Aleatorio | −1140.4 ± 0.2 | 0 % | — | 537 |
| Heurístico (a tope) | −152.3 ± 0.0 | 100 % | 118 | 58 |
| Q-learning (6×6×5, α = 0.2) | −101.8 ± 3.5 | 100 % | 74 | 0.4 |
| DQN | −95.5 ± 0.4 | 100 % | 70 | 0.0 |
| Double DQN | −95.7 ± 0.9 | 100 % | 69 | 0.7 |

## Uso de IA

El código se escribió con ayuda del asistente Claude (Claude Code), como se declara en la memoria.
