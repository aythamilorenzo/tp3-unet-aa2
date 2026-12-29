**Language:** [English](README.md) | [Español](README.es.md)

# Segmentación semántica con U-Net (TP3 – AA2)

Notebook de Jupyter con los experimentos de la tercera práctica del curso de Algoritmos Avanzados II (AA2): un modelo U-Net para la segmentación semántica de imágenes de billetes.

## Contenido

- `unet_experiments.ipynb` — notebook completo: preprocesado, modelo, entrenamiento y experimentos.
- `images/`, `labels/` — imágenes y máscaras de ejemplo.
- `figures/` — estudios de canales y conexiones skip, junto con ejemplos de predicciones.
- `results/` — métricas en CSV de los experimentos de canales, semillas y skips.
- `memoria/` — informe del proyecto en LaTeX y PDF.

## Requisitos

- Python 3
- PyTorch, torchvision, NumPy, Matplotlib

## Uso

Abre el notebook y ejecuta las celdas en orden:

```bash
jupyter notebook unet_experiments.ipynb
```

## Autores

- Carlos Montesdeoca Vega
- Aythami Lorenzo Padilla