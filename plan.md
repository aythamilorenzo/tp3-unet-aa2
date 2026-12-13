# TP3 - U-Net (AA2) - Plan de trabajo

Repo: https://github.com/aythamilorenzo/tp3-unet-aa2
Notebook unico: `nb-09-U-net.ipynb` (una seccion por fase, comentada)

## Decisiones del equipo
- Todo en UN solo notebook, comentando cada paso.
- Commits en ingles con convencion (feat/fix/chore/docs/refactor) y SOLO cuando se autorice.
- Metricas: Dice + IoU ademas de la comparacion visual.
- Epocas: **50 para iterar**; al final (Fase 5) reentrenar baseline + variantes
  clave con **200** para la memoria.
- Memoria final en LaTeX (Overleaf), fuera del alcance por ahora.
- `labels/money_008.png` (copia identica de money_007) lo arregla [compañero].

## Hecho

### Fase 0 - Entorno
- Repo clonado en la carpeta de trabajo; `__MACOSX/` eliminado.
- Jupyter instalado (`pip install notebook`); abrir con `python -m notebook`.
- Dataset verificado: train `images/` (001-004), test `test/` (005-008),
  masks `labels/` (001-008), todas 512x512.
- CUDA OK (RTX 4070).

### Fase 1 - Arreglos del codigo base  → commit `fix: correct dataset paths and train and test split`
- Rutas `./data/Synthetic/*` (inexistentes) → `./images` y `./test` con `./labels`.
- Split correcto: train 001-004, test 005-008 (antes entrenaba y evaluaba con lo mismo).
- Limpieza: seed 42, `.to(torch.float32)`, `model.train()`, `torch.no_grad()`,
  print de loss cada 10 epocas.
- Sin tocar arquitectura, MSELoss, Adam ni hiperparametros.

### Fase 2 - Metricas + figuras  → commit `feat: add dice and iou metrics with result figures`
- `dice_coeff()` e `iou_score()` propios (sin dependencias nuevas).
- Tabla Dice/IoU por imagen de test + media (pandas).
- Figuras imagen | GT | prediccion por imagen.
- Resultados con 50 epocas: **Dice medio 0.2575 / IoU 0.1479** (falsos positivos
  en fondo; subira con 200 epocas).
- Diagnostico timeouts: kernels huerfanos de ejecuciones previas peleando por la
  GPU. Ejecutar el notebook de una sola vez o esperar a que muera el kernel anterior.

## Pendiente

### Fase 3 - Simplificacion progresiva de canales
- Variantes (encoder+decoder): [64,128,256,512,1024] (base) → [32,...] → [16,...] → [8,...].
- Contar parametros por variante, entrenar con 50 epocas y misma semilla.
- Tabla comparativa (params, tiempo, Dice/IoU medios) + grafico.
- Commit: `feat: add progressive channel reduction variants`

### Fase 4 - Ablacion de skip connections
- Variantes: 4 skips (base) → 2 → 0 (ajustando canales del decoder cuando no hay skip).
- Mismo protocolo que Fase 3: tabla + figuras mostrando la degradacion.
- Commit: `feat: add skip connection ablation study`

### Fase 5 - Cierre
- Reentrenar baseline + variantes clave con 200 epocas y dejar esos outputs.
- Figuras exportadas a `figures/` para la memoria.
- `model_unet_coins.pth` ya esta en `.gitignore`.
- Memoria en Overleaf (posterior).
- Push cuando se autorice.

## Como ejecutar
- Interactivo: `python -m notebook` desde la carpeta.
- Automatico: `python -m nbconvert --to notebook --execute --inplace nb-09-U-net.ipynb --ExecutePreprocessor.timeout=3000`
  (ojo: puede tardar ~6 min con 50 epocas; matar kernels huerfanos si falla).

## Notas / avisos
- `nb-09-U-net.ipynb`: aviso de validacion de nbconvert por campo `id` (inofensivo;
  el original era nbformat 4.0).
- money_008 tiene metricas invalidas hasta que se corrija su mascara.
- El PDF del profesor queda fuera del repo (untracked).
