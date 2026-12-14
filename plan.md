# TP3 - U-Net (AA2) - Plan de trabajo

Repo: https://github.com/aythamilorenzo/tp3-unet-aa2
Notebook unico: `nb-09-U-net.ipynb` (una seccion por fase, comentada)

## Decisiones del equipo
- Todo en UN solo notebook, comentando cada paso.
- Commits en ingles con convencion (feat/fix/chore/docs/refactor) y SOLO cuando se autorice.
- Commits **atomicos**: cada commit refleja una version real y ejecutable del
  codigo; un cambio coherente por commit (sin megacommits).
- Metricas: Dice + IoU ademas de la comparacion visual.
- Epocas: **200 para TODOS los experimentos finales** (tablas de la memoria).
  El dev solo verifica que el codigo funciona: test de construccion (1 paso
  adelante/atras por variante) + ~10 ep en 2-3 configs; nada del dev se cita
  en la memoria.
- Reproducibilidad: seed 42 + `torch.backends.cudnn.deterministic=True` +
  `benchmark=False` (repetible en la MISMA plataforma; entre GPUs hay pequenas
  diferencias -> todas las tablas finales salen de UNA plataforma: Kaggle).
- Hardware: runs finales en **Kaggle/Colab** (T4 15GB, batch 4); el portatil
  (RTX 2060, 6GB) solo para desarrollo (batch 4 pagina memoria en WSL y va lento).
- Extra opcional: baseline con 3 semillas (42,43,44) para estimar el ruido
  entre semillas. Decidir al final si hay tiempo/cuota.
- Memoria final en LaTeX (Overleaf), fuera del alcance por ahora.
- `labels/money_008.png` (copia identica de money_007): ya arreglada con
  `tools/make_label_008.py` (anotacion manual: circulos + recorte del billete).

## Hecho

### Fase 0 - Entorno
- Repo clonado en la carpeta de trabajo; `__MACOSX/` eliminado.
- Jupyter instalado (`pip install notebook`); abrir con `python -m notebook`.
- Dataset verificado: train `images/` (001-004), test `test/` (005-008),
  masks `labels/` (001-008), todas 512x512.
- `labels/money_008.png` regenerada (antes copia de money_007) con
  `tools/make_label_008.py`: anotacion manual (circulos por cierre de 3
  puntos + recorte del billete), misma convencion; verificada por overlay
  y cobertura.
- CUDA OK (RTX 4070). Portatil: RTX 2060 6GB (ver Decisiones).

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
  en fondo; subira con 200 epocas). OJO: esa media incluia a money_008 con la
  mascara equivocada; re-ejecutar para refrescar las metricas.
- Diagnostico timeouts: kernels huerfanos de ejecuciones previas peleando por la
  GPU. Ejecutar el notebook de una sola vez o esperar a que muera el kernel anterior.

## Pendiente

### Fase 3 - Simplificacion progresiva de canales
- Variantes (encoder+decoder): [64,128,256,512,1024] (base) → [32,...] → [16,...]
  → [8,...] → [4,...] (extremo: hasta donde aguanta). 5 configuraciones.
- Contar parametros por variante; todas con 200 epocas y misma semilla.
- Tabla comparativa (params, tiempo, Dice/IoU medios) + grafico.
- Commit: `feat: add channel reduction study`

### Fase 4 - Ablacion de skip connections
- **Todas las combinaciones posibles** de 4 skips: 2^4 - 1 = 15 variantes
  (sin elegir a dedo), organizadas por nivel:
  - quitar 1 (4 variantes): cual duele mas
  - quitar 2 (6 variantes): detalle vs contexto, interacciones
  - quitar 3 (4 variantes): con cual unico se salva la red
  - quitar 4 (1 variante): degradacion total
- Ajustar canales del decoder cuando no hay skip (flag `use_skip` en decoder_block).
- Mismo protocolo que Fase 3 (200 ep, misma semilla): tabla + figuras de degradacion.
- Commit: `feat: add skip connection ablation study`

### Fase 5 - Cierre
- Ejecutar TODOS los experimentos finales (baseline + 5 canales + 15 skips)
  con 200 epocas en **Kaggle/Colab** (mismo entorno para toda la tabla final).
- Figuras exportadas a `figures/` para la memoria; tabla final en plan.md.
- `model_unet_coins.pth` ya esta en `.gitignore`.
- Memoria en Overleaf (posterior).
- Push cuando se autorice.

## Como ejecutar
- Desarrollo (portatil): `python -m notebook` desde la carpeta; ejecutar en corto
  (~10 ep, solo para verificar).
- Final: subir el repo a Kaggle/Colab y ejecutar el notebook completo a 200 ep
  (batch 4; sin cambios de codigo: rutas relativas). Descargar results.csv,
  figures/ y el cuaderno ejecutado.
- Automatico local: `python -m nbconvert --to notebook --execute --inplace nb-09-U-net.ipynb --ExecutePreprocessor.timeout=3000`
  (ojo: matar kernels huerfanos si falla).

## Notas / avisos
- `nb-09-U-net.ipynb`: aviso de validacion de nbconvert por campo `id` (inofensivo;
  el original era nbformat 4.0).
- El PDF del profesor queda fuera del repo (untracked).
