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
- `labels/money_008.png` (copia identica de money_007): sustituida por la
  etiqueta original del material de la asignatura (Moodle).

## Hecho

### Fase 0 - Entorno
- Repo clonado en la carpeta de trabajo; `__MACOSX/` eliminado.
- Jupyter instalado (`pip install notebook`); abrir con `python -m notebook`.
- Dataset verificado: train `images/` (001-004), test `test/` (005-008),
  masks `labels/` (001-008), todas 512x512.
- `labels/money_008.png` (antes copia de money_007): sustituida por la
  etiqueta original del material de la asignatura (Moodle); comprobada
  por overlay y cobertura (practicamente identica a la version manual).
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
- Resultados con 50 epocas: Dice 0.2575 / IoU 0.1479 -> INVALIDADOS: la
  binarizacion usaba sigmoid+round (umbral 0 en vez de 0.5) y esa media
  incluia a money_008 con la mascara equivocada. Ver commit `fix: binarize
  predictions at 0.5 to match mse training`. Las cifras oficiales son las de
  Fase 3 / Fase 4 (200 epocas, Kaggle).
- Diagnostico timeouts: kernels huerfanos de ejecuciones previas peleando por la
  GPU. Ejecutar el notebook de una sola vez o esperar a que muera el kernel anterior.

## Pendiente

### Fase 3 - Simplificacion progresiva de canales  → HECHO
- Variantes (encoder+decoder): [64,128,256,512,1024] (base) → [32,...] → [16,...]
  → [8,...] → [4,...] (extremo: hasta donde aguanta). 5 configuraciones.
- Contar parametros por variante; todas con 200 epocas y misma semilla.
- Resultado (Kaggle T4, 200 ep; datos en `results/results_channels.csv`):

  | config | params | Dice | IoU |
  |---|---|---|---|
  | [64..1024] | 31.043.521 | 0.9808 | 0.9624 |
  | [32..512] | 7.765.985 | 0.9857 | 0.9719 |
  | [16..256] | 1.944.049 | 0.9773 | 0.9558 |
  | [8..128] | 487.289 | 0.9756 | 0.9526 |
  | [4..64] | 122.461 | 0.8808 | 0.7952 |

- Lectura: degradacion suave hasta [8..]; [32..] supera al base (menos capacidad
  = menos sobreajuste con datos diminutos); [4..] cae claramente. Figura:
  `figures/channels_study.png`.
- Commit: `feat: add channel reduction study`

### Fase 4 - Ablacion de skip connections  → HECHO
- **Todas las combinaciones posibles** de 4 skips: 2^4 - 1 = 15 variantes
  (sin elegir a dedo), organizadas por nivel:
  - quitar 1 (4 variantes): cual duele mas
  - quitar 2 (6 variantes): detalle vs contexto, interacciones
  - quitar 3 (4 variantes): con cual unico se salva la red
  - quitar 4 (1 variante): degradacion total
- Ajustar canales del decoder cuando no hay skip (flag `use_skip` en decoder_block).
- Mismo protocolo que Fase 3 (200 ep, misma semilla). Resultado (Kaggle T4;
  tabla completa en `results/results_skips.csv`, figura `figures/skips_study.png`):
  - 0 skips: Dice 0.9570 (peor configuracion valida)
  - 1-3 skips: Dice 0.9703 - 0.9902 (mejor: solo s2 = 0.9902)
  - ANOMALIA `(False,True,True,False)` (sem 42): Dice 0.0040 con loss_final
    0.00164 -> memorizacion extrema por trayectoria de optimizacion. NO es
    fragilidad de la configuracion: con semillas 43/44 da 0.9909/0.9892
    (ver Extra). Varianza de semilla (1 de 3).
- Commit: `feat: add skip connection ablation study`

### Extra - Control de semillas  → HECHO
- baseline (4 skips) + `(False,True,True,False)` con semillas 42/43/44 (6 runs).
- Resultado (`results/results_seeds.csv`):
  - baseline: Dice 0.9808 / 0.9867 / 0.9745 -> ruido entre semillas ≈ ±0.006
  - `(False,True,True,False)`: 0.0040 (sem 42, colapso) / 0.9909 (sem 43) /
    0.9892 (sem 44)
- Clasificacion: el colapso NO es fragilidad de la configuracion sino **varianza
  de semilla** (1 de 3): loss_final 0.00164 (fit de train) + test dice 0.004 =
  memorizacion extrema por trayectoria de optimizacion desfavorable (landscape
  no convexo + inicializacion). La misma arquitectura llega a 0.99 con otras
  semillas.
- Lectura para la memoria: diferencias < ~0.006 entre configuraciones son ruido
  de semilla; solo interpretar deltas mayores.
- Commit: `feat: add seed robustness study`

### Fase 5 - Cierre
- HECHO: experimentos finales (baseline + 5 canales + 15 skips) corrieron en
  Kaggle T4 a 200 ep; resultados en `results/` y figuras en `figures/`.
- HECHO: estudio de semillas (Extra) y memoria en LaTeX (`memoria/memoria.tex`
  + PDF compilado).
- `model_unet_coins.pth` ya esta en `.gitignore`.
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
