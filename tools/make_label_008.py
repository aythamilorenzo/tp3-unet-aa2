"""Regenera la etiqueta que faltaba: labels/money_008.png.

El archivo original era una copia exacta de money_007.png (error del dataset).
Este script permite recrearla a mano siguiendo la MISMA convención que el resto
de etiquetas del dataset:

  - Solo se marcan las monedas (no el billete, ni el paño, ni la madera).
  - Cada moneda es un circulo perfecto relleno (union de circulos si se solapan).
  - Las partes tapadas por el billete NO se marcan (recorte manual).

Uso interactivo (desde la raiz del repo):

    python tools/make_label_008.py

FLUJO:
  1. Clica 3+ puntos sobre el borde visible de una moneda.
  2. Enter: confirma la moneda (se ajusta un circulo a esos puntos).
  3. 'u' = deshace la ultima moneda, 'x' = borra todas.
  4. 'p' = modo recorte: clica el contorno de la zona tapada (p. ej. el borde
     del billete que oculta la moneda de arriba) y Enter para recortarla.
  5. 'g' = guarda labels/money_008.png y sale. 'q' = sale sin guardar.

Salida: PNG RGBA 512x512 (R=G=B, alpha=255, bordes suavizados), igual de
estilo que labels/money_001..007.png.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon

ROOT = Path(__file__).resolve().parent.parent
IMG_PATH = ROOT / "test" / "money_008.png"
OUT_PATH = ROOT / "labels" / "money_008.png"

SS = 4  # supersampling: dibujamos a 4x (2048) y reducimos a 512 -> bordes suaves


def fit_circle(pts):
    """Ajuste de circulo por minimos cuadrados (metodo de Kasaa).

    Minimiza la suma de errores cuadrados de la distancia de cada punto clicado
    al circulo. Con 3 puntos exactos da el circulo exacto que los pasa.
    """
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    (a, bb, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    r = np.sqrt(max(c + a * a + bb * bb, 0.0))
    return float(a), float(bb), float(r)


def build_mask(circles, clip_pts, size=512, ss=SS):
    """Construye la mascara final (union de circulos - zona de recorte)."""
    n = size * ss
    canvas = Image.new("L", (n, n), 0)
    draw = ImageDraw.Draw(canvas)
    for cx, cy, r in circles:
        draw.ellipse([(cx - r) * ss, (cy - r) * ss, (cx + r) * ss, (cy + r) * ss], fill=255)
    if len(clip_pts) >= 3:
        draw.polygon([(x * ss, y * ss) for x, y in clip_pts], fill=0)
    gray = np.array(canvas.resize((size, size), Image.LANCZOS))  # bordes antialias
    rgba = np.dstack([gray, gray, gray, np.full_like(gray, 255)])
    return Image.fromarray(rgba, "RGBA")


def main():
    img = np.array(Image.open(IMG_PATH).convert("RGB"))

    circles = []      # [(cx, cy, r), ...] monedas confirmadas
    current = []      # puntos de la moneda en curso
    clip_pts = []     # puntos del poligono de recorte
    mode = "circle"   # 'circle' | 'clip'

    fig, (ax_img, ax_mask) = plt.subplots(1, 2, figsize=(11, 5.5))
    ax_img.imshow(img)
    ax_img.set_xlim(0, 512)
    ax_img.set_ylim(512, 0)
    ax_mask.set_xlim(0, 512)
    ax_mask.set_ylim(512, 0)
    ax_mask.set_title("Vista previa de la mascara")
    mask_img = ax_mask.imshow(np.zeros((512, 512), np.uint8), cmap="gray", vmin=0, vmax=255)

    pts_artists = []   # puntos clicados (en curso)
    circ_artists = []  # circulos confirmados
    clip_artist = None # poligono de recorte

    def refresh_title():
        if mode == "circle":
            ax_img.set_title(
                f"Modo CIRCULO ({len(circles)} monedas): clica el borde de una moneda | Enter=confirmar, u=undo, x=clear, p=recorte, g=guardar, q=salir",
                fontsize=9,
            )
        else:
            ax_img.set_title(
                "Modo RECORTE: clica el contorno de la zona tapada (p. ej. borde del billete) | Enter=aplicar, p=volver, g=guardar, q=salir",
                fontsize=9,
            )
        fig.canvas.draw_idle()

    def refresh_mask():
        gray = build_mask(circles, clip_pts)
        mask_img.set_data(np.array(gray)[:, :, 0])

    def redraw_overlay():
        nonlocal clip_artist
        for a in pts_artists + circ_artists:
            a.remove()
        pts_artists.clear()
        circ_artists.clear()
        if clip_artist is not None:
            clip_artist.remove()
            clip_artist = None
        for cx, cy, r in circles:
            circ_artists.append(ax_img.add_patch(Circle((cx, cy), r, fill=False, color="yellow", lw=2)))
        for (x, y) in current:
            pts_artists.append(ax_img.plot(x, y, "r+", ms=12, mew=2)[0])
        for (x, y) in clip_pts:
            pts_artists.append(ax_img.plot(x, y, "co", ms=6)[0])
        if len(clip_pts) >= 2:
            clip_artist = ax_img.add_patch(
                Polygon(clip_pts, closed=True, fill=True, color="cyan", alpha=0.3)
            )
        refresh_mask()
        refresh_title()

    def on_click(event):
        if event.inaxes is not ax_img or event.button != 1:
            return
        x, y = float(event.xdata), float(event.ydata)
        if mode == "circle":
            current.append((x, y))
        else:
            clip_pts.append((x, y))
        redraw_overlay()

    def on_key(event):
        nonlocal mode, clip_artist
        if event.key == "enter":
            if mode == "circle":
                if len(current) >= 3:
                    pts = np.array(current, dtype=float)
                    circles.append(fit_circle(pts))
                    current.clear()
                    print(f"  moneda confirmada: centro=({circles[-1][0]:.0f}, {circles[-1][1]:.0f}) "
                          f"r={circles[-1][2]:.1f}  [total: {len(circles)}]")
                else:
                    print("  Necesitas al menos 3 puntos para ajustar el circulo.")
            else:
                if len(clip_pts) >= 3:
                    mode = "circle"
                    print(f"  recorte aplicado ({len(clip_pts)} puntos).")
                else:
                    print("  El recorte necesita al menos 3 puntos.")
        elif event.key == "u":
            if mode == "circle" and current:
                current.pop()
            elif mode == "circle" and circles:
                circles.pop()
                print(f"  ultima moneda deshecha. [total: {len(circles)}]")
            elif mode == "clip" and clip_pts:
                clip_pts.pop()
        elif event.key == "x":
            circles.clear()
            current.clear()
            print("  todas las monedas borradas.")
        elif event.key == "p":
            mode = "clip" if mode == "circle" else "circle"
        elif event.key == "g":
            save_and_close()
        elif event.key == "q":
            print("  Saliendo SIN guardar.")
            plt.close(fig)
        redraw_overlay()

    def save_and_close():
        if not circles:
            print("  No hay monedas confirmadas: no se guarda nada.")
            return
        build_mask(circles, clip_pts).save(OUT_PATH)
        print(f"  GUARDADO: {OUT_PATH}")
        print(f"  ({len(circles)} circulos, recorte: {len(clip_pts) >= 3})")
        plt.close(fig)

    def on_close(event):
        if circles:
            save_and_close()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", on_close)

    print("=== Generador de la etiqueta de money_008 ===")
    print("1. Clica 3+ puntos en el BORDE de cada moneda, Enter para confirmar.")
    print("2. 'p' para recortar la zona tapada por el billete (clica su contorno, Enter).")
    print("3. 'g' para guardar y salir ('q' sin guardar).")
    refresh_title()
    redraw_overlay()
    plt.show(block=True)


if __name__ == "__main__":
    main()
