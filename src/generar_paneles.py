import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from filtro_complejo import aplicar_filtro

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "resultados"
SALIDA.mkdir(exist_ok=True)
IMAGENES = ["01_sintetica", "02_real", "03_ruido_gaussiano"]


def guardar_panel(f, R, J, mag, fase, ruta):
    fig, ax = plt.subplots(1, 5, figsize=(20, 4.4))
    vmax = max(np.abs(R).max(), np.abs(J).max())
    ax[0].imshow(f, cmap="gray");                         ax[0].set_title("Original")
    ax[1].imshow(R, cmap="gray", vmin=-vmax, vmax=vmax);  ax[1].set_title("Parte real R")
    ax[2].imshow(J, cmap="gray", vmin=-vmax, vmax=vmax);  ax[2].set_title("Parte imaginaria J")
    ax[3].imshow(mag, cmap="gray");                       ax[3].set_title("Magnitud |Z|")
    im = ax[4].imshow(np.ma.masked_invalid(fase), cmap="hsv", vmin=-180, vmax=180)
    ax[4].set_title("Fase θ (°)")
    fig.colorbar(im, ax=ax[4], fraction=0.046)
    for a in ax:
        a.axis("off")
    fig.savefig(ruta, dpi=300, bbox_inches="tight")
    plt.close(fig)


filas = ["imagen,max_mag,media_mag,pct_sobre_25pct_max"]
for n in IMAGENES:
    f = np.asarray(Image.open(RAIZ / "imagenes" / f"{n}.png").convert("L"), float)
    R, J, mag, fase = aplicar_filtro(f)
    guardar_panel(f, R, J, mag, fase, SALIDA / f"panel_{n}.png")
    pct = 100 * np.mean(mag > 0.25 * mag.max())
    filas.append(f"{n},{mag.max():.1f},{mag.mean():.2f},{pct:.2f}")

(SALIDA / "metricas.csv").write_text("\n".join(filas), encoding="utf-8")
print("\n".join(filas))