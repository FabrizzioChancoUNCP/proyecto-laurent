import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.signal import convolve2d

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from filtro_complejo import (kernel_complejo, convolucion2d_compleja,
                             rotar_kernel, descomponer)

K = kernel_complejo()
lineas = []

# 1) K' = -K
assert np.allclose(rotar_kernel(K), -K)
lineas.append("K' = -K: OK")

# 2) Ejemplo manual 3x3 (Tabla 2.2)
F = np.array([[0, 0, 1]] * 3, dtype=float)
esperado = np.array([[0, -3 - 1j, -2j],
                     [0, -4,      0],
                     [0, -3 + 1j, 2j]])
Z = convolucion2d_compleja(F, K)
assert np.allclose(Z, esperado)
lineas.append(f"Ejemplo 3x3 vs Tabla 2.2: error max = {np.abs(Z - esperado).max():.2e}")
_, _, mag, fase = descomponer(Z)
assert np.isclose(mag[1, 1], 4) and np.isclose(fase[1, 1], 180)

# 3) Contra scipy (3x3, aleatoria y las 3 imágenes)
def comparar(nombre, f):
    z_np = convolucion2d_compleja(f, K)
    z_sp = convolve2d(f, K, mode="same", boundary="fill", fillvalue=0)
    lineas.append(f"{nombre}: error max = {np.abs(z_np - z_sp).max():.2e}")
    assert np.allclose(z_np, z_sp)

comparar("3x3", F)
comparar("Aleatoria 64x64", np.random.default_rng(0).random((64, 64)))
for n in ["01_sintetica", "02_real", "03_ruido_gaussiano"]:
    img = np.asarray(Image.open(RAIZ / "imagenes" / f"{n}.png").convert("L"), float)
    comparar(n, img)

(RAIZ / "validacion" / "reporte_validacion.txt").write_text("\n".join(lineas), encoding="utf-8")
print("\n".join(lineas))