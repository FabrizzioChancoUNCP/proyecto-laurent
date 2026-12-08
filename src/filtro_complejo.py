"""Filtro complejo de bordes K = Gx + iGy (convolución 2D en NumPy puro)."""
import numpy as np


def kernel_complejo() -> np.ndarray:
    """Devuelve K = Gx + iGy (Sobel) de 3x3, dtype complex."""
    gx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
    gy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=float)
    return gx + 1j * gy


def a_grises(imagen) -> np.ndarray:
    """Convierte a escala de grises (float). Acepta matriz 2D o RGB (HxWx3)."""
    arr = np.asarray(imagen, dtype=float)
    if arr.ndim == 3:
        arr = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    return arr


def aplicar_padding(f: np.ndarray, ancho: int = 1) -> np.ndarray:
    """Rodea la matriz con una franja de ceros."""
    return np.pad(f, ancho, mode="constant", constant_values=0)


def rotar_kernel(k: np.ndarray) -> np.ndarray:
    """K'[i,j] = K[-i,-j] (giro de 180°). Para Sobel complejo, K' = -K."""
    return np.rot90(k, 2)


def convolucion2d_compleja(f: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Convolución 2D con padding de ceros; salida del mismo tamaño que f.

    Equivale a sumar 9 copias desplazadas de la imagen, cada una
    multiplicada por su peso (ver sección 1.3.4 del informe).
    """
    kr = rotar_kernel(k)
    fp = aplicar_padding(f, k.shape[0] // 2)
    filas, cols = f.shape
    z = np.zeros((filas, cols), dtype=complex)
    for i in range(kr.shape[0]):
        for j in range(kr.shape[1]):
            z += kr[i, j] * fp[i:i + filas, j:j + cols]
    return z


def descomponer(z: np.ndarray, tol: float = 1e-9):
    """Z = R + iJ -> (R, J, |Z|, theta en grados; NaN donde |Z| <= tol)."""
    r, j = z.real, z.imag
    mag = np.abs(z)
    fase = np.where(mag > tol, np.degrees(np.arctan2(j, r)), np.nan)
    return r, j, mag, fase


def aplicar_filtro(imagen):
    """Pipeline completo: imagen -> (R, J, |Z|, theta). Punto de entrada para app.py."""
    f = a_grises(imagen)
    z = convolucion2d_compleja(f, kernel_complejo())
    return descomponer(z)