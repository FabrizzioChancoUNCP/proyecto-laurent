from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

# Ubica automáticamente la carpeta proyecto-laurent/imagenes/
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
CARPETA_IMAGENES = RAIZ_PROYECTO / "imagenes"
CARPETA_IMAGENES.mkdir(parents=True, exist_ok=True)

# Nombre de tu foto educativa colocada previamente en imagenes/
NOMBRE_FOTO_ORIGINAL = "foto_original.jpg"


def generar_sintetica(ruta_salida: Path, tamano: int = 512) -> None:
    """Genera una imagen geométrica en escala de grises (cuadrado, círculo y línea)."""
    img = Image.new("L", (tamano, tamano), color=20)
    dibujo = ImageDraw.Draw(img)

    # Cuadrado blanco
    dibujo.rectangle([60, 60, 220, 220], fill=240)
    # Círculo gris claro
    dibujo.ellipse([290, 80, 440, 230], fill=180)
    # Línea diagonal gruesa
    dibujo.line([70, 430, 440, 310], fill=255, width=6)

    img.save(ruta_salida)


def procesar_real_y_ruido(ruta_entrada: Path, ruta_real: Path, ruta_ruido: Path, sigma: float = 25.0) -> None:
    """Convierte la foto real a escala de grises y genera su versión con ruido gaussiano."""
    if not ruta_entrada.exists():
        raise FileNotFoundError(
            f"No se encontró '{ruta_entrada}'. Coloca tu foto en la carpeta 'imagenes/' con ese nombre."
        )

    img = Image.open(ruta_entrada).convert("L")

    # Redimensionar manteniendo proporción (máx. 512 px) para agilizar la convolución en NumPy
    ancho_max = 512
    if img.width > ancho_max:
        alto_nuevo = int(img.height * (ancho_max / img.width))
        img = img.resize((ancho_max, alto_nuevo), Image.Resampling.LANCZOS)

    img.save(ruta_real)

    # Añadir ruido gaussiano N(0, sigma^2) con semilla fija para reproducibilidad
    matriz_real = np.asarray(img, dtype=np.float32)
    rng = np.random.default_rng(seed=42)
    ruido = rng.normal(loc=0.0, scale=sigma, size=matriz_real.shape)
    matriz_ruido = np.clip(matriz_real + ruido, 0, 255).astype(np.uint8)

    Image.fromarray(matriz_ruido, mode="L").save(ruta_ruido)


if __name__ == "__main__":
    generar_sintetica(CARPETA_IMAGENES / "01_sintetica.png")
    procesar_real_y_ruido(
        ruta_entrada=CARPETA_IMAGENES / NOMBRE_FOTO_ORIGINAL,
        ruta_real=CARPETA_IMAGENES / "02_real.png",
        ruta_ruido=CARPETA_IMAGENES / "03_ruido_gaussiano.png",
        sigma=25.0,
    )
    print("Imágenes generadas correctamente en:", CARPETA_IMAGENES)