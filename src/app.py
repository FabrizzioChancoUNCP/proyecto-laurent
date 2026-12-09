"""Interfaz en vivo (Streamlit) para el filtro complejo K = Gx + iGy.
Importa las funciones del Integrante 4 (src/filtro_complejo.py); NO reescribe el filtro.
Ejecutar desde la raiz del proyecto:  streamlit run src/app.py
"""
import io
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from filtro_complejo import aplicar_filtro  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
IMG_DIR = RAIZ / "imagenes"
SALIDA = RAIZ / "resultados" / "interfaz"
ANCHO_MAX = 512


def cargar_imagen(fuente) -> np.ndarray:
    """Abre una ruta o archivo subido, pasa a grises y limita a 512 px de ancho."""
    img = Image.open(fuente).convert("L")
    if img.width > ANCHO_MAX:
        alto = int(img.height * ANCHO_MAX / img.width)
        img = img.resize((ANCHO_MAX, alto), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=float)


def anadir_ruido(f: np.ndarray, sigma: float, semilla: int) -> np.ndarray:
    if sigma <= 0:
        return f.copy()
    rng = np.random.default_rng(semilla)
    return np.clip(f + rng.normal(0.0, sigma, f.shape), 0, 255)


def suavizar(f: np.ndarray, radio: float) -> np.ndarray:
    """Suavizado gaussiano previo (sigma = radio, en pixeles)."""
    if radio <= 0:
        return f.copy()
    img = Image.fromarray(np.clip(f, 0, 255).astype(np.uint8), mode="L")
    return np.asarray(img.filter(ImageFilter.GaussianBlur(radio)), dtype=float)


def procesar(f, sigma, radio, semilla):
    """ruido -> suavizado previo -> filtro complejo (funcion del Integrante 4)."""
    g = suavizar(anadir_ruido(f, sigma, semilla), radio)
    R, J, mag, fase = aplicar_filtro(g)
    return g, R, J, mag, fase


def metricas(mag, mag_ref) -> dict:
    """Mismas metricas que el script de resultados + similitud con el borde limpio."""
    corr = float(np.corrcoef(mag.ravel(), mag_ref.ravel())[0, 1])
    return {
        "max_mag": float(mag.max()),
        "media_mag": float(mag.mean()),
        "pct_sobre_25pct_max": float(100 * np.mean(mag > 0.25 * mag.max())),
        "corr_con_limpia": corr,
    }


def figura_panel(f, R, J, mag, fase):
    fig, ax = plt.subplots(1, 5, figsize=(20, 4.4))
    vmax = max(np.abs(R).max(), np.abs(J).max())
    ax[0].imshow(f, cmap="gray"); ax[0].set_title("Entrada")
    ax[1].imshow(R, cmap="gray", vmin=-vmax, vmax=vmax); ax[1].set_title("Parte real R")
    ax[2].imshow(J, cmap="gray", vmin=-vmax, vmax=vmax); ax[2].set_title("Parte imaginaria J")
    ax[3].imshow(mag, cmap="gray"); ax[3].set_title("Magnitud |Z|")
    im = ax[4].imshow(np.ma.masked_invalid(fase), cmap="hsv", vmin=-180, vmax=180)
    ax[4].set_title("Fase θ (°)")
    fig.colorbar(im, ax=ax[4], fraction=0.046)
    for a in ax:
        a.axis("off")
    return fig


def fig_a_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    return buf.getvalue()


# ---------------------------------------------------------------- interfaz
st.set_page_config(page_title="Filtro complejo K = Gx + iGy", layout="wide")
st.title("Filtro complejo de bordes  K = Gx + iGy")
st.caption("Convolución 2D en NumPy puro (Integrante 4) · interfaz en vivo y experimento de ruido")

# --- barra lateral: fuente de imagen
st.sidebar.header("Imagen")
archivos = sorted(p.name for p in IMG_DIR.glob("*.png")) if IMG_DIR.exists() else []
subida = st.sidebar.file_uploader("Subir imagen", type=["png", "jpg", "jpeg"])
if subida is not None:
    base = cargar_imagen(subida)
    nombre_base = Path(subida.name).stem
elif archivos:
    elegido = st.sidebar.selectbox("O elegir de imagenes/", archivos, index=min(1, len(archivos) - 1))
    base = cargar_imagen(IMG_DIR / elegido)
    nombre_base = Path(elegido).stem
else:
    st.warning("No hay imágenes en `imagenes/`. Sube una desde la barra lateral o ejecuta el script que las genera.")
    st.stop()

semilla = st.sidebar.number_input("Semilla del ruido", value=42, step=1)

tab_vivo, tab_exp = st.tabs(["🔬 Prueba en vivo", "📊 Experimento de ruido"])

# --- pestaña 1: prueba en vivo
with tab_vivo:
    c1, c2 = st.columns(2)
    sigma = c1.slider("Ruido gaussiano σ", 0.0, 100.0, 25.0, 1.0)
    radio = c2.slider("Suavizado gaussiano previo (radio px)", 0.0, 5.0, 0.0, 0.5)

    _, _, mag_ref, _ = aplicar_filtro(base)
    g, R, J, mag, fase = procesar(base, sigma, radio, int(semilla))
    m = metricas(mag, mag_ref)

    fig = figura_panel(g, R, J, mag, fase)
    st.pyplot(fig)
    k = st.columns(4)
    k[0].metric("Máx |Z|", f"{m['max_mag']:.1f}")
    k[1].metric("Media |Z|", f"{m['media_mag']:.2f}")
    k[2].metric("% píxeles > 25% del máx", f"{m['pct_sobre_25pct_max']:.2f}")
    k[3].metric("Correlación con |Z| limpia", f"{m['corr_con_limpia']:.3f}")

    st.download_button(
        "⬇️ Descargar panel (PNG)",
        fig_a_bytes(fig),
        file_name=f"panel_{nombre_base}_s{sigma:g}_g{radio:g}.png",
        mime="image/png",
    )
    plt.close(fig)

# --- pestaña 2: experimento
with tab_exp:
    st.write(
        "Barre varios niveles de σ y de suavizado previo, guarda un panel por combinación "
        "y una tabla de métricas para el análisis."
    )
    sigmas = st.multiselect("Niveles de σ", [0, 5, 10, 25, 40, 50, 75, 100], default=[0, 10, 25, 50])
    radios = st.multiselect("Radios de suavizado", [0, 0.5, 1, 1.5, 2, 3], default=[0, 1, 2])

    if st.button("▶️ Ejecutar experimento") and sigmas and radios:
        carpeta = SALIDA / nombre_base
        carpeta.mkdir(parents=True, exist_ok=True)
        _, _, mag_ref, _ = aplicar_filtro(base)
        filas = ["sigma,radio_suavizado,max_mag,media_mag,pct_sobre_25pct_max,corr_con_limpia"]
        tabla = []
        barra = st.progress(0.0)
        total = len(sigmas) * len(radios)
        hecho = 0
        for s in sigmas:
            for r in radios:
                g, R, J, mag, fase = procesar(base, float(s), float(r), int(semilla))
                m = metricas(mag, mag_ref)
                fig = figura_panel(g, R, J, mag, fase)
                fig.savefig(carpeta / f"panel_s{s}_g{r}.png", dpi=200, bbox_inches="tight")
                plt.close(fig)
                tabla.append({"sigma": s, "radio_suavizado": r, **m})
                filas.append(f"{s},{r},{m['max_mag']:.1f},{m['media_mag']:.2f},"
                             f"{m['pct_sobre_25pct_max']:.2f},{m['corr_con_limpia']:.4f}")
                hecho += 1
                barra.progress(hecho / total)
        csv = "\n".join(filas)
        (carpeta / "metricas_experimento.csv").write_text(csv, encoding="utf-8")
        st.session_state["tabla"] = tabla
        st.session_state["csv"] = csv
        st.session_state["carpeta"] = str(carpeta)

    if "tabla" in st.session_state:
        st.success(f"Paneles y CSV guardados en: {st.session_state['carpeta']}")
        st.dataframe(st.session_state["tabla"], use_container_width=True)
        st.line_chart(
            {f"suav={r}": [t["corr_con_limpia"] for t in st.session_state["tabla"]
                           if t["radio_suavizado"] == r] for r in sorted({t["radio_suavizado"] for t in st.session_state["tabla"]})}
        )
        st.download_button("⬇️ Descargar métricas (CSV)", st.session_state["csv"],
                           file_name="metricas_experimento.csv", mime="text/csv")