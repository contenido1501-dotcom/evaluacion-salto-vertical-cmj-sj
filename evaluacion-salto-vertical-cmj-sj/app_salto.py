import base64
import io
import os
import re
import tempfile
import traceback
from datetime import datetime

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CARPETA_INFORMES = os.path.join(BASE_DIR, "informes")
CSV_PLANTEL = os.path.join(BASE_DIR, "resultados_plantel.csv")


# ----------------- UTILIDADES -----------------
def slugify(texto: str) -> str:
    texto = str(texto).strip().lower()
    texto = re.sub(r"[áàäâ]", "a", texto)
    texto = re.sub(r"[éèëê]", "e", texto)
    texto = re.sub(r"[íìïî]", "i", texto)
    texto = re.sub(r"[óòöô]", "o", texto)
    texto = re.sub(r"[úùüû]", "u", texto)
    texto = re.sub(r"ñ", "n", texto)
    texto = re.sub(r"[^a-z0-9]+", "_", texto)
    return texto.strip("_") or "jugador"


def fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def fig_to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    buf.seek(0)
    return buf.read()


def diagnosticar_ie(ie):
    if pd.isna(ie):
        return "Falta completar CMJ o SJ", "info"
    if ie < 10:
        return "Déficit reactivo -> Priorizar pliometría y rigidez tendinosa", "bad"
    if ie <= 20:
        return "Perfil equilibrado -> Mantener fuerza + potencia", "ok"
    return "Déficit fuerza base -> Priorizar fuerza máxima / sentadilla", "warn"


# ----------------- ANÁLISIS -----------------
def abrir_modelo_pose():
    """Compatible con MediaPipe 0.10.x (Solutions) y 1.x (Tasks API)."""
    try:
        mp_pose = mp.solutions.pose
        pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        return "solutions", pose
    except (AttributeError, ImportError):
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        model_path = os.path.join(BASE_DIR, "pose_landmarker_lite.task")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                "Falta el archivo pose_landmarker_lite.task junto a app_salto.py (necesario para MediaPipe 1.x)."
            )
        base_options = mp_tasks.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        return "tasks", vision.PoseLandmarker.create_from_options(options)


def median_filter_1d(arr, size=5):
    """Filtro mediana simple para eliminar picos aislados de detección (sin scipy)."""
    pad = size // 2
    padded = np.pad(arr.astype(float), (pad, pad), mode="reflect")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, size), axis=1)


def limpiar_senal(y_arr):
    """Elimina falsos picos de detección y suaviza la trayectoria de los pies."""
    y = np.asarray(y_arr, dtype=float)
    referencia = median_filter_1d(y, size=9)
    es_outlier = np.abs(y - referencia) > 45.0  # px: descartar saltos bruscos de 1 frame
    y_limpia = np.where(es_outlier, referencia, y)
    y_limpia = median_filter_1d(y_limpia, size=5)
    # Suavizado con bordes replicados: evita el falso pico de np.convolve(mode="same") en frame 0 y último
    return np.convolve(np.pad(y_limpia, (1, 1), mode="edge"), np.ones(3) / 3, mode="valid")


def analizar_video(video_path: str, fps_manual, umbral_pixeles: int):
    modo, model = abrir_modelo_pose()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        model.close()
        raise FileNotFoundError(f"No se pudo abrir el video: {video_path}")

    fps = fps_manual if fps_manual else cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1 or np.isnan(fps):
        fps = 30.0
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    alturas_pies = []
    frames_idx = []
    idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if modo == "solutions":
            res = model.process(rgb)
            lms = res.pose_landmarks.landmark if res.pose_landmarks else None
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int((idx / float(fps)) * 1000)
            res = model.detect_for_video(mp_image, ts_ms)
            lms = res.pose_landmarks[0] if res.pose_landmarks else None
        if lms is not None:
            # 31 = LEFT_FOOT_INDEX, 32 = RIGHT_FOOT_INDEX
            y_izq = lms[31].y * alto
            y_der = lms[32].y * alto
            y_suelo_pie = max(y_izq, y_der)
            alturas_pies.append(y_suelo_pie)
            frames_idx.append(idx)
        idx += 1

    cap.release()
    model.close()

    if len(alturas_pies) < 10:
        raise ValueError(
            "No se detectó la pose en suficientes frames. "
            "Verificá que el cuerpo entero (especialmente los pies) esté visible, con buena luz y cámara fija."
        )

    return {
        "frames_arr": np.array(frames_idx),
        "y_arr": np.array(alturas_pies),
        "fps": float(fps),
        "ancho": ancho,
        "alto": alto,
        "frames_video": idx,
        "frames_detectados": len(alturas_pies),
    }


def calcular_salto(frames_arr, y_arr, fps, jugador, tipo_salto, umbral_pixeles):
    # Quitar picos aislados de detección y suavizar
    y_suave = limpiar_senal(y_arr)

    # Línea de suelo robusta: percentil 60 (la mayor parte del video está parado en el suelo)
    linea_suelo = float(np.percentile(y_suave, 60))
    elevacion = linea_suelo - y_suave

    pico_idx = int(np.argmax(elevacion))
    en_aire = elevacion > umbral_pixeles

    f_despegue = None
    for i in range(pico_idx, 0, -1):
        if not en_aire[i]:
            f_despegue = int(frames_arr[i])
            break

    f_aterrizaje = None
    for i in range(pico_idx, len(en_aire)):
        if not en_aire[i]:
            f_aterrizaje = int(frames_arr[i])
            break

    if f_despegue is None or f_aterrizaje is None or f_aterrizaje <= f_despegue:
        raise ValueError(
            "No se pudo detectar un salto limpio. Ajustá el umbral (px) o revisá que el video muestre "
            "el cuerpo entero y los pies durante todo el salto."
        )

    g = 9.81
    t_vuelo = (f_aterrizaje - f_despegue) / fps
    altura_cm = ((g * (t_vuelo ** 2)) / 8) * 100
    vel_despegue = (g * t_vuelo) / 2

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(frames_arr, elevacion, color="#1f77b4", linewidth=2, label="Elevación de pies (px)")
    ax.axhline(umbral_pixeles, color="gray", linestyle="--", linewidth=1.2, label=f"Umbral ({umbral_pixeles}px)")
    ax.axvline(f_despegue, color="#2ca02c", linestyle="-", linewidth=1.5, label=f"Despegue (frame {f_despegue})")
    ax.axvline(f_aterrizaje, color="#d62728", linestyle="-", linewidth=1.5, label=f"Aterrizaje (frame {f_aterrizaje})")
    ax.axvspan(f_despegue, f_aterrizaje, color="#2ca02c", alpha=0.07, label="Fase de vuelo")
    ax.set_title(f"{jugador} - {tipo_salto} | Altura: {altura_cm:.2f} cm | t vuelo: {t_vuelo:.4f} s")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Elevación (px)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    resultado = {
        "Jugador": jugador,
        "Tipo": tipo_salto,
        "FPS": round(float(fps), 4),
        "Frame_Despegue": f_despegue,
        "Frame_Aterrizaje": f_aterrizaje,
        "Tiempo_Vuelo_s": round(float(t_vuelo), 4),
        "Altura_cm": round(float(altura_cm), 2),
        "Vel_Despegue_ms": round(float(vel_despegue), 2),
        "Fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    return resultado, fig


def guardar_resultado(resultado, csv_path=CSV_PLANTEL):
    os.makedirs(os.path.dirname(csv_path) or BASE_DIR, exist_ok=True)
    existe = os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0
    df_new = pd.DataFrame([resultado])
    if existe:
        columnas = list(pd.read_csv(csv_path, nrows=0).columns)
        # Alinear con el encabezado existente (evita CSV corrupto si faltaba 'Fecha')
        df_new = df_new.reindex(columns=columnas + [c for c in df_new.columns if c not in columnas])
        for col in columnas:
            if col not in df_new:
                df_new[col] = ""
        df_new = df_new[list(pd.read_csv(csv_path, nrows=0).columns)]
        df_new.to_csv(csv_path, mode="a", header=False, index=False, encoding="utf-8")
    else:
        df_new.to_csv(csv_path, index=False, encoding="utf-8")
    return csv_path


# ----------------- REPORTES -----------------
def resumen_jugador(df, jugador):
    dfj = df[df["Jugador"].astype(str).str.lower() == jugador.lower()].copy()
    if dfj.empty:
        return None, None, None
    for col in ["Altura_cm", "Tiempo_Vuelo_s", "Vel_Despegue_ms", "FPS"]:
        if col in dfj.columns:
            dfj[col] = pd.to_numeric(dfj[col], errors="coerce")
    filas = []
    for tipo in ["CMJ", "SJ"]:
        datos = dfj[dfj["Tipo"].astype(str).str.upper() == tipo]
        if datos.empty:
            filas.append({"Tipo": tipo, "Intentos": 0, "Mejor (cm)": np.nan, "Promedio (cm)": np.nan, "Último (cm)": np.nan, "Mejor t vuelo (s)": np.nan, "Mejor vel (m/s)": np.nan})
        else:
            idx = datos["Altura_cm"].idxmax()
            mejor = datos.loc[idx]
            filas.append({
                "Tipo": tipo,
                "Intentos": int(len(datos)),
                "Mejor (cm)": round(float(mejor["Altura_cm"]), 2),
                "Promedio (cm)": round(float(datos["Altura_cm"].mean()), 2),
                "Último (cm)": round(float(datos["Altura_cm"].iloc[-1]), 2),
                "Mejor t vuelo (s)": round(float(mejor.get("Tiempo_Vuelo_s", np.nan)), 4),
                "Mejor vel (m/s)": round(float(mejor.get("Vel_Despegue_ms", np.nan)), 2),
            })
    resumen = pd.DataFrame(filas)
    cmj = resumen.loc[resumen["Tipo"] == "CMJ", "Mejor (cm)"].values[0]
    sj = resumen.loc[resumen["Tipo"] == "SJ", "Mejor (cm)"].values[0]
    ie = np.nan
    if pd.notna(cmj) and pd.notna(sj) and float(sj) != 0:
        ie = round(((float(cmj) - float(sj)) / float(sj)) * 100, 1)
    return dfj, resumen, ie


def fig_historial(dfj, jugador):
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    hay = False
    colores = {"CMJ": "#1f77b4", "SJ": "#ff7f0e"}
    for tipo in ["CMJ", "SJ"]:
        datos = dfj[dfj["Tipo"].astype(str).str.upper() == tipo].reset_index(drop=True)
        if datos.empty:
            continue
        hay = True
        x = list(range(1, len(datos) + 1))
        y = datos["Altura_cm"].astype(float).tolist()
        ax.plot(x, y, marker="o", linewidth=2, markersize=7, label=tipo, color=colores[tipo])
        for xi, yi in zip(x, y):
            ax.text(xi, yi + 0.6, f"{yi:.1f}", ha="center", va="bottom", fontsize=8)
    if not hay:
        plt.close(fig)
        return None
    ax.set_title(f"Historial de saltos - {jugador}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Intento N°")
    ax.set_ylabel("Altura (cm)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def fig_resumen(resumen, ie, jugador):
    cmj = resumen.loc[resumen["Tipo"] == "CMJ", "Mejor (cm)"].values[0]
    sj = resumen.loc[resumen["Tipo"] == "SJ", "Mejor (cm)"].values[0]
    cmj_val = float(cmj) if pd.notna(cmj) else 0.0
    sj_val = float(sj) if pd.notna(sj) else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))

    bars = axes[0].bar(["CMJ", "SJ"], [cmj_val, sj_val], color=["#1f77b4", "#ff7f0e"], width=0.55)
    axes[0].set_title("Mejor salto (cm)", fontweight="bold")
    axes[0].set_ylabel("Altura (cm)")
    for bar, v in zip(bars, [cmj_val, sj_val]):
        if v > 0:
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.2f}", ha="center", va="bottom", fontsize=10)
    axes[0].grid(True, axis="y", alpha=0.25)

    if pd.isna(ie):
        axes[1].text(0.5, 0.5, "Falta CMJ o SJ\npara calcular IE", ha="center", va="center", fontsize=12)
        axes[1].set_axis_off()
    else:
        color = "#e74c3c" if ie < 10 else ("#2ecc71" if ie <= 20 else "#f39c12")
        axes[1].bar(["Índice elástico"], [ie], color=[color], width=0.4)
        axes[1].axhline(10, color="gray", linestyle="--", linewidth=1, label="10%")
        axes[1].axhline(20, color="gray", linestyle=":", linewidth=1, label="20%")
        axes[1].axhspan(0, 10, color="#e74c3c", alpha=0.05)
        axes[1].axhspan(10, 20, color="#2ecc71", alpha=0.05)
        axes[1].axhspan(20, max(30, ie + 5), color="#f39c12", alpha=0.05)
        axes[1].set_ylabel("%")
        axes[1].set_title("Índice elástico", fontweight="bold")
        axes[1].text(0, ie + 0.4, f"{ie:.1f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
        axes[1].legend(loc="upper right")
        axes[1].grid(True, axis="y", alpha=0.25)

    fig.suptitle(f"Resumen - {jugador}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def generar_informe_html(jugador, club, resumen, ie, dfj, fig_control=None, fig_hist=None, fig_res=None):
    recomendacion, rec_class = diagnosticar_ie(ie)
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M")
    ie_txt = "N/D (falta CMJ o SJ)" if pd.isna(ie) else f"{ie:.1f}%"
    club_txt = club.strip() if club and club.strip() else "Cuerpo Técnico / Preparación Física"

    def tabla_html(df, cols):
        head = "".join(f"<th>{c}</th>" for c in cols)
        rows = ""
        for _, r in df.iterrows():
            rows += "<tr>" + "".join(f"<td>{'' if pd.isna(r.get(c, '')) else r.get(c, '')}</td>" for c in cols) + "</tr>"
        return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"

    resumen_cols = ["Tipo", "Intentos", "Mejor (cm)", "Promedio (cm)", "Último (cm)", "Mejor t vuelo (s)", "Mejor vel (m/s)"]
    detalle_cols = [c for c in ["Fecha", "Tipo", "FPS", "Frame_Despegue", "Frame_Aterrizaje", "Tiempo_Vuelo_s", "Altura_cm", "Vel_Despegue_ms"] if c in dfj.columns]
    if not detalle_cols:
        detalle_cols = list(dfj.columns)

    img_control = f'<div class="chart"><h3>Gráfico de control (último intento)</h3><img src="data:image/png;base64,{fig_to_base64(fig_control)}"></div>' if fig_control is not None else ""
    img_hist = f'<div class="chart"><h3>Historial de saltos</h3><img src="data:image/png;base64,{fig_to_base64(fig_hist)}"></div>' if fig_hist is not None else ""
    img_res = f'<div class="chart"><h3>Comparativa CMJ/SJ e Índice Elástico</h3><img src="data:image/png;base64,{fig_to_base64(fig_res)}"></div>' if fig_res is not None else ""

    color = {"ok": "#1e8449", "warn": "#b9770e", "bad": "#c0392b", "info": "#555"}[rec_class]

    html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Informe de Salto Vertical - {jugador}</title>
<style>
  :root {{ --navy:#1f4e79; --navy2:#2e75b6; --bg:#f6f8fb; --card:#ffffff; --muted:#666; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; background: var(--bg); color: #222; }}
  .header {{ background: linear-gradient(135deg, var(--navy), var(--navy2)); color: white; padding: 28px 32px; }}
  .header h1 {{ margin: 0 0 6px 0; font-size: 28px; }}
  .header .sub {{ opacity: 0.95; font-size: 14px; }}
  .container {{ max-width: 1100px; margin: 0 auto; padding: 20px; }}
  .card {{ background: var(--card); border: 1px solid #e3e8ef; border-radius: 10px; padding: 20px; margin: 16px 0; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
  h2 {{ margin: 0 0 12px 0; color: var(--navy); font-size: 20px; }}
  h3 {{ margin: 0 0 10px 0; color: #333; font-size: 15px; }}
  .meta {{ color: var(--muted); margin-bottom: 4px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 14px; }}
  th, td {{ border: 1px solid #d9e2ec; padding: 10px 8px; text-align: center; }}
  th {{ background: #eef4fa; color: var(--navy); }}
  tr:nth-child(even) {{ background: #fafbfd; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 12px 0; }}
  .kpi {{ background: #f7f9fc; border: 1px solid #e5ebf2; border-radius: 8px; padding: 14px; text-align: center; }}
  .kpi .label {{ font-size: 12px; color: var(--muted); margin-bottom: 4px; }}
  .kpi .value {{ font-size: 22px; font-weight: 700; color: var(--navy); }}
  .rec {{ padding: 12px 14px; border-radius: 8px; background: #f9f9f9; border-left: 5px solid {color}; margin-top: 10px; }}
  .rec strong {{ color: {color}; }}
  .charts {{ display: grid; grid-template-columns: 1fr; gap: 16px; }}
  .chart img {{ width: 100%; max-width: 100%; height: auto; border: 1px solid #eee; border-radius: 6px; }}
  .footer {{ color: #777; font-size: 12px; text-align: center; padding: 16px; }}
  .note {{ font-size: 13px; color: #555; background: #fbfbfb; padding: 10px 12px; border-radius: 6px; border: 1px solid #eee; }}
  @media (max-width: 800px) {{ .kpis {{ grid-template-columns: repeat(2, 1fr); }} }}
</style>
</head>
<body>
  <div class="header">
    <h1>Informe de Evaluación de Salto Vertical</h1>
    <div class="sub">{club_txt} &nbsp;|&nbsp; Protocolo CMJ / SJ &nbsp;|&nbsp; Generado: {fecha}</div>
  </div>
  <div class="container">
    <div class="card">
      <h2>Datos del jugador</h2>
      <p class="meta"><strong>Jugador:</strong> {jugador}</p>
      <p class="meta"><strong>Fecha del informe:</strong> {fecha}</p>
      <p class="meta"><strong>Tipos evaluados:</strong> CMJ (Counter Movement Jump) / SJ (Squat Jump)</p>
    </div>

    <div class="card">
      <h2>Indicadores principales</h2>
      <div class="kpis">
        <div class="kpi"><div class="label">Mejor CMJ</div><div class="value">{("" if pd.isna(resumen.loc[resumen['Tipo']=='CMJ','Mejor (cm)'].values[0]) else f"{float(resumen.loc[resumen['Tipo']=='CMJ','Mejor (cm)'].values[0]):.2f} cm")}</div></div>
        <div class="kpi"><div class="label">Mejor SJ</div><div class="value">{("" if pd.isna(resumen.loc[resumen['Tipo']=='SJ','Mejor (cm)'].values[0]) else f"{float(resumen.loc[resumen['Tipo']=='SJ','Mejor (cm)'].values[0]):.2f} cm")}</div></div>
        <div class="kpi"><div class="label">Índice Elástico</div><div class="value">{ie_txt}</div></div>
        <div class="kpi"><div class="label">Intentos totales</div><div class="value">{len(dfj)}</div></div>
      </div>
      <div class="rec"><strong>Recomendación:</strong> {recomendacion}</div>
    </div>

    <div class="card">
      <h2>Resumen por tipo de salto</h2>
      {tabla_html(resumen, resumen_cols)}
    </div>

    <div class="card">
      <h2>Gráficos</h2>
      <div class="charts">
        {img_control}
        {img_hist}
        {img_res}
      </div>
    </div>

    <div class="card">
      <h2>Detalle de intentos</h2>
      {tabla_html(dfj, detalle_cols)}
    </div>

    <div class="card">
      <h2>Criterios y fórmulas</h2>
      <div class="note">
        <p><strong>Tiempo de vuelo:</strong> t = (frame_aterrizaje - frame_despegue) / FPS</p>
        <p><strong>Altura:</strong> h(cm) = (9.81 × t² / 8) × 100</p>
        <p><strong>Velocidad de despegue:</strong> v0 = 9.81 × t / 2</p>
        <p><strong>Índice elástico:</strong> IE(%) = ((CMJ - SJ) / SJ) × 100</p>
        <p><strong>Lectura orientativa IE:</strong> &lt;10% déficit reactivo | 10-20% perfil equilibrado | &gt;20% déficit de fuerza base.</p>
      </div>
    </div>

    <div class="footer">
      Informe generado por Sistema de Evaluación de Salto Vertical (CMJ/SJ). La interpretación debe contextualizarse por el cuerpo técnico.
    </div>
  </div>
</body>
</html>"""
    return html, recomendacion, rec_class


# ----------------- UI -----------------
st.set_page_config(page_title="Evaluación Salto Vertical | CMJ/SJ", page_icon="🏋️", layout="wide")

st.markdown("""
<style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    .app-header {background: linear-gradient(135deg, #1f4e79, #2e75b6); padding: 1.2rem 1.5rem; border-radius: 10px; color: white; margin-bottom: 1rem;}
    .app-header h1 {margin:0; font-size: 1.8rem; color: white;}
    .app-header p {margin:0.3rem 0 0 0; opacity:0.95;}
    .small-note {color:#666; font-size:0.9rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="app-header">
  <h1>Evaluación de Salto Vertical (CMJ / SJ)</h1>
  <p>Sistema profesional de análisis por video para cuerpo técnico: métricas, gráficos e informe por jugador.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Configuración")
    club = st.text_input("Club / Equipo (opcional)", value="")
    jugador = st.text_input("Jugador", value="Daniel Gamarra")
    tipo = st.selectbox("Tipo de salto", ["CMJ", "SJ"], help="CMJ: contramovimiento. SJ: squat jump.")
    fps_manual = st.number_input("FPS reales del video (0 = automático)", min_value=0.0, max_value=1000.0, value=0.0, step=1.0,
                                 help="Si el video es en cámara lenta, indicá 120 o 240.")
    umbral = st.number_input("Umbral de despegue (px)", min_value=1, max_value=300, value=18, step=1,
                             help="Sensibilidad para detectar el despegue. Ajustar si no detecta bien.")
    guardar_hist = st.checkbox("Guardar intento en historial", value=True)
    st.caption(f"Entorno: OpenCV {cv2.__version__} · MediaPipe {mp.__version__}")

    st.divider()
    st.subheader("Protocolo recomendado")
    st.markdown(
        "- Cámara fija, de **costado** (perfil)\n"
        "- Cuerpo entero y **pies visibles**\n"
        "- **2 s quieto** antes y **1-2 s** después\n"
        "- Video total: 5–8 s\n"
        "- Mejor precisión: slow motion **120/240 FPS**"
    )

uploaded = st.file_uploader("Cargar video del salto (MP4, MOV, AVI, MKV)", type=["mp4", "mov", "avi", "mkv", "m4v"])

c1, c2 = st.columns([1.1, 1])
with c1:
    if uploaded is not None:
        st.subheader("Video")
        st.video(uploaded.getvalue())
    else:
        st.info("Subí un video para comenzar. Podés grabarlo con la cámara del celular y cargarlo aquí.")

with c2:
    st.subheader("Análisis")
    st.markdown(
        '<div class="small-note">El sistema detecta el despegue y aterrizaje, calcula tiempo de vuelo, altura, '
        'velocidad de despegue y genera gráficos + informe.</div>', unsafe_allow_html=True
    )
    analizar = st.button("Analizar video", type="primary", disabled=uploaded is None, use_container_width=True)

if analizar and uploaded is not None:
    video_bytes = uploaded.getvalue()
    suffix = os.path.splitext(uploaded.name)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    try:
        with st.spinner("Analizando video (detección de pose y cálculo de salto)..."):
            data = analizar_video(tmp_path, fps_manual if fps_manual > 0 else None, int(umbral))
            resultado, fig_control = calcular_salto(
                frames_arr=data["frames_arr"],
                y_arr=data["y_arr"],
                fps=data["fps"],
                jugador=jugador.strip() or "Jugador",
                tipo_salto=tipo,
                umbral_pixeles=int(umbral),
            )

        st.success("Análisis completado correctamente.")

        # KPIs
        st.subheader("Resultados del intento")
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Altura", f'{resultado["Altura_cm"]:.2f} cm')
        k2.metric("Tiempo de vuelo", f'{resultado["Tiempo_Vuelo_s"]:.4f} s')
        k3.metric("Vel. despegue", f'{resultado["Vel_Despegue_ms"]:.2f} m/s')
        k4.metric("Despegue (frame)", f'{resultado["Frame_Despegue"]}')
        k5.metric("Aterrizaje (frame)", f'{resultado["Frame_Aterrizaje"]}')

        info1, info2, info3, info4 = st.columns(4)
        info1.caption(f"FPS usados: {resultado['FPS']}")
        info2.caption(f"Resolución: {data['ancho']}x{data['alto']}")
        info3.caption(f"Frames video: {data['frames_video']}")
        info4.caption(f"Frames con pose detectada: {data['frames_detectados']}")

        st.subheader("Gráfico de control del salto")
        st.pyplot(fig_control)

        if guardar_hist:
            guardar_resultado(resultado, CSV_PLANTEL)
            st.toast("Intento guardado en el historial.", icon="✅")
            st.caption(f"Historial: {CSV_PLANTEL}")

        # Informe jugador
        st.divider()
        st.subheader(f"Informe del jugador: {resultado['Jugador']}")
        fig_hist = None
        fig_res = None
        resumen = None
        ie = np.nan
        dfj = pd.DataFrame([resultado])

        if os.path.exists(CSV_PLANTEL):
            df = pd.read_csv(CSV_PLANTEL)
            dfj, resumen, ie = resumen_jugador(df, resultado["Jugador"])

        if dfj is None or dfj.empty:
            dfj = pd.DataFrame([resultado])
            resumen = pd.DataFrame([{"Tipo": "CMJ", "Intentos": 1 if resultado["Tipo"] == "CMJ" else 0, "Mejor (cm)": resultado["Altura_cm"] if resultado["Tipo"] == "CMJ" else np.nan, "Promedio (cm)": resultado["Altura_cm"] if resultado["Tipo"] == "CMJ" else np.nan, "Último (cm)": resultado["Altura_cm"] if resultado["Tipo"] == "CMJ" else np.nan, "Mejor t vuelo (s)": resultado["Tiempo_Vuelo_s"] if resultado["Tipo"] == "CMJ" else np.nan, "Mejor vel (m/s)": resultado["Vel_Despegue_ms"] if resultado["Tipo"] == "CMJ" else np.nan},
                                     {"Tipo": "SJ", "Intentos": 1 if resultado["Tipo"] == "SJ" else 0, "Mejor (cm)": resultado["Altura_cm"] if resultado["Tipo"] == "SJ" else np.nan, "Promedio (cm)": resultado["Altura_cm"] if resultado["Tipo"] == "SJ" else np.nan, "Último (cm)": resultado["Altura_cm"] if resultado["Tipo"] == "SJ" else np.nan, "Mejor t vuelo (s)": resultado["Tiempo_Vuelo_s"] if resultado["Tipo"] == "SJ" else np.nan, "Mejor vel (m/s)": resultado["Vel_Despegue_ms"] if resultado["Tipo"] == "SJ" else np.nan}])
            ie = np.nan

        rec, rec_class = diagnosticar_ie(ie)
        ie_txt = "N/D (falta CMJ o SJ)" if pd.isna(ie) else f"{ie:.1f}%"

        r1, r2 = st.columns([1.2, 1])
        with r1:
            st.markdown("**Resumen por tipo**")
            st.dataframe(resumen, use_container_width=True, hide_index=True)
        with r2:
            st.markdown("**Índice elástico y recomendación**")
            st.metric("Índice elástico", ie_txt)
            if rec_class == "ok":
                st.success(rec)
            elif rec_class == "warn":
                st.warning(rec)
            elif rec_class == "bad":
                st.error(rec)
            else:
                st.info(rec)

        fig_hist = fig_historial(dfj, resultado["Jugador"])
        fig_res = fig_resumen(resumen, ie, resultado["Jugador"])

        g1, g2 = st.columns(2)
        with g1:
            if fig_hist is not None:
                st.markdown("**Historial de saltos**")
                st.pyplot(fig_hist)
        with g2:
            st.markdown("**CMJ vs SJ / Índice elástico**")
            st.pyplot(fig_res)

        # Guardar informe en disco
        slug = slugify(resultado["Jugador"])
        carpeta_j = os.path.join(CARPETA_INFORMES, slug)
        os.makedirs(carpeta_j, exist_ok=True)
        html, _, _ = generar_informe_html(resultado["Jugador"], club, resumen, ie, dfj, fig_control=fig_control, fig_hist=fig_hist, fig_res=fig_res)
        ruta_html = os.path.join(carpeta_j, f"informe_{slug}.html")
        with open(ruta_html, "w", encoding="utf-8") as f:
            f.write(html)

        # Guardar PNGs
        control_png = fig_to_png_bytes(fig_control)
        hist_png = fig_to_png_bytes(fig_hist) if fig_hist is not None else None
        res_png = fig_to_png_bytes(fig_res)
        with open(os.path.join(carpeta_j, f"control_{slug}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"), "wb") as f:
            f.write(control_png)
        if hist_png:
            with open(os.path.join(carpeta_j, f"historial_{slug}.png"), "wb") as f:
                f.write(hist_png)
        with open(os.path.join(carpeta_j, f"resumen_{slug}.png"), "wb") as f:
            f.write(res_png)

        st.markdown("**Detalle de intentos (historial del jugador)**")
        st.dataframe(dfj, use_container_width=True, hide_index=True)

        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button(
                "📄 Descargar informe HTML",
                data=html.encode("utf-8"),
                file_name=f"informe_{slug}.html",
                mime="text/html",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "📊 Descargar gráfico de control (PNG)",
                data=control_png,
                file_name=f"control_salto_{slug}.png",
                mime="image/png",
                use_container_width=True,
            )
        with d3:
            st.download_button(
                "📁 Descargar resultado (CSV)",
                data=pd.DataFrame([resultado]).to_csv(index=False).encode("utf-8"),
                file_name=f"resultado_{slug}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.caption(f"Informe guardado en: {ruta_html}")

    except Exception as e:
        st.error(f"No se pudo analizar el video: {e}")
        st.info("Sugerencias: verificá que se vean los pies y el cuerpo entero, que la cámara esté fija, y ajustá el umbral si es necesario.")
        with st.expander("Detalle técnico del error"):
            st.code(traceback.format_exc())
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass

st.divider()
with st.expander("Guía rápida de uso"):
    st.markdown(
        """
**1. Cargar video**: subí el video del salto (celular o cámara).  
**2. Completar datos**: jugador, tipo (CMJ/SJ) y FPS real si es slow motion (120/240).  
**3. Analizar**: el sistema detecta despegue/aterrizaje y calcula métricas.  
**4. Descargar informe**: bajá el HTML profesional con gráficos embebidos.

**Fórmulas**
- Tiempo de vuelo: `t = (frame_aterrizaje - frame_despegue) / FPS`
- Altura: `h(cm) = (9.81 * t² / 8) * 100`
- Velocidad de despegue: `v0 = 9.81 * t / 2`
- Índice elástico: `IE(%) = ((CMJ - SJ) / SJ) * 100`

**Nota de precisión**: 30 FPS (notebook) = estimación aproximada. Para evaluación confiable usar 120/240 FPS.
"""
    )

st.caption("Sistema de Evaluación de Salto Vertical (CMJ/SJ) • Uso local • MediaPipe + OpenCV")
