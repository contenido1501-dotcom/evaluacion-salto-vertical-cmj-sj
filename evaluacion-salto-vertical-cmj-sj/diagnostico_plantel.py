import argparse
import os
import re
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd

CARPETA = os.path.dirname(os.path.abspath(__file__))
CSV_ENTRADA = os.path.join(CARPETA, "resultados_plantel.csv")
CSV_REPORTE = os.path.join(CARPETA, "diagnostico_plantel.csv")
CARPETA_INFORMES = os.path.join(CARPETA, "informes")


def slugify(texto):
    texto = str(texto).strip().lower()
    texto = re.sub(r"[áàäâ]", "a", texto)
    texto = re.sub(r"[éèëê]", "e", texto)
    texto = re.sub(r"[íìïî]", "i", texto)
    texto = re.sub(r"[óòöô]", "o", texto)
    texto = re.sub(r"[úùüû]", "u", texto)
    texto = re.sub(r"ñ", "n", texto)
    texto = re.sub(r"[^a-z0-9]+", "_", texto)
    return texto.strip("_") or "jugador"


def diagnosticar(ie):
    if pd.isna(ie):
        return "Falta completar CMJ o SJ"
    elif ie < 10:
        return "Déficit reactivo -> Priorizar pliometría y rigidez tendinosa"
    elif 10 <= ie <= 20:
        return "Perfil equilibrado -> Mantener fuerza + potencia"
    else:
        return "Déficit fuerza base -> Priorizar fuerza máxima / sentadilla"


def cargar_datos():
    if not os.path.exists(CSV_ENTRADA):
        raise FileNotFoundError(
            f"No se encontró {CSV_ENTRADA}. Primero registrá saltos con salto_auto.py."
        )
    df = pd.read_csv(CSV_ENTRADA)
    if df.empty:
        raise ValueError("El archivo de resultados está vacío.")
    df["Altura_cm"] = pd.to_numeric(df["Altura_cm"], errors="coerce")
    df["Tiempo_Vuelo_s"] = pd.to_numeric(df.get("Tiempo_Vuelo_s"), errors="coerce")
    df["Vel_Despegue_ms"] = pd.to_numeric(df.get("Vel_Despegue_ms"), errors="coerce")
    df["FPS"] = pd.to_numeric(df.get("FPS"), errors="coerce")
    df["Jugador"] = df["Jugador"].astype(str).str.strip()
    df["Tipo"] = df["Tipo"].astype(str).str.strip().str.upper()
    return df


def resumen_jugador(df_jugador):
    filas = []
    for tipo in ["CMJ", "SJ"]:
        datos = df_jugador[df_jugador["Tipo"] == tipo]
        if datos.empty:
            filas.append({
                "Tipo": tipo,
                "Intentos": 0,
                "Mejor_cm": None,
                "Promedio_cm": None,
                "Ultimo_cm": None,
                "Mejor_t_vuelo_s": None,
                "Mejor_vel_ms": None,
            })
            continue
        idx_mejor = datos["Altura_cm"].idxmax()
        mejor = datos.loc[idx_mejor]
        filas.append({
            "Tipo": tipo,
            "Intentos": int(len(datos)),
            "Mejor_cm": round(float(mejor["Altura_cm"]), 2),
            "Promedio_cm": round(float(datos["Altura_cm"].mean()), 2),
            "Ultimo_cm": round(float(datos["Altura_cm"].iloc[-1]), 2),
            "Mejor_t_vuelo_s": round(float(mejor["Tiempo_Vuelo_s"]), 4) if pd.notna(mejor.get("Tiempo_Vuelo_s")) else None,
            "Mejor_vel_ms": round(float(mejor["Vel_Despegue_ms"]), 2) if pd.notna(mejor.get("Vel_Despegue_ms")) else None,
        })
    resumen = pd.DataFrame(filas)

    mejor_cmj = resumen.loc[resumen["Tipo"] == "CMJ", "Mejor_cm"].values[0]
    mejor_sj = resumen.loc[resumen["Tipo"] == "SJ", "Mejor_cm"].values[0]
    ie = None
    if pd.notna(mejor_cmj) and pd.notna(mejor_sj) and mejor_sj != 0:
        ie = round(((float(mejor_cmj) - float(mejor_sj)) / float(mejor_sj)) * 100, 1)
    return resumen, ie


def grafico_historial_jugador(df_jugador, jugador, carpeta):
    plt.figure(figsize=(9, 4.5))
    hay_datos = False
    for tipo, color in [("CMJ", "#1f77b4"), ("SJ", "#ff7f0e")]:
        datos = df_jugador[df_jugador["Tipo"] == tipo].reset_index(drop=True)
        if datos.empty:
            continue
        hay_datos = True
        x = list(range(1, len(datos) + 1))
        y = datos["Altura_cm"].astype(float).tolist()
        plt.plot(x, y, marker="o", label=tipo, color=color)
        for xi, yi in zip(x, y):
            plt.text(xi, yi, f"{yi:.1f}", ha="center", va="bottom", fontsize=8)
    if not hay_datos:
        plt.close()
        return None
    plt.title(f"Historial de saltos - {jugador}")
    plt.xlabel("Intento N°")
    plt.ylabel("Altura (cm)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    ruta = os.path.join(carpeta, f"historial_{slugify(jugador)}.png")
    plt.savefig(ruta, dpi=150)
    plt.close()
    return ruta


def grafico_resumen_jugador(resumen, ie, jugador, carpeta):
    cmj = resumen.loc[resumen["Tipo"] == "CMJ", "Mejor_cm"].values[0]
    sj = resumen.loc[resumen["Tipo"] == "SJ", "Mejor_cm"].values[0]
    cmj_val = float(cmj) if pd.notna(cmj) else 0.0
    sj_val = float(sj) if pd.notna(sj) else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    # Mejor CMJ vs SJ
    axes[0].bar(["CMJ", "SJ"], [cmj_val, sj_val], color=["#1f77b4", "#ff7f0e"])
    axes[0].set_title("Mejor salto (cm)")
    axes[0].set_ylabel("Altura (cm)")
    for i, v in enumerate([cmj_val, sj_val]):
        if v > 0:
            axes[0].text(i, v, f"{v:.2f} cm", ha="center", va="bottom", fontsize=9)
    axes[0].grid(True, axis="y", alpha=0.3)

    # Índice elástico
    if ie is None:
        axes[1].text(0.5, 0.5, "Falta CMJ o SJ", ha="center", va="center", fontsize=12)
        axes[1].set_axis_off()
    else:
        color = "#e74c3c" if ie < 10 else ("#2ecc71" if ie <= 20 else "#f39c12")
        axes[1].bar(["Índice elástico"], [ie], color=[color])
        axes[1].axhline(10, color="gray", linestyle="--", linewidth=1, label="10%")
        axes[1].axhline(20, color="gray", linestyle=":", linewidth=1, label="20%")
        axes[1].set_ylabel("%")
        axes[1].set_title("Índice elástico ((CMJ-SJ)/SJ)*100")
        axes[1].text(0, ie, f"{ie:.1f}%", ha="center", va="bottom", fontsize=10)
        axes[1].legend()
        axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle(f"Resumen - {jugador}")
    plt.tight_layout()
    ruta = os.path.join(carpeta, f"resumen_{slugify(jugador)}.png")
    plt.savefig(ruta, dpi=150)
    plt.close()
    return ruta


def generar_html(jugador, resumen, ie, recomendacion, df_jugador, carpeta, img_historial, img_resumen):
    slug = slugify(jugador)
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M")
    filas_detalle = ""
    for _, r in df_jugador.iterrows():
        filas_detalle += (
            "<tr>"
            f"<td>{r.get('Tipo','')}</td>"
            f"<td>{r.get('FPS','')}</td>"
            f"<td>{r.get('Frame_Despegue','')}</td>"
            f"<td>{r.get('Frame_Aterrizaje','')}</td>"
            f"<td>{r.get('Tiempo_Vuelo_s','')}</td>"
            f"<td>{r.get('Altura_cm','')}</td>"
            f"<td>{r.get('Vel_Despegue_ms','')}</td>"
            "</tr>"
        )

    filas_resumen = ""
    for _, r in resumen.iterrows():
        filas_resumen += (
            "<tr>"
            f"<td>{r['Tipo']}</td>"
            f"<td>{r['Intentos']}</td>"
            f"<td>{'' if pd.isna(r['Mejor_cm']) else r['Mejor_cm']}</td>"
            f"<td>{'' if pd.isna(r['Promedio_cm']) else r['Promedio_cm']}</td>"
            f"<td>{'' if pd.isna(r['Ultimo_cm']) else r['Ultimo_cm']}</td>"
            f"<td>{'' if pd.isna(r['Mejor_t_vuelo_s']) else r['Mejor_t_vuelo_s']}</td>"
            f"<td>{'' if pd.isna(r['Mejor_vel_ms']) else r['Mejor_vel_ms']}</td>"
            "</tr>"
        )

    img_hist = f'<img src="{os.path.basename(img_historial)}" alt="Historial" style="max-width:100%;">' if img_historial else "<p>Sin datos para gráfico.</p>"
    img_res = f'<img src="{os.path.basename(img_resumen)}" alt="Resumen" style="max-width:100%;">' if img_resumen else "<p>Sin datos para gráfico.</p>"
    ie_txt = "N/D (falta CMJ o SJ)" if ie is None else f"{ie:.1f}%"

    html = f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <title>Informe de salto - {jugador}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; color: #222; }}
    h1,h2 {{ margin-bottom: 8px; }}
    .meta {{ color: #555; margin-bottom: 20px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 12px 0 20px; }}
    th, td {{ border: 1px solid #ccc; padding: 8px; text-align: center; }}
    th {{ background: #f5f5f5; }}
    .card {{ border: 1px solid #ddd; padding: 16px; margin: 16px 0; border-radius: 8px; }}
    .ok {{ color: #1e8449; font-weight: bold; }}
    .warn {{ color: #b9770e; font-weight: bold; }}
    .bad {{ color: #c0392b; font-weight: bold; }}
  </style>
</head>
<body>
  <h1>Informe de salto vertical</h1>
  <div class="meta"><strong>Jugador:</strong> {jugador} &nbsp;|&nbsp; <strong>Fecha informe:</strong> {fecha}</div>

  <div class="card">
    <h2>Resumen</h2>
    <table>
      <tr><th>Tipo</th><th>Intentos</th><th>Mejor (cm)</th><th>Promedio (cm)</th><th>Último (cm)</th><th>Mejor t vuelo (s)</th><th>Mejor vel despegue (m/s)</th></tr>
      {filas_resumen}
    </table>
    <p><strong>Índice elástico:</strong> {ie_txt}</p>
    <p><strong>Recomendación:</strong> {recomendacion}</p>
  </div>

  <div class="card">
    <h2>Gráficos</h2>
    <h3>Historial</h3>
    {img_hist}
    <h3>Resumen CMJ/SJ e índice elástico</h3>
    {img_res}
  </div>

  <div class="card">
    <h2>Detalle de intentos</h2>
    <table>
      <tr><th>Tipo</th><th>FPS</th><th>Frame despegue</th><th>Frame aterrizaje</th><th>Tiempo vuelo (s)</th><th>Altura (cm)</th><th>Vel. despegue (m/s)</th></tr>
      {filas_detalle}
    </table>
  </div>

  <div class="card">
    <h2>Fórmulas usadas</h2>
    <p>Tiempo de vuelo: t = (frame_aterrizaje - frame_despegue) / FPS</p>
    <p>Altura: h(cm) = (9.81 * t² / 8) * 100</p>
    <p>Velocidad de despegue: v0 = 9.81 * t / 2</p>
    <p>Índice elástico: IE(%) = ((CMJ - SJ) / SJ) * 100</p>
  </div>
</body>
</html>"""
    ruta = os.path.join(carpeta, f"informe_{slug}.html")
    with open(ruta, "w", encoding="utf-8") as f:
        f.write(html)
    return ruta


def generar_informe_jugador(df, jugador):
    df_jugador = df[df["Jugador"].str.lower() == jugador.lower()].copy().reset_index(drop=True)
    if df_jugador.empty:
        raise ValueError(f"No se encontraron registros para el jugador: {jugador}")

    slug = slugify(jugador)
    carpeta = os.path.join(CARPETA_INFORMES, slug)
    os.makedirs(carpeta, exist_ok=True)

    # Guardar detalle del jugador
    ruta_detalle = os.path.join(carpeta, f"intentos_{slug}.csv")
    df_jugador.to_csv(ruta_detalle, index=False, encoding="utf-8")

    resumen, ie = resumen_jugador(df_jugador)
    recomendacion = diagnosticar(ie)
    ruta_resumen = os.path.join(carpeta, f"resumen_{slug}.csv")
    resumen_out = resumen.copy()
    resumen_out["Indice_Elastico_%"] = ie
    resumen_out["Recomendacion"] = recomendacion
    resumen_out.to_csv(ruta_resumen, index=False, encoding="utf-8")

    img_hist = grafico_historial_jugador(df_jugador, jugador, carpeta)
    img_res = grafico_resumen_jugador(resumen, ie, jugador, carpeta)
    ruta_html = generar_html(jugador, resumen, ie, recomendacion, df_jugador, carpeta, img_hist, img_res)

    return {
        "jugador": jugador,
        "carpeta": carpeta,
        "html": ruta_html,
        "resumen_csv": ruta_resumen,
        "detalle_csv": ruta_detalle,
        "historial_png": img_hist,
        "resumen_png": img_res,
        "indice_elastico": ie,
        "recomendacion": recomendacion,
        "resumen": resumen,
    }


def generar_graficos_plantel(df, mejores):
    graficos = []
    if not df.empty:
        plt.figure(figsize=(10, 5))
        for (jugador, tipo), grupo in df.groupby(["Jugador", "Tipo"]):
            x = range(1, len(grupo) + 1)
            plt.plot(x, grupo["Altura_cm"], marker="o", label=f"{jugador} - {tipo}")
        plt.title("Historial de saltos (todas las mediciones)")
        plt.xlabel("Intento N°")
        plt.ylabel("Altura (cm)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        ruta = os.path.join(CARPETA, "grafico_historial_saltos.png")
        plt.savefig(ruta, dpi=150)
        plt.close()
        graficos.append(ruta)

    if not mejores.empty:
        jugadores = mejores["Jugador"].astype(str).tolist()
        x = list(range(len(jugadores)))
        ancho = 0.35
        cmj = mejores["CMJ"].fillna(0)
        sj = mejores["SJ"].fillna(0)
        plt.figure(figsize=(max(8, len(jugadores) * 1.5), 5))
        plt.bar([i - ancho / 2 for i in x], cmj, width=ancho, label="CMJ (cm)")
        plt.bar([i + ancho / 2 for i in x], sj, width=ancho, label="SJ (cm)")
        plt.title("Mejor salto por jugador (CMJ vs SJ)")
        plt.xlabel("Jugador")
        plt.ylabel("Altura (cm)")
        plt.xticks(x, jugadores, rotation=20, ha="right")
        plt.legend()
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        ruta = os.path.join(CARPETA, "grafico_cmj_vs_sj.png")
        plt.savefig(ruta, dpi=150)
        plt.close()
        graficos.append(ruta)

    if not mejores.empty and mejores["Indice_Elastico_%"].notna().any():
        datos = mejores.dropna(subset=["Indice_Elastico_%"])
        jugadores = datos["Jugador"].astype(str).tolist()
        valores = datos["Indice_Elastico_%"].tolist()
        colores = ["#e74c3c" if v < 10 else ("#2ecc71" if v <= 20 else "#f39c12") for v in valores]
        plt.figure(figsize=(max(8, len(jugadores) * 1.5), 5))
        barras = plt.bar(jugadores, valores, color=colores)
        plt.axhline(10, color="gray", linestyle="--", linewidth=1, label="Umbral 10%")
        plt.axhline(20, color="gray", linestyle=":", linewidth=1, label="Umbral 20%")
        plt.title("Índice elástico por jugador ((CMJ-SJ)/SJ * 100)")
        plt.xlabel("Jugador")
        plt.ylabel("Índice elástico (%)")
        plt.xticks(rotation=20, ha="right")
        for bar, v in zip(barras, valores):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
        plt.legend()
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        ruta = os.path.join(CARPETA, "grafico_indice_elastico.png")
        plt.savefig(ruta, dpi=150)
        plt.close()
        graficos.append(ruta)
    return graficos


def generar_reporte_plantel(df):
    mejores = df.groupby(["Jugador", "Tipo"])["Altura_cm"].max().unstack().reset_index()
    if "CMJ" not in mejores.columns:
        mejores["CMJ"] = None
    if "SJ" not in mejores.columns:
        mejores["SJ"] = None
    mejores["Indice_Elastico_%"] = ((mejores["CMJ"] - mejores["SJ"]) / mejores["SJ"]) * 100
    mejores["Indice_Elastico_%"] = mejores["Indice_Elastico_%"].round(1)
    mejores["Recomendacion_Entrenamiento"] = mejores["Indice_Elastico_%"].apply(diagnosticar)
    mejores.to_csv(CSV_REPORTE, index=False, encoding="utf-8")
    graficos = generar_graficos_plantel(df, mejores)
    return mejores, graficos


def main():
    parser = argparse.ArgumentParser(description="Genera reportes de saltos por jugador y del plantel.")
    parser.add_argument("--jugador", help="Nombre exacto del jugador (como figura en el CSV). Si se omite, genera para todos.", default=None)
    parser.add_argument("--solo-plantel", action="store_true", help="Genera solo el reporte general del plantel.")
    args = parser.parse_args()

    df = cargar_datos()
    mejores, graficos = generar_reporte_plantel(df)

    print("\n=== REPORTE DE SALTOS DEL PLANTEL ===")
    print(mejores.to_string(index=False))
    print(f"\nReporte plantel exportado a: {CSV_REPORTE}")
    if graficos:
        print("Gráficos plantel:")
        for g in graficos:
            print(f" - {g}")

    if args.solo_plantel:
        return

    jugadores = [args.jugador] if args.jugador else sorted(df["Jugador"].dropna().unique().tolist())
    print("\n=== INFORMES POR JUGADOR ===")
    for jugador in jugadores:
        info = generar_informe_jugador(df, jugador)
        ie = "N/D" if info["indice_elastico"] is None else f"{info['indice_elastico']:.1f}%"
        print(f"\nJugador: {info['jugador']}")
        print(f"  Índice elástico: {ie}")
        print(f"  Recomendación: {info['recomendacion']}")
        print(f"  Informe HTML: {info['html']}")
        print(f"  Resumen CSV:  {info['resumen_csv']}")
        print(f"  Detalle CSV:  {info['detalle_csv']}")
        print(f"  Gráfico historial: {info['historial_png']}")
        print(f"  Gráfico resumen:   {info['resumen_png']}")


if __name__ == "__main__":
    main()
