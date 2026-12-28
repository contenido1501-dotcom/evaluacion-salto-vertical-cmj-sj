import argparse
import csv
import os
from datetime import datetime

import cv2
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np

# --- CONFIGURACIÓN ---
FUENTE = "CAMARA"  # "CAMARA" para grabar con la notebook, o una ruta de archivo .mp4
VIDEO_PATH = "salto_jugador.mp4"  # usado solo si FUENTE != "CAMARA"
JUGADOR = "Apellido, Nombre"
TIPO_SALTO = "CMJ"  # "CMJ" o "SJ"
FPS_MANUAL = None  # Poné 120 o 240 si grabaste con celular en slow motion. None = usar FPS real del video/cámara
CAMARA_INDEX = 0  # 0 = cámara por defecto de la notebook
CSV_SALIDA = "resultados_plantel.csv"
UMBRAL_PIXELES = 18  # Sensibilidad de despegue en píxeles (ajustar según distancia de cámara)

CARPETA_SALIDA = os.path.dirname(os.path.abspath(__file__))


def grabar_desde_camara(indice=0):
    cap = cv2.VideoCapture(indice)
    if not cap.isOpened():
        raise RuntimeError(
            f"No se pudo abrir la cámara (índice {indice}). "
            "Verificá que la notebook tenga cámara y que no la esté usando otra app."
        )

    fps_cam = cap.get(cv2.CAP_PROP_FPS)
    if not fps_cam or fps_cam <= 1 or np.isnan(fps_cam):
        fps_cam = 30.0
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    nombre = f"salto_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    ruta_salida = os.path.join(CARPETA_SALIDA, nombre)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(ruta_salida, fourcc, fps_cam, (ancho, alto))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("No se pudo crear el archivo de video de salida.")

    grabando = False
    frames_grabados = 0
    print("\n=== GRABACIÓN CON CÁMARA ===")
    print(f"Cámara: {ancho}x{alto} @ {fps_cam:.1f} FPS")
    print("Controles en la ventana de video:")
    print("  ESPACIO = iniciar / detener grabación")
    print("  ESC o Q = salir")
    print("Consejo: dejá unos segundos antes y después del salto mientras grabás.")
    if fps_cam < 60:
        print(
            f"AVISO: la cámara está a {fps_cam:.0f} FPS. Para medir saltos con precisión "
            "se recomienda 120/240 FPS (cámara de celular en slow motion). "
            "Con 30 FPS el resultado es aproximado."
        )

    while True:
        ret, frame = cap.read()
        if not ret:
            print("No se pudo leer frame de la cámara.")
            break

        vista = frame.copy()
        estado = "GRABANDO" if grabando else "EN PAUSA (ESPACIO para grabar)"
        color = (0, 0, 255) if grabando else (0, 255, 255)
        cv2.putText(vista, estado, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(
            vista,
            f"Frames: {frames_grabados} | FPS: {fps_cam:.1f}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            vista,
            "ESPACIO: iniciar/detener | ESC/Q: salir",
            (20, alto - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
        )
        if grabando:
            cv2.circle(vista, (ancho - 30, 30), 10, (0, 0, 255), -1)
            writer.write(frame)
            frames_grabados += 1

        cv2.imshow("Salto - Camara (ESPACIO graba, ESC sale)", vista)
        key = cv2.waitKey(1) & 0xFF

        if key == 32:  # ESPACIO
            grabando = not grabando
            if grabando:
                print(">> Grabación iniciada.")
            else:
                print(f">> Grabación detenida. Frames grabados: {frames_grabados}")
        elif key in (27, ord("q"), ord("Q")):
            print(">> Salida solicitada.")
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    if frames_grabados < 10:
        if os.path.exists(ruta_salida):
            os.remove(ruta_salida)
        raise RuntimeError(
            "No se grabaron suficientes frames. Volvé a intentar y grabá el salto completo."
        )

    duracion = frames_grabados / fps_cam
    print(f"Video guardado: {ruta_salida}")
    print(f"Duración: {duracion:.2f} s ({frames_grabados} frames @ {fps_cam:.1f} FPS)")
    return ruta_salida, fps_cam


def analizar_video(video_path, fps_manual, umbral_pixeles):
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir: {video_path}")

    fps = fps_manual if fps_manual else cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1 or np.isnan(fps):
        fps = 30.0
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    alturas_pies = []  # Coordenada Y (en OpenCV, Y=0 es arriba y Y=alto es abajo)
    frames_idx = []
    idx = 0

    print(f"\nProcesando video con MediaPipe: {video_path}")
    print(f"Resolución: {ancho}x{alto} | FPS usados para cálculo: {fps}")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            # Punteras de ambos pies (31: pie izquierdo, 32: pie derecho)
            y_izq = lm[mp_pose.PoseLandmark.LEFT_FOOT_INDEX].y * alto
            y_der = lm[mp_pose.PoseLandmark.RIGHT_FOOT_INDEX].y * alto
            # Tomamos el pie más cercano al suelo (mayor valor de Y)
            y_suelo_pie = max(y_izq, y_der)
            alturas_pies.append(y_suelo_pie)
            frames_idx.append(idx)

        idx += 1

    cap.release()
    pose.close()

    if len(alturas_pies) < 10:
        raise ValueError(
            "No se detectó la pose en suficientes frames. "
            "Asegurate de que el cuerpo entero (especialmente los pies) esté visible, con buena luz."
        )

    return np.array(frames_idx), np.array(alturas_pies), float(fps)


def calcular_salto(frames_arr, y_arr, fps, jugador, tipo_salto, umbral_pixeles, csv_salida, mostrar=True):
    # Suavizado ligero para eliminar vibración de detección
    kernel = np.ones(3) / 3
    y_suave = np.convolve(y_arr, kernel, mode="same")

    # Línea base del suelo (mediana del primer 15% del video antes del salto)
    n_base = max(5, int(len(y_suave) * 0.15))
    linea_suelo = np.median(y_suave[:n_base])

    # En pantalla, saltar significa que Y disminuye (sube hacia el borde superior)
    elevacion = linea_suelo - y_suave

    # Detectar el pico máximo del salto y buscar hacia atrás/adelante el cruce del umbral
    pico_idx = int(np.argmax(elevacion))
    en_aire = elevacion > umbral_pixeles

    # Buscar despegue antes del pico
    f_despegue = None
    for i in range(pico_idx, 0, -1):
        if not en_aire[i]:
            f_despegue = int(frames_arr[i])
            break

    # Buscar aterrizaje después del pico
    f_aterrizaje = None
    for i in range(pico_idx, len(en_aire)):
        if not en_aire[i]:
            f_aterrizaje = int(frames_arr[i])
            break

    if f_despegue is None or f_aterrizaje is None or f_aterrizaje <= f_despegue:
        raise ValueError(
            "No se pudo detectar el salto limpio. Probá ajustar UMBRAL_PIXELES "
            f"(actual: {umbral_pixeles}) o grabar con el cuerpo entero visible."
        )

    # Cálculos físicos
    g = 9.81
    t_vuelo = (f_aterrizaje - f_despegue) / fps
    altura_cm = ((g * (t_vuelo ** 2)) / 8) * 100
    vel_despegue = (g * t_vuelo) / 2

    print(f"\n--- RESULTADO AUTOMÁTICO ({jugador} - {tipo_salto}) ---")
    print(f"Frame despegue: {f_despegue} | Frame aterrizaje: {f_aterrizaje}")
    print(f"Tiempo de vuelo: {round(t_vuelo, 4)} s")
    print(f"Altura del salto: {round(altura_cm, 2)} cm")
    print(f"Velocidad de despegue: {round(vel_despegue, 2)} m/s")

    # Guardar en CSV
    existe = os.path.isfile(csv_salida)
    with open(csv_salida, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not existe:
            writer.writerow([
                "Jugador",
                "Tipo",
                "FPS",
                "Frame_Despegue",
                "Frame_Aterrizaje",
                "Tiempo_Vuelo_s",
                "Altura_cm",
                "Vel_Despegue_ms",
            ])
        writer.writerow([
            jugador,
            tipo_salto,
            fps,
            f_despegue,
            f_aterrizaje,
            round(t_vuelo, 4),
            round(altura_cm, 2),
            round(vel_despegue, 2),
        ])
    print(f"Resultado guardado en: {csv_salida}")

    # Gráfico de control visual para validar despegue y caída
    plt.figure(figsize=(10, 4))
    plt.plot(frames_arr, elevacion, label="Altura pies respecto al suelo (px)")
    plt.axhline(
        umbral_pixeles, color="gray", linestyle="--", label="Umbral despegue"
    )
    plt.axvline(
        f_despegue, color="green", linestyle="-", label=f"Despegue ({f_despegue})"
    )
    plt.axvline(
        f_aterrizaje, color="red", linestyle="-", label=f"Caída ({f_aterrizaje})"
    )
    plt.title(f"{jugador} - {tipo_salto}: {round(altura_cm, 2)} cm")
    plt.xlabel("Frame")
    plt.ylabel("Elevación (px)")
    plt.legend()
    plt.tight_layout()

    nombre_png = f"resultado_{tipo_salto}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    ruta_png = os.path.join(os.path.dirname(os.path.abspath(csv_salida)), nombre_png)
    plt.savefig(ruta_png, dpi=150)
    print(f"Gráfico guardado en: {ruta_png}")
    if mostrar:
        try:
            plt.show()
        except Exception:
            pass
    plt.close()

    return {
        "jugador": jugador,
        "tipo": tipo_salto,
        "fps": fps,
        "frame_despegue": f_despegue,
        "frame_aterrizaje": f_aterrizaje,
        "tiempo_vuelo_s": round(t_vuelo, 4),
        "altura_cm": round(altura_cm, 2),
        "vel_despegue_ms": round(vel_despegue, 2),
    }


def simular_salto(fps=30.0, altura_objetivo_cm=35.0, jugador="Jugador Demo", tipo_salto="CMJ", umbral_pixeles=18, csv_salida=None, mostrar=False):
    """Genera una trayectoria de salto simulada (sin cámara ni video) para probar el sistema."""
    if csv_salida is None:
        csv_salida = os.path.join(CARPETA_SALIDA, CSV_SALIDA)

    g = 9.81
    altura_m = altura_objetivo_cm / 100.0
    t_vuelo = np.sqrt(8 * altura_m / g)  # de la fórmula altura = g*t^2/8
    frames_vuelo = max(2, int(round(t_vuelo * fps)))

    # Construimos una señal de posición Y del pie (pixeles en imagen)
    # Y grande = más abajo en la imagen. Línea de suelo ~ 420 px.
    linea_suelo = 420.0
    reposo_pre = int(fps * 1.0)   # 1s parado antes
    reposo_post = int(fps * 1.0)  # 1s parado después
    total = reposo_pre + frames_vuelo + reposo_post + 10

    frames_arr = np.arange(total, dtype=int)
    y_arr = np.full(total, linea_suelo, dtype=float)

    # Pequeño ruido realista
    rng = np.random.default_rng(42)
    y_arr += rng.normal(0, 1.0, size=total)

    # Parábola de vuelo: durante el vuelo el pie sube (Y baja) y baja.
    # h(t) = v0*t - 0.5*g*t^2, con v0 = g*t_vuelo/2
    v0 = g * t_vuelo / 2
    escala_px_por_m = 600.0  # escala arbitraria para visualizar (px por metro)
    for k in range(frames_vuelo + 1):
        t = k / fps
        h_m = v0 * t - 0.5 * g * t * t
        if h_m < 0:
            h_m = 0
        idx = reposo_pre + k
        if idx < total:
            y_arr[idx] = linea_suelo - (h_m * escala_px_por_m) + rng.normal(0, 0.8)

    # Pequeña flexión previa si es CMJ (baja un poco antes de despegar)
    if tipo_salto == "CMJ":
        dip_frames = max(2, int(fps * 0.15))
        for k in range(dip_frames):
            idx = reposo_pre - dip_frames + k
            if 0 <= idx < total:
                y_arr[idx] = linea_suelo + 12 * np.sin(np.pi * k / dip_frames) + rng.normal(0, 0.8)

    print("\n=== MODO SIMULACIÓN (sin cámara) ===")
    print(f"FPS simulado: {fps} | Altura objetivo: {altura_objetivo_cm} cm | Tipo: {tipo_salto}")
    print(f"Frames de vuelo simulados: {frames_vuelo} (t_vuelo teórico: {t_vuelo:.4f} s)")

    return calcular_salto(
        frames_arr=frames_arr,
        y_arr=y_arr,
        fps=float(fps),
        jugador=jugador,
        tipo_salto=tipo_salto,
        umbral_pixeles=umbral_pixeles,
        csv_salida=csv_salida,
        mostrar=mostrar,
    )


def main():
    parser = argparse.ArgumentParser(description="Graba un salto con la cámara y calcula estadísticas.")
    parser.add_argument("--video", help="Ruta de un video existente (omite la cámara).", default=None)
    parser.add_argument("--jugador", default=JUGADOR)
    parser.add_argument("--tipo", default=TIPO_SALTO, choices=["CMJ", "SJ"])
    parser.add_argument("--fps", type=float, default=FPS_MANUAL)
    parser.add_argument("--camara", type=int, default=CAMARA_INDEX)
    parser.add_argument("--umbral", type=float, default=UMBRAL_PIXELES)
    parser.add_argument("--demo", action="store_true", help="Simula un salto (sin cámara) para probar el sistema.")
    parser.add_argument("--altura-demo", type=float, default=35.0, help="Altura del salto simulado en cm (solo con --demo).")
    parser.add_argument("--no-mostrar", action="store_true", help="No abrir la ventana del gráfico (solo guardarlo).")
    args = parser.parse_args()

    csv_salida = os.path.join(CARPETA_SALIDA, CSV_SALIDA)
    mostrar = not args.no_mostrar

    if args.demo:
        fps_demo = args.fps if args.fps else 30.0
        simular_salto(
            fps=fps_demo,
            altura_objetivo_cm=args.altura_demo,
            jugador=args.jugador,
            tipo_salto=args.tipo,
            umbral_pixeles=args.umbral,
            csv_salida=csv_salida,
            mostrar=mostrar,
        )
        return

    if args.video:
        video_path = args.video
        fps_manual = args.fps
    else:
        video_path, fps_cam = grabar_desde_camara(args.camara)
        fps_manual = args.fps if args.fps else fps_cam

    frames_arr, y_arr, fps = analizar_video(
        video_path=video_path,
        fps_manual=fps_manual,
        umbral_pixeles=args.umbral,
    )
    calcular_salto(
        frames_arr=frames_arr,
        y_arr=y_arr,
        fps=fps,
        jugador=args.jugador,
        tipo_salto=args.tipo,
        umbral_pixeles=args.umbral,
        csv_salida=csv_salida,
        mostrar=mostrar,
    )


if __name__ == "__main__":
    main()
