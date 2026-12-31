# evaluacion-salto-vertical-cmj-sj

App web (Streamlit + Python) para evaluar saltos verticales CMJ/SJ desde video: detecta despegue/aterrizaje, calcula tiempo de vuelo, altura y velocidad, y genera informes con gráficos por jugador.

## Contenido
- `app_salto.py`: app web (subís un video y genera el informe con gráficos)
- `salto_auto.py`: script por consola (cámara/video/demo)
- `diagnostico_plantel.py`: reporte por jugador/plantel
- `requirements.txt`: dependencias

## Ejecutar local
```bash
pip install -r requirements.txt
python -m streamlit run app_salto.py
```

## Deploy en Streamlit Community Cloud
1. Subir este repo a GitHub.
2. Ir a https://share.streamlit.io/
3. New app -> seleccionar repo/branch y `app_salto.py`.
