# Mood Detector

Aplicación de escritorio minimalista para detección de emociones faciales en tiempo real usando **OpenCV DNN**, modelos preentrenados **ONNX** e interfaz nativa con **PySide6**.

## Características

- **Detección facial rápida:** OpenCV `FaceDetectorYN` con **YuNet** (`face_detection_yunet_2023mar.onnx`).
- **Clasificación de emociones (8 clases):** `Anger`, `Contempt`, `Disgust`, `Fear`, `Happiness`, `Neutral`, `Sadness` y `Surprise` usando **EmotiEffLib / HSEmotion EfficientNet-B0** (`enet_b0_8_best_vgaf.onnx`), entrenado en AffectNet + VGGFace2.
- **Inferencia asíncrona:** la captura de cámara (`MJPG` 1280×720) y la inferencia corren en hilos separados para mantener la vista previa fluida.
- **Suavizado temporal (EMA):** evita parpadeos entre emociones cuadro a cuadro.
- **Interfaz nativa minimalista:** tema oscuro, barras de probabilidad en tiempo real, indicador de FPS/latencia y soporte para múltiples cámaras.

## Estructura del proyecto

```text
mood_detector/
├── app.py              # Interfaz nativa PySide6 y captura de video
├── detector.py         # Motor de detección facial y clasificación ONNX
├── models/             # Modelos preentrenados ONNX (YuNet, EfficientNet-B0)
├── requirements.txt    # Dependencias de Python
└── .gitignore
```

## Instalación

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

```bash
python app.py
```

### Opciones de línea de comandos

```bash
# Seleccionar otra cámara (por defecto: 0)
python app.py --camera 1
```

### Atajos de teclado

- `Esc` o `Q`: cerrar la aplicación.
# Mood-Detector
