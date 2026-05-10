# tracker2

Proyecto mínimo para probar `roboflow/trackers` sobre `clip.mp4`.

## Preparar entorno

```bash
uv venv
uv sync
```

## Ejecutar tracking con detector genérico de Roboflow

```bash
uv run python scripts/run_tracking.py
```

Salida esperada:

- vídeo anotado en `outputs/clip.tracked.mp4`
- resultados MOT en `outputs/clip.mot.txt`

Este modo valida que `trackers` funciona, pero en este clip nocturno el detector genérico no encuentra prácticamente nada.

## Ejecutar tracking por movimiento

```bash
uv run python scripts/run_motion_tracking.py
```

Salida esperada:

- vídeo anotado en `outputs/clip.motion.tracked.mp4`
- resultados MOT en `outputs/clip.motion.mot.txt`

Este modo usa sustracción de fondo con OpenCV para generar detecciones y luego las pasa a `ByteTrack`.
Además aprende una máscara de movimiento persistente para suprimir vegetación oscilante y filtra tracks demasiado cortos o demasiado anclados a zonas con movimiento persistente.
Los tracks confirmados se muestran en amarillo (`ID N`) y los tracks provisionales (alargados, aún sin confirmar) en cyan (`F? N (Xf)`) para visualizar su trayectoria en construcción.

## Ajustes rápidos

- Cambiar modelo: `uv run python scripts/run_tracking.py --model rfdetr-base`
- Cambiar tracker: `uv run python scripts/run_tracking.py --tracker botsort`
- Ver preview: `uv run python scripts/run_tracking.py --display`
- Reducir ruido del tracking por movimiento: `uv run python scripts/run_motion_tracking.py --min-area 150 --warmup-frames 45`
- Ajuste usado para este clip: `uv run python scripts/run_motion_tracking.py --persistent-motion-threshold 0.08 --persistent-motion-dilation 17 --min-track-displacement 45`
- Ajustar visibilidad de tracks provisionales: `--provisional-min-frames 3 --provisional-flyby-min-width-height-ratio 2.5`
- Recuperar tracks que se vuelven finos (ratpenat de cara): `--thin-track-aspect 3 --thin-track-area-fraction 0.3`
- Visualizar la máscara de movimiento para depuración: `--show-mask`
- Exportar vídeo binario de centroides para bat_tracker: `--export-centroid-video --persistent-motion-threshold 0.08 --persistent-motion-dilation 17 --max-persistent-overlap 0.05`
