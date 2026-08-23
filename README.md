# Face ID

Aplicacion local de captura y reconocimiento facial con OpenCV LBPH.

## Instalacion

```bash
/usr/local/bin/python3 -m pip install -r requirements.txt
```

## Ejecucion

```bash
/usr/local/bin/python3 face-ID.py
```

Selecciona `1` para registrar fotos o `2` para reconocer en vivo.

La fuente de video por defecto es la camara local (`0`). Para una camara IP RTSP:

```bash
export CAMERA_SOURCE='rtsp://usuario:contrasena@192.168.1.50:554/stream'
/usr/local/bin/python3 face-ID.py
```

Las fotos de entrenamiento se guardan localmente en `dataset/` y no se incluyen en Git.
