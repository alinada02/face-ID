import os

import cv2
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
CAMERA_SOURCE = os.environ.get("CAMERA_SOURCE", "0")
MAX_FOTOS = 5
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def abrir_camara():
    source = int(CAMERA_SOURCE) if CAMERA_SOURCE.isdigit() else CAMERA_SOURCE
    return cv2.VideoCapture(source)


def capturar_fotos(nombre_usuario):
    user_path = os.path.join(DATASET_DIR, nombre_usuario)
    os.makedirs(user_path, exist_ok=True)
    fotos_existentes = [
        nombre
        for nombre in os.listdir(user_path)
        if nombre.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    contador = len(fotos_existentes)
    objetivo = contador + MAX_FOTOS
    cap = abrir_camara()

    if not cap.isOpened():
        print("[ERROR] No se pudo acceder a la cámara web.")
        return

    print("\n[CAPTURA] Pulsa 's' para guardar una foto y 'q' para salir.")
    while contador < objetivo:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] No se pudo leer el fotograma de la cámara.")
            break

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rostros = face_cascade.detectMultiScale(
            gris, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30)
        )
        for x, y, w, h in rostros:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Fotos: {contador}/{objetivo}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

        cv2.imshow("Captura de Rostro - Domotica", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            if len(rostros) == 0:
                print("[AVISO] No se detectó ningún rostro claro.")
                continue
            x, y, w, h = rostros[0]
            contador += 1
            ruta_imagen = os.path.join(
                user_path, f"{nombre_usuario}_{contador}.jpg"
            )
            cv2.imwrite(ruta_imagen, gris[y : y + h, x : x + w])
            print(f"[EXITO] Foto {contador} guardada en: {ruta_imagen}")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def entrenar_reconocedor():
    rostros = []
    etiquetas = []
    nombres = {}

    if not os.path.isdir(DATASET_DIR):
        return None, nombres

    for etiqueta, nombre_usuario in enumerate(sorted(os.listdir(DATASET_DIR))):
        user_path = os.path.join(DATASET_DIR, nombre_usuario)
        if not os.path.isdir(user_path):
            continue
        nombres[etiqueta] = nombre_usuario
        for nombre_archivo in sorted(os.listdir(user_path)):
            imagen = cv2.imread(os.path.join(user_path, nombre_archivo), cv2.IMREAD_GRAYSCALE)
            if imagen is not None:
                rostros.append(imagen)
                etiquetas.append(etiqueta)

    if not rostros:
        return None, nombres

    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        print("[ERROR] Falta opencv-contrib-python. Instálalo con:")
        print("        /usr/local/bin/python3 -m pip install opencv-contrib-python")
        return None, nombres

    reconocedor = cv2.face.LBPHFaceRecognizer_create()
    reconocedor.train(rostros, np.array(etiquetas, dtype=np.int32))
    return reconocedor, nombres


def reconocer_en_vivo():
    reconocedor, nombres = entrenar_reconocedor()
    if reconocedor is None:
        print("[ERROR] No hay fotos disponibles para entrenar el reconocedor.")
        return

    cap = abrir_camara()
    if not cap.isOpened():
        print("[ERROR] No se pudo acceder a la cámara web.")
        return

    print("\n[RECONOCIMIENTO] Pulsa 'q' para salir.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] No se pudo leer el fotograma de la cámara.")
            break

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rostros = face_cascade.detectMultiScale(
            gris, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30)
        )
        for x, y, w, h in rostros:
            etiqueta, confianza = reconocedor.predict(gris[y : y + h, x : x + w])
            nombre = nombres[etiqueta] if confianza < 80 else "Desconocido"
            texto = f"{nombre} ({confianza:.0f})"
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame, texto, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )

        cv2.imshow("Reconocimiento Facial - Domotica", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


modo = input(
    "\n1) Registrar fotos\n2) Reconocer en vivo\nSelecciona una opción: "
).strip()
if modo == "1":
    nombre_usuario = input("Nombre de la identidad: ").strip()
    if nombre_usuario:
        capturar_fotos(nombre_usuario)
elif modo == "2":
    reconocer_en_vivo()
else:
    print("[ERROR] Opción no válida. Usa 1 o 2.")