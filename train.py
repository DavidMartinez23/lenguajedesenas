import os
import json
import cv2
import numpy as np
import mediapipe as mp

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# ---------- CONFIGURACIÓN ----------
DATASET_PATH = "dataset_senas"
MODEL_PATH = "modelo_senas.h5"
LABELMAP_PATH = "label_map.json"

# ---------- MEDIAPIPE ----------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def extract_keypoints(image):
    """
    Extrae 21 puntos de la mano (x, y, z) con MediaPipe.
    Si no detecta mano, devuelve un vector de ceros.
    """
    with mp_hands.Hands(static_image_mode=True, max_num_hands=1) as hands:
        results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            keypoints = []
            for lm in hand.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])
            return keypoints
        else:
            return np.zeros(63, dtype=np.float32)


def load_dataset(dataset_path, sequence_length=30):
    """
    Lee los videos de dataset_path. Si hay subcarpetas, cada una se
    considera una clase. Si los videos están directamente en la carpeta
    raíz, toma el nombre del archivo (sin extensión) como etiqueta.
    Extrae los keypoints y construye X, y y el label_map.
    """
    sequences = []
    labels = []
    label_map = {}

    video_exts = (".mp4", ".avi", ".mov", ".mkv")

    label_names = [
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ]
    label_names = sorted(label_names)

    if label_names:
        print("Clases encontradas (subcarpetas):", label_names)

        for label_idx, label_name in enumerate(label_names):
            label_map[label_name] = label_idx
            class_dir = os.path.join(dataset_path, label_name)

            for file_name in os.listdir(class_dir):
                if not file_name.lower().endswith(video_exts):
                    continue

                video_path = os.path.join(class_dir, file_name)
                print(f"Procesando: {video_path}")

                cap = cv2.VideoCapture(video_path)
                video_sequence = []

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    keypoints = extract_keypoints(frame)
                    video_sequence.append(keypoints)

                cap.release()

                if len(video_sequence) >= sequence_length:
                    video_sequence = video_sequence[:sequence_length]
                else:
                    faltan = sequence_length - len(video_sequence)
                    video_sequence += [np.zeros(63, dtype=np.float32)] * faltan

                sequences.append(video_sequence)
                labels.append(label_idx)
    else:
        video_files = sorted([
            f for f in os.listdir(dataset_path)
            if os.path.isfile(os.path.join(dataset_path, f))
            and f.lower().endswith(video_exts)
        ])

        if not video_files:
            print("No se encontraron videos en el dataset.")
            return np.array([]), np.array([]), {}

        print("Videos detectados (etiquetas desde nombre de archivo):",
              video_files)

        for file_name in video_files:
            label_name = os.path.splitext(file_name)[0]
            if label_name not in label_map:
                label_map[label_name] = len(label_map)

            label_idx = label_map[label_name]
            video_path = os.path.join(dataset_path, file_name)
            print(f"Procesando: {video_path} -> etiqueta '{label_name}'")

            cap = cv2.VideoCapture(video_path)
            video_sequence = []

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                keypoints = extract_keypoints(frame)
                video_sequence.append(keypoints)

            cap.release()

            if len(video_sequence) >= sequence_length:
                video_sequence = video_sequence[:sequence_length]
            else:
                faltan = sequence_length - len(video_sequence)
                video_sequence += [np.zeros(63, dtype=np.float32)] * faltan

            sequences.append(video_sequence)
            labels.append(label_idx)

    X = np.array(sequences, dtype=np.float32)
    y = to_categorical(labels).astype(int)

    return X, y, label_map


def build_model(num_classes, sequence_length=30, keypoints_dim=63):
    model = Sequential()
    model.add(LSTM(64, return_sequences=True,
                   activation='relu',
                   input_shape=(sequence_length, keypoints_dim)))
    model.add(LSTM(64, return_sequences=False, activation='relu'))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(num_classes, activation='softmax'))

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model


def main():
    print("Cargando dataset...")
    X, y, label_map = load_dataset(DATASET_PATH, sequence_length=30)

    print("Forma de X:", X.shape)
    print("Forma de y:", y.shape)
    print("Label map:", label_map)

    num_classes = len(label_map)
    if num_classes == 0:
        print("No se encontraron clases en el dataset. Revisa la carpeta.")
        return

    print("Construyendo modelo...")
    model = build_model(num_classes=num_classes,
                        sequence_length=30,
                        keypoints_dim=63)

    print("Entrenando modelo...")
    history = model.fit(X, y, epochs=50)

    print(f"Guardando modelo en {MODEL_PATH} ...")
    model.save(MODEL_PATH)

    print(f"Guardando label_map en {LABELMAP_PATH} ...")
    with open(LABELMAP_PATH, "w") as f:
        json.dump(label_map, f, indent=4)

    print("Entrenamiento completado.")


if __name__ == "__main__":
    main()
