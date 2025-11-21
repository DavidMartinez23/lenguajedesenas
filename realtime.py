import json
import cv2
import numpy as np
import mediapipe as mp

from tensorflow.keras.models import load_model

MODEL_PATH = "modelo_senas.h5"
LABELMAP_PATH = "label_map.json"

# ---------- MEDIAPIPE ----------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def extract_keypoints(image):
    """
    Igual que en train.py: extrae 21 puntos de la mano (x, y, z).
    """
    with mp_hands.Hands(static_image_mode=True, max_num_hands=1) as hands:
        results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            keypoints = []
            for lm in hand.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])
            return np.array(keypoints, dtype=np.float32)
        else:
            return np.zeros(63, dtype=np.float32)


def load_label_list(labelmap_path):
    """
    Carga label_map.json y lo convierte en una lista donde
    index -> nombre de la seña
    """
    with open(labelmap_path, "r") as f:
        label_map = json.load(f)

    labels = [None] * len(label_map)
    for name, idx in label_map.items():
        labels[idx] = name

    return labels


def main():
    print("Cargando modelo...")
    model = load_model(MODEL_PATH)

    print("Cargando labels...")
    label_list = load_label_list(LABELMAP_PATH)
    print("Labels:", label_list)

    sequence = []
    sequence_length = 30
    threshold = 0.8  # confianza mínima

    cap = cv2.VideoCapture(0)  # Cámara por defecto

    if not cap.isOpened():
        print("No se pudo abrir la cámara.")
        return

    print("Presiona 'q' para salir.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Volteamos la imagen horizontal para efecto espejo
        frame = cv2.flip(frame, 1)

        keypoints = extract_keypoints(frame)
        sequence.append(keypoints)
        sequence = sequence[-sequence_length:]

        if len(sequence) == sequence_length:
            input_data = np.expand_dims(sequence, axis=0)  # (1, 30, 63)
            preds = model.predict(input_data, verbose=0)[0]  # (num_clases,)

            idx = np.argmax(preds)
            confidence = preds[idx]

            if confidence > threshold:
                label = label_list[idx]
                text = f"{label} ({confidence:.2f})"

                cv2.putText(frame, text, (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow("Reconocimiento de señas", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
