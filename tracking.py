import cv2
import mediapipe as mp
import numpy as np

# Inisialisasi mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# membuka kamera
cap = cv2.VideoCapture(0)

# canvas untuk menggambar
canvas = None

# posisi sebelumnya
prev_x, prev_y = 0, 0

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            h, w, c = frame.shape

            # landmark 8 = ujung jari telunjuk
            x = int(hand.landmark[8].x * w)
            y = int(hand.landmark[8].y * h)

            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = x, y

            cv2.line(canvas, (prev_x, prev_y), (x, y), (255, 0, 0), 5)

            prev_x, prev_y = x, y

    frame = cv2.add(frame, canvas)

    cv2.imshow("Air Drawing", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()