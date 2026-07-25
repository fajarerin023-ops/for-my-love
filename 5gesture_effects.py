"""
==================================================================
 DETEKSI GESTUR TANGAN + EFEK VISUAL (OpenCV + MediaPipe Hands)
==================================================================
Program ini menggunakan MediaPipe Hands untuk mendeteksi 21 titik
landmark tangan (indeks 0-20) secara real-time dari webcam, lalu
mengklasifikasikan 5 gestur berbeda dan menampilkan efek visual:

  1) Telapak tangan terbuka (5 jari)   -> Bunga-bunga sedang TUMBUH
  2) Jari mencubit (jempol+telunjuk)   -> Hati 3D (efek shading)
  3) Isyarat "I Love You" (ASL)        -> Tulisan "I LOVE YOU"
  4) Kepalan tangan (fist)             -> Hujan butiran hati kecil (3D)
  5) Tanda "peace" / victory (2 jari)  -> Bunga-bunga BERMEKARAN

Kontrol keyboard:
  q -> keluar program
  r -> reset semua efek/partikel
  h -> tampilkan/sembunyikan landmark tangan

Instalasi kebutuhan:
  pip install opencv-python mediapipe numpy
==================================================================
"""

import cv2
import mediapipe as mp
import numpy as np
import math
import random
import time
from collections import deque

# ------------------------------------------------------------------
# INISIALISASI MEDIAPIPE HANDS
# ------------------------------------------------------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

# ------------------------------------------------------------------
# KONSTANTA WARNA & PENGATURAN
# ------------------------------------------------------------------
FLOWER_COLORS = [
    (203, 92, 255),   # pink keunguan (BGR)
    (60, 76, 231),    # merah
    (66, 191, 245),   # oranye/kuning
    (245, 176, 66),   # biru muda
    (180, 105, 255),  # pink terang
    (255, 191, 0),    # cyan
]

HEART_COLOR_MAIN = (60, 20, 220)   # merah tua (BGR)
HEART_COLOR_LIGHT = (100, 90, 255)  # merah terang untuk highlight

GESTURE_LABELS = {
    "GROW_FLOWER": "1) BUNGA TUMBUH",
    "HEART3D": "2) HATI 3D",
    "ILOVEYOU": "3) I LOVE YOU",
    "HEART_RAIN": "4) HUJAN HATI",
    "BLOOM_FLOWER": "5) BUNGA BERMEKARAN",
    "NONE": "-",
}

FRAME_W, FRAME_H = 960, 720

# ------------------------------------------------------------------
# FUNGSI BANTUAN: DETEKSI STATUS JARI & KLASIFIKASI GESTUR
# ------------------------------------------------------------------
def get_finger_states(landmarks, handedness_label):
    """
    Mengembalikan status 5 jari [jempol, telunjuk, tengah, manis, kelingking]
    1 = terbuka/terangkat, 0 = tertutup/terlipat
    Memakai 21 titik landmark standar MediaPipe Hands (0-20).
    """
    lm = landmarks.landmark
    fingers = []

    # Jempol: dibedakan berdasarkan posisi x relatif (tangan kanan/kiri)
    if handedness_label == "Right":
        fingers.append(1 if lm[4].x < lm[3].x else 0)
    else:
        fingers.append(1 if lm[4].x > lm[3].x else 0)

    # 4 jari lain: ujung (tip) lebih tinggi (y lebih kecil) dari sendi (pip) -> terbuka
    tip_ids = [8, 12, 16, 20]
    pip_ids = [6, 10, 14, 18]
    for tip, pip in zip(tip_ids, pip_ids):
        fingers.append(1 if lm[tip].y < lm[pip].y else 0)

    return fingers  # [thumb, index, middle, ring, pinky]


def landmark_distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def classify_gesture(landmarks, handedness_label):
    """Klasifikasikan salah satu dari 5 gestur berdasarkan status jari."""
    lm = landmarks.landmark
    thumb, index, middle, ring, pinky = get_finger_states(landmarks, handedness_label)
    pinch_dist = landmark_distance(lm[4], lm[8])

    # Gestur 2: mencubit (jempol & telunjuk berdekatan), jari lain terlipat -> HATI 3D
    if pinch_dist < 0.06 and middle == 0 and ring == 0 and pinky == 0:
        return "HEART3D"

    # Gestur 3: isyarat "I Love You" ASL -> jempol, telunjuk, kelingking terbuka
    if thumb == 1 and index == 1 and pinky == 1 and middle == 0 and ring == 0:
        return "ILOVEYOU"

    # Gestur 1: telapak tangan terbuka penuh -> BUNGA TUMBUH
    if thumb == 1 and index == 1 and middle == 1 and ring == 1 and pinky == 1:
        return "GROW_FLOWER"

    # Gestur 5: tanda peace/victory (hanya telunjuk & tengah) -> BUNGA BERMEKARAN
    if index == 1 and middle == 1 and thumb == 0 and ring == 0 and pinky == 0:
        return "BLOOM_FLOWER"

    # Gestur 4: kepalan tangan penuh -> HUJAN HATI
    if thumb == 0 and index == 0 and middle == 0 and ring == 0 and pinky == 0:
        return "HEART_RAIN"

    return "NONE"


class GestureSmoother:
    """Menstabilkan hasil deteksi gestur agar tidak 'flicker' antar frame."""
    def __init__(self, size=6):
        self.buffer = deque(maxlen=size)

    def update(self, gesture):
        self.buffer.append(gesture)
        if not self.buffer:
            return "NONE"
        # ambil gestur paling sering muncul di buffer
        counts = {}
        for g in self.buffer:
            counts[g] = counts.get(g, 0) + 1
        return max(counts, key=counts.get)


# ------------------------------------------------------------------
# FUNGSI GAMBAR HATI DENGAN EFEK 3D (SHADING BERTINGKAT)
# ------------------------------------------------------------------
def heart_points(cx, cy, scale, rotation=0.0):
    """Hasilkan titik-titik poligon hati berdasarkan persamaan parametrik."""
    pts = []
    for i in range(0, 360, 6):
        t = math.radians(i)
        x = 16 * (math.sin(t) ** 3)
        y = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
        # rotasi opsional
        xr = x * math.cos(rotation) - y * math.sin(rotation)
        yr = x * math.sin(rotation) + y * math.cos(rotation)
        pts.append((int(cx + xr * scale), int(cy + yr * scale)))
    return np.array(pts, dtype=np.int32)


def draw_heart_3d(img, center, scale, rotation=0.0, alpha=1.0):
    """
    Menggambar hati dengan ilusi 3D:
    - bayangan di belakang (offset & lebih gelap)
    - gradasi warna dari gelap ke terang (beberapa lapis poligon mengecil)
    - highlight putih kecil untuk kesan mengkilap (specular)
    """
    cx, cy = center
    overlay = img.copy()

    # 1. bayangan (shadow) sedikit offset ke kanan-bawah
    shadow_pts = heart_points(cx + int(scale * 2), cy + int(scale * 2), scale, rotation)
    cv2.fillPoly(overlay, [shadow_pts], (25, 25, 25))

    # 2. lapisan gradasi warna dari gelap (luar) ke terang (dalam) -> kesan volume
    layers = 8
    for i in range(layers, 0, -1):
        ratio = i / layers
        s = scale * ratio
        col = tuple(
            int(HEART_COLOR_MAIN[c] + (HEART_COLOR_LIGHT[c] - HEART_COLOR_MAIN[c]) * (1 - ratio))
            for c in range(3)
        )
        pts = heart_points(cx, cy, s, rotation)
        cv2.fillPoly(overlay, [pts], col)

    # 3. outline tipis agar bentuk tegas
    outline_pts = heart_points(cx, cy, scale, rotation)
    cv2.polylines(overlay, [outline_pts], True, (30, 10, 90), 2, cv2.LINE_AA)

    # 4. highlight mengkilap (elips putih transparan di kiri atas hati)
    hl_center = (int(cx - scale * 4), int(cy - scale * 4))
    hl_axes = (max(2, int(scale * 2.2)), max(1, int(scale * 1.1)))
    cv2.ellipse(overlay, hl_center, hl_axes, -35, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)

    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)


# ------------------------------------------------------------------
# FUNGSI GAMBAR BUNGA
# ------------------------------------------------------------------
def draw_flower(img, center, radius, color, rotation=0.0, alpha=1.0):
    """Menggambar bunga sederhana: beberapa kelopak elips + pusat kuning."""
    if radius <= 1:
        return
    overlay = img.copy()
    cx, cy = center
    petal_count = 6
    for i in range(petal_count):
        angle = rotation + i * (360 / petal_count)
        rad = math.radians(angle)
        px = int(cx + math.cos(rad) * radius * 0.55)
        py = int(cy + math.sin(rad) * radius * 0.55)
        axes = (max(2, int(radius * 0.55)), max(1, int(radius * 0.28)))
        cv2.ellipse(overlay, (px, py), axes, math.degrees(rad), 0, 360, color, -1, cv2.LINE_AA)
    # pusat bunga
    cv2.circle(overlay, (cx, cy), max(2, int(radius * 0.3)), (0, 210, 255), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)


# ------------------------------------------------------------------
# SISTEM PARTIKEL: BUNGA TUMBUH (Gestur 1)
# ------------------------------------------------------------------
class GrowingFlower:
    def __init__(self, x, ground_y):
        self.x = x
        self.ground_y = ground_y
        self.stem_h = 0
        self.max_stem = random.randint(90, 170)
        self.color = random.choice(FLOWER_COLORS)
        self.bloom = 0.0
        self.sway_seed = random.uniform(0, 2 * math.pi)
        self.alive = True
        self.life = 0

    def update(self):
        self.life += 1
        if self.stem_h < self.max_stem:
            self.stem_h += 3
        else:
            if self.bloom < 1.0:
                self.bloom += 0.04
        if self.life > 260:  # menghilang perlahan setelah cukup lama
            self.alive = False

    def draw(self, img):
        sway = int(10 * math.sin(time.time() * 1.6 + self.sway_seed))
        top_x = self.x + sway
        top_y = int(self.ground_y - self.stem_h)
        cv2.line(img, (self.x, self.ground_y), (top_x, top_y), (40, 150, 40), 5, cv2.LINE_AA)
        cv2.line(img, (self.x, self.ground_y), (top_x, top_y), (60, 190, 60), 2, cv2.LINE_AA)
        if self.bloom > 0:
            draw_flower(img, (top_x, top_y), int(34 * self.bloom), self.color)


class GrowFlowerSystem:
    def __init__(self):
        self.flowers = []
        self.spawn_cooldown = 0

    def update(self, active, hand_x, ground_y):
        if active:
            self.spawn_cooldown -= 1
            if self.spawn_cooldown <= 0 and len(self.flowers) < 40:
                offset = random.randint(-140, 140)
                self.flowers.append(GrowingFlower(hand_x + offset, ground_y))
                self.spawn_cooldown = 6
        for f in self.flowers:
            f.update()
        self.flowers = [f for f in self.flowers if f.alive]

    def draw(self, img):
        for f in self.flowers:
            f.draw(img)

    def reset(self):
        self.flowers = []


# ------------------------------------------------------------------
# SISTEM PARTIKEL: BUNGA BERMEKARAN (Gestur 5)
# ------------------------------------------------------------------
class BloomingFlower:
    def __init__(self, x, y):
        self.x, self.y = x, y
        self.scale = 0.0
        self.max_radius = random.randint(26, 46)
        self.color = random.choice(FLOWER_COLORS)
        self.rot = random.uniform(0, 360)
        self.rot_speed = random.uniform(-3, 3)
        self.life = 0
        self.alive = True

    def update(self):
        self.life += 1
        if self.scale < 1.0:
            self.scale += 0.08
        self.rot += self.rot_speed
        if self.life > 70:
            self.alive = False

    def draw(self, img):
        alpha = 1.0
        if self.life > 45:
            alpha = max(0.0, 1 - (self.life - 45) / 25)
        draw_flower(img, (self.x, self.y), int(self.max_radius * self.scale), self.color, self.rot, alpha)


class BloomFlowerSystem:
    def __init__(self):
        self.flowers = []
        self.spawn_cooldown = 0

    def update(self, active, cx, cy):
        if active:
            self.spawn_cooldown -= 1
            if self.spawn_cooldown <= 0:
                for _ in range(2):
                    ox = random.randint(-90, 90)
                    oy = random.randint(-90, 90)
                    self.flowers.append(BloomingFlower(cx + ox, cy + oy))
                self.spawn_cooldown = 4
        for f in self.flowers:
            f.update()
        self.flowers = [f for f in self.flowers if f.alive]

    def draw(self, img):
        for f in self.flowers:
            f.draw(img)

    def reset(self):
        self.flowers = []


# ------------------------------------------------------------------
# SISTEM PARTIKEL: HUJAN BUTIRAN HATI 3D KECIL (Gestur 4)
# ------------------------------------------------------------------
class FallingHeart:
    def __init__(self, w):
        self.x = random.randint(20, w - 20)
        self.y = -20
        self.speed = random.uniform(3, 7)
        self.scale = random.uniform(0.35, 0.9)
        self.rotation = random.uniform(-0.3, 0.3)
        self.sway_seed = random.uniform(0, 2 * math.pi)
        self.alive = True

    def update(self, h):
        self.y += self.speed
        self.x += int(2 * math.sin(time.time() * 3 + self.sway_seed))
        if self.y > h + 20:
            self.alive = False

    def draw(self, img):
        draw_heart_3d(img, (self.x, self.y), self.scale, self.rotation, alpha=0.95)


class HeartRainSystem:
    def __init__(self):
        self.hearts = []
        self.spawn_cooldown = 0

    def update(self, active, w, h):
        if active:
            self.spawn_cooldown -= 1
            if self.spawn_cooldown <= 0:
                for _ in range(3):
                    self.hearts.append(FallingHeart(w))
                self.spawn_cooldown = 2
        for hrt in self.hearts:
            hrt.update(h)
        self.hearts = [hrt for hrt in self.hearts if hrt.alive]

    def draw(self, img):
        for hrt in self.hearts:
            hrt.draw(img)

    def reset(self):
        self.hearts = []


# ------------------------------------------------------------------
# EFEK: HATI 3D BESAR MENGIKUTI TANGAN (Gestur 2)
# ------------------------------------------------------------------
class Heart3DEffect:
    def __init__(self):
        self.pulse_t = 0.0

    def update(self):
        self.pulse_t += 0.08

    def draw(self, img, center):
        pulse = 1.0 + 0.06 * math.sin(self.pulse_t)
        scale = 6.0 * pulse
        draw_heart_3d(img, center, scale, rotation=0.0, alpha=1.0)


# ------------------------------------------------------------------
# EFEK: TULISAN "I LOVE YOU" (Gestur 3)
# ------------------------------------------------------------------
class ILoveYouEffect:
    def __init__(self):
        self.t = 0.0

    def update(self):
        self.t += 0.06

    def draw(self, img, w, h):
        text = "I LOVE YOU"
        font = cv2.FONT_HERSHEY_DUPLEX
        scale = 1.8 + 0.08 * math.sin(self.t * 2)
        thickness = 4
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        x = (w - tw) // 2
        y = (h + th) // 2

        overlay = img.copy()
        # efek glow: gambar berulang dengan warna lebih tebal & transparan
        for off in range(10, 0, -2):
            cv2.putText(overlay, text, (x, y), font, scale, (180, 105, 255), thickness + off, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.15, img, 0.85, 0, dst=img)

        # bayangan teks
        cv2.putText(img, text, (x + 3, y + 3), font, scale, (30, 20, 40), thickness, cv2.LINE_AA)
        # teks utama
        cv2.putText(img, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), font, scale, (180, 60, 255), max(1, thickness - 2), cv2.LINE_AA)

        # hiasan kecil hati di kiri & kanan teks
        pulse = 4.0 + 1.0 * math.sin(self.t * 3)
        draw_heart_3d(img, (x - 40, y - 15), pulse, 0.0, alpha=1.0)
        draw_heart_3d(img, (x + tw + 40, y - 15), pulse, 0.0, alpha=1.0)


# ------------------------------------------------------------------
# PROGRAM UTAMA
# ------------------------------------------------------------------
def draw_hud(img, gesture_stable, fps, show_landmarks):
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 70), (30, 30, 30), -1)
    label = GESTURE_LABELS.get(gesture_stable, "-")
    cv2.putText(img, f"Gestur Terdeteksi: {label}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"FPS: {fps:.1f}   [q] keluar  [r] reset  [h] landmark:{'ON' if show_landmarks else 'OFF'}",
                (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    legend = [
        "1) Telapak terbuka -> Bunga Tumbuh",
        "2) Cubit jempol+telunjuk -> Hati 3D",
        "3) Jempol+telunjuk+kelingking -> I LOVE YOU",
        "4) Kepalan tangan -> Hujan Hati",
        "5) Peace/victory -> Bunga Bermekaran",
    ]
    for i, txt in enumerate(legend):
        cv2.putText(img, txt, (w - 400, 90 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    if not cap.isOpened():
        print("ERROR: Tidak dapat mengakses webcam.")
        return

    smoother = GestureSmoother(size=6)

    grow_system = GrowFlowerSystem()
    bloom_system = BloomFlowerSystem()
    rain_system = HeartRainSystem()
    heart3d_effect = Heart3DEffect()
    iloveyou_effect = ILoveYouEffect()

    show_landmarks = True
    prev_time = time.time()

    print("Program berjalan. Tekan 'q' pada jendela video untuk keluar.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Gagal membaca frame dari webcam.")
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands_detector.process(rgb)

        gesture_raw = "NONE"
        hand_cx, hand_cy = w // 2, h // 2

        if results.multi_hand_landmarks and results.multi_handedness:
            hand_landmarks = results.multi_hand_landmarks[0]
            handedness_label = results.multi_handedness[0].classification[0].label

            gesture_raw = classify_gesture(hand_landmarks, handedness_label)

            xs = [lm.x * w for lm in hand_landmarks.landmark]
            ys = [lm.y * h for lm in hand_landmarks.landmark]
            hand_cx, hand_cy = int(sum(xs) / len(xs)), int(sum(ys) / len(ys))

            if show_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

        gesture_stable = smoother.update(gesture_raw)

        # --- update & gambar tiap sistem efek sesuai gestur aktif ---
        grow_system.update(gesture_stable == "GROW_FLOWER", hand_cx, h - 40)
        grow_system.draw(frame)

        bloom_system.update(gesture_stable == "BLOOM_FLOWER", hand_cx, hand_cy)
        bloom_system.draw(frame)

        rain_system.update(gesture_stable == "HEART_RAIN", w, h)
        rain_system.draw(frame)

        if gesture_stable == "HEART3D":
            heart3d_effect.update()
            heart3d_effect.draw(frame, (hand_cx, hand_cy))

        if gesture_stable == "ILOVEYOU":
            iloveyou_effect.update()
            iloveyou_effect.draw(frame, w, h)

        # --- FPS ---
        now = time.time()
        fps = 1.0 / max(1e-6, (now - prev_time))
        prev_time = now

        draw_hud(frame, gesture_stable, fps, show_landmarks)

        cv2.imshow("Deteksi Gestur Tangan - Efek Visual", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            grow_system.reset()
            bloom_system.reset()
            rain_system.reset()
        elif key == ord('h'):
            show_landmarks = not show_landmarks

    cap.release()
    cv2.destroyAllWindows()
    hands_detector.close()


if __name__ == "__main__":
    main()
