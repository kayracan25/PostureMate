import cv2
import mediapipe as mp
import numpy as np

# MediaPipe Pose modülünü başlatmak
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Takip edeceğimiz kafa ve omuz eklem indeksleri
HEDEF_NOKTALAR = {
    0: "Burun",
    7: "Sol Kulak",
    8: "Sag Kulak",
    11: "Sol Omuz",
    12: "Sag Omuz"
}

print("Kütüphaneler başarıyla yüklendi.")

# Kamerayı başlat (0 varsayılan laptop kamerası)
cap = cv2.VideoCapture(0)

# Performans için kamera çözünürlüğünü sabitledik
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

with mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as pose:
    
    print("Kamera açılıyor... Çıkmak için 'q' tuşuna basın.")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Kameradan görüntü alınamadı!")
            break

        # Ayna efekti (Herkesin alışık olduğu)
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # OpenCV BGR formatında okur, MediaPipe RGB bekler
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = pose.process(rgb_frame) # Asıl yapay zeka analizinin yapıldığı satır;eklem noktalarını bulur.
        rgb_frame.flags.writeable = True

        # Eğer vücut ve eklem noktaları tespit edildiyse
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            
            # Sadece belirlediğimiz kafa ve omuz noktalarını çizdik
            for idx, label in HEDEF_NOKTALAR.items():
                lm = landmarks[idx]
                
                # Nokta görünürlüğü yeterliyse çizdiricez
                if lm.visibility > 0.5:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 6, (0, 255, 0), -1)
                    cv2.putText(frame, label, (cx + 8, cy - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            
            # İki omuz arasını birleştiren çizgi (referans eksenimiz)
            l_sh = landmarks[11]
            r_sh = landmarks[12]
            if l_sh.visibility > 0.5 and r_sh.visibility > 0.5:
                cv2.line(
                    frame,
                    (int(l_sh.x * w), int(l_sh.y * h)),
                    (int(r_sh.x * w), int(r_sh.y * h)),
                    (255, 200, 0), 2
                )

        cv2.putText(frame, "Cikmak icin 'q' tusuna basin", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        cv2.imshow("Durus Tespit - 1. Gun Testi", frame)

        # 'q' tuşuna basıldığında döngüden çık
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("Kamera kapatıldı.")

import csv
import os

CSV_DOSYASI = "durus_verisi.csv"
# Eğer CSV dosyası yoksa başlık satırını oluşturucaz
if not os.path.exists(CSV_DOSYASI):
    with open(CSV_DOSYASI, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "etiket",
            "burun_y_fark",      # Burnun omuz merkezine göre dikey yüksekliği
            "kulak_y_fark",      # Kulak ortalamasının omuz merkezine göre dikey yüksekliği
            "burun_x_fark",      # Burnun omuz merkezine göre yatay kayması
            "kulak_z_fark",      # Kulakların omuza göre öne eğilme (derinlik) farkı
            "omuz_y_fark"        # İki omuz arasındaki eğim farkı
        ])

def ozellik_cikar(landmarks):
    burun = landmarks[0]
    sol_kulak = landmarks[7]
    sag_kulak = landmarks[8]
    sol_omuz = landmarks[11]
    sag_omuz = landmarks[12]

    # İki omuzun orta noktası (referans merkezimiz)
    omuz_merkez_x = (sol_omuz.x + sag_omuz.x) / 2
    omuz_merkez_y = (sol_omuz.y + sag_omuz.y) / 2
    omuz_merkez_z = (sol_omuz.z + sag_omuz.z) / 2

    # Normalizasyon ölçeği: İki omuz arası mesafe
    omuz_genisligi = np.sqrt(
        (sol_omuz.x - sag_omuz.x) ** 2 + (sol_omuz.y - sag_omuz.y) ** 2
    )
    if omuz_genisligi < 1e-5:
        return None

    kulak_ort_y = (sol_kulak.y + sag_kulak.y) / 2
    kulak_ort_z = (sol_kulak.z + sag_kulak.z) / 2

    return [                                                        
        round((omuz_merkez_y - burun.y) / omuz_genisligi, 4), #round(..., 4)4 basamak yuvarlar csv dosyasını temiz tutar.
        round((omuz_merkez_y - kulak_ort_y) / omuz_genisligi, 4),
        round((burun.x - omuz_merkez_x) / omuz_genisligi, 4),
        round((omuz_merkez_z - kulak_ort_z) / omuz_genisligi, 4),
        round(abs(sol_omuz.y - sag_omuz.y) / omuz_genisligi, 4),
    ]

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

pencere_adi = "Veri Toplama - d: Dik | k: Kambur | q: Cikis"
cv2.namedWindow(pencere_adi)
cv2.setWindowProperty(pencere_adi, cv2.WND_PROP_TOPMOST, 1)

dik_sayac = 0
kambur_sayac = 0

with mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as pose:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = pose.process(rgb_frame)
        rgb_frame.flags.writeable = True

        ozellikler = None
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            ozellikler = ozellik_cikar(landmarks)

            for idx in HEDEF_NOKTALAR:
                lm = landmarks[idx]
                if lm.visibility > 0.5:
                    cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 6, (0, 255, 0), -1)

       
        # Bilgilendirme yazıları(kullanıcıyı yönlendirmemiz için gerekli)
        cv2.putText(frame, f"Dik (d): {dik_sayac} | Kambur (k): {kambur_sayac}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, "Basili tutarak kayit al | Cikmak icin 'q'", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        cv2.imshow(pencere_adi, frame)
        tus = cv2.waitKey(10) & 0xFF

        if tus == ord("d") and ozellikler:
            with open(CSV_DOSYASI, mode="a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([0] + ozellikler)
            dik_sayac += 1
        elif tus == ord("k") and ozellikler:
            with open(CSV_DOSYASI, mode="a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([1] + ozellikler)
            kambur_sayac += 1
        elif tus == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
print(f"Kaydedilen -> Dik: {dik_sayac}, Kambur: {kambur_sayac}")

import pandas as pd

# CSV dosyasını okur
df = pd.read_csv("durus_verisi.csv")

print("  1. GENEL BİLGİ  ")
print(f"Toplam satır sayısı: {len(df)}")
print(f"Eksik (NaN) değer sayısı: {df.isnull().sum().sum()}")

print("\n  2. SINIF DAĞILIMI (0: Dik, 1: Kambur)"  )
print(df["etiket"].value_counts().sort_index())

print("\n  3. SINIFLARA GÖRE ORTALAMA DEĞERLER"  )
print(df.groupby("etiket").mean().round(4))

print("\n  4. İLK 5 SATIR"  )
display(df.head())
