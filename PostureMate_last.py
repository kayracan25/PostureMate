import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import time
import winsound  # Windows dahili sesli uyarı modülü

# Eğitilen modeli belleğe yükle (1 ve 2. dosyalara dokunmadan mevcut modeli kullanır)
model = joblib.load("durus_modeli.pkl")

mp_pose = mp.solutions.pose
HEDEF_NOKTALAR = [0, 7, 8, 11, 12]  # Burun, kulaklar, omuzlar
OZELLIK_SUTUNLARI = [
    "burun_y_fark",
    "kulak_y_fark",
    "burun_x_fark",
    "kulak_z_fark",
    "omuz_y_fark"
]

def ozellik_cikar(landmarks):
    burun = landmarks[0]
    sol_kulak = landmarks[7]
    sag_kulak = landmarks[8]
    sol_omuz = landmarks[11]
    sag_omuz = landmarks[12]

    omuz_merkez_x = (sol_omuz.x + sag_omuz.x) / 2
    omuz_merkez_y = (sol_omuz.y + sag_omuz.y) / 2
    omuz_merkez_z = (sol_omuz.z + sag_omuz.z) / 2

    omuz_genisligi = np.sqrt(
        (sol_omuz.x - sag_omuz.x) ** 2 + (sol_omuz.y - sag_omuz.y) ** 2
    )
    if omuz_genisligi < 1e-5:
        return None

    kulak_ort_y = (sol_kulak.y + sag_kulak.y) / 2
    kulak_ort_z = (sol_kulak.z + sag_kulak.z) / 2

    return [
        round((omuz_merkez_y - burun.y) / omuz_genisligi, 4),
        round((omuz_merkez_y - kulak_ort_y) / omuz_genisligi, 4),
        round((burun.x - omuz_merkez_x) / omuz_genisligi, 4),
        round((omuz_merkez_z - kulak_ort_z) / omuz_genisligi, 4),
        round(abs(sol_omuz.y - sag_omuz.y) / omuz_genisligi, 4),
    ]

def modern_arayuz_ciz(frame, durum, guven, kambur_suresi, toplam_dik_sn, toplam_kambur_sn, uyari_aktif, uyari_esigi_sn):
    h, w, _ = frame.shape           
    overlay = frame.copy()     # Yarı saydam antrasit paneller ekler.

    # Renk paleti (BGR)
    yesil = (113, 204, 46)     # Zümrüt yeşili
    kirmizi = (60, 76, 231)    # Mercan kırmızısı
    gri = (180, 180, 185)
    koyu_panel = (28, 28, 34)  # Antrasit
    beyaz = (245, 245, 245)

    if durum == "KAMBUR":
        ana_renk = kirmizi
    elif durum == "DIK":
        ana_renk = yesil
    else:
        ana_renk = gri

    # Yarı saydam paneller (üst sol durum kartı + alt bilgi şeridi)
    cv2.rectangle(overlay, (14, 14), (225, 80), koyu_panel, -1)  # Dikdörtgen gri panller çizer. İlki sol üst köşe ikinci sağ alt köşe
    cv2.rectangle(overlay, (0, h - 46), (w, h), koyu_panel, -1)  # -1 kenarlık kalınlığıdır.
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    # Sol kenar vurgu çizgisi ve durum metinleri
    cv2.rectangle(frame, (14, 14), (20, 80), ana_renk, -1)
    cv2.putText(frame, durum, (32, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ana_renk, 2, cv2.LINE_AA)

    alt_metin = f"Guven: %{guven:.0f}" if durum != "KISI YOK" else "Kameraya gorunun"
    cv2.putText(frame, alt_metin, (32, 69), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (205, 205, 210), 1, cv2.LINE_AA)

    # Sağ üst: Kambur duruş ilerleme çubuğu (0 -> 5 sn)
    if durum == "KAMBUR":
        bar_w = 175
        bar_x = w - bar_w - 16
        oran = min(kambur_suresi / uyari_esigi_sn, 1.0)
        cv2.rectangle(frame, (bar_x, 22), (bar_x + bar_w, 38), (60, 60, 68), -1)
        cv2.rectangle(frame, (bar_x, 22), (bar_x + int(bar_w * oran), 38), kirmizi, -1)
        cv2.putText(frame, f"Uyari: {kambur_suresi:.1f}s / {uyari_esigi_sn:.0f}s",
                    (bar_x, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.45, beyaz, 1, cv2.LINE_AA)

    # Uyarı aktifse ince kırmızı çerçeve ve üst banner
    if uyari_aktif:
        cv2.rectangle(frame, (2, 2), (w - 3, h - 3), kirmizi, 4)
        cv2.rectangle(frame, (w // 2 - 140, 88), (w // 2 + 140, 124), kirmizi, -1)
        cv2.putText(frame, "UYARI: DIK OTURUN!", (w // 2 - 118, 113),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.63, beyaz, 2, cv2.LINE_AA)

    
    # Alt şerit sayaçları
    cv2.putText(frame, f"DIK: {toplam_dik_sn:.0f}s", (18, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, yesil, 2, cv2.LINE_AA)
    cv2.putText(frame, f"KAMBUR: {toplam_kambur_sn:.0f}s", (135, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, kirmizi, 2, cv2.LINE_AA)
    cv2.putText(frame, "Cikis: Q", (w - 86, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 185, 190), 1, cv2.LINE_AA)

    return frame

UYARI_ESIGI_SN = 5.0       # Kaç saniye kambur durulunca uyarı verilsin
SES_ARALIGI_SN = 2.0       # Uyarı sesinin tekrarlanma sıklığı

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

pencere_adi = "Gercek Zamanli Durus Tespiti - Cikis: q"
cv2.namedWindow(pencere_adi)
cv2.setWindowProperty(pencere_adi, cv2.WND_PROP_TOPMOST, 1)

kambur_baslangic = None
son_ses_zamani = 0.0

toplam_dik_sn = 0.0
toplam_kambur_sn = 0.0
onceki_kare_zamani = time.time()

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

        simdi = time.time()
        gecen_sn = simdi - onceki_kare_zamani
        onceki_kare_zamani = simdi

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = pose.process(rgb_frame)
        rgb_frame.flags.writeable = True

        durum = "KISI YOK"
        guven = 0.0
        kambur_suresi = 0.0
        uyari_aktif = False

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            ozellikler = ozellik_cikar(landmarks)

            if ozellikler is not None:
                X_canli = pd.DataFrame([ozellikler], columns=OZELLIK_SUTUNLARI)
                olasiliklar = model.predict_proba(X_canli)[0]
                kambur_olasiligi = olasiliklar[1] * 100
                guven = max(olasiliklar) * 100

                if kambur_olasiligi < 55:  # %55'in altındaysa Dik say (kafa eğme toleransı)
                    durum = "DIK"
                    kambur_baslangic = None
                    toplam_dik_sn += gecen_sn
                    nokta_renk = (113, 204, 46)
                else:  # Kambur
                    durum = "KAMBUR"
                    toplam_kambur_sn += gecen_sn
                    nokta_renk = (60, 76, 231)

                    if kambur_baslangic is None:
                        kambur_baslangic = simdi
                    kambur_suresi = simdi - kambur_baslangic

                    if kambur_suresi >= UYARI_ESIGI_SN:
                        uyari_aktif = True
                        if simdi - son_ses_zamani >= SES_ARALIGI_SN:
                            winsound.Beep(1000, 250)  # 1000 Hz, 250 ms
                            son_ses_zamani = simdi

                # Omuz çizgisi ve pürüzsüz eklem noktaları
                l_sh = landmarks[11]
                r_sh = landmarks[12]
                if l_sh.visibility > 0.5 and r_sh.visibility > 0.5:
                    cv2.line(
                        frame,
                        (int(l_sh.x * w), int(l_sh.y * h)),
                        (int(r_sh.x * w), int(r_sh.y * h)),
                        (235, 200, 80), 2, cv2.LINE_AA
                    )

                for idx in HEDEF_NOKTALAR:
                    lm = landmarks[idx]
                    if lm.visibility > 0.5:
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        cv2.circle(frame, (cx, cy), 6, (255, 255, 255), -1, cv2.LINE_AA)
                        cv2.circle(frame, (cx, cy), 4, nokta_renk, -1, cv2.LINE_AA)
        else:
            kambur_baslangic = None

        frame = modern_arayuz_ciz(
            frame,
            durum,
            guven,
            kambur_suresi,
            toplam_dik_sn,
            toplam_kambur_sn,
            uyari_aktif,
            UYARI_ESIGI_SN
        )

        cv2.imshow(pencere_adi, frame)
        if cv2.waitKey(10) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

toplam = toplam_dik_sn + toplam_kambur_sn
print("=== Oturum Özeti ===")
print(f"Toplam süre: {toplam:.1f} sn")
print(f"Dik duruş: {toplam_dik_sn:.1f} sn")
print(f"Kambur duruş: {toplam_kambur_sn:.1f} sn")
