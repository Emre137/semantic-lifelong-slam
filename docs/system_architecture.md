# Sistem Mimarisi ve Teknik Tasarım Dokümanı

Bu doküman, **Lifelong Semantic SLAM ve Uyarlanabilir Servis Robotu Navigasyonu** sisteminin yazılım mimarisini, veri akışını, üç katmanlı harita yapısını ve hedef çözümleme karar mantığını detaylandırır.

---

## 1. Genel Sistem Mimarisi

Sistem, **akademik dürüstlük ve sensör tabanlı özerklik** ilkesiyle iki keskin sınırla ayrılmıştır:
1. **Robot Otonomi Hattı (`service_robot` + `src/`):** Yalnızca robot sensörlerinden (tekerlek enkoderleri, IMU/Gyro, 360° LiDAR, oklüzyonlu Kamera Tanıma) gelen verilerle kendi konumunu tahmin eder, 3 katmanlı haritasını üretir/günceller ve navigasyon kararlarını alır.
2. **Ortam Yönetimi ve Değerlendirme Hattı (`scenario_supervisor`):** Yalnızca oturumlar arasında rafları taşıma, kapıları açıp kapatma, geçici engel yerleştirme ve oturum sonunda gerçek (ground-truth) konum RMSE / harita doğruluğu metriklerini ölçme sorumluluğunu taşır. Robot karar mekanizmasına bina haritası veya gerçek nesne koordinatları **asla** verilmez.

```mermaid
flowchart TB
    subgraph WEBOTS["Webots R2027a 3B Fizik Simülasyonu (simulation/worlds/lifelong_building.wbt)"]
        WORLD["14m x 10m Sanal Bina\n(Odalar, Kapılar, Raflar, Engeller, Kolonlar)"]
        SUP["scenario_supervisor.py\n(Ortam Değişiklikleri + Ground-Truth Ölçümü)"]
        BOT["service_robot.py\n(Sensör Okuma + Sürüş + Oturum Yaşam Döngüsü)"]
    end

    subgraph CORE["Çekirdek Algoritma Modülleri (src/)"]
        LOC["localization.py\nOdometri + IMU + Scan Matching\n+ Active Localization"]
        MAP["mapping.py\nStatic + Dynamic\nOccupancy Grid (.npz)"]
        DA["data_association.py\nAğırlıklı Benzerlik\n+ Lookalike Koruması"]
        SEM["semantic_map.py\nSemantik Nesne Haritası\nve Güven Sönümlemesi (.json)"]
        CD["change_detection.py\nYeni Keşif vs Gerçek Değişim\n+ Boş Konum Doğrulama"]
        NAV["navigation.py\nŞişirilmiş A* + Dinamik\nYeniden Planlama"]
        TM["task_manager.py\n5 Durumlu Hedef Çözümleme\n(TargetResolutionDecider)"]
    end

    subgraph IO["Kalıcı Bellek, Arayüz ve Çıktılar"]
        CKPT["simulation/maps/\nOturum Bazlı Harita Kayıtları\n(after_session_1..6)"]
        UI["src/control_panel.py\nManuel Sunum Paneli\n(Canlı 2B Harita + Ön Kamera)"]
        RES["results/\nCSV / JSON Metrikler\n+ 2B Haritalar + Grafikler"]
    end

    WORLD <-->|"Sensörler / Motor Komutları"| BOT
    SUP -->|"Kapı / Raf / Engel Güncelleme"| WORLD
    SUP <-->|"Yalnızca Oturum Başlat/Bitir + Telemetri"| BOT

    BOT --> LOC
    LOC --> MAP
    BOT --> DA --> SEM
    MAP --> CD
    SEM --> CD
    MAP --> NAV
    SEM --> TM
    CD --> TM
    NAV --> TM
    TM -->|"Motor Komutları & Kararlar"| BOT

    MAP <--> CKPT
    SEM <--> CKPT
    BOT -->|"Canlı Harita & Kamera Anlık Görüntüsü"| UI
    UI -->|"Oturum Seç / Başlat / Duraklat / Yeniden Başlat"| SUP
    SUP --> RES
```

---

## 2. Üç Katmanlı Harita Mimarisi ve Yeni Keşif / Gerçek Değişim Ayrımı

| Katman | Veri Dosyası | Saklanan Bilgiler | Güncelleme ve Bakım Kuralı |
| :--- | :--- | :--- | :--- |
| **1. Static Map** | `*.npz` (`static_log_odds`, `static_locked`, `static_hits`) | Kalıcı dış duvarlar, oda duvarları, merkezi yapı adası | En az 6 tutarlı LiDAR vuruşu ve `p ≥ 0.78` ile kilitlenir. Konum güveni `< 0.55` iken güncellenmez; tek çelişkili ışınla silinmez. |
| **2. Dynamic Occupancy Map** | `*.npz` (`dynamic_log_odds`, `dynamic_conf`, `prior_state`, `session_newly_explored`) | Raflar, kapalı kapılar, geçici koridor engelleri | Bresenham boş uzay ışınlarıyla hızla temizlenir; oturumlar arasında dinamik güven azaltılır (`begin_session`). |
| **3. Semantic Map** | `*.json` (`SemanticObject` kayıtları) | `object_id`, `alias`, `category`, `position`, `previous_position`, `color_rgb`, `size_2d`, `last_seen_session`, `confidence`, `status` | Doğrulanmayan nesnelerin güveni oturum başına `0.88` ile azalır; yeniden doğrulanan nesnelerin konumu EMA ile güncellenir ve güveni artar. |

### Yanlış Değişim Tespiti Koruması (`prior_state` Mekanizması)

Oturum başında (`begin_session`) dinamik sönümleme uygulanmadan önce önceki haritanın dondurulmuş durumu `prior_state` olarak kaydedilir:
- `-1`: Önceki oturumda **bilinmeyen** hücre → İlk kez görüldüğünde `session_newly_explored` olarak işaretlenir; **asla `NEW_OBSTACLE` üretmez**.
- `0`: Önceki oturumda **onaylı boş** hücre → Tekrarlı (`≥ 5`) LiDAR vuruşlarıyla mekânsal küme (`≥ 6` hücre) oluşursa gerçek **`NEW_OBSTACLE`** veya **`DOOR_CLOSED`** üretilir.
- `1`: Önceki oturumda **statik dolu** hücre → 3 hücrelik (`30 cm`) konum belirsizliği kenar halkasıyla birlikte tekrar gözlemlerde değişim tetiklemez.
- `2`: Önceki oturumda **dinamik dolu** hücre → Statik duvar kenarında olmamak şartıyla tekrarlı boş ışınlarla temizlenirse gerçek **`OBSTACLE_CLEARED`** veya **`DOOR_OPENED`** üretilir.

---

## 3. Hedefin Erişilememesi ile Taşınmasının Ayrımı

Aşağıdaki akış diyagramı, `src/task_manager.py` içindeki `TargetResolutionDecider` bileşeninin 5 görev sonucunu (`SUCCESS`, `PATH_BLOCKED`, `TARGET_RELOCATED`, `TARGET_NOT_FOUND`, `TARGET_UNVERIFIED`) nasıl ürettiğini gösterir:

```mermaid
flowchart TD
    START(["Semantik Hedef Görevi Başlar\n(Örn: Shelf_C veya Target_Crate)"]) --> PLAN{"Önceki Bilinen Konuma\nA* Rotası Var mı?"}

    PLAN -->|"Hayır (Kapı/Koridor Kapalı)"| APPROACH["Kapalı Geçide Yaklaş\nve Sensörle Gözlemle"]
    APPROACH --> OBS_CHECK{"Eski Hedef Bölgesi\nDoğrudan Boş Gözlemlendi mi?"}
    OBS_CHECK -->|"Hayır (Oklüzyon Var)"| BLOCKED["Sonuç: PATH_BLOCKED\n(Hedef kayıp İLAN EDİLMEZ)"]
    OBS_CHECK -->|"Evet (Boş Doğrulandı)"| SEARCH

    PLAN -->|"Evet"| NAV["A* ile Eski Konuma İlerle\n(Engel Çıkarsa Dinamik Replan)"]
    NAV --> NAV_OK{"Konuma Ulaşıldı mı?"}
    NAV_OK -->|"Hayır (Tüm Yollar Tıkalı)"| OBS_CHECK
    NAV_OK -->|"Evet"| CAM_VERIFY{"Kamera + Data Association\nHedefi Doğruladı mı?"}

    CAM_VERIFY -->|"Evet (Yüksek Güven)"| SUCCESS["Sonuç: SUCCESS\n(Semantik Güven Artırılır)"]
    CAM_VERIFY -->|"Hayır"| LIDAR_EMPTY{"LiDAR Eski Konumu\n>= %65 Boş Doğruladı mı?"}

    LIDAR_EMPTY -->|"Hayır (Görüş Engelli)"| UNVERIFIED_EARLY["Sonuç: TARGET_UNVERIFIED"]
    LIDAR_EMPTY -->|"Evet (Taşınma Şüphesi)"| SEARCH["Ulaşılabilir Alternatif\nOdalarda Kontrollü Arama"]

    SEARCH --> FOUND{"Yeni Konumda\nGüven >= 0.68 ve Çakışmasız\nEşleşme Bulundu mu?"}
    FOUND -->|"Evet"| RELOC["Semantik Haritayı Güncelle\n(previous_position Sakla)\nSonuç: TARGET_RELOCATED"]
    FOUND -->|"Hayır"| UNREACH{"Aramada Ulaşılamayan\nKapalı Oda Kaldı mı?"}
    UNREACH -->|"Evet"| UNVERIFIED["Sonuç: TARGET_UNVERIFIED\n(Belirsizlik Korunur)"]
    UNREACH -->|"Hayır (Tüm Odalar Tarandı)"| NOT_FOUND["Nesne Durumu: missing\nSonuç: TARGET_NOT_FOUND"]
```

---

## 4. Modül Sorumluluk Tablosu

| Dosya | Konum | Sorumluluk |
| :--- | :--- | :--- |
| `config.py` | `src/` | Robot kinematiği, harita çözünürlüğü (`0.10 m`), eşikler, `RunMode` ve `TaskStatus` enum tanımları |
| `localization.py` | `src/` | Diferansiyel tekerlek odometrisi, IMU/Gyro füzyonu, korelatif scan matching, belirsizlik modeli ve Active Localization tetikleme |
| `mapping.py` | `src/` | Statik/Dinamik 2 katmanlı olasılıksal doluluk ızgarası, Bresenham ışın takibi, `prior_state` fark takibi, NPZ kayıt/yükleme |
| `semantic_map.py` | `src/` | Semantik nesne veri modeli, oturumlar arası güven sönümlemesi, önceki konum geçmişi, JSON kayıt/yükleme |
| `data_association.py` | `src/` | Simülatör ID'si kullanmadan tür/RGB/boyut/mesafe ağırlıklı eşleştirme ve benzer nesne (*lookalike*) reddi |
| `change_detection.py` | `src/` | Mekânsal kümeleme ile değişim olayları (`NEW_OBSTACLE`, `OBSTACLE_CLEARED`, `DOOR_CLOSED`, `DOOR_OPENED`, `TARGET_MISSING_AT_PRIOR`) |
| `navigation.py` | `src/` | Robot yarıçapına göre şişirilmiş 2B A* planlayıcı, dinamik yeniden planlama, diferansiyel sürüş kontrolcüsü |
| `task_manager.py` | `src/` | Görev yürütme soyutlaması ve 5 durumlu `TargetResolutionDecider` |
| `visualization.py` | `src/` | 2 panelli robot sensör haritası + oturumlar arası fark çizimi ve 4 mod karşılaştırma grafikleri |
| `control_panel.py` | `src/` | Tkinter tabanlı manuel sunum paneli (Oturum 1–6 seçimi, canlı 2B harita, ön kamera, karar/metrik özeti) |
| `live_map_viewer.py` | `src/` | Bağımsız canlı veya çevrimdışı (`--playback`) 2B sensör haritası görüntüleyici |
| `run_experiments.py` | `src/` | Sunum modu (`--gui`), otomatik oynatım (`--auto`), 4 mod toplu deney (`--all-modes`) ve grafik üretimi (`--plot-only`) |
| `service_robot.py` | `simulation/controllers/service_robot/` | Ana Webots robot kontrolcüsü, sensör döngüsü, oturum checkpoint zinciri (`after_session_k`) |
| `scenario_supervisor.py` | `simulation/controllers/scenario_supervisor/` | 6 oturumluk ortam değişiklikleri, 3B rota/değişim görselleştirme ve ground-truth metrik ölçümü |
