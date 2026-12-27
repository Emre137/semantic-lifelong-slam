# Webots – Lifelong Semantic SLAM ve Uyarlanabilir Servis Robotu Navigasyonu

[![Webots](https://img.shields.io/badge/Simulator-Webots%20R2027a-blue)](https://cyberbotics.com/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-8%2F8%20passing-brightgreen)](tests/test_lifelong_slam.py)

> **Hızlı Gezinme:**
> [01. Proje & Ekip](#01-proje-adı-konu-numarası-ve-grup-üyeleri) ·
> [02. Amaç & Kapsam](#02-amaç-problem-tanımı-ve-proje-kapsamı) ·
> [03. Yöntemler & Algoritmalar](#03-kullanılan-yöntemler-ve-algoritmalar) ·
> [04. Yöntem Seçim Gerekçeleri](#04-yöntem-seçim-gerekçeleri-ve-alternatifler) ·
> [05. Sistem Mimarisi](#05-sistem-mimarisi-ve-temel-çalışma-akışı) ·
> [06. Geliştirme Ortamı](#06-geliştirme-araçları-ve-simülasyon-ortamı) ·
> [07. Kurulum & Çalıştırma](#07-kurulum-ve-projeyi-çalıştırma-adımları) ·
> [08. Test, Deney & Çıktılar](#08-test-deney-metrik-ve-örnek-çıktılar) ·
> [09. Yol Haritası & İlerleme Günlüğü](#09-yol-haritası-ve-düzenli-ilerleme-günlüğü) ·
> [10. Kaynakça](#10-araştırma-kaynakları-ve-referanslar)

---

## 01. Proje Adı, Konu Numarası ve Grup Üyeleri

- **Proje Adı:** Lifelong Semantic SLAM ve Uyarlanabilir Servis Robotu Navigasyonu
- **Ders:** Bilgisayar Mühendisliği – Robotik
- **Konu Numarası:** `[Konu Numarası Eklenecek]`
- **Dönem / Yıl:** `[Dönem / Yıl Eklenecek]`
- **Ders Sorumlusu:** `[Öğretim Üyesi Adı Eklenecek]`

### Grup Üyeleri (5 Kişilik Ekip)

> *Roller 5 ekip üyesi arasında dengeli biçimde dağıtılmıştır; diğer ekip üyeleri kendi ad, öğrenci no, GitHub kullanıcı adı ve `cv/` PDF bağlantılarını güncelleyebilir.*

| # | Ad Soyad | Öğrenci No | Rol / Sorumlu Modül | GitHub | CV |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **1** | `Emrecan Kutlu` | `032390027` | **Proje Koordinasyonu, 3B Webots Ortamı & Supervisor** (`lifelong_building.wbt`, `scenario_supervisor.py`, `sessions.json`) | [@Emre137](https://github.com/Emre137) | [cv/uye_1_cv.pdf](cv/README.md) |
| **2** | `[Üye 2 Ad Soyad]` | `[Öğrenci No]` | **Konumlandırma (SLAM) & 3 Katmanlı Doluluk Haritası** (`localization.py`, `mapping.py`, Active Localization) | `[@kullanici2]` | [cv/uye_2_cv.pdf](cv/README.md) |
| **3** | `[Üye 3 Ad Soyad]` | `[Öğrenci No]` | **Semantik Haritalama & Veri Eşleştirme** (`semantic_map.py`, `data_association.py`, Lookalike Koruması) | `[@kullanici3]` | [cv/uye_3_cv.pdf](cv/README.md) |
| **4** | `[Üye 4 Ad Soyad]` | `[Öğrenci No]` | **Değişim Algılama, A* Navigasyon & Görev Yönetimi** (`change_detection.py`, `navigation.py`, `task_manager.py`, `service_robot.py`) | `[@kullanici4]` | [cv/uye_4_cv.pdf](cv/README.md) |
| **5** | `[Üye 5 Ad Soyad]` | `[Öğrenci No]` | **Sunum Kontrol Paneli, 2B Görselleştirme, Deneyler & Test** (`control_panel.py`, `visualization.py`, `run_experiments.py`, `tests/`) | `[@kullanici5]` | [cv/uye_5_cv.pdf](cv/README.md) |

---

## 02. Amaç, Problem Tanımı ve Proje Kapsamı

### Problem Tanımı

Gerçek binalarda haftalar boyunca görev yapan bir servis robotu için temel yapı (duvarlar, kolonlar) büyük ölçüde sabit kalırken; rafların yerleri değişebilir, kapılar zaman zaman kapanıp açılabilir ve koridorlarda geçici engeller belirebilir. Bu dinamik ortam iki uç yaklaşımı da yetersiz kılar:

- **Önceki haritaya bütünüyle güvenmek (`Static Map`):** Kapalı kapılar, koridor engelleri veya yer değiştiren raflar karşısında robotun hatalı kararlar üretmesine ve görevlerin başarısız olmasına yol açar.
- **Her oturumda tüm binayı baştan haritalamak (`Full Remapping`):** Değişmeyen alanların tekrar tekrar taranması nedeniyle ciddi zaman, enerji ve mesafe israfına neden olur.

### Proje Amacı ve Temel Araştırma Sorusu

Bu projenin amacı; robotun önceki oturumlardan edindiği haritadan faydalanırken eski gözlemlerin güncelliğini sensör verileriyle sorgulayabilmesini, yalnızca değişen bölgeleri güncellemesini ve semantik hedeflere uyarlanabilir biçimde ulaşmasını sağlayan çalışan bir **Webots R2027a** simülasyonu geliştirmektir.

Projenin merkezindeki temel araştırma sorusu şudur:

> **Bir hedefe fiziksel olarak ulaşamamak (`PATH_BLOCKED`) ile hedefin fiziksel olarak yer değiştirmesi (`TARGET_RELOCATED`) veya ortamdan kaldırılması (`TARGET_NOT_FOUND`) sensör verileri üzerinden nasıl güvenilir biçimde ayrılır?**

### Proje Kapsamı ve Akademik Dürüstlük İlkesi

- **8 temel robotik kavramın bütünleştirilmesi:** Lifelong SLAM, Semantic SLAM, Data Association, Change Detection, Map Maintenance, Dynamic Occupancy Mapping, Active Localization ve Semantic Navigation.
- **6 oturumlu çok aşamalı senaryo** ve **4 çalışma modu** (`Lifelong Semantic`, `Full Remapping`, `Static Map`, `Lifelong No-Semantic`) üzerinde gerçek Webots fizik deneyleri.
- **Katı sensör özerkliği:** Robot (`service_robot`), konumunu ve 3 katmanlı haritasını yalnızca kendi sensörlerinden (tekerlek enkoderleri, IMU/Gyro, 360° LiDAR, oklüzyonlu Kamera Tanıma) üretir. `scenario_supervisor` yalnızca oturumlar arası ortam değişikliklerini yapmak ve ground-truth metrik ölçmek için kullanılır; bina haritası veya gerçek nesne koordinatları robotun karar mekanizmasına **verilmez**. Camera Recognition nesnelerinin simülatör kimlikleri (`getId()`) veri eşleştirmede **kesinlikle kullanılmaz**.

---

## 03. Kullanılan Yöntemler ve Algoritmalar

### 3.1. Sekiz Temel Akademik Kavramın Uygulanışı

| # | Akademik Kavram | İlgili Modül (`src/` & `simulation/`) | Uygulama Özeti |
| :---: | :--- | :--- | :--- |
| **1** | **Lifelong SLAM** | `src/mapping.py`, `src/semantic_map.py`, `service_robot.py` | 3 katmanlı harita her oturum sonunda `.npz` + `.json` checkpoint olarak saklanır (`after_session_<k>`); yeni oturumda yüklenip yalnızca değişen bölgeler güncellenir. |
| **2** | **Semantic SLAM** | `src/semantic_map.py`, `service_robot.py` | Metrik doluluk ızgarasına ek olarak nesne kimliği, türü, güncel/önceki konumu, RGB rengi, 2B boyutu, son gözlem oturumu, güven puanı ve durumu tutulur. |
| **3** | **Data Association** | `src/data_association.py` | Simülatör ID'si (`getId()`) kullanılmadan tür, RGB renk, boyut, konumsal yakınlık ve güven geçmişine dayalı ağırlıklı benzerlik puanı (`[0, 1]`), eşik (`0.68`) ve belirsizlik marjı (`AMBIGUITY_MARGIN = 0.07`) uygulanır. |
| **4** | **Change Detection** | `src/change_detection.py` | Güncel LiDAR ışınları dondurulmuş önceki harita (`prior_state`) ile karşılaştırılır; mekânsal kümeleme ile yeni engel, kalkan engel, kapı açılma/kapanması ve doğrulanmış boş hedef konumu ayırt edilir. |
| **5** | **Map Maintenance** | `src/mapping.py`, `src/semantic_map.py` | Kalıcı duvarlar kilitlenerek tek çelişkili ışına karşı korunur; doğrulanmayan dinamik hücreler ve nesnelerin güveni oturumlar arasında sönümlenir, tekrar gözlemlenenlerin güveni artırılır. |
| **6** | **Dynamic Occupancy Mapping** | `src/mapping.py` | Statik (`static_log_odds`) ve dinamik (`dynamic_log_odds`) katmanlar ayrı tutulur; Bresenham ışın takibi ile açılan kapılar ve kaldırılan engeller hızla temizlenir. |
| **7** | **Active Localization** | `src/localization.py`, `service_robot.py` | Konum güveni eşik altına (`< 0.60`) düştüğünde robot 360° aktif tarama yapar ve gerekirse en yakın kalıcı referans kolonuna (`LANDMARK_1..4`) yönelir; düşük güvende (`< 0.55`) statik harita yazımı durdurulur. |
| **8** | **Semantic Navigation** | `src/navigation.py`, `src/task_manager.py` | Robot koordinatların yanı sıra `"Shelf_A"`, `"Shelf_C"`, `"Service_Station"`, `"Target_Crate"` gibi semantik hedeflere şişirilmiş A* planlamasıyla yönlendirilir. |

### 3.2. Üç Katmanlı Harita Yapısı ve Yanlış Değişim Koruması

1. **Static Map (`static_log_odds`, `static_locked`):** Dış duvarlar, oda duvarları ve merkezi yapı adası gibi kalıcı elemanları tutar. Bir hücrenin kilitlenmesi için en az `6` tutarlı LiDAR vuruşu ve `p ≥ 0.78` olasılığı gerekir; tek bir gürültülü ışınla değiştirilmez.
2. **Dynamic Occupancy Map (`dynamic_log_odds`, `dynamic_conf`):** Raflar, kapalı kapılar ve geçici koridor engelleri bu katmana yazılır. Oturumlar arasında (`begin_session`) dinamik güven azaltılır; böylece açılmış bir kapıya robotun yaklaşması engellenmez, engel hâlâ yerindeyse birkaç taramada hızla yeniden onaylanır.
3. **Semantic Map (`semantic_map.json`):** Doğrulanmayan nesnelerin güveni oturum başına `0.88` katsayısıyla azalır; tekrar gözlemlenen nesnelerin konumu üstel hareketli ortalama (EMA) ile güncellenir ve `previous_position` alanı geçmişi korur.

**Yeni Keşfedilen Alan ile Gerçek Çevresel Değişimin Ayrımı (`prior_state`):**
Oturum başında dinamik sönümleme uygulanmadan önce önceki haritanın durumu (`-1` bilinmeyen, `0` onaylı boş, `1` statik dolu, `2` dinamik dolu) dondurulur. Önceki oturumda **bilinmeyen (`-1`)** olan alanların ilk kez görülmesi `Yeni Keşif` sayılır ve asla `NEW_OBSTACLE` üretmez. Bilinen nesneler ve çevrelerindeki 3 hücrelik (`30 cm`) konum belirsizliği halkası değişim olarak işaretlenmez. Gerçek `NEW_OBSTACLE`, yalnızca önceki oturumda **onaylı boş (`0`)** olan bölgede tekrarlı (`≥ 5`) vuruşlarla oluşan kümeler (`≥ 6` hücre) için üretilir. Bu sayede değişiklik yapılmayan Oturum 2'de **0 adet yanlış `NEW_OBSTACLE`** oluşur.

### 3.3. Hedefin Erişilememesi ile Taşınmasının Ayrımı (5 Durumlu Karar Mantığı)

`src/task_manager.py` içindeki `TargetResolutionDecider` şu 5 görev sonucunu üretir:
- **`SUCCESS`:** Hedef beklenen konumunda kamerayla ve veri eşleştirmeyle doğrulandı.
- **`PATH_BLOCKED`:** Hedefe giden tüm yollar kapalı ve kapı/engel oklüzyonu nedeniyle hedef bölgesi gözlemlenemedi (`is_region_observed_empty == False`). Hedef **kesinlikle kayıp veya taşınmış ilan edilmez**.
- **`TARGET_RELOCATED`:** Eski konum doğrudan boş doğrulandı (`≥ %65` serbest ışın), ulaşılabilir alternatif odalarda kontrollü arama yapıldı ve yeni konumda yüksek güvenli (`≥ 0.68`) çakışmasız eşleşme bulundu; semantik harita güncellendi.
- **`TARGET_NOT_FOUND`:** Eski konum boş doğrulandı ve tüm aday bölgeler gezildiği hâlde hedef bulunamadı; nesne `missing` olarak kaydedildi.
- **`TARGET_UNVERIFIED`:** Hedef aramada bulunamadı ancak ulaşılamayan kapalı odalar olduğundan belirsizlik korundu.

> **Benzer Nesne (*Lookalike*) Koruması:** Depo A'daki `Shelf_A` (`RGB: [0.15, 0.45, 0.85]`) ile Depo B'deki `Shelf_B` (`RGB: [0.17, 0.47, 0.83]`) kasıtlı olarak neredeyse özdeş tasarlanmıştır. `DataAssociator`, konum tutarlılığı, aktif kayıt kontrolü ve `AMBIGUITY_MARGIN` ile `Shelf_B`'nin yanlışlıkla taşınmış `Shelf_A` olarak eşleştirilmesini engeller.

---

## 04. Yöntem Seçim Gerekçeleri ve Alternatifler

| Bileşen | Seçilen Yöntem | Değerlendirilen Alternatifler | Seçim Gerekçesi |
| :--- | :--- | :--- | :--- |
| **Simülasyon Ortamı** | **Webots R2027a (yerleşik VRML + Python)** | Gazebo + ROS 2, CoppeliaSim | Tek başına hafif kurulum, Windows üzerinde doğrudan çalışma, ROS 2/Docker karmaşıklığı olmadan saf Python kontrolcüler ve deterministik Supervisor deney yönetimi. |
| **Konumlandırma (SLAM)** | **Odometri + IMU + Yerel Korelatif Scan Matching + Active Localization** | AMCL (Parçacık Filtresi), g2o / GTSAM Pose-Graph SLAM | Lisans projesi kapsamında şeffaf, okunabilir ve NumPy ile hızlı çalışır; statik harita eşleştirmesi ile `~9 cm` ortalama RMSE sağlar ve belirsizlik yükseldiğinde Active Localization kavramını doğrudan gösterir. |
| **Harita Temsili** | **3 Katmanlı Harita (Static + Dynamic Log-Odds Grid + Semantic JSON)** | Tek katmanlı statik ızgara, 3B OctoMap / TSDF | 2B LiDAR için düşük bellek ve hızlı A* planlama sunar; statik duvarların korunması ile geçici engellerin temizlenmesini temiz biçimde ayırır, `.npz` + `.json` formatında kolayca saklanır ve incelenir. |
| **Veri Eşleştirme** | **Ağırlıklı Özellik Benzerliği (Tür, RGB, Boyut, Mesafe) + Belirsizlik Marjı** | Derin öğrenme (YOLO/CLIP), Webots `getId()` | `getId()` kullanmak veri eşleştirme problemini ortadan kaldırarak akademik amacı bozardı; derin öğrenme ise ağır GPU/veri seti bağımlılığı getirirdi. Ağırlıklı benzerlik + `Shelf_A`/`Shelf_B` testi hem hafif hem açıklanabilirdir. |
| **Yol Planlama** | **Şişirilmiş 2B Izgara Üzerinde A* + Dinamik Yeniden Planlama** | RRT*, D* Lite, Dijkstra | Izgara haritada en kısa yolu garanti eder, Öklid sezgiselliğiyle Dijkstra'dan hızlıdır ve robot yarıçapı şişirmesi + anlık engel kontrolü ile yeni engellerde milisaniyeler içinde alternatif rota üretir. |

---

## 05. Sistem Mimarisi ve Temel Çalışma Akışı

Detaylı mimari diyagramlar ve hedef çözümleme akışı için [`docs/system_architecture.md`](docs/system_architecture.md) dokümanına bakabilirsiniz.

### 5.1. Sistem Bileşenleri ve Veri Akışı

```mermaid
flowchart LR
    ENV["Webots 3B Bina\n(lifelong_building.wbt)"] <-->|"Sensörler / Motor"| ROBOT["service_robot.py"]
    SUP["scenario_supervisor.py\n(Ortam & Metrik)"] -->|"Kapı / Raf / Engel"| ENV
    SUP <-->|"Oturum Senkronu"| ROBOT

    ROBOT --> LOC["localization.py\n(Odometri + Scan Match\n+ Active Loc.)"]
    LOC --> MAP["mapping.py\n(Static + Dynamic Grid)"]
    ROBOT --> DA["data_association.py"] --> SEM["semantic_map.py"]
    MAP --> CD["change_detection.py"]
    SEM --> CD
    MAP --> NAV["navigation.py\n(Şişirilmiş A*)"]
    CD --> TM["task_manager.py\n(5 Durumlu Karar)"]
    SEM --> TM
    NAV --> TM
    TM --> ROBOT

    MAP <--> CKPT["simulation/maps/\n(.npz / .json)"]
    SEM <--> CKPT
    ROBOT --> UI["src/control_panel.py\n(Canlı 2B Harita + Kamera)"]
    UI --> SUP
    SUP --> RES["results/\n(CSV, JSON, PNG)"]
```

### 5.2. Dosya ve Klasör Düzeni

| Yol | Açıklama |
| :--- | :--- |
| `README.md` | Proje tanıtımı, akademik kontrol listesi, sonuçlar ve takip |
| `src/` | Çekirdek SLAM/navigasyon algoritmaları, manuel kontrol paneli ve deney çalıştırıcısı |
| `simulation/` | Çalışan Webots R2027a 3B dünyası, robot/supervisor kontrolcüleri, senaryolar ve harita kayıtları |
| `docs/` | Sistem mimarisi diyagramları ve ders raporu taslağı |
| `results/` | Gerçek Webots deney çıktıları (CSV, JSON, karşılaştırma grafikleri ve oturum 2B haritaları) |
| `cv/` | 5 grup üyesinin özgeçmiş (PDF) dosyaları ve yerleştirme kılavuzu |
| `requirements.txt` | Python yazılım bağımlılıkları |
| `assets/` | README ve sunum için seçili grafik ve harita görselleri |
| `references/` | Açıklamalı akademik kaynakça (`references.md`) ve BibTeX (`references.bib`) |
| `tests/` | `pytest` algoritma birim ve entegrasyon testleri |

```text
semantic-lifelong-slam/
├── README.md
├── requirements.txt
├── src/
│   ├── config.py                  # Fiziksel parametreler, eşikler ve durum enum'ları
│   ├── localization.py            # Odometri + IMU + Scan Matching + Active Localization
│   ├── mapping.py                 # Static + Dynamic 2 katmanlı Occupancy Grid (.npz)
│   ├── semantic_map.py            # Semantik nesne haritası ve güven sönümlemesi (.json)
│   ├── data_association.py        # Ağırlıklı benzerlik ve lookalike (Shelf_A/B) koruması
│   ├── change_detection.py        # Yeni keşif vs gerçek değişim ayrımı ve kümeleme
│   ├── navigation.py              # Şişirilmiş 2B A* planlayıcı, replanning ve sürüş
│   ├── task_manager.py            # Görev yürütme ve 5 durumlu TargetResolutionDecider
│   ├── visualization.py           # 2 panelli sensör haritası ve karşılaştırma grafikleri
│   ├── control_panel.py           # Manuel sunum kontrol paneli (canlı 2B harita + ön kamera)
│   ├── live_map_viewer.py         # Bağımsız canlı / çevrimdışı (--playback) 2B harita arayüzü
│   └── run_experiments.py         # Sunum (--gui), otomatik (--auto) ve toplu deney (--all-modes)
├── simulation/
│   ├── worlds/
│   │   ├── lifelong_building.wbt  # Webots R2027a 3B sanal bina ve diferansiyel servis robotu
│   │   └── textures/              # Oda zemin isim plakaları
│   ├── controllers/
│   │   ├── service_robot/
│   │   │   └── service_robot.py   # Sensör tabanlı otonom robot kontrolcüsü
│   │   └── scenario_supervisor/
│   │       └── scenario_supervisor.py # 6 oturum ortam yöneticisi ve ground-truth değerlendirici
│   ├── scenarios/
│   │   ├── sessions.json          # 6 oturumun ortam ve görev tanımları
│   │   └── runtime_config.json    # Varsayılan çalışma modu ve manuel/otomatik ayarı
│   └── maps/                      # Oturumlar arası kalıcı checkpoint'ler (after_session_1..6)
├── docs/
│   ├── system_architecture.md     # Mimari diyagramlar ve modül sorumlulukları
│   └── rapor_taslagi.md           # 5 kişilik ekip için Türkçe proje raporu taslağı
├── results/
│   ├── *_metrics.csv / *.json     # 4 mod × 6 oturum gerçek deney metrikleri
│   ├── maps/                      # Tüm mod/oturumlara ait 2B sensör haritası görüntüleri
│   └── plots/                     # Matplotlib karşılaştırma grafikleri
├── assets/                        # README ve sunumda kullanılan seçili görseller
├── cv/                            # 5 grup üyesinin CV PDF'leri için klasör
├── references/
│   ├── references.md              # Açıklamalı akademik kaynakça
│   └── references.bib             # BibTeX referans dosyası
└── tests/
    └── test_lifelong_slam.py      # 8 birim & entegrasyon testi (pytest)
```

---

## 06. Geliştirme Araçları ve Simülasyon Ortamı

### Yazılım ve Kütüphaneler

| Araç / Kütüphane | Sürüm / Kullanım Amacı |
| :--- | :--- |
| **Webots** | `R2027a` – 3B fizik simülasyonu, sensör modelleri ve 3B sunum görselleştirmesi |
| **Python** | `3.11+` – Robot/Supervisor kontrolcüleri, algoritmalar ve deney yönetimi |
| **NumPy** | `>= 1.24.0` – 2B doluluk ızgarası, vektörel scan matching ve ışın takibi |
| **SciPy** | `>= 1.10.0` – Engel şişirme (`binary_dilation`) ve mekânsal işlemler |
| **Matplotlib** | `>= 3.7.0` – Canlı/çevrimdışı 2B sensör haritası ve deney karşılaştırma grafikleri |
| **Pillow + Tkinter** | `>= 9.0.0` – Ön kamera görüntüsü aktarımı ve manuel sunum kontrol paneli |
| **pytest** | `>= 7.0.0` – Otomatik birim ve entegrasyon testleri |

### Sanal Bina (`14.0 m × 10.0 m`) ve Servis Robotu

- **Mekânlar:** Başlangıç Alanı (`Start Dock`), Ana Koridor, Alternatif Geçiş Koridoru, Depo Odası A (`Shelf_A`, `Target_Crate`), Ofis/Servis Odası (`Service_Station`), Depo Odası B (`Shelf_B`, `Shelf_C`).
- **Dinamik Elemanlar:** Açılıp kapanabilen 3 sürgülü kapı (`DOOR_A`, `DOOR_SVC`, `DOOR_B`) ve 2 geçici koridor barikatı (`TEMP_OBSTACLE_MAIN`, `TEMP_OBSTACLE_ALT`).
- **Kalıcı Referanslar:** Merkezi adanın 4 köşesinde mor silindirik kolonlar (`LANDMARK_1..4`).
- **Diferansiyel Robot:** Tekerlek yarıçapı `0.05 m`, dingil açıklığı `0.33 m`, gövde yarıçapı `0.185 m`; **360° LiDAR** (`180` ışın, `6.0 m` menzil, `1 cm` gürültü), **tekerlek enkoderleri**, **IMU + Gyroscope** ve oklüzyonlu (`occlusion 1`) **80° FOV Kamera Tanıma**.

---

## 07. Kurulum ve Projeyi Çalıştırma Adımları

### 1. Gereksinimler ve Kurulum

1. **Webots R2027a** kurun (`https://cyberbotics.com/`). Windows varsayılan yolu: `C:\Program Files\Webots`.
2. **Python 3.11+** kurun (`Add Python to PATH` seçeneği işaretli olmalıdır).
3. Depoyu klonlayın ve bağımlılıkları yükleyin:

```powershell
git clone https://github.com/Emre137/semantic-lifelong-slam.git
cd semantic-lifelong-slam
python -m pip install -r requirements.txt
```

> **Webots Python Ayarı (İlk Kurulumda Bir Kez):** Webots içinde `Tools -> Preferences -> General -> Python command` alanının sistemdeki Python 3.11 yorumlayıcısını (`python` veya tam yolu) gösterdiğinden emin olun.

### 2. Birim ve Entegrasyon Testlerini Çalıştırma

```powershell
python -m pytest -v tests/test_lifelong_slam.py
```

### 3. Simülasyonu Manuel Sunum Kontrol Paneli ile Başlatma (Önerilen)

Tek komutla hem Webots 3B sahnesini hem de canlı 2B harita + ön kameralı Manuel Sunum Kontrol Panelini açın:

```powershell
python src/run_experiments.py --gui
```

- Simülasyon **HAZIR (`IDLE`)** durumunda açılır; oturumlar otomatik olarak birbirine geçmez.
- Panelden **Oturum 1–6** arasında istediğinizi seçebilir, **▶ Oturumu Başlat**, **⏸ Duraklat / ▶ Devam Et**, **↻ Yeniden Başlat**, **■ Durdur** veya **⚡ Otomatik Deney (1→6)** butonlarını kullanabilirsiniz.
- Her oturum yeniden başlatıldığında bir önceki oturumun temiz checkpoint'i (`after_session_<k-1>`) geri yüklenir.
- Webots'u menüden manuel açtıysanız (`File -> Open World... -> simulation/worlds/lifelong_building.wbt`), kontrol panelini ayrı olarak başlatabilirsiniz:
  ```powershell
  python src/control_panel.py
  ```

### 4. Diğer Çalıştırma Modları

```powershell
# İsteğe bağlı otomatik GUI oynatımı (Oturum 1 -> 6)
python src/run_experiments.py --gui --auto --mode lifelong --sessions 1 2 3 4 5 6

# Kayıtlı 2B sensör haritalarını Webots olmadan inceleme (Sol/Sağ ok tuşları)
python src/live_map_viewer.py --playback --label lifelong_semantic

# Tüm 4 deney modunu (24 tam Webots oturumu) çalıştırıp grafikleri üretme
python src/run_experiments.py --all-modes

# Mevcut results/*.json çıktılarından karşılaştırma grafiklerini yeniden çizme
python src/run_experiments.py --plot-only
```

---

## 08. Test, Deney, Metrik ve Örnek Çıktılar

### 8.1. Otomatik Birim ve Entegrasyon Testleri (`pytest`)

`tests/test_lifelong_slam.py` kapsamındaki **8/8 test** başarıyla geçmektedir:
1. A* rota planlama ve dinamik engel karşısında yeniden planlama
2. Statik ve dinamik harita ayrımı ve oturumlar arası kalıcılık (NPZ)
3. Veri eşleştirme, benzer raf (`Shelf_A` vs `Shelf_B`) koruması ve raf taşınması onayı
4. Erişilemeyen (`PATH_BLOCKED`), taşınan (`TARGET_RELOCATED`), kayıp (`TARGET_NOT_FOUND`) ve doğrulanamayan (`TARGET_UNVERIFIED`) hedef ayrımı
5. Odometri + korelatif scan matching ve Active Localization tetiklemesi
6. Semantik harita oturumlar arası güven sönümlemesi ve kalıcılığı (JSON)
7. Yeni keşfedilen alan ile gerçek çevresel değişim ayrımı (Oturum 2 sıfır yanlış değişim)
8. Oturum yeniden başlatıldığında `after_session_<k-1>` harita checkpoint'inin geri yüklenmesi

### 8.2. Altı Oturumlu Deney Senaryoları

| Oturum | Senaryo Adı | Ortam Değişikliği (Supervisor) | Test Edilen Yetenek |
| :---: | :--- | :--- | :--- |
| **1** | İlk Haritalama | Tüm kapılar açık, başlangıç yerleşimi | Keşif ve 3 katmanlı harita oluşturma/kaydetme |
| **2** | Aynı Ortam | Değişiklik yok | Önceki haritayı yükleyip keşifsiz görev yürütme (**0 yanlış `NEW_OBSTACLE`**) |
| **3** | Kapalı Geçiş | `TEMP_OBSTACLE_MAIN` ana koridoru kapatır; `DOOR_A` kapatılır | Alternatif koridordan yeniden planlama + `PATH_BLOCKED` ayrımı |
| **4** | Taşınan Hedef | `DOOR_A` açılır; `SHELF_C` Depo B'den Depo A'ya taşınır | Boş konum doğrulama, kontrollü arama, `TARGET_RELOCATED` |
| **5** | Kayıp Hedef | `TARGET_CRATE` ortamdan kaldırılır | Boş konum doğrulama, oda araması, `TARGET_NOT_FOUND` |
| **6** | Tekrarlanan Ortam | Ana koridor engeli kaldırılır, kapılar açık, `SHELF_C` yeni yerinde | Yeniden açılan koridoru kullanma + güncellenen semantik haritadan yararlanma |

### 8.3. Gerçek Webots Deney Sonuçları (4 Mod × 6 Oturum = 24 Simülasyon)

Tüm metrikler Webots R2027a fizik simülasyonunda `scenario_supervisor.py` tarafından gerçek zamanlı ölçülmüş ve `results/*_metrics.csv` dosyalarına kaydedilmiştir.

#### Genel 6 Oturum Özeti

| Çalışma Modu | Ort. Görev Başarısı (%) | Toplam Mesafe (m) | Toplam Süre (s) | Ort. Harita Doğruluğu (%) | Ort. Loc. RMSE (m) | Algılanan Değişim | Yeniden Planlama |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lifelong Semantic** | **94.4%** (16/17) | **236.28 m** | **820.67 s** | 95.27% | **0.093 m** | 30 | 34 |
| **Full Remapping** | **94.4%** (16/17) | 390.32 m | 1372.01 s | **96.83%** | 0.234 m | 54 | 41 |
| **Static Map** | 65.3% (10/17) | 117.80 m† | 438.49 s† | 97.64%‡ | **0.078 m** | 0 | 0 |
| **Lifelong (No Semantic)** | 79.2% (14/17) | 190.22 m | 613.24 s | 96.41% | **0.066 m** | 21 | 11 |

> *Notlar:*
> - † `Static Map` toplam mesafesinin kısa olması, yeni engel veya taşınma karşısında alternatif rota üretemeyip görevleri erken sonlandırmasından kaynaklanır.
> - ‡ `Static Map` harita doğruluğu ağırlıklı olarak değişmeyen kalıcı duvar hücreleri üzerinden ölçüldüğünden yüksek görünür; ancak dinamik engelleri ve taşınan nesneleri temsil edemez.

#### Oturum Bazlı Detaylı Karşılaştırma

| Oturum | Lifelong Semantic (Başarı / Mesafe / Süre) | Full Remapping (Başarı / Mesafe / Süre) | Static Map (Başarı / Mesafe / Süre) | Lifelong No-Sem (Başarı / Mesafe / Süre) |
| :---: | :---: | :---: | :---: | :---: |
| **S1** | 100% / 39.6 m / 151.2 s | 100% / 39.4 m / 150.3 s | 100% / 39.3 m / 151.0 s | 100% / 39.6 m / 151.7 s |
| **S2** | **100% / 31.9 m / 104.1 s** | 100% / 70.4 m / 248.5 s | 25.0% / 12.7 m / 55.2 s | 100% / 33.8 m / 107.3 s |
| **S3** | 66.7% / 46.8 m / 168.9 s | 66.7% / 94.2 m / 310.2 s | 66.7% / 13.3 m / 48.6 s | **100% / 35.8 m / 105.7 s** |
| **S4** | **100% / 39.0 m / 133.3 s** | 100% / 59.1 m / 210.3 s | 50.0% / 12.8 m / 41.0 s | 50.0% / 35.4 m / 103.8 s |
| **S5** | **100% / 46.9 m / 161.7 s** | 100% / 56.4 m / 201.9 s | 100% / 3.5 m / 19.9 s | 50.0% / 3.4 m / 13.0 s |
| **S6** | **100% / 32.0 m / 101.4 s** | 100% / 70.8 m / 250.8 s | 50.0% / 36.2 m / 122.8 s | 75.0% / 42.2 m / 131.7 s |

#### Temel Deneysel Bulgular

1. **Verimlilik Kazancı (Lifelong vs Full Remapping):** `Lifelong Semantic`, `Full Remapping` ile **aynı görev başarısına (%94.4)** ulaşırken 6 oturum boyunca **%39.5 daha az mesafe** (`236.28 m` vs `390.32 m`) ve **%40.2 daha az süre** (`820.67 s` vs `1372.01 s`) harcamıştır. Değişmeyen Oturum 2'de **2.21× daha kısa mesafe** ve **2.39× daha kısa süre** sağlanmıştır.
2. **Uyarlanabilirlik Kazancı (Lifelong vs Static Map):** `Static Map` hiç değişim algılamadığı (`0`) ve yeniden planlama yapmadığı (`0`) için **%65.3** başarıda kalmıştır.
3. **Semantik Bilginin Etkisi (Ablasyon):** `Lifelong (No Semantic)` dinamik engellerden kaçınabilse de (Oturum 3 `%100`), semantik nesne yeniden tanıma olmadığı için Oturum 4 (taşınan raf) ve Oturum 5'te (kayıp hedef) **%50** başarısızlık yaşamıştır.
4. **Konumlandırma Kararlılığı:** `Lifelong Semantic` tüm 6 oturum boyunca konumlandırma RMSE hatasını **7.7 – 10.7 cm** bandında (ortalama `9.3 cm`) tutmuştur.

### 8.4. Örnek Çıktılar ve Görseller

#### 4 Mod Karşılaştırma Grafikleri

![Oturum Bazlı Metrik Karşılaştırması](assets/comparison_sessions_metrics.png)

![Konumlandırma Hatası ve Genel Verimlilik Özeti](assets/comparison_localization_and_summary.png)

#### Robotun Sensörlerinden Ürettiği 2B Harita ve Oturumlar Arası Değişim Örnekleri

| Oturum 2 — Aynı Ortam (`0` Yanlış `NEW_OBSTACLE`) | Oturum 3 — Kapalı Geçiş ve Alternatif Rota |
| :---: | :---: |
| ![Oturum 2 Haritası](assets/session_2_zero_false_change.png) | ![Oturum 3 Haritası](assets/session_3_blocked_passage.png) |

| Oturum 4 — Taşınan Raf (`Shelf_C`) ve Semantik Güncelleme | Oturum 6 — Tekrarlanan Ortam ve Harita Yeniden Kullanımı |
| :---: | :---: |
| ![Oturum 4 Haritası](assets/session_4_relocated_shelf.png) | ![Oturum 6 Haritası](assets/session_6_recurring_env.png) |

> Tüm 24 oturuma ait tam çözünürlüklü 2B sensör haritaları `results/maps/` klasöründe yer almaktadır.

### 8.5. Sistemin Teknik Sınırlamaları

1. **Yerel Scan Matching Penceresi:** Konumlandırma, tam küresel döngü kapanışı (pose-graph optimization) yerine yerel korelatif scan matching (`±0.16 m`, `±0.08 rad`) kullanır. Dar köşelerde yüksek fiziksel kayma yaşandığında (ör. `Full Remapping` Oturum 5'te gözlemlenen `0.94 m` RMSE) yerel pencere tek adımda toparlayamayabilir; bu durumda Active Localization devreye girer.
2. **2B Düzlemsel Haritalama:** LiDAR tek düzlemde (`z = 0.24 m`) tarama yaptığından farklı yüksekliklerdeki çıkıntılar 3B olarak modellenmez.
3. **Simüle Edilmiş Semantik Algılama:** Nesne sınıfı, rengi ve boyutu derin öğrenme yerine Webots `Camera Recognition` üzerinden (simülatör ID'si kullanılmadan) alınır.
4. **Bilinen Yapısal Referans Kolonları:** Active Localization kurtarma manevrası, binadaki 4 sabit yapısal kolonun (`LANDMARK_1..4`) kalıcı referans olduğu varsayımına dayanır.
5. **Klasik 2B A* ve Kinodinamik Kısıtlar:** Planlama şişirilmiş 2B ızgarada yapılır; dar kapı geçişlerinde diferansiyel sürüş kontrolcüsü ek düzeltme veya yeniden planlama gerektirebilir.

---

## 09. Yol Haritası ve Düzenli İlerleme Günlüğü

### Proje Yol Haritası

- [x] **Faz 1 — Altyapı ve 3B Sanal Bina:** Webots R2027a ortamı, diferansiyel servis robotu, sensörler ve `scenario_supervisor` kurulumu
- [x] **Faz 2 — Çekirdek SLAM ve Harita Mimarisi:** Odometri + Scan Matching + Active Localization, 3 katmanlı harita (Static/Dynamic/Semantic) ve `.npz`/`.json` kalıcılığı
- [x] **Faz 3 — Değişim Algılama, Veri Eşleştirme ve Görev Yönetimi:** `Shelf_A`/`Shelf_B` lookalike koruması, yeni keşif vs gerçek değişim ayrımı, A* yeniden planlama ve 5 durumlu hedef çözümleme
- [x] **Faz 4 — Görselleştirme, Kontrol Paneli ve Deneyler:** 3B ortam iyileştirmesi, Tkinter manuel sunum paneli, canlı 2B harita/kamera, 4 mod × 6 oturum deneyleri ve 8/8 `pytest` doğrulaması
- [x] **Faz 5 — GitHub Depo Standardizasyonu:** Akademik klasör yapısı (`src/`, `simulation/`, `docs/`, `results/`, `assets/`, `references/`, `cv/`), README ve kaynakça düzenlemesi
- [ ] **Faz 6 — Ekip Teslimatı ve Sunum Hazırlığı:** 5 ekip üyesinin bilgilerinin ve `cv/` PDF'lerinin eklenmesi, final raporunun (`docs/rapor_taslagi.md`) ve sunum slaytlarının tamamlanması

### Düzenli İlerleme Günlüğü

| Tarih | Hafta | Sorumlu Üye(ler) | Yapılan Çalışmalar ve Alınan Kararlar | Durum |
| :--- | :---: | :--- | :--- | :---: |
| 22.11.2026 | Hafta 1 | Tüm Ekip | Proje kapsamının belirlenmesi, Lifelong/Semantic SLAM literatür taraması (10 temel kaynak), 5 kişilik görev dağılımı ve GitHub deposunun açılması. | ✅ Tamamlandı |
| 29.11.2026 | Hafta 2 | Emrecan Kutlu, Üye 2 | Webots R2027a üzerinde `14m × 10m` 3B sanal binanın (odalar, kapılar, raflar, barikatlar, referans kolonları) ve 360° LiDAR + IMU + kamera donanımlı diferansiyel robotun modellenmesi. | ✅ Tamamlandı |
| 06.12.2026 | Hafta 3 | Üye 2, Üye 3 | Tekerlek odometrisi + IMU + yerel korelatif scan matching (`localization.py`), Static/Dynamic 2 katmanlı log-odds ızgarası (`mapping.py`) ve NPZ/JSON kalıcılığının geliştirilmesi. | ✅ Tamamlandı |
| 13.12.2026 | Hafta 4 | Üye 3, Üye 4 | Simülatör ID'si kullanmayan ağırlıklı veri eşleştirme (`data_association.py`), `Shelf_A`/`Shelf_B` lookalike koruması, şişirilmiş A* yeniden planlama (`navigation.py`) ve 5 durumlu hedef çözümleme (`task_manager.py`). | ✅ Tamamlandı |
| 20.12.2026 | Hafta 5 | Emrecan Kutlu, Üye 4, Üye 5 | 6 oturumluk `scenario_supervisor.py` entegrasyonu, `prior_state` ile yeni keşif / gerçek değişim ayrımı (Oturum 2'de `0` yanlış `NEW_OBSTACLE`), 3B sahne görsel iyileştirmesi ve 4 mod × 6 oturum (24 simülasyon) deneylerinin koşturulması. | ✅ Tamamlandı |
| 27.12.2026 | Hafta 6 | Üye 5, Tüm Ekip | Manuel oturum seçimli Tkinter sunum paneli (`control_panel.py`), canlı 2B sensör haritası + ön kamera entegrasyonu, 8/8 `pytest` doğrulaması, akademik klasör düzeni (`src/`, `simulation/`, `docs/`, `assets/`, `references/`, `cv/`) ve 10 maddelik README'nin tamamlanması. | ✅ Tamamlandı |
| `[Sunum Tarihi]` | Hafta 7 | Tüm Ekip | Kalan ekip üyelerinin kişisel bilgileri ile `cv/` PDF dosyalarının eklenmesi, final raporunun (`docs/rapor_taslagi.md`) son kontrolü ve canlı Webots sunum provası. | ⏳ Planlandı |

---

## 10. Araştırma Kaynakları ve Referanslar

Aşağıdaki kaynakların projedeki modüllerle detaylı eşleştirmesi için [`references/references.md`](references/references.md), LaTeX/BibTeX kayıtları için [`references/references.bib`](references/references.bib) dosyalarına bakabilirsiniz.

1. **Cadena, C., Carlone, L., Carrillo, H., Latif, Y., Scaramuzza, D., Neira, J., Reid, I., & Leonard, J. J. (2016).** *Past, Present, and Future of Simultaneous Localization and Mapping: Toward the Robust-Perception Age.* IEEE Transactions on Robotics, 32(6), 1309–1332.
2. **Tipaldi, G. D., Meyer-Delius, D., & Burgard, W. (2013).** *Lifelong localization in changing environments.* The International Journal of Robotics Research (IJRR), 32(13), 1662–1678.
3. **Meyer-Delius, D., Beinhofer, M., & Burgard, W. (2012).** *Occupancy Grid Models for Robot Mapping in Changing Environments.* Proceedings of the AAAI Conference on Artificial Intelligence (ve ilgili *Dynamic Occupancy Grids*, IEEE/RSJ IROS 2012).
4. **Walcott-Bryant, A., Kaess, M., Johannsson, H., & Leonard, J. J. (2012).** *Dynamic Pose Graph SLAM: Long-Term Mapping in Low Dynamic Environments.* IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 1871–1878.
5. **Bowman, S. L., Atanasov, N., Daniilidis, K., & Pappas, G. J. (2017).** *Probabilistic Data Association for Semantic SLAM.* IEEE International Conference on Robotics and Automation (ICRA), 1722–1729.
6. **Burgard, W., Fox, D., & Thrun, S. (1997).** *Active Mobile Robot Localization.* Proceedings of the 15th International Joint Conference on Artificial Intelligence (IJCAI), 1346–1352.
7. **Olson, E. (2009).** *Real-Time Correlative Scan Matching.* IEEE International Conference on Robotics and Automation (ICRA), 4387–4393.
8. **Elfes, A. (1989).** *Using Occupancy Grids for Mobile Robot Perception and Navigation.* IEEE Computer, 22(6), 46–57.
9. **Hart, P. E., Nilsson, N. J., & Raphael, B. (1968).** *A Formal Basis for the Heuristic Determination of Minimum Cost Paths.* IEEE Transactions on Systems Science and Cybernetics, 4(2), 100–107.
10. **Thrun, S., Burgard, W., & Fox, D. (2005).** *Probabilistic Robotics.* MIT Press.
