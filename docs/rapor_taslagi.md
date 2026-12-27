# Proje Raporu Taslağı

> **Not:** Bu dosya, ders teslimi için 5 kişilik proje ekibinin kolayca düzenleyebileceği Türkçe akademik rapor taslağıdır. Köşeli parantez (`[...]`) içindeki alanlar ekip tarafından doldurulacaktır.

---

## Kapak Bilgileri

- **Üniversite / Fakülte / Bölüm:** *[Üniversite / Bilgisayar Mühendisliği Bölümü]*
- **Ders Adı / Kodu:** *[Robotik Dersi / Ders Kodu]*
- **Proje Adı:** Webots – Lifelong Semantic SLAM ve Uyarlanabilir Servis Robotu Navigasyonu
- **Konu Numarası:** *[Konu Numarası]*
- **Öğretim Üyesi:** *[Öğretim Üyesi Adı]*
- **Teslim Tarihi:** *[GG.AA.YYYY]*

### Grup Üyeleri

| # | Ad Soyad | Öğrenci No | Sorumlu Olduğu Modül / Katkı |
| :---: | :--- | :--- | :--- |
| 1 | Emrecan Kutlu | 032390027 | Proje Koordinasyonu, 3B Webots Ortamı & Supervisor (`lifelong_building.wbt`, `scenario_supervisor.py`, `sessions.json`) |
| 2 | *[Üye 2 Ad Soyad]* | *[Öğrenci No]* | Konumlandırma (SLAM) & 3 Katmanlı Doluluk Haritası (`localization.py`, `mapping.py`, Active Localization) |
| 3 | *[Üye 3 Ad Soyad]* | *[Öğrenci No]* | Semantik Haritalama & Veri Eşleştirme (`semantic_map.py`, `data_association.py`, Lookalike Koruması) |
| 4 | *[Üye 4 Ad Soyad]* | *[Öğrenci No]* | Değişim Algılama, A* Navigasyon & Görev Yönetimi (`change_detection.py`, `navigation.py`, `task_manager.py`, `service_robot.py`) |
| 5 | *[Üye 5 Ad Soyad]* | *[Öğrenci No]* | Sunum Kontrol Paneli, 2B Görselleştirme, Deneyler & Test (`control_panel.py`, `visualization.py`, `run_experiments.py`, `tests/`) |

---

## 1. Özet

Bu çalışmada, zaman içinde değişen iç mekânlarda (kapanan/açılan kapılar, taşınan raflar, geçici koridor engelleri ve kayıp hedefler) birden fazla görev oturumu boyunca çalışan bir servis robotu için **Webots R2027a** ve **Python** tabanlı bütünleşik bir **Lifelong Semantic SLAM ve Uyarlanabilir Navigasyon** sistemi geliştirilmiştir. Üç katmanlı harita mimarisi (Static, Dynamic, Semantic), korelatif tarama eşleştirmeli konumlandırma, aktif konumlandırma, ağırlıklı veri eşleştirme ve 5 durumlu hedef çözümleme mantığı 6 oturum ve 4 karşılaştırmalı çalışma modu (toplam 24 tam fizik simülasyonu) üzerinde değerlendirilmiştir. Önerilen **Lifelong Semantic** yaklaşımı, **Full Remapping** ile aynı görev başarısını (**%94.4**) yakalarken toplam mesafeyi **%39.5** (`236.28 m` vs `390.32 m`), toplam süreyi **%40.2** (`820.67 s` vs `1372.01 s`) azaltmış ve **Static Map** yaklaşımına (`%65.3`) kıyasla **+29.1 puan** görev başarısı artışı sağlamıştır.

---

## 2. Giriş ve Problem Tanımı

*[Projenin motivasyonu, iç mekân servis robotlarının değişen çevrelerde karşılaştığı "statik haritaya aşırı güven" vs "her seferinde yeniden haritalama maliyeti" ikilemi ve temel araştırma sorusu — erişilemeyen hedef ile taşınan hedefin ayrılması — burada detaylandırılır.]*

---

## 3. Yöntem ve Sistem Mimarisi

Ayrıntılı mimari diyagramlar ve modül sorumlulukları için [`docs/system_architecture.md`](system_architecture.md) dosyasına bakınız.

### 3.1. Sanal Bina ve Robot Sensör Modeli
- `14.0 m × 10.0 m` bina: Başlangıç Alanı, Ana Koridor, Alternatif Geçiş Koridoru, Depo Odası A, Ofis/Servis Odası, Depo Odası B, 3 sürgülü kapı, 2 geçici koridor engeli, 4 kalıcı referans kolonu (`LANDMARK_1..4`), benzer çift raf (`Shelf_A` / `Shelf_B`), taşınan raf (`Shelf_C`) ve hedef kasa (`Target_Crate`).
- Diferansiyel sürüşlü servis robotu: 360° LiDAR (`180` ışın, `6.0 m`), tekerlek enkoderleri, IMU + Gyro, oklüzyonlu Kamera Tanıma (`occlusion 1`, `getId()` kullanılmadan).

### 3.2. Üç Katmanlı Harita, Değişim Algılama ve Veri Eşleştirme
- **Static Map**, **Dynamic Occupancy Map** ve **Semantic Map** ayrımı.
- `prior_state` dondurulmuş harita referansı ile **yeni keşfedilen alan** ve **gerçek çevresel değişim** ayrımı (Oturum 2'de 0 yanlış `NEW_OBSTACLE`).
- Ağırlıklı benzerlik puanı + belirsizlik marjı ile `Shelf_A` / `Shelf_B` yanlış eşleştirme koruması.

### 3.3. Hedef Çözümleme ve Navigasyon
- Şişirilmiş 2B A* planlama + dinamik yeniden planlama.
- `SUCCESS`, `PATH_BLOCKED`, `TARGET_RELOCATED`, `TARGET_NOT_FOUND`, `TARGET_UNVERIFIED` karar mantığı.

---

## 4. Deney Düzeneği ve Sonuçlar

6 oturum × 4 çalışma modu (`Lifelong Semantic`, `Full Remapping`, `Static Map`, `Lifelong No-Semantic`) üzerinde elde edilen ham sonuçlar `results/*_metrics.csv` dosyalarında, özet karşılaştırma tabloları ve gömülü grafikler [`README.md`](../README.md) Bölüm 08'de ve `assets/` klasöründe yer almaktadır.

- Karşılaştırma grafikleri: `assets/comparison_sessions_metrics.png`, `assets/comparison_localization_and_summary.png`
- Seçili oturum 2B sensör haritaları: `assets/session_2_zero_false_change.png`, `assets/session_3_blocked_passage.png`, `assets/session_4_relocated_shelf.png`, `assets/session_6_recurring_env.png`

---

## 5. Tartışma, Teknik Sınırlamalar ve Gelecek Çalışmalar

*[Yerel scan matching penceresi, 2B düzlemsel LiDAR varsayımı, simüle edilmiş semantik algılama, sabit referans kolonları ve klasik A* kinodinamik kısıtları üzerine değerlendirmeler.]*

---

## 6. Sonuç

*[Ekip tarafından genel değerlendirme ve öğrenilen dersler eklenebilir.]*

---

## 7. Kaynakça

Tüm doğrulanmış kaynaklar [`references/references.md`](../references/references.md) ve [`references/references.bib`](../references/references.bib) dosyalarında yer almaktadır.
