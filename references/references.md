# Araştırma Kaynakları ve Referanslar

Bu belge, **Webots – Lifelong Semantic SLAM ve Uyarlanabilir Servis Robotu Navigasyonu** projesinin teorik temelini oluşturan doğrulanmış akademik kaynakları ve her bir kaynağın proje mimarisindeki karşılığını özetlemektedir. Makine tarafından okunabilir BibTeX kayıtları için [`references.bib`](references.bib) dosyasına bakabilirsiniz.

---

## Temel Akademik Kaynaklar

### 1. Robust & Lifelong SLAM Genel Çerçevesi
- **Cadena, C., Carlone, L., Carrillo, H., Latif, Y., Scaramuzza, D., Neira, J., Reid, I., & Leonard, J. J. (2016).** *Past, Present, and Future of Simultaneous Localization and Mapping: Toward the Robust-Perception Age.* IEEE Transactions on Robotics, 32(6), 1309–1332.
- **Projeye Katkısı:** Uzun ömürlü (lifelong) ve anlamsal (semantic) SLAM sistemlerinin temel gereksinimleri, algı belirsizliği yönetimi ve harita temsili yaklaşımları için kavramsal çerçeve sunar.

### 2. Değişen Ortamlarda Uzun Ömürlü Konumlandırma (Lifelong Localization)
- **Tipaldi, G. D., Meyer-Delius, D., & Burgard, W. (2013).** *Lifelong localization in changing environments.* The International Journal of Robotics Research (IJRR), 32(13), 1662–1678.
- **Projeye Katkısı:** Kalıcı yapılarla zaman içinde değişen nesnelerin ayrıştırılarak uzun dönemli konumlandırma kararlılığının korunması yaklaşımı `src/mapping.py` (Static vs Dynamic katman kilitleme) ve `src/localization.py` tasarımına ilham vermiştir.

### 3. Dinamik Doluluk Izgarası Modellemesi (Dynamic Occupancy Grids)
- **Meyer-Delius, D., Beinhofer, M., & Burgard, W. (2012).** *Occupancy Grid Models for Robot Mapping in Changing Environments.* Proceedings of the AAAI Conference on Artificial Intelligence (ve ilgili *Dynamic Occupancy Grids*, IEEE/RSJ IROS 2012).
- **Projeye Katkısı:** Statik duvarların korunurken geçici engel ve kapıların dinamik doluluk katmanında güncel gözlemlerle güncellenmesi ve oturumlar arası güven sönümlemesi (`begin_session` decay) mekanizmasının temelidir.

### 4. Düşük Dinamikli Ortamlarda Uzun Dönemli Haritalama ve Değişim Algılama
- **Walcott-Bryant, A., Kaess, M., Johannsson, H., & Leonard, J. J. (2012).** *Dynamic Pose Graph SLAM: Long-Term Mapping in Low Dynamic Environments.* IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 1871–1878.
- **Projeye Katkısı:** Haftalar boyunca yarı-statik (low-dynamic) biçimde değişen depo/ofis ortamlarında (raf taşınması, kapı durumu değişimi) haritanın sıfırdan kurulmak yerine değişen bölgelerin güncellenmesi yaklaşımını destekler (`src/change_detection.py`).

### 5. Semantik SLAM için Olasılıksal Veri Eşleştirme (Data Association)
- **Bowman, S. L., Atanasov, N., Daniilidis, K., & Pappas, G. J. (2017).** *Probabilistic Data Association for Semantic SLAM.* IEEE International Conference on Robotics and Automation (ICRA), 1722–1729.
- **Projeye Katkısı:** Nesne kimliği doğrudan bilinmediğinde sınıf, görünüm ve konum özellikleriyle nesne-harita eşleştirmesi yapma ve benzer nesnelerde (*lookalike*: `Shelf_A` vs `Shelf_B`) yanlış eşleştirmeden kaçınma prensibi `src/data_association.py` modülünde ağırlıklı benzerlik ve belirsizlik marjı ile uyarlanmıştır.

### 6. Aktif Konumlandırma (Active Localization)
- **Burgard, W., Fox, D., & Thrun, S. (1997).** *Active Mobile Robot Localization.* Proceedings of the 15th International Joint Conference on Artificial Intelligence (IJCAI), 1346–1352.
- **Projeye Katkısı:** Robotun konum belirsizliği eşiği aştığında (`confidence < 0.60`) pasif kalmak yerine 360° aktif tarama yapması ve en yakın kalıcı referans kolonuna (`LANDMARK_1..4`) yönelerek belirsizliği azaltması davranışına temel oluşturur (`src/localization.py`, `simulation/controllers/service_robot/service_robot.py`).

### 7. Gerçek Zamanlı Korelatif Tarama Eşleştirme (Correlative Scan Matching)
- **Olson, E. (2009).** *Real-Time Correlative Scan Matching.* IEEE International Conference on Robotics and Automation (ICRA), 4387–4393.
- **Projeye Katkısı:** `src/localization.py` içindeki yerel ızgara aramalı (`±0.16 m`, `±0.08 rad`) LiDAR tarama-harita eşleştirme düzeltmesinin algoritmik temelidir.

### 8. Doluluk Izgarası Haritalaması (Occupancy Grid Mapping)
- **Elfes, A. (1989).** *Using Occupancy Grids for Mobile Robot Perception and Navigation.* IEEE Computer, 22(6), 46–57.
- **Projeye Katkısı:** Log-odds tabanlı olasılıksal doluluk ızgarası, bilinmeyen/boş/dolu hücre temsili ve Bresenham ışın takibiyle boş uzay güncellemesi (`src/mapping.py`) bu klasik çalışmaya dayanır.

### 9. A* En Kısa Yol Planlaması
- **Hart, P. E., Nilsson, N. J., & Raphael, B. (1968).** *A Formal Basis for the Heuristic Determination of Minimum Cost Paths.* IEEE Transactions on Systems Science and Cybernetics, 4(2), 100–107.
- **Projeye Katkısı:** Robot yarıçapına göre şişirilmiş 2B maliyet ızgarası üzerinde Öklid sezgiselliği kullanan A* yol planlayıcı ve yeni engel algılandığında dinamik yeniden planlama mekanizması (`src/navigation.py`).

### 10. Olasılıksal Robotik Temel Başvuru Kaynağı
- **Thrun, S., Burgard, W., & Fox, D. (2005).** *Probabilistic Robotics.* MIT Press.
- **Projeye Katkısı:** Diferansiyel sürüş odometrisi, ters sensör modeli, log-odds güncellemesi ve belirsizlik altında konumlandırma/haritalama kuramlarının standart referans kaynağıdır.

---

## İnceleme / Ek Okuma Notları (Ekip Tarafından Genişletilebilir)

> *Grup üyeleri proje sürecinde inceledikleri ek makale, teknik doküman veya Webots kaynaklarını bu bölüme ekleyebilir.*
