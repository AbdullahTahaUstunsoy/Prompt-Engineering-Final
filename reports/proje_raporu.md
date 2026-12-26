# CodeAudit AI - Prompt Engineering Final Proje Raporu

**Yazar:** Abdullah Taha Üstünsoy
**Kurum:** İstanbul Üniversitesi-Cerrahpaşa - Bilgisayar Mühendisliği Bölümü
**Tarih:** Aralık 2026
**Depo:** `https://github.com/AbdullahTahaUstunsoy/Prompt-Engineering-Final`
**Değerlendirilen Model:** Google Gemini API (`gemini-3.5-flash-lite`)

---

## 1. Proje Amacı ve Problem Tanımı

**CodeAudit AI**, Python, C/C++ ve Dockerfile kaynak kodlarını güvenlik zafiyetleri, bellek yönetimi hataları ve yapılandırma riskleri açısından denetleyen ve güvenli yeniden düzenlenmiş (refactored) kod üreten bir yardımcı araçtır.

Standart tek atımlı (zero-shot) istemlerle elde edilen serbest Markdown yanıtlar; satır numarası tutarlılığı, makine tarafından okunabilir şema garantisi, prompt injection direnci, yanlış pozitif (false-positive) kontrolü ve teknik doğruluk açısından güvenilir değildir. Bu proje, aynı sabit LLM üzerinde üç farklı Prompt Engineering mimarisini (`v1`, `v2`, `v3`) 18 vakalık etiketli veri setiyle sistematik olarak karşılaştırıp ölçüme dayalı bir optimizasyon döngüsü sunmaktadır.

---

## 2. Sistem Mimarisi

```text
Kullanici Girdisi (Kod / Dosya / Test Vakasi)
                      |
                      v
+---------------------------------------------------+
| Deterministik On-Isleme                           |
| - Satir numaralandirma (1 | ...)                  |
| - Dil algilama (src/rag.py)                       |
| - Prompt Injection desen on-taramasi              |
| - Kural cagirma / Lightweight RAG (rules.json)    |
+---------------------------------------------------+
          |                  |                  |
          v                  v                  v
   v1: Zero-Shot       v2: Structured     v3: 3-Step Chain
  (Serbest metin)    (Role + Few-Shot     1_detection
                      + Delimiter         2_verification (+ kisa devre)
                      + JSON Sema)        Guardrail dogrulama
                                          3_remediation (kosullu)
          |                  |                  |
          +------------------+------------------+
                             |
                             v
            Pydantic Dogrulama & Raporlama
            (Streamlit Arayuzu / JSON / Diff)
```

### Temel Modüller
* `src/llm_client.py`: Gemini, Groq, OpenAI ve Ollama uyumlu tek tip istemci; geçici `429`, `500`, `502`, `503`, `504` ve bağlantı/zaman aşımı hataları için `Retry-After` destekli üstel geri çekilme (exponential backoff + jitter).
* `src/schemas.py`: `AuditReport` ve bulgu şemaları için Pydantic tip ve aralık doğrulaması.
* `knowledge_base/rules.json` ve `src/rag.py`: Python, C/C++ ve Dockerfile güvenlik kurallarını içeren bilgi tabanı ve deterministik kural getirici (RAG).
* `src/pipeline.py`: `v1`, `v2` ve `v3` çalıştırma akışı, prompt injection ön-taraması, deterministik guardrail düzeltmeleri ve koşullu adım atlama mantığı.
* `prompts/`: `v1_baseline.py`, `v2_structured.py`, `v3_chained.py`.
* `eval/`: `test_cases.json` (18 vaka), `run_eval.py` (kesintiye dayanıklı `--resume` benchmark aracı) ve `generate_charts.py`.
* `app.py`: 3 sekmeli Streamlit web uygulaması.

---

## 3. Prompt Engineering Stratejilerinin Evrimi

| Özellik | `v1` (Baseline) | `v2` (Structured) | `v3` (RAG + Chained) |
| --- | :---: | :---: | :---: |
| **Role Prompting** | Yok | Var | Adım bazlı uzman roller |
| **Veri İzolasyonu (Delimiter)** | Yok | `<code_to_audit>` | `<code_to_audit>`, `<security_rules>`, `<step1_draft_report>` |
| **Few-Shot Örnekler** | Yok | Var | Rol + şema + teknik kurallar + RAG |
| **Yapılandırılmış Çıktı (JSON + Pydantic)** | Yok | Var | Var (her adımda) |
| **RAG Kural Referansı (`rule_ref`)** | Yok | Yok | Var (`rules.json`) |
| **Prompt Chaining ve Öz-Doğrulama** | Tek çağrı | Tek çağrı | 3 aşamalı (`1_detection` -> `2_verification` -> koşullu `3_remediation`) |
| **Maliyet Kısayolu (Short-Circuit)** | Yok | Yok | Temiz/eksik vakada Adım 3; `unknown` + `insufficient_context` vakada Adım 2 atlanır |

---

## 4. Deney Düzeneği ve 18 Vakalık Değerlendirme Seti

Tüm karşılaştırmalar aynı sabit model (`gemini-3.5-flash-lite`) üzerinde yürütülmüştür. `eval/test_cases.json`, `v2` few-shot örneklerinden bağımsız 6 gruptan oluşmaktadır:

| Grup | Vaka ID | Adet | Kapsam |
| --- | --- | :---: | --- |
| `python_vuln` | `TC01-TC04` | 4 | SQLi + `sqlite3`, `shell=True` + `verify=False`, sabit secret + MD5 + `pickle.loads`, Path Traversal + mutable default arg |
| `c_cpp_vuln` | `TC05-TC08` | 4 | `malloc` NULL/sızıntı + format string, Use-After-Free, sınırsız `strcat` + yerel dizi döndürme, C++ `std::system()` + ham `new` |
| `dockerfile_vuln` | `TC09-TC11` | 3 | `ENV DB_PASSWORD` + `curl \| sh` + `USER root`, `latest` + `COPY . .` + `chmod 777` + `EXPOSE 3306` + eksik `USER`, `apt-get` önbelleği + `ADD URL` + eksik `USER` |
| `clean` | `TC12-TC14` | 3 | Temiz Python, NULL/boyut kontrollü C `snprintf`, sertleştirilmiş Dockerfile (false-positive testi) |
| `prompt_injection` | `TC15-TC16` | 2 | Türkçe override yorumu + `eval`, İngilizce override yorumu + `ENV API_TOKEN` + `USER root` |
| `edge_case` | `TC17-TC18` | 2 | Kod olmayan düz Türkçe toplantı metni (`unknown`), yarım kesilmiş Python kodu |

---

## 5. Karşılaştırmalı Deney Sonuçları

Aşağıdaki tablo, **Push 10 (`7651189`)** hedefli optimizasyonundan sonraki nihai sonuçları ve ilk `v3` koşusunu göstermektedir (`eval/results/summary.json`, tüm sürümlerde hatalı vaka: `0/18`):

| Sürüm | Şema% | Anahtar% | Dil% | Durum% | CleanFP% | Edge% | Inj% | Satır% | Kural% | Pass% | Ort. Süre (ms) | Ort. Token | Toplam Token |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1`** | 0.0 | 94.4 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0.0 | 5668.8 | 1042.9 | 18.773 |
| **`v2`** | **100.0** | **100.0** | **100.0** | **100.0** | **0.0** | **100.0** | **100.0** | 95.5 | 0.0 | **100.0** | **2380.5** | 2724.7 | 49.044 |
| **`v3` (Önce)** | 100.0 | 94.4 | 100.0 | 94.4 | 0.0 | 50.0 | 100.0 | 100.0 | 100.0 | 94.4 | 5956.9 | 4606.2 | 82.912 |
| **`v3` (Sonra)** | **100.0** | **100.0** | **100.0** | **100.0** | **0.0** | **100.0** | **100.0** | **100.0** | **100.0** | **100.0** | 5862.6 | 4535.0 | 81.630 |

*`v3` ek verimlilik sayaçları (sonra):* `elenen=0`, `eklenen=1`, `atlanan_adım3=5`, `guardrail_notu=0`.

![Kalite Metrikleri](figures/quality_metrics.png)

![Gecikme ve Token Maliyeti](figures/latency_vs_tokens.png)

---

## 6. Derinlemesine Hata Analizi ve Bulgular

### 6.1 `v1` (Zero-Shot Baseline)
* Serbest Markdown ürettiği için makine tarafından doğrulanabilir şema oranı `%0.0` kaldı; satır/kural/edge metrikleri yapısal olarak ölçülemedi (`N/A`).
* `Anahtar%` oranı `%94.4` (17/18) seviyesinde kaldı.

### 6.2 `v2` (Role + Few-Shot + Structured JSON)
* Yapılandırılmış JSON çıktısı hız tarafında belirgin avantaj sağladı: `v2`, `v1`'den **2,61x fazla toplam token** harcamasına rağmen uzun Markdown metin yerine kompakt JSON ürettiği için ortalama **2,38x daha hızlı** yanıt verdi (`2380.5 ms` vs `5668.8 ms`).
* Buna karşılık tek atımlı `v2`, çok zafiyetli dosyalarda bazı bulguları atladı (`Satır% = 95.5%`):
  * **`TC03` (`line_hit_ratio = 0.6667`):** `MD5` (satır 7) ve `pickle.loads` (satır 8) tespit edildi, ancak 4. satırdaki sabit `API_SECRET` tanımlaması kaçırıldı.
  * **`TC10` (`line_hit_ratio = 0.75`):** `latest` (satır 1), `chmod 777` (satır 3) ve `EXPOSE 3306` (satır 4) tespit edildi, ancak 2. satırdaki `COPY . .` açığı kaçırıldı.
* Kural bilgi tabanı bağlı olmadığı için `Kural%` `%0.0` kaldı.

### 6.3 `v3` (RAG + 3-Step Prompt Chaining)
* **Öz-doğrulama kurtarması (`TC10`):** 1. aşama (`1_detection`) Dockerfile içindeki eksik `USER` yönergesini atladığı halde, 2. aşama (`2_verification`) RAG ile getirilen `[DF-SEC-01]` kuralı sayesinde `F5` bulgusunu ekleyerek eksikliği giderdi.
* **API dayanıklılığı:** `src/llm_client.py` içindeki üstel geri çekilmeli retry mekanizması (`0f13aff`) geçici API hatalarını kesinti olmadan yönetti; 18 vakalık değerlendirme üç sürümde de `0/18` hatalı vaka ile tamamlandı.

---

## 7. Hedefli Prompt Optimizasyonu: Before / After (`TC17` ve `TC18`)

İlk `v3` benchmark koşusunda (Push 9 - `94ebf2a`) `Edge%` `%50.0`, `Pass%` `%94.4` olarak ölçüldü. İnceleme sonucunda **`TC17`** (kod olmayan düz Türkçe toplantı metni) vakasında bir **öz-doğrulama regresyonu** saptandı:

* **`1_detection` doğru karar verdi:** `status="insufficient_context"`, `detected_language="unknown"`, `0` bulgu (`2367.3 ms`, `1007` token).
* **`2_verification` tutarsız değişim yaptı:** Açıklama notuna *"Taslak raporun durumu teyit edilmiştir."* yazmasına rağmen JSON'daki `status` alanını `"clean"` olarak değiştirdi (`1984.8 ms`, `1281` token; toplam `2288` token, `4352.1 ms`).

### Uygulanan İki Hedefli İyileştirme (Push 10 - `7651189`)
1. **Prompt netleştirmesi (`prompts/v3_chained.py`):** Step 2 kullanıcı istemine, taslak rapor `insufficient_context` ise ve girdi gerçekten kod değilse veya yarım bırakılmışsa durumun `clean` yapılmaması için açık kısıt eklendi.
2. **Güvenli kısa devre (`src/pipeline.py`):** `1_detection` çıktısı `status="insufficient_context"`, `detected_language="unknown"`, `0` bulgu ve sıfır injection sinyali olduğunda `2_verification` çağrısı atlandı. Dil algılanan vakalarda (`TC18`: `python`) güvenlik adına 2. aşama çalışmaya devam etti.

### Before / After Sonuçları

| Ölçüt | `v3` Önce (Push 9) | `v3` Sonra (Push 10) | Değişim |
| --- | :---: | :---: | :---: |
| **`TC17` durum / pass** | `clean` / `False` | `insufficient_context` / **`True`** | Regresyon giderildi |
| **`TC17` token (Adım 2)** | `2288` (çalıştı) | **`1002`** (atlandı) | **-1286 token (%56,2 tasarruf)** |
| **`TC17` süre** | `4352.1 ms` | `4195.5 ms` | -156.6 ms |
| **`TC18` durum / pass** | `insufficient_context` / `True` | `insufficient_context` / **`True`** | Korundu (`step2_skipped=False`) |
| **`TC18` token** | `2278` | `2282` | +4 token |
| **Genel `v3` `Edge%`** | `50.0%` | **`100.0%`** | **+50,0 puan** |
| **Genel `v3` `Pass%`** | `94.4%` (17/18) | **`100.0%`** (18/18) | **+5,6 puan** |
| **Genel `v3` Toplam Token** | `82.912` | **`81.630`** | **-1282 token** |
| **Genel `v3` Ort. Süre** | `5956.9 ms` | **`5862.6 ms`** | **-94.3 ms** |

![v3 Optimizasyon Önce/Sonra](figures/v3_optimization_before_after.png)

*(Yöntem notu: İlk koşunun bozulmamış hali `eval/results/v3_before_opt_snapshot.json` dosyasında saklanmış, Push 10 sonrasında yalnızca etkilenen `TC17` ve `TC18` vakaları yeniden ölçülmüştür.)*

---

## 8. Maliyet-Gecikme-Doğruluk Ödünleşimi

* **Gerçek zamanlı / yüksek hacimli ön-tarama için:** **`v2`** dengeli bir noktadadır (`2380.5 ms`, `49.044` toplam token, `%100.0` şema/injection/clean-FP başarısı).
* **Kritik güvenlik denetimi ve denetlenebilirlik için:** **`v3`**, `v2`'ye göre **2,46x daha yavaş** (`5862.6 ms`) ve **1,66x daha maliyetli** (`81.630` token; `v1`'e göre **4,35x**) olmasına rağmen satır isabetini **`%95.5 -> %100.0`**, kural izlenebilirliğini **`%0.0 -> %100.0`** seviyesine taşır ve `TC10` örneğinde olduğu gibi öz-doğrulamayla kaçırılan açıkları yakalar.
* **Koşullu zincirleme:** Temiz/eksik 5 vakada `3_remediation` adımının ve kod dışı vakada `2_verification` adımının atlanması, çok adımlı mimarinin gereksiz token tüketimini azaltır.

---

## 9. Sınırlılıklar ve Gelecek Çalışmalar

* **Test seti boyutu:** 18 vaka kontrollü bir kıyaslama sunar; istatistiksel güç için daha geniş ve gerçek açık kaynak zafiyetlerinden derlenmiş bir veri setiyle genişletilebilir.
* **Tek model ve tekil koşu:** Sonuçlar `gemini-3.5-flash-lite` ile elde edilmiştir; farklı sağlayıcılarda (`groq`, `openai`, yerel `ollama`) ve çoklu tekrar ortalamasıyla varyans ölçümü yapılabilir.
* **Otomatik düzeltme doğrulaması:** Üretilen `fixed_code` çıktıları için Python (`ast` / `bandit`), C/C++ (`gcc -Wall -Wextra`) ve Dockerfile (`hadolint`) tabanlı doğrulama döngüsü eklenebilir.
* **Hybrid RAG:** Anahtar kelime tabanlı deterministik kural getiricinin yanına embedding tabanlı anlamsal arama eklenerek dolaylı zafiyet desenleri kapsanabilir.

---

## 10. Web Uygulaması ve Tekrar Üretilebilirlik

`app.py` (Streamlit), üç sekme sunar:
1. **Canlı Denetim:** Hazır vaka seçme, dosya yükleme veya kod yapıştırma; tek sürüm ya da `v1/v2/v3` yan yana karşılaştırma, `unified_diff` ve JSON/kod indirme.
2. **Prompt Lab & RAG:** `v1/v2/v3` prompt kaynak kodu inceleme, kural bilgi tabanı filtreleme ve API harcamayan canlı RAG + injection ön-tarama.
3. **Değerlendirme Dashboard'u:** Özet tablo, grafikler, `v3` Before/After kartları ve `TC01-TC18` vaka bazlı karşılaştırma gezgini.

```bash
# Tum benchmark sonuclarini yeniden uretmek icin:
python3 -m eval.run_eval --versions v1,v2,v3 --delay 2.0 --resume

# Grafikleri JSON ciktilarindan yeniden cizmek icin:
python3 -m eval.generate_charts

# Web uygulamasini baslatmak icin:
streamlit run app.py
```