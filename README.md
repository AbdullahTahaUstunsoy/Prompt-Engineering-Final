# CodeAudit AI

C/C++, Python ve Dockerfile kaynak kodlarını güvenlik açıkları, bellek hataları ve yapılandırma riskleri açısından denetleyen ve güvenli düzeltme önerileri üreten **Prompt Engineering** projesi.

> **Yazar:** Abdullah Taha Üstünsoy - İstanbul Üniversitesi-Cerrahpaşa, Bilgisayar Mühendisliği
> **Değerlendirilen Model:** Google Gemini API (`gemini-3.5-flash-lite`)
> **Rapor:** [`reports/proje_raporu.md`](reports/proje_raporu.md)

---

## Özellikler

* **3 Aşamalı Prompt Evrimi:**
  * **`v1` (Zero-Shot Baseline):** Temel istem, serbest Markdown çıktı.
  * **`v2` (Role + Few-Shot + Structured JSON):** Rol tanımlama, `<code_to_audit>` delimiter izolasyonu, few-shot örnekler ve Pydantic şema doğrulaması.
  * **`v3` (RAG + 3-Step Prompt Chaining):** 25 kurallı bilgi tabanı (`knowledge_base/rules.json`) ile RAG, *Tespit -> Öz-Doğrulama -> Koşullu Düzeltme* zinciri, deterministik guardrail ve `unknown` + `insufficient_context` için güvenli kısa devre.
* **Çoklu Sağlayıcı İstemcisi (`src/llm_client.py`):** Gemini, Groq, OpenAI ve Ollama desteği; `429/5xx` ve bağlantı hataları için `Retry-After` destekli üstel geri çekilmeli (exponential backoff) otomatik retry.
* **Tekrar Üretilebilir Değerlendirme:** 18 etiketli vakalık (`eval/test_cases.json`) kesintiye dayanıklı benchmark çalıştırıcı (`--resume`) ve otomatik grafik üretici.
* **3 Sekmeli Streamlit Web Uygulaması (`app.py`):** Canlı denetim (`v1/v2/v3` yan yana karşılaştırma ve `unified_diff`), Prompt Lab ve çevrimdışı RAG gezgini, değerlendirme dashboard'u.

---

## Özet Benchmark Sonuçları (18 Vaka)

| Sürüm | Şema% | Anahtar% | Dil% | Durum% | CleanFP% | Edge% | Inj% | Satır% | Kural% | Pass% | Ort. Süre (ms) | Ort. Token | Toplam Token |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1`** | 0.0 | 94.4 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0.0 | 5668.8 | 1042.9 | 18.773 |
| **`v2`** | **100.0** | **100.0** | **100.0** | **100.0** | **0.0** | **100.0** | **100.0** | 95.5 | 0.0 | **100.0** | **2380.5** | 2724.7 | 49.044 |
| **`v3` (Önce)** | 100.0 | 94.4 | 100.0 | 94.4 | 0.0 | 50.0 | 100.0 | 100.0 | 100.0 | 94.4 | 5956.9 | 4606.2 | 82.912 |
| **`v3` (Sonra)** | **100.0** | **100.0** | **100.0** | **100.0** | **0.0** | **100.0** | **100.0** | **100.0** | **100.0** | **100.0** | 5862.6 | 4535.0 | 81.630 |

*Öne çıkan bulgular:*
* `v2`, kompakt JSON çıktısı sayesinde `v1`'den **2,38x daha hızlı** yanıt verdi; ancak tek atımlı yapıda `TC03` (eksik `API_SECRET`) ve `TC10` (eksik `COPY . .`) satırlarını kaçırdı.
* `v3`, öz-doğrulamada `[DF-SEC-01]` kuralıyla `TC10`'da atlanan `USER` eksikliğini yakalayıp **`Satır%` ve `Kural%` skorunu `%100.0`'e** çıkardı.
* Hedefli optimizasyon (`7651189`), `TC17` vakasındaki `insufficient_context -> clean` regresyonunu giderdi ve `TC17` token maliyetini **`2288 -> 1002` (%56,2 tasarruf)** seviyesine indirdi.

![Kalite Metrikleri](reports/figures/quality_metrics.png)

![Gecikme ve Token Maliyeti](reports/figures/latency_vs_tokens.png)

![v3 Optimizasyon Önce/Sonra](reports/figures/v3_optimization_before_after.png)

---

## Proje Yapısı

```text
PromptEngineering/
|-- app.py                     # 3 sekmeli Streamlit web uygulaması
|-- src/
|   |-- llm_client.py          # Çok sağlayıcılı LLM istemcisi + exponential backoff retry
|   |-- schemas.py             # Pydantic çıktı şemaları
|   |-- rag.py                 # Dil algılama ve deterministik kural getirici
|   `-- pipeline.py            # v1/v2/v3 orkestrasyon, guardrail ve kısa devre
|-- prompts/
|   |-- v1_baseline.py         # Zero-shot baseline prompt
|   |-- v2_structured.py       # Role + Delimiter + Few-shot + JSON şema prompt
|   `-- v3_chained.py          # RAG + 3 aşamalı zincir promptları
|-- knowledge_base/
|   `-- rules.json             # 25 Python, C/C++ ve Dockerfile güvenlik kuralı
|-- eval/
|   |-- test_cases.json        # 18 vakalık etiketli test seti
|   |-- run_eval.py            # Benchmark çalıştırıcı (--resume destekli)
|   |-- generate_charts.py     # JSON sonuçlarından PNG grafik üretici
|   `-- results/               # results_v*.json, summary.json/csv, snapshot
`-- reports/
    |-- proje_raporu.md        # Final proje raporu
    `-- figures/               # Karşılaştırma grafikleri
```

---

## Kurulum ve Çalıştırma

### 1. Ortam Kurulumu
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. `.env` Yapılandırması
Proje kökünde `.env` dosyası oluştur (`.gitignore` içinde korunmalıdır):
```env
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.5-flash-lite
LLM_API_KEY=buraya_api_anahtarini_yaz
```
*(Alternatif olarak `groq`, `openai` veya yerel `ollama` kullanılabilir.)*

### 3. Çalıştırma Komutları
```bash
# Streamlit web uygulamasını başlat
streamlit run app.py

# Tekil CLI testi (v3)
python3 -m prompts.v3_chained

# 18 vakalık benchmark'ı çalıştır
python3 -m eval.run_eval --versions v1,v2,v3 --delay 2.0 --resume

# Grafikleri yeniden üret
python3 -m eval.generate_charts
```