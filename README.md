# CodeAudit AI

C/C++, Python kod parçaları ve Dockerfile içerikleri için büyük dil modeli (LLM) ve Prompt Engineering teknikleri destekli kod inceleme, güvenlik denetimi ve iyileştirme asistanı.

## Proje Hedefi
Klasik statik analiz araçlarının gözden kaçırabildiği mantık, güvenlik ve en iyi pratik hatalarını düşük halüsinasyon ve yüksek yapılandırılmış çıktı doğruluğuyla tespit etmek; farklı prompt mühendisliği sürümlerini (`v1` → `v2` → `v3`) aynı test seti üzerinde ölçülebilir metriklerle karşılaştırmak.

## Uygulanan Prompt Engineering Teknikleri
- **v1 (Baseline):** Zero-shot prompting
- **v2:** Role Prompting, Few-shot Prompting, Delimiter İzolasyonu ve Structured Output (JSON / Pydantic)
- **v3 (Final):** Hafif RAG (kural tabanlı bağlam ekleme), araç destekli ön-işleme (satır numaralandırma) ve 3 aşamalı Prompt Chaining (Tespit → Öz-Doğrulama → Düzeltme)

## Klasör Yapısı
- `prompts/`: v1, v2 ve v3 prompt sürümleri
- `src/`: LLM istemcisi, şemalar, RAG ve chaining pipeline
- `knowledge_base/`: Dil bazlı güvenlik ve kod kalitesi kuralları
- `eval/`: 18 vakalık test seti, değerlendirme betiği ve sonuçlar
- `app.py`: Streamlit web uygulaması
- `reports/`: Proje raporu ve görseller
