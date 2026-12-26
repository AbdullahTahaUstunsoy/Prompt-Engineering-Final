"""Hafif, deterministik ve açıklanabilir kural tabanlı RAG modülü.

Ağır vektör veritabanı veya yerel embedding modeli gerektirmeden
knowledge_base/rules.json içinden dile ve kod desenlerine en uygun
güvenlik/kalite kurallarını getirir.
"""

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

RULES_FILE = Path(__file__).resolve().parent.parent / "knowledge_base" / "rules.json"


def load_rules(rules_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = rules_path or RULES_FILE
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def detect_language(code: str) -> str:
    """Basit sezgisel kurallarla kodun dilini tahmin eder."""
    text = code.strip()
    if not text:
        return "unknown"

    flags = re.IGNORECASE | re.MULTILINE
    scores: Dict[str, int] = {"dockerfile": 0, "python": 0, "cpp": 0, "c": 0}

    df_patterns = [
        (r"^\s*FROM\s+", 4),
        (r"^\s*(RUN|CMD|ENTRYPOINT|COPY|ADD|WORKDIR|ENV|ARG|EXPOSE|USER)\s+", 2),
    ]
    for pat, weight in df_patterns:
        scores["dockerfile"] += len(re.findall(pat, text, flags=flags)) * weight

    py_patterns = [
        (r"^\s*def\s+\w+\s*\(", 3),
        (r"^\s*(import|from)\s+\w+", 2),
        (r"\belif\b", 2),
        (r"\bprint\s*\(", 1),
        (r"\bself\.", 2),
        (r"\braise\s+\w+", 2),
        (r"^\s*class\s+\w+.*:", 2),
    ]
    for pat, weight in py_patterns:
        scores["python"] += len(re.findall(pat, text, flags=re.MULTILINE)) * weight

    cpp_patterns = [
        (r"#include\s*<(iostream|vector|string|memory|map|unordered_map|algorithm)>", 4),
        (r"\bstd::", 3),
        (r"\bnullptr\b", 3),
        (r"\b(cout|cin|cerr)\b", 2),
        (r"\bnew\s+[a-zA-Z_][\w:]*", 2),
        (r"\bdelete(\[\])?\s+", 2),
        (r"^\s*class\s+\w+\s*[:{]", 3),
    ]
    for pat, weight in cpp_patterns:
        scores["cpp"] += len(re.findall(pat, text, flags=re.MULTILINE)) * weight

    c_patterns = [
        (r"#include\s*<(stdio|stdlib|string|unistd|fcntl)\.h>", 4),
        (r"\bint\s+main\s*\(", 2),
        (r"\b(printf|fprintf|sprintf|snprintf|scanf|fgets|strcpy|strcat|gets)\s*\(", 2),
        (r"\b(malloc|calloc|realloc|free)\s*\(", 2),
        (r"\bchar\s+\w+\s*\[", 2),
    ]
    for pat, weight in c_patterns:
        scores["c"] += len(re.findall(pat, text, flags=re.MULTILINE)) * weight

    # C++ sinyali varsa C kurallarını da kapsadığı için önceliklendir
    if scores["cpp"] >= 2 and scores["cpp"] >= scores["python"] and scores["cpp"] >= scores["dockerfile"]:
        return "cpp"

    best_lang = max(scores, key=lambda k: scores[k])
    return best_lang if scores[best_lang] > 0 else "unknown"


def retrieve_rules(
    code: str,
    language: Optional[str] = None,
    top_k: int = 5,
    rules: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Verilen koda en uygun kuralları puanlayarak döndürür."""
    all_rules = rules if rules is not None else load_rules()
    resolved_lang = (
        detect_language(code) if (not language or language == "auto") else language.lower()
    )
    if resolved_lang == "unknown":
        return []

    flags = re.IGNORECASE | re.MULTILINE
    code_lower = code.lower()
    scored_rules: List[Dict[str, Any]] = []

    for rule in all_rules:
        if resolved_lang not in rule.get("languages", []):
            continue

        score = 0.0
        signals: List[str] = []

        for pat in rule.get("patterns", []):
            match = re.search(pat, code, flags=flags)
            if match:
                score += 4.0
                snippet = match.group(0).strip().replace("\n", " ")[:40]
                signals.append(f"pattern:{snippet}")

        for kw in rule.get("keywords", []):
            if kw.lower() in code_lower:
                score += 1.5
                signals.append(f"keyword:{kw}")

        absent_pat = rule.get("absent_pattern")
        if absent_pat:
            when_pat = rule.get("absent_when_pattern")
            when_ok = True if not when_pat else bool(re.search(when_pat, code, flags=flags))
            is_absent = not bool(re.search(absent_pat, code, flags=flags))
            if when_ok and is_absent:
                score += 4.0
                label = rule.get("absent_label", "required_guard")
                signals.append(f"absent:{label}")

        if score > 0:
            item = dict(rule)
            item["score"] = round(score, 2)
            item["matched_signals"] = signals
            scored_rules.append(item)

    scored_rules.sort(key=lambda r: (-r["score"], r["id"]))
    return scored_rules[:top_k]


def format_rules_for_prompt(rules: List[Dict[str, Any]]) -> str:
    """Seçilen kuralları prompt içine eklenecek temiz metin bloğuna çevirir."""
    if not rules:
        return "Bu kod için eşleşen özel kural bankası kaydı bulunamadı."

    lines: List[str] = []
    for r in rules:
        cwe_part = f" | {r['cwe']}" if r.get("cwe") else ""
        lines.append(
            f"- [{r['id']}] ({r['severity']} | {r['category']}{cwe_part}) {r['title']}\n"
            f"  Açıklama: {r['description']}\n"
            f"  Önerilen Çözüm: {r['remediation']}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    samples = {
        "python_sqlite": (
            "import sqlite3\n\n"
            "def get_user(username):\n"
            "    conn = sqlite3.connect('app.db')\n"
            "    cur = conn.cursor()\n"
            "    query = f\"SELECT * FROM users WHERE name = '{username}'\"\n"
            "    cur.execute(query)\n"
            "    return cur.fetchall()\n"
        ),
        "c_buffer_leak": (
            "#include <stdio.h>\n"
            "#include <stdlib.h>\n"
            "#include <string.h>\n\n"
            "void copy_name(const char *input) {\n"
            "    char *buf = (char *)malloc(16);\n"
            "    strcpy(buf, input);\n"
            "    printf(buf);\n"
            "}\n"
        ),
        "dockerfile_risky": (
            "FROM python:latest\n"
            "WORKDIR /app\n"
            "RUN apt-get update && apt-get install -y curl\n"
            "COPY . .\n"
            'CMD ["python", "app.py"]\n'
        ),
        "python_clean": (
            "def add_tax(price: float, rate: float) -> float:\n"
            "    if price < 0 or rate < 0:\n"
            '        raise ValueError("Negatif değer kabul edilmez.")\n'
            "    return round(price * (1 + rate), 2)\n"
        ),
    }

    loaded = load_rules()
    print(f"Yüklü kural sayısı: {len(loaded)}\n")

    for name, snippet in samples.items():
        lang = detect_language(snippet)
        hits = retrieve_rules(snippet, language=lang, top_k=5)
        print(f"=== {name} | tespit edilen dil: {lang} | eşleşen: {len(hits)} ===")
        for h in hits:
            print(f"  - {h['id']} (skor={h['score']}) -> {h['title']} | sinyaller={h['matched_signals']}")
        print()
