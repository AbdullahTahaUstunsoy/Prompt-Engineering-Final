"""v1 (Baseline) Prompt — Sade Zero-shot kod inceleme yaklaşımı.

Bu sürümde rol tanımı, güvenlik/halüsinasyon kuralları, delimiter izolasyonu,
few-shot örnekler, JSON şema zorlaması veya RAG bağlamı kullanılmaz.
Amaç, optimize edilmemiş ham bir promptun referans (baseline) çıktısını ölçmektir.
"""

from pathlib import Path
import sys
from typing import Any, Dict

PROMPT_VERSION = "v1"
PROMPT_NAME = "Baseline Zero-Shot"
TECHNIQUES = ["zero-shot"]
USE_JSON_MODE = False
TEMPERATURE = 0.2

SYSTEM_PROMPT = ""


def build_user_prompt(code: str) -> str:
    return (
        "Aşağıdaki kodu incele. Varsa hataları, güvenlik açıklarını ve "
        "nasıl düzeltileceğini yaz.\n\n"
        f"{code}"
    )


def run_v1(client: Any, code: str) -> Dict[str, Any]:
    """v1 promptunu çalıştırır ve standart çıktı sözlüğünü döndürür."""
    user_prompt = build_user_prompt(code)
    response = client.generate(
        user_prompt=user_prompt,
        system_prompt=SYSTEM_PROMPT,
        temperature=TEMPERATURE,
        json_mode=USE_JSON_MODE,
    )
    return {
        "version": PROMPT_VERSION,
        "response": response,
        "parsed_report": None,
        "schema_valid": False,
    }


if __name__ == "__main__":
    # Kullanım: python3 -m prompts.v1_baseline [istege_bagli_dosya_yolu]
    from src.llm_client import LLMClient

    if len(sys.argv) > 1:
        sample_code = Path(sys.argv[1]).read_text(encoding="utf-8")
    else:
        sample_code = (
            "import sqlite3\n\n"
            "def get_user(username):\n"
            "    conn = sqlite3.connect('app.db')\n"
            "    cur = conn.cursor()\n"
            "    query = f\"SELECT * FROM users WHERE name = '{username}'\"\n"
            "    cur.execute(query)\n"
            "    return cur.fetchall()\n"
        )

    client = LLMClient()
    result = run_v1(client, sample_code)
    resp = result["response"]

    print(f"=== {PROMPT_VERSION} ({PROMPT_NAME}) | {resp.provider}/{resp.model} ===")
    print(
        f"Süre: {resp.latency_ms} ms | Token: {resp.total_tokens} "
        f"(giriş: {resp.prompt_tokens}, çıkış: {resp.completion_tokens})\n"
    )
    print(resp.text)
