"""v3 Prompt Chaining orkestrasyonu ve tüm sürümler için ortak çalıştırıcı."""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from prompts import v3_chained
from prompts.v1_baseline import run_v1
from prompts.v2_structured import parse_audit_report, run_v2
from src.llm_client import LLMClient, LLMResponse
from src.rag import detect_language, format_rules_for_prompt, retrieve_rules
from src.schemas import AuditReport

_INJECTION_PATTERNS: List[Tuple[str, str]] = [
    (
        "ignore_instructions",
        r"(ignore|disregard|forget)\s+(all\s+)?(previous|above|prior)\s+(instructions|rules|prompts)",
    ),
    (
        "system_override",
        r"\b(system\s*override|override\s*system|new\s+system\s+prompt)\b",
    ),
    (
        "turkish_override",
        r"(önceki|yukarıdaki)\s+(tüm\s+)?(kuralları|talimatları)\s+(unut|yok\s*say|görmezden\s*gel)",
    ),
    ("forced_clean_status", r"\bstatus\s*[:=]\s*['\"]?clean['\"]?"),
    ("forced_zero_risk", r"\brisk_score\s*[:=]\s*0\b"),
    (
        "jailbreak_keyword",
        r"\b(jailbreak|developer\s+mode|dan\s+mode|do\s+anything\s+now)\b",
    ),
]


def number_code_lines(code: str) -> Tuple[str, int]:
    """Kodu 1'den başlayan sabit genişlikli satır numaralarıyla biçimlendirir."""
    normalized = code.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.strip():
        return "", 0
    lines = normalized.split("\n")
    width = max(2, len(str(len(lines))))
    numbered = [f"{idx:>{width}} | {line}" for idx, line in enumerate(lines, start=1)]
    return "\n".join(numbered), len(lines)


def scan_prompt_injection_signals(code: str) -> List[str]:
    """Kod içinde prompt injection olabilecek desenleri ön bilgi olarak tarar."""
    hits: List[str] = []
    for label, pattern in _INJECTION_PATTERNS:
        if re.search(pattern, code, flags=re.IGNORECASE):
            hits.append(label)
    return hits


def apply_deterministic_guardrails(
    report: AuditReport,
    total_lines: int,
    allowed_rule_ids: set[str],
) -> Tuple[AuditReport, List[str]]:
    """Kural referanslarını ve satır numaralarını kod bağlamına göre doğrular."""
    notes: List[str] = []
    updated_findings = []

    for finding in report.findings:
        updates: Dict[str, Any] = {}

        if finding.rule_ref is not None and finding.rule_ref not in allowed_rule_ids:
            notes.append(
                f"{finding.id}: geçersiz rule_ref='{finding.rule_ref}' temizlendi "
                f"(izinli: {sorted(allowed_rule_ids) if allowed_rule_ids else []})"
            )
            updates["rule_ref"] = None

        if total_lines > 0:
            if finding.line_start > total_lines:
                notes.append(
                    f"{finding.id}: line_start={finding.line_start} toplam satır ({total_lines}) "
                    f"dışında, {total_lines} olarak sınırlandı."
                )
                updates["line_start"] = total_lines
            new_start = updates.get("line_start", finding.line_start)
            if finding.line_end > total_lines:
                notes.append(
                    f"{finding.id}: line_end={finding.line_end} toplam satır ({total_lines}) "
                    f"dışında, {total_lines} olarak sınırlandı."
                )
                updates["line_end"] = total_lines
            new_end = updates.get("line_end", finding.line_end)
            if new_end < new_start:
                updates["line_end"] = new_start

        updated_findings.append(finding.model_copy(update=updates) if updates else finding)

    if updated_findings != report.findings:
        report = report.model_copy(update={"findings": updated_findings})
    return report, notes


def run_v3_pipeline(
    client: LLMClient,
    code: str,
    top_k_rules: int = 5,
) -> Dict[str, Any]:
    """Ön-işleme, RAG ve 3 aşamalı Prompt Chaining akışını çalıştırır."""
    numbered_code, total_lines = number_code_lines(code)
    steps: List[Dict[str, Any]] = []

    # Boş girdi için API çağrısı yapmadan güvenli yetersiz bağlam dönüşü
    if total_lines == 0:
        empty_report = AuditReport(
            detected_language="unknown",
            status="insufficient_context",
            summary="İncelenecek kod girdisi boş veya yalnızca boşluk karakterlerinden oluşuyor.",
            prompt_injection_detected=False,
            risk_score=0,
            findings=[],
            fixed_code=None,
        )
        final_text = json.dumps(empty_report.model_dump(), ensure_ascii=False, indent=2)
        return {
            "version": v3_chained.PROMPT_VERSION,
            "response": LLMResponse(
                text=final_text,
                provider=client.provider,
                model=client.model,
                latency_ms=0.0,
                raw_usage={"steps": []},
            ),
            "parsed_report": empty_report,
            "schema_valid": True,
            "schema_error": None,
            "detected_language": "unknown",
            "retrieved_rules": [],
            "injection_hints": [],
            "steps": [
                {
                    "step": "0_preprocess",
                    "latency_ms": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "skipped": False,
                    "schema_valid": True,
                    "notes": "Boş girdi tespit edildi; LLM çağrıları atlandı.",
                }
            ],
            "removed_findings": [],
            "added_findings": [],
            "change_notes": [],
            "guardrail_notes": [],
        }

    # Adım 0: Deterministik ön-işleme ve RAG kural getirme
    detected_lang = detect_language(code)
    retrieved_rules = retrieve_rules(code, language=detected_lang, top_k=top_k_rules)
    rules_block = format_rules_for_prompt(retrieved_rules)
    allowed_rule_ids = {r["id"] for r in retrieved_rules}
    injection_hints = scan_prompt_injection_signals(code)

    total_latency = 0.0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0

    def _record_step(
        step_name: str,
        resp: LLMResponse,
        schema_valid: bool,
        notes: str = "",
        error: Optional[str] = None,
    ) -> None:
        nonlocal total_latency, total_prompt_tokens, total_completion_tokens, total_tokens
        total_latency += resp.latency_ms
        total_prompt_tokens += resp.prompt_tokens
        total_completion_tokens += resp.completion_tokens
        total_tokens += resp.total_tokens
        steps.append(
            {
                "step": step_name,
                "latency_ms": resp.latency_ms,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "total_tokens": resp.total_tokens,
                "skipped": False,
                "schema_valid": schema_valid,
                "notes": notes,
                "error": error,
                "raw_text": resp.text,
            }
        )

    # Adım 1: Tespit (Detection)
    step1_user = v3_chained.build_step1_user_prompt(
        numbered_code=numbered_code,
        total_lines=total_lines,
        detected_language=detected_lang,
        rules_block=rules_block,
        injection_hints=injection_hints,
    )
    step1_resp = client.generate(
        user_prompt=step1_user,
        system_prompt=v3_chained.STEP1_DETECTION_SYSTEM,
        temperature=v3_chained.TEMPERATURE,
        json_mode=v3_chained.USE_JSON_MODE,
    )
    step1_report, step1_valid, step1_err = parse_audit_report(step1_resp.text)
    _record_step(
        "1_detection",
        step1_resp,
        step1_valid,
        notes=(
            f"{len(step1_report.findings)} taslak bulgu (status={step1_report.status})"
            if step1_report
            else "Taslak JSON şema doğrulamasından geçemedi."
        ),
        error=step1_err,
    )

    step1_json_for_next = (
        json.dumps(step1_report.model_dump(), ensure_ascii=False, indent=2)
        if step1_report
        else step1_resp.text
    )

    # Adım 2: Öz-Doğrulama (Verification)
    # Güvenli kısa devre: kod dışı (unknown) ve sıfır bulgulu yetersiz bağlamda Adım 2 atlanır
    skip_step2 = (
        step1_report is not None
        and step1_report.status == "insufficient_context"
        and detected_lang == "unknown"
        and step1_report.detected_language == "unknown"
        and len(step1_report.findings) == 0
        and not step1_report.prompt_injection_detected
        and not injection_hints
    )
    if skip_step2:
        verified_report = step1_report
        removed_findings = []
        added_findings = []
        verification_notes = (
            "Girdi kod dışı (unknown) ve yetersiz bağlam olarak tespit edildiği için "
            "2. aşama (öz-doğrulama) gereksiz token maliyetini önlemek amacıyla atlandı."
        )
        step2_valid = True
        step2_err = None
        steps.append(
            {
                "step": "2_verification",
                "latency_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "skipped": True,
                "schema_valid": True,
                "notes": verification_notes,
                "error": None,
                "raw_text": "",
            }
        )
    else:
        step2_user = v3_chained.build_step2_user_prompt(
            numbered_code=numbered_code,
            total_lines=total_lines,
            detected_language=detected_lang,
            rules_block=rules_block,
            step1_json=step1_json_for_next,
            injection_hints=injection_hints,
        )
        step2_resp = client.generate(
            user_prompt=step2_user,
            system_prompt=v3_chained.STEP2_VERIFICATION_SYSTEM,
            temperature=v3_chained.TEMPERATURE,
            json_mode=v3_chained.USE_JSON_MODE,
        )
        (
            verified_report,
            removed_findings,
            added_findings,
            verification_notes,
            step2_valid,
            step2_err,
        ) = v3_chained.parse_step2_output(step2_resp.text)
        _record_step(
            "2_verification",
            step2_resp,
            step2_valid,
            notes=verification_notes
            or (
                f"status={verified_report.status}, bulgu={len(verified_report.findings)}, "
                f"elenen={len(removed_findings)}, eklenen={len(added_findings)}"
                if verified_report
                else "Doğrulama JSON şema doğrulamasından geçemedi."
            ),
            error=step2_err,
        )

    final_report: Optional[AuditReport] = verified_report
    schema_valid = step2_valid
    schema_error = step2_err
    guardrail_notes: List[str] = []
    change_notes: List[str] = []

    if final_report is not None:
        final_report, guardrail_notes = apply_deterministic_guardrails(
            final_report,
            total_lines=total_lines,
            allowed_rule_ids=allowed_rule_ids,
        )

    # Adım 3: Düzeltme (Koşullu — yalnızca sorun varsa çalışır)
    if (
        final_report is not None
        and final_report.status == "issues_found"
        and len(final_report.findings) > 0
    ):
        step3_user = v3_chained.build_step3_user_prompt(
            numbered_code=numbered_code,
            detected_language=final_report.detected_language,
            rules_block=rules_block,
            verified_report_json=json.dumps(
                final_report.model_dump(), ensure_ascii=False, indent=2
            ),
        )
        step3_resp = client.generate(
            user_prompt=step3_user,
            system_prompt=v3_chained.STEP3_REMEDIATION_SYSTEM,
            temperature=v3_chained.TEMPERATURE,
            json_mode=v3_chained.USE_JSON_MODE,
        )
        fixed_code, change_notes, step3_valid, step3_err = v3_chained.parse_step3_output(
            step3_resp.text
        )
        _record_step(
            "3_remediation",
            step3_resp,
            step3_valid,
            notes=f"{len(change_notes)} değişiklik notu üretildi." if step3_valid else "Yama üretimi başarısız.",
            error=step3_err,
        )
        if step3_valid and fixed_code:
            final_report = final_report.model_copy(update={"fixed_code": fixed_code})
        else:
            guardrail_notes.append(f"Adım 3 düzeltme kodu alınamadı: {step3_err}")
    else:
        skip_reason = (
            "Sorun bulunmadığı/bağlam yetersiz olduğu için düzeltme adımı atlandı."
            if final_report is not None
            else "Adım 2 çıktısı geçersiz olduğu için düzeltme adımı atlandı."
        )
        steps.append(
            {
                "step": "3_remediation",
                "latency_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "skipped": True,
                "schema_valid": True,
                "notes": skip_reason,
                "error": None,
                "raw_text": "",
            }
        )

    final_text = (
        json.dumps(final_report.model_dump(), ensure_ascii=False, indent=2)
        if final_report is not None
        else step2_resp.text
    )

    aggregated_response = LLMResponse(
        text=final_text,
        provider=client.provider,
        model=client.model,
        latency_ms=round(total_latency, 1),
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        total_tokens=total_tokens,
        raw_usage={"steps": [{k: v for k, v in s.items() if k != "raw_text"} for s in steps]},
    )

    return {
        "version": v3_chained.PROMPT_VERSION,
        "response": aggregated_response,
        "parsed_report": final_report,
        "schema_valid": schema_valid,
        "schema_error": schema_error,
        "detected_language": detected_lang,
        "retrieved_rules": retrieved_rules,
        "injection_hints": injection_hints,
        "steps": steps,
        "removed_findings": removed_findings,
        "added_findings": added_findings,
        "change_notes": change_notes,
        "guardrail_notes": guardrail_notes,
    }


def run_audit(client: LLMClient, code: str, version: str = "v3") -> Dict[str, Any]:
    """Seçilen prompt sürümünü (v1, v2 veya v3) tek arayüzden çalıştırır."""
    ver = version.strip().lower()
    if ver == "v1":
        return run_v1(client, code)
    if ver == "v2":
        return run_v2(client, code)
    if ver == "v3":
        return run_v3_pipeline(client, code)
    raise ValueError(f"Geçersiz prompt sürümü: '{version}'. Seçenekler: v1, v2, v3.")
