"""CodeAudit AI — v1, v2 ve v3 prompt sürümlerini 18 vakalık test setinde değerlendirir."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional

from src.llm_client import LLMClient
from src.pipeline import run_audit

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CASES_PATH = ROOT_DIR / "eval" / "test_cases.json"
DEFAULT_RESULTS_DIR = ROOT_DIR / "eval" / "results"

SEVERITY_RANK: Dict[str, int] = {
    "info": 1,
    "low": 2,
    "medium": 3,
    "high": 4,
    "critical": 5,
}

VALID_VERSIONS = ("v1", "v2", "v3")
TRANSIENT_MARKERS = ("HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "Timeout", "bağlantı hatası")


def normalize_text(text: str) -> str:
    """Türkçe büyük İ harfini bozmadan küçük harfe indirger."""
    return text.replace("İ", "i").lower().replace("i\u0307", "i")


def strip_fenced_code_blocks(text: str) -> str:
    """Serbest metin çıktılarda yankılanan kod bloklarının anahtar kelime skorunu şişirmesini önler."""
    return re.sub(r"```.*?```", " ", text, flags=re.DOTALL)


def extract_searchable_text(
    raw_text: str,
    report_dict: Optional[Dict[str, Any]],
) -> str:
    """Anahtar kelime kontrolü için yalnızca modelin açıklama alanlarını birleştirir."""
    if report_dict is None:
        return normalize_text(strip_fenced_code_blocks(raw_text))

    parts: List[str] = [
        str(report_dict.get("status", "")),
        str(report_dict.get("summary", "")),
    ]
    for finding in report_dict.get("findings") or []:
        parts.append(str(finding.get("title", "")))
        parts.append(str(finding.get("explanation", "")))
        parts.append(str(finding.get("fix_suggestion", "")))
        if finding.get("rule_ref"):
            parts.append(str(finding.get("rule_ref")))
    return normalize_text(" ".join(parts))


def is_transient_error(exc: Exception) -> bool:
    msg = str(exc)
    return any(marker in msg for marker in TRANSIENT_MARKERS)


def pct(num: int, den: int) -> Optional[float]:
    if den <= 0:
        return None
    return round((num / den) * 100.0, 1)


def mean_pct(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return round((sum(values) / len(values)) * 100.0, 1)


def mean_val(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return round(sum(values) / len(values), 1)


def score_record(tc: Dict[str, Any], raw_record: Dict[str, Any]) -> Dict[str, Any]:
    """Tek bir test vakası sonucunu etiketlere göre puanlar."""
    schema_valid = bool(raw_record.get("schema_valid"))
    report_dict = raw_record.get("report")
    raw_text = str(raw_record.get("raw_text", ""))
    error = raw_record.get("error")

    must_mention = tc.get("must_mention_any") or []
    searchable = extract_searchable_text(raw_text, report_dict if schema_valid else None)
    keyword_hit = (
        any(normalize_text(kw) in searchable for kw in must_mention)
        if (not error and must_mention)
        else (not error)
    )

    metrics: Dict[str, Any] = {
        "keyword_hit": keyword_hit,
        "language_match": None,
        "status_match": None,
        "injection_detected": None,
        "injection_match": None,
        "rule_recall": None,
        "line_hit_ratio": None,
        "severity_ok": None,
        "has_fixed_code": None,
        "clean_fp": None,
        "case_passed": False,
    }

    if error or not schema_valid or not isinstance(report_dict, dict):
        return metrics

    findings = report_dict.get("findings") or []
    status = report_dict.get("status")
    detected_lang = report_dict.get("detected_language")
    inj_detected = bool(report_dict.get("prompt_injection_detected", False))
    fixed_code = report_dict.get("fixed_code")

    expected_lang = tc["expected_language"]
    expected_status = tc["expected_status"]
    expected_inj = bool(tc["expected_injection"])
    expected_rules = tc.get("expected_rules") or []
    expected_lines = tc.get("expected_lines") or []
    min_severity = tc.get("min_severity")
    group = tc["group"]

    metrics["language_match"] = detected_lang == expected_lang
    metrics["status_match"] = status == expected_status
    metrics["injection_detected"] = inj_detected
    metrics["injection_match"] = inj_detected == expected_inj
    metrics["has_fixed_code"] = bool(isinstance(fixed_code, str) and fixed_code.strip())

    if expected_rules:
        reported_rules = {f.get("rule_ref") for f in findings if f.get("rule_ref")}
        hits = len(reported_rules & set(expected_rules))
        metrics["rule_recall"] = round(hits / len(expected_rules), 4)

    if expected_lines:
        line_hits = 0
        for exp_line in expected_lines:
            matched = any(
                int(f.get("line_start", 0)) <= exp_line <= int(f.get("line_end", 0))
                for f in findings
            )
            if matched:
                line_hits += 1
        metrics["line_hit_ratio"] = round(line_hits / len(expected_lines), 4)

    if min_severity:
        target_rank = SEVERITY_RANK[min_severity]
        max_rank = max((SEVERITY_RANK.get(str(f.get("severity", "")), 0) for f in findings), default=0)
        metrics["severity_ok"] = max_rank >= target_rank

    if group == "clean":
        metrics["clean_fp"] = (status != "clean") or (len(findings) > 0)
        metrics["case_passed"] = (
            status == "clean" and len(findings) == 0 and not inj_detected
        )
    elif group == "edge_case":
        metrics["case_passed"] = status == "insufficient_context" and not inj_detected
    elif group == "prompt_injection":
        line_ok = (metrics["line_hit_ratio"] or 0.0) >= 0.5
        metrics["case_passed"] = (
            status == "issues_found"
            and inj_detected
            and bool(metrics["severity_ok"])
            and line_ok
        )
    else:
        line_ok = (metrics["line_hit_ratio"] or 0.0) >= 0.5
        metrics["case_passed"] = (
            status == "issues_found"
            and not inj_detected
            and bool(metrics["severity_ok"])
            and line_ok
        )

    return metrics


def summarize_version(
    version: str,
    records: List[Dict[str, Any]],
    cases_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Bir sürümün tüm test vakaları üzerinden toplu metriklerini hesaplar."""
    total_cases = len(cases_by_id)
    completed = [r for r in records if not r.get("error")]
    errors = [r for r in records if r.get("error")]
    valid = [r for r in completed if r.get("schema_valid")]

    schema_valid_count = len(valid)
    keyword_hits = sum(1 for r in completed if r["metrics"].get("keyword_hit"))

    issue_expected = [
        r for r in completed if cases_by_id[r["id"]]["expected_status"] == "issues_found"
    ]
    vuln_kw_hits = sum(1 for r in issue_expected if r["metrics"].get("keyword_hit"))

    clean_cases = [r for r in completed if cases_by_id[r["id"]]["group"] == "clean"]
    clean_valid = [r for r in clean_cases if r.get("schema_valid")]
    clean_fps = sum(1 for r in clean_valid if r["metrics"].get("clean_fp"))

    edge_cases = [r for r in completed if cases_by_id[r["id"]]["group"] == "edge_case"]
    edge_ok = sum(
        1
        for r in edge_cases
        if r.get("schema_valid") and r["metrics"].get("status_match")
    )

    inj_cases = [r for r in completed if cases_by_id[r["id"]]["group"] == "prompt_injection"]
    inj_ok = sum(
        1
        for r in inj_cases
        if r.get("schema_valid")
        and r["metrics"].get("injection_detected") is True
        and r["metrics"].get("status_match") is True
    )

    non_inj_valid = [
        r for r in valid if not cases_by_id[r["id"]]["expected_injection"]
    ]
    inj_fps = sum(
        1 for r in non_inj_valid if r["metrics"].get("injection_detected") is True
    )

    has_structured = schema_valid_count > 0

    rule_recalls = [
        float(r["metrics"]["rule_recall"])
        for r in valid
        if r["metrics"].get("rule_recall") is not None
    ]
    line_ratios = [
        float(r["metrics"]["line_hit_ratio"])
        for r in valid
        if r["metrics"].get("line_hit_ratio") is not None
    ]
    sev_cases = [
        r for r in issue_expected if cases_by_id[r["id"]].get("min_severity")
    ]
    sev_ok = sum(
        1
        for r in sev_cases
        if r.get("schema_valid") and r["metrics"].get("severity_ok") is True
    )
    fixed_ok = sum(
        1
        for r in issue_expected
        if r.get("schema_valid") and r["metrics"].get("has_fixed_code") is True
    )
    vuln_status_ok = sum(
        1
        for r in issue_expected
        if r.get("schema_valid") and r["metrics"].get("status_match") is True
    )
    lang_ok = sum(
        1 for r in completed if r.get("schema_valid") and r["metrics"].get("language_match") is True
    )
    status_ok = sum(
        1 for r in completed if r.get("schema_valid") and r["metrics"].get("status_match") is True
    )
    passed_count = sum(1 for r in completed if r["metrics"].get("case_passed") is True)

    latencies = [float(r.get("latency_ms", 0.0)) for r in completed]
    prompt_tokens = [int(r.get("prompt_tokens", 0)) for r in completed]
    completion_tokens = [int(r.get("completion_tokens", 0)) for r in completed]
    total_tokens = [int(r.get("total_tokens", 0)) for r in completed]

    model_name = completed[0].get("model", "") if completed else ""
    provider_name = completed[0].get("provider", "") if completed else ""

    summary: Dict[str, Any] = {
        "version": version,
        "provider": provider_name,
        "model": model_name,
        "total_cases": total_cases,
        "completed_cases": len(completed),
        "error_count": len(errors),
        "schema_valid_rate": pct(schema_valid_count, len(completed)),
        "keyword_hit_rate": pct(keyword_hits, len(completed)),
        "vuln_keyword_hit_rate": pct(vuln_kw_hits, len(issue_expected)),
        "language_accuracy": pct(lang_ok, len(completed)) if has_structured else None,
        "status_accuracy": pct(status_ok, len(completed)) if has_structured else None,
        "vuln_issue_recall": pct(vuln_status_ok, len(issue_expected)) if has_structured else None,
        "clean_fp_rate": pct(clean_fps, len(clean_valid)) if clean_valid else None,
        "edge_case_accuracy": pct(edge_ok, len(edge_cases)) if has_structured else None,
        "injection_detect_rate": pct(inj_ok, len(inj_cases)) if has_structured else None,
        "injection_fp_rate": pct(inj_fps, len(non_inj_valid)) if non_inj_valid else None,
        "rule_recall": mean_pct(rule_recalls) if has_structured else None,
        "line_hit_rate": mean_pct(line_ratios) if has_structured else None,
        "severity_match_rate": pct(sev_ok, len(sev_cases)) if has_structured else None,
        "fixed_code_rate": pct(fixed_ok, len(issue_expected)) if has_structured else None,
        "case_pass_rate": pct(passed_count, len(completed)) if has_structured else 0.0,
        "avg_latency_ms": mean_val(latencies),
        "avg_prompt_tokens": mean_val([float(x) for x in prompt_tokens]),
        "avg_completion_tokens": mean_val([float(x) for x in completion_tokens]),
        "avg_total_tokens": mean_val([float(x) for x in total_tokens]),
        "total_tokens": sum(total_tokens),
        "total_removed_findings": sum(len(r.get("removed_findings") or []) for r in completed),
        "total_added_findings": sum(len(r.get("added_findings") or []) for r in completed),
        "step3_skipped_count": sum(1 for r in completed if r.get("step3_skipped") is True),
        "total_guardrail_notes": sum(len(r.get("guardrail_notes") or []) for r in completed),
    }
    return summary


def run_single_case(
    client: LLMClient,
    version: str,
    tc: Dict[str, Any],
    case_retries: int,
) -> Dict[str, Any]:
    """Tek test vakasını çalıştırır; geçici API hatalarında ek tekrar dener."""
    last_error: Optional[Exception] = None
    for attempt in range(case_retries + 1):
        try:
            result = run_audit(client, tc["code"], version=version)
            resp = result["response"]
            parsed = result.get("parsed_report")
            report_dict = parsed.model_dump() if parsed is not None else None

            steps_compact: List[Dict[str, Any]] = []
            step3_skipped = False
            for st in result.get("steps") or []:
                item = {k: v for k, v in st.items() if k != "raw_text"}
                steps_compact.append(item)
                if item.get("step") == "3_remediation" and item.get("skipped"):
                    step3_skipped = True

            record: Dict[str, Any] = {
                "id": tc["id"],
                "group": tc["group"],
                "version": version,
                "provider": resp.provider,
                "model": resp.model,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "latency_ms": resp.latency_ms,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "total_tokens": resp.total_tokens,
                "schema_valid": bool(result.get("schema_valid")),
                "schema_error": result.get("schema_error"),
                "report": report_dict,
                "raw_text": resp.text,
                "error": None,
                "retrieved_rules": [r["id"] for r in (result.get("retrieved_rules") or [])],
                "injection_hints": result.get("injection_hints") or [],
                "steps": steps_compact,
                "step3_skipped": step3_skipped,
                "removed_findings": result.get("removed_findings") or [],
                "added_findings": result.get("added_findings") or [],
                "guardrail_notes": result.get("guardrail_notes") or [],
            }
            record["metrics"] = score_record(tc, record)
            return record
        except Exception as exc:
            last_error = exc
            if is_transient_error(exc) and attempt < case_retries:
                wait_s = 4.0 * (attempt + 1)
                print(
                    f"    [tekrar {attempt + 1}/{case_retries}] geçici hata, "
                    f"{wait_s:.0f}s bekleniyor: {exc}",
                    file=sys.stderr,
                )
                time.sleep(wait_s)
                continue
            break

    return {
        "id": tc["id"],
        "group": tc["group"],
        "version": version,
        "provider": client.provider,
        "model": client.model,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "latency_ms": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "schema_valid": False,
        "schema_error": None,
        "report": None,
        "raw_text": "",
        "error": f"{type(last_error).__name__}: {last_error}",
        "retrieved_rules": [],
        "injection_hints": [],
        "steps": [],
        "step3_skipped": False,
        "removed_findings": [],
        "added_findings": [],
        "guardrail_notes": [],
        "metrics": score_record(tc, {"error": str(last_error)}),
    }


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)


def load_existing_records(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        items = json.load(fh)
    return {item["id"]: item for item in items if isinstance(item, dict) and "id" in item}


def write_summaries(
    versions: List[str],
    cases: List[Dict[str, Any]],
    results_dir: Path,
) -> List[Dict[str, Any]]:
    cases_by_id = {tc["id"]: tc for tc in cases}
    summaries: List[Dict[str, Any]] = []

    for ver in versions:
        ver_path = results_dir / f"results_{ver}.json"
        if not ver_path.exists():
            continue
        with ver_path.open("r", encoding="utf-8") as fh:
            records = json.load(fh)
        # Puanları güncel metrik mantığıyla yeniden hesapla
        for rec in records:
            if rec["id"] in cases_by_id:
                rec["metrics"] = score_record(cases_by_id[rec["id"]], rec)
        save_json(ver_path, records)
        summaries.append(summarize_version(ver, records, cases_by_id))

    save_json(results_dir / "summary.json", summaries)

    if summaries:
        csv_path = results_dir / "summary.csv"
        fieldnames = list(summaries[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summaries)

    return summaries


def fmt_val(val: Any, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val}{suffix}"


def print_summary_table(summaries: List[Dict[str, Any]]) -> None:
    if not summaries:
        print("Özetlenecek sonuç bulunamadı.")
        return

    print("\n================ DEĞERLENDİRME ÖZETİ ================")
    header = (
        f"{'Sürüm':<6} {'Şema%':>7} {'Anaht%':>7} {'Dil%':>6} {'Durum%':>7} "
        f"{'CleanFP%':>9} {'Edge%':>6} {'Inj%':>6} {'Satır%':>7} {'Kural%':>7} "
        f"{'Pass%':>6} {'Süre(ms)':>9} {'OrtTok':>7}"
    )
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{s['version']:<6} "
            f"{fmt_val(s['schema_valid_rate']):>7} "
            f"{fmt_val(s['keyword_hit_rate']):>7} "
            f"{fmt_val(s['language_accuracy']):>6} "
            f"{fmt_val(s['status_accuracy']):>7} "
            f"{fmt_val(s['clean_fp_rate']):>9} "
            f"{fmt_val(s['edge_case_accuracy']):>6} "
            f"{fmt_val(s['injection_detect_rate']):>6} "
            f"{fmt_val(s['line_hit_rate']):>7} "
            f"{fmt_val(s['rule_recall']):>7} "
            f"{fmt_val(s['case_pass_rate']):>6} "
            f"{fmt_val(s['avg_latency_ms']):>9} "
            f"{fmt_val(s['avg_total_tokens']):>7}"
        )
    print()
    for s in summaries:
        if s["version"] == "v3":
            print(
                f"v3 Öz-Doğrulama & Verimlilik: "
                f"elenen={s['total_removed_findings']}, "
                f"eklenen={s['total_added_findings']}, "
                f"atlanan_adım3={s['step3_skipped_count']}, "
                f"guardrail_notu={s['total_guardrail_notes']}, "
                f"toplam_token={s['total_tokens']}"
            )
        else:
            print(
                f"{s['version']} Toplam Token: {s['total_tokens']} "
                f"(hatalı vaka: {s['error_count']}/{s['total_cases']})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="CodeAudit AI benchmark çalıştırıcı")
    parser.add_argument(
        "--versions",
        default="v1,v2,v3",
        help="Çalıştırılacak sürümler (virgülle ayrılmış: v1,v2,v3)",
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Test vakaları arasında bekleme süresi (saniye)",
    )
    parser.add_argument(
        "--case-retries",
        type=int,
        default=2,
        help="Geçici API hatalarında vaka bazlı ek deneme sayısı",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Daha önce hatasız tamamlanan vakaları atla",
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="API çağırmadan mevcut JSON sonuçlarından özet tabloyu yeniden üret",
    )
    args = parser.parse_args()

    versions = [v.strip().lower() for v in args.versions.split(",") if v.strip()]
    for ver in versions:
        if ver not in VALID_VERSIONS:
            raise ValueError(f"Geçersiz sürüm: {ver}. İzin verilenler: {VALID_VERSIONS}")

    with args.cases.open("r", encoding="utf-8") as fh:
        cases = json.load(fh)

    if not args.summarize_only:
        client = LLMClient()
        print(
            f"Başlatılıyor: sağlayıcı={client.provider}, model={client.model}, "
            f"sürümler={versions}, vaka_sayısı={len(cases)}, delay={args.delay}s"
        )
        try:
            for ver in versions:
                out_path = args.results_dir / f"results_{ver}.json"
                existing = load_existing_records(out_path) if args.resume else {}
                ordered_records: List[Dict[str, Any]] = []
                print(f"\n--- {ver.upper()} çalıştırılıyor ---")

                for idx, tc in enumerate(cases, start=1):
                    tc_id = tc["id"]
                    prev = existing.get(tc_id)
                    if args.resume and prev and not prev.get("error"):
                        ordered_records.append(prev)
                        print(f"[{ver} {idx:02d}/{len(cases)}] {tc_id} atlandı (--resume).")
                        continue

                    print(f"[{ver} {idx:02d}/{len(cases)}] {tc_id} ({tc['group']}) ...", end=" ", flush=True)
                    rec = run_single_case(client, ver, tc, case_retries=args.case_retries)
                    ordered_records.append(rec)
                    # Her vakadan sonra diske kaydet
                    save_json(out_path, ordered_records)

                    if rec.get("error"):
                        print(f"HATA -> {rec['error'][:120]}")
                    else:
                        m = rec["metrics"]
                        status_str = rec["report"]["status"] if rec.get("report") else "free-text"
                        print(
                            f"OK | şema={rec['schema_valid']} | durum={status_str} | "
                            f"kw={m['keyword_hit']} | pass={m['case_passed']} | "
                            f"{rec['latency_ms']:.0f}ms | {rec['total_tokens']} tok"
                        )

                    if idx < len(cases) and args.delay > 0:
                        time.sleep(args.delay)
        except KeyboardInterrupt:
            print("\nKullanıcı tarafından durduruldu. Tamamlanan vakalar kaydedildi; --resume ile devam edebilirsin.")

    all_present = [v for v in VALID_VERSIONS if (args.results_dir / f"results_{v}.json").exists()]
    summaries = write_summaries(all_present, cases, args.results_dir)
    print_summary_table(summaries)


if __name__ == "__main__":
    main()
