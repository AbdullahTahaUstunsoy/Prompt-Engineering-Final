"""eval/results altındaki gerçek JSON çıktılarından rapor grafiklerini üretir."""

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "eval" / "results"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

sys.path.insert(0, str(ROOT_DIR))
from src.rag import load_rules


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def plot_quality_metrics(summaries: list[dict]) -> None:
    metrics = [
        ("schema_valid_rate", "Şema%"),
        ("keyword_hit_rate", "Anahtar%"),
        ("language_accuracy", "Dil%"),
        ("status_accuracy", "Durum%"),
        ("edge_case_accuracy", "Edge%"),
        ("injection_detect_rate", "Inj%"),
        ("line_hit_rate", "Satır%"),
        ("rule_recall", "Kural%"),
        ("case_pass_rate", "Pass%"),
    ]
    colors = {"v1": "#94a3b8", "v2": "#2563eb", "v3": "#0f766e"}
    labels = {
        "v1": "v1 (Zero-Shot)",
        "v2": "v2 (Few-Shot + Şema)",
        "v3": "v3 (RAG + 3-Step Chain)",
    }

    fig, ax = plt.subplots(figsize=(12, 5.6))
    x = list(range(len(metrics)))
    width = 0.26

    for idx, s in enumerate(summaries):
        ver = s["version"]
        vals = [s.get(key) for key, _ in metrics]
        plot_vals = [0.0 if v is None else float(v) for v in vals]
        positions = [xi + (idx - 1) * width for xi in x]
        bars = ax.bar(positions, plot_vals, width=width, color=colors[ver], label=labels[ver])

        for bar, orig in zip(bars, vals):
            if orig is None:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    2.0,
                    "N/A",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color="#475569",
                    rotation=90,
                )
            elif orig in (0.0, 94.4, 95.5, 100.0):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    float(orig) + 1.5,
                    f"{orig:.1f}" if orig != 100.0 else "100",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color="#1e293b",
                )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics], fontsize=10)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Oran (%)", fontsize=11)
    ax.set_title(
        "CodeAudit AI — Prompt Sürümlerine Göre Kalite Metrikleri (18 Vaka, gemini-3.5-flash-lite)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", ncol=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "quality_metrics.png", dpi=180)
    plt.close(fig)


def plot_latency_and_tokens(summaries: list[dict]) -> None:
    versions = [s["version"].upper() for s in summaries]
    latencies = [float(s["avg_latency_ms"]) for s in summaries]
    total_tokens = [int(s["total_tokens"]) for s in summaries]
    avg_tokens = [float(s["avg_total_tokens"]) for s in summaries]
    colors = ["#94a3b8", "#2563eb", "#0f766e"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))

    bars1 = ax1.bar(versions, latencies, color=colors, width=0.55)
    ax1.set_ylabel("Ortalama Süre (ms)", fontsize=10.5)
    ax1.set_title("Ortalama Yanıt Süresi", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(0, max(latencies) * 1.22)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for b, val in zip(bars1, latencies):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            val + max(latencies) * 0.025,
            f"{val:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    bars2 = ax2.bar(versions, total_tokens, color=colors, width=0.55)
    ax2.set_ylabel("Toplam Token (18 Vaka)", fontsize=10.5)
    ax2.set_title("Toplam ve Vaka Başına Token Maliyeti", fontsize=11.5, fontweight="bold")
    ax2.set_ylim(0, max(total_tokens) * 1.24)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for b, tot, avg in zip(bars2, total_tokens, avg_tokens):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            tot + max(total_tokens) * 0.025,
            f"{tot:,}\n(ort. {avg:.1f})".replace(",", "."),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle(
        "CodeAudit AI — Gecikme ve Token Maliyeti Karşılaştırması",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "latency_vs_tokens.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_v3_before_after(snapshot: dict, v3_after_sum: dict, v3_after_cases: list[dict]) -> None:
    b_sum = snapshot["v3_summary_before"]
    b_cases = {r["id"]: r for r in snapshot["cases_before"]}
    a_cases = {r["id"]: r for r in v3_after_cases if r["id"] in b_cases}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))

    # Sol: Genel v3 kalite oranları
    metric_names = ["Anahtar%", "Durum%", "Edge%", "Pass%"]
    before_vals = [
        b_sum["keyword_hit_rate"],
        b_sum["status_accuracy"],
        b_sum["edge_case_accuracy"],
        b_sum["case_pass_rate"],
    ]
    after_vals = [
        v3_after_sum["keyword_hit_rate"],
        v3_after_sum["status_accuracy"],
        v3_after_sum["edge_case_accuracy"],
        v3_after_sum["case_pass_rate"],
    ]
    x = list(range(len(metric_names)))
    w = 0.34
    bars_b = ax1.bar([xi - w / 2 for xi in x], before_vals, width=w, color="#f59e0b", label="Önce (Push 9)")
    bars_a = ax1.bar([xi + w / 2 for xi in x], after_vals, width=w, color="#0f766e", label="Sonra (Push 10)")
    for b in list(bars_b) + list(bars_a):
        val = b.get_height()
        ax1.text(
            b.get_x() + b.get_width() / 2,
            val + 1.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_names)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Oran (%)")
    ax1.set_title("Genel v3 Kalite Artışı", fontsize=11.5, fontweight="bold")
    ax1.legend(frameon=False, loc="lower right")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Sağ: TC17 ve TC18 token karşılaştırması
    case_ids = sorted(b_cases.keys())
    tok_b = [int(b_cases[cid]["total_tokens"]) for cid in case_ids]
    tok_a = [int(a_cases[cid]["total_tokens"]) for cid in case_ids]
    xc = list(range(len(case_ids)))
    tb = ax2.bar([xi - w / 2 for xi in xc], tok_b, width=w, color="#f59e0b", label="Önce")
    ta = ax2.bar([xi + w / 2 for xi in xc], tok_a, width=w, color="#0f766e", label="Sonra")
    for b in list(tb) + list(ta):
        val = int(b.get_height())
        ax2.text(
            b.get_x() + b.get_width() / 2,
            val + 60,
            f"{val}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax2.set_xticks(xc)
    ax2.set_xticklabels([f"{cid}\n(short-circuit)" if cid == "TC17" else f"{cid}\n(Adım 2 aktif)" for cid in case_ids])
    ax2.set_ylim(0, max(tok_b + tok_a) * 1.24)
    ax2.set_ylabel("Toplam Token")
    ax2.set_title("TC17 & TC18 Token Değişimi", fontsize=11.5, fontweight="bold")
    ax2.legend(frameon=False, loc="upper right")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "v3 Hedefli Optimizasyon Etkisi (Before / After)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "v3_optimization_before_after.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    order = {"v1": 0, "v2": 1, "v3": 2}
    summaries = sorted(load_json(RESULTS_DIR / "summary.json"), key=lambda s: order[s["version"]])
    snapshot = load_json(RESULTS_DIR / "v3_before_opt_snapshot.json")
    v3_after_cases = load_json(RESULTS_DIR / "results_v3.json")
    v3_after_sum = next(s for s in summaries if s["version"] == "v3")

    plot_quality_metrics(summaries)
    plot_latency_and_tokens(summaries)
    plot_v3_before_after(snapshot, v3_after_sum, v3_after_cases)

    rules = load_rules()
    cases = load_json(ROOT_DIR / "eval" / "test_cases.json")
    print(f"Grafikler üretildi -> {FIGURES_DIR}")
    for p in sorted(FIGURES_DIR.glob("*.png")):
        print(f" - {p.name} ({p.stat().st_size} byte)")
    print(f"Bilgi tabanı kural sayısı: {len(rules)} | Test vakası sayısı: {len(cases)}")


if __name__ == "__main__":
    main()
