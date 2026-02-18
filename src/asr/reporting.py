from __future__ import annotations

from typing import Dict, List


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def render_report_markdown(results: Dict) -> str:
    lines: List[str] = []
    lines.append(f"# {results['title']}")
    lines.append("")
    lines.append("## Research Question")
    lines.append(results["research_question"])
    lines.append("")

    lines.append("## Systems")
    for system in results.get("systems", []):
        lines.append(f"- **{system['experiment']}**: {system.get('description', '')}")
    lines.append("")

    lines.append("## Test Metrics")
    for system in results.get("systems", []):
        lines.append(f"### {system['experiment']}")
        lines.append("")
        lines.append("| Split | WER | CER | RTF | p95 Latency (s) | Decode |")
        lines.append("|---|---:|---:|---:|---:|---|")
        metrics = system.get("metrics", {})
        for split, m in metrics.items():
            lines.append(
                "| {split} | {wer} | {cer} | {rtf} | {p95} | {decode} |".format(
                    split=split,
                    wer=_fmt(float(m.get("wer", 0.0))),
                    cer=_fmt(float(m.get("cer", 0.0))),
                    rtf=_fmt(float(m.get("rtf", 0.0))),
                    p95=_fmt(float(m.get("p95_latency_sec", 0.0))),
                    decode=m.get("decode_strategy", "n/a"),
                )
            )

        eff = system.get("efficiency", {})
        if eff:
            lines.append("")
            lines.append(
                f"Efficiency: tokens/sec={_fmt(float(eff.get('tokens_per_sec', 0.0)))} | "
                f"GPU-hours={_fmt(float(eff.get('gpu_hours', 0.0)))}"
            )
        lines.append("")

    sig = results.get("significance", [])
    if sig:
        lines.append("## Paired Bootstrap WER Significance")
        lines.append("| Comparison | Split | Mean diff (worse-better) | 95% CI | p-value |")
        lines.append("|---|---|---:|---|---:|")
        for row in sig:
            ci = row.get("ci95", [0.0, 0.0])
            lines.append(
                "| {comparison} | {split} | {mean_diff} | [{ci_low}, {ci_high}] | {p_value} |".format(
                    comparison=row.get("comparison", ""),
                    split=row.get("split", ""),
                    mean_diff=_fmt(float(row.get("mean_wer_diff_worse_minus_better", 0.0))),
                    ci_low=_fmt(float(ci[0])),
                    ci_high=_fmt(float(ci[1])),
                    p_value=_fmt(float(row.get("p_value", 1.0))),
                )
            )
        lines.append("")

    lines.append("## Artifacts")
    lines.append("- `artifacts/results.json`")
    lines.append("- `artifacts/report.md`")
    lines.append("")

    return "\n".join(lines)
