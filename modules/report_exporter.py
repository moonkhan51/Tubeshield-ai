"""Markdown and JSON export helpers for TubeShield AI reports."""

from datetime import datetime, timezone
import json
from typing import Any


def export_report_markdown(
    channel_info: dict[str, Any],
    risk_report: dict[str, Any],
    metadata_report: dict[str, Any] | None = None,
    policy_report: dict[str, Any] | None = None,
    semantic_report: dict[str, Any] | None = None,
) -> str:
    """Render a readable, advisory Markdown channel health report."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    title = channel_info.get("title") or channel_info.get("channel_id") or "Unknown Channel"
    channel_id = channel_info.get("channel_id") or "Unavailable"
    summary = risk_report.get("summary") or {}

    lines = [
        f"# TubeShield AI Report — {title}",
        "",
        f"Generated: {generated_at}",
        "",
        "> **Disclaimer:** This report is advisory only. TubeShield AI is not an official "
        "YouTube system, does not determine monetization eligibility, and cannot predict "
        "strikes or enforcement outcomes.",
        "",
        "## Channel Overview",
        "",
        f"- **Channel:** {title}",
        f"- **Channel ID:** `{channel_id}`",
        f"- **Overall indicator:** {summary.get('level', 'NOT ASSESSED')} ({summary.get('status', 'NOT ASSESSED')})",
        f"- **Confidence:** {summary.get('confidence', 'NOT ASSESSED')}",
        f"- **Summary:** {summary.get('text', '')}",
    ]

    if channel_info.get("subscriber_count") is not None:
        lines.append(f"- **Subscribers:** {channel_info['subscriber_count']:,}")
    if channel_info.get("view_count") is not None:
        lines.append(f"- **Channel views:** {channel_info['view_count']:,}")
    if metadata_report and metadata_report.get("format_summary"):
        fmt = metadata_report["format_summary"]
        lines.append(
            f"- **Format mix:** {fmt.get('shorts_count', 0)} Shorts / "
            f"{fmt.get('long_form_count', 0)} long-form / "
            f"{fmt.get('unknown_duration_count', 0)} unknown duration"
        )
    if semantic_report and semantic_report.get("embedding_method"):
        lines.append(f"- **Semantic method:** `{semantic_report['embedding_method']}`")

    lines.extend(["", "## Executive Dimension Breakdown", ""])
    breakdown = risk_report.get("dimension_breakdown") or []
    if breakdown:
        lines.append("| Dimension | Status | Level | Findings | Notes |")
        lines.append("| --- | --- | --- | --- | --- |")
        for row in breakdown:
            lines.append(
                f"| {row.get('dimension', '')} | {row.get('status', '')} | "
                f"{row.get('level', '')} | {row.get('findings', 0)} | "
                f"{str(row.get('notes', '')).replace('|', '/')} |"
            )
    else:
        lines.append("No dimension breakdown available.")

    lines.extend(["", "## Evidence and Affected Videos", ""])
    evidence = risk_report.get("evidence") or []
    if evidence:
        for item in evidence:
            ev_type = str(item.get("type") or "").replace("_", " ").title()
            lines.append(
                f"### {item.get('category', 'general').title()}: {ev_type} (`{item.get('evidence_id', '')}`)"
            )
            lines.append("")
            if item.get("video_titles"):
                lines.append(f"- **Affected videos:** {', '.join(item['video_titles'])}")
            if item.get("video_ids"):
                lines.append(f"- **Video IDs:** {', '.join(item['video_ids'])}")
            if item.get("policy_url"):
                lines.append(
                    f"- **Policy reference:** [{item.get('policy_title', 'YouTube Policy')}]({item['policy_url']})"
                )
            if item.get("phrase"):
                lines.append(f"- **Repeated text:** `{item['phrase']}`")
            if item.get("confidence"):
                lines.append(f"- **Confidence:** {item['confidence']}")
            if item.get("why_it_matters"):
                lines.append(f"- **Why it matters:** {item['why_it_matters']}")
            for excerpt in item.get("excerpts") or []:
                label = excerpt.get("video_title") or excerpt.get("section") or "excerpt"
                lines.append(f"  - *{label}:* {excerpt.get('text', '')}")
            lines.append("")
    else:
        lines.append(
            "No findings were detected in the available evidence; missing inputs remain NOT ASSESSED."
        )
        lines.append("")

    lines.extend(["## Evidence-Linked Recommendations", ""])
    recs = risk_report.get("recommendations") or []
    if recs:
        for rec in recs:
            ev_ids = ", ".join(rec.get("evidence_ids") or [])
            lines.append(f"- {rec.get('text', '')} *(evidence: {ev_ids})*")
    else:
        lines.append("- No evidence-linked remediation items were triggered.")

    lines.extend(["", "## Official Policy References", ""])
    refs = risk_report.get("policy_references") or []
    if refs:
        for ref in refs:
            lines.append(
                f"- [{ref['title']}]({ref['url']}) *(reviewed {ref['reviewed_on']})*"
            )
    elif risk_report.get("policy_reference"):
        ref = risk_report["policy_reference"]
        lines.append(
            f"- [YouTube channel monetization policies]({ref['url']}) *(reviewed {ref['reviewed_on']})*"
        )
    if policy_report and policy_report.get("policy_catalog_reviewed_on"):
        lines.append("")
        lines.append(f"Policy catalog reviewed on: {policy_report['policy_catalog_reviewed_on']}")

    lines.extend(["", "## Coverage and Limitations", ""])
    for limitation in risk_report.get("limitations") or []:
        lines.append(f"- {limitation}")

    return "\n".join(lines).strip() + "\n"


def export_report_json(
    channel_info: dict[str, Any],
    content_report: dict[str, Any],
    visual_report: dict[str, Any],
    metadata_report: dict[str, Any] | None = None,
    policy_report: dict[str, Any] | None = None,
    semantic_report: dict[str, Any] | None = None,
    risk_report: dict[str, Any] | None = None,
) -> str:
    """Serialize all analysis reports into a structured JSON document."""
    payload = {
        "schema_version": "1.0",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "disclaimer": (
            "Advisory analysis only. Not an official YouTube system and cannot "
            "predict monetization eligibility, strikes, or enforcement outcomes."
        ),
        "channel": channel_info,
        "risk_intelligence": risk_report,
        "content_analysis": content_report,
        "visual_analysis": visual_report,
        "metadata_intelligence": metadata_report,
        "policy_intelligence": policy_report,
        "semantic_intelligence": semantic_report,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)
