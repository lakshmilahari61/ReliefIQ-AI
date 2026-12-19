"""PDF and CSV recovery report generation service using ReportLab."""
from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import BaseConfig
from models.ml_model import get_model_metadata
from services.allocation_service import generate_allocation_recommendations
from services.prediction_service import build_district_summaries, get_all_gap_records, get_dashboard_payload

# Brand palette matching the web dashboard
NAVY = colors.HexColor("#0f1f3d")
BLUE = colors.HexColor("#2563eb")
SLATE = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#f1f5f9")
BORDER = colors.HexColor("#cbd5e1")
RED = colors.HexColor("#dc2626")
RED_BG = colors.HexColor("#fee2e2")
ORANGE = colors.HexColor("#d97706")
ORANGE_BG = colors.HexColor("#fef3c7")
GREEN = colors.HexColor("#059669")
GREEN_BG = colors.HexColor("#d1fae5")
INFO_BG = colors.HexColor("#dbeafe")
INFO_TXT = colors.HexColor("#1d4ed8")


def _priority_colors(priority: str) -> tuple[Any, Any]:
    if priority == "Critical":
        return RED_BG, RED
    if priority == "High":
        return ORANGE_BG, ORANGE
    if priority == "Medium":
        return INFO_BG, INFO_TXT
    if priority == "Low":
        return LIGHT_BG, SLATE
    return GREEN_BG, GREEN


def _draw_footer(canvas, doc) -> None:
    canvas.saveState()
    page_w, _ = landscape(A4)
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(1.4 * cm, 1.15 * cm, page_w - 1.4 * cm, 1.15 * cm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(SLATE)
    canvas.drawString(
        1.4 * cm,
        0.7 * cm,
        "ReliefIQ AI · Simulated Hackathon Demonstration Report (DIS05) — Not for real emergency operations.",
    )
    canvas.drawRightString(page_w - 1.4 * cm, 0.7 * cm, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf_report() -> io.BytesIO:
    """Build a polished multi-section PDF recovery resource gap report."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        leftMargin=1.4 * cm,
        rightMargin=1.4 * cm,
        topMargin=1.3 * cm,
        bottomMargin=1.6 * cm,
        title="ReliefIQ AI — Disaster Recovery Resource Gap Report",
        author="ReliefIQ AI",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleBrand",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=17.5,
        textColor=colors.white,
        alignment=0,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "SubtitleBrand",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        textColor=colors.HexColor("#cbd5e1"),
        alignment=0,
    )
    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        textColor=NAVY,
        spaceBefore=12,
        spaceAfter=6,
    )
    note_style = ParagraphStyle(
        "Notice",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        textColor=colors.HexColor("#92400e"),
        leading=11,
    )
    body_style = ParagraphStyle(
        "BodySmall",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        textColor=SLATE,
        leading=10.5,
    )

    dashboard = get_dashboard_payload()
    gap_records = get_all_gap_records()
    district_summaries = build_district_summaries(gap_records)
    alloc_plan = generate_allocation_recommendations(persist=False)
    model_meta = get_model_metadata()
    metrics = model_meta.get("metrics", {})
    generated_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    story: list[Any] = []

    # Header Banner
    banner_data = [
        [
            Paragraph("ReliefIQ AI — Disaster Recovery Resource Gap Report", title_style),
            Paragraph(
                f"<b>Generated:</b> {generated_str}<br/>"
                f"<b>Track:</b> {BaseConfig.TRACK_LABEL}<br/>"
                f"<b>Status:</b> Simulated Demo Report",
                ParagraphStyle("RightMeta", parent=subtitle_style, alignment=2, fontSize=8.5, leading=12),
            ),
        ],
        [
            Paragraph(BaseConfig.APP_TAGLINE, subtitle_style),
            Paragraph("", subtitle_style),
        ],
    ]
    banner = Table(banner_data, colWidths=[18.2 * cm, 8.7 * cm])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (-1, 0), 12),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 11),
                ("SPAN", (1, 0), (1, 1)),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 0.3 * cm))

    # Simulated Data Disclaimer Box
    disclaimer_box = Table(
        [[Paragraph(f"<b>DISCLAIMER:</b> {BaseConfig.SIMULATED_NOTICE}", note_style)]],
        colWidths=[26.9 * cm],
    )
    disclaimer_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fffbeb")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#fcd34d")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(disclaimer_box)

    # Executive KPI Summary
    story.append(Paragraph("1. Executive Recovery Summary", section_style))
    kpis = dashboard["kpis"]
    kpi_data = [
        [
            "Affected Districts",
            "Inventory Entries",
            "Predicted Demand (All Units)",
            "Total Shortage (All Units)",
            "Critical Alerts",
            "Urgent Districts",
        ],
        [
            str(kpis["total_districts"]),
            str(kpis["total_resources_tracked"]),
            f"{int(kpis['total_predicted_demand']):,}",
            f"{int(kpis['total_shortage']):,}",
            str(kpis["critical_alerts_count"]),
            str(kpis["urgent_districts_count"]),
        ],
    ]
    kpi_table = Table(kpi_data, colWidths=[4.48 * cm] * 6)
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
                ("TEXTCOLOR", (0, 0), (-1, 0), SLATE),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 1), (-1, 1), 13.5),
                ("TEXTCOLOR", (0, 1), (2, 1), NAVY),
                ("TEXTCOLOR", (3, 1), (4, 1), RED),
                ("TEXTCOLOR", (5, 1), (5, 1), ORANGE),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(kpi_table)

    # Model Evaluation Metrics
    story.append(Paragraph("2. Machine Learning Model Evaluation Metrics (Synthetic Hold-Out Test Split)", section_style))
    ml_data = [
        ["Algorithm", "Dataset Size", "Train / Test Split", "MAE", "RMSE", "R² Score", "5-Fold CV R²"],
        [
            "RandomForestRegressor (log1p)",
            f"{model_meta.get('dataset_records', 0):,} records",
            f"{model_meta.get('train_records', 0):,} / {model_meta.get('test_records', 0):,}",
            f"{metrics.get('mae', 0):,.2f}",
            f"{metrics.get('rmse', 0):,.2f}",
            f"{metrics.get('r2', 0):.4f}",
            f"{metrics.get('cv_r2_mean', 0):.4f} ± {metrics.get('cv_r2_std', 0):.4f}",
        ],
    ]
    ml_table = Table(ml_data, colWidths=[6.2 * cm, 3.3 * cm, 3.6 * cm, 3.1 * cm, 3.1 * cm, 3.1 * cm, 4.5 * cm])
    ml_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, 1), 8.5),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(ml_table)
    story.append(Spacer(1, 0.15 * cm))
    story.append(
        Paragraph(
            f"<i>{model_meta.get('simulated_disclaimer', '')} "
            f"Zero data leakage: {model_meta.get('data_leakage_note', '')}</i>",
            body_style,
        )
    )

    # District Overview Table
    story.append(Paragraph("3. District-Wise Resource Gap Overview", section_style))
    dist_header = [
        "District",
        "Disaster",
        "Sev.",
        "Affected Pop.",
        "Day",
        "Road Access",
        "Avg Shortage %",
        "Critical Items",
        "Priority",
    ]
    dist_rows = [dist_header]
    dist_style_cmds: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8),
        ("FONTSIZE", (0, 1), (-1, -1), 8),
        ("ALIGN", (2, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for idx, d in enumerate(district_summaries, start=1):
        dist_rows.append(
            [
                d["district_name"],
                d["disaster_type"],
                f"{d['disaster_severity']}/5",
                f"{int(d['affected_population']):,}",
                f"D{d['days_since_disaster']}",
                f"{int(d['road_accessibility'] * 100)}%",
                f"{d['avg_shortage_percentage']:.1f}%",
                str(d["critical_count"]),
                d["worst_priority"],
            ]
        )
        if idx % 2 == 0:
            dist_style_cmds.append(("BACKGROUND", (0, idx), (-2, idx), LIGHT_BG))
        bg, fg = _priority_colors(d["worst_priority"])
        dist_style_cmds.append(("BACKGROUND", (8, idx), (8, idx), bg))
        dist_style_cmds.append(("TEXTCOLOR", (8, idx), (8, idx), fg))
        dist_style_cmds.append(("FONTNAME", (8, idx), (8, idx), "Helvetica-Bold"))

    dist_table = Table(
        dist_rows,
        colWidths=[4.5 * cm, 3.0 * cm, 1.8 * cm, 3.2 * cm, 1.7 * cm, 2.7 * cm, 3.2 * cm, 2.8 * cm, 4.0 * cm],
        repeatRows=1,
    )
    dist_table.setStyle(TableStyle(dist_style_cmds))
    story.append(dist_table)

    # Detailed Resource Gap Table
    story.append(Paragraph("4. Detailed Predicted Demand vs. Inventory Availability", section_style))
    gap_header = [
        "District",
        "Category",
        "Predicted Demand",
        "Available Stock",
        "Gap (D - A)",
        "Shortage %",
        "Status",
        "Priority",
    ]
    gap_rows = [gap_header]
    gap_style_cmds: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("ALIGN", (2, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    for idx, r in enumerate(gap_records, start=1):
        unit = r["unit"]
        gap_rows.append(
            [
                r["district_name"],
                r["resource_category"],
                f"{int(r['predicted_demand']):,} {unit}",
                f"{int(r['available_inventory']):,} {unit}",
                f"{int(r['resource_gap']):+,} {unit}",
                f"{r['shortage_percentage']:.1f}%",
                r["status"],
                r["priority"],
            ]
        )
        if idx % 2 == 0:
            gap_style_cmds.append(("BACKGROUND", (0, idx), (-2, idx), LIGHT_BG))
        bg, fg = _priority_colors(r["priority"])
        gap_style_cmds.append(("BACKGROUND", (7, idx), (7, idx), bg))
        gap_style_cmds.append(("TEXTCOLOR", (7, idx), (7, idx), fg))
        gap_style_cmds.append(("FONTNAME", (7, idx), (7, idx), "Helvetica-Bold"))

    gap_table = Table(
        gap_rows,
        colWidths=[3.8 * cm, 3.2 * cm, 4.1 * cm, 4.0 * cm, 4.1 * cm, 2.3 * cm, 2.7 * cm, 2.7 * cm],
        repeatRows=1,
    )
    gap_table.setStyle(TableStyle(gap_style_cmds))
    story.append(gap_table)

    # Allocation Recommendations Table
    story.append(Paragraph("5. Priority-Based Resource Allocation Recommendations", section_style))
    story.append(Paragraph(alloc_plan["disclaimer"], body_style))
    story.append(Spacer(1, 0.2 * cm))

    alloc_recs = alloc_plan["recommendations"][:24]
    if alloc_recs:
        alloc_header = [
            "District",
            "Resource",
            "Priority",
            "Shortage Req.",
            "Transfer Pool",
            "Suggested Alloc.",
            "Remaining Gap",
            "Source Summary",
        ]
        alloc_rows = [alloc_header]
        alloc_style_cmds: list[Any] = [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.2),
            ("ALIGN", (2, 0), (6, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]
        for idx, rec in enumerate(alloc_recs, start=1):
            unit = rec["unit"]
            alloc_rows.append(
                [
                    rec["district_name"],
                    rec["resource_category"],
                    rec["priority"],
                    f"{int(rec['required_quantity']):,} {unit}",
                    f"{int(rec['available_quantity']):,}",
                    f"{int(rec['suggested_allocation']):,}",
                    f"{int(rec['remaining_shortage']):,}",
                    Paragraph(rec["source_summary"], ParagraphStyle("CellWrap", fontSize=6.8, leading=8.5, textColor=SLATE)),
                ]
            )
            if idx % 2 == 0:
                alloc_style_cmds.append(("BACKGROUND", (0, idx), (-1, idx), LIGHT_BG))
            bg, fg = _priority_colors(rec["priority"])
            alloc_style_cmds.append(("BACKGROUND", (2, idx), (2, idx), bg))
            alloc_style_cmds.append(("TEXTCOLOR", (2, idx), (2, idx), fg))
            alloc_style_cmds.append(("FONTNAME", (2, idx), (2, idx), "Helvetica-Bold"))

        alloc_table = Table(
            alloc_rows,
            colWidths=[3.4 * cm, 2.8 * cm, 2.2 * cm, 3.2 * cm, 2.5 * cm, 2.7 * cm, 2.5 * cm, 7.6 * cm],
            repeatRows=1,
        )
        alloc_table.setStyle(TableStyle(alloc_style_cmds))
        story.append(alloc_table)
    else:
        story.append(Paragraph("No active resource shortages require allocation at this time.", body_style))

    story.append(Spacer(1, 0.3 * cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=BORDER))
    story.append(Spacer(1, 0.15 * cm))
    story.append(
        Paragraph(
            "Generated by <b>ReliefIQ AI</b> — AI-Based Disaster Recovery Resource Gap Prediction System. "
            "All figures are simulated for hackathon demonstration and educational evaluation.",
            body_style,
        )
    )

    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    buffer.seek(0)
    return buffer


def generate_csv_report() -> io.StringIO:
    """Export current district-by-resource gap analysis as CSV."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "District",
            "Code",
            "Region",
            "Disaster Type",
            "Severity (1-5)",
            "Affected Population",
            "Days Since Disaster",
            "Road Accessibility",
            "Resource Category",
            "Unit",
            "Predicted Demand",
            "Available Inventory",
            "Resource Gap (Demand - Available)",
            "Shortage %",
            "Status",
            "Priority",
        ]
    )
    for r in get_all_gap_records():
        writer.writerow(
            [
                r["district_name"],
                r["district_code"],
                r["region"],
                r["disaster_type"],
                r["disaster_severity"],
                r["affected_population"],
                r["days_since_disaster"],
                r["road_accessibility"],
                r["resource_category"],
                r["unit"],
                int(r["predicted_demand"]),
                int(r["available_inventory"]),
                int(r["resource_gap"]),
                r["shortage_percentage"],
                r["status"],
                r["priority"],
            ]
        )
    output.seek(0)
    return output
