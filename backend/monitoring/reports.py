from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from django.core.files.base import ContentFile
from django.utils import timezone
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from ml.inference import DISCLAIMER
from ml.preprocessing import clean_ecg, resample_to, to_millivolts
from ml import config as MC

from .models import MonitoringSession, SessionReport

BLUE, ORANGE, AQUA, TEXT2 = "#257de0", "#f47230", "#00b894", "#666666"
RISK_HEX = {"Low": "#0a7d2c", "Moderate": "#b26b00", "High": "#c62828"}


def _fig_to_image(fig, width_mm):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img = Image(buf)
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth = width_mm * mm
    img.drawHeight = width_mm * mm * ratio
    return img


def _style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.tick_params(colors=TEXT2, labelsize=7)


def trend_figure(segs):
    t = [timezone.localtime(s.created_at).replace(tzinfo=None) for s in segs]
    series = [("Heart rate (bpm)", [s.heart_rate for s in segs], BLUE),
              ("SpO2 (%)", [s.spo2 for s in segs], AQUA),
              ("Respiration (/min)", [s.respiration_rate for s in segs], ORANGE),
              ("Abnormal beats (%)", [100 * s.abnormal_burden for s in segs], "#c62828")]
    fig, axes = plt.subplots(4, 1, figsize=(7.2, 5.2), sharex=True)
    for ax, (label, vals, col) in zip(axes, series):
        pts = [(a, b) for a, b in zip(t, vals) if b is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=1.6, marker="o", ms=2.5)
        else:
            ax.text(0.5, 0.5, "not measured", transform=ax.transAxes, ha="center", color=TEXT2, fontsize=8)
        ax.set_ylabel(label, fontsize=7, color="#191919")
        _style_axes(ax)
    import matplotlib.dates as mdates
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def ecg_figure(seg):
    x = to_millivolts(seg.ecg, seg.units)
    x = clean_ecg(resample_to(x, seg.fs, MC.FS), MC.FS)
    t = np.arange(len(x)) / MC.FS
    fig, ax = plt.subplots(figsize=(7.2, 2.0))
    ax.plot(t, x, color="#191919", lw=0.7)
    for b in seg.result.get("beats", []):
        i = min(int(round(b["t"] * MC.FS)), len(x) - 1)
        ax.plot(b["t"], x[i], "o", ms=5, color="#c62828" if b["abnormal"] else AQUA,
                markeredgecolor="white", markeredgewidth=0.8)
    ax.set_xlabel("Time (s)", fontsize=7)
    ax.set_ylabel("mV (filtered)", fontsize=7)
    _style_axes(ax)
    fig.tight_layout()
    return fig


def build_session_pdf(session: MonitoringSession) -> bytes:
    segs = list(session.segments.order_by("created_at"))
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=16, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9, leading=12)
    small = ParagraphStyle("s", parent=body, fontSize=7.5, leading=10, textColor=colors.HexColor(TEXT2))

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=15 * mm, bottomMargin=15 * mm,
                            title=f"Bio-Digital Twin report - session {session.pk}")
    story = [Paragraph("Bio-Digital Twin - Monitoring Report", h1)]
    p = session.patient
    meta = [["Patient", f"{p.code} {('- ' + p.display_name) if p.display_name else ''}",
             "Session", f"#{session.pk} ({session.get_source_display()})"],
            ["Age / sex", f"{p.age or '-'} / {p.get_sex_display()}",
             "Device", str(session.device) if session.device else "-"],
            ["Started", timezone.localtime(session.started_at).strftime("%d %b %Y %H:%M:%S"),
             "Generated", timezone.localtime().strftime("%d %b %Y %H:%M:%S")]]
    t = Table(meta, colWidths=[24 * mm, 62 * mm, 24 * mm, 62 * mm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.5),
                           ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor(TEXT2)),
                           ("TEXTCOLOR", (2, 0), (2, -1), colors.HexColor(TEXT2)),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    story += [t, Spacer(1, 4)]
    disc = Table([[Paragraph(f"<b>Not a diagnosis.</b> {DISCLAIMER}", small)]], colWidths=[172 * mm])
    disc.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#b26b00")),
                              ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff8eb"))]))
    story += [disc]

    if not segs:
        story.append(Paragraph("No analysed segments in this session.", body))
        doc.build(story)
        return buf.getvalue()

    hr = [s.heart_rate for s in segs if s.heart_rate]
    sp = [s.spo2 for s in segs if s.spo2 is not None]
    rr = [s.respiration_rate for s in segs if s.respiration_rate is not None]
    beats = sum(s.beats_analysed for s in segs)
    abn = sum(s.abnormal_beats for s in segs)
    order = {"Low": 0, "Moderate": 1, "High": 2}
    worst = max(segs, key=lambda s: (s.risk_score, order[s.risk_level], s.abnormal_burden))
    dist = {k: sum(1 for s in segs if s.risk_level == k) for k in order}

    def rng(v, f="{:.0f}"):
        return f"{f.format(np.mean(v))} ({f.format(min(v))}-{f.format(max(v))})" if v else "not measured"

    story.append(Paragraph("Session summary", h2))
    summary = [["Analysed segments", f"{len(segs)} ({sum(s.duration_s for s in segs) / 60:.1f} min)",
                "Beats analysed", f"{beats:,}"],
               ["Heart rate, mean (range)", rng(hr) + " bpm", "Abnormal beats", f"{abn:,} ({abn / max(beats, 1):.1%})"],
               ["SpO2, mean (range)", rng(sp) + (" %" if sp else ""), "Rejected segments",
                str(session.quality_events.count())],
               ["Respiration, mean (range)", rng(rr) + (" /min" if rr else ""), "Risk distribution",
                f"Low {dist['Low']} / Moderate {dist['Moderate']} / High {dist['High']}"]]
    t = Table(summary, colWidths=[40 * mm, 46 * mm, 32 * mm, 54 * mm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.5),
                           ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cccccc")),
                           ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f4f6f8")),
                           ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f4f6f8"))]))
    story += [t]
    story.append(Paragraph("Trends", h2))
    story.append(_fig_to_image(trend_figure(segs), 172))

    res = worst.result
    sect = [Paragraph(
        f"Most significant segment - {timezone.localtime(worst.created_at).strftime('%H:%M:%S')} "
        f"(<font color='{RISK_HEX[worst.risk_level]}'>"
        f"{worst.risk_level} risk, score {worst.risk_score}</font>)", h2)]
    if worst.ecg:
        sect.append(_fig_to_image(ecg_figure(worst), 172))
        sect.append(Paragraph("Green = beat classified Normal, red = beat classified Abnormal.", small))
    rows = [["Parameter", "Value", "Points", "Bands (NEWS2-style)"]]
    for name, c in res["risk"]["components"].items():
        v = c["value"]
        shown = f"{v:.0%}" if name == "rhythm_burden" else f"{v:.0f}"
        rows.append([name.replace("_", " "), shown, str(c["points"]), Paragraph(c["bands"], small)])
    for m in res["risk"]["missing"]:
        rows.append([m.replace("_", " "), "not measured", "-", ""])
    t = Table(rows, colWidths=[34 * mm, 22 * mm, 14 * mm, 102 * mm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                           ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cccccc")),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f7")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    sect += [Spacer(1, 4), t]
    rh = res["rhythm"]
    sect.append(Paragraph(
        f"Rhythm: <b>{rh['label']}</b> - {rh['abnormal_beats']} of {rh['beats_analysed']} beats flagged "
        f"(confidence {rh['confidence']:.0%}, model {res['model_version']}, threshold {res['threshold']:.2f}).",
        body))
    ex = res.get("explanation")
    if ex:
        rows = [["Feature", "Value", "SHAP", "Effect"]] + [
            [f["feature"], f"{f['value']:.3f}", f"{f['shap']:+.3f}", f["direction"]] for f in ex["top_features"]]
        t = Table(rows, colWidths=[40 * mm, 28 * mm, 24 * mm, 50 * mm])
        t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                               ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cccccc")),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f7"))]))
        sect += [Paragraph(f"Explanation for the most abnormal beat (t = {ex['time_s']:.2f} s, "
                           f"P(Abnormal) = {ex['p_abnormal']:.2f}):", body), t]
    story.append(KeepTogether(sect))
    doc.build(story)
    return buf.getvalue()


def create_session_report(session: MonitoringSession) -> SessionReport:
    pdf = build_session_pdf(session)
    rep = SessionReport(session=session, segments_included=session.segments.count())
    rep.file.save(f"session_{session.pk}_{timezone.now():%Y%m%d_%H%M%S}.pdf", ContentFile(pdf), save=True)
    return rep
