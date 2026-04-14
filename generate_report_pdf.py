#!/usr/bin/env python3
"""
Generate a polished PDF of the Slow×High 360m BTC/USDT Strategy Report.
"""

import os
import re
from datetime import date
from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm, inch
pt = 1  # ReportLab's native unit is points; 1 pt == 1
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak,
    Table, TableStyle, Image, HRFlowable, Flowable
)
from reportlab.platypus.flowables import KeepTogether
from reportlab.lib.colors import HexColor, white, black

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = "/Users/francisbrankin/Desktop/TardisData"
MD_FILE  = os.path.join(BASE_DIR, "strategy_reports", "STRATEGY_REPORT_slow_x_high.md")
PDF_OUT  = os.path.join(BASE_DIR, "strategy_reports", "STRATEGY_REPORT_slow_x_high.pdf")
CHART_DIR = os.path.join(BASE_DIR, "backtests/output/strategy_report_v2")
HS_CHART_DIR = os.path.join(BASE_DIR, "backtests/output/high_sharpe_charts")

CHARTS = [
    # Summary / overview charts (approximate, derived from research)
    ("final_sharpe_comparison.png",     "Fig 1 — All Configurations Ranked by Sharpe"),
    ("final_winrate_vs_sharpe.png",     "Fig 2 — Win Rate vs Sharpe: Bubble size = Trades/yr"),
    # Real simulation charts for the high-Sharpe configs
    (None, "--- REAL SIMULATION DATA (from backtests/high_sharpe_charts.py) ---"),
    ("hs_fig1_equity_curves.png",       "Fig 3 — Cumulative P&L (bps): Baseline vs Production vs Trail vs Record (Sharpe 2.731)"),
    ("hs_fig2_year_returns.png",        "Fig 4 — Annual Returns by Year: All 4 Configurations"),
    ("hs_fig3_trade_distribution.png",  "Fig 5 — Trade P&L Distribution: Long vs Short per Config"),
    ("hs_fig4_drawdown.png",            "Fig 6 — Sequential Drawdown Profile: All 4 Configs"),
    # Supplementary charts from 6-config simulation
    ("report_fig2_yearly_returns.png",  "Fig 7 — Year-by-Year Returns Grid (6-config simulation)"),
    ("report_fig3_sharpe_vs_ann.png",   "Fig 8 — Sharpe vs Annual Return Scatter"),
    ("report_fig6_drawdown_profile.png","Fig 9 — Max Drawdown Comparison"),
]

# ── Colours ────────────────────────────────────────────────────────────────────
DARK_BLUE   = HexColor("#1A2744")
MID_BLUE    = HexColor("#2E4A8A")
ACCENT_BLUE = HexColor("#4A90D9")
LIGHT_BLUE  = HexColor("#EBF2FC")
DARK_GREY   = HexColor("#333333")
MID_GREY    = HexColor("#666666")
LIGHT_GREY  = HexColor("#F4F4F4")
RULE_GREY   = HexColor("#CCCCCC")
GREEN       = HexColor("#1A7A3C")
CODE_BG     = HexColor("#F0F0F0")
CODE_BORDER = HexColor("#D0D0D0")
HEADER_BG   = HexColor("#1A2744")
ALT_ROW     = HexColor("#EBF2FC")

# ── Page geometry ──────────────────────────────────────────────────────────────
PAGE_W, PAGE_H = A4           # 595 × 842 pt
MARGIN_LR = 50 * pt
MARGIN_TB = 60 * pt
CONTENT_W = PAGE_W - 2 * MARGIN_LR   # 495 pt

HEADER_H  = 28 * pt   # height of the dark header bar


# ── Header / Footer canvas callback ───────────────────────────────────────────
def on_page(canvas, doc):
    canvas.saveState()
    # Dark header bar
    canvas.setFillColor(HEADER_BG)
    canvas.rect(0, PAGE_H - HEADER_H, PAGE_W, HEADER_H, fill=1, stroke=0)
    # Title text (left)
    canvas.setFillColor(white)
    canvas.setFont("Helvetica-Bold", 9)
    canvas.drawString(MARGIN_LR, PAGE_H - HEADER_H + 9, "Slow×High 360m BTC/USDT — Strategy Report")
    # Page number (right)
    canvas.setFont("Helvetica", 9)
    page_str = f"Page {doc.page}"
    canvas.drawRightString(PAGE_W - MARGIN_LR, PAGE_H - HEADER_H + 9, page_str)
    canvas.restoreState()


# ── Stylesheet ─────────────────────────────────────────────────────────────────
def build_styles():
    base = getSampleStyleSheet()

    styles = {}

    styles["Title"] = ParagraphStyle(
        "Title",
        fontName="Helvetica-Bold",
        fontSize=32,
        textColor=DARK_BLUE,
        spaceAfter=12,
        alignment=TA_CENTER,
        leading=38,
    )
    styles["Subtitle"] = ParagraphStyle(
        "Subtitle",
        fontName="Helvetica",
        fontSize=14,
        textColor=MID_GREY,
        spaceAfter=8,
        alignment=TA_CENTER,
    )
    styles["TitleDate"] = ParagraphStyle(
        "TitleDate",
        fontName="Helvetica",
        fontSize=11,
        textColor=MID_GREY,
        spaceAfter=8,
        alignment=TA_CENTER,
    )
    styles["Tagline"] = ParagraphStyle(
        "Tagline",
        fontName="Helvetica-Bold",
        fontSize=13,
        textColor=GREEN,
        spaceAfter=6,
        alignment=TA_CENTER,
    )
    styles["H1"] = ParagraphStyle(
        "H1",
        fontName="Helvetica-Bold",
        fontSize=18,
        textColor=DARK_BLUE,
        spaceBefore=18,
        spaceAfter=8,
        leading=22,
    )
    styles["H2"] = ParagraphStyle(
        "H2",
        fontName="Helvetica-Bold",
        fontSize=14,
        textColor=DARK_BLUE,
        spaceBefore=14,
        spaceAfter=4,
        leading=18,
    )
    styles["H3"] = ParagraphStyle(
        "H3",
        fontName="Helvetica-Bold",
        fontSize=12,
        textColor=DARK_GREY,
        spaceBefore=10,
        spaceAfter=4,
        leading=15,
    )
    styles["Body"] = ParagraphStyle(
        "Body",
        fontName="Helvetica",
        fontSize=10,
        textColor=DARK_GREY,
        spaceBefore=3,
        spaceAfter=3,
        leading=14,
    )
    styles["Bullet"] = ParagraphStyle(
        "Bullet",
        fontName="Helvetica",
        fontSize=10,
        textColor=DARK_GREY,
        spaceBefore=2,
        spaceAfter=2,
        leading=14,
        leftIndent=18,
        firstLineIndent=0,
    )
    styles["Code"] = ParagraphStyle(
        "Code",
        fontName="Courier",
        fontSize=8.5,
        textColor=DARK_GREY,
        spaceBefore=2,
        spaceAfter=2,
        leading=12,
        leftIndent=6,
    )
    styles["Caption"] = ParagraphStyle(
        "Caption",
        fontName="Helvetica-Oblique",
        fontSize=9,
        textColor=MID_GREY,
        spaceAfter=6,
        alignment=TA_CENTER,
    )

    return styles


# ── H2 underline flowable ──────────────────────────────────────────────────────
class H2WithRule(Flowable):
    """Renders an H2 paragraph followed by a thin coloured underline."""
    def __init__(self, text, styles):
        Flowable.__init__(self)
        self._text = text
        self._styles = styles

    def wrap(self, avail_w, avail_h):
        self._w = avail_w
        return avail_w, 22

    def draw(self):
        canvas = self.canv
        canvas.setFont("Helvetica-Bold", 14)
        canvas.setFillColor(DARK_BLUE)
        canvas.drawString(0, 6, self._text)
        canvas.setStrokeColor(ACCENT_BLUE)
        canvas.setLineWidth(1.5)
        canvas.line(0, 2, self._w, 2)


# ── Code block flowable ────────────────────────────────────────────────────────
class CodeBlock(Flowable):
    """A rounded grey box containing monospace code lines."""
    PAD = 8

    def __init__(self, lines, avail_w):
        Flowable.__init__(self)
        self._lines = lines
        self._avail_w = avail_w

    def wrap(self, avail_w, avail_h):
        self._w = avail_w
        line_h = 11.5
        self._h = self.PAD * 2 + len(self._lines) * line_h
        return avail_w, self._h

    def draw(self):
        canvas = self.canv
        p = self.PAD
        # Background
        canvas.setFillColor(CODE_BG)
        canvas.setStrokeColor(CODE_BORDER)
        canvas.setLineWidth(0.5)
        canvas.roundRect(0, 0, self._w, self._h, 4, fill=1, stroke=1)
        # Text
        canvas.setFont("Courier", 8.5)
        canvas.setFillColor(DARK_GREY)
        y = self._h - p - 9
        for line in self._lines:
            # clip long lines
            canvas.drawString(p, y, line[:120])
            y -= 11.5


# ── Markdown → Flowables ───────────────────────────────────────────────────────
def inline_markup(text, style_name, styles):
    """Convert **bold** and `code` inline markers to ReportLab XML."""
    # escape XML special chars first (except our own markers)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # bold: **...**
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    # inline code: `...`
    text = re.sub(r'`(.+?)`', r'<font name="Courier" size="9" color="#333333">\1</font>', text)
    return Paragraph(text, styles[style_name])


def parse_markdown(md_text, styles):
    """
    Parse the markdown line-by-line and return a list of Flowables.
    Handles: #/##/### headings, paragraphs, bold, code blocks,
    pipe tables, bullet lists, horizontal rules.
    """
    flowables = []
    lines = md_text.splitlines()
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # ── Horizontal rule ───────────────────────────────────────────────
        if stripped in ("---", "***", "___"):
            flowables.append(HRFlowable(width="100%", thickness=0.75,
                                        color=RULE_GREY, spaceAfter=6, spaceBefore=6))
            i += 1
            continue

        # ── Headings ──────────────────────────────────────────────────────
        if stripped.startswith("### "):
            text = stripped[4:].strip()
            flowables.append(Paragraph(text, styles["H3"]))
            i += 1
            continue

        if stripped.startswith("## "):
            text = stripped[3:].strip()
            flowables.append(Spacer(1, 6))
            flowables.append(H2WithRule(text, styles))
            flowables.append(Spacer(1, 6))
            i += 1
            continue

        if stripped.startswith("# "):
            text = stripped[2:].strip()
            flowables.append(Paragraph(text, styles["H1"]))
            i += 1
            continue

        # ── Code block (```) ──────────────────────────────────────────────
        if stripped.startswith("```"):
            i += 1
            code_lines = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # skip closing ```
            if code_lines:
                flowables.append(Spacer(1, 4))
                flowables.append(CodeBlock(code_lines, CONTENT_W))
                flowables.append(Spacer(1, 4))
            continue

        # ── Table (pipe-separated) ────────────────────────────────────────
        if stripped.startswith("|") and stripped.endswith("|"):
            table_lines = []
            while i < n and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            # Filter separator rows
            data_rows = []
            for tl in table_lines:
                cols = [c.strip() for c in tl.strip("|").split("|")]
                # Skip separator rows like |---|---|
                if all(re.match(r'^[-: ]+$', c) for c in cols):
                    continue
                data_rows.append(cols)

            if len(data_rows) >= 1:
                # Normalise column count
                ncols = max(len(r) for r in data_rows)
                for r in data_rows:
                    while len(r) < ncols:
                        r.append("")

                # Strip bold markers for table cells, process inline
                def cell(text):
                    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
                    text = re.sub(r'`(.+?)`',
                                  r'<font name="Courier" size="8">\1</font>', text)
                    return Paragraph(text, ParagraphStyle(
                        "TC", fontName="Helvetica", fontSize=9,
                        textColor=DARK_GREY, leading=12, wordWrap='LTR'))

                def hcell(text):
                    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
                    return Paragraph(text, ParagraphStyle(
                        "TH", fontName="Helvetica-Bold", fontSize=9,
                        textColor=white, leading=12, wordWrap='LTR'))

                table_data = []
                for ri, row in enumerate(data_rows):
                    if ri == 0:
                        table_data.append([hcell(c) for c in row])
                    else:
                        table_data.append([cell(c) for c in row])

                col_w = CONTENT_W / ncols
                col_widths = [col_w] * ncols

                ts = TableStyle([
                    # Header row
                    ("BACKGROUND", (0, 0), (-1, 0), DARK_BLUE),
                    ("TEXTCOLOR",  (0, 0), (-1, 0), white),
                    ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE",   (0, 0), (-1, 0), 9),
                    # Alternating rows
                    *[("BACKGROUND", (0, r), (-1, r), ALT_ROW)
                      for r in range(2, len(table_data), 2)],
                    *[("BACKGROUND", (0, r), (-1, r), white)
                      for r in range(1, len(table_data), 2)],
                    # Grid
                    ("GRID",       (0, 0), (-1, -1), 0.5, RULE_GREY),
                    ("ROWBACKGROUND", (0, 0), (-1, 0), DARK_BLUE),
                    # Padding
                    ("TOPPADDING",    (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING",   (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING",  (0, 0), (-1, -1), 5),
                    ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
                ])

                tbl = Table(table_data, colWidths=col_widths, repeatRows=1)
                tbl.setStyle(ts)
                flowables.append(Spacer(1, 6))
                flowables.append(tbl)
                flowables.append(Spacer(1, 6))
            continue

        # ── Bullet list ───────────────────────────────────────────────────
        if re.match(r'^[\-\*] ', stripped):
            text = stripped[2:].strip()
            text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
            text = re.sub(r'`(.+?)`',
                          r'<font name="Courier" size="9">\1</font>', text)
            bullet_para = Paragraph(f"• &nbsp; {text}", styles["Bullet"])
            flowables.append(bullet_para)
            i += 1
            continue

        # ── Numbered list ─────────────────────────────────────────────────
        num_match = re.match(r'^(\d+)\. (.+)', stripped)
        if num_match:
            num = num_match.group(1)
            text = num_match.group(2).strip()
            text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
            text = re.sub(r'`(.+?)`',
                          r'<font name="Courier" size="9">\1</font>', text)
            para = Paragraph(f"{num}. &nbsp; {text}", styles["Bullet"])
            flowables.append(para)
            i += 1
            continue

        # ── Italic-only lines (like *Generated: ...*)  ────────────────────
        if stripped.startswith("*") and stripped.endswith("*") and not stripped.startswith("**"):
            text = stripped[1:-1]
            text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            para = Paragraph(f"<i>{text}</i>", styles["Body"])
            flowables.append(para)
            i += 1
            continue

        # ── Empty line ────────────────────────────────────────────────────
        if stripped == "":
            flowables.append(Spacer(1, 4))
            i += 1
            continue

        # ── Regular paragraph ─────────────────────────────────────────────
        flowables.append(inline_markup(stripped, "Body", styles))
        i += 1

    return flowables


# ── Image helper ───────────────────────────────────────────────────────────────
def make_image(path, max_w, max_h=None):
    """Return a ReportLab Image scaled to fit max_w (and optionally max_h)."""
    with PILImage.open(path) as img:
        orig_w, orig_h = img.size
    scale = max_w / orig_w
    img_w = max_w
    img_h = orig_h * scale
    if max_h and img_h > max_h:
        scale = max_h / img_h
        img_w *= scale
        img_h = max_h
    return Image(path, width=img_w, height=img_h)


# ── Title page ─────────────────────────────────────────────────────────────────
def build_title_page(styles):
    flowables = []
    flowables.append(Spacer(1, 80))
    flowables.append(Paragraph("Slow×High 360m BTC/USDT", styles["Title"]))
    flowables.append(Spacer(1, 12))
    flowables.append(Paragraph("Comprehensive Strategy Report", styles["Subtitle"]))
    flowables.append(Spacer(1, 16))
    flowables.append(Paragraph("Generated: 2026-04-14", styles["TitleDate"]))
    flowables.append(Spacer(1, 24))
    flowables.append(HRFlowable(width="60%", thickness=1.5, color=ACCENT_BLUE,
                                hAlign="CENTER", spaceBefore=4, spaceAfter=4))
    flowables.append(Spacer(1, 24))
    flowables.append(Paragraph(
        "Record Sharpe: 2.955 &nbsp;|&nbsp; 95.3% Win Rate &nbsp;|&nbsp; 5/5 Positive Years",
        styles["Tagline"]))
    flowables.append(Spacer(1, 10))
    # Sub-taglines
    sub_style = ParagraphStyle("Sub", fontName="Helvetica", fontSize=10,
                               textColor=MID_GREY, alignment=TA_CENTER, spaceAfter=4)
    flowables.append(Paragraph(
        "BTC/USDT Perpetual · 1-minute bars · 2021–2026 · 5× Leverage", sub_style))
    flowables.append(Paragraph(
        "Jewel Clone V3 Oscillator · slow(360m) × high(360m) Structural Signal", sub_style))
    flowables.append(PageBreak())
    return flowables


# ── Chart pages ────────────────────────────────────────────────────────────────
def build_chart_pages(styles):
    flowables = []
    max_img_h = PAGE_H - 2 * MARGIN_TB - HEADER_H - 60  # leave room for caption

    for fname, caption in CHARTS:
        if fname is None:
            # Section separator
            flowables.append(HRFlowable(width="100%", thickness=1, color=RULE_GREY))
            flowables.append(Paragraph(caption.strip("- "), styles["H2"]))
            flowables.append(Spacer(1, 10))
            continue
        # Check both chart dirs
        path = os.path.join(CHART_DIR, fname)
        if not os.path.exists(path):
            path = os.path.join(HS_CHART_DIR, fname)
        if not os.path.exists(path):
            flowables.append(Paragraph(f"[Chart not found: {fname}]", styles["Body"]))
            flowables.append(PageBreak())
            continue

        flowables.append(Spacer(1, 10))
        img = make_image(path, max_w=CONTENT_W, max_h=max_img_h)
        flowables.append(img)
        flowables.append(Spacer(1, 8))
        flowables.append(Paragraph(caption, styles["Caption"]))
        flowables.append(PageBreak())

    return flowables


# ── Main build ─────────────────────────────────────────────────────────────────
def build_pdf():
    styles = build_styles()

    doc = SimpleDocTemplate(
        PDF_OUT,
        pagesize=A4,
        leftMargin=MARGIN_LR,
        rightMargin=MARGIN_LR,
        topMargin=MARGIN_TB + HEADER_H,  # extra room for header bar
        bottomMargin=MARGIN_TB,
        title="Slow×High 360m BTC/USDT — Strategy Report",
        author="TardisData Research",
    )

    story = []

    # 1. Title page
    story.extend(build_title_page(styles))

    # 2. Markdown content
    with open(MD_FILE, "r", encoding="utf-8") as f:
        md_text = f.read()

    # Split on "## Chart Files" to insert charts right after that section
    chart_section_marker = "## Chart Files"
    split_idx = md_text.find(chart_section_marker)

    if split_idx != -1:
        md_before = md_text[:split_idx + len(chart_section_marker)]
        md_after  = md_text[split_idx + len(chart_section_marker):]
    else:
        md_before = md_text
        md_after  = ""

    # Render pre-charts markdown (skip the top-level # heading — already on title page)
    lines_before = md_before.splitlines()
    # Remove the very first # heading line (it's on the title page)
    if lines_before and lines_before[0].startswith("# "):
        lines_before = lines_before[1:]
    md_before_clean = "\n".join(lines_before)

    story.extend(parse_markdown(md_before_clean, styles))

    # Add the chart table that was in md_after (the table rows after ## Chart Files)
    story.extend(parse_markdown(md_after, styles))

    # 3. Page break before charts
    story.append(PageBreak())
    story.append(Paragraph("Charts", styles["H1"]))
    story.append(Spacer(1, 8))

    # 4. Chart pages (each on its own page)
    story.extend(build_chart_pages(styles))

    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"PDF written to: {PDF_OUT}")
    size_kb = os.path.getsize(PDF_OUT) / 1024
    print(f"File size: {size_kb:.1f} KB ({size_kb/1024:.2f} MB)")


if __name__ == "__main__":
    build_pdf()
