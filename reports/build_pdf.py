"""Compact HTML-to-PDF exporter that embeds the official December chart."""
from __future__ import annotations

from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
import re
import textwrap

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).with_name("final_model_report.html")
OUTPUT = Path(__file__).with_name("FINAL_MODEL_REPORT.pdf")


class ReportParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocks = []
        self.kind = None
        self.buf = []
        self.cells = []
        self.cell = []
        self.in_row = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "div" and "break" in attrs.get("class", "").split():
            self.blocks.append(("break", ""))
        if tag == "img":
            self.blocks.append(("chart", ""))
        if tag == "tr":
            self.in_row, self.cells = True, []
        if tag == "td" or tag == "th":
            self.cell = []
        if tag in ("p", "h1", "h2", "h3", "li"):
            self.kind, self.buf = tag, []
        if tag == "br" and self.kind:
            self.buf.append(" ")

    def handle_data(self, data):
        if self.kind:
            self.buf.append(data)
        if self.in_row and self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.in_row:
            self.cells.append(" ".join("".join(self.cell).split()))
            self.cell = []
        if tag == "tr" and self.in_row:
            self.blocks.append(("table", " | ".join(self.cells)))
            self.in_row = False
        if tag == self.kind and self.kind:
            value = " ".join("".join(self.buf).split())
            if value:
                self.blocks.append((self.kind, value))
            self.kind, self.buf = None, []


def pdf_escape(value: str) -> str:
    value = value.encode("ascii", errors="replace").decode("ascii")
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_content(page_lines, page_no, total):
    out = ["BT", "0.10 0.28 0.32 rg", "/F2 8 Tf", "50 815 Td", f"({pdf_escape('SPOTTER AI  |  FREIGHT RATE ASSESSMENT')}) Tj", "ET"]
    y = 785
    for kind, line in page_lines:
        if kind == "chart":
            out.extend(["q", f"495 0 0 220 50 {y - 230} cm", "/Im1 Do", "Q"])
            y -= 235
            continue
        if kind == "h1":
            size, color, font, gap = 20, "0.03 0.25 0.29", "F2", 25
        elif kind in ("h2", "h3"):
            size, color, font, gap = (13 if kind == "h2" else 10), "0.03 0.34 0.38", "F2", 17 if kind == "h2" else 13
        elif kind == "table":
            size, color, font, gap = 7.4, "0.15 0.22 0.24", "F1", 10
        elif kind == "small":
            size, color, font, gap = 8, "0.30 0.39 0.40", "F1", 12
        else:
            size, color, font, gap = 9, "0.13 0.20 0.21", "F1", 13
        out.extend([f"{color} rg", "BT", f"/{font} {size} Tf", f"50 {y} Td", f"({pdf_escape(line)}) Tj", "ET"])
        y -= gap
    out.extend(["0.45 0.52 0.53 rg", "BT", "/F1 8 Tf", "490 25 Td", f"({page_no} / {total}) Tj", "ET"])
    return "\n".join(out).encode("latin-1", errors="replace")


def build():
    parser = ReportParser()
    parser.feed(SOURCE.read_text(encoding="utf-8"))
    pages, current, y_used = [], [], 0
    for kind, value in parser.blocks:
        if kind == "break":
            if current:
                pages.append(current)
            current, y_used = [], 0
            continue
        if kind == "chart":
            if current and y_used + 17 > 53:
                pages.append(current)
                current, y_used = [], 0
            current.append(("chart", value))
            y_used += 17
            continue
        if kind == "h1":
            max_chars = 52
        elif kind == "table":
            max_chars = 103
        else:
            max_chars = 104
        wrapped = textwrap.wrap(value, width=max_chars) or [""]
        gap = 2 if kind in ("h2", "h3", "h1") else 0
        if current and y_used + len(wrapped) + gap > 53:
            pages.append(current)
            current, y_used = [], 0
        current.extend((kind, line) for line in wrapped)
        y_used += len(wrapped) + gap
        if kind in ("p", "li"):
            current.append(("body", ""))
            y_used += 1
    if current:
        pages.append(current)

    objects = [b"", b"<< /Type /Catalog /Pages 2 0 R >>", b""]
    page_refs = []
    page_start = 6
    for i in range(len(pages)):
        page_obj = page_start + i * 2
        content_obj = page_obj + 1
        page_refs.append(f"{page_obj} 0 R")
    objects[2] = f"<< /Type /Pages /Kids [{' '.join(page_refs)}] /Count {len(pages)} >>".encode()
    objects.extend([b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"])
    chart_path = ROOT / "outputs" / "candidate_december.png"
    with Image.open(chart_path) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
        buffer = BytesIO()
        rgb.save(buffer, format="JPEG", quality=90, optimize=True)
        chart_bytes = buffer.getvalue()
    image_obj = len(objects)
    objects.append(
        f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {len(chart_bytes)} >>\nstream\n".encode()
        + chart_bytes + b"\nendstream"
    )
    for i, page in enumerate(pages, 1):
        stream = make_content(page, i, len(pages))
        page_obj, content_obj = page_start + (i - 1) * 2, page_start + 1 + (i - 1) * 2
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> /XObject << /Im1 {image_obj} 0 R >> >> /Contents {content_obj} 0 R >>".encode())
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    data = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for n, obj in enumerate(objects[1:], 1):
        offsets.append(len(data))
        data.extend(f"{n} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(data)
    data.extend(f"xref\n0 {len(objects)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        data.extend(f"{offset:010d} 00000 n \n".encode())
    data.extend(f"trailer\n<< /Size {len(objects)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    OUTPUT.write_bytes(data)
    print(f"Wrote {OUTPUT} ({len(pages)} pages, {len(data)} bytes)")


if __name__ == "__main__":
    build()
