"""Small real documents in every supported format, generated on the fly."""

from pathlib import Path

FACT = "Employees receive twenty days of paid annual leave."
ROWS = [["Grade", "Leave days"], ["Junior", "20"], ["Senior", "25"]]


def make_all(folder: Path) -> dict[str, Path]:
    from docx import Document
    from openpyxl import Workbook
    from pptx import Presentation
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle

    paths = {
        ext: folder / f"sample.{ext}"
        for ext in ("pdf", "docx", "pptx", "xlsx", "csv", "html", "md", "txt")
    }
    style = getSampleStyleSheet()
    grid = TableStyle([("GRID", (0, 0), (-1, -1), 1, colors.black)])
    SimpleDocTemplate(str(paths["pdf"])).build(
        [
            Paragraph("Leave Policy", style["Heading1"]),
            Paragraph(FACT, style["BodyText"]),
            Table(ROWS, style=grid),
            PageBreak(),
            Paragraph("Security", style["Heading1"]),
            Paragraph("Badges must be worn at all times.", style["BodyText"]),
        ]
    )

    word = Document()
    word.add_heading("Leave Policy", 1)
    word.add_paragraph(FACT)
    table = word.add_table(rows=len(ROWS), cols=2)
    for row, values in zip(table.rows, ROWS, strict=True):
        for cell, value in zip(row.cells, values, strict=True):
            cell.text = value
    word.save(paths["docx"])

    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = "Leave Policy"
    slide.placeholders[1].text = FACT
    deck.save(paths["pptx"])

    book = Workbook()
    for row in ROWS:
        book.active.append(row)
    book.save(paths["xlsx"])

    paths["csv"].write_text("\n".join(",".join(row) for row in ROWS))
    paths["html"].write_text(f"<html><body><h1>Leave Policy</h1><p>{FACT}</p></body></html>")
    paths["md"].write_text(f"# Leave Policy\n\n{FACT}\n")
    paths["txt"].write_text(FACT)
    return paths


def make_scanned_pdf(path: Path) -> None:
    """A PDF that holds only a picture of text, so it needs OCR."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1240, 1754), "white")
    font = ImageFont.load_default(size=48)
    ImageDraw.Draw(image).text((100, 200), "Visitors must sign in at reception.", "black", font)
    image.save(path, resolution=150)
