import io

import docx
import openpyxl
import pypdfium2 as pdfium
import pytest
from odf import text as odf_text
from odf.opendocument import OpenDocumentText
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches

from app.ingestion import document_loader
from app.ingestion.document_loader import LoadError, load_document


def save(obj) -> bytes:
    buffer = io.BytesIO()
    obj.save(buffer)
    return buffer.getvalue()


def picture_of(text: str) -> Image.Image:
    image = Image.new("RGB", (1000, 300), "white")
    ImageDraw.Draw(image).text((40, 100), text, "black", ImageFont.load_default(60))
    return image


def locations(sections):
    return [s.metadata["location"] for s in sections]


def test_scanned_pdf_is_read_with_ocr():
    buffer = io.BytesIO()
    picture_of("Invoice 4821").save(buffer, "PDF")
    sections, warnings = load_document("scan.pdf", buffer.getvalue())
    assert "4821" in sections[0].page_content
    assert locations(sections) == ["page 1"]
    assert "OCR" in warnings[0]


def test_scanned_pages_over_the_limit_are_reported(monkeypatch):
    monkeypatch.setattr(document_loader, "OCR_MAX_PAGES", 1)
    buffer = io.BytesIO()
    pages = [picture_of("First page"), picture_of("Second page")]
    pages[0].save(buffer, "PDF", save_all=True, append_images=pages[1:])
    sections, warnings = load_document("scan.pdf", buffer.getvalue())
    assert locations(sections) == ["page 1"]
    assert "Skipped 1 scanned page" in warnings[1]


def test_image_is_read_with_ocr():
    buffer = io.BytesIO()
    picture_of("Total 950").save(buffer, "PNG")
    sections, _ = load_document("receipt.png", buffer.getvalue())
    assert "950" in sections[0].page_content


def test_docx_keeps_tables_and_headings():
    document = docx.Document()
    document.add_heading("Pricing", 1)
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Basic", "499"
    sections, _ = load_document("a.docx", save(document))
    assert locations(sections) == ["section “Pricing”"]
    assert "Basic | 499" in sections[0].page_content


def test_odt_keeps_headings():
    document = OpenDocumentText()
    document.text.addElement(odf_text.H(outlinelevel=1, text="Overview"))
    document.text.addElement(odf_text.P(text="Body text"))
    sections, _ = load_document("a.odt", save(document))
    assert sections[0].page_content == "Overview\nBody text"


def test_xlsx_rows_carry_their_column_names():
    workbook = openpyxl.Workbook()
    workbook.active.title = "Q1"
    for row in [["City", "Sales"], ["Pune", 120], ["Delhi", 0]]:
        workbook.active.append(row)
    sections, _ = load_document("a.xlsx", save(workbook))
    assert sections[-1].page_content == "City: Pune | Sales: 120\nCity: Delhi | Sales: 0"
    assert sections[-1].metadata["location"] == "sheet “Q1”, rows 2-3"


def test_csv_detects_the_separator():
    sections, _ = load_document("a.csv", b"name;age\nAsha;31\nRavi;28\n")
    assert "name: Asha | age: 31" in sections[-1].page_content


def test_pptx_reads_tables_and_notes():
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    table = slide.shapes.add_table(1, 2, *[Inches(1)] * 4).table
    table.cell(0, 0).text, table.cell(0, 1).text = "Users", "42"
    slide.notes_slide.notes_text_frame.text = "Mention growth"
    sections, _ = load_document("a.pptx", save(deck))
    assert "Users | 42" in sections[0].page_content
    assert "Notes: Mention growth" in sections[0].page_content


def test_html_drops_tags_and_scripts():
    page = b"<h1>Hi</h1><script>var x=1</script><p>A &amp; <b>B</b></p>"
    sections, _ = load_document("a.html", page)
    assert sections[0].page_content == "Hi\nA & B"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_text_encodings(encoding):
    sections, _ = load_document("a.txt", "café".encode(encoding))
    assert sections[0].page_content == "café"


def test_blank_pdf_has_no_text():
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(200, 200)
    with pytest.raises(LoadError, match="No text"):
        load_document("blank.pdf", save(pdf))


@pytest.mark.parametrize(
    "name, data, reason",
    [
        ("a.txt", b"", "empty"),
        ("a.exe", b"x", "aren't supported"),
        ("a.pdf", b"not a pdf", "damaged"),
        ("a.docx", b"not a docx", "couldn't be read"),
    ],
)
def test_bad_files_get_a_clear_reason(name, data, reason):
    with pytest.raises(LoadError, match=reason):
        load_document(name, data)
