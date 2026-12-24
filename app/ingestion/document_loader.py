"""Turn an uploaded file into text sections that remember where they came from."""

import csv
import io
import threading
from functools import lru_cache
from html.parser import HTMLParser

import docx
import numpy as np
import openpyxl
import pypdfium2 as pdfium
from docx.table import Table
from langchain_core.documents import Document
from odf import teletype
from odf.opendocument import load as odf_load
from PIL import Image, ImageOps
from pptx import Presentation

from app.config import OCR_MAX_PAGES

TEXT_EXTENSIONS = {
    "txt", "md", "py", "java", "cpp", "c", "h", "css", "js", "ts",
    "json", "yaml", "yml", "xml", "sql", "log",
}  # fmt: skip
IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
ROWS_PER_SECTION = 20
MIN_PAGE_CHARS = 20  # a page with less text than this is treated as a scan

# Neither PDFium nor the shared OCR engine is safe to call from two threads at once
_pdf_lock = threading.Lock()
_ocr_lock = threading.Lock()

Section = tuple[str, str]  # (location, text)


class LoadError(ValueError):
    """The file can't be read, for a reason worth showing to the user."""


@lru_cache(maxsize=1)
def _ocr_engine():
    from rapidocr import RapidOCR

    return RapidOCR()


def ocr_image(image: Image.Image) -> str:
    pixels = np.asarray(image.convert("RGB"))[:, :, ::-1]  # the engine expects BGR
    with _ocr_lock:
        result = _ocr_engine()(pixels)
    return "\n".join(result.txts or ())


def load_pdf(data: bytes, warnings: list[str]) -> list[Section]:
    sections, scans, skipped = [], 0, 0
    with _pdf_lock:
        try:
            pdf = pdfium.PdfDocument(data)
        except pdfium.PdfiumError as error:
            if "password" in str(error).lower():
                raise LoadError("This PDF is password protected.") from error
            raise LoadError("This PDF is damaged or not a real PDF.") from error
        try:
            for number, page in enumerate(pdf, start=1):
                text = page.get_textpage().get_text_bounded().replace("\r\n", "\n")
                if len(text.strip()) < MIN_PAGE_CHARS and next(page.get_objects(), None):
                    if scans < OCR_MAX_PAGES:
                        scans += 1
                        text = ocr_image(page.render(scale=2).to_pil()) or text
                    else:
                        skipped += 1
                sections.append((f"page {number}", text))
        finally:
            pdf.close()
    if scans:
        warnings.append(f"Read {scans} scanned page(s) with OCR, so check exact figures.")
    if skipped:
        warnings.append(f"Skipped {skipped} scanned page(s) over the {OCR_MAX_PAGES}-page limit.")
    return sections


def load_image(data: bytes, warnings: list[str]) -> list[Section]:
    text = ocr_image(ImageOps.exif_transpose(Image.open(io.BytesIO(data))))
    warnings.append("Read this image with OCR, so check exact figures.")
    return [("image", text)]


def _table_text(table) -> str:
    return "\n".join(" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows)


def load_docx(data: bytes, warnings: list[str]) -> list[Section]:
    sections, heading, lines = [], "", []
    for block in docx.Document(io.BytesIO(data)).iter_inner_content():
        if isinstance(block, Table):
            lines.append(_table_text(block))
            continue
        style = block.style.name if block.style is not None else ""
        if style.startswith(("Heading", "Title")) and block.text.strip():
            sections.append((heading, "\n".join(lines)))
            heading, lines = f"section “{block.text.strip()[:60]}”", []
        lines.append(block.text)
    sections.append((heading, "\n".join(lines)))
    return sections


def load_odt(data: bytes, warnings: list[str]) -> list[Section]:
    lines = []

    def walk(node):
        for child in node.childNodes:
            if getattr(child, "tagName", "") in ("text:h", "text:p"):
                lines.append(teletype.extractText(child))
            else:
                walk(child)

    walk(odf_load(io.BytesIO(data)).text)
    return [("", "\n".join(lines))]


def _rows_to_sections(rows, prefix: str = "") -> list[Section]:
    """Write each row as "column: value" pairs, so a row makes sense on its own."""
    header, block, first, last, sections = None, [], 0, 0, []
    for number, row in enumerate(rows, start=1):
        cells = ["" if cell is None else str(cell).strip() for cell in row]
        if not any(cells):
            continue
        if header is None:
            header = cells
            sections.append((f"{prefix}header", "Columns: " + ", ".join(filter(None, cells))))
            continue
        pairs = [
            f"{header[i]}: {cell}" if i < len(header) and header[i] else cell
            for i, cell in enumerate(cells)
            if cell
        ]
        first, last = first or number, number
        block.append(" | ".join(pairs))
        if len(block) == ROWS_PER_SECTION:
            sections.append((f"{prefix}rows {first}-{last}", "\n".join(block)))
            block, first = [], 0
    if block:
        sections.append((f"{prefix}rows {first}-{last}", "\n".join(block)))
    return sections


def load_xlsx(data: bytes, warnings: list[str]) -> list[Section]:
    workbook = openpyxl.load_workbook(io.BytesIO(data), data_only=True, read_only=True)
    try:
        return [
            section
            for sheet in workbook.worksheets
            for section in _rows_to_sections(
                sheet.iter_rows(values_only=True), f"sheet “{sheet.title}”, "
            )
        ]
    finally:
        workbook.close()


def load_csv(data: bytes, warnings: list[str]) -> list[Section]:
    text = decode(data)
    try:
        dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    return _rows_to_sections(csv.reader(io.StringIO(text, newline=""), dialect))


def _shape_lines(shapes):
    for shape in shapes:
        if hasattr(shape, "shapes"):  # a group
            yield from _shape_lines(shape.shapes)
        elif getattr(shape, "has_table", False):
            yield _table_text(shape.table)
        elif shape.has_text_frame and shape.text_frame.text.strip():
            yield shape.text_frame.text


def load_pptx(data: bytes, warnings: list[str]) -> list[Section]:
    sections = []
    for number, slide in enumerate(Presentation(io.BytesIO(data)).slides, start=1):
        lines = list(_shape_lines(slide.shapes))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                lines.append(f"Notes: {notes}")
        sections.append((f"slide {number}", "\n".join(lines)))
    return sections


class _HTMLText(HTMLParser):
    HIDDEN = {"script", "style", "template", "noscript"}
    BLOCKS = {"p", "div", "br", "li", "tr", "section", "article", "h1", "h2", "h3", "h4", "h5"}

    def __init__(self):
        super().__init__()
        self.parts, self.hidden = [], 0

    def handle_starttag(self, tag, attrs):
        self.hidden += tag in self.HIDDEN
        if tag in self.BLOCKS:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in self.HIDDEN and self.hidden:
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def load_html(data: bytes, warnings: list[str]) -> list[Section]:
    parser = _HTMLText()
    parser.feed(decode(data))
    parser.close()
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    return [("", "\n".join(filter(None, lines)))]


def decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def load_text(data: bytes, warnings: list[str]) -> list[Section]:
    return [("", decode(data))]


LOADERS = {
    "pdf": load_pdf,
    "docx": load_docx,
    "odt": load_odt,
    "xlsx": load_xlsx,
    "csv": load_csv,
    "pptx": load_pptx,
    "html": load_html,
    **dict.fromkeys(sorted(TEXT_EXTENSIONS), load_text),
    **dict.fromkeys(sorted(IMAGE_EXTENSIONS), load_image),
}
SUPPORTED_EXTENSIONS = list(LOADERS)


def load_document(name: str, data: bytes) -> tuple[list[Document], list[str]]:
    """Return the file's sections, plus notes the user should see about how it was read."""
    extension = name.rsplit(".", 1)[-1].lower()
    if extension not in LOADERS:
        raise LoadError(f"“.{extension}” files aren't supported.")
    if not data:
        raise LoadError("The file is empty.")
    warnings: list[str] = []
    try:
        sections = LOADERS[extension](data, warnings)
    except LoadError:
        raise
    except Exception as error:
        raise LoadError(f"The file couldn't be read ({type(error).__name__}).") from error
    documents = [
        Document(page_content=text.strip(), metadata={"source": name, "location": location})
        for location, text in sections
        if text.strip()
    ]
    if not documents:
        raise LoadError("No text was found in this file.")
    return documents, warnings
