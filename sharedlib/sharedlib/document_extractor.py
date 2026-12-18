"""Dependency-light enterprise document extraction with provenance."""
from __future__ import annotations

import os
import csv, io, json, posixpath, re, zipfile
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import PurePosixPath
import xml.etree.ElementTree as ET

from pypdf import PdfReader


@dataclass(slots=True)
class ExtractionResult:
    text: str
    page_chunks: list[list[str | int]] | None
    segments: list[dict]
    file_type: str
    mime_type: str


MIME_TYPES = {
    ".pdf":"application/pdf", ".txt":"text/plain", ".md":"text/markdown", ".csv":"text/csv", ".tsv":"text/tab-separated-values",
    ".json":"application/json", ".xml":"application/xml", ".html":"text/html", ".htm":"text/html", ".rtf":"application/rtf", ".eml":"message/rfc822",
    ".docx":"application/vnd.openxmlformats-officedocument.wordprocessingml.document", ".xlsx":"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx":"application/vnd.openxmlformats-officedocument.presentationml.presentation", ".odt":"application/vnd.oasis.opendocument.text", ".ods":"application/vnd.oasis.opendocument.spreadsheet", ".odp":"application/vnd.oasis.opendocument.presentation",
    ".png":"image/png", ".jpg":"image/jpeg", ".jpeg":"image/jpeg", ".webp":"image/webp", ".bmp":"image/bmp", ".tiff":"image/tiff", ".tif":"image/tiff",
}
SUPPORTED_EXTENSIONS = frozenset(MIME_TYPES)
LEGACY_BINARY_EXTENSIONS = {".doc", ".xls", ".ppt"}
_MAX_ARCHIVE_MEMBERS = 3000
_MAX_ARCHIVE_UNCOMPRESSED = 150 * 1024 * 1024


def _clean(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", str(text or "").replace("\x00", " "))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _decode(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return raw.decode("utf-32")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig")
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    raise ValueError("The text file could not be decoded safely.")


def _safe_zip(raw: bytes) -> zipfile.ZipFile:
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise ValueError("The uploaded archive is corrupt or is not a valid Office/OpenDocument file.") from exc
    infos = zf.infolist()
    if len(infos) > _MAX_ARCHIVE_MEMBERS:
        zf.close()
        raise ValueError("Document archive exceeds the supported safety limits.")
    if any(i.flag_bits & 0x1 for i in infos):
        zf.close()
        raise ValueError("Encrypted archives are not supported.")

    actual_uncompressed = 0
    try:
        for info in infos:
            if info.is_dir():
                continue
            with zf.open(info, "r") as member:
                while True:
                    block = member.read(1024 * 1024)
                    if not block:
                        break
                    actual_uncompressed += len(block)
                    if actual_uncompressed > _MAX_ARCHIVE_UNCOMPRESSED:
                        raise ValueError("Document archive exceeds the supported safety limits.")
    except ValueError:
        zf.close()
        raise
    except (OSError, RuntimeError, zipfile.BadZipFile) as exc:
        zf.close()
        raise ValueError("Document archive could not be safely inspected.") from exc
    return zf


def _xml(zf: zipfile.ZipFile, name: str) -> ET.Element:
    try: return ET.fromstring(zf.read(name))
    except KeyError as exc: raise ValueError(f"Invalid archive: missing {name}") from exc
    except ET.ParseError as exc: raise ValueError(f"Invalid XML: {name}") from exc


def _iter_text(node: ET.Element) -> str:
    # XML text inside a run/shared string is contiguous. Whitespace is added by
    # the caller only at semantic boundaries (paragraphs, cells, rows, lines).
    return _clean("".join(x for x in node.itertext() if x))


def _w_paragraph_text(paragraph: ET.Element, ns: dict[str, str]) -> str:
    """Read visible Word text while excluding tracked deletions."""
    def visit(node: ET.Element, deleted: bool = False) -> None:
        tag = node.tag
        deleted = deleted or tag == f"{{{ns['w']}}}del"
        if tag == f"{{{ns['w']}}}t" and not deleted:
            if node.text: visible.append(node.text)
            return
        if tag == f"{{{ns['w']}}}tab" and not deleted:
            visible.append("\t"); return
        if tag in {f"{{{ns['w']}}}br", f"{{{ns['w']}}}cr"} and not deleted:
            visible.append("\n"); return
        if tag == f"{{{ns['w']}}}delText": return
        for child in node:
            visit(child, deleted)
    visible: list[str] = []
    visit(paragraph)
    return _clean("".join(visible))


def _docx_blocks(node: ET.Element, ns: dict[str, str]):
    """Yield paragraphs/tables in body order, expanding content controls."""
    p_tag, tbl_tag, sdt_tag = f"{{{ns['w']}}}p", f"{{{ns['w']}}}tbl", f"{{{ns['w']}}}sdt"
    content_tag = f"{{{ns['w']}}}sdtContent"
    for child in list(node):
        if child.tag == p_tag or child.tag == tbl_tag:
            yield child
        elif child.tag == sdt_tag:
            content = child.find(f".//{content_tag}")
            if content is not None:
                yield from _docx_blocks(content, ns)
        elif child.tag == content_tag:
            yield from _docx_blocks(child, ns)
        else:
            # Other block wrappers may contain nested content controls.
            if list(child) and child.tag != f"{{{ns['w']}}}del":
                yield from _docx_blocks(child, ns)


def _paragraph_text(node: ET.Element) -> str:
    return _clean("".join(part for part in node.itertext() if part))


def _rtf_to_text(value: str) -> str:
    """Small safe RTF reader for text, Unicode escapes, and common destinations."""
    out: list[str] = []
    i, n = 0, len(value)
    destinations = re.compile(r"^\{\\(?:\*|fonttbl\b|colortbl\b|stylesheet\b|info\b|pict\b|object\b|header\w*\b|footer\w*\b|filetbl\b|listtable\b|listoverridetable\b)", re.I)
    while i < n:
        ch = value[i]
        if ch == "{" and destinations.match(value[i:]):
            depth, j = 1, i + 1
            while j < n and depth:
                if value[j] == "\\":
                    j += 2
                    continue
                if value[j] == "{": depth += 1
                elif value[j] == "}": depth -= 1
                j += 1
            i = j
            continue
        if ch == "\\":
            if i + 3 < n and value[i+1] == "'" and re.fullmatch(r"[0-9a-fA-F]{2}", value[i+2:i+4]):
                out.append(bytes([int(value[i+2:i+4], 16)]).decode("cp1252", errors="replace")); i += 4; continue
            if i + 1 < n and value[i+1] in "\\{}":
                out.append(value[i+1]); i += 2; continue
            if i + 1 < n and value[i+1] in "~_-":
                out.append({"~":"\u00a0", "_":"\u2011", "-":""}[value[i+1]]); i += 2; continue
            m = re.match(r"\\([a-zA-Z]+)(-?\d+)? ?", value[i:])
            if m:
                word, number = m.group(1).lower(), m.group(2)
                i += len(m.group(0))
                if word == "par": out.append("\n")
                elif word == "line": out.append("\n")
                elif word == "tab": out.append("\t")
                elif word == "u" and number is not None:
                    code = int(number)
                    if code < 0: code += 65536
                    out.append(chr(code))
                    # RTF Unicode fallback is one character/control symbol.
                    if i < n and value[i] != "\\" and value[i] not in "{}\r\n": i += 1
                    elif i + 1 < n and value[i] == "\\" and value[i+1] == "'": i += 4
                    elif i + 1 < n and value[i] == "\\" and value[i+1] in "\\{}": i += 2
                continue
            i += 1; continue
        if ch in "{}": i += 1; continue
        out.append(ch); i += 1
    return _clean("".join(out))


class _HTMLText(HTMLParser):
    def __init__(self): super().__init__(); self.parts=[]; self.skip=0
    def handle_starttag(self, tag, attrs):
        tag=tag.lower()
        if tag in {"script","style","noscript"}: self.skip+=1
        elif self.skip==0 and tag in {"p","div","br","li","h1","h2","h3","h4","h5","h6","tr"}: self.parts.append("\n")
    def handle_endtag(self, tag):
        tag=tag.lower()
        if tag in {"script","style","noscript"} and self.skip: self.skip-=1
        elif self.skip==0 and tag in {"p","div","br","li","h1","h2","h3","h4","h5","h6","tr"}: self.parts.append("\n")
    def handle_data(self, data):
        if self.skip==0 and data.strip(): self.parts.append(data)


def _segments_from_pages(pages: list[tuple[str, int]]) -> list[dict]:
    return [{"text": text, "metadata": {"page": page}} for text, page in pages if text]


def _extract_pdf(
    raw: bytes, *, include_combined_text: bool = True, include_segments: bool = True
) -> ExtractionResult:
    reader=PdfReader(io.BytesIO(raw)); pages=[]
    for page_no,page in enumerate(reader.pages,1):
        text=_clean(page.extract_text() or "")
        if text: pages.append((text,page_no))
    # OCR only missing pages, preserving native extraction for mixed PDFs.
    missing=[n for n in range(1,len(reader.pages)+1) if n not in {p for _,p in pages}]
    if missing:
        try:
            import fitz, pytesseract
            from PIL import Image
        except Exception as exc:
            # A mixed PDF may contain readable digital pages and scanned pages.
            # Returning only the readable pages silently creates an incomplete
            # knowledge base entry, so fail clearly whenever any page needs OCR.
            raise ValueError(
                "PDF has one or more pages without extractable text, but OCR is unavailable on this server. "
                "The document was not indexed to avoid silently omitting pages."
            ) from exc
        if missing:
            doc=fitz.open(stream=raw,filetype="pdf")
            try:
                for page_no in missing:
                    page=doc.load_page(page_no-1)
                    pix=page.get_pixmap(matrix=fitz.Matrix(1.4,1.4),alpha=False)
                    text=_clean(pytesseract.image_to_string(Image.open(io.BytesIO(pix.tobytes("png"))),config="--psm 6"))
                    if text: pages.append((text,page_no))
            finally: doc.close()
    pages.sort(key=lambda x:x[1])
    if not pages: raise ValueError("PDF has no extractable text.")
    combined_text = "\n\n".join(text for text, _ in pages) if include_combined_text else ""
    page_chunks = [[text, page_number] for text, page_number in pages]
    segments = _segments_from_pages(pages) if include_segments else []
    return ExtractionResult(combined_text, page_chunks, segments, "pdf", MIME_TYPES[".pdf"])


def _extract_docx(raw: bytes) -> ExtractionResult:
    with _safe_zip(raw) as zf:
        if "word/document.xml" not in zf.namelist(): raise ValueError("Invalid DOCX archive.")
        root=_xml(zf,"word/document.xml"); segments=[]
        ns={"w":"http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        body = root.find(".//w:body", ns)
        if body is None: raise ValueError("Invalid DOCX archive.")
        table_number = 0
        for block in _docx_blocks(body, ns):
            if block.tag == f"{{{ns['w']}}}p":
                text = _w_paragraph_text(block, ns)
                if text:
                    style=block.find("./w:pPr/w:pStyle",ns)
                    style_name=style.attrib.get(f"{{{ns['w']}}}val","") if style is not None else ""
                    segments.append({"text":text,"metadata":{"element":"heading" if style_name.lower().startswith("heading") else "paragraph","section":style_name}})
            elif block.tag == f"{{{ns['w']}}}tbl":
                table_number += 1
                rows=[]
                for tr in block.findall("./w:tr",ns):
                    # Keep each Word table cell as a separate column. Flattening
                    # all paragraphs into a single cell destroys row/column
                    # relationships needed for extracting names, dates and values.
                    cells=[]
                    for tc in tr.findall("./w:tc",ns):
                        paragraphs=[_w_paragraph_text(p,ns) for p in tc.findall(".//w:p",ns)]
                        cells.append(" ".join(value for value in paragraphs if value).strip())
                    if any(cells): rows.append(" | ".join(cells))
                if rows: segments.append({"text":"[Table]\n"+"\n".join(rows),"metadata":{"element":"table","table":table_number}})
        for name in zf.namelist():
            if (name.startswith("word/header") or name.startswith("word/footer")) and name.endswith(".xml"):
                text=_iter_text(_xml(zf,name))
                if text: segments.append({"text":text,"metadata":{"element":"header_footer","section":PurePosixPath(name).stem}})
    text=_clean("\n\n".join(s["text"] for s in segments))
    if not text: raise ValueError("DOCX contains no extractable text.")
    return ExtractionResult(text,None,segments,"docx",MIME_TYPES[".docx"])


def _rels(zf: zipfile.ZipFile) -> dict[str,str]:
    root=_xml(zf,"xl/_rels/workbook.xml.rels"); out={}
    for rel in root.findall("{*}Relationship"):
        rid,target=rel.attrib.get("Id"),rel.attrib.get("Target")
        if rid and target:
            target=target.lstrip("/"); out[rid]=target if target.startswith("xl/") else posixpath.normpath(posixpath.join("xl",target))
    return out


def _extract_xlsx(raw: bytes) -> ExtractionResult:
    with _safe_zip(raw) as zf:
        names=set(zf.namelist())
        if "xl/workbook.xml" not in names: raise ValueError("Invalid XLSX archive.")
        shared=[]
        if "xl/sharedStrings.xml" in names: shared=[_clean("".join(t.text or "" for t in n.findall(".//{*}t"))) for n in _xml(zf,"xl/sharedStrings.xml").findall("{*}si")]
        wb=_xml(zf,"xl/workbook.xml"); rels=_rels(zf); segments=[]
        ns={"x":"http://schemas.openxmlformats.org/spreadsheetml/2006/main","r":"http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
        include_hidden = os.getenv("EXTRACT_INCLUDE_HIDDEN_XLSX_SHEETS", "false").strip().lower() == "true"
        for sheet in wb.findall(".//x:sheets/x:sheet",ns):
            if sheet.attrib.get("state", "visible") != "visible" and not include_hidden:
                continue
            name=sheet.attrib.get("name","Sheet"); target=rels.get(sheet.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id",""))
            if not target or target not in names: continue
            lines=[]
            for row in _xml(zf,target).findall(".//x:sheetData/x:row",ns):
                cells=[]
                for cell in row.findall("x:c",ns):
                    ref=cell.attrib.get("r",""); typ=cell.attrib.get("t",""); value=cell.find("x:v",ns); inline=cell.find("x:is",ns); formula=cell.find("x:f",ns)
                    text=_iter_text(inline) if inline is not None else ((value.text or "") if value is not None else "")
                    if typ=="s" and text:
                        try: text=shared[int(text)]
                        except (ValueError,IndexError): pass
                    if formula is not None and formula.text: text=f"={formula.text}" + (f" [value: {text}]" if text else "")
                    if text: cells.append(f"{ref}: {text}")
                if cells: lines.append(" | ".join(cells))
            if lines:
                numeric_date_cells = any(
                    cell.attrib.get("t") not in {"s", "inlineStr", "str", "b", "e"}
                    and cell.find("x:v", ns) is not None
                    and bool(re.fullmatch(r"-?\d+(?:\.\d+)?", cell.find("x:v", ns).text or ""))
                    for row in _xml(zf,target).findall(".//x:sheetData/x:row",ns)
                    for cell in row.findall("x:c",ns)
                )
                metadata={"element":"sheet","sheet":name}
                if numeric_date_cells:
                    metadata["note"] = "Numeric date cells are preserved as raw serial values; no date-style inference is applied."
                segments.append({"text":"[Sheet: "+name+"]\n"+"\n".join(lines),"metadata":metadata})
    text=_clean("\n\n".join(s["text"] for s in segments))
    if not text: raise ValueError("XLSX contains no extractable cell content.")
    return ExtractionResult(text,None,segments,"xlsx",MIME_TYPES[".xlsx"])


def _extract_pptx(raw: bytes) -> ExtractionResult:
    with _safe_zip(raw) as zf:
        names=set(zf.namelist())
        slide_names={n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml",n)}
        if not slide_names: raise ValueError("Invalid PPTX archive.")
        ordered=[]
        try:
            pres=_xml(zf,"ppt/presentation.xml")
            rel_root=_xml(zf,"ppt/_rels/presentation.xml.rels")
            rid_targets={r.attrib.get("Id"):r.attrib.get("Target") for r in rel_root.findall("{*}Relationship")}
            for sld in pres.findall(".//{*}sldId"):
                rid=sld.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
                target=rid_targets.get(rid,"")
                target=target.lstrip("/")
                path=target if target.startswith("ppt/") else posixpath.normpath(posixpath.join("ppt",target))
                if path in slide_names: ordered.append(path)
        except ValueError:
            ordered=[]
        if not ordered:
            ordered=sorted(slide_names,key=lambda n:int(re.search(r"slide(\d+)",n).group(1)))
        slide_num={name:i for i,name in enumerate(ordered,1)}
        segments=[]
        for idx,name in enumerate(ordered,1):
            text=_iter_text(_xml(zf,name))
            if text: segments.append({"text":f"[Slide {idx}] {text}","metadata":{"element":"slide","slide":idx}})
        notes_by_slide={}
        for slide in ordered:
            slide_rels=posixpath.join(posixpath.dirname(slide),"_rels",posixpath.basename(slide)+".rels")
            if slide_rels not in names: continue
            try: rels_root=_xml(zf,slide_rels)
            except ValueError: continue
            for rel in rels_root.findall("{*}Relationship"):
                if "notesSlide" not in rel.attrib.get("Type",""): continue
                target=rel.attrib.get("Target","")
                note_path=posixpath.normpath(posixpath.join(posixpath.dirname(slide),target))
                if note_path in names: notes_by_slide[slide_num[slide]]=note_path
        # Compatibility fallback for simplified archives lacking relationship parts.
        if not notes_by_slide:
            for name in names:
                m=re.fullmatch(r"ppt/notesSlides/notesSlide(\d+)\.xml",name)
                if m:
                    number=int(m.group(1))
                    if number <= len(ordered): notes_by_slide[number]=name
        for idx,name in sorted(notes_by_slide.items()):
            text=_iter_text(_xml(zf,name))
            if text: segments.append({"text":f"[Slide {idx} notes] {text}","metadata":{"element":"speaker_notes","slide":idx}})
    text=_clean("\n\n".join(s["text"] for s in segments))
    if not text: raise ValueError("PPTX contains no extractable text.")
    return ExtractionResult(text,None,segments,"pptx",MIME_TYPES[".pptx"])


def _extract_odf(raw: bytes, ext: str) -> ExtractionResult:
    with _safe_zip(raw) as zf:
        if "content.xml" not in zf.namelist(): raise ValueError("Invalid OpenDocument archive.")
        text=_iter_text(_xml(zf,"content.xml"))
    if not text: raise ValueError("OpenDocument file has no extractable text.")
    return ExtractionResult(text,None,[{"text":text,"metadata":{"element":"document"}}],ext[1:],MIME_TYPES[ext])


def _extract_image(raw: bytes, ext: str) -> ExtractionResult:
    try:
        import pytesseract
        from PIL import Image
        text=_clean(pytesseract.image_to_string(Image.open(io.BytesIO(raw))))
    except Exception as exc: raise ValueError("Image OCR is unavailable on this server.") from exc
    if not text: raise ValueError("Image contains no extractable text.")
    return ExtractionResult(text,None,[{"text":text,"metadata":{"element":"ocr"}}],ext[1:],MIME_TYPES[ext])


def _extract_textual(raw: bytes, ext: str) -> ExtractionResult:
    text=_decode(raw)
    extra_segments = None
    if ext in {".html", ".htm"}:
        parser=_HTMLText(); parser.feed(text); text=" ".join(parser.parts)
    elif ext==".json":
        try: text=json.dumps(json.loads(text),ensure_ascii=False,indent=2)
        except json.JSONDecodeError as exc: raise ValueError(f"Invalid JSON: {exc}") from exc
    elif ext in {".csv", ".tsv"}:
        delimiter="\t" if ext==".tsv" else ","
        try:
            rows=list(csv.reader(io.StringIO(text),delimiter=delimiter))
        except csv.Error as exc:
            raise ValueError("CSV field too large or malformed") from exc
        rendered=[" | ".join(c.strip() for c in row) for row in rows]
        text="\n".join(rendered)
        if rows:
            # Keep the header in every independently indexed row group.
            header=rendered[0]
            groups=[]; current=[]; size=0
            for row_text in rendered[1:]:
                if current and size+len(row_text)+1 > 4000:
                    groups.append([header,*current]); current=[]; size=0
                current.append(row_text); size += len(row_text)+1
            if current: groups.append([header,*current])
            if not groups: groups=[[header]]
            extra_segments=[{"text":"\n".join(group),"metadata":{"element":"table","row_start":i}} for i,group in enumerate(groups)]
    elif ext==".xml":
        try: text=_iter_text(ET.fromstring(raw))
        except ET.ParseError as exc: raise ValueError(f"Invalid XML: {exc}") from exc
    elif ext==".eml":
        msg=BytesParser(policy=policy.default).parsebytes(raw)
        bodies=[]; filenames=[]
        for part in msg.walk():
            if part.is_multipart(): continue
            disposition=part.get_content_disposition()
            filename=part.get_filename()
            if disposition == "attachment" or filename:
                if filename: filenames.append(str(filename))
                continue
            if part.get_content_type() not in {"text/plain","text/html"}: continue
            try: content=part.get_content()
            except (LookupError, UnicodeError, KeyError): continue
            if part.get_content_type()=="text/html":
                parser=_HTMLText(); parser.feed(str(content)); content=" ".join(parser.parts)
            if str(content).strip(): bodies.append(str(content))
        fields=[f"Subject: {msg.get('subject','')}",f"From: {msg.get('from','')}",f"To: {msg.get('to','')}"]
        if bodies: fields.extend(bodies)
        if filenames: fields.append("Attachments: " + ", ".join(filenames))
        text="\n\n".join(fields)
    elif ext==".rtf":
        text=_rtf_to_text(text)
    text=_clean(text)
    if not text: raise ValueError("File has no extractable text.")
    segments=extra_segments or [{"text":text,"metadata":{"element":"text"}}]
    return ExtractionResult(text,None,segments,ext[1:],MIME_TYPES[ext])


def _validate_magic(raw: bytes, ext: str) -> None:
    signatures = {
        ".pdf": (b"%PDF-",),
        ".png": (b"\x89PNG\r\n\x1a\n",),
        ".jpg": (b"\xff\xd8\xff",),
        ".jpeg": (b"\xff\xd8\xff",),
        ".webp": (b"RIFF",),
        ".bmp": (b"BM",),
        ".tiff": (b"II*\x00", b"MM\x00*"),
        ".tif": (b"II*\x00", b"MM\x00*"),
        ".docx": (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"),
        ".xlsx": (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"),
        ".pptx": (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"),
        ".odt": (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"),
        ".ods": (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"),
        ".odp": (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"),
        ".rtf": (b"{\\rtf",),
    }
    expected = signatures.get(ext)
    if expected is None:
        return
    if ext == ".webp" and not (raw.startswith(b"RIFF") and raw[8:12] == b"WEBP"):
        raise ValueError("File content does not match the .webp extension.")
    if not raw.startswith(expected):
        raise ValueError(f"File content does not match the '{ext}' extension.")


def _validate_odf_mimetype(raw: bytes, ext: str) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            mimetype = zf.read("mimetype").decode("ascii").strip()
    except (KeyError, UnicodeDecodeError, zipfile.BadZipFile) as exc:
        raise ValueError("Invalid OpenDocument archive.") from exc
    expected = {
        ".odt": "application/vnd.oasis.opendocument.text",
        ".ods": "application/vnd.oasis.opendocument.spreadsheet",
        ".odp": "application/vnd.oasis.opendocument.presentation",
    }[ext]
    if mimetype != expected:
        raise ValueError(f"File content does not match the '{ext}' extension.")


def extract_document(
    raw: bytes,
    filename: str,
    *,
    include_combined_text: bool = True,
    include_segments: bool = True,
) -> ExtractionResult:
    ext=PurePosixPath(filename or "").suffix.casefold()
    if ext not in SUPPORTED_EXTENSIONS:
        if ext in LEGACY_BINARY_EXTENSIONS: raise ValueError(f"Legacy {ext} files are not supported. Convert to the modern format.")
        raise ValueError(f"File type '{ext or 'unknown'}' is not supported.")
    if not raw: raise ValueError("File is empty.")
    _validate_magic(raw, ext)
    if ext in {".odt",".ods",".odp"}:
        _validate_odf_mimetype(raw, ext)
    if ext==".pdf":
        return _extract_pdf(
            raw,
            include_combined_text=include_combined_text,
            include_segments=include_segments,
        )
    if ext==".docx": return _extract_docx(raw)
    if ext==".xlsx": return _extract_xlsx(raw)
    if ext==".pptx": return _extract_pptx(raw)
    if ext in {".odt",".ods",".odp"}: return _extract_odf(raw,ext)
    if ext in {".png",".jpg",".jpeg",".webp",".bmp",".tiff",".tif"}: return _extract_image(raw,ext)
    return _extract_textual(raw,ext)
