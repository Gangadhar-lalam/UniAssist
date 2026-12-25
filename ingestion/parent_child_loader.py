"""Universal PyMuPDF Parent-Child PDF loader, segmenter, and child chunker.

Works cleanly on all BoS syllabus PDFs AND all non-BoS handbooks, policies,
calendars, fee/placement reports, and faculty directories:
- Uses PyMuPDF for 100% verbatim text and headings (never drops UNIT I-VI,
  contact hours, lab assignments, or section numbers).
- Uses PyMuPDF `find_tables()` to convert structured tables into complete
  Markdown tables with zero `<br>` tags and zero mid-row splits.
- Produces complete `parent_sections` and ~200-250 token overlapping
  `child_chunks` with compact metadata headers for `all-MiniLM-L6-v2`.
"""

from functools import lru_cache
from pathlib import Path
import re

import pymupdf

from ingestion.document_loader import (
    RAW_DOCUMENTS_DIR,
    calculate_file_hash,
    discover_documents,
    generate_document_id,
)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHILD_TARGET_TOKENS = 200  # Leave headroom for header + special tokens inside 256 limit.
CHILD_MAX_TOKENS = 248
CHILD_OVERLAP_TOKENS = 35
POLICY_PARENT_TARGET_TOKENS = 750

COURSE_CODE_RE = re.compile(r"\b(\d{2}[A-Z]{2}\s?[A-Z0-9]{4})\b")
UNIT_RE = re.compile(r"\bUNIT\s*[-–—:]?\s*(I{1,3}|IV|V|VI|[1-6])\b", re.I)

_BRANCH_NAME_PATTERNS = (
    (re.compile(r"\baiml\b|\bai\s*&?\s*ml\b", re.I), "AIML"),
    (re.compile(r"\bcse\b", re.I), "CSE"),
    (re.compile(r"\bcivil\b", re.I), "CIVIL"),
    (re.compile(r"\bece\b", re.I), "ECE"),
    (re.compile(r"\beee\b", re.I), "EEE"),
    (re.compile(r"\bmech\b|\bmechanical\b", re.I), "MECH"),
    (re.compile(r"\bperforming\s*arts\b", re.I), "PERFORMING_ARTS"),
)

_SEMESTER_DETECT_PATTERNS = (
    ("E1S1", re.compile(r"\bE1\s*[-–—]?\s*S1\b", re.I)),
    ("E1S2", re.compile(r"\bE1\s*[-–—]?\s*S2\b", re.I)),
    ("E2S1", re.compile(r"\bE2\s*[-–—]?\s*S1\b", re.I)),
    ("E2S2", re.compile(r"\bE2\s*[-–—]?\s*S2\b", re.I)),
    ("E3S1", re.compile(r"\bE3\s*[-–—]?\s*S1\b", re.I)),
    ("E3S2", re.compile(r"\bE3\s*[-–—]?\s*S2\b", re.I)),
    ("E4S1", re.compile(r"\bE4\s*[-–—]?\s*S1\b", re.I)),
    ("E4S2", re.compile(r"\bE4\s*[-–—]?\s*S2\b", re.I)),
    # Allow \s* between words so spaceless PyMuPDF table headers like
    # 'ENGINEERINGSECONDYEAR:SEMESTER -2' still resolve cleanly.
    ("E1S1", re.compile(r"(?:1st|first)\s*year\s*[:\-–—,]?\s*sem(?:ester)?\s*[:\-–—]?\s*(?:1|i)(?![ivx0-9])", re.I)),
    ("E1S2", re.compile(r"(?:1st|first)\s*year\s*[:\-–—,]?\s*sem(?:ester)?\s*[:\-–—]?\s*(?:2|ii)(?![ivx0-9])", re.I)),
    ("E2S1", re.compile(r"(?:2nd|second)\s*year\s*[:\-–—,]?\s*sem(?:ester)?\s*[:\-–—]?\s*(?:1|i)(?![ivx0-9])", re.I)),
    ("E2S2", re.compile(r"(?:2nd|second)\s*year\s*[:\-–—,]?\s*sem(?:ester)?\s*[:\-–—]?\s*(?:2|ii)(?![ivx0-9])", re.I)),
    ("E3S1", re.compile(r"(?:3rd|third)\s*year\s*[:\-–—,]?\s*sem(?:ester)?\s*[:\-–—]?\s*(?:1|i)(?![ivx0-9])", re.I)),
    ("E3S2", re.compile(r"(?:3rd|third)\s*year\s*[:\-–—,]?\s*sem(?:ester)?\s*[:\-–—]?\s*(?:2|ii)(?![ivx0-9])", re.I)),
    ("E4S1", re.compile(r"(?:4th|fourth)\s*year\s*[:\-–—,]?\s*sem(?:ester)?\s*[:\-–—]?\s*(?:1|i)(?![ivx0-9])", re.I)),
    ("E4S2", re.compile(r"(?:4th|fourth)\s*year\s*[:\-–—,]?\s*sem(?:ester)?\s*[:\-–—]?\s*(?:2|ii)(?![ivx0-9])", re.I)),
)

_DEFINITION_HEADER_RE = re.compile(
    r"(?:^\s*[A-J]\.\s+(?:Definition|Range\s+of\s+Credits|Minimum\s+Number|Course\s+Level|"
    r"Course\s+Code\s+and\s+Definitions|Department\s+Codes|Structure\s+of\s+Program|"
    r"Semester[- ]wise\s+Credits|Assessment|Teaching\s+Eligibility))|"
    r"(?:^\s*(?:Abbreviations|Notations|Definitions)\s*:?)",
    re.I | re.M,
)

_POLICY_SECTION_RE = re.compile(
    r"^\s*(?:(?:\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z0-9 &()/'\-]{2,80})|(?:Annexure[-\s]*\d+\s*[:\-–]?.*)|(?:Step\s+\d+\b.*)|(?:CHAPTER\s*[-–]?\s*\d+.*))",
)

_TABLE_HEADER_MARKER_RE = re.compile(
    r"\b(?:course\s+code|course\s+name|course\s+title|l-t-p|credits?)\b",
    re.I,
)


@lru_cache(maxsize=1)
def _get_tokenizer():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(EMBEDDING_MODEL, local_files_only=True)
    except Exception:
        return None


def estimate_tokens(text: str) -> int:
    """Fast token estimate used during segmentation (avoids O(n^2) tokenizer calls)."""
    return int(len((text or "").split()) * 1.35)


def count_tokens(text: str) -> int:
    if not text:
        return 0
    tok = _get_tokenizer()
    if tok is not None and len(text) < 1600:
        return len(tok.encode(text, add_special_tokens=False, truncation=False))
    return estimate_tokens(text)


def detect_branch(document_name: str) -> str | None:
    """Assign branch code for BoS PDFs; keep NULL for general/policy/faculty PDFs."""
    name = document_name or ""
    if "bos" not in name.lower():
        return None
    for pat, code in _BRANCH_NAME_PATTERNS:
        if pat.search(name):
            return code
    return None


def detect_semester_code(text: str) -> str | None:
    """Detect RGUKT semester code (E1S1..E4S2) in a chunk/table body."""
    for code, pat in _SEMESTER_DETECT_PATTERNS:
        if pat.search(text or ""):
            return code
    return None


def _clean_cell(val) -> str:
    if val is None:
        return ""
    text = str(val).replace("\r", " ").replace("\n", " ")
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()
    # Rejoin PyMuPDF narrow-cell decimal splits like "21 5 ." -> "21.5" or "1 5 ." -> "1.5".
    m_dec = re.fullmatch(r"(\d+)\s+(\d)\s*\.", text)
    if m_dec:
        text = f"{m_dec.group(1)}.{m_dec.group(2)}"
    return text.replace("|", "/")


def _table_to_markdown(rows: list[list]) -> str:
    """Convert extracted table rows into a clean Markdown table with zero `<br>`."""
    cleaned_rows = []
    max_cols = 0
    for row in rows:
        cells = [_clean_cell(c) for c in (row or [])]
        if not any(cells):
            continue
        cleaned_rows.append(cells)
        max_cols = max(max_cols, len(cells))
    if not cleaned_rows or max_cols < 2:
        return ""

    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    # Drop columns that are completely empty across all rows.
    keep_cols = [i for i in range(max_cols) if any(r[i] for r in padded)]
    if len(keep_cols) < 2:
        return ""
    trimmed = [[r[i] for i in keep_cols] for r in padded]

    header = trimmed[0]
    sep = ["---"] * len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in trimmed[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _rect_contains_center(outer: tuple, inner: tuple) -> bool:
    cx = (inner[0] + inner[2]) / 2.0
    cy = (inner[1] + inner[3]) / 2.0
    return (outer[0] - 2 <= cx <= outer[2] + 2) and (outer[1] - 2 <= cy <= outer[3] + 2)


def _extract_page_items(page) -> list[dict]:
    """Extract ordered text blocks and clean Markdown tables from one PyMuPDF page.

    Never drops UNIT headings or Contact Hours lines: if a table wrapper bbox
    contains UNIT headings that the table extractor missed, falls back cleanly
    to raw verbatim text inside that bbox.
    """
    items = []
    table_bboxes = []

    try:
        # Skip expensive table detection on pages with almost no vector rulings.
        if len(page.get_drawings()) >= 4:
            found = page.find_tables()
            tables = found.tables if found else []
        else:
            tables = []
    except Exception:
        tables = []

    for tbl in tables:
        try:
            rows = tbl.extract()
        except Exception:
            continue
        if not rows or len(rows) < 2:
            continue
        bbox = tuple(tbl.bbox)
        raw_in_bbox = page.get_text("text", clip=pymupdf.Rect(bbox)) or ""
        md = _table_to_markdown(rows)
        if not md:
            continue
        # Guard against outer border boxes that wrap an entire syllabus page:
        # if the table swallows multiple UNIT headings or drops any UNIT heading,
        # emit the raw verbatim text blocks instead of squashing into Markdown cells.
        raw_units = len(UNIT_RE.findall(raw_in_bbox))
        md_units = len(UNIT_RE.findall(md))
        if raw_units >= 2 or (raw_units > 0 and md_units < raw_units):
            continue
        table_bboxes.append(bbox)
        items.append({
            "y0": bbox[1],
            "x0": bbox[0],
            "kind": "table",
            "text": md,
            "rows": rows,
        })

    # Extract non-table text blocks in reading order.
    for block in page.get_text("blocks") or []:
        x0, y0, x1, y1, text, _bnum, btype = block
        if btype != 0:  # text blocks only
            continue
        if any(_rect_contains_center(tb, (x0, y0, x1, y1)) for tb in table_bboxes):
            continue
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in (text or "").splitlines()]
        lines = [ln for ln in lines if ln]
        if not lines:
            continue
        items.append({
            "y0": y0,
            "x0": x0,
            "kind": "text",
            "text": "\n".join(lines),
            "rows": None,
        })

    items.sort(key=lambda it: (round(it["y0"], 1), round(it["x0"], 1)))
    return items


def _normalize_course_code(raw: str) -> str:
    return re.sub(r"\s+", "", raw or "").upper()


def _extract_course_meta_from_table(md_text: str, rows: list[list] | None) -> dict | None:
    """Detect a single-course metadata header table (Course Code | Title | Type | L-T-P | Credits)."""
    if not rows or len(rows) < 2 or len(rows) > 8:
        return None
    header_rows = rows[:2]
    header = " ".join(_clean_cell(c).lower() for r in header_rows for c in r)
    header_compact = re.sub(r"\s+", "", header)
    # Exclude multi-row semester overview tables
    if "sl.no" in header_compact or "s.no" in header_compact or "total" in md_text.lower():
        return None
    if "coursecode" not in header_compact and "code" not in header_compact:
        return None
    if not any(k in header_compact for k in ("title", "name", "subject", "credits", "ltp", "category", "type")):
        return None

    # Find data row containing a course code.
    data_cells = None
    code_raw = None
    code_col = None
    for row in rows[1:]:
        cleaned = [_clean_cell(c) for c in row]
        for ci, val in enumerate(cleaned):
            m = COURSE_CODE_RE.search(val.upper())
            if m:
                data_cells = cleaned
                code_raw = m.group(1)
                code_col = ci
                break
        if code_raw:
            break
    if not code_raw or not data_cells:
        return None

    # Ensure it's a single course (not a semester list with 2+ codes).
    all_codes = {_normalize_course_code(m) for m in COURSE_CODE_RE.findall(md_text.upper())}
    if len(all_codes) > 1:
        return None

    # Identify course title column from either of the first two header rows.
    title_col = None
    for hr in header_rows:
        for ci, cell in enumerate(hr):
            hc = re.sub(r"\s+", "", _clean_cell(cell).lower())
            if any(k in hc for k in ("title", "name", "subject")):
                title_col = ci
                break
        if title_col is not None:
            break

    title = None
    if title_col is not None:
        parts = []
        for row in rows[1:]:
            cleaned = [_clean_cell(c) for c in row]
            if title_col < len(cleaned) and cleaned[title_col]:
                val = cleaned[title_col]
                if not re.search(r"course\s*name|course\s*title", re.sub(r"\s+", "", val.lower())):
                    parts.append(val)
        if parts:
            title = " ".join(parts)

    if not title and code_col is not None and code_col + 1 < len(data_cells):
        title = data_cells[code_col + 1]
    if title:
        title = re.sub(r"-\s+", "", title).strip()
        title = re.sub(r"\b([A-Z])\s+([a-z]{2,})\b", r"\1\2", title)

    return {
        "course_code": _normalize_course_code(code_raw),
        "course_title": title or None,
    }


def _extract_course_meta_from_text(text: str) -> dict | None:
    """Detector for plain-text / stacked borderless course headers (e.g., 23CS1181, 26CE XX47)."""
    lower = (text or "").lower()
    if "course" not in lower or "code" not in lower:
        return None
    if not any(k in lower for k in ("name", "title", "l-t-p", "credits")):
        return None
    m = COURSE_CODE_RE.search((text or "").upper())
    if not m:
        return None
    all_codes = {_normalize_course_code(c) for c in COURSE_CODE_RE.findall((text or "").upper())}
    if len(all_codes) > 2:
        return None

    # 1. Explicit "Course Name = ..." / "Course Title: ..."
    tm = re.search(
        r"course\s+(?:name|title)\s*[:=]\s*([^\n|]+?)(?=\s*(?:course\s+(?:category|type)|l-t-p|credits|\n|$))",
        text,
        re.I,
    )
    title = re.sub(r"-\s+", "", tm.group(1)).strip(" .") if tm else None

    # 2. Stacked borderless table lines right after the course code:
    #    23CS1181 \n Problem Solving and Programming Through \n C Lab \n ESC \n 0-0-3 \n 1.5
    if not title:
        lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
        code_line_idx = next(
            (i for i, ln in enumerate(lines) if m.group(1).replace(" ", "") in ln.upper().replace(" ", "")),
            None,
        )
        if code_line_idx is not None:
            title_parts = []
            for ln in lines[code_line_idx + 1:code_line_idx + 5]:
                if re.fullmatch(r"(?:ESC|PCC|PEC|HSMC|BSC|OEC|MC|PR|PROJ)", ln, re.I):
                    break
                if re.match(r"^\d-\d-\d$", ln) or re.match(r"^\d+(?:\.\d+)?$", ln):
                    break
                if re.match(r"^course\s+(?:learning\s+)?objectives?", ln, re.I):
                    break
                title_parts.append(ln)
            if title_parts:
                title = re.sub(r"-\s+", "", " ".join(title_parts)).strip(" .")

    return {
        "course_code": _normalize_course_code(m.group(1)),
        "course_title": title or None,
    }


def _is_semester_overview_table(item: dict, preceding_text: str = "") -> tuple[bool, str | None]:
    """Detect a semester curriculum overview table (e.g. E1S1..E4S2 subjects + credits)."""
    if item["kind"] != "table":
        return False, None
    rows = item.get("rows") or []
    if not rows:
        return False, None
    md = item["text"]
    lower = md.lower()
    # Never misclassify "Semester-wise Credits Distribution" summary tables as subject lists.
    if "credits distribution" in lower or "credits distribution" in (preceding_text or "").lower():
        return False, None
    # Never misclassify a single-course header table (<= 1 course code) as a semester overview table.
    codes = {_normalize_course_code(c) for c in COURSE_CODE_RE.findall(md.upper())}
    if len(codes) < 2 and "total" not in lower:
        return False, None
    sem = detect_semester_code(md) or detect_semester_code(preceding_text)
    has_cols = ("course" in lower and ("credits" in lower or "title" in lower or "name" in lower or "code" in lower))
    if len(codes) >= 3 and has_cols:
        return True, sem
    if len(codes) >= 2 and (has_cols or "sl." in lower or "s.no" in lower):
        return True, sem
    if sem and "total" in lower and ("credits" in lower or len(codes) >= 1):
        return True, sem
    return False, None


def _is_lab_section(course_code: str | None, course_title: str | None, content: str) -> bool:
    code = _normalize_course_code(course_code)
    if len(code) == 8 and code[6] == "8":
        return True
    if course_title and re.search(r"\b(?:lab|laboratory|practical|workshop)\b", course_title, re.I):
        return True
    lower = (content or "").lower()
    has_lab_cue = any(
        k in lower for k in (
            "list of programming assignments",
            "list of experiments",
            "list of practicals",
            "experiments to be performed",
            "programming assignments",
        )
    )
    has_units = len(UNIT_RE.findall(content or "")) >= 3
    return has_lab_cue and not has_units


def _is_toc_page(page_num: int, full_text: str) -> bool:
    if page_num > 10:
        return False
    first_lines = "\n".join((full_text or "").splitlines()[:6]).lower()
    if re.search(r"\b(?:table\s+of\s+contents|contents|index)\b", first_lines):
        # Avoid flagging syllabus pages that merely have Course Contents.
        if "course contents" in first_lines or len(UNIT_RE.findall(full_text)) >= 2:
            return False
        return True
    return False


def _make_parent(
    document_id: str,
    document_name: str,
    seq: int,
    branch: str | None,
    section_type: str,
    page_start: int,
    page_end: int,
    content: str,
    course_code: str | None = None,
    course_title: str | None = None,
    semester_code: str | None = None,
    title: str | None = None,
) -> dict:
    clean = re.sub(r"<br\s*/?>", " ", content, flags=re.I).strip()
    clean = re.sub(r"\n{3,}", "\n\n", clean)
    if not title:
        title = course_title or (clean.splitlines()[0][:120].strip() if clean else document_name)
    return {
        "parent_id": f"{document_id}_P{seq:04d}",
        "document_id": document_id,
        "document_name": document_name,
        "branch": branch,
        "section_type": section_type,
        "course_code": course_code,
        "course_title": course_title,
        "semester_code": semester_code,
        "page_start": int(page_start),
        "page_end": int(page_end),
        "title": title,
        "content": clean,
        "token_count": count_tokens(clean),
    }


def _segment_bos_pdf(pdf_path: Path, document_id: str, document_name: str, branch: str) -> list[dict]:
    """Segment a BoS PDF into complete TOC, definition, semester_table, course, lab, and general parents."""
    parents: list[dict] = []
    seq = 1

    # Active accumulator
    active: dict | None = None

    def _flush():
        nonlocal active, seq
        if not active or not active["parts"]:
            active = None
            return
        content = "\n\n".join(p for p in active["parts"] if p.strip()).strip()
        if not content:
            active = None
            return
        stype = active["section_type"]
        if stype == "course" and _is_lab_section(active.get("course_code"), active.get("course_title"), content):
            stype = "lab"
        parents.append(_make_parent(
            document_id=document_id,
            document_name=document_name,
            seq=seq,
            branch=branch,
            section_type=stype,
            page_start=active["page_start"],
            page_end=active["page_end"],
            content=content,
            course_code=active.get("course_code"),
            course_title=active.get("course_title"),
            semester_code=active.get("semester_code"),
            title=active.get("title"),
        ))
        seq += 1
        active = None

    # Track latest semester banner text (e.g. "ENGINEERING SECOND YEAR: SEMESTER-2")
    # so courses and tables immediately below inherit the right semester_code.
    recent_sem_code: str | None = None
    
    with pymupdf.open(str(pdf_path)) as doc:
        for page_idx in range(len(doc)):
            page_num = page_idx + 1
            page = doc[page_idx]
            raw_page_text = page.get_text("text") or ""
            if not raw_page_text.strip():
                continue
            
            # TOC pages are standalone parents (never swallow into a course or definition).
            if _is_toc_page(page_num, raw_page_text):
                _flush()
                items = _extract_page_items(page)
                body = "\n\n".join(it["text"] for it in items) if items else raw_page_text.strip()
                parents.append(_make_parent(
                    document_id=document_id,
                    document_name=document_name,
                    seq=seq,
                    branch=branch,
                    section_type="toc",
                    page_start=page_num,
                    page_end=page_num,
                    content=body,
                    title=f"Table of Contents (Page {page_num})",
                ))
                seq += 1
                continue

            items = _extract_page_items(page)
            if not items:
                continue

            prev_text_on_page = ""
            for item in items:
                txt = item["text"].strip()
                if not txt:
                    continue

                # Ignore bare university letterhead noise when not inside a section yet.
                is_sem_banner = bool(detect_semester_code(txt) and len(txt) < 120)
                if is_sem_banner:
                    recent_sem_code = detect_semester_code(txt)

                # 1. Check semester curriculum overview table first.
                # Note: continuation rows on the next page (e.g. CSE BoS p.9 tbl[0]) inherit active E1S2.
                is_sem_tbl, tbl_sem = _is_semester_overview_table(item, prev_text_on_page)
                if (
                    not is_sem_tbl
                    and item["kind"] == "table"
                    and active
                    and active["section_type"] == "semester_table"
                    and page_num - active["page_end"] <= 1
                    and ("total" in txt.lower() or len(COURSE_CODE_RE.findall(txt.upper())) >= 1)
                    and not detect_semester_code(txt)
                    and not _extract_course_meta_from_table(txt, item.get("rows"))
                ):
                    is_sem_tbl = True
                    tbl_sem = active.get("semester_code")

                if is_sem_tbl:
                    sem_code = tbl_sem or recent_sem_code
                    # Merge only if continuing the EXACT same semester_table (never merge E2S1 & E2S2!).
                    if (
                        active
                        and active["section_type"] == "semester_table"
                        and active.get("semester_code") == sem_code
                        and page_num - active["page_end"] <= 1
                    ):
                        active["parts"].append(txt)
                        active["page_end"] = page_num
                    else:
                        _flush()
                        header_prefix = (
                            f"{prev_text_on_page.strip()}\n\n"
                            if prev_text_on_page.strip() and len(prev_text_on_page.strip()) < 140
                            else ""
                        )
                        active = {
                            "section_type": "semester_table",
                            "semester_code": sem_code,
                            "course_code": None,
                            "course_title": None,
                            "title": f"{branch} Semester Curriculum Table ({sem_code or 'Unknown'})",
                            "page_start": page_num,
                            "page_end": page_num,
                            "parts": [(header_prefix + txt).strip()],
                        }
                        if sem_code:
                            recent_sem_code = sem_code
                    prev_text_on_page = txt
                    continue

                # 2. Check individual course / lab header (starts a new course parent!).
                course_meta = (
                    _extract_course_meta_from_table(txt, item.get("rows"))
                    if item["kind"] == "table"
                    else _extract_course_meta_from_text(txt)
                )
                if course_meta:
                    _flush()
                    sem_for_course = detect_semester_code(prev_text_on_page) or recent_sem_code
                    parts = []
                    if (
                        prev_text_on_page.strip()
                        and len(prev_text_on_page.strip()) < 140
                        and detect_semester_code(prev_text_on_page)
                    ):
                        parts.append(prev_text_on_page.strip())
                    parts.append(txt)
                    active = {
                        "section_type": "course",
                        "course_code": course_meta["course_code"],
                        "course_title": course_meta["course_title"],
                        "semester_code": sem_for_course,
                        "title": (
                            f"{course_meta['course_code']} — {course_meta['course_title']}"
                            if course_meta["course_title"]
                            else course_meta["course_code"]
                        ),
                        "page_start": page_num,
                        "page_end": page_num,
                        "parts": parts,
                    }
                    prev_text_on_page = txt
                    continue
                    
                # 3. Check front-matter definition sections (only before detailed syllabus courses start,
                #    or on early pages <= 12).
                if page_num <= 12 and _DEFINITION_HEADER_RE.search(txt):
                    if active and active["section_type"] not in ("course", "lab"):
                        # Start a fresh definition parent for clean precision (e.g., E. Course Code and Definitions).
                        _flush()
                    elif not active:
                        pass
                    if not active or active["section_type"] not in ("course", "lab"):
                        first_ln = txt.splitlines()[0][:100].strip()
                        active = {
                            "section_type": "definition",
                            "course_code": None,
                            "course_title": None,
                            "semester_code": detect_semester_code(txt),
                            "title": first_ln,
                            "page_start": page_num,
                            "page_end": page_num,
                            "parts": [txt],
                        }
                        prev_text_on_page = txt
                        continue
                        
                # 4. Otherwise append to active parent (never drop any text or headings!).
                if active is not None:
                    # Do NOT keep appending unrelated subsequent pages into a finished semester_table.
                    if active["section_type"] == "semester_table":
                        if is_sem_banner and detect_semester_code(txt) != active.get("semester_code"):
                            _flush()
                            active = {
                                "section_type": "general",
                                "semester_code": detect_semester_code(txt),
                                "course_code": None,
                                "course_title": None,
                                "title": txt.splitlines()[0][:100].strip(),
                                "page_start": page_num,
                                "page_end": page_num,
                                "parts": [txt],
                            }
                            prev_text_on_page = txt
                            continue
                        if page_num > active["page_end"] and item["kind"] == "text" and not detect_semester_code(txt):
                            _flush()
                    # Flush oversized non-course parents so definition/general chunks stay compact.
                    if (
                        active is not None
                        and active["section_type"] in ("definition", "general")
                        and estimate_tokens("\n\n".join(active["parts"])) > POLICY_PARENT_TARGET_TOKENS
                        and item["kind"] == "text"
                    ):
                        _flush()

                if active is None:
                    stype = "definition" if (page_num <= 10 and "definition" in txt.lower()) else "general"
                    active = {
                        "section_type": stype,
                        "course_code": None,
                        "course_title": None,
                        "semester_code": recent_sem_code if stype != "definition" else None,
                        "title": txt.splitlines()[0][:100].strip(),
                        "page_start": page_num,
                        "page_end": page_num,
                        "parts": [txt],
                    }
                else:
                    active["parts"].append(txt)
                    active["page_end"] = page_num

                prev_text_on_page = txt

        _flush()

    return parents


def _segment_general_pdf(pdf_path: Path, document_id: str, document_name: str) -> list[dict]:
    """Segment non-BoS PDFs (policies, regulations, calendars, reports, faculty dirs)."""
    name_lower = document_name.lower()
    is_policy = any(
        k in name_lower for k in (
            "rule", "regulation", "policy", "noc", "guide", "fee",
            "scholarship", "calendar", "placement", "handbook", "circular", "notice",
        )
    )
    default_type = "policy" if is_policy else "general"

    parents: list[dict] = []
    seq = 1
    active: dict | None = None

    def _flush():
        nonlocal active, seq
        if not active or not active["parts"]:
            active = None
            return
        content = "\n\n".join(p for p in active["parts"] if p.strip()).strip()
        if not content:
            active = None
            return
        parents.append(_make_parent(
            document_id=document_id,
            document_name=document_name,
            seq=seq,
            branch=None,
            section_type=active["section_type"],
            page_start=active["page_start"],
            page_end=active["page_end"],
            content=content,
            title=active["title"],
        ))
        seq += 1
        active = None

    with pymupdf.open(str(pdf_path)) as doc:
        for page_idx in range(len(doc)):
            page_num = page_idx + 1
            items = _extract_page_items(doc[page_idx])
            if not items:
                continue
            for item in items:
                txt = item["text"].strip()
                if not txt:
                    continue
                first_line = txt.splitlines()[0].strip()
                starts_new = (
                    item["kind"] == "text"
                    and bool(_POLICY_SECTION_RE.match(first_line))
                    and active is not None
                    and estimate_tokens("\n\n".join(active["parts"])) >= 120
                )
                too_large = (
                    active is not None
                    and item["kind"] == "text"
                    and estimate_tokens("\n\n".join(active["parts"]) + "\n\n" + txt) > POLICY_PARENT_TARGET_TOKENS
                )
                if starts_new or too_large:
                    _flush()

                if active is None:
                    active = {
                        "section_type": default_type,
                        "title": first_line[:120],
                        "page_start": page_num,
                        "page_end": page_num,
                        "parts": [txt],
                    }
                else:
                    active["parts"].append(txt)
                    active["page_end"] = page_num

        _flush()

    return parents


def _format_child_header(parent: dict) -> str:
    fields = [parent["document_name"]]
    if parent.get("branch"):
        fields.append(parent["branch"])
    fields.append(parent["section_type"])
    if parent.get("course_code"):
        fields.append(parent["course_code"])
    if parent.get("course_title"):
        fields.append(parent["course_title"])
    elif parent.get("title"):
        fields.append(parent["title"][:60])
    if parent.get("semester_code"):
        fields.append(parent["semester_code"])
    p_start, p_end = parent["page_start"], parent["page_end"]
    fields.append(f"p.{p_start}" if p_start == p_end else f"p.{p_start}-{p_end}")
    return "[" + " | ".join(fields) + "]"


def _split_text_overlapping(text: str, max_body_tokens: int, overlap_tokens: int) -> list[str]:
    """Split text into overlapping slices respecting `max_body_tokens`."""
    if not text or not text.strip():
        return []
    if count_tokens(text) <= max_body_tokens:
        return [text.strip()]

    tok = _get_tokenizer()
    if tok is not None:
        token_ids = tok.encode(text, add_special_tokens=False, truncation=False)
        slices = []
        step = max(40, max_body_tokens - overlap_tokens)
        for start in range(0, len(token_ids), step):
            window = token_ids[start:start + max_body_tokens]
            decoded = tok.decode(window, skip_special_tokens=True).strip()
            if decoded:
                slices.append(decoded)
            if start + max_body_tokens >= len(token_ids):
                break
        return slices

    # Fallback word-based sliding window.
    words = text.split()
    max_words = max(60, int(max_body_tokens / 1.35))
    overlap_words = max(10, int(overlap_tokens / 1.35))
    step = max(30, max_words - overlap_words)
    return [
        " ".join(words[i:i + max_words]).strip()
        for i in range(0, len(words), step)
        if words[i:i + max_words]
    ]


def build_child_chunks(parents: list[dict]) -> list[dict]:
    """Split parent_sections into ~200-250 token overlapping child chunks with metadata headers."""
    children: list[dict] = []
    global_idx = 0

    for parent in parents:
        header = _format_child_header(parent)
        header_tokens = count_tokens(header) + 4
        body_budget = max(80, min(CHILD_TARGET_TOKENS, CHILD_MAX_TOKENS - header_tokens))

        slices = _split_text_overlapping(
            parent["content"],
            max_body_tokens=body_budget,
            overlap_tokens=CHILD_OVERLAP_TOKENS,
        )
        p_start, p_end = parent["page_start"], parent["page_end"]
        num_slices = max(1, len(slices))
        for local_i, body in enumerate(slices):
            # Linearly approximate page_number across parent's page span.
            if p_end > p_start and num_slices > 1:
                est_page = p_start + round((local_i / (num_slices - 1)) * (p_end - p_start))
            else:
                est_page = p_start
            children.append({
                "child_id": f"{parent['parent_id']}_C{local_i:03d}",
                "parent_id": parent["parent_id"],
                "document_id": parent["document_id"],
                "document_name": parent["document_name"],
                "page_number": int(est_page),
                "chunk_index": global_idx,
                "content": f"{header}\n{body}",
            })
            global_idx += 1
        
    return children


def parse_pdf_to_parent_child(
    pdf_path: str | Path,
    document_id: str | None = None,
    document_name: str | None = None,
) -> tuple[list[dict], list[dict], dict]:
    """Parse any PDF into (parent_sections, child_chunks, metadata_dict)."""
    path = Path(pdf_path)
    doc_id = document_id or generate_document_id(path)
    doc_name = document_name or path.name
    file_hash = calculate_file_hash(path)
    source_path = str(path.resolve())
    branch = detect_branch(doc_name)

    if branch is not None:
        parents = _segment_bos_pdf(path, doc_id, doc_name, branch)
    else:
        parents = _segment_general_pdf(path, doc_id, doc_name)

    children = build_child_chunks(parents)
    meta = {
        "document_id": doc_id,
        "document_name": doc_name,
        "source_path": source_path,
        "file_hash": file_hash,
        "branch": branch,
    }
    return parents, children, meta
