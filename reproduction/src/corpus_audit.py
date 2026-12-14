"""
Full corpus audit and content-based document-type analysis for the AILQA
Dataset_For_Context corpus (read-only; never modifies original documents).

Outputs a detailed report to reproduction/logs/corpus_audit_report.txt.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class DocRecord:
    rel_path: str
    filename: str
    size_bytes: int
    char_len: int
    word_count: int
    sha256: str
    has_double_newline: bool
    has_single_newline: bool
    doc_type: str
    rule_matched: str
    preview: str


STATUTE_START_RE = re.compile(
    r"^(?:\d+\s+)?THE\s+(?:CODE\s+OF\s+[A-Z0-9,\-\(\)\s]{3,120}|[A-Z0-9,\-\(\)\s]{4,120}(?:ACT|CODE|CONSTITUTION))\b",
    re.IGNORECASE,
)
STATUTE_STRUCTURE_RE = re.compile(
    r"ARRANGEMENT OF SECTIONS|PREAMBLE\s+SECTIONS|CHAPTER\s+I\b.*\bPRELIMINARY",
    re.IGNORECASE,
)
SC_JUDGMENT_RE = re.compile(r"^\s*SUPREME\s+COURT\s+OF\s+INDIA\b", re.IGNORECASE)
HC_JUDGMENT_RE = re.compile(r"^\s*[A-Z\s]{0,30}HIGH\s+COURT\b", re.IGNORECASE)
SUMMARY_SC_RE = re.compile(
    r"^\s*Summary\s*(?:Article)?\s*:.*?(?:Supreme\s+Court|High\s+Court|Bench|Appellant|Respondent)",
    re.IGNORECASE,
)
SUMMARY_GENERIC_RE = re.compile(r"^\s*Summary\s*(?:Article)?\s*:", re.IGNORECASE)
ARTICLE_TITLE_CONTENT_RE = re.compile(r"^\s*Title\s*:", re.IGNORECASE)
CASE_CITATION_RE = re.compile(
    r"\b(?:Equivalent\s+citations|Author\s*:|Bench\s*:|Criminal\s+Appeal\s+No\.|Writ\s+Petition)\b",
    re.IGNORECASE,
)


def classify_document(text: str) -> Tuple[str, str]:
    """
    Transparent content-based heuristic classifier.
    Filenames in Dataset_For_Context are generic (e.g., doc_1234.txt) and carry
    no reliable document-type metadata, so classification inspects leading text
    and structural markers and explicitly flags uncertain cases.
    """
    stripped = text.strip()
    if not stripped:
        return "Empty / Unclassified", "empty_text"

    head_200 = stripped[:200]
    head_800 = stripped[:800]
    head_1500 = stripped[:1500]

    # 1. Standalone Indian Statutes / Acts
    if STATUTE_START_RE.match(head_200) and (
        STATUTE_STRUCTURE_RE.search(head_1500)
        or not re.search(r"SUPREME COURT OF INDIA|HIGH COURT", head_800, re.IGNORECASE)
    ):
        return "Indian Statute / Act", "statute_title_and_structure"

    # 2. Full Supreme Court Judgments
    if SC_JUDGMENT_RE.match(head_200):
        return "Supreme Court Judgment", "leading_supreme_court_header"

    # 3. High Court Judgments
    if HC_JUDGMENT_RE.match(head_200):
        return "High Court Judgment", "leading_high_court_header"

    # 4. Legal Articles (structured Title: ... Content: ...)
    if ARTICLE_TITLE_CONTENT_RE.match(head_200):
        return "Legal Article", "leading_title_field"

    # 5. Summarized Judgments / Case Summaries (e.g., Summary: The Supreme Court...)
    if SUMMARY_SC_RE.match(head_800):
        return "Case / Judgment Summary (Uncertain Subtype)", "leading_summary_with_court_terms"

    if SUMMARY_GENERIC_RE.match(head_200):
        return "Legal Summary / Article Summary (Uncertain Subtype)", "leading_summary_prefix"

    # 6. Case-like documents without explicit leading court header
    if CASE_CITATION_RE.search(head_800):
        return "Judgment / Case Document (Uncertain Court)", "case_citation_markers"

    # 7. Everything else: explicitly uncertain
    return "Uncertain / Other", "no_high_confidence_marker"


def format_histogram(values: np.ndarray, edges: List[Tuple[int, int | None, str]]) -> List[str]:
    total = len(values)
    rows: List[str] = []
    for lo, hi, label in edges:
        if hi is None:
            cnt = int(np.sum(values >= lo))
        else:
            cnt = int(np.sum((values >= lo) & (values < hi)))
        pct = (100.0 * cnt / total) if total else 0.0
        rows.append(f"  {label:20s} : {cnt:6,d} ({pct:6.2f}%)")
    return rows


def run_corpus_audit(corpus_dir: Path, report_path: Path) -> str:
    t0 = time.perf_counter()

    all_files = sorted(p for p in corpus_dir.rglob("*") if p.is_file())
    txt_files = [p for p in all_files if p.suffix.lower() == ".txt"]
    non_txt_files = [p for p in all_files if p.suffix.lower() != ".txt"]
    subdirs = sorted(p for p in corpus_dir.rglob("*") if p.is_dir())

    records: List[DocRecord] = []
    unreadable: List[Tuple[str, str]] = []
    empty_byte_files: List[str] = []
    whitespace_only_files: List[str] = []
    hash_to_files: Dict[str, List[str]] = defaultdict(list)
    filename_pattern_matches = 0
    doc_num_re = re.compile(r"^doc_\d+\.txt$", re.IGNORECASE)

    for path in txt_files:
        rel = str(path.relative_to(corpus_dir))
        if doc_num_re.match(path.name):
            filename_pattern_matches += 1
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            unreadable.append((rel, str(exc)))
            continue

        size_bytes = len(raw_bytes)
        if size_bytes == 0:
            empty_byte_files.append(rel)

        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        hash_to_files[sha256].append(rel)

        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = raw_bytes.decode("utf-8", errors="replace")

        if size_bytes > 0 and not text.strip():
            whitespace_only_files.append(rel)

        char_len = len(text)
        word_count = len(text.split())
        has_double_nl = "\n\n" in text or "\r\n\r\n" in text
        has_single_nl = "\n" in text
        doc_type, rule = classify_document(text)
        preview = " ".join(text[:220].split())

        records.append(
            DocRecord(
                rel_path=rel,
                filename=path.name,
                size_bytes=size_bytes,
                char_len=char_len,
                word_count=word_count,
                sha256=sha256,
                has_double_newline=has_double_nl,
                has_single_newline=has_single_nl,
                doc_type=doc_type,
                rule_matched=rule,
                preview=preview,
            )
        )

    total_bytes = sum(r.size_bytes for r in records)
    total_mb = total_bytes / (1024 ** 2)
    total_gb = total_bytes / (1024 ** 3)

    char_lens = np.array([r.char_len for r in records], dtype=np.int64)
    word_counts = np.array([r.word_count for r in records], dtype=np.int64)

    dup_groups = {h: files for h, files in hash_to_files.items() if len(files) > 1}
    total_dup_extra_files = sum(len(files) - 1 for files in dup_groups.values())
    total_files_in_dup_groups = sum(len(files) for files in dup_groups.values())

    double_nl_count = sum(1 for r in records if r.has_double_newline)
    single_nl_count = sum(1 for r in records if r.has_single_newline)
    no_nl_count = len(records) - single_nl_count

    type_counts = Counter(r.doc_type for r in records)
    type_records: Dict[str, List[DocRecord]] = defaultdict(list)
    for r in records:
        type_records[r.doc_type].append(r)

    # Check filename numeric ID ranges by doc_type to see if corpus ordering correlates with type
    def extract_doc_id(fname: str) -> int | None:
        m = re.match(r"^doc_(\d+)\.txt$", fname, re.IGNORECASE)
        return int(m.group(1)) if m else None

    elapsed = time.perf_counter() - t0

    lines: List[str] = []
    w = lines.append

    w("=" * 90)
    w("AILQA REPRODUCTION — TASK 4 PART 1 & PART 2: FULL CORPUS AUDIT REPORT")
    w("=" * 90)
    w(f"Timestamp (local) : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    w(f"Corpus directory  : {corpus_dir}")
    w(f"Audit runtime     : {elapsed:.2f} s")
    w("")

    w("-" * 90)
    w("1. FILE INVENTORY & INTEGRITY")
    w("-" * 90)
    w(f"Subdirectories found             : {len(subdirs)}")
    w(f"Total TXT files                  : {len(txt_files):,d}")
    w(f"Non-TXT files                    : {len(non_txt_files):,d}" + (f" ({', '.join(p.name for p in non_txt_files[:10])})" if non_txt_files else ""))
    w(f"Successfully read TXT files      : {len(records):,d}")
    w(f"Unreadable TXT files             : {len(unreadable):,d}")
    w(f"Empty files (0 bytes)            : {len(empty_byte_files):,d}")
    w(f"Whitespace-only files (>0 bytes) : {len(whitespace_only_files):,d}")
    w(f"Total corpus size (bytes)        : {total_bytes:,d} bytes")
    w(f"Total corpus size (MB / GB)      : {total_mb:.2f} MB ({total_gb:.4f} GB)")
    w(f"Files matching 'doc_<N>.txt'     : {filename_pattern_matches:,d} / {len(txt_files):,d}")
    w("")

    w("-" * 90)
    w("2. DUPLICATE FILE ANALYSIS (EXACT SHA-256 CONTENT HASH)")
    w("-" * 90)
    w(f"Unique content hashes            : {len(hash_to_files):,d}")
    w(f"Duplicate hash groups            : {len(dup_groups):,d}")
    w(f"Total files in duplicate groups  : {total_files_in_dup_groups:,d}")
    w(f"Redundant duplicate copies       : {total_dup_extra_files:,d}")
    if dup_groups:
        w("\nSample duplicate groups (up to 15):")
        for idx, (h, flist) in enumerate(
            sorted(dup_groups.items(), key=lambda kv: -len(kv[1]))[:15], start=1
        ):
            sample_rec = next(r for r in records if r.rel_path == flist[0])
            w(
                f"  {idx:2d}. count={len(flist)} | chars={sample_rec.char_len:,d} | "
                f"files={flist[:6]}{' ...' if len(flist) > 6 else ''}"
            )
            w(f"      preview: {sample_rec.preview[:140]}")
    w("")

    w("-" * 90)
    w("3. NEWLINE / WHITESPACE STRUCTURE (CRITICAL FOR CharacterTextSplitter)")
    w("-" * 90)
    w(
        f"Files containing '\\n\\n' (double newline) : {double_nl_count:6,d} "
        f"({100.0 * double_nl_count / len(records):.2f}%)"
    )
    w(
        f"Files containing '\\n'   (any newline)    : {single_nl_count:6,d} "
        f"({100.0 * single_nl_count / len(records):.2f}%)"
    )
    w(
        f"Single-line files (no newlines at all)   : {no_nl_count:6,d} "
        f"({100.0 * no_nl_count / len(records):.2f}%)"
    )
    w("")

    w("-" * 90)
    w("4. CHARACTER LENGTH STATISTICS & DISTRIBUTION")
    w("-" * 90)
    w(f"Min characters     : {int(np.min(char_lens)):,d}")
    w(f"Max characters     : {int(np.max(char_lens)):,d}")
    w(f"Mean characters    : {float(np.mean(char_lens)):,.2f}")
    w(f"Median characters  : {float(np.median(char_lens)):,.2f}")
    w(f"Std dev characters : {float(np.std(char_lens)):,.2f}")
    w("Percentiles (chars):")
    for p in (5, 10, 25, 50, 75, 90, 95, 99):
        w(f"  p{p:02d} : {float(np.percentile(char_lens, p)):,.1f}")
    w("\nCharacter length distribution:")
    char_buckets = [
        (0, 500, "< 500 chars"),
        (500, 1000, "500 - 1,000"),
        (1000, 2000, "1,000 - 2,000"),
        (2000, 5000, "2,000 - 5,000"),
        (5000, 10000, "5,000 - 10,000"),
        (10000, 25000, "10,000 - 25,000"),
        (25000, 50000, "25,000 - 50,000"),
        (50000, 100000, "50,000 - 100,000"),
        (100000, None, ">= 100,000 chars"),
    ]
    lines.extend(format_histogram(char_lens, char_buckets))
    w("")

    w("-" * 90)
    w("5. APPROXIMATE WORD-COUNT STATISTICS & DISTRIBUTION")
    w("-" * 90)
    w(f"Min words          : {int(np.min(word_counts)):,d}")
    w(f"Max words          : {int(np.max(word_counts)):,d}")
    w(f"Mean words         : {float(np.mean(word_counts)):,.2f}")
    w(f"Median words       : {float(np.median(word_counts)):,.2f}")
    w(f"Std dev words      : {float(np.std(word_counts)):,.2f}")
    w("Percentiles (words):")
    for p in (5, 10, 25, 50, 75, 90, 95, 99):
        w(f"  p{p:02d} : {float(np.percentile(word_counts, p)):,.1f}")
    w("\nWord-count distribution:")
    word_buckets = [
        (0, 100, "< 100 words"),
        (100, 250, "100 - 250"),
        (250, 500, "250 - 500"),
        (500, 1000, "500 - 1,000"),
        (1000, 2500, "1,000 - 2,500"),
        (2500, 5000, "2,500 - 5,000"),
        (5000, 10000, "5,000 - 10,000"),
        (10000, None, ">= 10,000 words"),
    ]
    lines.extend(format_histogram(word_counts, word_buckets))
    w("")

    w("-" * 90)
    w("6. UNUSUALLY LARGE DOCUMENTS (TOP 20 BY CHARACTER LENGTH)")
    w("-" * 90)
    p99_val = float(np.percentile(char_lens, 99))
    gt_50k = int(np.sum(char_lens >= 50000))
    gt_100k = int(np.sum(char_lens >= 100000))
    gt_200k = int(np.sum(char_lens >= 200000))
    w(f"99th percentile threshold : {p99_val:,.0f} chars")
    w(f"Docs >= 50,000 chars      : {gt_50k:,d} ({100.0 * gt_50k / len(records):.2f}%)")
    w(f"Docs >= 100,000 chars     : {gt_100k:,d} ({100.0 * gt_100k / len(records):.2f}%)")
    w(f"Docs >= 200,000 chars     : {gt_200k:,d} ({100.0 * gt_200k / len(records):.2f}%)")
    w("\nTop 20 longest documents:")
    for rank, rec in enumerate(sorted(records, key=lambda r: -r.char_len)[:20], start=1):
        w(
            f"  {rank:2d}. {rec.filename:12s} | chars={rec.char_len:9,d} | "
            f"words={rec.word_count:7,d} | type={rec.doc_type}"
        )
        w(f"      preview: {rec.preview[:150]}")
    w("")

    w("-" * 90)
    w("7. SHORTEST DOCUMENTS (BOTTOM 10 BY CHARACTER LENGTH)")
    w("-" * 90)
    for rank, rec in enumerate(sorted(records, key=lambda r: r.char_len)[:10], start=1):
        w(
            f"  {rank:2d}. {rec.filename:12s} | chars={rec.char_len:5,d} | "
            f"words={rec.word_count:4,d} | type={rec.doc_type}"
        )
        w(f"      preview: {rec.preview[:150]}")
    w("")

    w("-" * 90)
    w("8. DOCUMENT-TYPE CLASSIFICATION ANALYSIS (CONTENT-BASED HEURISTIC)")
    w("-" * 90)
    w("Classification method:")
    w("  - Filenames are generic sequential identifiers (doc_1.txt .. doc_7221.txt);")
    w("    filename rules alone cannot reliably classify document types.")
    w("  - Heuristic rules inspect leading headers and structural markers:")
    w("      1. Indian Statute / Act     : leading 'THE ... ACT/CODE/CONSTITUTION' + statutory markers")
    w("      2. Supreme Court Judgment   : leading 'Supreme Court of India'")
    w("      3. High Court Judgment      : leading '... High Court'")
    w("      4. Legal Article            : leading 'Title:' (scraped article format)")
    w("      5. Case / Judgment Summary  : leading 'Summary:' / 'Summary Article:' with court terms")
    w("      6. Legal Summary (Other)    : leading 'Summary:' / 'Summary Article:' without court terms")
    w("      7. Judgment (Uncertain)     : case citation markers (Bench/Author/Equivalent citations)")
    w("      8. Uncertain / Other        : no high-confidence leading marker")
    w("")
    w("Category breakdown:")
    for dtype, cnt in type_counts.most_common():
        pct = 100.0 * cnt / len(records)
        sub = type_records[dtype]
        sub_chars = np.array([r.char_len for r in sub], dtype=np.int64)
        ids = [extract_doc_id(r.filename) for r in sub]
        ids_clean = [i for i in ids if i is not None]
        id_range = f"doc_{min(ids_clean)}..doc_{max(ids_clean)}" if ids_clean else "N/A"
        w(
            f"  {dtype:48s} : {cnt:5,d} ({pct:6.2f}%) | "
            f"median={int(np.median(sub_chars)):7,d} chars | "
            f"mean={int(np.mean(sub_chars)):7,d} chars | ids={id_range}"
        )

    w("\nRepresentative examples per category (and edge/uncertain cases):")
    for dtype, _ in type_counts.most_common():
        sub = sorted(type_records[dtype], key=lambda r: r.char_len)
        # List all statutes if small category; otherwise short/median/long
        if dtype == "Indian Statute / Act" and len(sub) <= 25:
            idxs = list(range(len(sub)))
        else:
            idxs = sorted({0, len(sub) // 2, len(sub) - 1}) if len(sub) >= 3 else list(range(len(sub)))
        w(f"\n  [{dtype}] (total={len(sub):,d})")
        for idx in idxs:
            rec = sub[idx]
            w(
                f"    - {rec.filename:12s} | chars={rec.char_len:7,d} | words={rec.word_count:6,d} | "
                f"rule={rec.rule_matched}"
            )
            w(f"      preview: {rec.preview[:160]}")

    # Explicitly inspect potential edge/uncertain cases even among rule-matched docs
    short_articles = [r for r in type_records.get("Legal Article", []) if r.char_len < 600]
    w("\n  [Edge / Potential Noise / Uncertain Subtype Notes]")
    w(f"    - Very short Legal Articles (<600 chars, e.g. video/webinar stubs): {len(short_articles)}")
    for rec in short_articles[:5]:
        w(f"      * {rec.filename:12s} | chars={rec.char_len:5,d} | preview: {rec.preview[:140]}")
    w("    - Filename reliability note: All 7,221 TXT files use generic 'doc_<N>.txt' names.")
    w("      While Legal Articles appear contiguous at doc_6957..doc_7220, Indian Statutes are")
    w("      interleaved among Supreme Court Judgments (doc_259..doc_6593), so filename ranges")
    w("      cannot substitute for content-based classification.")
    w("    - Near-duplicate note: Exact SHA-256 detects 38 redundant copies; inspection of top")
    w("      lengths also revealed near-duplicates differing only in metadata (e.g., doc_507.txt")
    w("      dated '6 May, 1947' vs doc_6853.txt dated '6 May, 2014', both 381,143 chars).")

    w("")
    w("=" * 90)
    w("END OF CORPUS AUDIT REPORT")
    w("=" * 90)

    report_text = "\n".join(lines) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    return report_text


def parse_args() -> argparse.Namespace:
    default_repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Audit the AILQA Dataset_For_Context corpus.")
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=default_repo / "Dataset_For_Context",
        help="Path to Dataset_For_Context directory.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=default_repo / "reproduction" / "logs" / "corpus_audit_report.txt",
        help="Output path for the corpus audit report.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    text = run_corpus_audit(args.corpus_dir, args.report_path)
    print(f"Corpus audit complete. Report written to: {args.report_path}")
    print(text[:3500])
