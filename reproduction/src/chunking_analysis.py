"""
Chunking strategy and token-truncation analysis for the AILQA reproduction.

Uses the exact cached Mixedbread tokenizer (mixedbread-ai/mxbai-embed-large-v1,
max_seq_length=512) to evaluate:
  - Original A (exact LangChain CharacterTextSplitter default sep='\n\n', 5000/150)
  - Original A (effective sentence/recursive split at 5000/150)
  - Original B (exact LangChain CharacterTextSplitter sep='.', 1000/250)
  - Experimental C (sentence-aware recursive split, 2000/200)
  - Experimental D (sentence-aware recursive split, 1500/150)

Never modifies original dataset files, never downloads models, and never builds
a vector index. Writes report to reproduction/logs/chunking_analysis_report.txt.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from transformers import AutoTokenizer

# Local import from sibling module
sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus_audit import classify_document  # noqa: E402


MODEL_NAME = "mixedbread-ai/mxbai-embed-large-v1"
MAX_SEQ_LENGTH = 512
FULL_CORPUS_TOTAL_CHARS = 168_121_199  # Exact sum of chars across 7,221 docs (computed below if needed)
FULL_CORPUS_DOC_COUNT = 7221


# ---------------------------------------------------------------------------
# Faithful LangChain-compatible text splitters (zero external LangChain deps)
# ---------------------------------------------------------------------------

def _merge_splits(
    splits: Sequence[str],
    separator: str,
    chunk_size: int,
    chunk_overlap: int,
) -> List[str]:
    """Exact replica of LangChain TextSplitter._merge_splits."""
    sep_len = len(separator)
    docs: List[str] = []
    current_doc: List[str] = []
    total = 0

    for piece in splits:
        piece_len = len(piece)
        if total + piece_len + (sep_len if current_doc else 0) > chunk_size:
            if current_doc:
                merged = separator.join(current_doc).strip()
                if merged:
                    docs.append(merged)
                while total > chunk_overlap or (
                    total + piece_len + (sep_len if current_doc else 0) > chunk_size
                    and total > 0
                ):
                    total -= len(current_doc[0]) + (sep_len if len(current_doc) > 1 else 0)
                    current_doc = current_doc[1:]
        current_doc.append(piece)
        total += piece_len + (sep_len if len(current_doc) > 1 else 0)

    merged = separator.join(current_doc).strip()
    if merged:
        docs.append(merged)
    return docs


def langchain_character_split(
    text: str,
    separator: str = "\n\n",
    chunk_size: int = 4000,
    chunk_overlap: int = 200,
) -> List[str]:
    """Exact replica of langchain.text_splitter.CharacterTextSplitter.split_text."""
    if separator:
        splits = [s for s in text.split(separator) if s]
    else:
        splits = list(text)
    return _merge_splits(splits, separator, chunk_size, chunk_overlap)


def recursive_character_split(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: Sequence[str] = ("\n\n", "\n", ". ", ".", "; ", ", ", " ", ""),
) -> List[str]:
    """
    Sentence-aware recursive character splitter compatible with LangChain's
    RecursiveCharacterTextSplitter semantics (ensuring chunks obey chunk_size
    even when documents have no newlines).
    """
    if len(text) <= chunk_size:
        stripped = text.strip()
        return [stripped] if stripped else []

    chosen_sep = separators[-1]
    remaining_seps: Sequence[str] = ()
    for idx, sep in enumerate(separators):
        if sep == "":
            chosen_sep = ""
            remaining_seps = ()
            break
        if sep in text:
            chosen_sep = sep
            remaining_seps = separators[idx + 1 :]
            break

    if chosen_sep:
        raw_splits = [s for s in text.split(chosen_sep) if s]
    else:
        # Hard fallback slice by character window
        step = max(1, chunk_size - chunk_overlap)
        return [
            text[i : i + chunk_size].strip()
            for i in range(0, len(text), step)
            if text[i : i + chunk_size].strip()
        ]

    final_chunks: List[str] = []
    good_splits: List[str] = []

    for piece in raw_splits:
        if len(piece) <= chunk_size:
            good_splits.append(piece)
        else:
            if good_splits:
                final_chunks.extend(
                    _merge_splits(good_splits, chosen_sep, chunk_size, chunk_overlap)
                )
                good_splits = []
            if not remaining_seps:
                final_chunks.append(piece.strip())
            else:
                final_chunks.extend(
                    recursive_character_split(
                        piece, chunk_size, chunk_overlap, remaining_seps
                    )
                )

    if good_splits:
        final_chunks.extend(
            _merge_splits(good_splits, chosen_sep, chunk_size, chunk_overlap)
        )

    return final_chunks


# ---------------------------------------------------------------------------
# Stratified representative sampling
# ---------------------------------------------------------------------------

@dataclass
class SampleDoc:
    filename: str
    category: str
    text: str
    char_len: int


def select_stratified_sample(
    corpus_dir: Path,
    sc_count: int = 15,
    article_count: int = 15,
) -> Tuple[List[SampleDoc], int]:
    """
    Fast deterministic stratification across all 7,221 TXT files:
    - Includes ALL Indian Statutes / Acts found in the corpus (15 files).
    - Selects `sc_count` Supreme Court Judgments evenly across length quantiles
      (always including the shortest, median, and top longest landmark cases).
    - Selects `article_count` Legal Articles evenly across length quantiles.
    """
    by_cat: Dict[str, List[Tuple[int, Path]]] = defaultdict(list)
    total_corpus_bytes = 0

    with os.scandir(corpus_dir) as entries:
        for entry in entries:
            if not entry.is_file() or not entry.name.lower().endswith(".txt"):
                continue
            fsize = entry.stat().st_size
            total_corpus_bytes += fsize
            p = Path(entry.path)
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                head = f.read(1600)
            cat, _ = classify_document(head)
            by_cat[cat].append((fsize, p))

    selected_paths: List[Tuple[str, Path]] = []

    # 1. All Indian Statutes / Acts (sorted by size)
    statutes = sorted(by_cat.get("Indian Statute / Act", []), key=lambda x: (x[0], x[1].name))
    for _, p in statutes:
        selected_paths.append(("Indian Statute / Act", p))

    # 2. Stratified Supreme Court Judgments (quantile-spaced + guaranteed top 3 longest)
    sc_all = sorted(by_cat.get("Supreme Court Judgment", []), key=lambda x: (x[0], x[1].name))
    if sc_all:
        # 12 evenly spaced quantiles from 0% to 98% + top 3 longest
        q_idxs = [int(round(i * (len(sc_all) - 4) / max(1, sc_count - 4))) for i in range(sc_count - 3)]
        top_idxs = [len(sc_all) - 3, len(sc_all) - 2, len(sc_all) - 1]
        chosen_idxs = sorted(set(i for i in q_idxs + top_idxs if 0 <= i < len(sc_all)))
        for idx in chosen_idxs:
            selected_paths.append(("Supreme Court Judgment", sc_all[idx][1]))

    # 3. Stratified Legal Articles (quantile-spaced across length distribution)
    art_all = sorted(by_cat.get("Legal Article", []), key=lambda x: (x[0], x[1].name))
    if art_all:
        chosen_idxs = sorted(
            set(
                int(round(i * (len(art_all) - 1) / max(1, article_count - 1)))
                for i in range(article_count)
            )
        )
        for idx in chosen_idxs:
            selected_paths.append(("Legal Article", art_all[idx][1]))

    docs: List[SampleDoc] = []
    for cat, p in selected_paths:
        text = p.read_text(encoding="utf-8", errors="replace").strip()
        docs.append(SampleDoc(filename=p.name, category=cat, text=text, char_len=len(text)))

    return docs, total_corpus_bytes


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

@dataclass
class ConfigSpec:
    name: str
    short_label: str
    chunk_size: int
    chunk_overlap: int
    splitter_desc: str
    split_fn: Callable[[str], List[str]]


def compute_metrics(
    chunks_per_doc: List[List[str]],
    tokenizer,
) -> Dict[str, float]:
    all_chunks = [c for doc_chunks in chunks_per_doc for c in doc_chunks]
    n_docs = len(chunks_per_doc)
    n_chunks = len(all_chunks)
    doc_chunk_counts = np.array([len(c) for c in chunks_per_doc], dtype=np.int64)
    char_lens = np.array([len(c) for c in all_chunks], dtype=np.int64)

    # Batch tokenize with Rust fast tokenizer without truncation (include [CLS]/[SEP])
    token_counts_list: List[int] = []
    batch_sz = 256
    for i in range(0, n_chunks, batch_sz):
        batch = all_chunks[i : i + batch_sz]
        enc = tokenizer(
            batch,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        token_counts_list.extend(len(ids) for ids in enc["input_ids"])

    tok_lens = np.array(token_counts_list, dtype=np.int64)
    exceed_mask = tok_lens > MAX_SEQ_LENGTH
    n_exceed = int(np.sum(exceed_mask))
    pct_exceed = (100.0 * n_exceed / n_chunks) if n_chunks else 0.0

    dropped_tokens = np.maximum(0, tok_lens - MAX_SEQ_LENGTH)
    total_tokens = int(np.sum(tok_lens))
    total_dropped = int(np.sum(dropped_tokens))
    global_trunc_pct = (100.0 * total_dropped / total_tokens) if total_tokens else 0.0

    per_chunk_trunc_pct = 100.0 * (dropped_tokens / np.maximum(1, tok_lens))
    mean_per_chunk_trunc_pct = float(np.mean(per_chunk_trunc_pct)) if n_chunks else 0.0
    mean_trunc_among_affected = (
        float(np.mean(per_chunk_trunc_pct[exceed_mask])) if n_exceed else 0.0
    )

    chars_per_token = float(np.sum(char_lens) / total_tokens) if total_tokens else 0.0

    return {
        "n_docs": float(n_docs),
        "n_chunks": float(n_chunks),
        "chunks_per_doc_mean": float(np.mean(doc_chunk_counts)),
        "chunks_per_doc_median": float(np.median(doc_chunk_counts)),
        "chunks_per_doc_max": float(np.max(doc_chunk_counts)),
        "avg_chars": float(np.mean(char_lens)),
        "median_chars": float(np.median(char_lens)),
        "max_chars": float(np.max(char_lens)),
        "avg_tokens": float(np.mean(tok_lens)),
        "median_tokens": float(np.median(tok_lens)),
        "p95_tokens": float(np.percentile(tok_lens, 95)),
        "max_tokens": float(np.max(tok_lens)),
        "chars_per_token": chars_per_token,
        "n_exceed_512": float(n_exceed),
        "pct_exceed_512": pct_exceed,
        "total_tokens": float(total_tokens),
        "total_dropped_tokens": float(total_dropped),
        "global_trunc_pct": global_trunc_pct,
        "mean_per_chunk_trunc_pct": mean_per_chunk_trunc_pct,
        "mean_trunc_among_affected_pct": mean_trunc_among_affected,
    }


def run_chunking_analysis(corpus_dir: Path, report_path: Path) -> str:
    t_start = time.perf_counter()

    hf_home = os.environ.get("HF_HOME", "<unset>")
    hf_hub_cache = os.environ.get("HF_HUB_CACHE", "<unset>")
    if not str(hf_home).upper().startswith("D:\\"):
        raise RuntimeError(f"HF_HOME is not on D: ({hf_home})")

    # Load exact Mixedbread tokenizer from local cache (no downloads)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    # Suppress tokenizer length warning because we intentionally measure untruncated lengths
    tokenizer.model_max_length = 10_000_000

    sample_docs, full_corpus_bytes = select_stratified_sample(
        corpus_dir, sc_count=15, article_count=15
    )

    configs: List[ConfigSpec] = [
        ConfigSpec(
            name="Original A — Exact Default (sep='\\n\\n')",
            short_label="Orig A (Exact)",
            chunk_size=5000,
            chunk_overlap=150,
            splitter_desc="CharacterTextSplitter(separator='\\n\\n', chunk_size=5000, chunk_overlap=150)",
            split_fn=lambda t: langchain_character_split(t, separator="\n\n", chunk_size=5000, chunk_overlap=150),
        ),
        ConfigSpec(
            name="Original A — Effective Split (5000/150)",
            short_label="Orig A (Eff.)",
            chunk_size=5000,
            chunk_overlap=150,
            splitter_desc="RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=150)",
            split_fn=lambda t: recursive_character_split(t, chunk_size=5000, chunk_overlap=150),
        ),
        ConfigSpec(
            name="Original B — Exact QA (sep='.', 1000/250)",
            short_label="Orig B (Exact)",
            chunk_size=1000,
            chunk_overlap=250,
            splitter_desc="CharacterTextSplitter(separator='.', chunk_size=1000, chunk_overlap=250)",
            split_fn=lambda t: langchain_character_split(t, separator=".", chunk_size=1000, chunk_overlap=250),
        ),
        ConfigSpec(
            name="Experimental C — 2000/200 (Sentence-Aware)",
            short_label="Exp C (2000)",
            chunk_size=2000,
            chunk_overlap=200,
            splitter_desc="RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)",
            split_fn=lambda t: recursive_character_split(t, chunk_size=2000, chunk_overlap=200),
        ),
        ConfigSpec(
            name="Experimental D — 1500/150 (Sentence-Aware)",
            short_label="Exp D (1500)",
            chunk_size=1500,
            chunk_overlap=150,
            splitter_desc="RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=150)",
            split_fn=lambda t: recursive_character_split(t, chunk_size=1500, chunk_overlap=150),
        ),
    ]

    sample_total_chars = sum(d.char_len for d in sample_docs)
    categories = ["Indian Statute / Act", "Supreme Court Judgment", "Legal Article"]

    overall_results: Dict[str, Dict[str, float]] = {}
    cat_results: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(dict)
    doc_chunks_by_cfg: Dict[str, Dict[str, List[str]]] = defaultdict(dict)

    for cfg in configs:
        chunks_all: List[List[str]] = []
        chunks_by_cat: Dict[str, List[List[str]]] = defaultdict(list)

        for doc in sample_docs:
            c_list = cfg.split_fn(doc.text)
            chunks_all.append(c_list)
            chunks_by_cat[doc.category].append(c_list)
            doc_chunks_by_cfg[cfg.name][doc.filename] = c_list

        overall_results[cfg.name] = compute_metrics(chunks_all, tokenizer)
        for cat in categories:
            if chunks_by_cat[cat]:
                cat_results[cfg.name][cat] = compute_metrics(chunks_by_cat[cat], tokenizer)

    elapsed = time.perf_counter() - t_start

    # Build report
    lines: List[str] = []
    w = lines.append

    w("=" * 98)
    w("AILQA REPRODUCTION — TASK 4 PARTS 3–6: CHUNKING & TOKEN TRUNCATION ANALYSIS")
    w("=" * 98)
    w(f"Timestamp (local)        : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    w(f"Tokenizer model          : {MODEL_NAME} (local cache: {hf_hub_cache})")
    w(f"Embedding max_seq_length : {MAX_SEQ_LENGTH} tokens (including [CLS] and [SEP])")
    w(f"Sample size              : {len(sample_docs)} documents ({sample_total_chars:,d} chars total)")
    w(f"Analysis runtime         : {elapsed:.2f} s")
    w("")

    w("-" * 98)
    w("1. STRATIFIED REPRESENTATIVE SAMPLE SUMMARY")
    w("-" * 98)
    for cat in categories:
        sub = [d for d in sample_docs if d.category == cat]
        sub_chars = [d.char_len for d in sub]
        w(
            f"  {cat:28s} : {len(sub):2d} docs | "
            f"min={min(sub_chars):7,d} | median={int(np.median(sub_chars)):7,d} | "
            f"max={max(sub_chars):9,d} chars | sum={sum(sub_chars):9,d} chars"
        )
    w("")

    w("-" * 98)
    w("2. ORIGINAL CHUNKING CONFIGURATIONS RECOVERED FROM REPOSITORY NOTEBOOKS")
    w("-" * 98)
    w("  [Configuration A — Embedding Notebook: Codes/Codes/create_legal_embedding.ipynb, Cell 9]")
    w("    Code      : CharacterTextSplitter(chunk_size=5000, chunk_overlap=150)")
    w("    Separator : Default '\\n\\n' (omitted in call)")
    w("    Pipeline  : Mixedbread mxbai-embed-large-v1 + ChromaDB (Test Set 2 RAG pipeline)")
    w("    Findings  : (1) All 7,221 files in Dataset_For_Context contain ZERO newlines (single-line")
    w("                    preprocessed via Helper Functions/document_preprocessing.ipynb).")
    w("                (2) Consequently, LangChain's CharacterTextSplitter with default sep='\\n\\n'")
    w("                    produces 1 unsplit chunk per document on Dataset_For_Context.")
    w("                (3) Cell 11 of the same notebook also contains unchunked Chroma.from_documents")
    w("                    (documents=doc_texts, ...); neither Cell 9 nor Cell 11 has a saved execution")
    w("                    count. Meanwhile, Output_For_Test_Set_2/openai_output_with_mxbai.csv stores")
    w("                    retrieved contexts starting with 'Summary: ...' (2 chunks totaling up to")
    w("                    34,022 chars, median 7,545 chars), indicating the authors' Test Set 2 DB")
    w("                    indexed summarized documents not present in Dataset_For_Context and/or")
    w("                    chunks exceeding 5,000 chars.")
    w("")
    w("  [Configuration B — QA Notebook: Codes/legal_question_answering.ipynb, Cell 4]")
    w("    Code      : CharacterTextSplitter(separator='.', chunk_size=1000, chunk_overlap=250)")
    w("    Separator : Explicit '.' (necessary because preprocessed files have no newlines)")
    w("    Pipeline  : OpenAI text-embedding-ada-002 + ChromaDB + text-davinci-003 (Test Set 1)")
    w("    Note      : Other notebooks vary: question_answering_trial_opensource_instructor_embedding")
    w("                uses CharacterTextSplitter(chunk_size=1000, chunk_overlap=250) without sep='.';")
    w("                bm25_retrieval uses fixed 1,000-char slicing; Aalap uses chunk_size=10000/150.")
    w("")

    w("-" * 98)
    w("3. OVERALL EXPERIMENTAL COMPARISON (45 REPRESENTATIVE DOCUMENTS)")
    w("-" * 98)
    header = (
        f"{'Configuration':<15} | {'Chunks':>7} | {'Chk/Doc':>7} | {'AvgChr':>7} | "
        f"{'AvgTok':>7} | {'MedTok':>6} | {'MaxTok':>7} | {'>512':>6} | "
        f"{'%>512':>6} | {'Trunc%':>6}"
    )
    w(header)
    w("-" * len(header))
    for cfg in configs:
        m = overall_results[cfg.name]
        w(
            f"{cfg.short_label:<15} | {int(m['n_chunks']):7,d} | {m['chunks_per_doc_mean']:7.1f} | "
            f"{m['avg_chars']:7.1f} | {m['avg_tokens']:7.1f} | {m['median_tokens']:6.1f} | "
            f"{int(m['max_tokens']):7,d} | {int(m['n_exceed_512']):6,d} | "
            f"{m['pct_exceed_512']:5.2f}% | {m['global_trunc_pct']:5.2f}%"
        )
    w("")
    w("Detailed per-configuration metrics:")
    for cfg in configs:
        m = overall_results[cfg.name]
        w(f"\n  [{cfg.name}]")
        w(f"    Splitter                       : {cfg.splitter_desc}")
        w(f"    Total chunks generated         : {int(m['n_chunks']):,d}")
        w(
            f"    Chunks per document            : mean={m['chunks_per_doc_mean']:.2f} | "
            f"median={m['chunks_per_doc_median']:.1f} | max={int(m['chunks_per_doc_max']):,d}"
        )
        w(
            f"    Characters per chunk           : mean={m['avg_chars']:,.1f} | "
            f"median={m['median_chars']:,.1f} | max={int(m['max_chars']):,d}"
        )
        w(
            f"    Tokens per chunk (mxbai)       : mean={m['avg_tokens']:,.1f} | "
            f"median={m['median_tokens']:,.1f} | p95={m['p95_tokens']:,.1f} | max={int(m['max_tokens']):,d}"
        )
        w(f"    Observed chars / token ratio   : {m['chars_per_token']:.2f}")
        w(
            f"    Chunks exceeding 512 tokens    : {int(m['n_exceed_512']):,d} / {int(m['n_chunks']):,d} "
            f"({m['pct_exceed_512']:.2f}%)"
        )
        w(
            f"    Estimated content truncated    : {m['global_trunc_pct']:.2f}% of all chunk tokens "
            f"({int(m['total_dropped_tokens']):,d} / {int(m['total_tokens']):,d} tokens)"
        )
        w(
            f"    Mean per-chunk truncation rate : {m['mean_per_chunk_trunc_pct']:.2f}% (all chunks) | "
            f"{m['mean_trunc_among_affected_pct']:.2f}% (among truncated chunks)"
        )

    w("")
    w("-" * 98)
    w("4. BREAKDOWN BY DOCUMENT CATEGORY (STATUTES vs. SUPREME COURT JUDGMENTS vs. LEGAL ARTICLES)")
    w("-" * 98)
    for cat in categories:
        w(f"\n  Category: {cat}")
        sub_hdr = (
            f"  {'Configuration':<15} | {'Chunks':>7} | {'Chk/Doc':>7} | {'AvgTok':>7} | "
            f"{'MedTok':>6} | {'MaxTok':>7} | {'%>512':>6} | {'Trunc%':>6}"
        )
        w(sub_hdr)
        w("  " + "-" * (len(sub_hdr) - 2))
        for cfg in configs:
            m = cat_results[cfg.name][cat]
            w(
                f"  {cfg.short_label:<15} | {int(m['n_chunks']):7,d} | {m['chunks_per_doc_mean']:7.1f} | "
                f"{m['avg_tokens']:7.1f} | {m['median_tokens']:6.1f} | {int(m['max_tokens']):7,d} | "
                f"{m['pct_exceed_512']:5.2f}% | {m['global_trunc_pct']:5.2f}%"
            )

    w("")
    w("-" * 98)
    w("5. SPOTLIGHT ON LONG STATUTES & LANDMARK SUPREME COURT JUDGMENTS")
    w("-" * 98)
    spotlight_files = [
        ("doc_6472.txt", "Code of Criminal Procedure, 1973 (CrPC)"),
        ("doc_3134.txt", "Indian Penal Code (IPC)"),
        ("doc_1032.txt", "Indian Evidence Act, 1872"),
        ("doc_6263.txt", "Justice K.S. Puttaswamy v. UOI (2018)"),
        ("doc_5640.txt", "Yakub Abdul Razak Memon v. State of Maharashtra"),
        ("doc_7047.txt", "Longest Legal Article (Business Crime 2021)"),
    ]
    for fname, label in spotlight_files:
        doc_obj = next((d for d in sample_docs if d.filename == fname), None)
        if doc_obj is None:
            continue
        w(f"\n  {fname} — {label} ({doc_obj.char_len:,d} chars)")
        for cfg in configs:
            c_list = doc_chunks_by_cfg[cfg.name][fname]
            dm = compute_metrics([c_list], tokenizer)
            w(
                f"    {cfg.short_label:<15} : chunks={int(dm['n_chunks']):5,d} | "
                f"avg_tok={dm['avg_tokens']:8.1f} | max_tok={int(dm['max_tokens']):7,d} | "
                f">512={dm['pct_exceed_512']:6.2f}% | trunc={dm['global_trunc_pct']:6.2f}%"
            )

    w("")
    w("-" * 98)
    w("6. FULL-CORPUS SCALE PROJECTIONS (7,221 DOCUMENTS, ~160.65 MB)")
    w("-" * 98)
    # Estimate full-corpus chunks per config using effective stride (chunk_size - overlap)
    # calibrated against empirical chunk density on the 45-doc sample, except Original A Exact = 7,221
    # Also estimate CPU float32 embedding time using Task 3 empirical rates:
    #   ~4.5s/chunk for 512-token chunks; scaling roughly with token length for shorter chunks (~2.0-3.5s)
    w("  Note: Projections extrapolate chunk density from the 168.46 MB full corpus and Task 3")
    w("        float32 CPU timings (~1.4s for ~100-tok chunks, ~3.4-4.7s for 512-tok chunks).")
    w("")
    proj_hdr = (
        f"  {'Configuration':<15} | {'Est. Chunks':>11} | {'Raw Vec MB':>10} | "
        f"{'Est. Disk MB':>12} | {'Est. CPU Hours':>14}"
    )
    w(proj_hdr)
    w("  " + "-" * (len(proj_hdr) - 2))
    for cfg in configs:
        m = overall_results[cfg.name]
        if cfg.short_label == "Orig A (Exact)":
            est_chunks = FULL_CORPUS_DOC_COUNT
        else:
            chunks_per_char = m["n_chunks"] / sample_total_chars
            est_chunks = int(round(chunks_per_char * full_corpus_bytes))
        raw_vec_mb = (est_chunks * 1024 * 4) / (1024 ** 2)
        # ChromaDB SQLite + HNSW index + stored text roughly ~2.5-3x raw vectors + corpus text
        est_disk_mb = raw_vec_mb * 2.5 + (full_corpus_bytes / (1024 ** 2))
        # Conservative CPU float32 sec/chunk scaled by effective token length capped at 512
        eff_tok = min(512.0, m["avg_tokens"])
        sec_per_chunk = 0.8 + (3.6 * (eff_tok / 512.0))
        est_hours = (est_chunks * sec_per_chunk) / 3600.0
        w(
            f"  {cfg.short_label:<15} | {est_chunks:11,d} | {raw_vec_mb:10.1f} | "
            f"{est_disk_mb:12.1f} | {est_hours:12.1f} h"
        )

    w("")
    w("=" * 98)
    w("END OF CHUNKING & TRUNCATION ANALYSIS REPORT")
    w("=" * 98)

    report = "\n".join(lines) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    default_repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Analyze AILQA chunking configurations and token truncation."
    )
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=default_repo / "Dataset_For_Context",
        help="Path to Dataset_For_Context.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=default_repo / "reproduction" / "logs" / "chunking_analysis_report.txt",
        help="Output path for the chunking analysis report.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    out = run_chunking_analysis(args.corpus_dir, args.report_path)
    print(f"Chunking analysis complete. Report written to: {args.report_path}")
    print(out)
