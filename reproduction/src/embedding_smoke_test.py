"""
Modular smoke test and CPU benchmark for the original AILQA embedding model
(mixedbread-ai/mxbai-embed-large-v1).

Preserves the exact encoding behavior from Codes/Codes/create_legal_embedding.ipynb:
- No custom instruction prefixes or query prompts.
- No embedding normalization.
- Same SentenceTransformer model used for documents and queries.
- Explicit CPU execution.

Note on Transformers 5.x / Sentence Transformers 6.x CPU dtype behavior:
`mixedbread-ai/mxbai-embed-large-v1` specifies `torch_dtype: float16` in its
config.json. Under transformers 5.x, loading without `model_kwargs` loads
weights in `torch.float16` on CPU, triggering a SentenceTransformer warning
about severely degraded CPU speed compared to `torch.float32`. This script
explicitly records a single-document default (float16) vs float32 comparison
and runs the full CPU benchmark in `torch.float32` (matching original float32
CPU behavior) unless `--dtype auto` is passed.
"""

from __future__ import annotations

import argparse
import gc
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import psutil
import torch
from sentence_transformers import SentenceTransformer


MODEL_NAME = "mixedbread-ai/mxbai-embed-large-v1"

# Representative sample of 6 documents spanning Indian statutes, Supreme Court
# judgments, and legal articles from Dataset_For_Context.
SAMPLE_CORPUS_FILES: List[Tuple[str, str]] = [
    ("doc_1032.txt", "Indian Statute (Indian Evidence Act, 1872)"),
    ("doc_1630.txt", "Indian Statute (Information Technology Act, 2000)"),
    ("doc_100.txt", "Supreme Court Judgment (Short)"),
    ("doc_1011.txt", "Supreme Court Judgment (Medium)"),
    ("doc_6974.txt", "Legal Article (Short)"),
    ("doc_6967.txt", "Legal Article (Medium-Long)"),
]

SAMPLE_SHORT_QUESTION = (
    "Can a person apply for anticipatory bail in India after an FIR has been "
    "registered under non-bailable sections of the Indian Penal Code?"
)


@dataclass
class SampleDocument:
    filename: str
    category: str
    text: str
    char_count: int
    word_count: int


class OriginalAILQAEmbeddings:
    """
    Faithful wrapper replicating MyEmbeddings from create_legal_embedding.ipynb.
    No normalization or custom query/document prompt prefixes are applied.
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: str = "cpu",
        local_files_only: bool = False,
        torch_dtype: Optional[torch.dtype] = torch.float32,
    ) -> None:
        self.model_name = model_name
        self.device = device
        model_kwargs = {"dtype": torch_dtype} if torch_dtype is not None else None
        self.model = SentenceTransformer(
            model_name,
            device=device,
            local_files_only=local_files_only,
            model_kwargs=model_kwargs,
        )

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return [self.model.encode(t).tolist() for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode(text).tolist()


def get_process_rss_mb() -> float:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def load_sample_documents(corpus_dir: Path) -> List[SampleDocument]:
    docs: List[SampleDocument] = []
    for filename, category in SAMPLE_CORPUS_FILES:
        file_path = corpus_dir / filename
        if not file_path.is_file():
            raise FileNotFoundError(f"Expected sample document not found: {file_path}")
        text = file_path.read_text(encoding="utf-8", errors="replace").strip()
        docs.append(
            SampleDocument(
                filename=filename,
                category=category,
                text=text,
                char_count=len(text),
                word_count=len(text.split()),
            )
        )
    return docs


def resolve_model_cache_dir(model_name: str) -> Path | None:
    hf_hub_cache = os.environ.get("HF_HUB_CACHE")
    hf_home = os.environ.get("HF_HOME")
    hub_root = (
        Path(hf_hub_cache)
        if hf_hub_cache
        else (Path(hf_home) / "hub" if hf_home else None)
    )
    if hub_root is None:
        return None
    cache_folder_name = "models--" + model_name.replace("/", "--")
    candidate = hub_root / cache_folder_name
    return candidate if candidate.exists() else None


def get_dir_size_mb(path: Path) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                total += fpath.stat().st_size
            except OSError:
                pass
    return total / (1024 * 1024)


def validate_embedding(
    vec: Sequence[float], expected_dim: int, label: str
) -> Tuple[bool, Dict[str, object]]:
    arr = np.asarray(vec, dtype=np.float64)
    is_1d = arr.ndim == 1
    dim_ok = is_1d and arr.shape[0] == expected_dim
    finite_ok = bool(np.all(np.isfinite(arr)))
    has_nan = bool(np.any(np.isnan(arr)))
    has_inf = bool(np.any(np.isinf(arr)))
    l2_norm = float(np.linalg.norm(arr)) if finite_ok else float("nan")
    passed = dim_ok and finite_ok
    return passed, {
        "label": label,
        "dim": int(arr.shape[0]) if is_1d else -1,
        "finite": finite_ok,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "l2_norm": l2_norm,
        "passed": passed,
    }


def run_benchmark(
    repo_root: Path,
    log_path: Path,
    local_files_only: bool = False,
    dtype_mode: str = "float32",
    compare_default_fp16: bool = True,
) -> str:
    lines: List[str] = []

    def log(msg: str = "") -> None:
        lines.append(msg)
        print(msg, flush=True)

    corpus_dir = repo_root / "Dataset_For_Context"

    hf_home = os.environ.get("HF_HOME", "<unset>")
    hf_hub_cache = os.environ.get("HF_HUB_CACHE", "<unset>")

    log("=" * 80)
    log("AILQA REPRODUCTION — TASK 3 EMBEDDING SMOKE TEST & CPU BENCHMARK")
    log("=" * 80)
    log(f"Timestamp (local) : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"Model identifier  : {MODEL_NAME}")
    log(f"HF_HOME           : {hf_home}")
    log(f"HF_HUB_CACHE      : {hf_hub_cache}")
    log(f"PyTorch version   : {torch.__version__}")
    log(f"CUDA available    : {torch.cuda.is_available()}")
    log(f"CPU thread count  : {torch.get_num_threads()}")
    log(f"local_files_only  : {local_files_only}")
    log(f"Benchmark dtype   : {dtype_mode}")

    # Enforce D: drive cache policy before loading
    if not str(hf_home).upper().startswith("D:\\") or not str(hf_hub_cache).upper().startswith("D:\\"):
        raise RuntimeError(
            f"Refusing to load model because HF cache is not configured on D: "
            f"(HF_HOME={hf_home}, HF_HUB_CACHE={hf_hub_cache})"
        )

    sample_docs = load_sample_documents(corpus_dir)
    long_passage_doc = next(d for d in sample_docs if d.filename == "doc_6967.txt")
    long_passage = long_passage_doc.text

    rss_start = get_process_rss_mb()
    log(f"\n[Memory] RSS at script start : {rss_start:.2f} MB")

    # Optional 1-document check of unmodified default load (float16 under transformers 5.x)
    fp16_vec_f64: Optional[np.ndarray] = None
    fp16_time: Optional[float] = None
    if compare_default_fp16 and dtype_mode == "float32":
        log("\n" + "-" * 80)
        log("COMPATIBILITY CHECK: UNMODIFIED DEFAULT LOAD (CPU DTYPE DIAGNOSTIC)")
        log("-" * 80)
        t_def_load = time.perf_counter()
        default_embedder = OriginalAILQAEmbeddings(
            model_name=MODEL_NAME,
            device="cpu",
            local_files_only=local_files_only,
            torch_dtype=None,
        )
        def_load_sec = time.perf_counter() - t_def_load
        def_param_dtype = str(next(default_embedder.model.parameters()).dtype)
        rss_fp16 = get_process_rss_mb()

        t_def_enc = time.perf_counter()
        raw_fp16 = default_embedder.model.encode(long_passage)
        fp16_time = time.perf_counter() - t_def_enc
        fp16_vec_f64 = np.asarray(raw_fp16, dtype=np.float64)

        log(f"Default load param dtype  : {def_param_dtype}")
        log(f"Default load time         : {def_load_sec:.3f} s")
        log(f"Default encode (1 doc)    : {fp16_time:.3f} s (output dtype={raw_fp16.dtype})")
        log(f"[Memory] RSS (fp16 load)  : {rss_fp16:.2f} MB")

        del default_embedder
        gc.collect()

    rss_before_load = get_process_rss_mb()
    selected_dtype = torch.float32 if dtype_mode == "float32" else None

    # Load model explicitly on CPU for primary benchmark
    t_load_start = time.perf_counter()
    embedder = OriginalAILQAEmbeddings(
        model_name=MODEL_NAME,
        device="cpu",
        local_files_only=local_files_only,
        torch_dtype=selected_dtype,
    )
    load_time_sec = time.perf_counter() - t_load_start
    rss_after_load = get_process_rss_mb()

    model = embedder.model
    embedding_dim = (
        model.get_embedding_dimension()
        if hasattr(model, "get_embedding_dimension")
        else model.get_sentence_embedding_dimension()
    )
    max_seq_len = model.max_seq_length
    total_params = sum(p.numel() for p in model.parameters())
    model_param_dtype = str(next(model.parameters()).dtype)
    model_device = str(model.device)
    cache_dir = resolve_model_cache_dir(MODEL_NAME)
    cache_size_mb = get_dir_size_mb(cache_dir) if cache_dir else 0.0

    log("\n" + "-" * 80)
    log("MODEL PROPERTIES")
    log("-" * 80)
    log(f"Model loaded successfully : True")
    log(f"Model loading time        : {load_time_sec:.3f} s")
    log(f"Embedding dimension       : {embedding_dim}")
    log(f"Maximum sequence length   : {max_seq_len}")
    log(f"Total parameters          : {total_params:,}")
    log(f"Model parameter dtype     : {model_param_dtype}")
    log(f"Device used               : {model_device}")
    log(f"Resolved cache directory  : {cache_dir}")
    log(f"Cached model disk size    : {cache_size_mb:.2f} MB")
    log(
        f"[Memory] RSS after load   : {rss_after_load:.2f} MB "
        f"(delta vs pre-load {rss_after_load - rss_before_load:+.2f} MB; "
        f"vs start +{rss_after_load - rss_start:.2f} MB)"
    )

    log("\n" + "-" * 80)
    log(f"REPRESENTATIVE CORPUS SAMPLE ({len(sample_docs)} DOCUMENTS)")
    log("-" * 80)
    for idx, doc in enumerate(sample_docs, start=1):
        log(
            f"  {idx}. {doc.filename:12s} | {doc.category:48s} | "
            f"chars={doc.char_count:7,d} | words={doc.word_count:6,d}"
        )

    # 3 targeted smoke-test inputs: short legal question, short passage, longer passage
    short_passage_doc = next(d for d in sample_docs if d.filename == "doc_6974.txt")
    short_passage = short_passage_doc.text[:450].strip()

    log("\n" + "-" * 80)
    log("TARGETED SMOKE TEST (ORIGINAL ENCODING BEHAVIOR: NO PREFIX, NO NORMALIZATION)")
    log("-" * 80)

    t0 = time.perf_counter()
    raw_query_vec = model.encode(SAMPLE_SHORT_QUESTION)
    query_time = time.perf_counter() - t0
    query_vec_list = raw_query_vec.tolist()

    t0 = time.perf_counter()
    short_passage_vec = embedder.embed_documents([short_passage])[0]
    short_passage_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    long_passage_vec = embedder.embed_documents([long_passage])[0]
    long_passage_time = time.perf_counter() - t0

    raw_dtype = str(raw_query_vec.dtype)
    list_elem_type = type(query_vec_list[0]).__name__

    log(f"Raw model.encode() dtype  : {raw_dtype}")
    log(f"embed_query() elem type   : list[{list_elem_type}]")
    log(
        f"1. Short legal question   : chars={len(SAMPLE_SHORT_QUESTION):5,d} | "
        f"time={query_time:.3f} s | dim={len(query_vec_list)}"
    )
    log(
        f"2. Short legal passage    : chars={len(short_passage):5,d} | "
        f"time={short_passage_time:.3f} s | dim={len(short_passage_vec)}"
    )
    log(
        f"3. Longer legal passage   : chars={len(long_passage):5,d} | "
        f"time={long_passage_time:.3f} s | dim={len(long_passage_vec)}"
    )

    if fp16_vec_f64 is not None and fp16_time is not None:
        lp_f64 = np.asarray(long_passage_vec, dtype=np.float64)
        cos_fp16_fp32 = float(
            np.dot(fp16_vec_f64, lp_f64)
            / (np.linalg.norm(fp16_vec_f64) * np.linalg.norm(lp_f64))
        )
        speedup = fp16_time / long_passage_time if long_passage_time > 0 else float("nan")
        log(
            f"   fp16 vs fp32 (same doc): cos_sim={cos_fp16_fp32:.6f} | "
            f"fp32 speedup={speedup:.2f}x ({fp16_time:.2f}s -> {long_passage_time:.2f}s)"
        )

    # Benchmark 1: Original notebook sequential embed_documents() on all 6 sample documents
    log("\n" + "-" * 80)
    log(f"CPU BENCHMARK — ORIGINAL SEQUENTIAL embed_documents() ({len(sample_docs)} SAMPLE DOCUMENTS)")
    log("-" * 80)
    per_doc_times: List[float] = []
    doc_embeddings: List[List[float]] = []

    t_seq_start = time.perf_counter()
    for doc in sample_docs:
        t_doc_start = time.perf_counter()
        vec = embedder.embed_documents([doc.text])[0]
        dt = time.perf_counter() - t_doc_start
        per_doc_times.append(dt)
        doc_embeddings.append(vec)
        log(
            f"  {doc.filename:12s} | chars={doc.char_count:7,d} | "
            f"time={dt:.3f} s | dim={len(vec)}"
        )
    seq_total_time = time.perf_counter() - t_seq_start
    seq_avg_time = seq_total_time / len(sample_docs)
    log(f"Sequential total time     : {seq_total_time:.3f} s")
    log(f"Sequential avg / document : {seq_avg_time:.3f} s")

    # Benchmark 2: Small batch sizes (1, 2, 4) using model.encode() without normalization/prefixes
    log("\n" + "-" * 80)
    log(f"CPU BENCHMARK — SMALL BATCH SIZES (1, 2, 4) ON {len(sample_docs)} SAMPLE DOCUMENTS")
    log("-" * 80)
    sample_texts = [d.text for d in sample_docs]
    batch_results: Dict[int, Tuple[float, float, np.ndarray]] = {}

    for bs in (1, 2, 4):
        t_b_start = time.perf_counter()
        embs = model.encode(
            sample_texts,
            batch_size=bs,
            show_progress_bar=False,
        )
        t_b_total = time.perf_counter() - t_b_start
        t_b_avg = t_b_total / len(sample_texts)
        batch_results[bs] = (t_b_total, t_b_avg, embs)
        log(
            f"  batch_size={bs} | total={t_b_total:.3f} s | "
            f"avg/doc={t_b_avg:.3f} s | shape={embs.shape} | dtype={embs.dtype}"
        )

    rss_after_bench = get_process_rss_mb()
    log(
        f"\n[Memory] RSS after benchmarks : {rss_after_bench:.2f} MB "
        f"(delta vs start +{rss_after_bench - rss_start:.2f} MB)"
    )

    # Validation checks across all generated embeddings
    log("\n" + "-" * 80)
    log("EMBEDDING VALIDATION CHECKS")
    log("-" * 80)

    checks: List[Dict[str, object]] = []
    all_passed = True

    for label, vec in [
        ("short_legal_question", query_vec_list),
        ("short_legal_passage", short_passage_vec),
        ("longer_legal_passage", long_passage_vec),
    ]:
        ok, info = validate_embedding(vec, embedding_dim, label)
        all_passed = all_passed and ok
        checks.append(info)

    for doc, vec in zip(sample_docs, doc_embeddings):
        ok, info = validate_embedding(vec, embedding_dim, doc.filename)
        all_passed = all_passed and ok
        checks.append(info)

    for bs, (_, _, embs) in batch_results.items():
        batch_finite = bool(np.all(np.isfinite(embs)))
        batch_shape_ok = embs.shape == (len(sample_docs), embedding_dim)
        ok = batch_finite and batch_shape_ok
        all_passed = all_passed and ok
        log(
            f"  Batch {bs} validation : shape_ok={batch_shape_ok} | "
            f"all_finite={batch_finite} | passed={ok}"
        )

    dims_set = {c["dim"] for c in checks}
    all_finite_single = all(c["finite"] for c in checks)
    query_doc_match = len(query_vec_list) == len(doc_embeddings[0]) == embedding_dim
    cpu_only_ok = (model_device == "cpu") and (not torch.cuda.is_available())
    cache_on_d_ok = cache_dir is not None and str(cache_dir).upper().startswith("D:\\")

    # Quick cosine similarity sanity check (computed externally; embeddings remain unnormalized)
    q_arr = np.asarray(query_vec_list, dtype=np.float64)
    sp_arr = np.asarray(short_passage_vec, dtype=np.float64)
    lp_arr = np.asarray(long_passage_vec, dtype=np.float64)
    cos_q_sp = float(np.dot(q_arr, sp_arr) / (np.linalg.norm(q_arr) * np.linalg.norm(sp_arr)))
    cos_q_lp = float(np.dot(q_arr, lp_arr) / (np.linalg.norm(q_arr) * np.linalg.norm(lp_arr)))

    log(f"  All embeddings same dimension ({embedding_dim}) : {dims_set == {embedding_dim}}")
    log(f"  No NaN or Inf values                : {all_finite_single}")
    log(f"  Query & document dims match         : {query_doc_match}")
    log(f"  Model operates on CPU only          : {cpu_only_ok}")
    log(f"  Model cached on D: drive            : {cache_on_d_ok}")
    log(f"  Query L2 norm (unnormalized check)  : {checks[0]['l2_norm']:.4f}")
    log(f"  Short passage L2 norm               : {checks[1]['l2_norm']:.4f}")
    log(f"  Long passage L2 norm                : {checks[2]['l2_norm']:.4f}")
    log(f"  Sanity cos_sim(question, short_doc) : {cos_q_sp:.4f}")
    log(f"  Sanity cos_sim(question, long_doc)  : {cos_q_lp:.4f}")

    overall_ok = (
        all_passed
        and (dims_set == {embedding_dim})
        and all_finite_single
        and query_doc_match
        and cpu_only_ok
        and cache_on_d_ok
    )
    log(f"\nOVERALL VALIDATION STATUS : {'PASSED' if overall_ok else 'FAILED'}")
    log("=" * 80)

    report = "\n".join(lines) + "\n"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(report, encoding="utf-8")

    if not overall_ok:
        raise RuntimeError("One or more embedding validation checks failed.")

    return report


def parse_args() -> argparse.Namespace:
    default_repo = Path(__file__).resolve().parents[2]
    default_log = default_repo / "reproduction" / "logs" / "embedding_benchmark.txt"
    parser = argparse.ArgumentParser(
        description="Smoke test and CPU benchmark for mixedbread-ai/mxbai-embed-large-v1."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_repo,
        help="Path to the AILQA repository root.",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=default_log,
        help="Output path for the benchmark log file.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load model strictly from local Hugging Face cache without network calls.",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "auto"],
        default="float32",
        help="Model weight dtype on CPU (default: float32 to match original CPU behavior).",
    )
    parser.add_argument(
        "--skip-fp16-compare",
        action="store_true",
        help="Skip the 1-document default float16 diagnostic check.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        repo_root=args.repo_root,
        log_path=args.log_path,
        local_files_only=args.local_files_only,
        dtype_mode=args.dtype,
        compare_default_fp16=not args.skip_fp16_compare,
    )
