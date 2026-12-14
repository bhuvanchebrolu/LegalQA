# Architecture and Compatibility Report — GPU-to-CPU Embedding Handoff

## 1. Pipeline Architecture
1. **CPU Packaging (`prepare_gpu_package.py`)**:
   - Reads all `7,221` TXT files from `Dataset_For_Context/` (preserving all exact duplicate source documents).
   - Applies Experimental D (`RecursiveCharacterTextSplitter`, `chunk_size=1500`, `chunk_overlap=150`, separators `["\n\n", "\n", ". ", " ", ""]`).
   - Writes lossless UTF-8 `chunks.jsonl` with deterministic unique `chunk_id` (`{document_id}__chunk_{idx:05d}`), exact `text`, and full source metadata (`document_id`, `source_filename`, `document_type`, `chunk_index`, `chunk_start`, `chunk_end`, `chunking_configuration`, `source_sha256`, `is_duplicate_source`, `duplicate_of`).
   - Pins exact model revision (`b33106f585b9ce46904ad7443a3b52b7a63e231c`) from local Hugging Face cache and records SHA-256 checksums in `input_manifest.json`.
2. **GPU Embedding (`gpu_embed_runner.py`)**:
   - Standalone (zero ChromaDB/pandas dependencies; portable across Windows and Linux).
   - Verifies `chunks.jsonl` SHA-256, loads `mixedbread-ai/mxbai-embed-large-v1` at the pinned revision in `torch.float32`, disables normalization and prefixes (`normalize_embeddings=False`), and writes atomic `.npy` + `.csv` shards (`allow_pickle=False`).
   - Supports automatic CUDA OOM batch-size halving, resumable shard checkpoints, benchmark mode, and CPU fallback.
3. **CPU Validation & Streaming Import (`validate_embedding_package.py`, `import_gpu_embeddings.py`)**:
   - Enforces all 10 integrity invariants (checksums, model & revision match, `1024`-dim `float32`, no NaN/Inf, exact 1-to-1 `chunk_id` set equality, 0 failed chunks).
   - Streams shard-by-shard into `reproduction/vector_db/full_corpus/ailqa_full_corpus_exp_d/` with cosine distance (`hnsw:space=cosine`), keyed strictly by `chunk_id` (never positional assumptions), and verifies persistence via client close/reopen.

## 2. Numerical & Cross-Hardware Compatibility Notes
- **Weight dtype parity**: `gpu_embed_runner.py` explicitly loads weights with `model_kwargs={"dtype": torch.float32}` and casts outputs to `np.float32`, matching the local CPU `float32` query encoder.
- **Expected GPU vs. CPU numerical tolerance**: Minor floating-point rounding differences (`~1e-6` to `1e-4` L2 / `< 1e-5` cosine similarity) between CUDA cuBLAS/TF32 and CPU oneDNN `float32` kernels are normal and do not alter cosine ranking for `mxbai-embed-large-v1`.
- **ChromaDB compatibility**: Because the GPU machine outputs raw NumPy `.npy` shards (`allow_pickle=False`) rather than SQLite/HNSW binaries, there is zero risk of SQLite, ChromaDB, or HNSW binary incompatibility between the friend's OS/Python version and the local Windows CPU environment.
