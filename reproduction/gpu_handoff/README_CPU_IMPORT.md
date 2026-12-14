# AILQA CPU-Side Embedding Import Instructions

After receiving `ailqa_gpu_output.zip` from the GPU machine, place it at:
`D:\legalQA\AILQA\reproduction\gpu_handoff\received_packages\ailqa_gpu_output.zip`

All commands below run in your existing CPU-only virtual environment (`reproduction\venv`) with **zero CUDA dependencies**. Pilot collections in `reproduction\vector_db\pilot\` are never touched.

## 1. Validate Package Only (Dry Run — Does Not Modify ChromaDB)
```cmd
cd /d D:\legalQA\AILQA && reproduction\venv\Scripts\python.exe reproduction\gpu_handoff\import_gpu_embeddings.py --input-zip reproduction\gpu_handoff\friend_package\ailqa_gpu_input.zip --output-zip reproduction\gpu_handoff\received_packages\ailqa_gpu_output.zip --validate-only
```

## 2. Import Verified Embeddings into Full-Corpus ChromaDB
```cmd
cd /d D:\legalQA\AILQA && reproduction\venv\Scripts\python.exe reproduction\gpu_handoff\import_gpu_embeddings.py --input-zip reproduction\gpu_handoff\friend_package\ailqa_gpu_input.zip --output-zip reproduction\gpu_handoff\received_packages\ailqa_gpu_output.zip
```

- Target persistent collection: `D:\legalQA\AILQA\reproduction\vector_db\full_corpus\ailqa_full_corpus_exp_d\`
- Safe resumption: If interrupted mid-import, re-run the exact same command; already-inserted chunk IDs are skipped automatically.
- Persistence check: The importer closes and reopens ChromaDB with a fresh `PersistentClient` and verifies exact chunk count and 1,024-dim vectors before reporting success.
