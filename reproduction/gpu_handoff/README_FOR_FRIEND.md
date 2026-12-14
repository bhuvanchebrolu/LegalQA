# AILQA GPU Embedding Instructions (For Friend's GPU Machine)

Thank you for running the embedding step on GPU! No ChromaDB or project repository is needed — everything is inside `ailqa_gpu_input.zip`.

## 1. Setup (Python 3.10+ with CUDA GPU)
1. Unzip `ailqa_gpu_input.zip` into a working folder (e.g., `ailqa_gpu_job/`).
2. Open a terminal inside that folder and create/activate a Python virtual environment:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Linux/macOS:
   source venv/bin/activate
   ```
3. Install CUDA-enabled PyTorch (if not already installed) and the minimal requirements:
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu121
   pip install -r requirements_gpu.txt
   ```

## 2. Optional 2-Minute Benchmark Check
Test GPU detection and throughput on 256 chunks first:
```bash
python gpu_embed_runner.py --input-zip ailqa_gpu_input.zip --benchmark 256 --batch-size 32
```

## 3. Run Full Embedding Generation
Run the full corpus (resumes automatically if interrupted, reduces batch size automatically on CUDA OOM):
```bash
python gpu_embed_runner.py --input-zip ailqa_gpu_input.zip --output-zip ailqa_gpu_output.zip --batch-size 32 --shard-size 2048
```

### Useful Options
- **Resume after interruption**: Re-run the exact same command above (resume is enabled by default).
- **Lower VRAM GPU (e.g., 6–8 GB)**: Use `--batch-size 16` (or let automatic OOM backoff halve it).
- **CPU fallback**: Add `--device cpu` (only for small tests; use `--device auto` for GPU).

## 4. What to Send Back
When the script finishes, confirm `validation_report.txt` inside `gpu_embed_workdir/` reports `Status: PASSED` (`Failed chunks: 0`), and send back:
- **`ailqa_gpu_output.zip`**

Expected output size: ~`500–600 MB` compressed (`float32` NumPy shards, no pickle).
