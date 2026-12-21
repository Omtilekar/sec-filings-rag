# The app with the small sample dataset (20 companies). CPU only; no model is inside the image.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/app/.cache/huggingface DEVICE=cpu
WORKDIR /app

# torch first, from the CPU index, so nothing pulls in the multi-GB CUDA build. The document parsers are only used to build data.
COPY requirements-cpu.txt requirements.txt ./
RUN pip install -r requirements-cpu.txt \
 && grep -vE '^(docling|pdfplumber)' requirements.txt > /tmp/requirements-app.txt \
 && pip install -r /tmp/requirements-app.txt

RUN useradd --create-home app && mkdir -p "$HF_HOME" && chown -R app:app /app /home/app
COPY --chown=app:app configs ./configs
COPY --chown=app:app results ./results
COPY --chown=app:app sample ./sample
COPY --chown=app:app scripts ./scripts
COPY --chown=app:app src ./src
USER app
RUN python scripts/sample_data.py build

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
CMD ["python", "scripts/demo.py", "--sample", "--serve", "--container"]
