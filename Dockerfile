FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies before copying source so this layer is cached.
COPY pyproject.toml .
# Stub package so `pip install -e` can resolve the package path at build time.
RUN mkdir -p src/fdp && touch src/fdp/__init__.py
RUN pip install --no-cache-dir -e ".[dev]"

# Forensic image-processing libs (opencv-python-headless bundles its own binaries,
# so no extra apt packages are needed). Separate layer so these don't bust the
# heavier [dev] resolution cache above.
RUN pip install --no-cache-dir \
    "numpy>=1.24" \
    "opencv-python-headless>=4.9.0" \
    "Pillow>=10.0.0"

# Overwrite stub with real source.
COPY src/ src/
COPY tests/ tests/

EXPOSE 8000
CMD ["uvicorn", "fdp.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
