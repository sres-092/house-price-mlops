# Slim Python base keeps the image small.
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first so this layer is cached unless requirements change.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code.
COPY src/ ./src/

# Train the model at build time so the image is self-contained and runs out of
# the box. In a real pipeline you'd instead pull a versioned artifact from a
# model registry / object store and COPY it in — training and serving stay
# separate, and the image build doesn't depend on the data source.
RUN python -m src.train

# Drop root for the running container (security best practice).
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# A simple container healthcheck hitting the readiness endpoint.
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
