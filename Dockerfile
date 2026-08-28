FROM python:3.11-slim

WORKDIR /app

# System deps: none required for fpdf2/uharfbuzz on standard linux/amd64 --
# they ship prebuilt wheels. If you ever deploy to an unusual architecture
# and pip tries to build uharfbuzz from source, uncomment the next two lines:
# RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
#     && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# core.py, app.py, api.py, your fonts/ folder, and your reference_docs/ folder
COPY . .

# Hugging Face Spaces (Docker SDK) expects the app to listen on 7860.
EXPOSE 7860

# Serves the REST API AND the existing Gradio demo (mounted at /ui) from one process.
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]
