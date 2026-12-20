# Daily sync job: scrape the help center and upload the delta to Gemini File Search.
#   docker build -t kb-sync .
#   docker run --rm -e API_KEY=... -e FILE_SEARCH_STORE_NAME=... kb-sync            # the job
#   docker run --rm -e API_KEY=... -e FILE_SEARCH_STORE_NAME=... -e GEMINI_MODEL=... \
#       kb-sync ask.py "How do I add a YouTube video?"                             # ask the bot
# No secrets are baked in: the key only arrives at run time through -e.
FROM python:3.12-slim

# Print logs at once (no buffering) and do not write .pyc files into the image.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Dependencies first: this layer is reused from cache when only the code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY kb_sync/ kb_sync/
COPY main.py ask.py ./

# Run as a non-root user. The code stays owned by root (read-only for the job);
# only the Markdown output folder is writable.
RUN useradd --create-home --uid 10001 app \
    && mkdir articles \
    && chown app:app articles
USER app

ENTRYPOINT ["python"]
CMD ["main.py"]
