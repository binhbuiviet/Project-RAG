"""Daily job entry point: sync the help center into Gemini File Search once, then exit.

    python main.py          (in Docker: docker run -e API_KEY=... <image>)

Exit code 0 when every upload and deletion worked, 1 otherwise. The last line on stdout is
always a one-line JSON summary; logs go to stderr.
"""

import json
import logging
import sys
from dataclasses import asdict

import requests
from google.genai import errors

from kb_sync.config import ConfigError, load_config
from kb_sync.file_search import StoreNotFoundError
from kb_sync.sync import sync
from kb_sync.zendesk import ZendeskError

logger = logging.getLogger("main")

# Failures we expect and can explain in one line. Anything else is a bug: keep its traceback.
KNOWN_ERRORS = (ConfigError, StoreNotFoundError, ZendeskError, requests.RequestException, errors.APIError)


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx2").setLevel(logging.WARNING)  # the SDK logs every HTTP request at INFO


def main() -> int:
    setup_logging()  # before load_config, so a config error is logged too
    try:
        cfg = load_config()
        logging.getLogger().setLevel(cfg.log_level)
        if not cfg.file_search_store_name:
            # Never create a store here: each daily run would start a new, empty one.
            raise ConfigError(
                "FILE_SEARCH_STORE_NAME is not set. Create the store once with "
                "`python -m kb_sync.file_search` and save the name it logs."
            )
        summary = sync(cfg)
    except KNOWN_ERRORS as exc:
        message = f"{type(exc).__name__}: {exc}"
        logger.error(message)
        print(json.dumps({"status": "error", "error": message}))
        return 1

    ok = summary.failed == 0
    print(json.dumps({"status": "ok" if ok else "failed", **asdict(summary)}))
    return 0 if ok else 1  # 1 turns the GitHub Actions run red, so a failure gets noticed


if __name__ == "__main__":
    sys.exit(main())
