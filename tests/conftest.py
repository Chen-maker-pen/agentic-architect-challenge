import os
import sys
from pathlib import Path

import pytest

# Tests never call a real LLM: force offline mode regardless of the developer's .env.
os.environ["LLM_MODE"] = "offline"
os.environ.pop("GEMINI_API_KEY", None)
# The scraper tests use a local HTTP server; never send that through a proxy.
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"

FIXTURES = Path(__file__).parent / "fixtures"
sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True)
def _reset_metrics():
    from agentic.common.observability import metrics

    metrics.reset()
    yield
