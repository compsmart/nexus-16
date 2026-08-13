from nexus16.env import gemini_available, load_env

# Pull `.env` into the environment before anything reads GOOGLE_API_KEY, so the
# Gemini extraction and answering paths resolve on a host that keeps its
# secrets in a file rather than in real env vars.
load_env()

from nexus16.engine import Nexus16Engine
from nexus16.types import CycleMetrics, ExtractedFact, Fact, FormattedFact, RetrievalResult

__all__ = [
    "CycleMetrics",
    "ExtractedFact",
    "Fact",
    "FormattedFact",
    "Nexus16Engine",
    "RetrievalResult",
    "gemini_available",
    "load_env",
]
