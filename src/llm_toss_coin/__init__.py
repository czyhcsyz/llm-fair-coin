"""llm-toss-coin: does a language model toss the coin you ask for, and if not, is the gap in its probabilities or in
its sampling?"""
__version__ = "0.1.0"

from .check import Report, answer, check, position  # noqa: E402
from .prompts import PRESET  # noqa: E402
from .records import read  # noqa: E402
from .run import run  # noqa: E402

__all__ = ["run", "check", "Report", "read", "answer", "position", "PRESET", "__version__"]
