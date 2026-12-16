import time
from typing import Callable, TypeVar

T = TypeVar("T")


def gemini_retry(fn: Callable[[], T], max_retries: int = 3, initial_delay: float = 2.0) -> T:
    """Call fn(), retrying on any exception with exponential backoff."""
    delay = initial_delay
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == max_retries:
                raise
            print(
                f"[Gemini] Attempt {attempt + 1}/{max_retries + 1} failed: {e}. "
                f"Retrying in {delay:.0f}s...",
                flush=True,
            )
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
