"""In-process short-circuit backoff state for transient Redis and Postgres outages."""

import time
from collections.abc import Callable


class TimedBackoff:
    """Tracks temporary dependency unavailability so requests fail fast during outages."""

    def __init__(
        self,
        backoff_seconds: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.backoff_seconds = max(0.0, backoff_seconds)
        self._clock = clock
        self._skip_until: float | None = None

    def should_skip(self) -> bool:
        """Return True while within the active post-failure backoff window."""
        if self.backoff_seconds <= 0.0 or self._skip_until is None:
            return False
        return self._clock() < self._skip_until

    def remaining_seconds(self) -> float:
        """Return remaining seconds in the active backoff window, or `0.0`."""
        if self.backoff_seconds <= 0.0 or self._skip_until is None:
            return 0.0
        return max(0.0, self._skip_until - self._clock())

    def record_failure(self) -> None:
        """Open the backoff window after an error or timeout."""
        if self.backoff_seconds > 0.0:
            self._skip_until = self._clock() + self.backoff_seconds

    def record_success(self) -> None:
        """Clear any active backoff window after a successful call."""
        self._skip_until = None


class RedisBackoff(TimedBackoff):
    """Short-circuit backoff window for transient Redis outages."""


class DatabaseBackoff(TimedBackoff):
    """Short-circuit backoff window for transient Postgres outages."""
