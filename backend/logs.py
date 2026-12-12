"""Keeps the backend's log files small: one that has grown past the limit becomes name.1.log
(replacing the older one) and a new one starts. Windows will not rename a file that is open,
so a log in use is left for the next start."""

import os

LIMIT = 5 * 1024 * 1024


def rotate(path: str, limit: int = LIMIT) -> None:
    try:
        if os.path.getsize(path) <= limit:
            return
        os.replace(path, os.path.splitext(path)[0] + ".1.log")
    except OSError:  # no log yet, or open elsewhere
        pass
