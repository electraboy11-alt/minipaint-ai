"""Shared for the tests: a free limit the brain waits out (brain._paused, kept in memory)
must not carry over from one test to the next."""

import pytest

import brain


@pytest.fixture(autouse=True)
def no_brain_pause():
    brain._paused.clear()
    yield
    brain._paused.clear()
