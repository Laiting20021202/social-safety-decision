"""Regression for the pinned Isaac profile loop, without importing Kit."""

from types import SimpleNamespace

import pytest
from sim3d.isaac import interruptible_carry

LOOP = b"""def study(self, name, duration, HZ):
                for k in range(1, round(HZ * duration) + 1):
                    self.checked(k)
                    if self.failed:
                        break
"""


@pytest.mark.parametrize(
    "stage,pending,failure,expected",
    [("carry", 2, 0, 2), ("carry", 2, 1, 1), ("carry", 0, 0, 10), ("open", 2, 0, 10)],
)
def test_yield_only_on_replacement(stage, pending, failure, expected):
    scope = {}
    exec(interruptible_carry(LOOP), scope)  # noqa: S102 - fixed test fixture above
    calls = []
    trial = SimpleNamespace(failed=False)

    def checked(k):
        calls.append(k)
        trial.failed = k == failure

    trial.checked = checked
    trial.carry_replaced = lambda: bool(pending and len(calls) == pending)
    scope["study"](trial, stage, 1, 10)
    assert calls == list(range(1, expected + 1))


def test_reject_changed_or_duplicate_loop():
    for blob in (b"", LOOP + LOOP):
        with pytest.raises(ValueError):
            interruptible_carry(blob)
