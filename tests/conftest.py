"""Shared pytest setup.

The real head meshes are private (git ignores data/*, as CLAUDE.md requires), so on a fresh clone
about 40 tests cannot load their mesh. They are reported as SKIPPED with the reason instead of
failing with an error that looks like a bug in the code.
"""

import pytest

from src.core.mesh_io import MeshNotFound


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if call.excinfo is not None and call.excinfo.errisinstance(MeshNotFound):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0,
                           f"Skipped: needs a private mesh that is not in git ({call.excinfo.value})")
