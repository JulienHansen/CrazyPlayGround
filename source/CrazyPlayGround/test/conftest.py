"""Pytest options, markers and seeding for the Isaac Sim env tests.

Nothing here imports isaaclab: pytest loads this file before the test modules, and those must start
the simulator (``AppLauncher``) before any isaaclab import. Shared env helpers live in
``sim_helpers.py``, which a test module imports after its ``AppLauncher`` line.
"""

import pytest
import torch


def pytest_addoption(parser):
    parser.addoption(
        "--update-golden",
        action="store_true",
        default=False,
        help="rewrite test/golden/*.pt from the current code instead of comparing against them",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "golden: seeded rollouts compared with stored files in test/golden/")
    config.addinivalue_line("markers", "physics: tolerance-based checks of what PhysX does with the forces")


@pytest.fixture
def update_golden(request) -> bool:
    return request.config.getoption("--update-golden")


@pytest.fixture(autouse=True)
def seed():
    """Same random draws in every run, so a test never passes or fails by luck."""
    torch.manual_seed(0)
