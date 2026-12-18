import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from insightpilot.agent.tools import Toolbox, Workspace  # noqa: E402
from insightpilot.sim.world import build_world  # noqa: E402


@pytest.fixture(scope="session")
def world():
    return build_world(3)


@pytest.fixture(scope="session")
def ws(world):
    return Workspace(world)


@pytest.fixture()
def tb(ws):
    return Toolbox(ws)
