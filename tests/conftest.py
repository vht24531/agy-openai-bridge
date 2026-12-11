import json
import os
import sys

import pytest

from agy_bridge.config import Config
from agy_bridge.engine import Engine
from agy_bridge.server import make_app

HERE = os.path.dirname(__file__)


@pytest.fixture
def agy_log(tmp_path):
    path = tmp_path / "agy.log"
    os.environ["FAKE_AGY_LOG"] = str(path)
    yield path
    os.environ.pop("FAKE_AGY_LOG", None)


def make_cfg(tmp_path, **kw):
    cfg = Config()
    cfg.agy_cmd = [sys.executable, os.path.join(HERE, "fake_agy.py")]
    cfg.agy_path = "fake"
    cfg.data_dir = str(tmp_path / "state")
    cfg.default_model = "fake-model-low"
    cfg.api_key = None
    cfg.sandbox = False
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


@pytest.fixture
async def client(aiohttp_client, tmp_path, agy_log):
    app = make_app(Engine(make_cfg(tmp_path)))
    return await aiohttp_client(app)


def read_log(path):
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def prompts(path):
    return [m for m in read_log(path) if m.get("method") == "session/prompt"]


def calls(path, method):
    return [m for m in read_log(path) if m.get("method") == method]
