from pathlib import Path

import pytest

from wkd_data.config import load_yaml
from wkd_data.fixtures import build_fixture_release
from wkd_data.reader import DataRelease

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="session")
def mirror(tmp_path_factory):
    root = tmp_path_factory.mktemp("fx") / "processed"
    build_fixture_release(root)
    return root


@pytest.fixture(scope="session")
def release(mirror):
    return DataRelease.from_config({"data": {"repo_id": None, "revision": "local", "local_dir": str(mirror),
                                             "release_path": "releases/data-v4"}})


@pytest.fixture(scope="session")
def artifacts(release, tmp_path_factory):
    from wkd_distill.fixtures import make_fixture_artifacts

    out = tmp_path_factory.mktemp("arts")
    make_fixture_artifacts(release, out, ["student_train"], seed=0)
    return out


@pytest.fixture
def smoke_cfg(mirror, artifacts, tmp_path):
    cfg = load_yaml(CONFIGS / "smoke-v4.yaml")
    cfg["data"]["local_dir"] = str(mirror)
    cfg["models"]["teachers_local_dir"] = str(artifacts / "teachers")
    cfg["models"]["weather_local_dir"] = str(artifacts / "weather")
    cfg["output"]["path"] = str(tmp_path / "run")
    return cfg
