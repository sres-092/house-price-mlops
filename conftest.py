"""
Test fixtures.

`trained_model_dir` trains a small model once per session into a temp dir, so
the tests never depend on a committed artifact or on network access. `client`
points the app's model service at that artifact and starts the app (which loads
the model via its lifespan handler) using FastAPI's TestClient.
"""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session")
def trained_model_dir(tmp_path_factory):
    from src.train import train_and_save
    model_dir = str(tmp_path_factory.mktemp("model"))
    train_and_save(model_dir=model_dir, quick=True)
    return model_dir


@pytest.fixture
def client(trained_model_dir):
    import src.app as app_module
    app_module.service.model_dir = trained_model_dir   # point at the test model
    with TestClient(app_module.app) as c:              # lifespan loads it
        yield c
