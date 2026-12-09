"""Optional HTTP test boundary; providers remain independently mockable."""

import pytest
from fastapi.testclient import TestClient

from trainly import api, api_client


@pytest.fixture
def http_backend(monkeypatch):
    with TestClient(api.create_app()) as client:
        monkeypatch.setattr(api_client, "_send", client.request)
        yield client
