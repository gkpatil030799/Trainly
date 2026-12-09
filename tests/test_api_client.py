"""The UI boundary translates HTTP failures without starting or retrying work."""

from unittest.mock import MagicMock

import httpx
import pytest

from trainly import api_client


def test_backend_url_is_configurable(monkeypatch):
    seen = []

    def handle(request):
        seen.append(str(request.url))
        return httpx.Response(200, json=[])

    client = httpx.Client(base_url="http://test-api:8504", transport=httpx.MockTransport(handle))
    monkeypatch.setenv("TRAINLY_API_URL", "http://test-api:8504")
    factory = MagicMock(return_value=client)
    monkeypatch.setattr(api_client.httpx, "Client", factory)
    assert api_client.list_knowledge_bases() == []
    assert factory.call_args.kwargs["base_url"] == "http://test-api:8504"
    assert seen == ["http://test-api:8504/knowledge-bases"]


def test_unavailable_backend_is_reported_once_without_retry(monkeypatch):
    send = MagicMock(side_effect=httpx.ConnectError("private connection details"))
    monkeypatch.setattr(api_client, "_send", send)
    with pytest.raises(ValueError, match="Trainly API is unavailable"):
        api_client.list_training_drafts()
    send.assert_called_once_with("GET", "/drafts")


@pytest.mark.parametrize(
    "response, message",
    [
        (httpx.Response(503, json={"detail": "Storage is unavailable"}), "Storage is unavailable"),
        (httpx.Response(500, text="Internal Server Error"), "Backend request failed"),
        (httpx.Response(422, json={"detail": [{"msg": "Invalid duration"}]}), "Invalid duration"),
    ],
)
def test_http_errors_have_clear_user_messages(monkeypatch, response, message):
    monkeypatch.setattr(api_client, "_send", MagicMock(return_value=response))
    with pytest.raises(ValueError, match=message):
        api_client.list_training_drafts()
