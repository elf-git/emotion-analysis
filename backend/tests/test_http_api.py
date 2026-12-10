"""
test_http_api.py - The API exercised over HTTP, the way the frontend calls it.

The other test files call the endpoint functions directly, which skips request
validation and JSON encoding. These go through FastAPI's test client instead.
Real models run; nothing is downloaded from YouTube.
"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app
from backend.services import youtube_downloader
from backend.services.youtube_downloader import YouTubeClipDownloader


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert len(res.json()["supported_emotions"]) == 7


def test_text_prediction_over_http(client):
    res = client.post("/api/predict/multimodal", data={"text": "How dare you lie to me, I am furious!"})
    assert res.status_code == 200
    assert res.json()["predicted_emotion"] == "anger"


def test_no_input_is_rejected(client):
    assert client.post("/api/predict/multimodal").status_code == 400


def test_wrong_file_type_is_rejected(client):
    res = client.post("/api/predict/multimodal", files={"audio": ("notes.txt", b"hello", "text/plain")})
    assert res.status_code == 400
    assert "Unsupported audio format" in res.json()["detail"]


def test_multilingual_text_returns_json(client):
    # Used to fail on every request: a numpy array in the response could not be encoded
    res = client.post("/api/multilingual/predict/text", json={"text": "I am so happy today"})
    assert res.status_code == 200
    probs = res.json()["primary_probabilities"]
    assert len(probs) == 7 and abs(sum(probs) - 1) < 0.01


@pytest.mark.parametrize("video_id", ["..%5C..%5C.env", "....%5C..%5Cbackend%5Cmain", "abc", "L7r_roRQMl8x"])
def test_video_stream_only_serves_cached_ids(client, video_id):
    res = client.get(f"/api/scenes/video-stream/{video_id}")
    assert res.status_code == 404


def test_cached_path_rejects_anything_but_an_id(tmp_path, monkeypatch):
    monkeypatch.setattr(youtube_downloader, "CACHE_DIR", tmp_path)
    (tmp_path / "abcdefghijk.mp4").write_bytes(b"x" * 20000)
    assert YouTubeClipDownloader.get_cached_video_path("abcdefghijk")
    assert YouTubeClipDownloader.get_cached_video_path("../abcdefghijk") is None
    assert YouTubeClipDownloader.get_cached_video_path("..\\..\\x") is None


def test_youtube_request_bounds(client):
    res = client.post(
        "/api/scenes/analyze-youtube",
        json={"video_url": "L7r_roRQMl8", "max_segments": 100000, "frame_sampling_interval_sec": 0},
    )
    assert res.status_code == 422


def test_youtube_rejects_non_youtube_input(client):
    res = client.post("/api/scenes/analyze-youtube", json={"video_url": "http://127.0.0.1:8000/api/health"})
    assert res.status_code == 400


def test_cors_allows_only_the_frontend(client):
    local = client.get("/api/health", headers={"Origin": "http://localhost:3000"})
    assert local.headers.get("access-control-allow-origin") == "http://localhost:3000"
    other = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in other.headers
    assert other.headers.get("access-control-allow-credentials") is None


def test_unexpected_errors_do_not_leak_details(monkeypatch):
    from backend import main

    def broken():
        raise RuntimeError("secret path C:\\Users\\someone\\key.txt")

    monkeypatch.setattr(main.SerpMovieSceneService, "get_featured_scenes", broken)
    res = TestClient(app, raise_server_exceptions=False).get("/api/scenes/featured")
    assert res.status_code == 500
    assert "secret" not in res.text and "key.txt" not in res.text


def test_downloader_options(monkeypatch, tmp_path):
    """The clip must have picture, be capped in length, and keep certificate checks."""
    seen = {}

    class FakeYDL:
        def __init__(self, opts):
            seen.update(opts)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download):
            Path(seen["outtmpl"]).write_bytes(b"x" * 20000)
            return {"title": "t", "duration": 30}

    monkeypatch.setattr(youtube_downloader, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(youtube_downloader.yt_dlp, "YoutubeDL", FakeYDL)
    YouTubeClipDownloader.download_clip("abcdefghijk", max_duration_sec=120)
    assert not seen["format"].startswith("ba")
    assert "nocheckcertificate" not in seen
    assert "download_ranges" in seen


def test_emotion_search_validation(client):
    assert client.get("/api/search/emotion?q=").status_code == 400
    assert client.get("/api/search/emotion?q=" + "a" * 300).status_code == 400
