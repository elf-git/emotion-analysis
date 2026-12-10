"""
test_emotion_search.py - Search-by-emotion ("sad videos") tests.
The YouTube search and the text model are replaced with fakes, so these run offline and fast.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.services import emotion_search
from backend.services.emotion_search import (
    EMOTION_NAMES,
    SearchUnavailable,
    parse_query,
    search_by_emotion,
)
from backend.main import search_videos_by_emotion


def one_hot(emotion, strength=0.9):
    probs = np.full(len(EMOTION_NAMES), (1 - strength) / (len(EMOTION_NAMES) - 1))
    probs[EMOTION_NAMES.index(emotion)] = strength
    return probs


class KeywordModel:
    """Stands in for the text model: picks the emotion from words in the text."""

    WORDS = {"tears": "sadness", "goodbye": "sadness", "laugh": "joy", "prank": "joy", "ghost": "fear"}

    @classmethod
    def predict(cls, text):
        for word, emotion in cls.WORDS.items():
            if word in text.lower():
                return one_hot(emotion)
        return one_hot("neutral", 0.6)


def candidate(video_id, title, duration=300, description="", url=None, live=False):
    return {
        "id": video_id, "title": title, "channel": "Channel", "duration": duration,
        "description": description, "url": url or f"https://www.youtube.com/watch?v={video_id}",
        "views": 1000, "live": live,
    }


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    monkeypatch.setattr(emotion_search, "TextEmotionModel", KeywordModel)
    emotion_search._cache.clear()


@pytest.mark.parametrize("query,emotion", [
    ("sad videos", "sadness"),
    ("heartbreaking movie scenes", "sadness"),
    ("crying", "sadness"),
    ("funny cat videos", "joy"),
    ("feel good songs", "joy"),
    ("comedy", "joy"),
    ("RAGE compilation", "anger"),
    ("scary stories", "fear"),
    ("creepy", "fear"),
    ("best plot twist scenes", "surprise"),
    ("shocking moments", "surprise"),
    ("gross food", "disgust"),
    ("relaxing music", "neutral"),
    ("calm rain", "neutral"),
])
def test_synonyms_map_to_emotions(query, emotion):
    parsed = parse_query(query)
    assert parsed["emotion"] == emotion
    assert parsed["parsed_by"] == "keyword"


def test_topic_keeps_the_subject_and_drops_filler():
    assert parse_query("funny cat videos")["topic"] == "cat"
    assert parse_query("sad videos")["topic"] == ""
    assert parse_query("show me scary movie clips")["topic"] == "movie"
    # "feel good" is matched as one phrase, not left behind as "good"
    assert parse_query("feel good dog videos")["topic"] == "dog"


def test_text_model_decides_when_no_emotion_word(monkeypatch):
    calls = []

    class Model:
        @staticmethod
        def predict(text):
            calls.append(text)
            return one_hot("sadness")

    monkeypatch.setattr(emotion_search, "TextEmotionModel", Model)
    parsed = parse_query("saying goodbye to my dog")
    assert parsed == {"emotion": "sadness", "topic": "saying goodbye to my dog", "parsed_by": "model"}
    assert calls == ["saying goodbye to my dog"]


def test_results_rank_by_target_emotion_and_skip_shorts_and_long(monkeypatch):
    fakes = [
        candidate("aaaaaaaaaaa", "Prank gone right"),
        candidate("bbbbbbbbbbb", "Tears at the final goodbye"),
        candidate("ccccccccccc", "A goodbye letter", description="tears"),
        candidate("ddddddddddd", "Tears short", duration=30),
        candidate("eeeeeeeeeee", "Tears full movie", duration=7200),
        candidate("fffffffffff", "Tears", url="https://www.youtube.com/shorts/fffffffffff"),
        candidate("ggggggggggg", "Tears live", live=True),
        candidate("hhhhhhhhhhh", "Weather report"),
    ]
    seen = {}

    def fake_fetch(query, count):
        seen.update(query=query, count=count)
        return fakes

    monkeypatch.setattr(emotion_search, "fetch_candidates", fake_fetch)
    data = search_by_emotion("sad videos", limit=4)

    assert seen == {"query": "sad videos", "count": 12}
    assert data["emotion"] == "sadness" and data["source"] == "youtube"
    ids = [r["id"] for r in data["results"]]
    assert ids[:2] == ["bbbbbbbbbbb", "ccccccccccc"]
    assert not {"ddddddddddd", "eeeeeeeeeee", "fffffffffff", "ggggggggggg"} & set(ids)
    first = data["results"][0]
    assert first["thumbnail"] == "https://i.ytimg.com/vi/bbbbbbbbbbb/hqdefault.jpg"
    assert first["url"] == "https://www.youtube.com/watch?v=bbbbbbbbbbb"
    assert first["duration_text"] == "5:00"
    assert first["emotion"] == "sadness" and first["confidence"] == pytest.approx(0.9)
    assert len(first["top_emotions"]) == 3 and first["top_emotions"][0]["emotion"] == "sadness"
    scores = [r["confidence"] for r in data["results"]]
    assert scores == sorted(scores, reverse=True)


def test_weak_matches_dropped_when_enough_strong_ones(monkeypatch):
    fakes = [candidate(f"sad{i:08d}", f"Tears {i}") for i in range(5)]
    fakes += [candidate(f"neu{i:08d}", f"News {i}") for i in range(5)]
    monkeypatch.setattr(emotion_search, "fetch_candidates", lambda q, n: fakes)
    data = search_by_emotion("sad videos", limit=12)
    assert len(data["results"]) == 5
    assert all(r["id"].startswith("sad") for r in data["results"])


def test_search_failure_falls_back_to_playable_curated_scenes(monkeypatch):
    def broken(query, count):
        raise SearchUnavailable("network is down")

    monkeypatch.setattr(emotion_search, "fetch_candidates", broken)
    data = search_by_emotion("funny videos")
    assert data["source"] == "curated"
    assert "curated" in data["message"] and "network is down" not in data["message"]
    assert data["results"], "the fallback should still show something"
    assert {r["id"] for r in data["results"]} <= emotion_search.VERIFIED_SCENE_IDS
    assert data["results"][0]["emotion"] == "joy"


def test_fetch_wraps_ytdlp_errors_and_caches(monkeypatch):
    calls = []

    def fake_ytdlp(query, count):
        calls.append(query)
        return [candidate("aaaaaaaaaaa", "Tears")]

    monkeypatch.delenv("SERP_API_KEY", raising=False)
    monkeypatch.setattr(emotion_search, "_ytdlp_candidates", fake_ytdlp)
    emotion_search.fetch_candidates("Sad Videos", 36)
    emotion_search.fetch_candidates("sad videos ", 36)
    assert calls == ["Sad Videos"]

    def failing(query, count):
        raise RuntimeError("ERROR: unable to download\nmore detail")

    monkeypatch.setattr(emotion_search, "_ytdlp_candidates", failing)
    with pytest.raises(SearchUnavailable, match="unable to download"):
        emotion_search.fetch_candidates("scary videos", 36)


def test_endpoint(monkeypatch):
    monkeypatch.setattr(emotion_search, "fetch_candidates", lambda q, n: [candidate("bbbbbbbbbbb", "Tears")])
    data = search_videos_by_emotion(q="  sad videos ", limit=500)
    assert data["query"] == "sad videos"
    assert [r["id"] for r in data["results"]] == ["bbbbbbbbbbb"]
    with pytest.raises(HTTPException) as err:
        search_videos_by_emotion(q="   ")
    assert err.value.status_code == 400


def test_placeholder_serp_key_uses_ytdlp_and_errors_hide_urls(monkeypatch):
    monkeypatch.setenv("SERP_API_KEY", "your_serpapi_key_here")
    assert emotion_search._serp_api_key() is None

    monkeypatch.setenv("SERP_API_KEY", "abc123")

    def serp_fails(query, key):
        raise RuntimeError("Client error '401' for url 'https://serpapi.com/search.json?api_key=abc123'")

    monkeypatch.setattr(emotion_search, "_serp_candidates", serp_fails)
    monkeypatch.setattr(emotion_search, "_ytdlp_candidates", lambda q, n: [candidate("aaaaaaaaaaa", "Tears")])
    assert emotion_search.fetch_candidates("sad", 3)[0]["id"] == "aaaaaaaaaaa"

    with pytest.raises(SearchUnavailable) as err:
        emotion_search._run_with_timeout(lambda: serp_fails("q", "abc123"))
    assert "abc123" not in str(err.value) and "401" in str(err.value)
