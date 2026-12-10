"""
emotion_search.py - Search YouTube by emotion ("sad videos", "funny cat clips").

1. The query is parsed into a target emotion (from a synonym list, or the text model when
   no emotion word is present) and the remaining topic.
2. Candidate videos come from yt-dlp's YouTube search (no API key needed), or from SerpApi
   when SERP_API_KEY is set.
3. Each candidate's title and description are scored with the text emotion model, and the
   candidates are ranked by the probability of the target emotion.
4. If the live search fails, curated scenes with the same emotion are returned instead.
"""
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Dict, List, Optional

import numpy as np

from backend.services.inference_service import EMOTION_COLORS, EMOTION_NAMES
from backend.services.serp_scene_service import MOCK_SCENE_CATALOGUE
from ml.pretrained_models import TextEmotionModel

logger = logging.getLogger(__name__)

DEFAULT_LIMIT = 12
MAX_LIMIT = 24
CANDIDATE_FACTOR = 3
SEARCH_TIMEOUT_SECONDS = 20
CACHE_TTL_SECONDS = 600
MIN_DURATION_SECONDS = 60          # shorter than this is a Short
MAX_DURATION_SECONDS = 20 * 60
STRONG_MATCH = 0.25                # target-emotion probability that counts as a real match
MIN_STRONG_RESULTS = 4             # weak matches are dropped only when this many strong ones remain
DESCRIPTION_CHARS = 300

# Phrases are matched as whole words, longest first, so "feel good" wins over "good"
EMOTION_SYNONYMS: Dict[str, str] = {
    # sadness
    "sad": "sadness", "sadness": "sadness", "heartbreaking": "sadness", "heartbroken": "sadness",
    "crying": "sadness", "cry": "sadness", "emotional": "sadness", "tearjerker": "sadness",
    "depressing": "sadness", "tragic": "sadness",
    # joy
    "happy": "joy", "funny": "joy", "joy": "joy", "joyful": "joy", "feel good": "joy",
    "feel-good": "joy", "feelgood": "joy", "comedy": "joy", "hilarious": "joy", "wholesome": "joy",
    # anger
    "angry": "anger", "anger": "anger", "rage": "anger", "furious": "anger",
    # fear
    "scary": "fear", "horror": "fear", "fear": "fear", "creepy": "fear", "terrifying": "fear",
    "spooky": "fear",
    # surprise
    "surprise": "surprise", "surprising": "surprise", "shocking": "surprise",
    "plot twist": "surprise", "plot twists": "surprise", "unexpected": "surprise",
    # disgust
    "disgust": "disgust", "disgusting": "disgust", "gross": "disgust",
    # neutral
    "calm": "neutral", "relaxing": "neutral", "neutral": "neutral", "chill": "neutral",
    "peaceful": "neutral",
}

# Words that say "what kind of thing" rather than "about what"; left out of the topic
FILLER_WORDS = {
    "video", "videos", "clip", "clips", "show", "me", "some", "find", "watch", "the", "a", "an",
    "of", "with", "and", "for", "most", "very", "really", "best", "top",
}

# Curated scenes whose YouTube IDs were checked to still play (others in the catalogue are gone)
VERIFIED_SCENE_IDS = {"qM-gZintWDc", "GokKUqLcvD8"}

_SYNONYM_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(p) for p in sorted(EMOTION_SYNONYMS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

_cache: Dict[str, Dict[str, Any]] = {}
_cache_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="emotion-search")


class SearchUnavailable(RuntimeError):
    """Live YouTube search failed or timed out."""


def parse_query(query: str) -> Dict[str, Any]:
    """Splits a query into a target emotion and a topic.

    Returns {"emotion", "topic", "parsed_by"} where parsed_by is "keyword" when a synonym
    was found and "model" when the text emotion model chose the emotion.
    """
    text = (query or "").strip()
    match = _SYNONYM_PATTERN.search(text)
    if match:
        emotion = EMOTION_SYNONYMS[match.group(1).lower()]
        remainder = _SYNONYM_PATTERN.sub(" ", text)
        parsed_by = "keyword"
    else:
        probs = TextEmotionModel.predict(text)
        emotion = EMOTION_NAMES[int(np.argmax(probs))]
        remainder = text
        parsed_by = "model"
    words = [w for w in re.findall(r"[\w'-]+", remainder) if w.lower() not in FILLER_WORDS]
    return {"emotion": emotion, "topic": " ".join(words), "parsed_by": parsed_by}


def format_duration(seconds: Optional[float]) -> str:
    if not seconds:
        return ""
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def _parse_length(text: Optional[str]) -> Optional[int]:
    """'4:12' or '1:02:03' -> seconds."""
    if not text:
        return None
    try:
        total = 0
        for part in str(text).split(":"):
            total = total * 60 + int(part)
        return total
    except ValueError:
        return None


def _ytdlp_candidates(query: str, count: int) -> List[Dict[str, Any]]:
    import yt_dlp

    options = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
        "socket_timeout": 10,
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(f"ytsearch{count}:{query}", download=False)
    candidates = []
    for entry in (info or {}).get("entries") or []:
        if not entry or not entry.get("id"):
            continue
        candidates.append({
            "id": entry["id"],
            "title": entry.get("title") or "",
            "channel": entry.get("channel") or entry.get("uploader") or "",
            "duration": entry.get("duration"),
            "description": entry.get("description") or "",
            "url": entry.get("url") or "",
            "views": entry.get("view_count"),
            "live": entry.get("live_status") in ("is_live", "is_upcoming"),
        })
    return candidates


def _serp_candidates(query: str, api_key: str) -> List[Dict[str, Any]]:
    import httpx

    response = httpx.get(
        "https://serpapi.com/search.json",
        params={"engine": "youtube", "search_query": query, "api_key": api_key},
        timeout=SEARCH_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    candidates = []
    for item in response.json().get("video_results") or []:
        link = item.get("link") or ""
        video_id = re.search(r"(?:v=|shorts/)([\w-]{11})", link)
        if not video_id:
            continue
        candidates.append({
            "id": video_id.group(1),
            "title": item.get("title") or "",
            "channel": (item.get("channel") or {}).get("name", ""),
            "duration": _parse_length(item.get("length")),
            "description": item.get("description") or "",
            "url": link,
            "views": item.get("views"),
            "live": bool(item.get("live")),
        })
    return candidates


def _serp_api_key() -> Optional[str]:
    """SERP_API_KEY from the environment, ignoring the .env.example placeholder."""
    key = os.getenv("SERP_API_KEY", "").strip()
    if not key or "your" in key.lower() or "here" in key.lower():
        return None
    return key


def _run_with_timeout(task) -> List[Dict[str, Any]]:
    try:
        return _executor.submit(task).result(timeout=SEARCH_TIMEOUT_SECONDS)
    except FutureTimeout as exc:
        raise SearchUnavailable(f"YouTube search took longer than {SEARCH_TIMEOUT_SECONDS} seconds") from exc
    except Exception as exc:  # network errors, yt-dlp extractor errors, SerpApi quota
        # The first line only, with any URL removed so an API key never reaches the page
        reason = re.sub(r"https?://\S+", "", str(exc).splitlines()[0] if str(exc) else "").strip(" '()")
        raise SearchUnavailable(reason[:200] or exc.__class__.__name__) from exc


def fetch_candidates(query: str, count: int) -> List[Dict[str, Any]]:
    """Live YouTube results for the query, cached for ten minutes. Raises SearchUnavailable."""
    key = f"{query.lower().strip()}|{count}"
    now = time.time()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and now - hit["at"] < CACHE_TTL_SECONDS:
            return hit["candidates"]

    candidates = None
    api_key = _serp_api_key()
    if api_key:
        try:
            candidates = _run_with_timeout(lambda: _serp_candidates(query, api_key))
        except SearchUnavailable as exc:
            logger.warning(f"SerpApi search failed, using yt-dlp instead: {exc}")
    if candidates is None:
        candidates = _run_with_timeout(lambda: _ytdlp_candidates(query, count))

    with _cache_lock:
        _cache[key] = {"at": now, "candidates": candidates}
    return candidates


def _is_watchable(candidate: Dict[str, Any]) -> bool:
    if candidate.get("live") or "/shorts/" in (candidate.get("url") or ""):
        return False
    duration = candidate.get("duration")
    return bool(duration) and MIN_DURATION_SECONDS <= duration <= MAX_DURATION_SECONDS


def _top_emotions(probs: np.ndarray, count: int = 3) -> List[Dict[str, Any]]:
    order = np.argsort(probs)[::-1][:count]
    return [
        {"emotion": EMOTION_NAMES[i], "probability": round(float(probs[i]), 4), "color": EMOTION_COLORS[EMOTION_NAMES[i]]}
        for i in order
    ]


def rank_candidates(candidates: List[Dict[str, Any]], emotion: str, limit: int) -> List[Dict[str, Any]]:
    """Scores each candidate's title and description and orders them by the target emotion."""
    target = EMOTION_NAMES.index(emotion)
    scored = []
    for candidate in filter(_is_watchable, candidates):
        text = f"{candidate['title']}. {candidate['description'][:DESCRIPTION_CHARS]}".strip()
        probs = TextEmotionModel.predict(text)
        top = EMOTION_NAMES[int(np.argmax(probs))]
        video_id = candidate["id"]
        scored.append({
            "id": video_id,
            "title": candidate["title"],
            "channel": candidate["channel"],
            "duration": int(candidate["duration"]),
            "duration_text": format_duration(candidate["duration"]),
            "views": candidate.get("views"),
            "thumbnail": f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "emotion": emotion,
            "emotion_color": EMOTION_COLORS[emotion],
            "confidence": round(float(probs[target]), 4),
            "predicted_emotion": top,
            "top_emotions": _top_emotions(probs),
        })
    scored.sort(key=lambda item: item["confidence"], reverse=True)
    strong = [item for item in scored if item["confidence"] >= STRONG_MATCH]
    chosen = strong if len(strong) >= MIN_STRONG_RESULTS else scored
    return chosen[:limit]


def curated_results(emotion: str, limit: int) -> List[Dict[str, Any]]:
    """Curated scenes that still play, with the requested emotion first."""
    playable = [scene for scene in MOCK_SCENE_CATALOGUE if scene["video_id"] in VERIFIED_SCENE_IDS]
    playable.sort(key=lambda scene: scene["emotion"] != emotion)
    results = []
    for scene in playable[:limit]:
        scene_emotion = scene["emotion"]
        results.append({
            "id": scene["video_id"],
            "title": scene["title"],
            "channel": scene["channel_name"],
            "duration": _parse_length(scene.get("duration")),
            "duration_text": scene.get("duration", ""),
            "views": scene.get("views"),
            "thumbnail": f"https://i.ytimg.com/vi/{scene['video_id']}/hqdefault.jpg",
            "url": f"https://www.youtube.com/watch?v={scene['video_id']}",
            "emotion": scene_emotion,
            "emotion_color": EMOTION_COLORS[scene_emotion],
            "confidence": None,
            "predicted_emotion": scene_emotion,
            "top_emotions": [],
            "movie_name": scene.get("movie_name"),
        })
    return results


def search_by_emotion(query: str, limit: int = DEFAULT_LIMIT) -> Dict[str, Any]:
    started = time.time()
    limit = max(1, min(int(limit), MAX_LIMIT))
    parsed = parse_query(query)
    emotion = parsed["emotion"]
    response = {
        "query": query,
        "emotion": emotion,
        "emotion_color": EMOTION_COLORS[emotion],
        "topic": parsed["topic"],
        "parsed_by": parsed["parsed_by"],
        "source": "youtube",
        "message": None,
    }
    try:
        candidates = fetch_candidates(query, limit * CANDIDATE_FACTOR)
        response["results"] = rank_candidates(candidates, emotion, limit)
        if not response["results"]:
            response["message"] = "No regular-length videos matched that search. Try different words."
    except SearchUnavailable as exc:
        logger.warning(f"Emotion search fell back to curated scenes: {exc}")
        response["source"] = "curated"
        response["message"] = "Live YouTube search isn't reachable right now, so here are some curated scenes instead."
        response["results"] = curated_results(emotion, limit)
    response["took_ms"] = int((time.time() - started) * 1000)
    return response
