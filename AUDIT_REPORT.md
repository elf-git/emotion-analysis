# MoodLens: production-readiness audit

Audit date: 10 December 2026. Branch: `main`, on the owner's Windows 11 PC (Python 3.13.11, Node 20.19.5, CPU only).
Every result below comes from a command I ran during this audit. Anything I did not run is marked NOT TESTED.

---

## A. Overview

MoodLens detects emotions in film scenes. The frontend is a Next.js 16.5 single-page app with React 19. The backend is a FastAPI API on port 8000, which the frontend reaches through the `/api` rewrite. All ML runs locally on the CPU.

| Part | What it really is |
|---|---|
| Text emotion | `j-hartmann/emotion-english-distilroberta-base`, 7 classes. Integrated Gradients for word importance. |
| Face emotion | OpenCV Haar face detection, then `trpakov/vit-face-expression` (ViT). Real Grad-CAM on the ViT patch tokens. |
| Voice emotion | `superb/wav2vec2-base-superb-er`, 4 classes, mapped onto the 7. Pitch and energy come from signal processing. |
| Speech | faster-whisper `small`: transcription, plus translation to English. Groq Whisper is an optional path, but the `groq` package is not installed, so it is never used. |
| Fusion | Late fusion with fixed, hand-set weights (text 0.40, voice 0.15, face 0.45), renormalised over whichever modalities are present. |
| Hindi / Malayalam / Tamil text | Approach A is a keyword lexicon, not a neural model. Approach B translates (Whisper, or a phrase lexicon) and then runs the English model. Both say so in the API output and the UI. |
| Discover | Emotion search parses the query (synonyms, falling back to the text model), searches YouTube via yt-dlp (or SerpApi if a real key is set), ranks the results and caches them for 10 minutes. |
| YouTube analysis | Downloads at most the first 5 minutes at ≤360p, then runs the full multimodal pipeline in 3-second segments. |
| Benchmarks page | Fixed numbers carried over from the repository. They are **not** produced by these models, and the page says so in a red warning. |
| Sample scene | A hand-written example. It is labelled "Scripted sample, not model output" on every screen. |

Launch with `python run_app.py`, which starts uvicorn and `next dev`. There are Dockerfiles, but I did not build them (NOT TESTED).

---

## B. Module status

| Module | Functionality | Backend | AI integration | Status |
|---|---|---|---|---|
| Home / navigation / history (back button) | Screens, menu, deep links (`?q=`) | – | – | WORKING |
| Discover (emotion search) | Search scenes by feeling | `/api/search/emotion` | Text model as query fallback; live YouTube search | WORKING |
| Discover featured scenes | Curated scene cards | `/api/scenes/featured`, `/api/scenes/search` | – | PARTIALLY WORKING: 14 of 16 curated video IDs no longer exist on YouTube (thumbnails 404) |
| Analyze: upload a clip | Video / audio file analysis | `/api/scenes/analyze-clip` | Whisper + text + face + voice + fusion | WORKING |
| Analyze: YouTube link | Download and analyse | `/api/scenes/analyze-youtube` | Same full pipeline | WORKING (was BROKEN for new videos; fixed in this audit) |
| Single prediction | Text / audio / image | `/api/predict/multimodal` | All three models + fusion | WORKING |
| Dialogue timeline | Turn-by-turn text | `/api/predict/dialogue` | Text model | WORKING |
| Multilingual text | Hindi / Malayalam / Tamil / English | `/api/multilingual/predict/text` | English model; lexicon for Approach A | WORKING (was BROKEN on every request; fixed) |
| Transcription | Speech to text | `/api/multilingual/transcribe` | faster-whisper small | WORKING (slow: 28 s for an 8 s clip on first call) |
| Results / Segments | Timeline, per-segment detail | – | Displays model output | WORKING |
| Explainability | Grad-CAM, word importance, prosody | – | Real Grad-CAM and Integrated Gradients | WORKING |
| Transcript | Original and translated lines | – | Whisper output | WORKING |
| Benchmarks | Evaluation tables | `/api/benchmark` | None. Fixed numbers, flagged `verified: false` | PARTIALLY WORKING: displays, but the numbers are not reproducible |
| Video player stream | Plays cached YouTube clip | `/api/scenes/video-stream/{id}` | – | WORKING (path traversal fixed) |
| Groq cloud transcription | Faster transcription | – | Optional | NOT IMPLEMENTED in this install (`groq` not installed, no key) |
| Model training scripts (`ml/`) | Retrain on MELD | – | – | NOT TESTED (no trained weights in repo; only 1–2-epoch smoke-test results) |
| Docker deployment | Containers | – | – | NOT TESTED |

---

## C. Issues found

Severity: **Critical** = a security hole or a core feature down. **High** = wrong or misleading output, or a likely failure. **Medium** = robustness. **Low** = polish.

| # | Severity | Issue | State |
|---|---|---|---|
| 1 | Critical | `/api/scenes/video-stream/{id}` built a file path from the URL, so a crafted ID like `..\..\x` could serve any `.mp4` on the disk. | Fixed |
| 2 | Critical | New YouTube videos failed to download with "Requested format is not available": forcing the `android`/`web` player clients now returns only storyboard images. | Fixed |
| 3 | High | `/api/multilingual/predict/text` failed on every request (a numpy array could not be turned into JSON), and the API reported it as a 400 "Invalid Input". | Fixed |
| 4 | High | CORS allowed any origin (`*`) with credentials. | Fixed: local frontend only, `CORS_ORIGINS` to change it |
| 5 | High | YouTube downloads ignored `max_duration_sec` and fetched whole videos. The format string also preferred audio-only, so the face model often had no picture. | Fixed: first 5 minutes, ≤360p, video + audio |
| 6 | High | TLS certificate checks were switched off for downloads (`nocheckcertificate`). | Fixed: checks are on; the system certificate store handles the antivirus HTTPS inspection |
| 7 | High | Request parameters were unbounded: `max_segments: -5` and a sampling interval of `0` were accepted, and one request took 64 s. | Fixed: range-checked, out-of-range values return 422 |
| 8 | High | Benchmarks page shows fixed F1 scores (up to 98%) that these models never produced. | Already labelled unverified. Needs a real evaluation (proposal P1). |
| 9 | High | Voice model calls white noise "joy" with 0.99 confidence. It has only 4 classes and was trained on acted English speech. | Not fixed (model choice; proposal P2). Its fusion weight is low (0.15). |
| 10 | Medium | Unexpected errors sent internal details (paths, exception text) to the browser. | Fixed for unhandled errors with a generic handler. Some endpoints still put `str(e)` in a 500 detail. |
| 11 | Medium | Transformers started a background thread on every model load that contacted the Hugging Face Hub, and it crashed at exit. | Fixed |
| 12 | Medium | The sample scene was labelled "scripted" only on Results. Segments, Explainability and Transcript showed its placeholder face under real-looking Grad-CAM text. | Fixed |
| 13 | Medium | Uploads are read fully into memory before the 15 MB / 30 MB size check. | Not fixed. Fine for local use; needs a streaming size check before any public deployment. |
| 14 | Medium | 14 of 16 curated scene video IDs are dead on YouTube. | Not fixed. Owner to decide (proposal P4). |
| 15 | Medium | Fusion weights are hand-set, not learned. | Not fixed (proposal P1). |
| 16 | Medium | 8 npm advisories, 1 critical (`cross-spawn`), all in ESLint dev tooling. | Fixed: `npm audit` reports 0 |
| 17 | Low | The Grad-CAM explanation named the wrong ViT layer. | Fixed |
| 18 | Low | Running every test file in one pytest run sometimes crashed with a Windows access violation. | Not reproduced after fix 11: three full runs passed. Probably the stray Hub thread at exit, but I can't prove it. |
| 19 | Low | Many Python packages are behind latest (see E). Nothing is known-vulnerable, but `pip-audit` is not installed, so I could not check. | Open |
| 20 | Low | FastAPI `on_event` start-up hook is deprecated in favour of `lifespan`. | Open. Still works. |
| 21 | Low | 6 ESLint warnings: `<img>` instead of `next/image` (YouTube thumbnails and data URLs). | Open, harmless |

---

## D. Updates made (all on `main`, not pushed)

| Commit | Change |
|---|---|
| `912b46d` | Download YouTube clips with picture, capped at 5 minutes, with certificate checks on |
| `de46520` | Harden the API: block path traversal, tighten CORS, bound inputs, hide internals; fix the multilingual text endpoint |
| `1c5e788` | Stop transformers from contacting the Hub to convert weights on every load |
| `0fbcec7` | Add HTTP-level API tests (16): validation, JSON encoding, path traversal, CORS, downloader options |
| `7809935` | Mark the scripted sample scene on Segments, Explainability and Transcript |
| `03e7fda` | Let yt-dlp choose YouTube clients; require yt-dlp 2026.12.6 (installed) |
| `4b67ec2` | Update frontend dev dependencies flagged by npm audit (lockfile only) |

Commits from earlier in the same day, before the audit started: emotion search (Discover), navigation order, history and back button, header and footer changes, and `truststore` for the antivirus's HTTPS inspection.

---

## E. Testing results

### Automated tests (pytest, real models, no mocks of the AI)

| File | Result |
|---|---|
| `backend/tests/test_api.py` | 14 passed |
| `backend/tests/test_groq_service.py` | 4 passed |
| `backend/tests/test_multilingual.py` | 12 passed |
| `backend/tests/test_scene_discovery.py` | 13 passed |
| `backend/tests/test_emotion_search.py` | 22 passed |
| `backend/tests/test_http_api.py` (new) | 16 passed |
| `tests/test_data_integrity.py` | 17 passed |
| **All files in one run** | **98 passed in 33 s** (3 consecutive runs, no crash) |

Frontend: `next build` compiles. ESLint reports 0 errors and 6 warnings.

### Model checks (run directly)

- **Text:** 7 of 7 correct on one clear sentence per emotion. About 25 ms each after an 8 s load. Integrated Gradients takes 315 ms.
- **Face:** a neutral face was classified neutral at 0.98. Grad-CAM uses real gradients (303 ms).
- **Voice:** silence gives no prediction (correct). White noise gives "joy" at 0.99 (wrong; see issue 9).
- **Fusion with text only:** text contributes 100%, as designed.
- **Hindi eval set:** none of its 14 sentences appear in the phrase lexicon, so there is no direct train/test leak there.

### API and end to end

| Check | Result |
|---|---|
| Health | 122 ms |
| Text prediction | 526 ms |
| Audio clip, 8 s | 1.7 s |
| Video clip, 10 s | 2.7 s |
| Transcription, 8 s clip | 28 s |
| YouTube, 5-minute clip (fresh download) | **95 s**. 25 segments. Whisper transcript in English. Grad-CAM images on 23 of 25 segments; the other 2 had no face. Text "I love you more than everything" scored joy 86%. |
| Path traversal / bad IDs on video-stream | 404 |
| Out-of-range parameters | 422 |
| Non-YouTube URL to analyze-youtube | 400 (no SSRF: only the 11-character ID is used) |
| CORS from another origin | No allow-origin header |
| Wrong file type / empty input | 400 with a clear message |

### Frontend click-through (headless Chrome)

I opened every screen at 1536×864, 820×1180 and 390×844 (Home, Discover, Analyze, Results, Segments, Explainability, Transcript, Benchmarks, plus the menu):

- No JavaScript errors or console errors.
- No horizontal overflow at any size.
- No broken images except the 14 dead YouTube thumbnails of the curated scenes (issue 14).

### Performance

- Cold start: the API answers after 9 s, and all models are loaded after 28 s.
- Memory: the backend worker uses about 840 MB of RAM with all models loaded.
- Frontend JS: 960 KB of chunks in total. The largest is 296 KB.

### Dependencies

- Python 3.13.11: everything installs and runs.
- Behind latest: torch 2.9.1 (2.15 out), transformers 5.2.0 (5.27), fastapi 0.128 (0.166), starlette 0.50 (1.10), numpy 2.2.6 (2.5.5), opencv 4.12 (5.1), pandas 2.3 (3.1).
  - I did **not** upgrade these. Major jumps (starlette 1.x, opencv 5, pandas 3) need their own test pass.
- yt-dlp was upgraded to 2026.12.6. YouTube changes often, so this matters.
- npm: 0 vulnerabilities after `npm audit fix`. next 16.5.0 and react 19.3.0 have patch updates (16.5.1 / 19.3.1).
- `pip-audit` is not installed, so the Python packages were not checked for CVEs (NOT TESTED).

---

## F. Remaining work

1. **Proposals needing the owner's approval** (I did not make these changes):
   - **P1. Real evaluation.** Run the actual models on the MELD test split and replace the Benchmarks page numbers with measured ones. Optionally fit the fusion weights on the dev split instead of hand-setting them.
   - **P2. Voice model.** Replace or recalibrate the 4-class voice model, which is confident on noise. At minimum, add a speech-presence check (voiced ratio) before trusting it.
   - **P3. Python upgrades.** Upgrade torch, transformers, fastapi and starlette as one tested step. Install `pip-audit` and run it.
   - **P4. Dead curated scenes.** Remove the 14 dead curated scenes, or swap in live ones.
   - **P5. Public deployment.** Before hosting anywhere public, add streaming upload size limits, rate limiting on analyze-youtube (it costs about 90 s of CPU per call), and authentication. Also build and test the Docker images.
2. Replace the remaining `HTTPException(500, str(e))` details with generic messages.
3. Move the FastAPI start-up hook to `lifespan`.
4. Add a browser E2E test to the repo. The click-through above used throwaway scripts.

---

## G. Honest assessment

- **Demo readiness: good.**
  - Every screen works at desktop, tablet and phone sizes with no console errors.
  - Real models run on real clips, including live YouTube search and analysis.
  - The two big demo-breakers (YouTube downloads failing, and the multilingual endpoint crashing) are fixed.
  - Allow about 30 s after start-up for models to load, and 1.5 minutes per 5-minute YouTube clip.
- **Academic readiness: fair, with one serious caveat.**
  - The pipeline is genuine: pretrained transformers, real Grad-CAM, Integrated Gradients and Whisper.
  - The app is honest about its limits in the UI.
  - But the Benchmarks figures are not results of this system, and must not appear in a report or thesis as such. Measured numbers (P1) are needed for any accuracy claim.
  - The Indic "Approach A" is a keyword lexicon and should be described that way.
- **Deployment readiness: not ready for public hosting.**
  - It is fine as a local or single-user app.
  - A public deployment needs P5: upload streaming, rate limits, auth, and a tested container. It is CPU-heavy, with about 840 MB RAM and 90 s per YouTube analysis.
