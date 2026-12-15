---
title: MoodLens API
emoji: 🎭
colorFrom: indigo
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
short_description: Multimodal emotion recognition API (text, face, voice)
---

# MoodLens API

FastAPI backend for MoodLens. It runs pretrained text, face, voice and Whisper models on CPU.

- Health check: `/api/health`
- Interactive docs: `/docs`

Space settings:

- Variable `CORS_ORIGINS`: the frontend URL, for example `https://moodlens.vercel.app`
- Secrets `SERP_API_KEY` and `GROQ_API_KEY` (optional)
