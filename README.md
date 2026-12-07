# Pipecat Receptionist

An open-source AI phone receptionist, built on [Pipecat](https://github.com/pipecat-ai/pipecat),
for a fictional small business: Northside Plumbing.

Voice agents are easy to demo and hard to trust. A receptionist that answers well
nine calls out of ten still loses the tenth caller, books them twice, or goes silent
when the model is slow. This project builds one in the open, with reliability as the
point: every behavior should be measured and, eventually, tested in CI.

This is phase 0. The bot runs in the browser, greets the caller, and answers
questions about the business from a single facts file. It doesn't book yet. It
offers to take a message instead.

## Quickstart

You need [uv](https://docs.astral.sh/uv/) and a free Gemini API key.

1. Create a key at [Google AI Studio](https://aistudio.google.com) under API keys.
2. Configure and install:

   ```
   cp .env.example .env        # then paste your key into GOOGLE_API_KEY
   uv sync
   ```

3. Run the bot:

   ```
   uv run bot.py
   ```

   The first run downloads the local Piper voice, about 60 MB.

4. Open <http://localhost:7860/client>, allow the microphone, and click Connect.
   Riley greets you. Ask about hours, prices, the service area or emergencies.

To check the LLM and voice without a microphone, run one text turn headlessly:

```
uv run scripts/smoke_test.py
uv run scripts/smoke_test.py --question "Do you serve Elm Grove?"
```

## Architecture

```mermaid
flowchart LR
    caller([Caller in browser]) -- WebRTC audio --> tin[Transport in]
    tin --> stt[Gemini STT<br/>gemini-3.5-transcribe-live]
    stt --> ua[User aggregator<br/>Silero VAD + turn detection]
    ua --> llm[LLM<br/>Gemini or Groq]
    llm --> tts[TTS<br/>Piper or Gemini]
    tts --> tout[Transport out]
    tout -- WebRTC audio --> caller
    tout --> aa[Assistant aggregator]
    facts[(data/business.yaml)] -. system prompt .-> llm
```

| File | Role |
|---|---|
| `bot.py` | Entry point. Builds the pipeline and runs it under Pipecat's dev runner. |
| `receptionist/config.py` | Settings from environment variables. The only place that reads them. |
| `receptionist/services.py` | Builds STT, LLM and TTS from settings. One table per swappable part. |
| `receptionist/business.py` | Loads and validates the business facts. |
| `data/business.yaml` | Northside Plumbing: hours, area, services and prices, emergency policy. |
| `receptionist/prompts.py` | The system prompt, written for speech. |
| `receptionist/metrics.py` | Logs each service's time to first byte, every turn. |
| `scripts/smoke_test.py` | One headless turn through the real LLM and TTS, with timings. |

Some decisions worth calling out:

- **The greeting skips the LLM.** It is fixed text, so it goes straight to TTS. The
  caller hears a voice within a couple of seconds of connecting, even when the LLM
  is slow, and the greeting is still added to the conversation.
- **The business file is the only source of truth.** The prompt renders it in full
  and tells the model to say "I'm not sure" rather than guess. Unit tests check that
  every fact in the file reaches the prompt.
- **Every service reports latency.** Pipecat metrics are on, and each service's time
  to first byte is logged on every turn, so slow turns can be traced to their cause.

## Configuration

All settings come from `.env`. See [.env.example](.env.example) for the full list.

| Variable | Default | Notes |
|---|---|---|
| `GOOGLE_API_KEY` | (required) | Speech-to-text, and the LLM when the provider is Gemini. |
| `LLM_PROVIDER` | `gemini` | `gemini` or `groq`. |
| `GROQ_API_KEY` | | Required when `LLM_PROVIDER=groq`. |
| `TTS_PROVIDER` | `piper` | `piper` (local, no quota) or `gemini`. |
| `GEMINI_LLM_MODEL` | `gemini-3.5-flash-lite` | `gemini-3.6-flash` also works. |
| `GROQ_LLM_MODEL` | `openai/gpt-oss-120b` | |
| `TTS_VOICE` | `en_US-amy-medium` / `Kore` | Default depends on the TTS provider. |
| `BUSINESS_FILE` | `data/business.yaml` | Point it at your own business. |

**Switching the LLM** takes no code changes:

```
LLM_PROVIDER=groq
GROQ_API_KEY=your-groq-key
```

Adding a provider means adding one builder function to the table in
`receptionist/services.py`.

## Latency on free tiers

These numbers come from a Windows laptop on 2026-12-07, using free-tier keys. They
are a baseline, not a benchmark.

**LLM, time to first token** (headless smoke test, "What are your hours?"):

| Model | Samples | Median | Range | Failures |
|---|---|---|---|---|
| `gemini-3.5-flash-lite` | 26 | 1.1 s | 0.7 to 17.9 s | 3 x 503 "high demand", 2 timeouts |
| `gemini-3.6-flash` | 15 | 1.4 s | 0.9 to 2.0 s | none in this run |

The median is fine for conversation. The tail is not: 9 of the 26 flash-lite
samples took longer than 3 seconds. Pipecat doesn't retry a 503, so the caller
hears nothing for that turn.

**Text-to-speech, time to first audio:**

| Provider | TTFB | Limit |
|---|---|---|
| Gemini `gemini-3.8-flash-lite-tts` | 0.7 to 0.9 s | Free tier: 3 requests a minute, 10 a day |
| Piper `en_US-amy-medium` (local CPU) | 0.25 to 0.75 s | None |

Pipecat sends Gemini TTS one request per sentence, so the free tier runs out after
about three turns of conversation. That is why Piper is the default.

**End to end**, measured with a scripted WebRTC caller against `uv run bot.py`:
Gemini STT returned its first transcript in about 0.65 s. The bot started its reply
2.6 to 5.8 s after the caller stopped speaking, across three calls. The LLM was the
largest and least predictable share of that time, and turn detection was the
second largest.

The conclusion for now: free tiers are fine for building and testing the bot's
logic, but not for natural real-time calls. The LLM, and now the voice, are
swappable by config for that reason.

## Roadmap

- **Phase 1: booking.** Book, reschedule and cancel against a SQLite calendar, with
  slot holds and a single confirming transaction, so two callers can never get the
  same slot. Conversation structure with Pipecat Flows.
- **Phase 2: real-call behavior.** Prompts on silence and a polite hang-up,
  recovery after interruptions and noise, and a warm transfer to a human behind
  uninterruptible "please hold" speech. Retries or a fallback LLM for 503s.
- **Phase 3: phone.** A real number through Twilio, with the same `bot.py`.
- **Phase 4: reliability.** Scripted and simulated-caller evals in CI, call logs
  with per-turn latency, and a demo recording.

## Development

```
uv run pytest
uv run ruff check
uv run ruff format --check
```

## License

[MIT](LICENSE)
