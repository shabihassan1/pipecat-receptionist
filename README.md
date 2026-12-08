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

   The first run downloads the local Piper voice (`en_US-kristin-medium`), about 64 MB.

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
    ua --> llm[LLM<br/>Gemini with fallback, or Groq]
    llm --> tts[TTS<br/>Piper, Cartesia or Gemini]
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
| `receptionist/resilience.py` | Gemini LLM that retries on a fallback model and never ends in silence. |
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
- **An LLM failure never ends in silence.** Pipecat's `GoogleLLMService` turns a 503
  "high demand", even one raised after the first words, into a non-fatal error and
  stops; the caller heard "I am" and then nothing. `ResilientGoogleLLMService` holds
  streamed text until a sentence is complete (TTS waits for that anyway), retries a
  failed request once on a fallback model, and if that fails too says "Sorry, I'm
  having trouble on my end. Could you say that once more?". It is a workaround in
  the bot; Pipecat is unchanged.
- **A stalling model is set aside, then tried again.** On the free tier,
  `gemini-3.6-flash` sometimes stalls on almost every request for minutes at a
  time, and each stall costs the caller the full 5 s timeout before the fallback
  answers. So after the main model fails, the next turns ask the fallback first:
  for 1 minute after a timeout or server error, doubling while it keeps failing (up
  to 5 minutes), and for 5 minutes after a 429. Then the main model is asked first
  again, and one good answer clears its record.
- **Two-part answers stay one turn.** Gemini STT returns "My name is John." and
  "John Rogers" as two final transcripts, the second about 0.65 to 0.70 s after the
  caller stops. Pipecat's default wait for it is 0.60 s, so the turn used to end
  early and the late part interrupted the reply. The bot waits up to 1.0 s; ordinary
  turns are not slowed, because Gemini marks each final transcript as finalized.

## Configuration

All settings come from `.env`. See [.env.example](.env.example) for the full list.

| Variable | Default | Notes |
|---|---|---|
| `GOOGLE_API_KEY` | (required) | Speech-to-text, and the LLM when the provider is Gemini. |
| `LLM_PROVIDER` | `gemini` | `gemini` or `groq`. |
| `GROQ_API_KEY` | | Required when `LLM_PROVIDER=groq`. |
| `TTS_PROVIDER` | `piper` | `piper` (local, no quota), `cartesia` or `gemini`. |
| `CARTESIA_API_KEY` | | Required when `TTS_PROVIDER=cartesia`. |
| `GEMINI_LLM_MODEL` | `gemini-3.6-flash` | |
| `GEMINI_FALLBACK_LLM_MODEL` | `gemini-3.5-flash-lite` | Tried once when the main model fails. Empty retries the main model. |
| `LLM_TIMEOUT_SECS` | `5` | Wait for the LLM's first words before trying the fallback. |
| `LLM_COOLDOWN_SECS` | `60` | After the main model times out or fails, ask the fallback first for this long. `0` turns it off. |
| `GROQ_LLM_MODEL` | `openai/gpt-oss-120b` | |
| `TTS_VOICE` | `en_US-kristin-medium` / `Kore` | Default depends on the TTS provider. Required for Cartesia (a voice id). |
| `PIPER_LENGTH_SCALE` | (the voice's own) | Piper pace: below 1.0 is faster. |
| `BUSINESS_FILE` | `data/business.yaml` | Point it at your own business. |

**Switching the LLM** takes no code changes:

```
LLM_PROVIDER=groq
GROQ_API_KEY=your-groq-key
```

**Switching the voice to Cartesia** (hosted, low latency) is the same. Pick a voice
in the [Cartesia playground](https://play.cartesia.ai) and copy its id:

```
TTS_PROVIDER=cartesia
CARTESIA_API_KEY=your-cartesia-key
TTS_VOICE=your-voice-id
```

Adding a provider means adding one builder function to the table in
`receptionist/services.py`.

## Latency on free tiers

These numbers come from a Windows laptop (8 cores) on 2026-12-07, using free-tier
keys. They are a baseline, not a benchmark.

**LLM, time to first token** (headless smoke test, "What are your hours?"):

| Model | Samples | Median | Range | Failures |
|---|---|---|---|---|
| `gemini-3.5-flash-lite` | 26 | 1.1 s | 0.7 to 17.9 s | 3 x 503 "high demand", 2 timeouts |
| `gemini-3.6-flash` | 15 | 1.4 s | 0.9 to 2.0 s | none in this run |

The median is fine for conversation. The tail is not: 9 of the 26 flash-lite
samples took longer than 3 seconds. That is why `gemini-3.6-flash` is the default
and flash-lite the fallback. Later the same day `gemini-3.6-flash` ran out of its
free daily quota (429, `GenerateRequestsPerDayPerProjectPerModel-FreeTier`), and
every turn was answered by the fallback; about one flash-lite request in five took
longer than the 5 s timeout. Pipecat doesn't retry a failed LLM request, so the bot
does (see above).

**Text-to-speech, time to first audio:**

| Provider | TTFB | Limit |
|---|---|---|
| Gemini `gemini-3.8-flash-lite-tts` | 0.7 to 0.9 s | Free tier: 3 requests a minute, 10 a day |
| Piper `en_US-lessac-medium` (local CPU) | 0.05 to 0.55 s, median 0.17 s in calls | None |

Pipecat sends Gemini TTS one request per sentence, so the free tier runs out after
about three turns of conversation. That is why Piper is the default.

**Piper voices** (the same three receptionist sentences, synthesized directly on the
CPU, three rounds; 2026-12-08):

| Voice | Training data | Size | First audio (median / max) | Real-time factor | Pace |
|---|---|---|---|---|---|
| `en_US-kristin-medium` (default) | LibriVox, public domain | 64 MB | 0.28 / 0.48 s | 0.049 | 173 words/min |
| `en_US-ljspeech-medium` | LJ Speech, public domain | 64 MB | 0.56 / 0.75 s | 0.074 | 172 words/min |
| `en_US-ljspeech-high` | LJ Speech, public domain | 114 MB | 1.91 / 3.39 s | 0.333 | 180 words/min |
| `en_US-lessac-medium` (earlier default) | Blizzard 2013 Lessac, research license | 63 MB | 0.22 / 0.39 s | 0.044 | 194 words/min |

Kristin is the default: a US English female voice, quick to start, at a natural
phone pace, and trained on public-domain recordings. Lessac is slightly faster to
start, but its dataset's license is a research license, a poor default for a
public project. The "high" voices are richer but take about 2 s to start each
sentence on this CPU. Any Piper voice works with `TTS_VOICE`.

**End to end**, measured with a scripted WebRTC caller against `uv run bot.py`:
Gemini STT returned its final transcript 0.59 to 0.71 s after the caller stopped
(median 0.66 s, 21 turns). In phase 0 the bot started its reply 2.6 to 5.8 s after
the caller stopped speaking. With shorter replies, the lessac voice and the turn
fixes, the last call took 1.8 to 2.6 s across four questions, a two-part answer
stayed one turn, and the bot stopped talking 0.6 s after the caller talked over it.
The LLM is still the largest and least predictable share of that time.

The conclusion for now: free tiers are fine for building and testing the bot's
logic, but not for natural real-time calls. The LLM, and now the voice, are
swappable by config for that reason.

## Roadmap

- **Phase 1: booking.** Book, reschedule and cancel against a SQLite calendar, with
  slot holds and a single confirming transaction, so two callers can never get the
  same slot. Conversation structure with Pipecat Flows.
- **Phase 2: real-call behavior.** Prompts on silence and a polite hang-up,
  recovery after interruptions and noise, and a warm transfer to a human behind
  uninterruptible "please hold" speech.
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
