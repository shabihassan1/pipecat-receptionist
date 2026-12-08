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

The default voice runs locally and needs no account. For a more natural-sounding
call, switch to Cartesia (see [Voices](#voices)).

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
| `receptionist/resilience.py` | Gemini LLM that retries on a fallback model, sets a stalling model aside, and never ends in silence. |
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
A value set in `.env` takes precedence over the same variable in your shell.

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

Adding a provider means adding one builder function to the table in
`receptionist/services.py`.

### Voices

- **Cartesia, recommended for natural-sounding calls.** A hosted, streaming voice.
  In test calls its first audio arrived about 0.15 s after the text. Create a free
  account at [play.cartesia.ai](https://play.cartesia.ai), create an API key, pick a
  voice in the playground and copy its id, then set:

  ```
  TTS_PROVIDER=cartesia
  CARTESIA_API_KEY=your-cartesia-key
  TTS_VOICE=your-voice-id
  ```

- **Piper, the default, needs no key.** It runs locally on the CPU, with no account
  or quota. The default voice is `en_US-kristin-medium`, a US English female voice
  trained on public-domain recordings. Any voice from
  [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) works in
  `TTS_VOICE`; check its model card for the training data's license.
- **Gemini TTS** (`TTS_PROVIDER=gemini`) uses the same Google key, but its free tier
  allows about 10 requests a day, and Pipecat sends one per sentence.

## Latency on free tiers

These numbers come from a Windows laptop (8 cores) with free-tier keys, on
2026-12-07 and 2026-12-08. They are a baseline, not a benchmark: free-tier Gemini
changes a lot from one hour to the next.

**LLM.** On a good run Gemini is quick. In headless smoke tests on 2026-12-07,
`gemini-3.6-flash` took a median 1.4 s to its first token (15 samples) and
`gemini-3.5-flash-lite` 1.1 s (26 samples). The tail is the problem:

- 9 of those 26 flash-lite samples took longer than 3 s, and a few failed with 503
  "high demand".
- On the afternoon of 2026-12-08 (15:20 to 15:33 Pacific), 14 of 15
  `gemini-3.6-flash` requests stalled past the 5 s timeout or returned 429, and
  flash-lite failed on 10 of its 24 requests, mostly stalls. When both models
  fail, the caller hears the apology about 10 s after they stop speaking.

Pipecat doesn't retry a failed LLM request, so the bot does, and the cooldown keeps
a stalling model from costing 5 s on every turn (see above). In one scripted call
that afternoon, the main model stalled on the first turn; the next turns went
straight to flash-lite, which answered in 0.8 to 1.5 s.

**Text-to-speech, time to first audio** (in calls, 2026-12-08):

| Provider | TTFB | Limit |
|---|---|---|
| Cartesia `sonic-3.6` (hosted) | 0.12 to 0.33 s, median 0.15 s | Your Cartesia plan's credits |
| Piper `en_US-kristin-medium` (local CPU) | 0.05 to 0.34 s, median 0.19 s | None |
| Gemini `gemini-3.8-flash-lite-tts` | 0.7 to 0.9 s (2026-12-07) | Free tier: 3 requests a minute, 10 a day |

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

**End to end**, measured with a scripted WebRTC caller against `uv run bot.py`.
Gemini STT returned its final transcript 0.64 to 0.77 s after the caller stopped
(median 0.71 s, 17 turns). When the LLM answered without a stall, the bot started
replying 1.9 to 2.8 s after the caller stopped (8 turns in three calls, with Piper
and with Cartesia). A stall on the first attempt adds the 5 s timeout. On
2026-12-07 a two-part answer stayed one turn, and the bot stopped talking 0.6 s
after the caller talked over it.

The conclusion for now: free tiers are fine for building and testing the bot's
logic, but not for dependable real-time calls. Cartesia fixes the voice. The LLM is
the remaining weak point, and it is swappable by config: a paid Gemini key, or
Groq (wired up, not yet measured here).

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

## Third-party licenses

The code in this repository is under the MIT license. It depends on software,
models and services that have their own terms:

- **Piper** (`piper-tts`), the local text-to-speech engine, is licensed under
  GPL-3.0-or-later. `uv sync` installs it as a dependency; it is not included in
  this repository. Anyone who distributes an application that bundles it must
  comply with the GPL's terms. Pipecat also offers `PiperHttpTTSService`, which
  talks to a separately running Piper server instead.
- **Piper voice models** carry their own licenses. The default voice,
  `en_US-kristin-medium`, is trained on LibriVox recordings, which are in the
  public domain
  ([model card](https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_US/kristin/medium/MODEL_CARD)).
  Other voices differ: the `lessac` voices, for example, are trained on data
  under a research license.
- **Pipecat** (`pipecat-ai`) is licensed under BSD-2-Clause. The other Python
  dependencies, pinned in `uv.lock`, carry their own licenses.
- **Hosted services** (Gemini, Cartesia, Groq) are used through your own API keys
  and are subject to their providers' terms.

## License

[MIT](LICENSE)
