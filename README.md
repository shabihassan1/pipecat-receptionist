# Pipecat Receptionist

An open-source AI phone receptionist, built on [Pipecat](https://github.com/pipecat-ai/pipecat),
for a fictional small business: Northside Plumbing.

Voice agents are easy to demo and hard to trust. A receptionist that answers well
nine calls out of ten still loses the tenth caller, books them twice, or goes silent
when the model is slow. This project builds one in the open, with reliability as the
point: every behavior should be measured and, eventually, tested in CI.

The bot runs in the browser. It answers questions about the business from a
single facts file, and it books, reschedules and cancels visits against a real
calendar, where two callers can never get the same slot (see
[Booking](#booking)). It also behaves like a receptionist on a real call (see
[Real-call behavior](#real-call-behavior)): it checks on a caller who goes quiet,
recovers when a cough cuts it off, asks for the confirmation code before changing
a booking, waits out the pauses in a phone number, and hands the caller to a person
on request, after failing twice, or in an emergency.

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
   Riley greets you. Ask about hours, prices or the service area, or book a visit.
   Bookings go to `data/bookings.db`, created on the first run.

The default voice runs locally and needs no account. For a more natural-sounding
call, switch to Cartesia (see [Voices](#voices)). Already pay for OpenAI, Anthropic,
Deepgram, ElevenLabs or Groq? Choose them in `.env` instead (see
[Providers](#providers-bring-your-own-key)).

To check the LLM and voice without a microphone, run one text turn, or a whole
call with a scripted caller, headlessly:

```
uv run scripts/smoke_test.py
uv run scripts/smoke_test.py --question "Do you serve Elm Grove?"
uv run scripts/booking_call.py                        # book a visit, turn by turn
uv run scripts/booking_call.py --scenario reschedule  # or cancel, wrong-code,
                                                      # transfer, emergency
uv run scripts/booking_call.py --interactive          # you type the caller's lines
uv run scripts/simulated_call.py --pace 28            # a whole call by voice, recorded
```

`simulated_call.py` needs no microphone: a computer voice phones the bot, answers
what Riley asks, pauses in its phone number and talks over her once, and both sides
are recorded. `--pace` spaces out the caller's lines to stay inside free-tier limits;
that waiting is cut from the recording, and Riley's reply times are not.

`booking_call.py` and `simulated_call.py` use a throwaway calendar, so they never
touch real bookings.

## Architecture

```mermaid
flowchart LR
    caller([Caller in browser]) -- WebRTC audio --> tin[Transport in]
    tin --> stt[STT<br/>Gemini, Deepgram or Groq Whisper]
    stt --> ua[User aggregator<br/>Silero VAD + turn detection]
    ua --> llm[LLM, with a fallback LLM<br/>Gemini, Groq, OpenAI, Anthropic<br/>or any OpenAI-compatible server]
    llm --> tts[TTS<br/>Piper, Cartesia, ElevenLabs, OpenAI or Gemini]
    tts --> tout[Transport out]
    tout -- WebRTC audio --> caller
    tout --> aa[Assistant aggregator]
    facts[(data/business.yaml)] -. system prompt .-> llm
    flow[Pipecat Flows<br/>one step's task and tools at a time] -. task, tools .-> llm
    llm -- tool calls --> tools[Tool handlers<br/>validate every argument]
    tools --> cal[(Calendar<br/>SQLite, data/bookings.db)]
    tools -- next step --> flow
```

| File | Role |
|---|---|
| `bot.py` | Entry point. Builds a call around the browser transport and runs it under Pipecat's dev runner. |
| `receptionist/call.py` | Puts one call together: the pipeline, the flow, and the real-call behavior. The tests build the same call. |
| `receptionist/silence.py` | "Are you still there?", then a polite hang-up. |
| `receptionist/ending.py` | Ends a call: mutes the caller, says the last words uninterruptibly, then hangs up. |
| `receptionist/turns.py` | Turn-taking: longer pauses while the caller gives details, and which transcripts may start a turn. |
| `receptionist/config.py` | Settings from environment variables. The only place that reads them. |
| `receptionist/services.py` | Builds STT, LLM and TTS from settings. One table per part, one builder per provider. |
| `receptionist/resilience.py` | Asks the next LLM (another model or provider) when one fails mid-call, sets a failing one aside, and never ends in silence. |
| `receptionist/business.py` | Loads and validates the business facts and booking rules. |
| `data/business.yaml` | Northside Plumbing: hours, area, services and prices, emergency policy, booking rules. |
| `receptionist/prompts.py` | The system prompt, written for speech, with today's date. |
| `receptionist/booking/flow.py` | The call as a Pipecat Flow: the steps, their tools, and the tool handlers. |
| `receptionist/booking/speech.py` | Windows, phone numbers and codes in words, and caller words back into data. |
| `receptionist/calendar/` | The calendar: which windows exist, and the SQLite store that never overbooks them. |
| `receptionist/metrics.py` | Logs each service's time to first byte, every turn. |
| `receptionist/text_call.py` | Runs a call on typed turns, for tests and the scripted caller. |
| `tests/voice_harness.py` | Runs a call with timed (silent) speech and real turn-taking, for the silence, noise and transfer tests. |
| `scripts/smoke_test.py` | One headless turn through the real LLM and TTS, with timings. |
| `scripts/simulated_call.py` | A whole voice call with a simulated caller, through the real speech-to-text, LLM and voice. |
| `scripts/booking_call.py` | A whole call through the real LLM with a scripted (or typed) caller, with per-turn latency. |

Some decisions worth calling out:

- **The greeting skips the LLM.** It is fixed text, so it goes straight to TTS. The
  caller hears a voice within a couple of seconds of connecting, even when the LLM
  is slow, and the greeting is still added to the conversation.
- **The business file is the only source of truth.** The prompt renders it in full
  and tells the model to say "I'm not sure" rather than guess. Unit tests check that
  every fact in the file reaches the prompt.
- **Every service reports latency.** Pipecat metrics are on, and each service's time
  to first byte is logged on every turn, so slow turns can be traced to their cause.
- **An LLM failure never ends in silence.** Pipecat's LLM services turn a 503
  "high demand", a 429 or a timeout, even one raised after the first words, into a
  non-fatal error and stop; the caller heard "I am" and then nothing. `FallbackLLM`
  holds streamed text until a sentence is complete (TTS waits for that anyway),
  sends a failed request to the next LLM in the chain (Gemini's lighter model, then
  `LLM_FALLBACK_PROVIDER` if set), and only if every LLM fails says "Sorry, I'm
  having trouble on my end. Could you say that once more?". It is built on
  Pipecat's `LLMSwitcher`, whose own failover only switches after errors that are
  permanent. Since 1.19 it can resend the failed request (`retry_on_failover`), but
  it doesn't time out a stalled LLM. See [When the LLM fails](#when-the-llm-fails).
- **A failing LLM is set aside, then tried again.** On the free tier,
  `gemini-3.6-flash` sometimes stalls on almost every request for minutes at a
  time, and each stall costs the caller the full 5 s timeout before the next LLM
  answers. So after an LLM fails, the next turns ask the others first: for 1
  minute after a timeout or server error, doubling while it keeps failing (up to 5
  minutes), and after a 429 for as long as it asks (up to 5 minutes). Then it is asked first again, and one
  good answer clears its record.
- **Two-part answers stay one turn.** Gemini STT returns "My name is John." and
  "John Rogers" as two final transcripts, the second about 0.65 to 0.70 s after the
  caller stops. Pipecat's default wait for it is 0.60 s, so the turn used to end
  early and the late part interrupted the reply. The bot waits up to 1.0 s; ordinary
  turns are not slowed, because Gemini marks each final transcript as finalized.
  This applies to Gemini STT only. Deepgram and Groq keep Pipecat's measured waits.

## Booking

Riley books visits into two-hour arrival windows ("between 8 and 10 in the
morning"), the way trades book. Each window has room for as many visits as there
are technicians working it, two by default. Callers can book, reschedule and
cancel, and two callers can never be given the same place. This section explains
how.

### The problem: check, then act

Two callers ring at the same moment and both ask for Wednesday 8 to 10, which has
one place left:

```
Caller A: "Is Wednesday 8 to 10 free?"   the bot checks: free
Caller B: "Is Wednesday 8 to 10 free?"   the bot checks: free
Caller A: "Book it."                     the bot writes booking A
Caller B: "Book it."                     the bot writes booking B   <- one too many
```

The check was true when it ran, and false by the time the bot acted on it. On a
phone call the gap between the two isn't milliseconds: it's 30 to 60 seconds of
"can I get your name?". Checking more carefully doesn't help. The write itself has
to be the check.

### Holds: reserving a window while the caller finishes

A good receptionist says "I'll pencil you in for Wednesday 8 to 10" before taking
the last details. The bot does the same:

1. When the caller picks a window, the bot places a **hold** on one place in it,
   for five minutes. Other callers no longer see that place as free.
2. The bot reads the details back.
3. When the caller says yes, the bot **confirms** the hold: it checks the hold
   still belongs to this call and hasn't expired, and turns it into a booking with
   a short confirmation code ("K as in kilo, 7, P as in papa, 3").

If the caller hangs up or changes their mind, the hold simply runs out. A place
counts as taken when it has a confirmed booking or a hold that hasn't expired, so
no cleanup job is needed: an expired hold stops counting by itself. (A caller who
hangs up gets their hold released straight away anyway.)

Caller B in the example now hears "Sorry, that one was just booked. I have 10 to
noon, or Thursday 8 to 10." That's the right outcome.

### One transaction does the check and the write

The calendar is a SQLite file. Every change runs as one **transaction**, a group
of steps that happens all or nothing, as if nobody else touched the data
meanwhile:

```sql
BEGIN IMMEDIATE;   -- take the write lock now; another writer waits here
SELECT COUNT(*) FROM appointments
 WHERE slot_start = :window
   AND (status = 'confirmed' OR (status = 'held' AND hold_expires_at > :now));
-- only if that count is below the window's capacity:
INSERT INTO appointments (..., status, hold_expires_at, call_id) VALUES (..., 'held', ...);
COMMIT;
```

`BEGIN IMMEDIATE` takes SQLite's write lock at the start, so two of these can
never interleave: caller B's transaction waits until caller A's has committed,
then counts A's hold. Rescheduling is one transaction too: it confirms the new
window and cancels the old booking together, so the caller never ends up with two
bookings, or none.

As a second line of defense, a **trigger** (a rule the database enforces on every
write) refuses a confirmed booking beyond a window's capacity, whatever the code
does.

The bot runs on asyncio, and the same event loop carries the caller's audio. A
database write can wait for another writer's lock, so each calendar call runs in
a worker thread with `asyncio.to_thread`, on its own connection. SQLite's WAL mode
lets reads go on during a write, and a busy timeout makes a writer wait for the
lock instead of failing. These calls take milliseconds, so they are ordinary tool
calls: the bot waits for the result before it speaks.

### The race test

`tests/test_calendar_race.py` is the test that backs the claim. Sixteen callers,
each on its own database connection, try to hold places in the same window at the
same instant (a barrier releases them together), round after round:

| Contest | Rounds | Result every round |
|---|---|---|
| 16 threads race for an empty window (capacity 2), or for its last place | 40 | exactly 2 holds (or exactly 1), then all of them confirm |
| Expired holders try to confirm while 8 new callers race for the same places | 20 | the new callers get exactly 2, the expired holders get none |
| 16 asyncio tasks, through the bot's own `asyncio.to_thread` wrapper | 20 | exactly 2 |
| 6 separate processes, sharing nothing but the database file | 20 | exactly 2 |

A race test that always passes might just not be racing. So the same contest also
runs against a deliberately broken calendar that checks for room in one step and
writes in another. It overbooks: in a 30-round run on a Windows laptop, it handed
out all 16 places in a two-technician window in 29 rounds. The real calendar gave
out exactly 2 in all 30. The test fails if the broken one ever stops overbooking.

Other tests use a fake clock to expire holds without waiting, and cover confirming
an expired hold or another call's hold, the lead time and booking horizon,
finding, cancelling, and a reschedule that fails halfway and must change nothing.

### The conversation, one step at a time

With one big prompt and every tool available at once, an LLM can skip steps: book
before it has the address, or cancel on a misheard "yes". So the call runs as a
[Pipecat Flow](https://docs.pipecat.ai/guides/features/pipecat-flows). Each step
(a **node**) has a short task and only the tools that make sense there, and the
code decides where each tool leads:

```mermaid
flowchart LR
    triage([Triage<br/>questions answered here]) -- start_booking --> issue[The problem]
    issue --> contact[Name, phone, address]
    contact --> offer[Offer windows<br/>check_availability, hold_slot]
    offer -- hold_slot --> readback[Read back<br/>confirm_booking]
    readback --> wrap([Wrap up])
    triage -- manage_booking --> find[Find by phone]
    find --> verify[Ask for the code<br/>verify_code]
    verify -- code matches --> existing[Read the booking back]
    verify -- no code, or 3 wrong --> callback
    existing -- start_reschedule --> offer
    offer -- hold_slot, when moving --> move[Confirm the move<br/>confirm_reschedule]
    move --> wrap
    existing -- start_cancellation --> cancel[Confirm cancelling<br/>confirm_cancellation]
    cancel --> wrap
    triage -- take_message --> callback[Callback details]
    callback --> wrap
    any((Any step)) -- report_emergency, transfer_to_human --> transfer[Please hold,<br/>then hang up]
    wrap -. anything else? .-> issue
    wrap -.-> find
    wrap -- end_call --> goodbye([Goodbye, hang up])
```

- **`confirm_booking` exists only in the read-back step**, which the call reaches
  only after the details are recorded and a window is held. Cancelling waits for an
  explicit yes in its own step too.
- **The LLM is never trusted with the rules.** Every tool handler validates its
  arguments: a window must be a real one the business offers, inside the lead time
  and the two-week horizon; a booking can be changed only after the caller says
  its confirmation code. A phone number must have ten digits, and the caller must
  actually have said them (a number read out over several turns counts); an
  address needs at least one of its words in what the caller said. In live tests,
  a model given only a name filled in the business's own number and address from
  its prompt, and another recorded the business's town for a message; now these
  are refused, and the model is told to ask. Hold ids, and the codes of bookings
  found by phone number, never pass through the model: they stay on the server,
  tied to the call.
- **Code does the date arithmetic.** The prompt carries today's date in the
  business's time zone, so the model can turn "tomorrow" into a date. The tools
  hand back each window ready to say ("tomorrow, Wednesday the 9th, between 8 and
  10 in the morning"), at most three at a time.
- **What the caller must hear is said by code.** The read-back before a booking,
  the "just to confirm" before a cancellation or a move, and the outcome once it is
  saved ("You're booked for tomorrow, Wednesday the 9th, between 8 and 10 in the
  morning. Your confirmation code is K as in kilo, 7, ...") are fixed words, not
  LLM output. Live test runs showed why: when the model failed at those moments,
  the caller heard "could you say that once more?" instead of their code, and in
  one call the caller's later "yes" confirmed a booking whose read-back they had
  never heard. Fixed words also save an LLM request on each of those turns. The
  model takes over again for the caller's answer.
- **Inside a step the model still talks naturally,** so "actually, make it
  Thursday" works.
- **Phone numbers are read back digit by digit**, in groups, because callers
  pause mid-number and speech-to-text can drop digits; the read-back is where a
  wrong number gets caught.
- **Emergencies don't book.** They get the safety advice in fixed words, then a
  transfer to the on-call team (see [Real-call behavior](#real-call-behavior)).

`tests/test_booking_flow.py` walks whole calls through the real flow, tool
handlers, calendar and Gemini service, with the Gemini API replaced by a script so
it runs without a key: a booking, a window taken by another caller between the
offer and the hold, a reschedule and a cancellation (each after the code check),
and an emergency in the middle of a booking. Each test then checks the calendar
itself.

**Flows and the fallback LLM.** Flows ships inside `pipecat-ai` as
`pipecat.flows` (the standalone `pipecat-ai-flows` package stops at `pipecat-ai`
1.4). It works with every LLM provider here, and takes the fallback chain as its
LLM: each step's tools and system instruction reach every LLM in it. The fallback
covers tool-calling turns as well: a tool only runs once a response has arrived
whole, so a failed request goes to the next LLM before any tool runs. Tests check
this for a Gemini model fallback and for Groq standing in for Gemini mid-call.

### Booking rules

The `booking` section of `data/business.yaml`, checked when the bot starts:

| Setting | Default | Meaning |
|---|---|---|
| `time_zone` | (required) | The business's time zone, e.g. `America/Chicago`. Every window and booking is in it. |
| `windows` | (required) | Per weekday, `from` the first window's start `until` the last window's end, or `closed`. |
| `window_hours` | `2` | Length of an arrival window. |
| `technicians_per_window` | `2` | How many visits one window can take. |
| `horizon_days` | `14` | How far ahead callers can book, today included. |
| `lead_time_hours` | `2` | No window that starts sooner than this from now. |
| `hold_minutes` | `5` | How long a picked window is held while the caller confirms. |

Not yet built: confirmation texts or emails (the bot logs "a confirmation text
would be sent here"), assigning technicians, holidays, and a Google Calendar
backend. The bot talks to the calendar through a small `CalendarStore` interface,
so another backend can replace SQLite without touching the conversation.

## Real-call behavior

A demo call goes: question, answer, question, answer. A real call has silences,
coughs, people talking over the bot, numbers read out in pieces, and callers who
want a person. Phase 2 handles these. Most of it is configuration of Pipecat's own
user aggregator (`LLMUserAggregatorParams`), which decides when the caller's turn
starts and ends; `receptionist/call.py` puts it together, and the tests run the
same wiring with timed speech (`tests/test_real_call.py`).

### Silence

If the caller says nothing for 8 seconds after Riley finishes speaking, she asks
"Are you still there?". She asks once more, then says "I haven't heard anything, so
I'll end the call now. Please call back any time. Goodbye." and hangs up; anything
the caller says starts the count over.

Pipecat times the silence (its `UserIdleController`, set with `user_idle_timeout`).
The timer runs only while it is the caller's turn: not while Riley speaks, not
while the caller speaks, and not while a tool call is in progress. It starts again
each time Riley finishes speaking, whether the words came from the LLM or were
fixed text. The questions and the goodbye are fixed words, so a slow or failing LLM
can't delay them. Tests check each of these, including that the silence isn't
timed while the model is still answering a tool result.

### Interruptions and noise

The caller can talk over Riley at any time, and she stops (barge-in). But a cough,
a door or a word the speech-to-text can't make out also cuts her off, and then
there is nothing for the LLM to answer. Pipecat's empty-turn recovery
(`EmptyUserTurnConfig`) runs the LLM once for such a turn; the bot's prompt has
Riley pick up where she stopped, and repeat word for word anything the step's
instructions quote (the read-back, a "just to confirm" question).

Two settings make this quicker than Pipecat's defaults:

- **A turn with no words ends after 2.5 s**, not 5 (`user_turn_stop_timeout`), so
  the recovery comes sooner.
- **Only speech, or a final transcript with words, starts a turn.** Pipecat's
  fallback also starts one on an interim or empty transcript. Live, a late
  transcript segment from Gemini (the trailing "please" of "can I talk to a real
  person, please?") arrived 70 ms after the turn ended, cancelled Riley's reply,
  and held an empty turn open for 5 s
  ([pipecat#7306](https://github.com/pipecat-ai/pipecat/issues/7306)). A late
  segment with words still reaches Riley, as a short second turn.

### Transfer to a person

A caller can ask for a person at any step (`transfer_to_human`). Riley also hands
over in an emergency, after the safety advice, and when she has failed the caller
twice in a row: a caller turn fails when a tool rejects what the model passed, or
when every model attempt failed. On that second failure the hand-over replaces the
apology.

Riley says "Please hold while I connect you to our on-call team." The caller is
muted from that moment, and the words are queued as uninterruptible speech
(`TTSSpeakFrame` with `interruptible=False`), so talking over them doesn't cut
them off. In the browser there is nobody to connect to, so she then says "In this
demo the transfer ends here. On a phone line, this connects you to the on-call
plumber." and the call ends. The reason and what the caller has said so far are
logged for the person taking over. The on-call number is in `business.yaml`, for
phase 3 to dial. Any window the caller was holding is released at once.

### Checking the caller before a change

A booking is still found by phone number, but anyone can know a customer's number.
So before Riley says anything about the visit, or changes it, she asks for its
confirmation code: the four characters she spelled out when it was booked. Callers
say codes many ways ("K as in kilo, 7, P as in papa, 3", "kilo seven papa three",
"kay seven pee three"), and all of them are understood; in "K as in kilo" the word
"kilo" decides the letter, since speech-to-text gets it right more often than a
lone "K". The codes of the bookings found never go into the model's prompt.

A wrong code is read back for the caller to check. After three wrong codes, or if
the caller doesn't have it, Riley offers to take a message for the office instead,
and a new search in the same call doesn't give more tries.

### Phone numbers and addresses across pauses

People read numbers in groups, with a pause between: "five five five ... zero one
four ... two two three three". Pipecat's Smart Turn model often judges each group
a finished sentence, so a number arrived as three turns, each interrupting
Riley's reply to the one before.

In the steps that ask for a phone number, an address or a code, a second stop
strategy (`DetailPauseStopStrategy`) now has to agree before the turn ends: the
caller must have been quiet for 1.5 s. Pipecat ends a turn only when every stop
strategy agrees, so a 0.6 s pause between groups no longer ends it. Elsewhere the
strategy agrees at once, and turns end as before. Each node in the flow says
whether it collects details, and the bot sets the pause when Flows enters the node
(`on_node_entered`). The cost is about one second more before Riley answers in
those steps.

Measured with a scripted WebRTC caller reading "It's five five five, [0.6 s] zero
one four, [0.6 s] two two three three.": one turn and one LLM request, with all ten
digits in it.

### One question at a time

On a live call on Groq, the model saved a message with only the caller's name
while asking for their phone number, and then, on the tool's result, asked for
the address too: two questions back to back. Later, with the number arriving
in pieces, it read back "555-666-111" and asked for "one more digit".

- **Details are saved as they come.** `record_contact_details` and
  `record_callback` take whatever the caller just gave. A missing detail is
  "still needed", not an error (so it isn't counted as a failed turn), and the
  result names one `ask_next` detail.
- **No second question.** When the reply that saved a detail already said
  something, the model isn't asked to speak again on the result (Flows'
  `NO_RESPONSE`). The prompt also says not to ask anything in a reply that calls
  a tool.
- **A phone number can come in parts.** Part of a number is kept and the next
  part joins it, also when the caller repeats the last group ("555 014" ... "014
  2233"). Each part must be something the caller said. The model is told to read
  a number back only once a tool has accepted all of it.
- **Optional tool parameters accept null.** GPT-OSS sends null for a parameter
  it has no value for, and Groq rejects the whole request when the schema says
  "string".

### When the voice fails

A text-to-speech service that is down or out of credits fails without a sound: the
line is lost, and so is every line after it. `FallbackTTS` (`receptionist/voice.py`)
keeps a second voice ready. If the main one reports an error, or gives no audio for
6 seconds, the backup says every line the caller hasn't heard, in order, and keeps
talking until the call ends, so the caller doesn't hear two people taking turns.

The backup is the local Piper voice, which is free and can't run out. It takes about
a second to load, before the call starts. `TTS_FALLBACK_PROVIDER` picks another.
Pipecat's own failover doesn't cover this: it switches only when a service is
written off for good, which running out of credits isn't, and it doesn't repeat what
was lost.

### When the LLM fails

Every provider runs inside `FallbackLLM` (`receptionist/resilience.py`), which
asks the LLMs of the chain in turn:

1. The main LLM (`LLM_PROVIDER`).
2. The fallback provider (`LLM_FALLBACK_PROVIDER`), if set: for example Groq
   when Gemini's quota runs out, or Gemini when Groq's does.

Wherever Gemini is in the chain, its lighter model (`GEMINI_FALLBACK_LLM_MODEL`)
comes right after it, with capacity and a free-tier quota of its own.

A request fails over when it times out (no words for `LLM_TIMEOUT_SECS`, before
the first or between them), can't connect, gets a 408, a 429 or a server error,
or leaves the service unusable (Pipecat's verdict on a rejected key). The next
LLM gets the same request, with the same conversation, step and tools, and the
caller hears only its answer, with no apology. The LLMs share a time budget of
one timeout each, so one that fails fast leaves the next more time. If a 429 asked
for a short wait, and that wait is over once the others have failed, that LLM is
asked once more. A failure after the first sentence was spoken ends the reply
there instead.

Moving between providers mid-call is safe both ways. Gemini keeps "thought
signatures" in the conversation for its own use. When another provider answers,
Pipecat leaves them out and logs `Attempted to use incompatible LLMSpecificMessages`
as an error, which is harmless. When Gemini answers after another provider's tool
call, Pipecat gives that call the placeholder signature Google documents for this
case.

Only when every LLM fails does Riley say the fixed apology, and on the second
failed turn in a row she hands over to a person. Without that the caller heard
nothing, and with no speech the silence timer never started either.

The OpenAI client that Pipecat uses for OpenAI, Groq and compatible servers, and
Anthropic's client, retry a 429 or a server error twice on their own, for as long
as the server's `retry-after` says, while the caller hears nothing. On Groq's free
tier that held first words back 10 to 30 s. Every LLM with another after it in the
chain doesn't retry, so the next one answers at once; the last one keeps its
client's retries, cut off at the time budget.

### Spelling the surname

The read-back spells the surname letter by letter when it isn't one of the common
ones with a single usual spelling, or when the caller corrected it: "Dana
Whitfield, spelled W, H, I, T, F, I, E, L, D." Speech-to-text heard "Wheatfield" in
an earlier call, and a caller notices that only if they hear the letters. It is
fixed speech like the rest of the read-back.

### Ending the call

When the caller has nothing else, Riley says "Thanks for calling Northside
Plumbing. Goodbye!" and hangs up (`end_call`). Every way a call ends (a goodbye,
silence, a transfer) mutes the caller, says the last words in full, then ends the
pipeline, which disconnects the browser and releases any held window.

### Call handling settings

The `call_handling` section of `data/business.yaml`, checked when the bot starts.
Every line Riley says here is fixed text.

| Setting | Default | Meaning |
|---|---|---|
| `silence.ask_after_secs` | `8` | Seconds of quiet, after Riley stops, before she asks. `0` turns it off. |
| `silence.times` | `2` | How many times she asks before she hangs up. |
| `silence.still_there`, `silence.goodbye` | (as above) | What she says. |
| `transfer.number` | (required) | The on-call line a transfer goes to. Phase 3 dials it. |
| `transfer.hold_message`, `transfer.demo_message` | (as above) | The protected "please hold", and the browser demo's explanation. |
| `transfer.after_failed_turns` | `2` | Failed caller turns in a row before Riley hands over. `0` turns it off. |
| `goodbye` | `Thanks for calling. Goodbye!` | Said when the caller is done. |
| `code_attempts` | `3` | Wrong confirmation codes before Riley offers a message instead. |
| `detail_pause_secs` | `1.5` | The pause that ends a turn while the caller gives a number, an address or a code. |

## Configuration

All settings come from `.env`. See [.env.example](.env.example) for the full list.
A value set in `.env` takes precedence over the same variable in your shell.

| Variable | Default | Notes |
|---|---|---|
| `STT_PROVIDER` | `gemini` | `gemini`, `deepgram` or `groq`. |
| `LLM_PROVIDER` | `gemini` | `gemini`, `groq`, `openai`, `anthropic` or `openai-compatible`. |
| `TTS_PROVIDER` | `piper` | `piper` (local, no quota), `cartesia`, `elevenlabs`, `openai` or `gemini`. |
| `GOOGLE_API_KEY` | | Required when any part uses `gemini`, as the defaults do. |
| `GROQ_API_KEY`, `DEEPGRAM_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `CARTESIA_API_KEY`, `ELEVENLABS_API_KEY` | | Required only for the providers you select. |
| `OPENAI_COMPATIBLE_BASE_URL`, `OPENAI_COMPATIBLE_MODEL` | | Required when `LLM_PROVIDER=openai-compatible`. |
| `OPENAI_COMPATIBLE_API_KEY` | | Optional. Leave it empty for a local server that doesn't check keys. |
| `GEMINI_LLM_MODEL` | `gemini-3.6-flash` | Each provider has a model setting; see [.env.example](.env.example). |
| `GROQ_REASONING_EFFORT` | `low` for GPT-OSS models | How long a Groq reasoning model thinks before it answers: `low`, `medium` or `high` (`none` or `default` for Qwen). Set it empty to send none, so Groq's own default applies. |
| `LLM_FALLBACK_PROVIDER` | (none) | Another LLM provider for the same call when the main one fails: same names as `LLM_PROVIDER`, and it uses that provider's own key and model settings. See [When the LLM fails](#when-the-llm-fails). |
| `LLM_FALLBACK_MODEL` | (that provider's model) | The fallback's model, when not that provider's own model setting. Needed to fall back to another model of the main provider. |
| `GEMINI_FALLBACK_LLM_MODEL` | `gemini-3.5-flash-lite` | A lighter model asked right after Gemini's main one, whether Gemini is `LLM_PROVIDER` or the fallback. Empty skips it. |
| `LLM_TIMEOUT_SECS` | `5` | Every provider. How long an LLM may go without a word before the next one is asked. |
| `LLM_COOLDOWN_SECS` | `60` | After an LLM times out or fails, ask the others first for this long, doubling while it keeps failing. A 429 rests it for as long as the 429 asks, or 5 minutes if it doesn't say or a daily quota ran out. `0` turns it off. |
| `PIPER_VOICE`, `CARTESIA_VOICE`, `ELEVENLABS_VOICE`, `OPENAI_TTS_VOICE`, `GEMINI_TTS_VOICE` | `en_US-kristin-medium` (Piper), `marin` (OpenAI), `Kore` (Gemini) | One voice per TTS provider, so switching `TTS_PROVIDER` never hands one provider another's voice. Required for Cartesia and ElevenLabs (a voice id). |
| `TTS_FALLBACK_PROVIDER` | `piper`, unless Piper is the main voice | The voice that takes over, for the rest of the call, when the main one fails. Empty turns it off. See [When the voice fails](#when-the-voice-fails). |
| `CARTESIA_EMOTION`, `CARTESIA_SPEED` | (the voice's own) | How the Cartesia voice speaks, for example `affectionate` at `0.95`. Speed goes from 0.6 to 1.5. |
| `PIPER_LENGTH_SCALE` | (the voice's own) | Piper pace: below 1.0 is faster. |
| `BUSINESS_FILE` | `data/business.yaml` | Point it at your own business. |
| `BOOKING_DB` | `data/bookings.db` | The booking calendar, a SQLite file. Created on first run, git-ignored. |

**Upgrading from an older `.env`:** the shared `TTS_VOICE` setting is gone. If it is
still set, the bot refuses to start and names the variable to rename it to (for
example `CARTESIA_VOICE` when `TTS_PROVIDER=cartesia`).

### Providers (bring your own key)

Each part of the pipeline is chosen in `.env`, with no code changes. Only the
providers you select need a key, and the bot refuses to start with a message that
names every missing key and the setting that needs it. For example:

```
STT_PROVIDER=deepgram
DEEPGRAM_API_KEY=your-deepgram-key
LLM_PROVIDER=openai
OPENAI_API_KEY=your-openai-key
TTS_PROVIDER=elevenlabs
ELEVENLABS_API_KEY=your-elevenlabs-key
ELEVENLABS_VOICE=your-elevenlabs-voice-id
```

"Verified live" means the provider was run against its real API in this repo:
in calls through the browser, or in the headless smoke test. "Not yet" means it
is supported (the bot builds Pipecat's service for it, and unit tests cover
selection, defaults and missing keys) but nobody has run it here yet.

| Part | Provider | Key | Default model or voice | Verified live |
|---|---|---|---|---|
| STT | `gemini` (default) | `GOOGLE_API_KEY` | `gemini-transcribe-live-1` | Yes, in a whole simulated booking call (2026-12-29). The older `gemini-3.5-transcribe-live` hears "five five five" as "5". |
| STT | `deepgram` | `DEEPGRAM_API_KEY` | `nova-3-general` | Not yet |
| STT | `groq` | `GROQ_API_KEY` | `whisper-large-v3-turbo` | Not yet |
| LLM | `gemini` (default) | `GOOGLE_API_KEY` | `gemini-3.6-flash`, fallback `gemini-3.5-flash-lite` | Yes, in calls and smoke tests |
| LLM | `groq` | `GROQ_API_KEY` | `openai/gpt-oss-120b`, reasoning effort `low` | Yes, with tools: scripted bookings, cancellations and transfers, and spoken transfers (2026-12-09). Free tier: see [Latency](#latency-on-free-tiers). |
| LLM | `openai` | `OPENAI_API_KEY` | `gpt-4.1` | Not yet |
| LLM | `anthropic` | `ANTHROPIC_API_KEY` | `claude-sonnet-4-6` | Not yet |
| LLM | `openai-compatible` | `OPENAI_COMPATIBLE_API_KEY` (optional) | none: set the server and model | Smoke test against Gemini's OpenAI-compatible endpoint (2026-12-08). Not yet against OpenRouter, Together, Fireworks, Ollama or vLLM. |
| TTS | `piper` (default) | none | `en_US-kristin-medium` | Yes, in calls |
| TTS | `cartesia` | `CARTESIA_API_KEY` | none: set `CARTESIA_VOICE` | Yes, in calls |
| TTS | `elevenlabs` | `ELEVENLABS_API_KEY` | `eleven_flash_v2_5`; set `ELEVENLABS_VOICE` | Not yet |
| TTS | `openai` | `OPENAI_API_KEY` | `gpt-realtime-2.1-mini`, voice `marin` | Not yet |
| TTS | `gemini` | `GOOGLE_API_KEY` | `gemini-3.8-flash-lite-tts`, voice `Kore` | Yes, in smoke tests |

**If you run one marked "Not yet", please
[open an issue](https://github.com/shabihassan1/pipecat-receptionist/issues) or a pull
request** with the provider, the model, the latency the bot logs, and anything that
broke. The table gets updated from those reports.

Things to know:

- **Any provider can stand in for another mid-call.** Set `LLM_FALLBACK_PROVIDER`
  and its key, for example:

  ```
  LLM_PROVIDER=gemini
  LLM_FALLBACK_PROVIDER=groq
  GROQ_API_KEY=your-groq-key
  ```

  When Gemini fails (its lighter model too), the same request goes to Groq, with
  the conversation and the step's tools, and the call carries on. The bot refuses
  to start if the fallback's key is missing, or if it is the main provider with the
  same model. Without a fallback, a failed request gets the fixed apology, and a
  second failed turn in a row goes to a person (see
  [When the LLM fails](#when-the-llm-fails)).
- **Every voice reads phone numbers digit by digit.** A number in the LLM's reply,
  such as the business's "(555) 010-4477", is spoken as "5 5 5, 0 1 0, 4 4 7 7"
  instead of "five hundred fifty-five ... dash ..." (Piper's reading). Only the
  voice gets the rewrite; the conversation keeps the number as written
  (`speak_phone_numbers` in `receptionist/booking/speech.py`).
- **Groq's free tier is for trying the bot, not for regular calls.** A booking call
  is about 10 LLM requests and uses about 20,000 to 30,000 tokens, so the free
  tier's daily limit on `openai/gpt-oss-120b` (200,000 tokens) covers roughly 7 or 8
  calls a day. Within a call, the per-minute limit throttles requests, and the
  caller waits in silence while the client retries (first words took 10 to 30 s on
  several turns). For regular use, choose a paid Groq tier or another provider.
- **`openai-compatible` covers any server with an OpenAI-style chat API**: OpenRouter
  (`https://openrouter.ai/api/v1`), Together, Fireworks, or a local Ollama
  (`http://localhost:11434/v1`) or vLLM server. Set `OPENAI_COMPATIBLE_BASE_URL` and
  `OPENAI_COMPATIBLE_MODEL` (the model name as that server knows it). The key is
  optional; without one the bot sends a placeholder, never your `OPENAI_API_KEY`.
- **Groq STT is not streaming.** Whisper gets each utterance once the caller stops
  talking, so the transcript arrives later than with Gemini or Deepgram. Pipecat's
  measured 99th-percentile wait is 1.54 s for Groq and 0.35 s for Deepgram.
- **OpenAI TTS uses the Realtime API** (`OpenAIRealtimeTTSService`). Pipecat 1.18
  deprecates its Speech API service, because OpenAI shuts down those models
  (`tts-1`, `gpt-4o-mini-tts`) on 2027-01-06.
- **The defaults for the new providers are Pipecat's own**, and a unit test fails if
  Pipecat changes them. Pick a faster or cheaper model with the provider's model
  setting (see [.env.example](.env.example)).

Adding a provider means adding one builder function to a table in
`receptionist/services.py`.

### Voices

- **Cartesia, recommended for natural-sounding calls.** A hosted, streaming voice.
  In test calls its first audio arrived about 0.15 s after the text. Create a free
  account at [play.cartesia.ai](https://play.cartesia.ai), create an API key, pick a
  voice in the playground and copy its id, then set:

  ```
  TTS_PROVIDER=cartesia
  CARTESIA_API_KEY=your-cartesia-key
  CARTESIA_VOICE=your-voice-id
  ```

- **Piper, the default, needs no key.** It runs locally on the CPU, with no account
  or quota. The default voice is `en_US-kristin-medium`, a US English female voice
  trained on public-domain recordings. Any voice from
  [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) works in
  `PIPER_VOICE`; check its model card for the training data's license.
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
sentence on this CPU. Any Piper voice works with `PIPER_VOICE`.

**End to end**, measured with a scripted WebRTC caller against `uv run bot.py`.
Gemini STT returned its final transcript 0.64 to 0.77 s after the caller stopped
(median 0.71 s, 17 turns). When the LLM answered without a stall, the bot started
replying 1.9 to 2.8 s after the caller stopped (8 turns in three calls, with Piper
and with Cartesia). A stall on the first attempt adds the 5 s timeout. On
2026-12-07 a two-part answer stayed one turn, and the bot stopped talking 0.6 s
after the caller talked over it.

**Tool-calling turns** (booking calls, 2026-12-08, 18:56 to 19:33 UTC, free-tier
Gemini; scripted text calls with `scripts/booking_call.py` unless noted). A turn
that moves the call to its next step costs two LLM requests: one that returns the
tool call, and one for the next step's first words. The tool itself takes 5 to 20
ms against SQLite (once 99 ms, for a reschedule), so the cost is the second LLM
request:

| Turn | LLM requests | First words after the caller's turn, when no request took over 4 s |
|---|---|---|
| Plain reply (a question, an answer) | 1 | 0.6 to 3.6 s (10 turns) |
| Tool call that moves to a step where the model speaks next (start a booking, record details, or, in earlier runs, hold a window) | 2 | 2.0 to 3.1 s (6 turns) |
| Tool call that moves to a step that opens with fixed words (the read-back after a hold; a booking or cancellation saved) | 1 | 0.7 to 1.1 s (5 turns) |

Finding a booking, checking its code, and starting a cancellation or a move open
with fixed words too, so they also take one LLM request. On 2026-12-09 they
started speaking 0.8 to 1.2 s after the caller's turn (7 turns).

That evening was a bad one: `gemini-3.6-flash` returned 429 on nearly every
request, and `gemini-3.5-flash-lite` stalled past the 5 s timeout on about half.
Between 55 and 62 percent of turns in each call ended in the apology, and the
scripted caller repeated its line, as a person would. Bookings, a reschedule and a
cancellation still completed correctly, including one spoken booking over WebRTC
(Gemini STT, Cartesia TTS) where the phone number arrived in three separate turns.

**Real-call behavior** (2026-12-09, 11:58 to 12:15 UTC, free-tier Gemini,
Gemini STT, Cartesia TTS; a scripted WebRTC caller speaking with a Piper voice, and
scripted text calls):

- **Silence:** "Are you still there?" started 8.4 to 8.7 s after Riley's previous
  words ended (the 8 s timeout plus detecting the end of speech and the network).
  After the goodbye, Pipecat took about 2 s to close the connection.
- **Transfer:** "Please hold" started 5.3 to 7.7 s after the caller stopped
  speaking with Gemini (4.8 s in one call with Groq). The trailing "please"
  arrived as a second turn in all three Gemini runs, which costs about 2.5 s (see
  [Interruptions and noise](#interruptions-and-noise)). Talking over "please hold"
  didn't interrupt it.
- **A number read with 0.6 s pauses** stayed one turn; Riley answered 2.9 to 3.2 s
  after the caller stopped, about a second more than an ordinary turn.
- **Scripted text calls:** a cancellation and a reschedule (each after the code
  check), three wrong codes leading to a message, a booking, a transfer and an
  emergency all went as designed. The median tool turn started speaking 0.9 to
  1.7 s after the caller's turn. Free-tier Gemini was better than on 2026-12-08:
  3 of 34 turns ended in the apology. In one call two apologies came in a row,
  and Riley handed over to a person as designed.

**Groq** (2026-12-09, 11:59 to 13:33 UTC, free tier; scripted text calls and
spoken calls):

- **`openai/gpt-oss-120b` is the only model here that handled the tools well.**
  At Groq's default reasoning effort it completed bookings and cancellations, but
  in one live call it spent 3.0 s of a 3.7 s wait thinking. At `low`, it answered
  in 0.5 to 0.9 s on most turns when not rate-limited (0.18 s of thinking before a
  transfer),
  so `low` is the default for GPT-OSS. `openai/gpt-oss-20b` invented a phone number,
  reordered a confirmation code, and picked the wrong tool. `qwen/qwen3.8-27b`
  spoke its reasoning ("Thinking:") and didn't call the transfer tool.
- **The free tier doesn't last a day of calls.** A booking call is about 10 LLM
  requests of 2,000 to 3,000 tokens each. `gpt-oss-120b`'s limit was 200,000
  tokens a day, so about 7 or 8 calls, and within a call the per-minute limit
  throttled requests: the client waited out 429s silently, and first words took
  10 to 30 s on several turns. Once the daily limit was reached, every request
  failed: Riley apologized, then handed over to a person.
- **Turn-taking doesn't depend on the LLM,** so the silence and pause numbers
  above hold on Groq too. A spoken transfer on Groq started "please hold" 6.4 s
  after the caller stopped, including the 2.5 s for the trailing "please".

The conclusion for now: free tiers are fine for building and testing the bot's
logic, but not for dependable real-time calls. Cartesia fixes the voice. The LLM is
the remaining weak point, and it is swappable by config: a paid Gemini or Groq key,
or another provider (see [Providers](#providers-bring-your-own-key)).

## Roadmap

- **Phase 0: answering questions (done).** Business facts, voice rules, a Gemini
  retry layer, and a choice of providers.
- **Phase 1: booking (done).** Book, reschedule and cancel against a SQLite
  calendar, with holds and capacity checked inside one transaction, so two callers
  can never get the same place. The conversation runs as a Pipecat Flow. See
  [Booking](#booking).
- **Phase 2: real-call behavior (done).** Prompts on silence and a polite
  hang-up, recovery after noise, turn-taking that waits while a caller reads out a
  phone number, a code check before any change, and a transfer to a person behind
  uninterruptible "please hold" speech. See [Real-call behavior](#real-call-behavior).
- **Phase 3: phone (next).** A real number through Twilio, with the same call
  wiring; the transfer then dials the on-call number.
- **Phase 4: reliability (in progress).** A fallback LLM provider that takes over
  mid-call when the main one fails (done; see [When the LLM fails](#when-the-llm-fails)).
  Scripted and simulated-caller evals in CI, call logs with per-turn latency, and
  a demo recording.

## Development

```
uv run pytest
uv run ruff check
uv run ruff format --check
```

The tests need no keys. The race tests take about 40 seconds of the run, and the
real-call tests (timed speech) about 90; to skip them while iterating, add
`--deselect tests/test_calendar_race.py --deselect tests/test_real_call.py`.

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
- **Hosted services** (Gemini, Groq, Deepgram, OpenAI, Anthropic, Cartesia,
  ElevenLabs, and any server you point `openai-compatible` at) are used through
  your own API keys and are subject to their providers' terms.

## License

[MIT](LICENSE)
