"""The call as a Pipecat Flow: a node per step, each with only the tools it needs.

With one big prompt and every tool at once, an LLM can skip steps: confirm a
booking before it has the address, or cancel on a misheard "yes". So the call
is split into nodes. Each node has a short task and only the tools that make
sense at that step, and the code, not the model, decides where each tool
leads::

    triage ─┬─ start_booking ──► issue ─► contact ─► offer ─► read back ─► wrap up
            │                                  (hold_slot)   (confirm_booking)
            ├─ manage_booking ─► find ─► verify code ─► existing ─┬─ cancel ─► confirm
            │                              │                      └─ move ─► offer ─► read back
            │                              └─ no code / 3 wrong ─► take message
            ├─ take_message ───► callback ─► wrap up
            └─ end_call ───────► goodbye (hang up)

    from any node: transfer_to_human, report_emergency ─► transfer (hang up)

``confirm_booking`` exists only in the read-back node, which the call reaches
only after the caller's details are recorded and a window is held. The model
still runs each step in its own words, so "actually, make it Wednesday" works.

Never trust the model's arguments. Every handler validates what it is given:
the window must be a real, bookable one; a phone number must have ten digits;
a confirmation code must be the one of the booking being changed. Hold ids,
and the codes of bookings the caller looks up, never pass through the model:
they stay in the flow's state.

These are fast database calls, so the bot waits for each result before it
speaks. They are not cancelled when the caller talks over the bot, so a
booking is never left half-written.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import date, datetime
from typing import Any

from loguru import logger
from pipecat.flows import NO_RESPONSE, FlowArgs, FlowManager, FlowsFunctionSchema, NodeConfig

from receptionist.booking.speech import (
    day_said,
    needs_spelling,
    normalize_phone,
    normalize_spoken_code,
    say_day,
    say_phone,
    say_window,
    spell_code,
    spell_word,
    spoken_digits,
    surname,
)
from receptionist.business import Business
from receptionist.calendar import (
    AppointmentNotFound,
    AsyncCalendar,
    CalendarError,
    Details,
    HoldExpired,
    HoldNotFound,
    OpenSlot,
    Slot,
    SlotTaken,
    SlotUnavailable,
)
from receptionist.ending import CallEnd
from receptionist.prompts import build_system_prompt
from receptionist.turns import DETAIL_STEP

ANYTHING_ELSE = "Is there anything else I can help with?"

TEXT_LIMITS = {"name": 60, "address": 120, "issue": 120, "reason": 200}

# Callers can't hold a list in their head: offer two or three windows at most.
MAX_OPTIONS = 3
PARTS_OF_DAY = ("morning", "afternoon", "any")

# Said when a caller has used up their tries at the confirmation code.
NO_MORE_TRIES = (
    "I'm sorry, I can't match that code, so I can't change the visit on this call. I can "
    "take a message, and the office will call you back. What's your name?"
)
NO_CODE = (
    "No problem. I can't change a visit without its code, but I can take a message, and "
    "the office will call you back. What's your name?"
)

# What the model is told to ask for next, per missing detail.
_ASK_FOR = {
    "name": "their full name",
    "phone": "their phone number",
    "address": "the address of the visit",
    "reason": "what the message is about",
}
# How a kind person at a front desk asks for each. Without an example, a model
# asks like a form: "Could you provide your phone number, please?"
_ASK_LIKE = {
    "name": "Who am I speaking with?",
    "phone": "What's the best number to reach you?",
    "address": "And what's the address, including the town?",
    "reason": "What would you like me to pass on?",
}

# _phone's answer when the caller hasn't finished saying the number.
INCOMPLETE = "incomplete"

Result = dict[str, Any]
Handler = Callable[[FlowArgs, FlowManager], Awaitable[tuple[Result, NodeConfig | None]]]


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):  # content parts
        return " ".join(str(part.get("text", "")) for part in content)
    return str(content)


def _task(text: str) -> list[dict[str, str]]:
    return [{"role": "developer", "content": text}]


def _nullable_optionals(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    """Let every optional string parameter be null too.

    GPT-OSS on Groq sends null for a parameter it has no value for, and Groq
    checks tool calls against the schema on its side: a null where only a
    string is allowed fails the whole request (live: record_contact_details
    with ``"name": null``). An enum can't hold null, so its values move into
    the description; the handlers check them anyway. Pipecat turns the
    ``["string", "null"]`` type into the ``anyOf`` that Gemini accepts.
    """
    result = {}
    for name, prop in properties.items():
        if name not in required and prop.get("type") == "string":
            prop = {**prop, "type": ["string", "null"]}
            if values := prop.pop("enum", None):
                choices = f"One of: {', '.join(values)}."
                prop["description"] = f"{prop.get('description', '')} {choices}".strip()
        result[name] = prop
    return result


def _letters_and_digits(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def _letters_and_digits_words(text: str) -> list[str]:
    return "".join(ch if ch.isalnum() else " " for ch in text.lower()).split()


_STREET_WORDS = {"street": "st", "avenue": "ave", "road": "rd", "drive": "dr", "lane": "ln"}


def _street(text: str) -> str:
    """A street line in a comparable form: "2140 Larch Street" and "2140 larch st" match."""
    words = "".join(ch if ch.isalnum() else " " for ch in text.lower()).split()
    return " ".join(_STREET_WORDS.get(w, w) for w in words)


def _text(args: FlowArgs, key: str, limit: int = 200) -> str:
    """A free-text argument, stripped and capped. Missing or not a string gives "".

    Braces are dropped, so a name or an address can't read as a Flows
    placeholder when it is put into a node's text, and isn't spoken with
    braces either. ``literal`` covers text that arrives any other way.
    """
    value = args.get(key)
    if not isinstance(value, str):
        return ""
    return value.replace("{", "").replace("}", "").strip()[:limit]


class BookingFlow:
    """The nodes of one call and the handlers behind their tools.

    One instance per call: it carries the call's id, which every hold is
    placed under, so a hold can only ever be confirmed by the call that
    placed it.
    """

    def __init__(
        self,
        business: Business,
        calendar: AsyncCalendar,
        call_id: str,
        call_end: CallEnd | None = None,
    ) -> None:
        self.business = business
        self.calendar = calendar
        self.call_id = call_id
        # Ends the call (a goodbye, a transfer) and mutes the caller meanwhile.
        self.call_end = call_end or CallEnd()
        # The flow manager's state, once a handler has run. See "State" below.
        self._state: dict[str, Any] = {}
        # Saving handlers run one at a time, and each saves at most once; see _once.
        self._saving = asyncio.Lock()
        self._saved: dict[str, tuple[Result, NodeConfig | None]] = {}
        # Caller turns in a row that Riley couldn't handle; see "Failures" below.
        self.failed_turns = 0
        self._this_turn_failed = False
        # Whether the model's current reply had words in it, besides its tool
        # calls. Set by call.py as the LLM pushes them; see _stay.
        self.model_spoke = False

    # --- Shared helpers ------------------------------------------------------

    def _now(self) -> datetime:
        return self.calendar.now()

    def _today(self) -> date:
        return self.calendar.schedule.today(self._now())

    def _say(self, slot: Slot) -> str:
        return say_window(slot, self._today())

    def _option(self, open_slot: OpenSlot) -> Result:
        return {"slot_id": open_slot.slot.key, "say": self._say(open_slot.slot)}

    def _tool(
        self,
        name: str,
        description: str,
        handler: Handler,
        properties: dict[str, Any] | None = None,
        required: list[str] | None = None,
        *,
        counts_failures: bool = True,
    ) -> FlowsFunctionSchema:
        """A tool for the model. Its errors count as Riley failing the caller.

        ``counts_failures=False`` is for a tool whose errors have a limit of
        their own: a wrong confirmation code gets three tries.
        """
        if counts_failures:
            handler = self._counting_failures(handler)
        return FlowsFunctionSchema(
            name=name,
            description=description,
            properties=_nullable_optionals(properties or {}, required or []),
            required=required or [],
            handler=handler,
        )

    def _node(
        self,
        name: str,
        task: str,
        functions: list[FlowsFunctionSchema],
        *,
        respond_immediately: bool = True,
        say: str | None = None,
        details: bool = False,
    ) -> NodeConfig:
        """A node with the receptionist's role and the date as of now.

        The role goes in as the system instruction on every node, so the date
        in it stays current and every node sees the business facts.

        ``details=True`` marks a step where the caller gives a phone number, an
        address or a code: the bot waits out longer pauses there before it
        takes the caller's turn as finished (see ``receptionist/turns.py``).
        """
        # Don't set render_placeholders: this text holds what callers said, and
        # Flows would then fill any {{ key }} in it from flow_manager.state.
        # Left off (the default since Pipecat 1.19), it is sent as written.
        node = NodeConfig(
            name=name,
            role_message=build_system_prompt(self.business, self._now()),
            task_messages=_task(task),
            functions=functions,
            respond_immediately=respond_immediately,
            metadata={DETAIL_STEP: details},
        )
        if say:
            # Spoken as fixed text on entering the node, before (or instead
            # of) anything the LLM says. It still goes into the context.
            node["pre_actions"] = [{"type": "tts_say", "text": say}]
        return node

    def _spoken_node(
        self,
        name: str,
        said: str,
        task: str,
        functions: list[FlowsFunctionSchema],
        *,
        details: bool = False,
    ) -> NodeConfig:
        """A node that opens with fixed words, then lets the LLM handle the answer.

        Used where the caller must hear exactly this before answering: the
        read-back before a booking, the question before a cancellation or a
        move, and the outcome once a change is saved. If the LLM were asked to
        say it, a failed request would leave the caller hearing "could you say
        that once more?" instead, and a later "yes" would answer a question they
        never heard. Fixed words also save an LLM request on the turn.
        """
        return self._node(
            name,
            f'You just said to the caller: "{said}" {task}',
            functions,
            respond_immediately=False,
            say=said,
            details=details,
        )

    def _ending_node(self, name: str, lines: list[str], reason: str) -> NodeConfig:
        """The last node of a call: say ``lines`` in full, then hang up.

        The words are queued by a "function" action, which Flows runs once
        the node's context has gone through the pipeline, so they come after
        anything already queued. ``CallEnd`` mutes the caller and makes the
        words uninterruptible; see ``receptionist/ending.py``.
        """
        node = self._node(
            name,
            "The call is ending and the caller has heard the last words. Say nothing more.",
            [],
            respond_immediately=False,
        )
        node["pre_actions"] = [
            {"type": "function", "handler": self._end_call, "lines": lines, "reason": reason}
        ]
        return node

    async def _end_call(self, action: dict[str, Any], fm: FlowManager) -> None:
        await self.call_end.end(fm.worker, action["lines"], action["reason"])

    def global_functions(self) -> list[FlowsFunctionSchema]:
        """Tools in every node: a caller can ask for a person, or have an emergency, any time."""
        tools = [
            self._tool(
                "transfer_to_human",
                "Transfer the call to a person on the team. Call this when the caller asks "
                "for a person (a human, a plumber, the office, someone else), or when you "
                "have tried twice and still can't help.",
                self.transfer_to_human,
                {
                    "reason": {
                        "type": "string",
                        "description": "What the caller needs, in a few words, for the person "
                        "taking the call.",
                    }
                },
                ["reason"],
            )
        ]
        if self.business.emergency.available:
            tools.append(
                self._tool(
                    "report_emergency",
                    "The caller describes an emergency from the business's emergency list "
                    "(for example a burst pipe that won't shut off, or sewage backing up). "
                    "Call this at once, whatever else is going on. It gives the safety "
                    "advice and transfers the caller to the on-call team.",
                    self.report_emergency,
                    {"what": {"type": "string", "description": "The emergency in a few words."}},
                )
            )
        return tools

    # --- Nodes -----------------------------------------------------------------

    def _menu(self) -> list[FlowsFunctionSchema]:
        """What a caller can start from triage, and again from wrap-up."""
        return [
            self._tool(
                "start_booking",
                "The caller wants a plumber to visit: book a new appointment.",
                self.start_booking,
                {
                    "issue": {
                        "type": "string",
                        "description": "The problem in a few words, if the caller already said "
                        "it, such as 'leaking kitchen faucet'. Leave out if unknown.",
                    }
                },
            ),
            self._tool(
                "manage_booking",
                "The caller wants to check, reschedule, move or cancel a visit they already "
                "booked.",
                self.manage_booking,
            ),
            self._tool(
                "take_message",
                "The caller wants a callback, or asks for something you can't help with.",
                self.take_message,
            ),
            self._tool(
                "end_call",
                "The caller has nothing else and is saying goodbye: say goodbye and hang up.",
                self.end_call,
            ),
        ]

    def triage_node(self) -> NodeConfig:
        """The first node. The greeting has already been spoken, so it waits for the caller."""
        return self._node(
            "triage",
            "Find out what the caller needs. Answer questions about the business from the "
            "facts. To book a visit, call start_booking. To check, change or cancel an "
            "existing visit, call manage_booking. For a callback or anything you can't help "
            "with, call take_message. When the caller is done, call end_call.",
            self._menu(),
            respond_immediately=False,
        )

    def wrap_up_node(self, outcome: str = "", *, announce: str | None = None) -> NodeConfig:
        """The end of a task: tell the caller how it went, then offer more help.

        A saved change (a booking, a move, a cancellation, a callback) is
        ``announce``d in fixed words; see ``_spoken_node``.
        """
        if announce:
            return self._spoken_node(
                "wrap_up",
                f"{announce} {ANYTHING_ELSE}",
                "Don't repeat it unless they ask. If they need anything else, use the tools as "
                "in the rest of the call. If not, call end_call.",
                self._menu(),
            )
        return self._node(
            "wrap_up",
            f"{outcome} Then ask if there is anything else. If there is, use the tools as "
            "in the rest of the call. If not, call end_call.",
            self._menu(),
        )

    def issue_node(self) -> NodeConfig:
        return self._node(
            "booking_issue",
            "Ask what the problem is, in one short question. When the caller has described "
            "it, call record_issue with a few-word summary.",
            [
                self._tool(
                    "record_issue",
                    "Record what the visit is for.",
                    self.record_issue,
                    {"issue": {"type": "string", "description": "The problem in a few words."}},
                    ["issue"],
                )
            ],
        )

    def contact_node(self) -> NodeConfig:
        return self._node(
            "booking_contact",
            "Get the caller's full name, best phone number, and the address of the visit, "
            "asking for one at a time. Each time the caller gives one or more of them, call "
            "record_contact_details with what they gave; then ask only for its ask_next, in "
            "one short question, much like its for_example. "
            "Talk like a kind person at a front desk, not like a form. If this is your first "
            "question, start with a few caring words about their problem: \"Oh no, I'm sorry to "
            "hear that. Let's get someone out to you. Who am I speaking with?\" "
            "If it reports a problem with a detail, ask for that detail again. Never read a "
            "phone number back until record_contact_details has accepted all of it.",
            [
                self._tool(
                    "record_contact_details",
                    "Record who the visit is for and where.",
                    self.record_contact_details,
                    {
                        "name": {"type": "string", "description": "Full name, if given."},
                        "phone": {
                            "type": "string",
                            "description": "Phone number digits, if given, even if only part.",
                        },
                        "address": {
                            "type": "string",
                            "description": "Street address and town of the visit, if given.",
                        },
                    },
                )
            ],
            details=True,
        )

    def _availability_functions(self) -> list[FlowsFunctionSchema]:
        return [
            self._tool(
                "check_availability",
                "Find open arrival windows. Returns up to three, each with a slot_id and the "
                "words to say it.",
                self.check_availability,
                {
                    "date": {
                        "type": "string",
                        "description": "The day the caller asked for, as YYYY-MM-DD. Leave out "
                        "for the earliest openings.",
                    },
                    "part_of_day": {
                        "type": "string",
                        "enum": list(PARTS_OF_DAY),
                        "description": "If the caller prefers mornings or afternoons.",
                    },
                },
            ),
            self._tool(
                "hold_slot",
                "Reserve the window the caller picked, while you read the details back.",
                self.hold_slot,
                {
                    "slot_id": {
                        "type": "string",
                        "description": "The slot_id of a window check_availability returned.",
                    }
                },
                ["slot_id"],
            ),
        ]

    def offer_node(self, reason: str = "") -> NodeConfig:
        moving = self._is_rescheduling()
        intro = "The caller wants to move their visit. " if moving else ""
        return self._node(
            "offer_slots",
            f"{reason}{intro}Ask which day suits the caller, unless they already said. Call "
            "check_availability, then offer the windows it returns in one short sentence, the "
            'way a person would: "Good news, I have tomorrow between 8 and 10, or between 10 '
            'and noon. Which works better?" '
            "When the caller picks one, call hold_slot with its slot_id.",
            self._availability_functions(),
        )

    def _spoken_name(self, booking: dict[str, str]) -> str:
        """The name for the read-back, with an unusual or corrected surname spelled out.

        "Dana Whitfield, spelled W, H, I, T, F, I, E, L, D." Speech-to-text gets
        uncommon names wrong (a live call heard "Wheatfield"), and the caller
        only notices if they hear the letters. A common surname such as Smith
        isn't spelled, which keeps the read-back short.
        """
        name = booking["name"]
        last = surname(name)
        if booking.get("name_corrected") or needs_spelling(last):
            return f"{name}, spelled {spell_word(last)}"
        return name

    def read_back_node(self) -> NodeConfig:
        booking, hold = self._booking(), self._hold()
        return self._spoken_node(
            "read_back",
            f"Let me read that back. {self._spoken_name(booking)}. Phone "
            f"{booking['phone_spoken']}, at {booking['address']}, for "
            f"{booking.get('issue', 'a visit')}, {hold['window']}. Is that all correct?",
            "Only when the caller clearly says it is all correct, call confirm_booking; if "
            "the answer is unclear, ask again. If a detail is wrong, call correct_details "
            "with the corrected detail. If they want another time, call choose_different_time.",
            [
                self._tool(
                    "confirm_booking",
                    "The caller confirmed the details read back: book the visit.",
                    self.confirm_booking,
                ),
                self._tool(
                    "correct_details",
                    "Change a detail the caller corrected. Pass only what changed.",
                    self.correct_details,
                    {
                        "name": {"type": "string"},
                        "phone": {"type": "string"},
                        "address": {"type": "string"},
                        "issue": {"type": "string"},
                    },
                ),
                self._different_time_function(),
            ],
        )

    def _different_time_function(self) -> FlowsFunctionSchema:
        return self._tool(
            "choose_different_time",
            "The caller wants a different window.",
            self.choose_different_time,
        )

    def find_node(self) -> NodeConfig:
        return self._node(
            "find_booking",
            "Ask for the phone number the visit was booked under, then call find_booking. "
            "If nothing is found, read the number back and ask the caller to check it.",
            [
                self._tool(
                    "find_booking",
                    "Look up upcoming visits booked under a phone number.",
                    self.find_booking,
                    {"phone": {"type": "string", "description": "Phone number, all digits."}},
                    ["phone"],
                )
            ],
            details=True,
        )

    def verify_node(self) -> NodeConfig:
        """Ask for the confirmation code before saying anything about the visit.

        Anyone can know a customer's phone number. The code was only ever
        told to whoever booked, so it is what shows the caller may change the
        visit. Until it matches, Riley doesn't read out the visit's name or
        time either, and the codes stay out of the model's prompt.
        """
        count = len(self._state.get("found", {}))
        found = "a visit" if count == 1 else f"{count} visits"
        return self._spoken_node(
            "verify_code",
            f"I found {found} booked under that number. To make changes, I need the "
            "confirmation code: the four letters and numbers we gave you when you booked. "
            "What is it?",
            "When the caller says the code, call verify_code with it as they said it, letters "
            "and digits (for example 'K as in kilo, 7, P, 3'). If verify_code says it doesn't "
            "match, read back what it heard and ask the caller to check. If the caller doesn't "
            "have the code, or would rather not give it, call no_code.",
            [
                self._tool(
                    "verify_code",
                    "Check the confirmation code the caller said.",
                    self.verify_code,
                    {"code": {"type": "string", "description": "The code as the caller said it."}},
                    ["code"],
                    counts_failures=False,
                ),
                self._tool(
                    "no_code",
                    "The caller doesn't have the code: offer to take a message instead.",
                    self.no_code,
                ),
            ],
            details=True,
        )

    def existing_node(self) -> NodeConfig:
        selected = self._selected()
        return self._spoken_node(
            "existing_booking",
            f"Thanks, that matches. Your visit is {selected['window']}, for "
            f"{selected['name']}. Would you like to move it, or cancel it?",
            "To cancel it, call start_cancellation; to move it, call start_reschedule. If "
            "the caller only wanted to check it, call keep_booking.",
            [
                self._tool(
                    "start_cancellation",
                    "The caller wants to cancel this visit. Asks them to confirm first.",
                    self.start_cancellation,
                ),
                self._tool(
                    "start_reschedule",
                    "The caller wants to move this visit to another window.",
                    self.start_reschedule,
                ),
                self._keep_booking_function(),
            ],
        )

    def _keep_booking_function(self) -> FlowsFunctionSchema:
        return self._tool("keep_booking", "The caller wants to keep the visit.", self.keep_booking)

    def confirm_cancel_node(self) -> NodeConfig:
        selected = self._selected()
        return self._spoken_node(
            "confirm_cancellation",
            f"Just to confirm, you'd like to cancel your visit {selected['window']}?",
            "If the caller clearly says yes, call confirm_cancellation. If not, call keep_booking.",
            [
                self._tool(
                    "confirm_cancellation",
                    "The caller confirmed: cancel the visit.",
                    self.confirm_cancellation,
                ),
                self._keep_booking_function(),
            ],
        )

    def reschedule_read_back_node(self) -> NodeConfig:
        selected, hold = self._selected(), self._hold()
        return self._spoken_node(
            "confirm_reschedule",
            f"Just to confirm, move your visit from {selected['window']} to {hold['window']}?",
            "If the caller clearly says yes, call confirm_reschedule. If they want another "
            "time, call choose_different_time. If they'd rather keep the visit as it was, call "
            "keep_booking.",
            [
                self._tool(
                    "confirm_reschedule",
                    "The caller confirmed: move the visit.",
                    self.confirm_reschedule,
                ),
                self._different_time_function(),
                self._keep_booking_function(),
            ],
        )

    def callback_node(self, said: str | None = None) -> NodeConfig:
        """Take a message for a callback. ``said`` opens it with fixed words."""
        task = (
            "Take a message: get the caller's name, phone number, and what it is about, one "
            "at a time, and their address or town if it matters. Each time the caller gives "
            "one or more of them, call record_callback with what they gave; then ask only for "
            "its ask_next, in one short question. Never read a phone number back until it is "
            "accepted."
        )
        functions = [
            self._tool(
                "record_callback",
                "Record the callback request for the office.",
                self.record_callback,
                {
                    "name": {"type": "string", "description": "Name, if given."},
                    "phone": {
                        "type": "string",
                        "description": "Phone number digits, if given, even if only part.",
                    },
                    "address": {"type": "string", "description": "Address or town, if given."},
                    "reason": {"type": "string", "description": "What it is about, if given."},
                },
            )
        ]
        if said:
            return self._spoken_node("take_message", said, task, functions, details=True)
        return self._node("take_message", task, functions, details=True)

    def transfer_node(self, *, emergency: bool = False) -> NodeConfig:
        """Hand the caller to a person: protected "please hold" words, then hang up.

        On a phone line (phase 3), the call would be connected to the on-call
        number here. The browser has nobody to connect to, so Riley says what
        would happen and the call ends.
        """
        transfer = self.business.calls.transfer
        lines = [transfer.hold_message, transfer.demo_message]
        if emergency and self.business.emergency.caller_safety:
            lines.insert(0, " ".join(self.business.emergency.caller_safety.split()))
        return self._ending_node("transfer", lines, "transfer")

    def goodbye_node(self) -> NodeConfig:
        return self._ending_node("goodbye", [self.business.calls.goodbye], "goodbye")

    # --- State -------------------------------------------------------------------
    #
    # What the call has collected lives in flow_manager.state, set by the
    # handlers below. The nodes read it when they are built, so a node's task
    # can say exactly what to read back.

    def _bind(self, flow_manager: FlowManager) -> None:
        self._state = flow_manager.state

    def _booking(self) -> dict[str, str]:
        return self._state.setdefault("booking", {})

    def _hold(self) -> dict[str, Any]:
        return self._state["hold"]

    def _selected(self) -> dict[str, Any]:
        return self._state["found"][self._state["selected"]]

    def _is_rescheduling(self) -> bool:
        return self._state.get("mode") == "reschedule"

    # --- Failures ------------------------------------------------------------------
    #
    # If Riley can't handle what the caller says twice in a row, a person
    # should. A caller turn fails when a tool rejects what the model passed
    # (a phone number without ten digits, a window that wasn't offered) or
    # when every model attempt failed and the caller heard the apology. The
    # count is per caller turn: a turn with a rejected tool call and then a
    # re-ask counts once, and a turn that goes fine starts the count over.

    def caller_turn(self) -> None:
        """Call at the end of each caller turn that had words in it."""
        if not self._this_turn_failed:
            self.failed_turns = 0
        self._this_turn_failed = False

    def note_failure(self, what: str) -> bool:
        """Count a failure in this turn. True if it's time to hand over to a person."""
        if not self._this_turn_failed:
            self._this_turn_failed = True
            self.failed_turns += 1
            logger.info(f"Failed caller turn {self.failed_turns} in a row: {what}")
        limit = self.business.calls.transfer.after_failed_turns
        return bool(limit) and self.failed_turns >= limit and not self.call_end.ending

    def _counting_failures(self, handler: Handler) -> Handler:
        async def run(args: FlowArgs, fm: FlowManager) -> tuple[Result, NodeConfig | None]:
            result, node = await handler(args, fm)
            if node is None and "error" in result and self.note_failure(str(result["error"])):
                node = await self.transfer(fm, f"couldn't help: {result['error']}")
                return {"status": "transferring"}, node
            return result, node

        return run

    async def transfer(self, fm: FlowManager, reason: str, *, emergency=False) -> NodeConfig:
        """Record why the caller is handed over, free any held window, and return the node."""
        self._bind(fm)
        # A window this call was holding goes back at once: nobody will confirm it.
        await self.calendar.release(self.call_id)
        self._state.pop("hold", None)
        number = self.business.calls.transfer.number
        self._state["transfer"] = {"reason": reason, "to": number}
        # What the person taking the call would be told. Phase 3 can say it
        # to them, or text it, before the caller is connected.
        booking = self._booking()
        known = ", ".join(f"{k} {booking[k]}" for k in ("name", "phone", "address") if k in booking)
        logger.info(f"Transferring to {number}: {reason}. Known so far: {known or 'nothing'}")
        return self.transfer_node(emergency=emergency)

    # --- Handlers: triage --------------------------------------------------------

    async def start_booking(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        self._state["mode"] = "new"
        issue = _text(args, "issue")
        if issue:
            self._booking()["issue"] = issue
            return {"status": "booking started", "issue": issue}, self.contact_node()
        return {"status": "booking started"}, self.issue_node()

    async def manage_booking(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        if self._code_attempts_left() <= 0:
            # This call has used up its tries: a new search doesn't give more.
            return {"status": "taking a message"}, self.callback_node(NO_MORE_TRIES)
        return {"status": "looking up a booking"}, self.find_node()

    async def take_message(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        return {"status": "taking a message"}, self.callback_node()

    async def end_call(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        await self.calendar.release(self.call_id)
        return {"status": "ending the call"}, self.goodbye_node()

    async def transfer_to_human(self, args: FlowArgs, fm: FlowManager):
        reason = _text(args, "reason", TEXT_LIMITS["reason"]) or "the caller asked for a person"
        return {"status": "transferring"}, await self.transfer(fm, reason)

    async def report_emergency(self, args: FlowArgs, fm: FlowManager):
        what = _text(args, "what", TEXT_LIMITS["reason"]) or "not described"
        node = await self.transfer(fm, f"emergency: {what}", emergency=True)
        return {"status": "transferring"}, node

    # --- Handlers: a new booking -------------------------------------------------

    async def record_issue(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        issue = _text(args, "issue")
        if not issue:
            return {"error": "The issue is empty. Ask what the problem is."}, None
        self._booking()["issue"] = issue
        return {"status": "recorded"}, self.contact_node()

    def _caller_said(self, fm: FlowManager) -> str:
        """Everything the caller has said in this call, as one string."""
        said = []
        for message in fm.get_current_context():
            if isinstance(message, dict) and message.get("role") == "user":
                said.append(_message_text(message))
        return " ".join(said)

    def caller_gave_number(self, digits: str, fm: FlowManager) -> bool:
        """Whether the caller has said these digits, in this order."""
        return digits in spoken_digits(self._caller_said(fm))

    def _just_said(self, fm: FlowManager) -> str:
        """What the caller said last, since anyone else spoke or a tool ran."""
        lines: list[str] = []
        for message in reversed(fm.get_current_context()):
            if isinstance(message, dict) and message.get("role") == "user":
                lines.append(_message_text(message))
            elif lines:
                break
        return " ".join(reversed(lines))

    def _phone(self, raw: str, fm: FlowManager) -> tuple[str | None, str | None]:
        """A phone number the model passed, checked against what the caller said.

        Returns the ten digits, or a problem to tell the model, or
        ``(None, INCOMPLETE)`` while the caller is still saying it.

        Callers pause mid-number, and a number can arrive over several turns.
        A model then passes part of it ("555 666 111"); live, it even read
        that part back and asked for "one more digit". So part of a number is
        kept, and the next part is added to it ("1" completes it), or the
        model may pass the whole number. A caller who picks up again often
        repeats the last group ("555 014" ... "014 2233"), so the parts are
        joined on their overlap. If they still don't add up, the last ten
        digits the caller said, across their turns, are tried.

        The digits must appear, in order, in what the caller said (turns
        joined), or for a number joined from parts, each part must. This
        catches a model that fills in a number the caller never gave: in a
        live test, a model given only a name filled in the business's own
        phone number and address from its prompt.

        When the caller's last words hold exactly one whole number, that is
        the number, whatever the model passed. A model can slip while copying
        digits: live, "5 5 5 0 1 4 two two three three" came through as
        "55501422333", and the caller was asked for a number they had given.
        """
        digits = spoken_digits(raw)
        phone = normalize_phone(self._just_said(fm)) or normalize_phone(raw)
        parts = [phone] if phone else []
        if phone is None and 0 < len(digits) < 10:
            kept = self._state.get("phone_so_far", "")
            joined = kept + digits
            overlap = max(
                (k for k in range(1, min(len(kept), len(digits)) + 1) if kept.endswith(digits[:k])),
                default=0,
            )
            said = spoken_digits(self._caller_said(fm))
            if digits not in said:
                # Made up: live, a model asked for the number and answered
                # itself. Keeping it would spoil the real one.
                return None, INCOMPLETE
            if len(joined) == 10:
                phone, parts = joined, [kept, digits]
            elif len(kept) + len(digits) - overlap == 10:
                phone, parts = kept + digits[overlap:], [kept, digits]
            elif len(joined) > 10 and len(said) >= 10 and said.endswith(digits):
                phone = said[-10:]
                parts = [phone]
            else:
                self._state["phone_so_far"] = joined if len(joined) < 10 else digits
                return None, INCOMPLETE
        if phone is None:
            return None, f"the phone number '{raw}' doesn't have ten digits; ask for it again"
        self._state.pop("phone_so_far", None)
        if phone == normalize_phone(self.business.phone):
            return None, "that is this business's own number, not the caller's; ask for theirs"
        said = spoken_digits(self._caller_said(fm))
        if not all(part in said for part in parts if part):
            return None, (
                "the caller hasn't said that phone number. Never fill in a detail the caller "
                "didn't give; ask for their phone number"
            )
        return phone, None

    def _is_business_address(self, address: str) -> bool:
        """Whether an address is the business's own: the same street, and no other town."""
        if not address:
            return False
        business_parts = self.business.address.split(",")
        parts = address.split(",")
        if _street(parts[0]) != _street(business_parts[0]):
            return False
        towns = [_letters_and_digits(t) for t in self.business.service_area.towns]
        named = [t for t in towns if t in _letters_and_digits(",".join(parts[1:]))]
        home = _letters_and_digits(business_parts[-1])
        return not named or home in named

    def _with_town(self, address: str, fm: FlowManager) -> str:
        """An address with its town, if the caller just named one and the model left it out."""

        def named(text: str) -> list[str]:
            text = _letters_and_digits(text)
            return [
                town
                for town in self.business.service_area.towns
                if _letters_and_digits(town) in text
            ]

        towns = named(self._just_said(fm))
        if len(towns) != 1 or named(address):
            return address
        return f"{address.rstrip(' ,.')}, {towns[0]}"

    def _address_said(self, address: str, fm: FlowManager) -> bool:
        """Whether the caller said at least one word of an address (numbers aside).

        A looser check than for phone numbers: the model may write "Twelve
        Alder Way" as "12 Alder Way, Elm Grove", but a street or town name
        the caller never said is made up. Seen live: with no address given,
        the model recorded the business's own town for a message.
        """
        said = set(_letters_and_digits_words(self._caller_said(fm)))
        words = [w for w in _letters_and_digits_words(address) if not w.isdigit() and len(w) > 2]
        return any(w in said for w in words)

    def _validated_details(
        self, args: FlowArgs, fm: FlowManager, *, address_required: bool
    ) -> tuple[dict, list[str]]:
        """Clean up and check the details the model passed. Returns them and any problems.

        Only what the model passed is checked; the callers work out what is
        still missing. ``details["phone"]`` is INCOMPLETE while the caller is
        still saying the number.
        """
        details: dict[str, str] = {}
        problems: list[str] = []
        for key in ("name", "address", "issue"):
            # Short caps: these words end up in later prompts (a booking found
            # by phone is read back), so a long "name" can't smuggle in orders.
            if value := _text(args, key, TEXT_LIMITS[key]):
                details[key] = value
        if self._is_business_address(details.get("address", "")):
            del details["address"]
            problems.append(
                "that is this business's own address, not the caller's; ask for the address of "
                "the visit"
            )
        elif "address" in details and not self._address_said(details["address"], fm):
            del details["address"]
            # Where the address is optional (a message), it is just left out.
            if address_required:
                problems.append(
                    "the caller hasn't said that address. Never fill in a detail the caller "
                    "didn't give; ask for the address"
                )
        if "address" in details:
            details["address"] = self._with_town(details["address"], fm)
        if raw_phone := _text(args, "phone"):
            phone, problem = self._phone(raw_phone, fm)
            if problem == INCOMPLETE:
                details["phone"] = INCOMPLETE
            elif phone is None:
                problems.append(problem or "")
            else:
                details["phone"] = phone
                details["phone_spoken"] = say_phone(phone)
        return details, problems

    async def _stay(self, result: Result) -> tuple[Result, Any]:
        """Stay in this step. Let the model speak on the result only if it hasn't yet.

        A model often asks its next question in the same reply as a tool call
        ("And your phone number?" plus record_contact_details with just the
        name). Running it again on the result made it ask a second question
        straight after the first; live, a caller heard "…your phone number,
        digit by digit?" and "Could you give me the address of the
        property?" back to back. So when the reply already had words, the
        result is added to the context without a new reply (Flows'
        NO_RESPONSE). When it didn't, the model answers the result as usual.

        The words of the reply are still playing when the tool returns (a few
        milliseconds), so the end of that speech restarts the silence timer;
        Pipecat doesn't restart it on a result that runs no reply
        (https://github.com/pipecat-ai/pipecat/issues/7128).
        """
        return result, (NO_RESPONSE if self.model_spoke else None)

    def _still_needed(self, saved: dict[str, str], needed: tuple[str, ...]) -> Result:
        """What a partial save tells the model: what is still needed, and the one to ask for.

        Naming a single next detail matters: told only "phone and address are
        still needed", GPT-OSS asked for both, and twice, in one reply.
        """
        missing = [k for k in needed if k not in saved]
        result: Result = {"status": "saved", "still_needed": missing}
        if missing:
            result["ask_next"] = _ASK_FOR[missing[0]]
            first_name = saved.get("name", "").split(" ")[0]
            thanks = f"Thanks, {first_name}." if first_name else "Thanks."
            result["for_example"] = f"{thanks} {_ASK_LIKE[missing[0]]}"
        if self._state.get("phone_so_far"):
            result["phone"] = (
                f"incomplete: {len(self._state['phone_so_far'])} digits so far. Don't read it "
                "back; ask only for the rest of the number."
            )
        return result

    async def record_contact_details(self, args: FlowArgs, fm: FlowManager):
        """Save the details given so far, and move on once there are all three.

        The model can call this after each detail, so each question is asked
        once: a missing detail is not an error, just "still needed".
        """
        self._bind(fm)
        details, problems = self._validated_details(args, fm, address_required=True)
        booking = self._booking()
        booking.update({k: v for k, v in details.items() if v != INCOMPLETE})
        if problems:
            return {"error": "; ".join(problems)}, None
        needed = ("name", "phone", "address")
        if any(key not in booking for key in needed):
            return await self._stay(self._still_needed(booking, needed))
        return {"status": "recorded", "phone_digits": booking["phone_spoken"]}, self.offer_node()

    async def check_availability(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        schedule = self.calendar.schedule
        today, last = self._today(), schedule.last_bookable_day(self._now())
        part = _text(args, "part_of_day").lower() or "any"
        if part not in PARTS_OF_DAY:
            part = "any"

        asked: date | None = None
        first_check = not self._state.get("availability_checked")
        self._state["availability_checked"] = True
        if not _text(args, "date") and first_check and not self._is_rescheduling():
            # The caller often names the day at the very start, and by now a
            # model can have forgotten it. Seen in a simulated call: asked for
            # tomorrow morning, it offered today.
            asked = day_said(self._caller_said(fm), today)
            if asked and asked > last:
                asked = None
        elif raw := _text(args, "date"):
            try:
                asked = date.fromisoformat(raw)
            except ValueError:
                return {"error": f"'{raw}' is not a date like 2026-12-09."}, None
            if asked < today:
                return {"error": f"{raw} has passed. Today is {today.isoformat()}."}, None
            if asked > last:
                return {
                    "options": [],
                    "note": f"We only book up to {say_day(last, today)}. Ask for an earlier day.",
                }, None

        first = asked or today
        open_slots = await self.calendar.open_slots(first, (last - first).days + 1)
        open_slots = [o for o in self._offerable(open_slots) if self._fits(o.slot, part)]

        on_day = [o for o in open_slots if asked and o.slot.start.date() == asked]
        options = (on_day or open_slots)[:MAX_OPTIONS]
        result: Result = {"options": [self._option(o) for o in options]}
        if asked and not on_day:
            when = say_day(asked, today) + ("" if part == "any" else f" in the {part}")
            result["note"] = f"Nothing is open {when}. These are the next openings."
        if not options:
            result["note"] = "Nothing is open in the next two weeks. Offer to take a message."
        return result, None

    def _offerable(self, open_slots: list[OpenSlot]) -> list[OpenSlot]:
        """Leave out the window a visit being moved is already in."""
        if not self._is_rescheduling():
            return open_slots
        current = self._selected()["slot_id"]
        return [o for o in open_slots if o.slot.key != current]

    @staticmethod
    def _fits(slot: Slot, part: str) -> bool:
        if part == "morning":
            return slot.start.hour < 12
        if part == "afternoon":
            return slot.start.hour >= 12
        return True

    async def hold_slot(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        if not self._is_rescheduling() and not {"name", "phone", "address"} <= set(self._booking()):
            # Can't happen through the flow, but the model doesn't get to skip steps.
            return {"error": "Contact details are missing."}, self.contact_node()
        try:
            slot = self.calendar.schedule.slot_for_key(_text(args, "slot_id"))
            hold = await self.calendar.hold(slot, self.call_id)
        except SlotTaken:
            # Another caller got there first, between the offer and now.
            nearby = await self.calendar.open_slots(slot.start.date(), 7)
            nearby = [o for o in self._offerable(nearby) if o.slot != slot][:MAX_OPTIONS]
            return {
                "status": "taken",
                "message": "That window has just filled up. Apologize briefly and offer "
                "these instead.",
                "options": [self._option(o) for o in nearby],
            }, None
        except SlotUnavailable as e:
            return {"error": f"{e}. Offer only windows that check_availability returned."}, None
        self._state["hold"] = {"id": hold.id, "slot_id": slot.key, "window": self._say(slot)}
        next_node = (
            self.reschedule_read_back_node() if self._is_rescheduling() else self.read_back_node()
        )
        return {"status": "held", "window": self._say(slot)}, next_node

    async def choose_different_time(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        await self.calendar.release(self.call_id)
        self._state.pop("hold", None)
        return {"status": "released"}, self.offer_node()

    async def correct_details(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        details, problems = self._validated_details(args, fm, address_required=True)
        if details.get("phone") == INCOMPLETE:
            del details["phone"]
            problems.append("that phone number isn't complete; ask for all of it")
        if problems:
            return {"error": "; ".join(problems)}, None
        if not details:
            return {"error": "Nothing to change was given."}, None
        booking = self._booking()
        if "name" in details and details["name"] != booking.get("name"):
            # A name the caller had to correct was misheard once: spell it back.
            details["name_corrected"] = "yes"
        booking.update(details)
        # Re-enter the read-back with the corrected details, so it reads them back.
        return {"status": "updated"}, self.read_back_node()

    async def _hold_again(self) -> bool:
        """Re-take the held window after the hold lapsed. False if it has gone."""
        hold = self._hold()
        try:
            slot = self.calendar.schedule.slot_for_key(hold["slot_id"])
            renewed = await self.calendar.hold(slot, self.call_id)
        except CalendarError:
            return False
        hold["id"] = renewed.id
        return True

    async def _once(self, key: str, save: Callable[[], Awaitable[tuple]]) -> tuple:
        """Run a handler that saves a change at most once per ``key``, one at a time.

        A model sometimes sends the same tool call twice in one response, and
        Pipecat runs the calls of a response in parallel. Without this, the
        second confirm_reschedule would find the visit already moved and tell
        the caller "nothing was moved". Here the second call waits for the
        first and gets the same answer. The key is read on entry, before the
        first call changes any state.
        """
        async with self._saving:
            if key not in self._saved:
                outcome = await save()
                if outcome[0].get("status") not in ("booked", "moved", "cancelled"):
                    return outcome  # nothing saved: a retry may do better
                self._saved[key] = outcome
            return self._saved[key]

    async def confirm_booking(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        hold_id = self._state.get("hold", {}).get("id")
        return await self._once(f"book:{hold_id}", self._confirm_booking)

    async def _confirm_booking(self):
        if "hold" not in self._state:
            return {"error": "No window is held."}, self.offer_node()
        booking = self._booking()
        details = Details(
            name=booking["name"],
            phone=booking["phone"],
            address=booking["address"],
            issue=booking.get("issue", ""),
        )
        try:
            try:
                appointment = await self.calendar.confirm(self._hold()["id"], self.call_id, details)
            except (HoldExpired, HoldNotFound):
                # The read-back ran past the hold. Take the window again if it
                # is still free; this is a new transaction, so still safe.
                if not await self._hold_again():
                    raise
                appointment = await self.calendar.confirm(self._hold()["id"], self.call_id, details)
        except (HoldExpired, HoldNotFound, SlotTaken):
            self._state.pop("hold", None)
            return {"status": "window gone"}, self.offer_node(
                "The window was taken while the details were read back. Apologize briefly. "
            )
        self._state.pop("hold", None)
        window = self._say(appointment.slot)
        self._state["appointment"] = {"code": appointment.confirmation, "window": window}
        logger.info(
            f"Booked {appointment.confirmation} for {window}. "
            "A confirmation text would be sent here (not built yet)."
        )
        return {
            "status": "booked",
            "window": window,
            "confirmation_code": appointment.confirmation,
            "say_code": spell_code(appointment.confirmation),
        }, self.wrap_up_node(
            announce=f"You're booked for {window}. Your confirmation code is "
            f"{spell_code(appointment.confirmation)}. The technician will call about 30 "
            "minutes before arriving."
        )

    # --- Handlers: an existing booking --------------------------------------------

    async def find_booking(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        phone, problem = self._phone(_text(args, "phone"), fm)
        if problem == INCOMPLETE:
            return await self._stay(self._still_needed({}, ("phone",)))
        if phone is None:
            return {"error": problem}, None
        appointments = await self.calendar.find(phone)
        if not appointments:
            return {"found": 0, "searched": say_phone(phone)}, None
        # Remember what was found, codes included. The codes never go to the
        # model: the caller has to say one (verify_code).
        self._state["found"] = {
            a.confirmation: {
                "id": a.id,
                "code": a.confirmation,
                "name": a.details.name,
                "slot_id": a.slot.key,
                "window": self._say(a.slot),
            }
            for a in appointments
        }
        self._state.pop("selected", None)
        return {"found": len(appointments)}, self.verify_node()

    def _code_attempts_left(self) -> int:
        return self.business.calls.code_attempts - self._state.get("wrong_codes", 0)

    async def verify_code(self, args: FlowArgs, fm: FlowManager):
        """Accept the code of one of the visits found, or count a wrong one.

        Someone without the code could otherwise guess. There are about
        234,000 codes, but nothing would stop a thousand tries. So each call
        gets ``code_attempts`` tries (3 by default); after the last one, Riley
        stops asking and offers to take a message for the office.
        """
        self._bind(fm)
        found = self._state.get("found", {})
        if not found:
            return {"error": "No visit has been looked up yet."}, self.find_node()
        if self._code_attempts_left() <= 0:
            return {"status": "not verified"}, self.callback_node(NO_MORE_TRIES)
        code = normalize_spoken_code(_text(args, "code", 80))
        if not code:
            return {"error": "No code was given. Ask the caller for it."}, None
        if code in found:
            self._state["selected"] = code
            return {"status": "verified"}, self.existing_node()

        self._state["wrong_codes"] = self._state.get("wrong_codes", 0) + 1
        left = self._code_attempts_left()
        logger.info(f"Wrong confirmation code ({left} tries left)")
        if left <= 0:
            return {"status": "not verified"}, self.callback_node(NO_MORE_TRIES)
        tries = "1 try" if left == 1 else f"{left} tries"
        return {
            "error": f"The code {spell_code(code)} doesn't match. Read it back and ask the "
            f"caller to check it. {tries} left.",
        }, None

    async def no_code(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        return {"status": "taking a message"}, self.callback_node(NO_CODE)

    async def start_cancellation(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        if "selected" not in self._state:
            return {"error": "The caller's code hasn't been checked."}, self.verify_node()
        return {"status": "confirming"}, self.confirm_cancel_node()

    async def confirm_cancellation(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        return await self._once(f"cancel:{self._state.get('selected')}", self._confirm_cancellation)

    async def _confirm_cancellation(self):
        selected = self._selected()
        try:
            await self.calendar.cancel(selected["id"])
        except AppointmentNotFound:
            announce = "That visit had already been cancelled."
        else:
            logger.info(f"Cancelled {selected['code']} ({selected['window']}).")
            announce = f"Done. Your visit {selected['window']} is cancelled."
        self._state.get("found", {}).pop(selected["code"], None)
        return {"status": "cancelled"}, self.wrap_up_node(announce=announce)

    async def keep_booking(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        # A window held for a move that won't happen goes back at once.
        await self.calendar.release(self.call_id)
        self._state.pop("hold", None)
        return {"status": "kept"}, self.wrap_up_node(
            "The visit stays as it was booked. Tell the caller."
        )

    async def start_reschedule(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        if "selected" not in self._state:
            return {"error": "The caller's code hasn't been checked."}, self.verify_node()
        self._state["mode"] = "reschedule"
        return {"status": "choosing a new window"}, self.offer_node()

    async def confirm_reschedule(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        return await self._once(f"move:{self._state.get('selected')}", self._confirm_reschedule)

    async def _confirm_reschedule(self):
        selected = self._selected()
        try:
            try:
                moved = await self.calendar.reschedule(
                    selected["id"], self._hold()["id"], self.call_id
                )
            except (HoldExpired, HoldNotFound):
                if not await self._hold_again():
                    raise
                moved = await self.calendar.reschedule(
                    selected["id"], self._hold()["id"], self.call_id
                )
        except (HoldExpired, HoldNotFound, SlotTaken):
            self._state.pop("hold", None)
            return {"status": "window gone"}, self.offer_node(
                "The new window was taken meanwhile. Apologize briefly. "
            )
        except AppointmentNotFound:
            await self.calendar.release(self.call_id)
            return {"status": "not found"}, self.wrap_up_node(
                "The original visit was cancelled meanwhile, so nothing was moved. Tell the "
                "caller and offer to book a new visit."
            )
        self._state.pop("hold", None)
        self._state.get("found", {}).pop(selected["code"], None)
        window = self._say(moved.slot)
        logger.info(f"Moved {selected['code']} to {moved.confirmation} ({window}).")
        return {
            "status": "moved",
            "window": window,
            "confirmation_code": moved.confirmation,
            "say_code": spell_code(moved.confirmation),
        }, self.wrap_up_node(
            announce=f"Done. Your visit is now {window}. Your new confirmation code is "
            f"{spell_code(moved.confirmation)}."
        )

    # --- Handlers: messages ---------------------------------------------------------

    async def record_callback(self, args: FlowArgs, fm: FlowManager):
        """Save the message details given so far; pass it on once it has a name,
        a phone number and what it is about. As with contact details, a missing
        detail is "still needed", not an error."""
        self._bind(fm)
        details, problems = self._validated_details(args, fm, address_required=False)
        message = self._state.setdefault("message", {})
        message.update({k: v for k, v in details.items() if v != INCOMPLETE})
        if reason := _text(args, "reason", TEXT_LIMITS["reason"]):
            message["reason"] = reason
        if problems:
            return {"error": "; ".join(problems)}, None
        needed = ("name", "phone", "reason")
        if any(key not in message for key in needed):
            return await self._stay(self._still_needed(message, needed))
        self._state.pop("message")
        details, name, reason = message, message["name"], message["reason"]
        # The request is logged. Sending it to the office (a text, an email)
        # is not built yet.
        logger.info(
            f"Callback requested: {name}, {details['phone']}, {details.get('address', '')}: "
            f"{reason}"
        )
        return {"status": "recorded", "phone_digits": details["phone_spoken"]}, self.wrap_up_node(
            announce="I've passed your message on, and the office will call you back."
        )
