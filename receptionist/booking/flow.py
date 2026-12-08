"""The call as a Pipecat Flow: a node per step, each with only the tools it needs.

With one big prompt and every tool at once, an LLM can skip steps: confirm a
booking before it has the address, or cancel on a misheard "yes". So the call
is split into nodes. Each node has a short task and only the tools that make
sense at that step, and the code, not the model, decides where each tool
leads::

    triage ─┬─ start_booking ──► issue ─► contact ─► offer ─► read back ─► wrap up
            │                                  (hold_slot)   (confirm_booking)
            ├─ manage_booking ─► find ─► existing ─┬─ start_cancellation ─► confirm cancel
            │                                      └─ start_reschedule ─► offer ─► read back
            ├─ take_message ───► callback ─► wrap up
            └─ report_emergency (any node) ─► emergency callback ─► wrap up

``confirm_booking`` exists only in the read-back node, which the call reaches
only after the caller's details are recorded and a window is held. The model
still runs each step in its own words, so "actually, make it Wednesday" works.

Never trust the model's arguments. Every handler validates what it is given:
the window must be a real, bookable one; a phone number must have ten digits;
a confirmation code must belong to a booking this call looked up. Hold ids
never pass through the model at all: they stay in the flow's state.

These are fast database calls, so they are ordinary (blocking) tool calls:
the bot waits for the result before it speaks. They are not cancelled when the
caller talks over the bot, so a booking is never left half-written.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import date, datetime
from typing import Any

from loguru import logger
from pipecat.flows import FlowArgs, FlowManager, FlowsFunctionSchema, NodeConfig

from receptionist.booking.speech import (
    normalize_phone,
    say_day,
    say_phone,
    say_window,
    spell_code,
    spoken_digits,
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
from receptionist.calendar.codes import normalize_code
from receptionist.prompts import build_system_prompt

ANYTHING_ELSE = "Is there anything else I can help with?"

TEXT_LIMITS = {"name": 60, "address": 120, "issue": 120}

# Callers can't hold a list in their head: offer two or three windows at most.
MAX_OPTIONS = 3
PARTS_OF_DAY = ("morning", "afternoon", "any")

Result = dict[str, Any]
Handler = Callable[[FlowArgs, FlowManager], Awaitable[tuple[Result, NodeConfig | None]]]


def _task(text: str) -> list[dict[str, str]]:
    return [{"role": "developer", "content": text}]


def _function(
    name: str,
    description: str,
    handler: Handler,
    properties: dict[str, Any] | None = None,
    required: list[str] | None = None,
) -> FlowsFunctionSchema:
    return FlowsFunctionSchema(
        name=name,
        description=description,
        properties=properties or {},
        required=required or [],
        handler=handler,
    )


def _letters_and_digits(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


_STREET_WORDS = {"street": "st", "avenue": "ave", "road": "rd", "drive": "dr", "lane": "ln"}


def _street(text: str) -> str:
    """A street line in a comparable form: "2140 Larch Street" and "2140 larch st" match."""
    words = "".join(ch if ch.isalnum() else " " for ch in text.lower()).split()
    return " ".join(_STREET_WORDS.get(w, w) for w in words)


def _text(args: FlowArgs, key: str, limit: int = 200) -> str:
    """A free-text argument, stripped and capped. Missing or not a string gives "".

    Braces are dropped: Flows fills ``{{ key }}`` placeholders in node prompts,
    and caller-supplied text goes into those prompts.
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

    def __init__(self, business: Business, calendar: AsyncCalendar, call_id: str) -> None:
        self.business = business
        self.calendar = calendar
        self.call_id = call_id
        # The flow manager's state, once a handler has run. See "State" below.
        self._state: dict[str, Any] = {}
        # Saving handlers run one at a time, and each saves at most once; see _once.
        self._saving = asyncio.Lock()
        self._saved: dict[str, tuple[Result, NodeConfig | None]] = {}

    # --- Shared helpers ------------------------------------------------------

    def _now(self) -> datetime:
        return self.calendar.now()

    def _today(self) -> date:
        return self.calendar.schedule.today(self._now())

    def _say(self, slot: Slot) -> str:
        return say_window(slot, self._today())

    def _option(self, open_slot: OpenSlot) -> Result:
        return {"slot_id": open_slot.slot.key, "say": self._say(open_slot.slot)}

    def _node(
        self,
        name: str,
        task: str,
        functions: list[FlowsFunctionSchema],
        *,
        respond_immediately: bool = True,
        say: str | None = None,
    ) -> NodeConfig:
        """A node with the receptionist's role and the date as of now.

        The role goes in as the system instruction on every node, so the date
        in it stays current and every node sees the business facts.
        """
        node = NodeConfig(
            name=name,
            role_message=build_system_prompt(self.business, self._now()),
            task_messages=_task(task),
            functions=functions,
            respond_immediately=respond_immediately,
        )
        if say:
            # Spoken as fixed text on entering the node, before (or instead
            # of) anything the LLM says. It still goes into the context.
            node["pre_actions"] = [{"type": "tts_say", "text": say}]
        return node

    def _spoken_node(
        self, name: str, said: str, task: str, functions: list[FlowsFunctionSchema]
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
        )

    def global_functions(self) -> list[FlowsFunctionSchema]:
        """Tools available in every node: an emergency can come up at any step."""
        return [
            _function(
                "report_emergency",
                "The caller describes an emergency from the business's emergency list "
                "(for example a burst pipe that won't shut off, or sewage backing up). "
                "Call this at once, whatever else is going on.",
                self.report_emergency,
            )
        ]

    # --- Nodes -----------------------------------------------------------------

    def _menu(self) -> list[FlowsFunctionSchema]:
        """What a caller can start from triage, and again from wrap-up."""
        return [
            _function(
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
            _function(
                "manage_booking",
                "The caller wants to check, reschedule, move or cancel a visit they already "
                "booked.",
                self.manage_booking,
            ),
            _function(
                "take_message",
                "The caller wants a callback, or asks for something you can't help with.",
                self.take_message,
            ),
        ]

    def triage_node(self) -> NodeConfig:
        """The first node. The greeting has already been spoken, so it waits for the caller."""
        return self._node(
            "triage",
            "Find out what the caller needs. Answer questions about the business from the "
            "facts. To book a visit, call start_booking. To check, change or cancel an "
            "existing visit, call manage_booking. For a callback or anything you can't help "
            "with, call take_message.",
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
                "in the rest of the call. If not, say a short goodbye.",
                self._menu(),
            )
        return self._node(
            "wrap_up",
            f"{outcome} Then ask if there is anything else. If there is, use the tools as "
            "in the rest of the call. If not, say a short goodbye.",
            self._menu(),
        )

    def issue_node(self) -> NodeConfig:
        return self._node(
            "booking_issue",
            "Ask what the problem is, in one short question. When the caller has described "
            "it, call record_issue with a few-word summary.",
            [
                _function(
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
            "asking for one at a time. Then call record_contact_details. If it reports a "
            "problem with a detail, ask for that detail again.",
            [
                _function(
                    "record_contact_details",
                    "Record who the visit is for and where.",
                    self.record_contact_details,
                    {
                        "name": {"type": "string", "description": "Full name."},
                        "phone": {"type": "string", "description": "Phone number, all digits."},
                        "address": {
                            "type": "string",
                            "description": "Street address and town of the visit.",
                        },
                    },
                    ["name", "phone", "address"],
                )
            ],
        )

    def _availability_functions(self) -> list[FlowsFunctionSchema]:
        return [
            _function(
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
            _function(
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
            "check_availability, then offer the windows it returns in one short sentence. "
            "When the caller picks one, call hold_slot with its slot_id.",
            self._availability_functions(),
        )

    def read_back_node(self) -> NodeConfig:
        booking, hold = self._booking(), self._hold()
        return self._spoken_node(
            "read_back",
            f"Let me read that back. {booking['name']}, phone {booking['phone_spoken']}, at "
            f"{booking['address']}, for {booking.get('issue', 'a visit')}, {hold['window']}. "
            "Is that all correct?",
            "Only when the caller clearly says it is all correct, call confirm_booking; if "
            "the answer is unclear, ask again. If a detail is wrong, call correct_details "
            "with the corrected detail. If they want another time, call choose_different_time.",
            [
                _function(
                    "confirm_booking",
                    "The caller confirmed the details read back: book the visit.",
                    self.confirm_booking,
                ),
                _function(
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
        return _function(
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
                _function(
                    "find_booking",
                    "Look up upcoming visits booked under a phone number.",
                    self.find_booking,
                    {"phone": {"type": "string", "description": "Phone number, all digits."}},
                    ["phone"],
                )
            ],
        )

    def existing_node(self) -> NodeConfig:
        found = list(self._state_value("found").values())
        if len(found) == 1:
            said = (
                f"I found a visit for {found[0]['name']} {found[0]['window']}. Would you like "
                "to move it, or cancel it?"
            )
        else:
            visits = "; and ".join(f"{b['window']}, for {b['name']}" for b in found)
            said = f"I found {len(found)} visits under that number: {visits}. Which one is it?"
        codes = "; ".join(f"{b['window']}: confirmation code {b['code']}" for b in found)
        return self._spoken_node(
            "existing_booking",
            said,
            f"The visits and their codes: {codes}. To cancel one, call start_cancellation; to "
            "move one, call start_reschedule. If none is the caller's, offer to take a message.",
            [
                _function(
                    "start_cancellation",
                    "The caller wants to cancel this visit. Asks them to confirm first.",
                    self.start_cancellation,
                    {"confirmation_code": {"type": "string"}},
                    ["confirmation_code"],
                ),
                _function(
                    "start_reschedule",
                    "The caller wants to move this visit to another window.",
                    self.start_reschedule,
                    {"confirmation_code": {"type": "string"}},
                    ["confirmation_code"],
                ),
            ],
        )

    def confirm_cancel_node(self) -> NodeConfig:
        selected = self._selected()
        return self._spoken_node(
            "confirm_cancellation",
            f"Just to confirm, you'd like to cancel your visit {selected['window']}?",
            "If the caller clearly says yes, call confirm_cancellation. If not, call keep_booking.",
            [
                _function(
                    "confirm_cancellation",
                    "The caller confirmed: cancel the visit.",
                    self.confirm_cancellation,
                ),
                _function("keep_booking", "The caller wants to keep the visit.", self.keep_booking),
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
                _function(
                    "confirm_reschedule",
                    "The caller confirmed: move the visit.",
                    self.confirm_reschedule,
                ),
                self._different_time_function(),
                _function("keep_booking", "The caller wants to keep the visit.", self.keep_booking),
            ],
        )

    def callback_node(self, urgent: bool) -> NodeConfig:
        emergency = self.business.emergency
        if urgent:
            task = (
                "This is an emergency. First give the safety advice in one or two sentences: "
                f"{emergency.caller_safety} Then get the caller's name, phone number and "
                "address, one at a time, for an urgent callback. Then call record_callback."
            )
        else:
            task = (
                "Take a message: get the caller's name, phone number, address or town, and "
                "what it is about, one at a time. Then call record_callback."
            )
        return self._node(
            "emergency" if urgent else "take_message",
            task,
            [
                _function(
                    "record_callback",
                    "Record the callback request for the office.",
                    self.record_callback_urgent if urgent else self.record_callback,
                    {
                        "name": {"type": "string"},
                        "phone": {"type": "string", "description": "Phone number, all digits."},
                        "address": {"type": "string"},
                        "reason": {"type": "string", "description": "What it is about."},
                    },
                    ["name", "phone"],
                )
            ],
        )

    # --- State -------------------------------------------------------------------
    #
    # What the call has collected lives in flow_manager.state, set by the
    # handlers below. The nodes read it when they are built, so a node's task
    # can say exactly what to read back.

    def _bind(self, flow_manager: FlowManager) -> None:
        self._state = flow_manager.state

    def _state_value(self, key: str) -> Any:
        return self._state[key]

    def _booking(self) -> dict[str, str]:
        return self._state.setdefault("booking", {})

    def _hold(self) -> dict[str, Any]:
        return self._state["hold"]

    def _selected(self) -> dict[str, Any]:
        return self._state["found"][self._state["selected"]]

    def _is_rescheduling(self) -> bool:
        return self._state.get("mode") == "reschedule"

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
        return {"status": "looking up a booking"}, self.find_node()

    async def take_message(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        return {"status": "taking a message"}, self.callback_node(urgent=False)

    async def report_emergency(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        # Hand back any window this call was holding: an emergency won't wait for it.
        await self.calendar.release(self.call_id)
        return {"status": "emergency"}, self.callback_node(urgent=True)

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
                content = message.get("content")
                if isinstance(content, list):  # content parts
                    content = " ".join(str(p.get("text", "")) for p in content)
                said.append(str(content))
        return " ".join(said)

    def _phone(self, raw: str, fm: FlowManager) -> tuple[str | None, str | None]:
        """A phone number the model passed, checked against what the caller said.

        Returns the ten digits, or a problem to tell the model. The digits must
        appear, in order, in what the caller said: callers pause mid-number, so
        a number often arrives over several turns, and those are joined first.
        This catches a model that fills in a number the caller never gave. In a
        live test, a model given only a name filled in the business's own
        phone number and address from its prompt.
        """
        phone = normalize_phone(raw)
        if phone is None:
            return None, f"the phone number '{raw}' doesn't have ten digits; ask for it again"
        if phone == normalize_phone(self.business.phone):
            return None, "that is this business's own number, not the caller's; ask for theirs"
        if phone not in spoken_digits(self._caller_said(fm)):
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

    def _validated_details(
        self, args: FlowArgs, fm: FlowManager, *, partial: bool
    ) -> tuple[dict, list[str]]:
        """Clean up and check the details the model passed. Returns them and any problems."""
        details: dict[str, str] = {}
        problems: list[str] = []
        for key in ("name", "address", "issue"):
            # Short caps: these words end up in later prompts (a booking found
            # by phone is read back), so a long "name" can't smuggle in orders.
            if value := _text(args, key, TEXT_LIMITS[key]):
                details[key] = value
            elif not partial and key != "issue":
                problems.append(f"{key} is missing")
        if self._is_business_address(details.get("address", "")):
            del details["address"]
            problems.append(
                "that is this business's own address, not the caller's; ask for the address of "
                "the visit"
            )
        if raw_phone := _text(args, "phone"):
            phone, problem = self._phone(raw_phone, fm)
            if phone is None:
                problems.append(problem or "")
            else:
                details["phone"] = phone
                details["phone_spoken"] = say_phone(phone)
        elif not partial:
            problems.append("phone is missing")
        return details, problems

    async def record_contact_details(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        details, problems = self._validated_details(args, fm, partial=False)
        if problems:
            return {"error": "; ".join(problems)}, None
        self._booking().update(details)
        return {"status": "recorded", "phone_digits": details["phone_spoken"]}, self.offer_node()

    async def check_availability(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        schedule = self.calendar.schedule
        today, last = self._today(), schedule.last_bookable_day(self._now())
        part = _text(args, "part_of_day").lower() or "any"
        if part not in PARTS_OF_DAY:
            part = "any"

        asked: date | None = None
        if raw := _text(args, "date"):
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
        details, problems = self._validated_details(args, fm, partial=True)
        if problems:
            return {"error": "; ".join(problems)}, None
        if not details:
            return {"error": "Nothing to change was given."}, None
        self._booking().update(details)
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
            "A confirmation text would be sent here (not in phase 1)."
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
        if phone is None:
            return {"error": problem}, None
        appointments = await self.calendar.find(phone)
        if not appointments:
            return {"found": 0, "searched": say_phone(phone)}, None
        # Remember what was found: later steps accept only these codes, so the
        # model can't cancel or move a visit this caller didn't look up.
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
        return {"found": len(appointments)}, self.existing_node()

    def _select(self, args: FlowArgs) -> str | None:
        code = normalize_code(_text(args, "confirmation_code"))
        found = self._state.get("found", {})
        if code in found:
            self._state["selected"] = code
            return code
        # With one booking found, a garbled code can only mean that one.
        if len(found) == 1:
            self._state["selected"] = next(iter(found))
            return self._state["selected"]
        return None

    async def start_cancellation(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        if self._select(args) is None:
            return {"error": "That code isn't one of the visits found. Ask which one."}, None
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
        if self._select(args) is None:
            return {"error": "That code isn't one of the visits found. Ask which one."}, None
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

    # --- Handlers: messages and emergencies ---------------------------------------

    async def _record_callback(self, args: FlowArgs, fm: FlowManager, urgent: bool):
        details, problems = self._validated_details(args, fm, partial=True)
        name = details.get("name")
        if not name or "phone" not in details:
            problems.append("a name and a ten-digit phone number are needed")
        if problems:
            return {"error": "; ".join(problems)}, None
        reason = _text(args, "reason", 500) or ("emergency" if urgent else "")
        # Phase 1 logs the request; sending it to the office (SMS, email, a
        # page to the on-call technician) is out of scope.
        logger.info(
            f"{'URGENT callback' if urgent else 'Callback'} requested: {name}, "
            f"{details['phone']}, {details.get('address', '')}: {reason}"
        )
        if urgent:
            announce = (
                "The on-call technician will call you right back. If anyone is in danger, call 911."
            )
        else:
            announce = "I've passed your message on, and the office will call you back."
        return {"status": "recorded", "phone_digits": details["phone_spoken"]}, self.wrap_up_node(
            announce=announce
        )

    async def record_callback(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        return await self._record_callback(args, fm, urgent=False)

    async def record_callback_urgent(self, args: FlowArgs, fm: FlowManager):
        self._bind(fm)
        return await self._record_callback(args, fm, urgent=True)
