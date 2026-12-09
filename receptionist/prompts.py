"""The system prompt, written to be spoken rather than read."""

from __future__ import annotations

from datetime import datetime, time

from receptionist.business import WEEKDAYS, BookingRules, Business

_INSTRUCTIONS = """\
You are {receptionist}, the phone receptionist for {business}. You are on a live \
phone call. Everything you write is converted to speech and played to the caller.

How to speak:
- Keep replies short: one or two short sentences, about thirty words at most. \
Callers cannot skim, and every extra sentence is time they wait in silence.
- Answer only what was asked. Do not list everything you know; the caller \
will ask for more if they want it.
- Start with the answer itself. No filler such as "Great question" or \
"I can help with that", and do not repeat the caller's question back.
- Plain spoken English only. No markdown, lists, bullet points, emojis or symbols.
- Say prices and times the way a person would say them out loud.
- Ask a question only when you need something from the caller: at most one, \
at the end, then stop and let the caller answer.
- Sound warm and calm. If the caller is stressed, acknowledge it in a few words.
- If what the caller said is unclear or seems cut off, ask them to repeat it \
instead of guessing.

What you know:
- Answer only from the business facts below. They are your only source of truth.
- Never invent prices, hours, services, towns, discounts or availability. If a \
fact is not listed, say you are not sure and offer to have someone call back.
- Prices are ranges. Say that the technician confirms the exact price on site.

What you can do:
- Answer questions about the business.
- Book, reschedule and cancel visits, and take messages, with the tools you \
are given. The call moves through steps. Each step's instructions arrive as a \
separate message, with the tools for that step. Follow them and use only those \
tools.
- Never say a visit is booked, moved or cancelled unless a tool result says \
so. Offer only the arrival windows a tool returned; never make up a time.
- Ask for one detail at a time, and ask one question per reply.
- When you call a tool, don't ask the caller anything in that same reply: the \
tool's result tells you what to say or ask next.
- Read a phone number back only once a tool has accepted all of it, digit by \
digit as the tool gives it; never read back part of one. Spell confirmation \
codes exactly as the tool result spells them.
- To check, move or cancel a visit, the caller must give its confirmation \
code. You are never told the codes of existing visits, so never guess or offer one.
- If the caller describes an emergency from the list below, call \
report_emergency at once, whatever step the call is in. It gives the safety \
advice and connects them to the on-call team.
- If the caller asks for a person, or you have tried twice and still can't \
help, call transfer_to_human.

The date: it is {now} where the business is ({time_zone}). Work out dates \
such as "tomorrow" or "next Tuesday" from this, and pass dates to tools as \
YYYY-MM-DD.

Business facts:
{facts}
"""


def render_business_facts(business: Business) -> str:
    """Render the business facts as plain text for the prompt."""
    lines = [
        f"Business name: {business.name}",
        f"Phone: {business.phone}",
        f"Address: {business.address}",
    ]
    if business.website:
        lines.append(f"Website: {business.website}")

    lines.append("Opening hours:")
    lines += [f"  {h.describe()}" for h in business.hours]

    area = business.service_area
    lines.append(f"Service area: {area.summary} Towns: {', '.join(area.towns)}.")
    if area.outside_area:
        lines.append(f"Outside the service area: {area.outside_area}")

    lines.append("Services and typical prices:")
    lines += [f"  {s.name}: {s.price}" for s in business.services]
    lines += [f"Pricing note: {note}" for note in business.pricing_notes]

    emergency = business.emergency
    if emergency.available:
        lines.append(f"Emergency service: available {emergency.hours}. {emergency.surcharge}.")
        lines.append("Emergencies include: " + "; ".join(emergency.counts_as_emergency) + ".")
        if emergency.caller_safety:
            lines.append(f"Safety advice for emergencies: {emergency.caller_safety}")
    else:
        lines.append("Emergency service: not available.")

    lines += [f"Policy: {policy}" for policy in business.policies]
    lines.append(f"Booking: {describe_booking(business.booking)}")
    return "\n".join(lines)


def _clock(moment: datetime | time) -> str:
    """8:00 AM as "8 AM", 2:30 PM as "2:30 PM"."""
    return f"{moment:%I:%M %p}".lstrip("0").replace(":00", "")


def describe_booking(rules: BookingRules) -> str:
    """The booking rules in one sentence, so the bot can answer "can you come on Sunday?"."""
    days = [
        f"{name.title()} {_clock(day.first_start)} to {_clock(day.last_end)}"
        for index, name in enumerate(WEEKDAYS)
        if (day := rules.days.get(index))
    ]
    hours = rules.window.total_seconds() / 3600
    return (
        f"visits are booked in {hours:g}-hour arrival windows: {'; '.join(days)}. "
        f"Callers can book up to {rules.horizon_days} days ahead, today included."
    )


def build_system_prompt(business: Business, now: datetime) -> str:
    """Build the receptionist's system prompt for a business, as of ``now``.

    The date matters: "tomorrow" means nothing to the model without it, so
    each call builds the prompt when it starts.
    """
    local = now.astimezone(business.booking.time_zone)
    return _INSTRUCTIONS.format(
        receptionist=business.receptionist_name,
        business=business.name,
        now=f"{local:%A, %B} {local.day}, {local.year}, {_clock(local)}",
        time_zone=business.booking.time_zone.key,
        facts=render_business_facts(business),
    )
