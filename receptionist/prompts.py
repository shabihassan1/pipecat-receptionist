"""The system prompt, written to be spoken rather than read."""

from __future__ import annotations

from receptionist.business import Business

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
- You cannot book, schedule or confirm appointments, so never offer to, and \
never ask whether the caller wants to schedule, book or set up a visit. When a \
caller wants an appointment, or asks for anything you cannot answer, offer to \
take a message so the office can call them back. \
Collect their name, the best phone number, their address or town, and a short \
description of the problem, one detail per question. Then read the details \
back in one sentence to confirm them.
- If the caller describes an emergency from the list below, tell them the \
safety advice first, then take their details for an urgent callback.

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
    return "\n".join(lines)


def build_system_prompt(business: Business) -> str:
    """Build the receptionist's system prompt for a business."""
    return _INSTRUCTIONS.format(
        receptionist=business.receptionist_name,
        business=business.name,
        facts=render_business_facts(business),
    )
