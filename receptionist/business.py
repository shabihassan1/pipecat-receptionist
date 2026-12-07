"""The business the receptionist answers for, loaded from a YAML file.

The file is the single source of truth for facts the bot may state. The
prompt renders it verbatim-ish, so anything not in the file is something the
bot should not claim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class OpeningHours:
    days: str
    open: str | None = None
    close: str | None = None
    closed: bool = False

    def describe(self) -> str:
        if self.closed:
            return f"{self.days}: closed"
        return f"{self.days}: {self.open} to {self.close}"


@dataclass(frozen=True)
class Service:
    name: str
    price: str


@dataclass(frozen=True)
class ServiceArea:
    summary: str
    towns: list[str]
    outside_area: str = ""


@dataclass(frozen=True)
class EmergencyPolicy:
    available: bool
    hours: str = ""
    surcharge: str = ""
    counts_as_emergency: list[str] = field(default_factory=list)
    caller_safety: str = ""


@dataclass(frozen=True)
class Business:
    name: str
    receptionist_name: str
    phone: str
    address: str
    greeting: str
    hours: list[OpeningHours]
    service_area: ServiceArea
    services: list[Service]
    emergency: EmergencyPolicy
    website: str = ""
    pricing_notes: list[str] = field(default_factory=list)
    policies: list[str] = field(default_factory=list)


class BusinessFileError(ValueError):
    """Raised when the business file is missing required fields."""


def load_business(path: str | Path) -> Business:
    """Load and validate a business description from a YAML file."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise BusinessFileError(f"{path} must contain a YAML mapping.")
    try:
        return _parse(raw)
    except (KeyError, TypeError) as e:
        raise BusinessFileError(f"{path} is missing or has an invalid field: {e}") from e


def _parse(raw: dict[str, Any]) -> Business:
    return Business(
        name=raw["name"],
        receptionist_name=raw["receptionist_name"],
        phone=str(raw["phone"]),
        address=raw["address"],
        website=raw.get("website", ""),
        greeting=raw["greeting"].strip(),
        hours=[OpeningHours(**h) for h in raw["hours"]],
        service_area=ServiceArea(**raw["service_area"]),
        services=[Service(**s) for s in raw["services"]],
        pricing_notes=list(raw.get("pricing_notes", [])),
        emergency=EmergencyPolicy(**raw["emergency"]),
        policies=list(raw.get("policies", [])),
    )
