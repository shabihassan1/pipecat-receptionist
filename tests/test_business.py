import pytest

from receptionist.business import BusinessFileError, load_business
from receptionist.config import DEFAULT_BUSINESS_FILE


def test_loads_the_bundled_business():
    business = load_business(DEFAULT_BUSINESS_FILE)

    assert business.name == "Northside Plumbing"
    assert business.greeting.startswith("Thanks for calling Northside Plumbing")
    assert {h.days for h in business.hours} == {"Monday to Friday", "Saturday", "Sunday"}
    assert "Brookfield" in business.service_area.towns
    assert business.services
    assert all(s.price for s in business.services)
    assert business.emergency.available


def test_closed_days_describe_as_closed():
    business = load_business(DEFAULT_BUSINESS_FILE)
    sunday = next(h for h in business.hours if h.days == "Sunday")

    assert sunday.describe() == "Sunday: closed"


def test_missing_field_is_reported(tmp_path):
    path = tmp_path / "business.yaml"
    path.write_text("name: Incomplete Co\n", encoding="utf-8")

    with pytest.raises(BusinessFileError, match="receptionist_name"):
        load_business(path)


def test_non_mapping_is_rejected(tmp_path):
    path = tmp_path / "business.yaml"
    path.write_text("- just\n- a list\n", encoding="utf-8")

    with pytest.raises(BusinessFileError, match="mapping"):
        load_business(path)
