import io
import sys

from receptionist.console import use_utf8_output


def test_output_redirected_on_windows_can_print_any_character(monkeypatch):
    # Redirected output on Windows is cp1252, which has no non-breaking hyphen.
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    stderr = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)

    use_utf8_output()
    print("Reply: a one\u2011time fee")

    stdout.flush()
    # Windows writes "\r\n" at the end of the line.
    assert stdout.buffer.getvalue().decode("utf-8").strip() == "Reply: a one\u2011time fee"
