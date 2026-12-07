"""
Regression tests for safe_json_for_script.

An evaluated agent can place </script> (or any variant) inside tool-call
arguments or message content.  If that JSON is embedded verbatim in a
<script> block the HTML parser closes the element before JavaScript runs,
enabling stored XSS.  safe_json_for_script neutralises every known escape.
"""

import json
import sys
from pathlib import Path

import pytest

# The directory name contains a hyphen which prevents regular import; add its
# scripts folder directly to sys.path so the page_generators package resolves.
_SCRIPTS_DIR = Path(__file__).parent.parent / "demo" / "agent-eval-dashboard" / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from page_generators.shared_styles import safe_json_for_script  # noqa: E402


# ---------------------------------------------------------------------------
# Script-close-tag escaping
# ---------------------------------------------------------------------------


def test_lowercase_script_close_tag_neutralised():
    payload = {"content": "</script><img src=x onerror=alert(1)>"}
    out = safe_json_for_script(payload)
    assert "</script>" not in out


def test_uppercase_script_close_tag_neutralised():
    # HTML parser is case-insensitive; </SCRIPT> also closes the element.
    # Our replacement escapes all < so every case variant is covered.
    payload = {"content": "</SCRIPT><img>"}
    out = safe_json_for_script(payload)
    assert "<" not in out


def test_mixed_case_script_close_tag_neutralised():
    payload = {"content": "</Script>evil"}
    out = safe_json_for_script(payload)
    assert "<" not in out


def test_no_unescaped_lt_anywhere():
    payload = {
        "tool_call_args": {"cmd": "</script>"},
        "sample_id": "id</script>x",
        "subgoal_details": "do </script> thing",
    }
    out = safe_json_for_script(payload)
    assert "<" not in out


# ---------------------------------------------------------------------------
# HTML comment opener
# ---------------------------------------------------------------------------


def test_html_comment_opener_neutralised():
    out = safe_json_for_script({"x": "<!-- comment -->"})
    assert "<!--" not in out


# ---------------------------------------------------------------------------
# JS line terminators (U+2028 / U+2029)
# ---------------------------------------------------------------------------


def test_u2028_escaped():
    out = safe_json_for_script({"x": " "})
    assert " " not in out
    assert "\\u2028" in out


def test_u2029_escaped():
    out = safe_json_for_script({"x": " "})
    assert " " not in out
    assert "\\u2029" in out


# ---------------------------------------------------------------------------
# Value round-trip (the fix must not corrupt data)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {"content": "</script><img>"},
        {"content": "</SCRIPT></ScRiPt>"},
        {"args": {"cmd": "echo </script>"}},
        {"x": "<!--"},
        {"x": "  "},
        {"nested": {"a": "</script>", "b": ["<!--", " "]}},
    ],
)
def test_round_trip_preserves_value(payload):
    out = safe_json_for_script(payload)
    parsed = json.loads(out)
    assert parsed == payload


# ---------------------------------------------------------------------------
# kwargs passthrough
# ---------------------------------------------------------------------------


def test_separators_kwarg_accepted():
    payload = {"a": 1, "b": 2}
    out = safe_json_for_script(payload, separators=(",", ":"))
    parsed = json.loads(out)
    assert parsed == payload
    assert " " not in out  # compact separators applied
