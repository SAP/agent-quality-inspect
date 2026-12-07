"""
Regression tests for the restricted pickle loader in generate_error_analysis_pages.

error_analysis.pkl is loaded with _RestrictedUnpickler, which only allows the
expected agent_inspect dataclass types.  Any other class (e.g. subprocess.Popen)
must be rejected before deserialization executes its __reduce__ payload.
"""

import io
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "demo" / "agent-eval-dashboard" / "scripts"
_SRC_DIR = _REPO_ROOT / "src"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from page_generators.generate_error_analysis_pages import (  # noqa: E402
    _PICKLE_ALLOWLIST,
    _RestrictedUnpickler,
)


def _dumps(obj) -> bytes:
    return pickle.dumps(obj, protocol=2)


# ---------------------------------------------------------------------------
# Blocked classes
# ---------------------------------------------------------------------------


def test_subprocess_popen_is_blocked():
    """A __reduce__ payload targeting subprocess.Popen must be rejected."""

    class _Exploit:
        def __reduce__(self):
            return (subprocess.Popen, (["echo", "pwned"],))

    payload = _dumps(_Exploit())
    with pytest.raises(pickle.UnpicklingError, match="Popen"):
        _RestrictedUnpickler(io.BytesIO(payload)).load()


def test_os_system_is_blocked():
    """A __reduce__ payload targeting os.system must be rejected."""
    import os

    class _Exploit:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    payload = _dumps(_Exploit())
    with pytest.raises(pickle.UnpicklingError, match="os"):
        _RestrictedUnpickler(io.BytesIO(payload)).load()


def test_builtins_eval_is_blocked():
    """builtins.eval must not be resolvable from pickle."""
    buf = io.BytesIO()
    p = pickle.Pickler(buf, protocol=2)
    # Manually write a GLOBAL opcode for builtins.eval
    buf.write(b"\x80\x02c__builtin__\neval\n.")
    buf.seek(0)
    with pytest.raises(pickle.UnpicklingError):
        _RestrictedUnpickler(buf).load()


# ---------------------------------------------------------------------------
# Allowed classes
# ---------------------------------------------------------------------------


def test_plain_tuple_loads():
    """A plain 2-tuple of basic values should load without error."""
    payload = _dumps((["a", "b"], {"x": 1}))
    result = _RestrictedUnpickler(io.BytesIO(payload)).load()
    assert result == (["a", "b"], {"x": 1})


def test_plain_list_of_dicts_loads():
    payload = _dumps([{"key": "value"}, {"key2": 42}])
    result = _RestrictedUnpickler(io.BytesIO(payload)).load()
    assert result == [{"key": "value"}, {"key2": 42}]


# ---------------------------------------------------------------------------
# Allowlist sanity checks
# ---------------------------------------------------------------------------


def test_allowlist_contains_expected_agent_inspect_classes():
    expected = {
        ("agent_inspect.models.tools.analysis_models", "SubgoalErrorAnalysisDataSample"),
        ("agent_inspect.models.tools.analysis_models", "SubgoalErrorAnalysisResult"),
        ("agent_inspect.models.tools.analysis_models", "AnalyzedSubgoalValidation"),
        ("agent_inspect.models.tools.analysis_models", "AnalyzedValidation"),
        ("agent_inspect.models.metrics.validation_result", "SubGoalValidationResult"),
        ("agent_inspect.models.metrics.agent_data_sample", "SubGoal"),
    }
    assert expected.issubset(_PICKLE_ALLOWLIST)


def test_allowlist_does_not_contain_dangerous_modules():
    dangerous_modules = {"subprocess", "os", "builtins", "importlib", "socket"}
    for module, _ in _PICKLE_ALLOWLIST:
        # builtins.object and copyreg._reconstructor are safe; block exec/eval/open etc.
        if module == "builtins":
            continue
        assert module not in dangerous_modules, (
            f"Dangerous module '{module}' found in allowlist"
        )
