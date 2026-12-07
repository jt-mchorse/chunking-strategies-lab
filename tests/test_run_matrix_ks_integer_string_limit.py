"""`--ks` with more digits than `int()` will read exits 2, not a traceback (#336).

Python refuses to convert a decimal string longer than the interpreter's
integer-string limit (4300 digits by default) and raises `ValueError`.
`scripts/run_matrix.py` checked each `--ks` element against `-?[0-9]+`, which
does not bound the length, and then called `int()` outside any handler. So
`--ks 999...9` with 5000 digits was the one `--ks` mistake that left as a
traceback at exit 1, against the `::error::` + exit 2 contract of #149.

The tests run the script in a child process: the bug is an uncaught exception,
and the exit status and the traceback on stderr are what an operator sees. The
digit count is derived from the child interpreter's own limit, so the tests do
not depend on the default being 4300.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO_ROOT / "scripts" / "run_matrix.py"

# A fixed limit for the child, set on its command line, so the test input has a
# known relation to it whatever the parent's environment says. 640 is the
# smallest value the interpreter accepts.
_LIMIT = 640


def _run_script(ks: str, results_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-X",
            f"int_max_str_digits={_LIMIT}",
            str(_SCRIPT),
            "--ks",
            ks,
            "--strategy",
            "fixed-size",
            "--results-dir",
            str(results_dir),
        ],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        timeout=120,
    )


def test_the_child_limit_is_the_one_the_tests_assume() -> None:
    """Control: `-X int_max_str_digits` reaches the child, and one digit past it
    is what `int()` refuses. Green with or without the fix."""
    probe = subprocess.run(
        [
            sys.executable,
            "-X",
            f"int_max_str_digits={_LIMIT}",
            "-c",
            "import sys\n"
            "limit = sys.get_int_max_str_digits()\n"
            "int('9' * limit)\n"
            "try:\n"
            "    int('9' * (limit + 1))\n"
            "except ValueError:\n"
            "    print(limit)\n",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.strip() == str(_LIMIT)


@pytest.mark.parametrize(
    ("ks", "n_digits"),
    [
        ("9" * (_LIMIT + 1), _LIMIT + 1),
        ("9" * 5000, 5000),
        ("-" + "9" * (_LIMIT + 1), _LIMIT + 1),
        ("1,3," + "9" * (_LIMIT + 1), _LIMIT + 1),
    ],
    ids=["one-past-the-limit", "5000-digits", "negative", "after-valid-elements"],
)
def test_over_limit_ks_exits_two_with_an_error_line(tmp_path: Path, ks: str, n_digits: int) -> None:
    done = _run_script(ks, tmp_path)
    assert done.returncode == 2, done.stderr[-400:]
    assert done.stderr.startswith("::error::--ks must be a comma-separated list of integers"), (
        done.stderr[:400]
    )
    assert "Traceback" not in done.stderr
    assert f"({n_digits} digits)" in done.stderr
    assert list(tmp_path.iterdir()) == [], "a rejected run must not write artifacts"


def test_the_error_line_does_not_echo_every_digit(tmp_path: Path) -> None:
    """The element is named by its first digits and its length. Echoing all of
    a 5000-digit value would bury the message."""
    done = _run_script("9" * 5000, tmp_path)
    assert done.returncode == 2, done.stderr[-400:]
    assert len(done.stderr) < 300, len(done.stderr)
    assert "9" * 12 + "..." in done.stderr


def test_every_over_limit_element_is_named(tmp_path: Path) -> None:
    done = _run_script("7" * (_LIMIT + 1) + ",5," + "8" * (_LIMIT + 2), tmp_path)
    assert done.returncode == 2, done.stderr[-400:]
    assert f"({_LIMIT + 1} digits)" in done.stderr
    assert f"({_LIMIT + 2} digits)" in done.stderr


def test_non_numeric_ks_still_exits_two_in_a_child_process(tmp_path: Path) -> None:
    """Control: the neighbouring mistake was already handled. Green with or
    without the fix; it shows the child-process harness sees exit 2."""
    done = _run_script("abc", tmp_path)
    assert done.returncode == 2, done.stderr[-400:]
    assert done.stderr.startswith("::error::--ks must be a comma-separated list of integers")
    assert "Traceback" not in done.stderr


def test_a_long_ks_within_the_limit_reaches_the_sign_rule(tmp_path: Path) -> None:
    """Control: a negative value exactly at the limit converts, so it is refused
    by `validate_ks`'s own rule and not by the new length message. Green with or
    without the fix."""
    done = _run_script("-" + "9" * _LIMIT, tmp_path)
    assert done.returncode == 2, done.stderr[-400:]
    assert done.stderr.startswith("::error::")
    assert "every k in ks must be positive" in done.stderr
    assert "too many digits" not in done.stderr
