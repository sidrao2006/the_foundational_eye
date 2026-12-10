"""The outcome of the checks: one line per check, on the console and in checks/report.txt."""

from pathlib import Path

from common.io import write_text


def result(check: str, value: object, passed: bool | None, detail: str = "") -> dict:
    """One check's outcome; passed is None for a number that is only reported."""
    return {"check": check, "value": value, "passed": passed, "detail": detail}


def render(results: dict[str, list[dict]]) -> str:
    lines = []
    for step, records in results.items():
        status = "FAILED" if any(r["passed"] is False for r in records) else "passed"
        lines.append(f"{step}: {status}")
        for r in records:
            mark = {True: "ok  ", False: "FAIL", None: "info"}[r["passed"]]
            lines.append(f"  {mark} {r['check']}: {r['value']}")
            lines.extend(f"       {part}" for part in r["detail"].splitlines())
    return "\n".join(lines) + "\n"


def write_report(results: dict[str, list[dict]], path: Path) -> str:
    text = render(results)
    write_text(text, path)
    return text


def all_passed(results: dict[str, list[dict]]) -> bool:
    return all(r["passed"] is not False for records in results.values() for r in records)
