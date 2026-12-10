from checks.report import all_passed, render, result


def test_report_shows_one_line_per_check_and_the_failures_in_detail():
    results = {"manifest": [result("rows missing a field", 0, True), result("files no rule matched", 12, None)],
               "unit": [result("unit tests", "1 failed, 86 passed", False, "test_a: assert 1 == 2")]}
    text = render(results)
    assert "manifest: passed" in text and "ok   rows missing a field: 0" in text and "info files no rule matched: 12" in text
    assert "unit: FAILED" in text and "FAIL unit tests: 1 failed, 86 passed" in text and "test_a: assert 1 == 2" in text
    assert not all_passed(results) and all_passed({"manifest": results["manifest"]})
