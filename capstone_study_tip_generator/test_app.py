"""Runs the three 'Demonstration Checks' from the manual headlessly with Streamlit's AppTest.
Run from this folder:  python test_app.py   (writes lab_outputs/demo_checks.json)
"""
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

BASE_DIR = Path(__file__).resolve().parent
APP_PATH = str(BASE_DIR / "app.py")
OUT_PATH = BASE_DIR / "lab_outputs" / "demo_checks.json"


def main():
    results = {}

    # check 1: empty topic asks for input
    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    assert not at.exception, at.exception
    at.button[0].click().run()
    assert at.warning, "Expected warning on empty topic"
    assert not at.markdown, "Expected no generated tip on empty topic"
    results["empty_topic_warning"] = [w.value for w in at.warning]
    results["empty_topic_generated_text"] = [m.value for m in at.markdown]

    # check 2: two held-out topics produce a tip
    for topic in ("recursion", "SQL joins"):
        at = AppTest.from_file(APP_PATH, default_timeout=120).run()
        at.text_input[0].set_value(topic)
        at.button[0].click().run()
        assert not at.exception, at.exception
        assert at.markdown, f"Expected generated tip for topic: {topic}"
        results[topic] = [m.value for m in at.markdown]

    # check 3: whitespace-only input behaves like empty input
    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    at.text_input[0].set_value("   ")
    at.button[0].click().run()
    assert at.warning, "Expected warning on whitespace-only topic"
    results["whitespace_only_warning"] = [w.value for w in at.warning]

    OUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
