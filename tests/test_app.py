from __future__ import annotations

from pathlib import Path

import pytest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["map", "change", "scenes", "model", "about"]


@pytest.mark.parametrize("lang", ["ua", "en"])
@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page, lang, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("SARMAN_TEST_PAGE", page)
    at = AppTest.from_file(APP, default_timeout=300)
    at.session_state["lang"] = lang
    at.run()
    assert not at.exception, [e.value for e in at.exception]
