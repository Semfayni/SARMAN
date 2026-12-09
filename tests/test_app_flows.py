from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_map_page_classifies_on_first_visit(monkeypatch):
    monkeypatch.setenv("SARMAN_TEST_PAGE", "map")
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert "cls" in at.session_state
    assert len(at.get("download_button")) == 3


def test_classification_and_exports(monkeypatch):
    monkeypatch.setenv("SARMAN_TEST_PAGE", "map")
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.button(key="cls_run").click().run()
    assert not at.exception, [e.value for e in at.exception]
    result = at.session_state["cls"]["res"]
    assert result.valid.any()
    assert result.n_patches > 0
    assert sum(s["share"] for s in result.stats()) > 0.999
    assert len(at.get("download_button")) == 3


def test_mixed_product_change_is_blocked(monkeypatch):
    from sarman.store import list_scenes
    import pytest

    scenes = list_scenes()
    grd = next((i for i, s in enumerate(scenes) if s["kind"] == "grd"), None)
    rtc = next((i for i, s in enumerate(scenes) if s["label"] == "OPERA RTC"), None)
    if grd is None or rtc is None:
        pytest.skip("needs local GRD and downloaded RTC")
    monkeypatch.setenv("SARMAN_TEST_PAGE", "change")
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.selectbox(key="chg_a").set_value(grd)
    at.selectbox(key="chg_b").set_value(rtc)
    at.button(key="chg_run").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("сумісні" in w.value for w in at.warning)
    assert "chg" not in at.session_state


def test_language_switch_keeps_scene_choice(monkeypatch):
    monkeypatch.setenv("SARMAN_TEST_PAGE", "map")
    at = AppTest.from_file(APP, default_timeout=180).run()
    options = at.selectbox(key="cls_scene").options
    chosen = at.selectbox(key="cls_scene").value
    at.session_state["lang"] = "en"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.selectbox(key="cls_scene").options == options
    assert at.selectbox(key="cls_scene").value == chosen
