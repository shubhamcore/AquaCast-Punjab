"""Exercise the Farmer-to-Phone transition and render the real report payload."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from src.action_ui import report_pdf


def button(app, label):
    return next(widget for widget in app.button if widget.label == label)


def check(app):
    assert not app.exception, list(app.exception)
    assert not app.error, list(app.error)


captured = {}


def capture(data):
    captured.update(data)
    return report_pdf(data)


with patch("src.action_ui.report_pdf", side_effect=capture):
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=480).run()
    check(app)
    button(app, "Analyze farm").click().run()
    check(app)
    button(app, "Apply Recommended Plan").click().run()
    check(app)
    active = app.session_state["applied_action_plan"]
    assert active["id"] == captured["id"] and active["finance"] == captured["finance"]
    print("Applied and exported", active["id"], flush=True)
    assert round(active["finance"]["first_year_cash"]) == round(active["finance"]["annual_cash"]-active["finance"]["down"])
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_bytes(report_pdf(captured))
        Path(sys.argv[1]).with_suffix(".json").write_text(json.dumps(captured, indent=2), encoding="utf-8")
    app.switch_page("pages/2_Farmer_Phone.py").run()
    check(app)
    assert any(active["id"] in caption.value for caption in app.caption)
    language = next(w for w in app.selectbox if w.label == "Language")
    for value in ("en", "hi", "pa"):
        language.select(value).run()
        check(app)
        assert any(active["id"] in code.value for code in app.code)
    area = next(w for w in app.slider if w.label == "Land (ha)")
    area.set_value(3.0).run()
    assert not any(active["id"] in c.value for c in app.caption)
    app.switch_page("pages/1_Farmer.py").run()
    button(app, "Restore current farm plan").click().run()
    check(app)
    assert app.session_state.get("applied_action_plan") is None
    app.switch_page("pages/3_Climate_Operations.py").run()
    check(app)
    assert len(app.tabs) >= 7
    app.switch_page("pages/5_Forecast_Lab.py").run()
    check(app)
    provider=next(w for w in app.selectbox if w.label=="Forecast provider")
    for option in provider.options:
        provider.select(option).run()
        check(app)
        assert len(app.get("plotly_chart"))>0
    print("Forecast Lab: all five providers rendered.",flush=True)
print("Phone in three languages, scope mismatch, restore, and Climate Operations passed.", flush=True)
