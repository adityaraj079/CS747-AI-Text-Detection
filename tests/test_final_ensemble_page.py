from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_final_ensemble_saved_results_and_custom_input():
    app = AppTest.from_string(f'''
from pathlib import Path
from app_components.data_loader import load_result_records
from app_pages.champion_comparison import render_page
class Adapter:
    def predict_proba(self, texts):
        return [0.7] * len(texts)
def load_adapter(model_id):
    assert model_id == "custom_model"
    return Adapter()
root = Path({str(ROOT)!r})
render_page(root, load_result_records(root / "results/metrics"), {{}}, None, None, load_adapter)
''').run()
    assert not app.exception
    assert app.title[0].value == "The final ensemble"
    assert app.metric[0].value == "0.9999"
    assert not any("champion" in m.value.lower() for m in app.markdown)
    app.radio[0].set_value("Unseen-source test").run()
    assert not app.exception
    assert app.metric[0].value == "0.9953"
    app.text_area[0].set_value("An example essay for the interface test.")
    app.button[0].click().run()
    assert not app.exception
    rows = app.session_state["predictions-Try the final ensemble"]["rows"]
    assert len(rows) == 1
    assert rows[0]["Detector"] == "Final ensemble"
    assert rows[0]["AI probability"] == "70.00%"


def test_final_ensemble_without_results_keeps_demo_available():
    app = AppTest.from_string('''
from app_pages.champion_comparison import render_page
render_page(".", [], {}, None, None, None)
''').run()
    assert not app.exception
    assert any("No saved evaluation" in i.value for i in app.info)
    assert app.button[0].label == "Analyze Essay"
