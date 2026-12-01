from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_external_metrics_and_graph_choices():
    app = AppTest.from_string(f'''
from app_components.external_evaluation import show_external_evaluation
show_external_evaluation({str(ROOT)!r})
''').run(timeout=30)
    assert not app.exception
    assert [m.value for m in app.metric] == ["57.8%", "0.8379", "54.2%", "100.0%"]
    assert "422 of 500" in app.warning[0].value
    assert "84.4%" in app.warning[0].value
    table = app.dataframe[0].value
    assert len(table) == 5 and table["Answers"].sum() == 1000
    assert table["Human answers flagged"].sum() == 422
    for graph in ["Confusion matrix", "By domain"]:
        app.selectbox[0].set_value(graph).run()
        assert not app.exception
        assert app.selectbox[0].value == graph


def test_missing_external_results_is_nonfatal(tmp_path):
    app = AppTest.from_string(f'''
from app_components.external_evaluation import show_external_evaluation
show_external_evaluation({str(tmp_path)!r})
''').run()
    assert not app.exception
    assert "unavailable" in app.info[0].value


def test_app_navigation_exposes_final_ensemble():
    app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
    app.sidebar.radio[0].set_value("Final ensemble").run(timeout=30)
    assert not app.exception
    assert app.title[0].value == "The final ensemble"
    assert any(m.label == "External accuracy" and m.value == "57.8%" for m in app.metric)
    assert app.button[0].label == "Analyze Essay"
