"""Presentation of the final team ensemble and its saved evaluations."""
import streamlit as st

from app_components.data_loader import finite_metric, format_metric, latest_result
from app_components.inference import show_live_predictions
from app_components.table_graphs import show_bars
from app_components.external_evaluation import show_external_evaluation

CUSTOM_MODEL_ID = "custom_model"
TEST_SETS = {"Standard test": "standard_test", "Unseen-source test": "unseen_test"}


def render_page(repo_root, results, model_specs, split_manifest, unseen_manifest, adapter_loader):
    st.caption("CS747 · FINAL TEAM MODEL")
    st.title("The final ensemble")
    st.write("Four detectors contribute to one prediction. Explore the saved evaluation results, then try your own text.")

    st.subheader("Performance on the project dataset")
    label = st.radio("Evaluation set", list(TEST_SETS), horizontal=True, key="ensemble-test-set")
    record = latest_result(results, CUSTOM_MODEL_ID, TEST_SETS[label], "standardized")
    st.caption("These are local project holdouts, not the Kaggle private leaderboard dataset.")
    if record:
        st.caption(f"{record['record_count']:,} essays · output threshold {record['threshold']:.2f}")
        columns = st.columns(4)
        for column, title, key in zip(columns, ("ROC-AUC", "Accuracy", "Precision", "F1"),
                                      ("roc_auc", "accuracy", "precision", "f1")):
            value = finite_metric(record, key)
            column.metric(title, f"{value:.2%}" if key == "accuracy" and value is not None
                          else format_metric(value, digits=4))
        matrix = record.get("confusion_matrix")
        if matrix and sum(matrix[0]) and sum(matrix[1]):
            (tn, fp), (fn, tp) = matrix
            show_bars("Where does the ensemble make mistakes?", ["Human essays flagged as AI", "AI essays missed"],
                      {"Error rate": [fp / (tn + fp), fn / (fn + tp)]}, percent=True)
            st.markdown(f"**Finding.** The ensemble correctly classified {tn + tp:,} of {tn + fp + fn + tp:,} essays. "
                        f"It flagged {fp:,} human essays as AI and missed {fn:,} AI essays.")
        with st.expander("Evaluation details"):
            st.write("The ensemble rule and decision threshold were selected using validation data. "
                     "The standard and unseen-source tests were evaluated after those choices were fixed.")
            st.caption("The output is shifted by the validation-selected threshold; 0.50 is the cutoff on that shifted score.")
            st.metric("Recall", format_metric(finite_metric(record, "recall"), digits=4))
            latency = finite_metric(record, "latency_ms_per_essay")
            if latency is not None:
                st.caption(f"Recorded batch inference: {latency:.2f} ms per essay on Hopper with an A100 GPU slice. "
                           "This is not a CPU-only benchmark or a live single-essay latency estimate.")
            st.caption(f"Result file: {record.get('source_file', 'Not recorded')}")
            st.caption(f"Dataset hash: {record.get('dataset_hash', 'Not recorded')}")
            st.caption(f"Split ID: {record.get('split_id', 'Not recorded')}")
    else:
        st.info("No saved evaluation is available for this test yet.")

    st.divider()
    show_external_evaluation(repo_root)

    with st.expander("How the final ensemble works"):
        st.graphviz_chart('''digraph {
            rankdir=LR; graph [bgcolor="transparent"];
            node [shape=box style="rounded" fontname="Helvetica"];
            "Essay" -> {"Aakash (retrained)" "Aditya" "Yash" "BERT (retrained)"};
            {"Aakash (retrained)" "Aditya" "Yash" "BERT (retrained)"} -> "Average log-odds";
            "Average log-odds" -> "Validation threshold adjustment" -> "AI score";
        }''')
        st.write("Each detector contributes equally in log-odds space. The ensemble applies the "
                 "validation-selected threshold adjustment and converts the result to an AI score.")
        st.caption("Aakash and BERT were retrained on the frozen project training split. "
                   "Aditya and Yash use their existing project-trained artifacts.")
        st.caption("Limitation: the ensemble performs worse on unseen sources than three of its members. "
                   "The team retained the validation-selected rule rather than tuning on the test set.")

    st.divider()
    custom_spec = {**model_specs.get(CUSTOM_MODEL_ID, {}), "short_name": "Final ensemble"}
    st.caption("The model loads only when you analyze text. The first prediction may take longer to load its members.")
    show_live_predictions((CUSTOM_MODEL_ID,), {CUSTOM_MODEL_ID: custom_spec}, adapter_loader,
                          section_title="Try the final ensemble")
    st.caption("A high AI score is a model estimate, not proof of authorship.")
