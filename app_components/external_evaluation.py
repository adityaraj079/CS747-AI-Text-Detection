"""Display the saved final-ensemble HC3 benchmark without loading models."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st


def show_external_evaluation(repo_root):
    st.subheader("External evaluation · HC3")
    folder = Path(repo_root) / "results" / "external_hc3_graphs"
    try:
        result = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.info("External HC3 results are currently unavailable.")
        return

    overall = result["overall"]
    st.caption(f"{overall['n']:,}-answer sample · {overall['human']:,} human · "
               f"{overall['ai']:,} ChatGPT · five equally weighted domains · "
               f"saved output threshold {result['threshold']:.2f}")
    st.write("How well does the final essay detector transfer to question-answer text? "
             "These results use a fixed sample of HC3 English, not the entire dataset. "
             "The four models and decision threshold were kept unchanged.")
    columns = st.columns(4)
    for column, label, key, fmt in zip(
        columns, ["External accuracy", "External ROC-AUC", "AI precision", "AI recall"],
        ["accuracy", "roc_auc", "precision_ai", "recall_ai"], [".1%", ".4f", ".1%", ".1%"]
    ):
        column.metric(label, format(overall[key], fmt))
    (tn, fp), (fn, tp) = overall["confusion_matrix"]
    st.warning(f"At the saved threshold, {fp:,} of {tn + fp:,} human answers were flagged as AI "
               f"({fp / (tn + fp):.1%}). The model detected {tp:,} of {fn + tp:,} AI answers. "
               "High AI recall does not mean reliable authorship detection.")
    st.caption(f"Balanced accuracy: {overall['balanced_accuracy']:.1%} · AI F1: {overall['f1_ai']:.4f}. "
               "ROC-AUC measures ranking across thresholds; accuracy measures the saved operating point.")

    graph = st.selectbox("Explore external results", ["Overall metrics", "Confusion matrix", "By domain"],
                        key="external-hc3-graph")
    filenames = {"Overall metrics": "01_overall_metrics.png", "Confusion matrix": "02_confusion_matrix.png",
                 "By domain": "03_domain_comparison.png"}
    path = folder / filenames[graph]
    if path.is_file():
        st.image(str(path), caption=f"HC3 sample · {graph.lower()} · Yash Koli (@CryptZ7)",
                 use_container_width=True)
    else:
        st.info("This graph is unavailable; the measured scores are shown above.")

    with st.expander("Domain scores and evaluation method"):
        names = {"finance": "Finance", "medicine": "Medicine", "open_qa": "General questions",
                 "reddit_eli5": "Reddit ELI5", "wiki_csai": "CS / AI Wikipedia"}
        rows = [{"Domain": names.get(domain, domain), "Answers": m["n"], "Accuracy": m["accuracy"],
                 "AI F1": m["f1_ai"], "ROC-AUC": m["roc_auc"],
                 "Human answers flagged": m["confusion_matrix"][0][1]}
                for domain, m in result["per_domain"].items()]
        st.dataframe(pd.DataFrame(rows).style.format({"Accuracy": "{:.1%}", "AI F1": "{:.4f}",
                                                     "ROC-AUC": "{:.4f}"}), hide_index=True)
        st.write("Seed 747 selected 100 human and 100 AI answers per domain after cleaning. "
                 "No normalized exact matches were found against all 165,086 original project rows. "
                 "This screen does not rule out paraphrases or pretrained-model overlap. "
                 "No HC3 results were used for training or threshold tuning.")
        st.caption("This differs from the paired HC3 sample in Team Model Comparison; "
                   "the scores must not be treated as a controlled comparison with that table.")
        st.caption("Limitations: equal domain/class weighting, possible shared questions, BERT's 512-token limit, "
                   "and the existing scikit-learn artifact-version mismatch.")
        st.caption(f"Local CPU inference: {result['inference_seconds'] / 60:.2f} minutes for the full sample, "
                   "excluding model loading. This is not a single-answer latency estimate.")
        st.markdown("[Dataset](https://huggingface.co/datasets/Hello-SimpleAI/HC3) · "
                    "[Full report](https://github.com/CryptZ7/CS747-AI-Text-Detection/blob/"
                    "a56635cb10b58f47003c612ad546a882f75e188e/external_evaluation/REPORT.md)")
        st.download_button("Download external metrics (JSON)", json.dumps(result, indent=2),
                           file_name="hc3_final_ensemble_metrics.json", mime="application/json")
    st.caption("External evaluation and graphs contributed by Yash Koli (@CryptZ7).")
