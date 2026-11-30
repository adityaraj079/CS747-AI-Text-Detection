# External HC3 evaluation graphs

Contribution by **Yash Koli ([@CryptZ7](https://github.com/CryptZ7))**.

These graphs show the final, frozen four-member ensemble on a fixed **1,000-answer sample** of [HC3 English](https://huggingface.co/datasets/Hello-SimpleAI/HC3): 500 human and 500 ChatGPT answers, equally sampled across five domains. They do not represent the entire HC3 dataset or replace the project's original test results.

![Overall evaluation metrics](01_overall_metrics.png)

![Confusion matrix](02_confusion_matrix.png)

![Comparison by domain](03_domain_comparison.png)

Accuracy was **57.8%**, AI F1 **0.7032**, and ROC-AUC **0.8379**. All 500 AI answers were detected, but 422 of 500 human answers were falsely flagged. The saved operating threshold therefore generalizes poorly on this question-answer sample. ROC-AUC measures ranking across thresholds, not accuracy at the saved threshold. No tuning was performed on HC3.

## Provenance and limitations

- Model commit: `aa8afa4551406c74ace4238c1532aef8ddb1698f`; all four members and the existing validation-selected threshold were retained.
- HC3 revision: `4d0ff18143b5a7e1b1e79beb540c04549d1e59d3`; fixed seed 747, 100 answers per domain and class after cleaning.
- No normalized exact overlap was found against all 165,086 original project rows. Semantic overlap and pretrained-model contamination are not ruled out.
- BERT retains its 512-token truncation. The existing scikit-learn artifact-version warning remains a limitation. Multiple answers can share a question; this is not an independent-observation confidence-interval analysis.
- Aggregate metrics were independently checked against saved predictions. Dataset text and per-answer predictions are not included.
- [Full evaluation report](https://github.com/CryptZ7/CS747-AI-Text-Detection/blob/a56635cb10b58f47003c612ad546a882f75e188e/external_evaluation/REPORT.md) and [evaluation code](https://github.com/CryptZ7/CS747-AI-Text-Detection/blob/a56635cb10b58f47003c612ad546a882f75e188e/external_evaluation/evaluate_hc3.py).

To regenerate the graphs, install NumPy and Matplotlib and run `python results/external_hc3_graphs/generate_graphs.py` from the repository root. The script reads the adjacent `results.json`; it does not run or modify models. This contribution only adds files in this folder.
