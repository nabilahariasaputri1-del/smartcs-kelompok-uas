| Eksperimen | Fitur | Accuracy | Macro-P | Macro-R | Macro-F1 |
|---|---|---|---|---|---|
| E0 Baseline | 539 | 0.7187 | 0.7581 | 0.7033 | 0.7201 |
| E1 +Normalisasi | 406 | 0.7770 | 0.7917 | 0.7584 | 0.7696 |
| E2 +Negasi+Bigram | 1960 | 0.7924 | 0.7964 | 0.7815 | 0.7873 |
| E3 Final (2 layer+dropout+L2) | 1960 | 0.8225 | 0.8214 | 0.8259 | 0.8235 |

**Per-kelas (model final):**

| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negatif | 0.8459 | 0.8267 | 0.8362 | 704 |
| netral | 0.8232 | 0.8478 | 0.8353 | 335 |
| positif | 0.7950 | 0.8031 | 0.7990 | 589 |