# Handwriting recognition baseline / خط أساس للتعرف على الكتابة اليدوية

Isolated-symbol recognizers for the pen/touch samples collected by `index.html`.
Evaluation is **writer-independent** (GroupKFold by writer): the model is tested on writers it never saw.

1. Export the collection sheet as CSV (never commit it: it contains people's handwriting).
2. `python ml/build_features.py samples.csv` -> `feats.npz`
3. `python ml/train_baseline.py` (SVM / ExtraTrees) or `python ml/train_cnn.py` (small CNN)

Labels: use `sym_cp` (Unicode code point). Google Sheets may convert Arabic-Indic digits in the `sym` column to Latin digits.

Dependencies: numpy, scipy, scikit-learn, opencv-python, torch.

## Results (writer-independent, 5-fold GroupKFold, 143 writers, 5187 samples, 83 symbols)

| Model | Accuracy |
|---|---|
| SVM (PCA 120) | 67.5% |
| ExtraTrees | 67.3% |
| Small CNN + augmentation + shape features | 85.6% (std 1.2%) |

Remaining errors are mostly look-alike pairs resolved by context in a full expression: ١/ا, ه/٥, ٠/., ظ/ط, ج/ح/خ.
Collected on: touch 81%, pen 18%, mouse 1%.
