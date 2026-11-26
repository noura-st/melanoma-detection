# Melanoma Detection — CNN vs. Classical ML

Binary classification of dermoscopic skin lesions (melanoma vs. benign) on the
HAM10000 dataset, comparing a from-scratch CNN against eight classical scikit-learn
pipelines — with a working Flask demo.

`Python` · `TensorFlow/Keras` · `scikit-learn` · `OpenCV` · `pandas` · `Flask` · **10,015 images** · **8 models compared** · **5-fold CV** · **ROC/AUC**

> **Academic project, research only. Absolutely not a medical device.**

## The headline

The model with the best accuracy is also the one you would never ship. Melanoma is
~11% of HAM10000, so a model can look excellent while missing most cancers — and the
accuracy metric hides it completely:

<p align="center">
  <img src="docs/figures/class-imbalance.png" width="480" alt="Class distribution: melanoma is about 11% of the dataset">
</p>

That chart is the whole problem in one picture: 8,902 benign lesions against 1,113
melanomas — 11.1%. A model that answers "benign" every time scores about 89%
accuracy and finds nothing.

| Model | Accuracy | Recall | AUC |
|---|---|---|---|
| CNN (3 conv blocks) | 0.910 | **0.310** | 0.87 |
| Voting Classifier | 0.886 | 0.076 | 0.82 |
| SVM (RBF) | 0.776 | **0.655** | 0.84 |
| Random Forest | 0.886 | 0.013 | 0.81 |

<p align="center">
  <img src="docs/figures/roc-cnn.png" width="300" alt="ROC curve, CNN, AUC 0.87">
  <img src="docs/figures/roc-svm.png" width="300" alt="ROC curve, SVM, AUC 0.84">
  <img src="docs/figures/roc-random-forest.png" width="300" alt="ROC curve, random forest, AUC 0.81">
</p>

**Read the recall column, not the accuracy column.** The CNN reaches 91% accuracy
while catching only 31% of melanomas. The confusion matrix says it plainly:

<p align="center">
  <img src="docs/figures/confusion-cnn.png" width="360" alt="CNN confusion matrix: 153 melanomas missed, 70 caught">
</p>

153 melanomas predicted benign, 70 caught. Random Forest is worse still at 1.3%
recall. The SVM is the only model with a usable recall and it pays for that with
lower accuracy. In screening, the trade-off that matters is false negatives.

<p align="center">
  <img src="docs/figures/training-curves.png" width="720" alt="Training and validation accuracy and loss over 100 epochs">
</p>

The training curves show the same thing from the other side: validation accuracy
sits flat at ~0.9 from epoch 2, which looks like convergence and is actually the
model learning to say "benign".

## What I built

- **A from-scratch CNN** — 3 convolution blocks with batch norm, augmentation,
  Adam at 1e-4, trained to 91% accuracy / 0.87 AUC.
- **Eight classical baselines** — logistic regression, SVM, random forest, KNN,
  naive Bayes, plus voting and stacking ensembles, evaluated on the same data.
- **A working Flask demo** — upload a lesion photo, get a prediction and a
  probability, with the threshold deliberately biased toward sensitivity.
- **A result worth defending** — the comparison table above, and the argument for
  why accuracy is the wrong headline metric on imbalanced medical data.

`Python` · `TensorFlow/Keras` · `scikit-learn` · `OpenCV` · `pandas` · `Flask`

## What's in here

```
├── notebooks/
│   └── Melanoma.ipynb        full study: EDA, preprocessing, CNN, 8 classical
│                             models, ROC curves, 5-fold CV, comparison table
├── cnn_app/
│   ├── app.py                Flask demo (upload → prediction + probability)
│   ├── templates/index.html
│   ├── static/style.css
│   └── cnn_model.h5          trained weights, 38 MB
├── docs/figures/             the seven plots shown above, extracted from the notebook
├── HAM10000_metadata.csv     10,015 rows: lesion id, diagnosis, age, sex, site
└── kfold_logistic_regression_results.csv
```

## Pipeline

1. **Metadata** → binary target: `dx == 'mel'` → 1, everything else → 0.
2. **Images** (10015 × 128 × 128 × 3) paired to metadata by `image_id`.
3. **Preprocessing** for the CNN: RGB→LAB, CLAHE on the L channel, Gaussian blur,
   then `/255`. CLAHE is the step that matters here — dermoscopic images vary
   wildly in illumination and lesion contrast.
4. **CNN**: 3 × [Conv2D → BatchNorm → MaxPool] (32/64/128 filters), Flatten,
   Dense(128), Dropout(0.5), sigmoid. Adam @ 1e-4, binary crossentropy, 100 epochs,
   augmentation (rotation ±20°, zoom 15%, shifts 10%, horizontal flip).
5. **Classical models** on flattened pixels: Logistic Regression, SVM (RBF), Random
   Forest, KNN, Naive Bayes, plus a Voting and a Stacking ensemble. PCA (100 comps)
   used where dimensionality made it necessary.
6. **Validation**: stratified 80/20 split, ROC curves per model, and 5-fold
   `StratifiedKFold` for the logistic baseline.

## The demo app

A minimal Flask UI: upload a lesion photo, get `Melanoma` / `Benign` plus a
probability, thresholded at 0.2 rather than 0.5 — the demo deliberately biases
toward sensitivity, consistent with the recall discussion above.

`cnn_model.h5` is loaded with `compile=False` so it runs regardless of your Keras
version, and the model is 38 MB — it is committed, so the demo needs no training
step.

## The notebook

Written and run on **Python 3.10** with **TensorFlow 2.x**, **scikit-learn**,
OpenCV, pandas, matplotlib and seaborn. The notebook holds 66 cells: EDA,
preprocessing, the CNN, the eight classical baselines, ROC curves and the
five-fold cross-validation.

**The image set is not in this repo.** The 10,015 JPEGs are 2.6 GB, so only the
metadata CSV is committed. HAM10000 is public on Kaggle (CC BY-NC 4.0); the
notebook expects the images in `HAM10000_images/` beside the metadata, one level
above `notebooks/`.

That means the notebook runs end to end only with the full dataset present. The
figures in `docs/figures/` are the outputs from my run, so the results can be read
without downloading 2.6 GB first.

## What I would change next

- **Class weighting or focal loss for the CNN.** The 91%/31% split is a textbook
  imbalance failure; `class_weight='balanced'` is already used in the logistic
  baseline and it is a one-line change for Keras.
- **Fix the split evaluation.** The classical models share one split
  (`X_lr_test`), the CNN uses another (`X_test_cnn`). They are drawn with the same
  seed and stratify, but comparing models across different test sets is sloppy and
  the comparison table should be rebuilt on a single frozen split.
- **Cut-off selection from the ROC curve** instead of a fixed 0.2 — the threshold
  should come from the sensitivity the use case demands.
- **Grad-CAM** to see whether the CNN is looking at the lesion or at ruler marks and
  hair, which is the usual failure mode on dermoscopic data.
- **A real metric panel**: sensitivity at fixed specificity, and AUC-PR instead of
  ROC-AUC for a 9:1 imbalance.

## Dataset and licence

HAM10000 ("Human Against Machine with 10000 training images"), Tschandl et al.,
*Scientific Data* 2018 — CC BY-NC 4.0, **non-commercial, research use only**.
The metadata CSV in this repo is redistributed under that licence; the images are
not included. Code is MIT — see [LICENSE](LICENSE).
