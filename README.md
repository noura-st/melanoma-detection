# Melanoma Detection — CNN vs. Classical ML

Binary classification of dermoscopic skin lesions (melanoma vs. benign) on the
HAM10000 dataset, comparing a from-scratch CNN against eight classical scikit-learn
pipelines — with a working Flask demo.

> **Academic project, research only. Absolutely not a medical device.** The honest
> headline of this repo is that the model with the best accuracy is also the one
> you would never ship.

## The interesting result

Classical models win on accuracy but lose the thing that matters. Melanoma is
~11% of HAM10000, so a model can look excellent while missing most cancers:

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| CNN (3 conv blocks) | 0.910 | 0.700 | **0.310** | 0.430 | 0.87 |
| Voting Classifier | 0.886 | 0.436 | 0.076 | 0.130 | 0.82 |
| SVM (RBF) | 0.776 | 0.282 | **0.655** | 0.394 | 0.84 |
| Random Forest | 0.886 | 0.250 | 0.013 | 0.025 | 0.81 |
| Logistic Regression | 0.822 | 0.241 | 0.278 | 0.258 | 0.67 |
| Naive Bayes | 0.734 | 0.209 | 0.498 | 0.294 | 0.65 |
| KNN | 0.810 | 0.220 | 0.040 | 0.070 | 0.67 |

*(from the notebook's final comparison cell)*

**Read the recall column, not the accuracy column.** The CNN reaches 91% accuracy
while catching only 31% of melanomas — it learned "benign" is the safe answer.
Random Forest is worse: 88.6% accuracy, 1.3% recall, i.e. it finds almost nothing.
The SVM is the only model with a usable recall (65%) and it pays for that with the
lowest accuracy of the strong models. In a screening context the trade-off that
matters is *false negatives*, and accuracy hides it completely.

That inversion is the whole point of this project: with imbalanced medical data,
the metric you optimise decides what the model becomes.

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

```bash
cd cnn_app
pip install flask numpy opencv-python pillow tensorflow
python app.py            # http://127.0.0.1:5000
```

`cnn_model.h5` is loaded with `compile=False` so it runs regardless of your Keras
version.

## Reproducing the notebook

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn opencv-python
jupyter notebook notebooks/Melanoma.ipynb
```

**The image set is not in this repo** (2.6 GB, 10,015 JPEGs). Download HAM10000 from
Kaggle and drop the images into `HAM10000_images/` next to the CSV, with filenames
matching the `image_id` column. The notebook reads
`../HAM10000_metadata.csv`, so keep the folder layout above.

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
