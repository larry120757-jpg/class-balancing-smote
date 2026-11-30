# Class balancing with SMOTE (post-operative patient data)

This is a university project where I compare ways of handling an unbalanced dataset. I take a very small medical dataset and test no balancing, SMOTE, Borderline-SMOTE 1, Borderline-SMOTE 2 and SMOTENC with three models (SVM, KNN and Random Forest). The original coursework had a few mistakes in how the data was cleaned, so I redid it from scratch and fixed them. The main result is a bit disappointing, but I think it is an honest one.

## The data

The file is the post-operative patient dataset (90 patients, 8 input columns and a decision about where the patient goes after surgery). The columns are things like the patient's internal and surface temperature, oxygen saturation, blood pressure, stability of each of them and a comfort score. The file is in `data/`.

The target has three values: `A` (send home), `S` (general hospital floor) and `I` (intensive care).

## What I did

1. **Cleaned the data.** Some labels had a trailing space, so `A ` and `A` were counted as two different classes. After removing the spaces there are 64 A, 24 S and 2 I. I also dropped 3 rows with a `?` in the comfort column.
2. **Dropped class I.** Only 2 patients are in it, which is too few to balance or even split. So the problem became A (62 patients) against S (24 patients), with S as the positive class.
3. **Compared the balancing methods** with SVM, KNN and Random Forest. The balancing step is inside the pipeline, so it only touches the training part of each fold.
4. **Used repeated cross-validation** (5 folds, repeated 5 times) instead of one train/test split. With 86 patients a single split would have about 7 S patients in the test set, and the numbers would be mostly luck.
5. **Added SMOTENC** as an extra, because normal SMOTE averages between ordinal-encoded categories and can create values that do not exist (like 1.4 on a low/mid/high scale). SMOTENC is made for categorical columns.

## Results

Mean over the 25 folds. Macro F1 is the main score, because accuracy hides the minority class: a model that always says "A" is already 72% accurate.

| Balancing | Best model | Accuracy | Balanced accuracy | F1 of class S | Macro F1 |
|---|---|---|---|---|---|
| SMOTENC | KNN | 0.582 | 0.467 | 0.204 | 0.454 |
| Borderline-SMOTE 1 | SVM | 0.482 | 0.432 | 0.248 | 0.421 |
| No balancing | KNN | 0.661 | 0.468 | 0.051 | 0.421 |
| Borderline-SMOTE 2 | SVM | 0.470 | 0.429 | 0.258 | 0.421 |
| SMOTE | SVM | 0.449 | 0.395 | 0.206 | 0.386 |

The full table with all 15 combinations is in the notebook.

![Macro F1 by method and model](images/comparison.png)

Confusion matrix of the best setup (SMOTENC + KNN), from cross-validated predictions:

| | predicted A | predicted S |
|---|---|---|
| true A | 43 | 19 |
| true S | 18 | 6 |

To see what SMOTE actually does, I ran it once on the whole dataset and drew the data before and after with t-SNE. The crosses are the new synthetic S patients.

![Before and after SMOTE](images/before_after_smote.png)

## Things I noticed

- SMOTENC has the highest macro F1 (0.454), but the gap to no balancing (0.421) is about 0.03, and the fold-to-fold spread is around 0.1. So I can't honestly say it is better. It is just the highest number.
- **Nothing here really works.** Balanced accuracy is 0.5 or lower for every setup, and 0.5 is what random guessing gives. The models do not find a useful pattern for S versus A in these 8 columns.
- Without balancing, SVM basically never predicts S (its F1 of S is 0.000 and its balanced accuracy is exactly 0.5), which is why its macro F1 looks "fine" with almost no spread.
- Balancing does change the behaviour in the expected way: F1 of class S goes from about 0-0.05 to 0.2-0.26, but accuracy drops a lot (for example, 0.72 to 0.47 for SVM). The models predict S more often, and most of those guesses are wrong.
- Plain SMOTE is the worst of the group, and SMOTENC is the best. That fits the idea that SMOTE does badly on category columns, but with this little data I would not push the conclusion far.
- I did not tune any hyperparameters, to keep the comparison fair and short, so the models might do a bit better with tuning.
- The result only applies to A against S. Class I was dropped.

## How to run

1. Install the packages: `pip install pandas numpy scikit-learn matplotlib imbalanced-learn`
2. Open `class_balancing.ipynb` in Jupyter from the project folder (so the `data/` path works) and run all cells.

## Files

```
class_balancing.ipynb   the notebook, with outputs
data/                   the dataset
images/                 charts used in this README
```
