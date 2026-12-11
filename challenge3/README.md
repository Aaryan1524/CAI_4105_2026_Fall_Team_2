# Challenge 3 — Rating Prediction

The goal is to predict a user's 1–5 rating for an unseen user–item pair. The
training file contains 7,500 ratings from 200 users for 200 items. The user–item
matrix is 81.25% sparse. The models use user and item IDs. The observation
`ID` is carried through to the submission file.

## Validation and model comparison

We used the same five shuffled interaction-level folds (seed 42) for every
model and hyperparameter setting. Each fold fits its ratings matrix and model
on 6,000 ratings and scores the 1,500 held-out ratings using RMSE. The notebook
checks that every held-out user–item pair is absent from its fitting matrix.
The competition test file is loaded only for the final predictions.

| Model | Default mean validation RMSE | Final comparison mean validation RMSE |
| --- | ---: | ---: |
| Global mean | 0.9985 | 0.9985 |
| Mean-based baseline with regularized user and item biases | 0.8982 | 0.8963 |
| User-based KNN | 0.9184 | 0.8943 |
| Item-based KNN | 0.9111 | 0.8941 |
| Biased matrix factorization | 0.9079 | **0.8923** |

We tuned bias regularization, KNN neighborhood size and similarity weighting,
and matrix factorization's latent factor count, regularization and epochs.
The selected model uses 50 factors, regularization 0.2, learning rate 0.01,
80 epochs and seed 42. Its fold RMSE standard deviation is 0.0207 and mean
training-fold RMSE is 0.7049. The training gap signals overfitting, but the
model led the single-model comparison and won three of five folds. Doubling
the epochs or blending with KNN improved validation RMSE by less than 0.001,
so we used the 80-epoch single model. The same folds informed tuning and model
selection, so the reported RMSE may be optimistic.

## Reproduce the predictions

From the repository root, use Python 3.13 (verified with 3.13.3).

```sh
cd challenge3
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter execute --inplace --timeout=600 challenge3.ipynb
```

You can also open [challenge3.ipynb](challenge3.ipynb) in Jupyter with this
environment selected and run all cells. The notebook contains all the model code.
Task 6 refits the selected model on all 7,500 training rows and writes
[predictions.csv](predictions.csv) with exactly 2,500 rows and the columns
`ID` and `rating`. Ratings are clipped to [1, 5] and retain decimal precision.
The file preserves the order of `challenge3_test.csv`.
