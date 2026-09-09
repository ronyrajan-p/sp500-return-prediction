# Reasoning behind the training pipeline

This documents *why* each decision was made in `train_models.ipynb`, not just what the
code does. Where a choice was a judgment call rather than a hard rule, that's flagged
explicitly.

---

## 1. Target: predicting 5-day forward return instead of 1-day

**Why not next-day return (the obvious default)?**
An earlier correlation pass on this same dataset checked every technical indicator
against next-day return, and the strongest correlation found was -0.055 — essentially
noise. That's not a failure of the indicators; it's a well-known property of daily
equity markets (efficient-market behavior at short horizons). Training a model on a
target with near-zero linear signal would mostly produce a model that memorizes noise.

**Why 5 days specifically, and not 10 or 20?**
5 days was chosen as a middle ground: long enough that indicators like RSI, MACD, and
multi-day momentum features have room to matter (they're built on 10-14 day windows,
so a 1-day target is shorter than the indicators' own lookback), but short enough to
keep a reasonable number of usable rows (a 20-day horizon would discard 20 rows at the
end and stretch each prediction further from the data it's based on). This is a
judgment call, not a proven optimum — if the results here still show weak predictive
power, trying 10-day or 20-day horizons is a reasonable next experiment.

**How it's computed:** `close.shift(-5) / close - 1`. This pulls the closing price 5
rows in the future back onto the current row and expresses the change as a return
rather than a raw price difference — using returns (not price deltas) keeps the target
comparable across the full 2017–2024 range, where the index roughly doubled in price.

---

## 2. Feature selection: why raw price/volume levels were excluded

Columns like `close`, `open`, `high`, `low`, `adjclose`, `volume`, `ema_10`, `sma_10`,
`bb_high`, `bb_low`, `bb_mid`, and `atr` were deliberately left out of the feature list,
even though they're in the CSV.

**Reasoning:** these are all *absolute levels* that trend upward with the overall
market — the index went from ~2,363 to ~5,267 over the sample period. A model given
raw `close` as a feature could partly "solve" the training set by learning something
like "later dates have higher average returns" (if such a drift exists in-sample)
rather than learning a genuine relationship between an indicator's *state* and what
happens next. That's a subtle form of overfitting to the specific historical period
rather than a transferable pattern.

Instead, the *normalized* version of each of these was kept: `bb_position` (where
price sits within its Bollinger Band, 0–1) instead of `bb_high`/`bb_low`/`bb_mid`
directly, `atr_pct` (ATR as a % of price) instead of raw `atr`, `close_position`,
`ema_sma_ratio`, and so on. These describe *shape and position relative to recent
history*, which stays meaningful whether the index is at 2,400 or 5,300.

**What was kept:** RSI, MACD family, stochastic, momentum, all the lag features
(`r_lag1`–`r_lag5`, `v_lag1`–`v_lag5`), volume features, volatility, and the two
trend-flag columns (`trend_3d`, `trend_5d`) — 32 features total. These are either
already normalized/bounded, or are returns/changes rather than levels.

---

## 3. Cleaning decisions

**3a. Log-transforming `volume_change`.**
This column is a raw day-over-day percentage change in trading volume, which is
heavily right-skewed — volume can spike hugely on one side (a big news day) but can't
fall below -100% on the other side. Feeding a heavily skewed feature into a linear
model in particular can let a handful of extreme days dominate the fitted
coefficients. A **sign-preserving log transform** (`sign(x) * log(1 + |x|)`) was used
instead of a plain `log(x)` specifically because `volume_change` can be negative, and
`log` of a negative number is undefined — the sign-preserving version compresses large
values toward the center in both directions without collapsing the distinction between
a volume spike and a volume drop.

*Note: `volume_zscore` was left untransformed, since it's already a standardized
score and doesn't carry the same raw skew.*

**3b. Converting infinities to NaN before dropping rows.**
Several features are ratios (`ema_sma_ratio`, `bb_width`, etc.). Ratios can produce
`inf` if a denominator happens to hit exactly zero — rare, but if a stray `inf` reaches
a model it can silently corrupt calculations (e.g. a `StandardScaler` mean/variance).
Converting to `NaN` first means these get caught by the same row-dropping step as
genuinely missing data, rather than needing separate handling.

**3c. Dropping rows with missing features/target.**
This removes two natural groups of rows: the first few rows of the dataset (where
5-day lag features don't have enough history yet to be computed) and the last 5 rows
(where the 5-day-forward target can't be computed because there's no future price yet).
Dropping rather than imputing was chosen deliberately — imputing a fabricated value for
either end of the series risks quietly injecting fake signal into a dataset that's
already only ~1,800 rows.

**3d. Duplicate-date check.**
A defensive check, not something the data was known to have a problem with — cheap to
run, and duplicate dates in a time series usually indicate an upstream data pull error
that's worth catching before it silently double-weights a day.

---

## 4. Split: chronological, not random shuffling

This is the single most important methodological decision in the whole pipeline.

**Why not a random 80/20 split (the default in most tutorials)?**
A random split would place some early-2020 days in the training set and some
mid-2020 days in the test set, interleaved with rows the model already trained on
that occurred *later* in time. Because features like `r_lag1`–`r_lag5` and
`volatility_10d` encode information about recent trend and volatility regime, a
model trained this way could partially "learn" what a regime *looks like from the
inside" using information that, in a real deployment, wouldn't exist yet at
prediction time. This is a classic and easy-to-miss form of data leakage in
time-series problems.

**Why the last 20%, held out entirely?**
Holding out the most recent chronological block (Dec 2022–May 2024) simulates the
realistic scenario: train on everything known up to a point, then evaluate on data
that came strictly afterward, exactly once. No test-set row is ever used for any
training or tuning decision.

---

## 5. Model choice

Four models were chosen to span a spectrum from simple/interpretable to
complex/flexible, rather than committing to one:

- **Linear Regression** — the sanity-check floor. If a much fancier model can't beat
  this, the extra complexity isn't earning its keep.
- **Ridge Regression** — linear regression with L2 regularization. Included because
  32 features, several of which are correlated with each other (e.g. `macd` and
  `macd_signal`, or the five return lags), can make plain linear regression's
  coefficients unstable. Ridge shrinks large coefficients and tends to generalize
  better when features are correlated.
- **Random Forest** — chosen to capture non-linear relationships and interaction
  effects (e.g. "RSI matters differently depending on the current volatility regime")
  that a linear model can't represent at all. Also robust to differences in feature
  scale, so it doesn't need the `StandardScaler` step the linear models get.
- **Gradient Boosting** — included as a second, different ensemble approach (builds
  trees sequentially to correct prior errors, rather than averaging independent trees
  like Random Forest). Given how weak the underlying signal is expected to be, shallow
  trees (`max_depth=3`), a low learning rate (`0.03`), and row subsampling (`0.8`)
  were used specifically to reduce its well-known tendency to overfit noise when the
  true signal-to-noise ratio is low — which is exactly the situation here.

**Why not deep learning / neural networks?** With ~1,450 training rows and 32
features, a neural network has far more parameters than data can reliably constrain —
it would very likely overfit before it out-performs a regularized linear model or a
shallow tree ensemble. Tree-based and linear models are the appropriate scale of
model for a dataset this size.

---

## 6. Walk-forward cross-validation before touching the test set

`TimeSeriesSplit` was used instead of standard k-fold cross-validation for the same
reason the train/test split is chronological: standard k-fold shuffles rows across
folds, which would again let a model validate on data from before its training window
in some folds. `TimeSeriesSplit` instead trains on an expanding early window and
validates only on the block immediately following it, sliding forward — this respects
time order at every step, not just at the final train/test boundary.

**Why do this at all, given there's already a held-out test set?** The walk-forward
CV score shows how *stable* each model's performance is across different historical
periods (bull markets, 2020's crash, 2022's bear market) — a model that does well on
average but wildly inconsistent fold-to-fold is a bigger red flag than one with a
slightly worse but stable average. The final test-set score is the single number that
matters most, but the CV spread is what tells you whether to trust that number.

---

## 7. Evaluation metrics: why four, not one

- **MAE** — the most directly interpretable: "on average, how far off is a
  prediction, in return units." Doesn't over-penalize occasional large misses.
- **RMSE** — included alongside MAE specifically *because* it penalizes large errors
  more heavily; comparing MAE and RMSE together reveals whether a model has a few
  very bad predictions dragging it down (RMSE much higher than MAE) or fairly uniform
  errors (RMSE close to MAE).
- **R²** — measures whether the model explains more variance than simply predicting
  the average return every day. This is included as a check on whether the model is
  doing anything meaningfully better than a naive baseline — negative R² is a strong,
  honest signal that it isn't.
- **Directional accuracy** — included because, in a real trading context, getting the
  *sign* of the return right often matters more than getting the exact magnitude
  right. A model with mediocre MAE but 58% directional accuracy might still be more
  practically useful than one with slightly better MAE but 50% directional accuracy
  (a coin flip).

No single metric was treated as the "one true score" — the four together give a more
honest picture than any one alone, especially on a dataset where results turned out to
be closer to noise than signal.

---

## 8. Chart choices

- **Correlation heatmap** — a fast way to eyeball redundant features (e.g. `macd`
  and `macd_signal` moving nearly in lockstep) before any model is trained.
- **Target correlation bar chart** — isolates just the target row/column of the
  heatmap and sorts it, since that's the specific slice that matters most for feature
  selection and is hard to read directly off a full heatmap.
- **Target distribution histogram** — checked before modeling to see if the target is
  roughly symmetric (it should be, for MAE/RMSE to be sensibly interpreted) or has
  fat tails that might warrant a different loss function or outlier handling.
- **Model comparison bars** — puts all four models' metrics side by side, since
  reading four separate printed numbers per model is harder to compare at a glance
  than a bar chart.
- **Actual vs. predicted scatter** — the most direct visual test of model quality: a
  tight diagonal cloud along the "perfect prediction" line means good predictions; a
  flat horizontal cloud (which is closer to what these models actually show) means
  the model is barely differentiating its predictions from the average.
- **Residual plots (error vs. predicted)** — checks for *patterns* in the errors,
  not just their average size. A funnel shape would mean the model is less reliable
  for larger predicted moves; a curve would mean it's missing a non-linear
  relationship entirely.
- **Residuals over time** — checks whether errors cluster around specific market
  events in the test period (e.g. 2023's volatility) rather than being spread evenly,
  which would suggest the model struggles specifically in certain regimes rather than
  being uniformly weak.
- **Feature importance (tree models) / coefficients (linear models)** — shown
  separately because they aren't on comparable scales (impurity-reduction importance
  vs. standardized regression coefficients), but each answers the same underlying
  question for its model family: which inputs is the model actually relying on.

---

## 9. Interpreting the actual results honestly

The test-set R² was negative for all four models, and directional accuracy topped
out around 57% (Ridge/Linear) — barely better than a coin flip. This is not a bug in
the pipeline; it's consistent with the earlier correlation analysis on this same
dataset, which found next-day indicators carry almost no linear signal. Widening the
horizon to 5 days did not manufacture a strong signal out of what appears to be
mostly noise at the daily-indicator level.

The honest conclusion this pipeline supports: **daily technical indicators, as
engineered here, are not sufficient on their own to reliably predict short-horizon
index returns** — which is itself a useful, defensible finding, and matches decades
of academic evidence on weak-form market efficiency at these timescales. Next steps
that could plausibly add real signal (not tested in this run): cross-asset features
(e.g. VIX, bond yields, sector breadth), longer horizons, or reframing as a
classification problem with a wider "significant move" threshold instead of exact
return regression.
