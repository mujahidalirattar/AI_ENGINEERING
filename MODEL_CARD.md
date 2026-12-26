# Model Card: DeliveryIQ Late-Risk Classifier v1

| | |
| --- | --- |
| **Owner** | Mujahid Ali Rattar — Week 3 Assignment, Track A (DeliveryIQ) |
| **Task** | Binary classification: will this order arrive more than 30 minutes after checkout? |
| **Model** | `LogisticRegression(max_iter=1000)` inside a leak-free scikit-learn `Pipeline` |
| **Decision rule** | Warn if `P(is_late = 1) >= 0.35` |
| **Artifact** | `artifacts/deliveryiq_v1.joblib` + `artifacts/deliveryiq_metadata.json` (regenerate with `python train.py`, gitignored) |
| **Data** | `data/delivery_orders.csv` — 300 fictional QuickBite orders, no real customer data or PII |
| **Seed** | `random_state=42` for the split, the DecisionTree and the RandomForest |

---

## 1. Intended use

**What it is for.** At the moment a customer checks out, estimate the probability that the
order will arrive more than 30 minutes after checkout (`is_late = 1`) and flag high-risk
orders so QuickBite can act *before* the delivery fails: a proactive "your order may take
longer" message, a goodwill voucher, or prioritising the order in the kitchen/dispatch
queue. It is an **advisory** tool for operations and customer-experience staff, delivered
through the Streamlit app in `app.py`.

**When it may be used.** Only **after checkout**, using only the six checkout-time fields
the order form already provides (distance, item count, estimated prep time, derived
estimated total time, rain flag, peak-hour flag). Nothing observed during or after
preparation may be entered as an input.

**Who it is for.** QuickBite operations analysts and customer-experience staff; it is a
course/demo project on synthetic data, not a production system.

**What it is NOT for.**

- Not for punishing riders, restaurants or customers (warnings are assistive, not
  disciplinary) and not for refund denial or fraud/credit/employment decisions.
- Not for live re-prediction after cooking starts (actual prep time is available then —
  use actual data, not a prediction).
- Not for new cities, restaurant types or menu models that look nothing like the training
  data, and not for any dataset containing real personal data.
- Not for questions with a deterministic answer (see Section 9).

---

## 2. Data

`data/delivery_orders.csv` contains **300 fictional orders** with 9 columns. One row = one
order at checkout. There are **37 late orders (12.3%)** and 263 on-time orders. There are
no missing cells in the CSV; the imputers exist so the Pipeline stays safe in production,
not because this sample needs them. There are **no PII columns** in the file, and none
were added.

**Target.** `is_late = 1` when `delivery_mins > 30` (verified: on-time orders have
`delivery_mins <= 30`, late orders `>= 31`).

**Leakage-aware split (before any preprocessing).** Stratified 60/20/20 split on
`is_late`, `random_state=42`:

| Split | Rows | Late (`is_late=1`) | Used for |
| --- | ---: | ---: | --- |
| Train | 180 | 23 (12.8%) | Fitting imputers, encoder, scaler and model |
| Validation | 60 | 7 (11.7%) | Model comparison, cutoff tuning, error analysis |
| Sealed test | 60 | 7 (11.7%) | One evaluation only, after model + cutoff were locked |

No imputer, encoder or scaler is fitted before this split. Every preprocessing step is
inside the `Pipeline`, so it is fitted on `X_train` only and is reloaded with the model.

### 2.1 Safe features (`X`)

| Column | Type | Why it is allowed at checkout |
| --- | --- | --- |
| `distance_km` | numeric | Known from the delivery address at checkout |
| `item_count` | numeric | Known from the cart at checkout |
| `estimated_prep_mins` | numeric | Kitchen's *estimate* shown at checkout |
| `is_rainy` | categorical 0/1 | Weather flag at checkout (one-hot encoded) |
| `is_peak_hour` | categorical 0/1 | Time-of-day flag at checkout (one-hot encoded) |
| `estimated_total_mins` | numeric, engineered | `estimated_prep_mins + 2.0 × distance_km`; both inputs are known at checkout |

`is_rainy` and `is_peak_hour` are treated as nominal categories (one-hot encoded), not as
quantities, because "rainy" is not "twice as much" as "not rainy". `estimated_total_mins`
uses the same 2 min/km assumption as QuickBite's ETA. The 0/1 flags are one-hot encoded
with `handle_unknown="ignore"` so an unseen flag value can never crash scoring.

### 2.2 Rejected columns (and why)

| Column | Decision | Reason |
| --- | --- | --- |
| `delivery_mins` | **Rejected** | **Target leakage / future information.** `is_late` is defined as `delivery_mins > 30`; using it would be reading the answer. |
| `actual_prep_mins` | **Rejected** | **Future leakage.** Only known after the kitchen finishes cooking, not at the checkout moment when the warning must be made. |
| `order_id` | **Rejected** | Identifier (pseudo-PII). No generalisable signal; gives the model a way to memorise rows. |
| `is_late` | **Rejected** | The target itself. |

These decisions are enforced in code, not just on paper: `pipeline.py` lists
`REJECTED_COLUMNS`, `SAFE_FEATURES` contains none of them, and the `ColumnTransformer`
uses `remainder="drop"`. `OrderInput` in `predict.py` ignores extra CSV columns, so even
if someone uploads a file that includes `delivery_mins`, it never reaches the model. The
tests assert that no rejected column appears in the fitted preprocessor's feature names.

### 2.3 Preprocessing pipeline

```
ColumnTransformer (remainder="drop")
├── num: SimpleImputer(strategy="median") → StandardScaler()
│        distance_km, item_count, estimated_prep_mins, estimated_total_mins
└── cat: SimpleImputer(strategy="most_frequent") → OneHotEncoder(handle_unknown="ignore")
         is_rainy, is_peak_hour
→ LogisticRegression(max_iter=1000)     [or any candidate classifier]
```

Because everything lives in one `Pipeline`, `joblib.dump` / `joblib.load` moves the exact
fitted imputers, encoder, scaler and classifier together.

---

## 3. Model comparison

All four candidates were fitted on the **same 180 training rows** and scored on the
**same 60 validation rows** at the default 0.50 cutoff. `Val PR-AUC` is average precision
(the area under the precision–recall curve), the metric used to pick the winner.

| Model | Val Precision | Val Recall | Val F1 | Val ROC-AUC | Val PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| DummyClassifier (most frequent) | 0.000 | 0.000 | 0.000 | 0.500 | 0.117 |
| **LogisticRegression** | 0.600 | 0.429 | 0.500 | **0.887** | **0.756** |
| DecisionTree (max_depth=3) | 0.500 | 0.714 | 0.588 | 0.832 | 0.413 |
| RandomForest (100 trees) | 0.556 | 0.714 | 0.625 | 0.863 | 0.694 |

**Why PR-AUC and not F1 at 0.50?** Validation has only 7 late orders. One order moving
across the cutoff changes F1 by about 0.08, so the default-cutoff F1 is noisy. PR-AUC
asks the more useful question — does the model rank late orders above on-time orders? —
and is appropriate when the positive class is rare (12%). The Dummy model is 88.3%
accurate by always saying "on time" and catches **zero** late orders, which is why
accuracy is never used to pick a model here.

**Why LogisticRegression won.** It has the best validation PR-AUC (0.756) and ROC-AUC
(0.887), is simple, reloads quickly, and gives smooth, monotone probabilities. Random
Forest had a slightly better default-0.50 F1 (0.625 vs 0.500) but a clearly worse PR-AUC
(0.694), is harder to explain, and its 100 trees give no benefit on 180 rows. The depth-3
tree binned most orders into a few leaves (PR-AUC 0.413).

**Direction of the learned effects (standardised coefficients, for intuition only):**
peak hour `+1.15`, rainy `+0.95`, `estimated_total_mins` `+0.91`, `distance_km` `+0.75`,
`estimated_prep_mins` `+0.53`, `item_count` `-0.06`, intercept `-2.29`. Distance, prep
time and estimated total are correlated, so individual coefficients are **not** causal
effects. All of them describe operating conditions — none is a personal trait.

**Tuning note (stretch).** I did not add `GridSearchCV`. With 180 training rows and 23
late orders, cross-validated hyperparameter search would mostly fit noise, and the
default-regularised LogisticRegression already ranked best. The tuning effort went into
the decision cutoff, which has a direct business meaning.

---

## 4. Cutoff choice and locked metrics

### 4.1 How the cutoff was chosen (validation only)

The model outputs a probability; operations needs a yes/no warning. We scan
`0.20 … 0.65` (step 0.05) on the 60 validation rows and pick the cutoff that **maximises
F1 subject to recall ≥ 0.70**, breaking ties by higher precision and then by the higher
cutoff (fewer false alarms for equal F1).

| Cutoff | Precision | Recall | F1 | TP | FP | FN | Recall ≥ 0.70? |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 0.20 | 0.500 | 0.857 | 0.632 | 6 | 6 | 1 | yes |
| 0.25 | 0.667 | 0.857 | 0.750 | 6 | 3 | 1 | yes |
| 0.30 | 0.750 | 0.857 | 0.800 | 6 | 2 | 1 | yes |
| **0.35** | **0.750** | **0.857** | **0.800** | **6** | **2** | **1** | **yes** |
| 0.40 | 0.714 | 0.714 | 0.714 | 5 | 2 | 2 | yes |
| 0.45 | 0.600 | 0.429 | 0.500 | 3 | 2 | 4 | no |
| 0.50 | 0.600 | 0.429 | 0.500 | 3 | 2 | 4 | no |
| 0.55 | 0.750 | 0.429 | 0.545 | 3 | 1 | 4 | no |
| 0.60 | 0.750 | 0.429 | 0.545 | 3 | 1 | 4 | no |
| 0.65 | 1.000 | 0.429 | 0.600 | 3 | 0 | 4 | no |

**Chosen cutoff: 0.35.** It ties with 0.30 at F1 0.80 and is preferred because it is the
higher, more conservative boundary; if future orders look slightly less risky than the
validation rows near 0.30–0.35, the 0.35 cutoff is the slower one to raise a false alarm.
The default 0.50 cutoff would miss 4 of 7 late validation orders, which contradicts the
purpose of a "late-risk warning" — hence tuning the cutoff is treated as part of model
selection.

### 4.2 Locked results

After the model and cutoff were locked, the **sealed test split was scored once**.

| Split | Cutoff | TN | FP | FN | TP | Precision | Recall | F1 | Accuracy | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 0.35 | 51 | 2 | 1 | 6 | 0.750 | 0.857 | 0.800 | 0.950 | 0.887 | 0.756 |
| Sealed test (one look) | 0.35 | 51 | 2 | 2 | 5 | 0.714 | 0.714 | 0.714 | 0.933 | 0.900 | 0.761 |
| Pooled val + test (n=120) | 0.35 | 102 | 4 | 3 | 11 | 0.733 | 0.786 | 0.759 | 0.942 | 0.891 | 0.734 |

**How to read this honestly.** On validation, 6 of 7 late orders were flagged (recall
0.857) and 6 of 8 warnings were correct (precision 0.750). On the sealed test, 5 of 7
late orders were flagged (recall 0.714) and 5 of 7 warnings were correct (precision
0.714). With only 7 late orders per split, these numbers are very uncertain: a 95% Wilson
interval for validation recall 6/7 is about **0.49–0.97**, for test recall 5/7 about
**0.36–0.92**, and for validation precision 6/8 about **0.41–0.93**. The test result is
consistent with the validation result — there is no evidence of a large drop, but there
is also no evidence that the exact value is 0.80. Pooled over both splits (120 rows, 14
late), the estimate is recall 0.786 (95% CI ≈ 0.52–0.92) and precision 0.733 (≈ 0.48–0.89).

### 4.3 The false-alarm vs missed-order trade-off

| | False positive (FP): warned, arrives on time | False negative (FN): not warned, arrives late |
| --- | --- | --- |
| Cost to QuickBite | Voucher/discount may be given unnecessarily; customer sees an unnecessary warning; some ops attention | No proactive contact; cold food, complaint, refund request, bad review, possibly rider compensation |
| Who bears it | QuickBite margin / customer experience | Customer first, then QuickBite |
| Observed rate @ 0.35 | 2/60 on validation and 2/60 on test | 1/60 on validation and 2/60 on test |

The chosen rule leans slightly toward recall (recall floor 0.70) because a missed late
order is usually more damaging than a voucher. That is a **business judgement**, not a
statistical fact. If vouchers are expensive, raise the cutoff (0.40–0.45) knowing recall
drops; if late deliveries are very costly, lower it toward 0.30 (more false alarms, not
automatically better F1). The Streamlit sidebar exposes the cutoff so this trade-off can
be explored, but the locked default is 0.35.

---

## 5. Error analysis: specific mistakes

Error rows below were examined **after** the model and cutoff were locked. `actual_prep_mins`
and `delivery_mins` are shown only to explain what happened; they are never model inputs.

### 5.1 Validation false alarm — order `order_id=223` (dataset index 222)

- **Inputs:** 6.8 km, 5 items, `estimated_prep_mins=13`, dry, **peak hour** → estimated total 26.6 min.
- **Model:** `P(late)=0.626` → warned. **Reality:** actual prep 12 min, delivered in **28 min** → on time.
- **Why:** it has the classic late profile (long distance + peak hour + 5 items). Similar
  peak-hour long-distance orders in the data really were late, so the model paid a
  voucher-style cost of caution on an order that beat the threshold by 2 minutes.
- The second validation FP (order 259: 6.7 km, 3 items, prep 12, peak, `P=0.511`, delivered
  in 24 min) has the same shape: long + peak, but the kitchen was fast that day.

### 5.2 Validation missed late order — order `order_id=240` (dataset index 239)

- **Inputs:** 3.4 km, 5 items, `estimated_prep_mins=13`, dry, **off-peak** → estimated total 19.8 min.
- **Model:** `P(late)=0.011` → no warning. **Reality:** actual prep **15 min** (+2 vs the
  estimate) and delivery took **31 min** → late by 1 minute.
- **Why missed:** short distance and off-peak pushed the predicted risk almost to zero.
  The model has no features for kitchen overrun or dispatch delay, so a 2-minute prep
  overrun plus a short final-mile delay was invisible to it. This is a **missed late
  order**, the expensive kind of error.

### 5.3 Sealed-test mistakes (for completeness)

| Order | Inputs (km / items / est prep / rainy / peak) | `P(late)` | Reality | Type |
| --- | --- | ---: | --- | --- |
| `order_id=2` | 7.2 / 1 / 7 / 0 / 1 | 0.138 | prep 7, delivery **31** | FN by 1 minute |
| `order_id=31` | 7.1 / 1 / 7 / 0 / 0 | 0.015 | prep **14**, delivery 33 | FN; prep overran by 7 min |
| `order_id=17` | 7.2 / 3 / 11 / 0 / 1 | 0.492 | prep 9, delivery 30 | FP; on time by 0 minutes |
| `order_id=102` | 7.6 / 1 / 10 / 0 / 1 | 0.472 | prep 7, delivery 23 | FP |

**Pattern across all four test mistakes.** Both missed late orders (2 and 31) were
long-distance but had **1 item and only 7 minutes of estimated prep**, so the model saw a
short total time. One of them (31) was actually late because prep overran badly (14 vs 7
minutes). The false alarms (17, 102) were long-distance peak orders that turned out to
have fast kitchens. The validation miss (order 240, 31 minutes) and the first test miss
(order 2, 31 minutes) also landed one minute past the boundary. Misses cluster just past
30 minutes and among low-item long-distance orders, which suggests that **kitchen load,
prep-estimate error and dispatch/rider delay** are the missing signals, not that the
cutoff is badly placed.

---

## 6. Fairness and subgroup considerations

No protected attribute (name, phone, CNIC, gender, age, neighbourhood, ethnicity) is in
the data or used by the model. That removes direct discrimination but not **proxies**:
distance and peak hour are correlated with where customers live, when they order and
which areas are served. The table below is an **exploratory** breakdown on the pooled
validation + test rows (n=120, 14 late), computed after the model was locked. It was
**not** used to choose the model or cutoff. Each subgroup has between 0 and 12 late
orders, so every rate is noisy; treat this as a screening check, not proof of fairness.

| Subgroup | n | Late | TP | FP | FN | Recall | Precision | False-positive rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dry (`is_rainy=0`) | 98 | 11 | 8 | 4 | 3 | 0.727 | 0.667 | 0.046 |
| Rainy (`is_rainy=1`) | 22 | 3 | 3 | 0 | 0 | 1.000 | 1.000 | 0.000 |
| Off-peak (`is_peak_hour=0`) | 80 | 4 | 2 | 0 | 2 | 0.500 | 1.000 | 0.000 |
| Peak (`is_peak_hour=1`) | 40 | 10 | 9 | 4 | 1 | 0.900 | 0.692 | 0.133 |
| Distance ≤ 3 km | 34 | 0 | 0 | 0 | 0 | — | — | 0.000 |
| Distance 3–6 km | 48 | 2 | 1 | 0 | 1 | 0.500 | 1.000 | 0.000 |
| Distance > 6 km | 38 | 12 | 10 | 4 | 2 | 0.833 | 0.714 | 0.154 |
| Items 1–2 | 40 | 3 | 1 | 1 | 2 | 0.333 | 0.500 | 0.027 |
| Items 3–4 | 42 | 3 | 3 | 2 | 0 | 1.000 | 0.600 | 0.051 |
| Items 5–6 | 38 | 8 | 7 | 1 | 1 | 0.875 | 0.875 | 0.033 |

Base rates in all 300 orders explain most of this: late rate is **26.2%** in peak hours
(vs 5.1% off-peak), **22.0%** when rainy (vs 10.4% dry), and **33.0%** for orders over
6 km (vs 5.6% at 3–6 km and 1.1% at ≤ 3 km).

What the subgroup table says:

- **Long-distance / peri-urban areas are warned more often, and less precisely.** Every
  late order in the pooled evaluation was more than 3 km away; 12 of 14 were over 6 km.
  Orders over 6 km have a 15.4% false-positive rate versus 0% for shorter orders. If
  long-distance areas are lower-income or peripheral neighbourhoods, those customers
  would receive more warnings/vouchers but also more unnecessary alarms. That is
  acceptable only while the warning is **assistive** (a message or voucher). It would
  become a fairness problem if warnings were used to penalise riders serving those areas,
  to deprioritise those customers, or to deny refunds. Keep the use assistive.
- **Off-peak late orders are under-detected.** Recall is 0.90 at peak hour but 0.50
  off-peak (2 of 4 missed). Small numbers, but it means the warning is weakest exactly
  when peak-hour cues are absent.
- **Small orders are under-detected.** Recall is 0.33 for 1–2 item orders (1 of 3
  caught), consistent with the two missed low-item test orders.
- **The rainy subgroup looks perfect here — do not believe it.** Only 3 late rainy orders
  appear in validation + test, so 3/3 has a 95% interval spanning roughly 0.44–1.00. There
  is no evidence the model is robust to heavy monsoon conditions.
- **No zone or neighbourhood field exists**, so true geographic fairness cannot be
  audited; distance is only a proxy. Before any real deployment, collect zone-level data
  and report recall/precision per zone with confidence intervals.

---

## 7. Limitations and risks

1. **Very small, synthetic dataset.** 300 rows, 37 late orders, 23 late orders to train on.
   A single random split was used; no cross-validation, no temporal validation. Estimates
   have wide confidence intervals (Section 4.2); a different seed could change the winner
   between LogisticRegression and RandomForest.
2. **Missing operational signals.** Kitchen load, active order queue, rider availability,
   dispatch wait, traffic, rain intensity, zone and restaurant identity are not in the
   data. The model uses six checkout proxies, so its misses are often caused by events it
   cannot see.
3. **Crude feature assumption.** `estimated_total_mins = estimated_prep_mins + 2 × distance_km`
   uses a fixed 2 min/km. Real travel time is non-linear and depends on traffic/rain;
   `estimated_total_mins`, `distance_km` and `estimated_prep_mins` are collinear, so
   coefficients should not be read as causal or as "per-km" effects.
4. **Threshold tuned on 7 positives.** The 0.35 cutoff was selected on 7 late validation
   orders. It is a reasonable, documented default, not a precision instrument.
5. **Calibration not formally tested.** With 7 late orders per split, reliability
   curves would be meaningless. Probabilities should be read as a risk ranking and roughly
   calibrated scores, not exact frequencies.
6. **Drift.** Monsoon season, Ramadan/Exam/New-Year peak patterns, new delivery zones,
   menu or packaging changes, promotional campaigns, and a changed definition of "late"
   would all shift the relationship. Expected drift signals: more rain, longer distances,
   changes in prep-time estimates, shifts in predicted-positive rate.
7. **No monitoring or retraining loop is implemented.** This is a demo. A production
   system needs input-distribution monitoring (e.g. PSI/KS on features), prediction-rate
   and score-distribution dashboards, and delayed-label monitoring of precision, recall
   and calibration as delivered orders arrive, with an alert threshold and an owner.

**What I would monitor first if this went live:** (a) weekly share of orders flagged,
(b) rolling recall and precision once delivery outcomes arrive, (c) feature drift on
`distance_km` and `estimated_prep_mins`, (d) subgroup recall by zone and by peak/off-peak,
(e) voucher spend per avoided late delivery.

---

## 8. Responsible-use summary

- **Keep the human in the loop.** A warning should trigger a supportive action chosen by
  an operations analyst, not an automatic penalty for any worker.
- **Do not feed identifiers.** Only the six checkout-safe fields (plus `order_id` as a
  reference column) are needed. Uploading `delivery_mins` or `actual_prep_mins` cannot
  change a prediction because `OrderInput` ignores them, but they should not be collected
  for scoring in the first place.
- **Publish the cutoff and its trade-off.** The 0.35 default is a business decision with a
  recall floor, not a neutral truth. Revisit it when voucher or late-delivery costs change.
- **Retrain and re-audit before any real use.** The current model is fit for a classroom
  demonstration on synthetic data only.

---

## 9. When NOT to use this model

**Do not use ML when a deterministic rule or the realised outcome already gives the exact
answer.**

> **Concrete example.** A customer messages support: "My order arrived late — I want a
> refund." Support looks up order `order_id=240`. The model says `P(late)=0.011` (no
> warning), and that number is irrelevant: the order's realised `delivery_mins` was 31,
> which is greater than 30, so the order **was** late. The refund decision must be based
> on the stopwatch, not on a checkout-time prediction. Asking the model "was this order
> late?" after delivery is a misuse of a forecast as if it were a measurement.

The same applies to:

- **Deterministic fees** — the delivery charge is `distance_km × PKR 50`; use the formula,
  not a model.
- **After-the-fact fraud/refund claims** — use the actual event log and policy rules.
- **Live ETA after cooking starts** — actual prep time and rider location are known; use
  them rather than a prediction made at checkout.
- **Any decision with no affordable action** — a warning nobody acts on has no value and
  a false alarm still costs money.
- **Any population or city unlike the 300 synthetic orders**, or any use involving real
  personal data without a privacy and fairness review.

---

## 10. Reproduction

```bash
python train.py      # splits, compares 4 models, tunes cutoff, saves artifact + metadata
python predict.py    # fresh-process joblib.load, validates + scores data/new_orders.csv
python -m pytest -q  # 24 tests: split, leakage, artifact reload, validation, batch scoring
streamlit run app.py # single-order, batch CSV and model-card tabs
```

Environment used for the reported numbers: Python 3.15.2, scikit-learn 1.10.0,
pandas 3.1.2, numpy 2.5.5, joblib 1.6.0. Every random component uses `random_state=42`.
The exact metrics, scoreboard, error rows and subgroup table in this card are also written
by `train.py` to `artifacts/deliveryiq_metadata.json`, so they can be checked against a
fresh run. `artifacts/` and `*.joblib` are gitignored and must be regenerated.
