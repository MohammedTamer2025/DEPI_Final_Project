# Data Dictionary — IEEE-CIS Fraud Detection dataset

> **Important honesty note:** Vesta (the data provider) deliberately masked the meaning of most `V*`, `C*`, `D*`, `M*` and `id_*` features. Where an interpretation is *inferred* by the Kaggle community rather than officially documented, it is marked **(inferred)**. These features are still usable — we care about predictive behaviour, not their business name — but explanations must be phrased as "factor X influenced the model", never as a business claim.

---

## 1. What the four files mean

| File | Rows × Cols | What it is | Has the answer (`isFraud`)? | Role in this project |
|---|---:|---|---|---|
| **`train_transaction.csv`** | 590,540 × 394 | The **labelled training history**. One row per payment transaction, with all transaction features plus the fraud label. | ✅ Yes | Fit and validate the model; source of all EDA |
| **`train_identity.csv`** | 144,233 × 41 | **Auxiliary device/identity table** for a subset (24.4%) of the training transactions. Device, browser, OS, proxy and match information. | ❌ No (label lives in the transaction table) | Left-joined on `TransactionID` to add device signals; missingness itself is a feature |
| **`test_transaction.csv`** | 506,691 × 393 | **Unlabelled transactions** to be scored. Same schema as `train_transaction.csv` **minus `isFraud`**. | ❌ No | Final scoring / Kaggle submission; never used to fit anything |
| **`test_identity.csv`** | 141,907 × 41 | Identity attributes for the test transactions. Same fields as train identity, **but column names use hyphens (`id-01`) instead of underscores (`id_01`)**. | ❌ No | Left-joined after renaming `id-NN → id_NN` |

### Why "train" and "test" exist

- **Train** = the answer sheet. We use it to learn what fraud looks like.
- **Test** = the exam. It has no labels, so we cannot measure accuracy on it locally. We therefore carve a **time-based validation set out of train** (last ~20% by `TransactionDT`) to measure performance honestly before touching test.
- The two identity tables are not separate datasets — they are **lookup tables** joined on `TransactionID`. A transaction with no identity row is legitimate data, not an error: keep it and add a `has_identity` flag.

---

## 2. `train_transaction.csv` — all 394 columns

### 2.1 Identifiers and target (2)

| Column | Type | Meaning / represents | Observed values | Modelling treatment |
|---|---|---|---|---|
| `TransactionID` | int | Unique transaction identifier and the join key to the identity table. Sequential in time. | 2,987,000 → 3,578,539, no duplicates | **Drop from features** (identifier; would leak time order). Keep only for joining/output |
| `isFraud` | int | **Target**: 1 = fraudulent, 0 = legitimate. | 20,663 fraud vs 569,877 legit (3.499%) | Prediction target; never a feature |

### 2.2 Time and amount (2)

| Column | Type | Meaning / represents | Observed values | Modelling treatment |
|---|---|---|---|---|
| `TransactionDT` | int | **Time offset in seconds** from an undisclosed start (≈ 2017-12-01). Not a calendar timestamp. | 86,400 – 15,811,131 ≈ 182 days | Derive `hour`, `dayofweek`, `day_index`; use for the **time-based split**; don't feed raw value to the model |
| `TransactionAmt` | float | **Transaction amount** in the dataset's currency (USD in the original competition). | mean 135, median 68.8, p99 1,104, max 31,937 | `log1p` transform (right-skewed); fractional cents can be a signal |

### 2.3 Product and card information (7)

| Column | Type | Meaning / represents | Observed values | Modelling treatment |
|---|---|---|---|---|
| `ProductCD` | string | **Product code** — which product the payment was for. | 5 levels: W (439,670), C (68,519), R (37,699), H (33,024), S (11,628) | One-hot / categorical encoding |
| `card1` | float/int | Masked card identifier **(inferred: hashed card number)**. | 13,553 distinct values | High-cardinality categorical → frequency encoding; not a continuous number |
| `card2` | float | Masked card attribute **(inferred: issuing bank / BIN code)**. | 500 distinct values | Categorical / frequency encode |
| `card3` | float | Masked card attribute **(inferred: card issuer group)**. | 114 distinct values (150 dominates) | Categorical |
| `card4` | string | **Card network**. | visa (384,767), mastercard (189,217), american express (8,328), discover (6,651), 0.27% missing | One-hot; `<missing>` category |
| `card5` | float | Masked card attribute **(inferred: card level/type)**. | 119 distinct values | Categorical |
| `card6` | string | **Card account type**. | debit (439,938), credit (148,986), debit or credit (30), charge card (15) | One-hot/binarise debit vs credit |

### 2.4 Address and distance (4)

| Column | Type | Meaning / represents | Observed values | Modelling treatment |
|---|---|---|---|---|
| `addr1` | float | Masked **billing address / region code** (inferred). | High cardinality | Categorical / frequency encode |
| `addr2` | float | Masked finer-grained **address code** (inferred). | High cardinality | Categorical / frequency encode |
| `dist1` | float | Masked **distance measure** (inferred: distance between billing/shipping or user/merchant). | Mostly present | Numeric, skewed → log/quantile bin |
| `dist2` | float | Second masked distance measure. | **93.6% missing** | Keep + missingness flag; don't drop blindly |

### 2.5 Email domains (2)

| Column | Type | Meaning / represents | Observed values | Modelling treatment |
|---|---|---|---|---|
| `P_emaildomain` | string | **Purchaser's email domain**. | 59 domains; gmail.com (228k), yahoo.com (101k), anonymous.com (37k); 16.0% missing | Extract domain, group rare levels, free-webmail flag, `<missing>` |
| `R_emaildomain` | string | **Recipient's email domain**. | 60 domains; **76.8% missing**; gmail.com (57k), hotmail.com (27k) | Same as above; missingness is informative |

### 2.6 `C1`–`C14` — aggregate count features (14)

**Official meaning:** masked *counting* features, e.g. "how many addresses are associated with this payment card". **(Inferred)** each `Cn` counts the number of distinct entities linked to some key (card/address/email/device). Higher values can indicate a heavily reused identity — common in fraud rings.

| Column | Distinct values | Column | Distinct values |
|---|---:|---|---:|
| `C1` | 1,657 | `C8` | 1,253 |
| `C2` | 1,216 | `C9` | 205 |
| `C3` | 27 | `C10` | 1,231 |
| `C4` | 1,260 | `C11` | 1,476 |
| `C5` | 319 | `C12` | 1,199 |
| `C6` | 1,328 | `C13` | 1,597 |
| `C7` | 1,103 | `C14` | 1,108 |

**Treatment:** numeric but often skewed → log/quantile transform for linear models; tree models can use raw values. Correlated `C*` columns can be pruned after the correlation phase.

### 2.7 `D1`–`D15` — time-delta features (15)

**Official meaning:** masked *timedelta* features, e.g. "days between the current transaction and a previous transaction with the same card/address". **(Inferred)** `D1` is the strongest and is widely believed to be the number of days since the last transaction on the same card. Many D columns have heavy missingness (up to 93%) because a "previous matching event" may not exist.

| Column | Distinct values | Column | Distinct values | Column | Distinct values |
|---|---:|---|---:|---|---:|
| `D1` | 641 | `D6` | 829 (87.6% missing) | `D11` | 676 |
| `D2` | 641 | `D7` | 597 (**93.4% missing**) | `D12` | 635 (89.0% missing) |
| `D3` | 649 | `D8` | 12,353 (87.3% missing) | `D13` | 577 (89.5% missing) |
| `D4` | 808 | `D9` | 24 (87.3% missing) | `D14` | 802 (89.5% missing) |
| `D5` | 688 | `D10` | 818 | `D15` | 859 |

**Treatment:** numeric with many NaNs; let NaN-aware GBDTs handle them, or add explicit missing flags. Strong candidate features — keep all initially.

### 2.8 `M1`–`M9` — match features (9)

**Official meaning:** masked *match* indicators, e.g. whether names, addresses or email domains match between billing and cardholder records. Values are `T` (true), `F` (false), `M0/M1/M2` (graded match), or missing. Missingness is **block-structural** (e.g. M1/M2/M3 share the same 45.9% missing rows).

| Column | Levels | Missing | Column | Levels | Missing |
|---|---|---:|---|---|---:|
| `M1` | T / F | 45.9% | `M6` | T / F | 28.7% |
| `M2` | T / F | 45.9% | `M7` | T / F | 58.6% |
| `M3` | T / F | 45.9% | `M8` | T / F | 58.6% |
| `M4` | M0 / M1 / M2 | 47.7% | `M9` | T / F | 58.6% |
| `M5` | T / F | 59.4% | | | |

**Treatment:** categorical with `<missing>` as an explicit level.

### 2.9 `V1`–`V339` — Vesta engineered features (339)

These are **anonymised numeric features produced by Vesta's fraud engine**. The provider published no per-column dictionary, so **no one can state the exact business meaning of an individual `V` column** — any such claim would be invented. What we *can* describe rigorously is their representation and behaviour: all are numeric, most are scores/counts/aggregates, and their **missingness splits them into blocks that likely correspond to different upstream data sources**.

| Block | # cols | Missingness | Character / treatment |
|---|---:|---:|---|
| `V1`–`V11` | 11 | 47.3% | Early Vesta block; `V1` near-constant → drop or keep as flag |
| `V12`–`V34` | 23 | 12.9% | Dense block; V14 near-constant |
| `V35` | 1 | — | Single column in the file (often overlooked) |
| `V36`–`V54` | 19 | 27.0% | Mid-density; V41 near-constant; V44/V45/V52 have strong target correlation |
| `V55`–`V82` | 28 | 13.6% | Mid-density; V86/V87 nearby (moderate signal) |
| `V83`–`V94` | 12 | 15.1% | Mid-density block |
| `V95`–`V136` | 42 | 0.1% | **Dense** — few missing values |
| `V137`–`V164` | 28 | **83.0%** | Very sparse; V147/V149/V156/V158 carry signal despite gaps |
| `V165`–`V278` | 114 | **77.1%** | Largest sparse block; contains the strongest individual signals (V188, V189, V200, V201, V242, V244, V246, V257, V258) |
| `V279`–`V293` | 15 | 0.1% | Dense block |
| `V294`–`V321` | 28 | **0.0%** | Fully populated block; V305 near-constant |
| `V322`–`V339` | 18 | **86.1%** | Sparse tail block |

**Treatment:** keep all initially; do **not** impute the sparse blocks to a single value without adding missing indicators; let gradient-boosted trees exploit NaN patterns; drop only the near-constant columns `V1, V14, V41, V65, V88, V107, V305` (≤2 unique values).

---

## 3. `train_identity.csv` / `test_identity.csv` — all 41 columns

These are **device, browser and identity-match attributes**. Only 24.4% of transactions have a row here. Per-column meanings are again masked; interpretations marked **(inferred)** come from community analysis of value patterns.

| Column | Type | Meaning / represents (confidence) | Distinct values | Treatment |
|---|---|---|---:|---|
| `TransactionID` | int | Join key to transaction table | 144,233 | Join only; then drop |
| `id_01` | float | Masked device/browser risk code **(inferred)** (e.g. 0, −5) | 77 | Categorical |
| `id_02` | float | Near-unique identifier **(inferred: user/device hash)** | 115,655 | Frequency encode; never continuous |
| `id_03` | float | Small code, mostly 0 **(inferred: flag)** | 24 | Categorical |
| `id_04` | float | Small code, mostly 0 **(inferred: flag)** | 15 | Categorical |
| `id_05` | float | Numeric code **(inferred: language/locale)** | 93 | Categorical |
| `id_06` | float | Numeric code **(inferred: timezone/locale)** | 101 | Categorical |
| `id_07` | float | Sparse numeric code (96.4% missing) | 84 | Keep + missing flag |
| `id_08` | float | Sparse numeric code (96.4% missing) | 94 | Keep + missing flag |
| `id_09` | float | Sparse numeric code (48.1% missing) | 46 | Categorical |
| `id_10` | float | Sparse numeric code (48.1% missing) | 62 | Categorical |
| `id_11` | float | Count-like value **(inferred: days/recency)** | 365 | Numeric |
| `id_12` | string | Lookup result: `Found` / `NotFound` **(inferred: domain lookup)** | 2 | Categorical |
| `id_13` | float | Numeric code | 54 | Categorical |
| `id_14` | float | Numeric code | 25 | Categorical |
| `id_15` | string | Age/status: `Found` / `New` / `Unknown` **(inferred: IP/domain age)** | 3 | Categorical |
| `id_16` | string | `Found` / `NotFound` match flag | 2 | Categorical |
| `id_17` | float | Numeric code | 104 | Categorical |
| `id_18` | float | Numeric code (18 levels) | 18 | Categorical |
| `id_19` | float | Count-like value | 522 | Numeric / quantile bin |
| `id_20` | float | Count-like value | 394 | Numeric / quantile bin |
| `id_21` | float | Numeric code (96.4% missing) | 490 | Keep + missing flag |
| `id_22` | float | Numeric code (96.4% missing) | 25 | Keep + missing flag |
| `id_23` | string | `IP_PROXY:TRANSPARENT` / `IP_PROXY:ANONYMOUS` — **proxy/VPN type** (96.4% missing) | 3 | Categorical; strong fraud interest |
| `id_24` | float | Numeric code (96.7% missing) | 12 | Keep + missing flag |
| `id_25` | float | Numeric code (96.4% missing) | 341 | Keep + missing flag |
| `id_26` | float | Numeric code (96.4% missing) | 95 | Keep + missing flag |
| `id_27` | string | `Found` / `NotFound` (96.4% missing) | 2 | Categorical |
| `id_28` | string | `Found` / `New` **(inferred: first-seen device)** | 2 | Categorical |
| `id_29` | string | `Found` / `NotFound` match flag | 2 | Categorical |
| `id_30` | string | **Operating system / version** (e.g. Windows 10, Windows 7) | 75 | Parse to OS family |
| `id_31` | string | **Browser and version** (e.g. chrome 63.0, mobile safari 11.0) | 130 | Parse to browser family |
| `id_32` | float | Numeric code (4 levels) | 4 | Categorical |
| `id_33` | string | **Screen resolution** (e.g. 1920x1080); 49.2% missing | 260 | Parse width/height + aspect ratio |
| `id_34` | string | `match_status:1` / `match_status:2` | 4 | Categorical |
| `id_35` | string | `T` / `F` boolean flag | 2 | Boolean |
| `id_36` | string | `T` / `F` boolean flag | 2 | Boolean |
| `id_37` | string | `T` / `F` boolean flag | 2 | Boolean |
| `id_38` | string | `T` / `F` boolean flag | 2 | Boolean |
| `DeviceType` | string | **Device class**: `desktop` / `mobile` (2.4% missing) | 2 | One-hot |
| `DeviceInfo` | string | **Free-text device model** (e.g. `Windows`, `iOS Device`, `SAMSUNG SM-G892A`); 17.7% missing | 1,786 | Parse OS brand / device family; group rare values |

**⚠️ Schema trap:** in `test_identity.csv` the `id_*` columns are named `id-01`…`id-38`. Rename `str.replace('-', '_')` before merging, otherwise the test identity features will be all-NaN.

---

## 4. How to use these columns together

1. **Join:** `train_transaction` ⟕ `train_identity` on `TransactionID` (left join). Add `has_identity = 1` for matched rows; unmatched rows keep NaN identity features.
2. **Drop:** `TransactionID` (identifier), `isFraud` (target), near-constant V columns.
3. **Derive:** time features from `TransactionDT`; `log1p(TransactionAmt)`; missing-value counts; past-only history counts per card, address, email domain, device and customer id; an amount residual (all defined in section 5).
4. **Encode:** low-cardinality categoricals are ordinal-encoded; high-cardinality ones (`card1`, `addr1`, email domains, `DeviceInfo`, `id_30`, `id_31`, `id_33`) use frequency encoding fitted on the training split only. Numeric NaN is kept for tree models.
5. **Never fit** an encoder, imputer or aggregate on the validation/test set.

### Reading a fraud rate correctly

Many EDA charts group by a category and call `.mean()` on `isFraud`. That is a
**within-group rate**, not a share of all fraud:

```
fraud rate(group) = frauds in the group / transactions in the group
```

The two numbers answer different questions. Measured on the 590,540 labelled
transactions (20,663 frauds, 3.50% overall):

| `card4` | transactions | frauds | fraud rate | 95% CI | share of all fraud |
|---|---:|---:|---:|---|---:|
| discover | 6,651 | 514 | 7.73% | [7.11%, 8.39%] | 2.5% |
| visa | 384,767 | 13,373 | 3.48% | [3.42%, 3.53%] | 64.7% |
| mastercard | 189,217 | 6,496 | 3.43% | [3.35%, 3.52%] | 31.4% |
| american express | 8,328 | 239 | 2.87% | [2.53%, 3.25%] | 1.2% |
| missing | 1,577 | 41 | 2.60% | [1.92%, 3.51%] | 0.2% |

So:

* the rates do **not** sum to 100%;
* Discover really does have a higher rate: its interval does not overlap Visa's,
  and 6,651 rows estimate a rate to about +/- 0.6 percentage points;
* a high rate does not mean many frauds: Discover is 2.5% of all fraud, while
  Visa is 64.7%.

The same trap appears with `ProductCD`: `W` has the lowest rate (2.04%) but the
largest share of fraud (43.4%), because it has 439,670 transactions. Always show
the group size, and prefer a confidence interval when the group is small.

---

## 5. Columns added by this project (24)

These columns are created by `Notebooks/data_analysis/03_cleaning_and_feature_engineering.ipynb` (or `scripts_folder/scripts/data_analysis/prepare_clean_data.py`) and are present in `data/cleaned/*_cleaned.csv`.

| Column | Definition | Notes |
|---|---|---|
| `has_identity` | 1 if the transaction has a row in the identity table, else 0 | absence is informative |
| `tx_hour` | `(TransactionDT // 3600) % 24` | `TransactionDT` counts seconds from an unknown start, so hour and weekday are relative **(inferred)** |
| `tx_dow` | `(TransactionDT // 86400) % 7` | same caveat |
| `log_amount` | `log1p(TransactionAmt)` | tames the heavy right tail |
| `amount_is_round` | 1 if the amount has no cents | |
| `identity_missing_count` | number of missing values among the `id_*` columns, `DeviceType` and `DeviceInfo` | |
| `v_missing_count` | number of missing values among `V1`-`V339` | |
| `<entity>_count_1d` | number of **earlier** transactions of the same entity in the previous 24 hours | entities: `card1`, `addr1`, `P_emaildomain`, `DeviceInfo`, `uid`; missing if the entity key is missing |
| `<entity>_count_7d` | same, previous 7 days | |
| `<entity>_days_since_prev` | days since the entity's previous transaction | missing for the first transaction of an entity |
| `amt_residual` | `log_amount` minus the amount predicted by a Ridge model from card, address, distance, `C`, `D` and time columns | model fitted on the training split only |
| `amt_abs_residual` | absolute value of `amt_residual` | how unusual the amount is for this kind of transaction |
| `uid` | key built from `card1`, `addr1` and `day - D1` (day number minus `D1`), a rough customer id | `D1` counts days back to the card's first transaction, so `day - D1` is constant for one customer. Used only to build history features; **not** a model input |

History features only look at earlier rows, and a leakage test in notebook 03 checks that the history of early rows does not change when later rows are added.
