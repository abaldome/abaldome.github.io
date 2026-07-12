# [Analysis of Crash Data Across New York City]
## CMSC 320 — Introduction to Data Science | Summer 2026

---

### Contributions

| Member | Sections | Summary |
|--------|----------|---------|
| Nipun Maisheri | A, B | Wrote the Introduction section (research questions, motivation, approach), and the Data Curation section detailing the dataset source, size, and preprocessing scope. |
| Ashhal Vohra | C, D, E | Ran the hypothesis tests and set up the Random Forest ML technique. Trained and evaluated the Random Forest model on the test set.|
| Arlan Baldomero | F | Created the feature importance bar chart. Provided the explanation of results and insights that go along with each plot. |
|  Jadah Malloy  | F, G, H | [TODO: 1–2 sentences describing specific contributions] |

**Section Key:**
- A: Project idea  
- B: Dataset Curation and Preprocessing  
- C: Data Exploration and Summary Statistics  
- D: ML Algorithm Design/Development  
- E: ML Algorithm Training and Test Data Analysis  
- F: Visualization, Result Analysis, Conclusion  
- G: Final Tutorial Report Creation  
- H: Additional (not listed above)

---
## 1. Introduction

This project analyzes the [NYC Motor Vehicle Collisions — Crashes dataset](https://data.cityofnewyork.us/Public-Safety/Motor-Vehicle-Collisions-Crashes/h9gi-nx95), a public record of over 2.2 million police-reported crashes across New York City maintained by the NYPD via NYC Open Data. Each row documents a single crash, including its date and time, borough, involved vehicle types, contributing factors, and the number of people injured or killed. Motor vehicle collisions are one of the leading causes of preventable injury and death in urban areas, and NYC's scale and data-collection history make it a rich case study for understanding when, where, and why crashes turn severe.

Our central research question is: **can we predict whether a crash will be fatal, and what factors most strongly drive that risk?** We break this down into three supporting questions explored through hypothesis testing in Checkpoint 2 and carried forward here: (1) Is a crash's fatality outcome associated with the type of vehicle involved? (2) Do crashes during rush hour differ in average injury severity from crashes at other times of day? (3) Are crashes at the city's highest-accident intersections more likely to be fatal than crashes elsewhere? We then build on these findings with a machine learning model that predicts fatal crashes directly from crash-time features.

These questions matter because the answers have direct, actionable value: city planners and the NYPD can use insight into high-risk vehicle types, times, and locations to target enforcement, infrastructure changes, or public-safety campaigns; insurers can better understand risk factors; and drivers and cyclists can be more informed about when and where collisions are most dangerous. Understanding fatality risk is more urgent than understanding crash frequency alone, since resources for preventing deaths are limited and should be directed where they have the greatest impact.

Our approach proceeds in three stages. First, we clean and preprocess the raw NYC Open Data export (2.2M+ rows, 37 columns), standardizing types and deriving fields such as crash hour and a binary fatal-crash indicator. Second, we perform exploratory data analysis using statistical hypothesis tests (chi-square, t-test, and Mann-Whitney U) to test the three questions above. Third, we frame fatal-crash prediction as a binary classification problem and train a Random Forest model, evaluating it with a confusion matrix, feature importances, and an ROC curve to identify which factors most influence crash fatality.

---
## 2. Data Curation

The data comes from the [NYC Motor Vehicle Collisions — Crashes dataset](https://data.cityofnewyork.us/Public-Safety/Motor-Vehicle-Collisions-Crashes/h9gi-nx95) published by the New York City Police Department (NYPD) via NYC OpenData. The dataset records every police-reported motor vehicle collision in NYC. Each row represents a single crash event and includes information such as crash date and time, borough, street location, number of persons injured/killed, contributing factors, and vehicle types involved.

The raw export is retrieved directly from the NYC Open Data Socrata API as a JSON file (`rows.json`, roughly 1 GB), rather than committed to this repository, since it far exceeds GitHub's 100 MB file-size limit. The dataset covers every reported collision from July 2012 to the present, with new crashes added continuously so our pipeline downloads the current snapshot at run time, so the exact row count grows slightly with each run. At the time we developed this analysis, the snapshot contained approximately 2.27 million rows across 37 columns (after dropping 8 Socrata bookkeeping columns, 33 usable columns remain). A small minority of crashes in the dataset resulted in at least one fatality (the exact rate is computed in the preprocessing cell below), reflecting the substantial class imbalance we account for later in the modeling stage. bold text


```python
# ── Imports ────────────────────────────────────────────────────────────────────
import os
import json
import urllib.request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind, mannwhitneyu, chi2_contingency
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, RocCurveDisplay
)

# ── Load ───────────────────────────────────────────────────────────────────────
# The raw file is ~1 GB — too large to commit to GitHub (100 MB limit). Instead,
# we download it directly from the NYC Open Data API the first time this runs
# and cache it locally as rows.json (gitignored). Later runs reuse the cache.
DATA_URL = "https://data.cityofnewyork.us/api/views/h9gi-nx95/rows.json?accessType=DOWNLOAD"
PATH = "rows.json"

if not os.path.exists(PATH):
    print("rows.json not found locally — downloading from NYC Open Data (~1 GB, this may take a few minutes)...")
    urllib.request.urlretrieve(DATA_URL, PATH)
    print("Download complete.")
else:
    print("Using cached rows.json.")

with open(PATH) as f:
    raw = json.load(f)

columns = [c["fieldName"] for c in raw["meta"]["view"]["columns"]]
df = pd.DataFrame(raw["data"], columns=columns)
del raw

print(f"Raw shape: {df.shape}")
df.head(3)
```

    Using cached rows.json.
    Raw shape: (2269187, 37)





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>:sid</th>
      <th>:id</th>
      <th>:position</th>
      <th>:created_at</th>
      <th>:created_meta</th>
      <th>:updated_at</th>
      <th>:updated_meta</th>
      <th>:meta</th>
      <th>crash_date</th>
      <th>crash_time</th>
      <th>...</th>
      <th>contributing_factor_vehicle_2</th>
      <th>contributing_factor_vehicle_3</th>
      <th>contributing_factor_vehicle_4</th>
      <th>contributing_factor_vehicle_5</th>
      <th>collision_id</th>
      <th>vehicle_type_code1</th>
      <th>vehicle_type_code2</th>
      <th>vehicle_type_code_3</th>
      <th>vehicle_type_code_4</th>
      <th>vehicle_type_code_5</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>row-rsc3.wgwr-zpi9</td>
      <td>00000000-0000-0000-2EDA-D04CF4F72CCD</td>
      <td>0</td>
      <td>1631659942</td>
      <td>None</td>
      <td>1631659946</td>
      <td>None</td>
      <td>{ }</td>
      <td>2021-09-11T00:00:00</td>
      <td>2:39</td>
      <td>...</td>
      <td>Unspecified</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>4455765</td>
      <td>Sedan</td>
      <td>Sedan</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>1</th>
      <td>row-t9dc~q8a7~jwk4</td>
      <td>00000000-0000-0000-504A-3882B5C655F7</td>
      <td>0</td>
      <td>1648594368</td>
      <td>None</td>
      <td>1648594369</td>
      <td>None</td>
      <td>{ }</td>
      <td>2022-03-26T00:00:00</td>
      <td>11:45</td>
      <td>...</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>4513547</td>
      <td>Sedan</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>2</th>
      <td>row-h8ny_qxbv_ezwp</td>
      <td>00000000-0000-0000-FFEC-C2F092D6EF34</td>
      <td>0</td>
      <td>1699314730</td>
      <td>None</td>
      <td>1699314738</td>
      <td>None</td>
      <td>{ }</td>
      <td>2023-11-01T00:00:00</td>
      <td>1:29</td>
      <td>...</td>
      <td>Unspecified</td>
      <td>Unspecified</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>4675373</td>
      <td>Moped</td>
      <td>Sedan</td>
      <td>Sedan</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
<p>3 rows × 37 columns</p>
</div>




```python
# ── Preprocessing (carried over from Checkpoint 2) ────────────────────────────
# Drop Socrata bookkeeping columns
df = df.drop(columns=[c for c in df.columns if c.startswith(":")])

# Standardize string values. select_dtypes(include="object") can include columns
# that are all-null (and therefore inferred as float, not string), so we only
# apply .str methods to columns pandas actually recognizes as string-typed.
text_cols = [
    c for c in df.select_dtypes(include="object").columns
    if pd.api.types.infer_dtype(df[c], skipna=True) == "string"
]
df[text_cols] = df[text_cols].apply(lambda col: col.str.strip().str.upper())

# Numeric conversions
for col in ["number_of_persons_injured", "number_of_persons_killed",
            "number_of_pedestrians_injured", "number_of_pedestrians_killed",
            "number_of_cyclist_injured", "number_of_cyclist_killed",
            "number_of_motorist_injured", "number_of_motorist_killed",
            "latitude", "longitude", "zip_code"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Datetime
df["crash_date"] = pd.to_datetime(df["crash_date"], errors="coerce")
df["hour"] = pd.to_datetime(df["crash_time"], format="%H:%M", errors="coerce").dt.hour

# Derived target variable
df["fatal_crash"] = (df["number_of_persons_killed"] > 0).astype(int)

print(f"Clean shape: {df.shape}")
print(f"Fatal crashes: {df['fatal_crash'].sum()} ({df['fatal_crash'].mean():.2%})")
```

    /var/folders/_d/1z4w9tnj32v6zhrgkqywx42r0000gn/T/ipykernel_37683/3765497005.py:9: Pandas4Warning: For backward compatibility, 'str' dtypes are included by select_dtypes when 'object' dtype is specified. This behavior is deprecated and will be removed in a future version. Explicitly pass 'str' to `include` to select them, or to `exclude` to remove them and silence this warning.
    See https://pandas.pydata.org/docs/user_guide/migration-3-strings.html#string-migration-select-dtypes for details on how to write code that works with pandas 2 and 3.
      c for c in df.select_dtypes(include="object").columns


    Clean shape: (2269187, 31)
    Fatal crashes: 3469 (0.15%)


---
## 3. Exploratory Data Analysis

We present three conclusions drawn from the data using statistical hypothesis testing, carried
forward from Checkpoint 2:

1. Is fatal crash status independent of the vehicle type involved?
2. Does the mean number of injuries per crash during rush hour differ significantly from non-rush-hour crashes?
3. Is there a difference in the number of persons killed at the city's highest-accident intersections compared to other intersections?

### 3.1 Hypothesis 1 — Vehicle Type and Fatal Crash Risk

We test whether fatal crash status is independent of the primary vehicle type involved. To make
the comparison more reliable, we only include common vehicle types with at least 1,000 crashes.

**H0:** Fatal crash status is independent of vehicle type.
**H1:** Fatal crash status is associated with vehicle type.

We use a **chi-square test of independence** because both variables are categorical: vehicle type
and whether the crash involved at least one death.


```python
from scipy.stats import chi2_contingency
import pandas as pd
import matplotlib.pyplot as plt

vehicle_cols = [
    "vehicle_type_code1",
    "vehicle_type_code2",
    "vehicle_type_code_3",
    "vehicle_type_code_4",
    "vehicle_type_code_5"
]

# Make sure fatal_crash exists
df["fatal_crash"] = df["number_of_persons_killed"] > 0

# Keep crash ID, fatal status, and vehicle columns
vehicle_involved_df = df[["collision_id", "fatal_crash"] + vehicle_cols].copy()

# Reshape so each involved vehicle gets its own row
vehicle_long = vehicle_involved_df.melt(
    id_vars=["collision_id", "fatal_crash"],
    value_vars=vehicle_cols,
    var_name="vehicle_position",
    value_name="vehicle_type"
)

# Clean vehicle type values
vehicle_long = vehicle_long.dropna(subset=["vehicle_type"])
vehicle_long["vehicle_type"] = vehicle_long["vehicle_type"].str.title().str.strip()

vehicle_long.head()

# Keep only common vehicle types
vehicle_counts = vehicle_long["vehicle_type"].value_counts()
common_vehicle_types = vehicle_counts[vehicle_counts >= 1000].index

vehicle_long_common = vehicle_long[
    vehicle_long["vehicle_type"].isin(common_vehicle_types)
].copy()

# Contingency table
fatal_table = pd.crosstab(
    vehicle_long_common["vehicle_type"],
    vehicle_long_common["fatal_crash"]
)

fatal_table.columns = ["Non-fatal crash", "Fatal crash"]

# Chi-square test
chi2, p_value, dof, expected = chi2_contingency(fatal_table)

print("Chi-square statistic:", chi2)
print("p-value:", p_value)
print("Degrees of freedom:", dof)
```

    Chi-square statistic: 7253.812905760401
    p-value: 0.0
    Degrees of freedom: 39



```python
fatal_rates = (
    vehicle_long_common.groupby("vehicle_type")["fatal_crash"]
    .mean()
    .sort_values(ascending=False)
    .head(15)
)

plt.figure(figsize=(12, 6))
fatal_rates.plot(kind="bar")

plt.title("Fatal Crash Rate by Involved Vehicle Type")
plt.xlabel("Vehicle Type")
plt.ylabel("Fatal Crash Rate")
plt.gca().yaxis.set_major_formatter(lambda x, pos: f"{x:.1%}")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()
```


    
![png](checkpoint3_files/checkpoint3_8_0.png)
    


The chi-square test produced a chi-square statistic of 7253.81 with 39 degrees of freedom. The
p-value was reported as 0.0, which means it is extremely small, not literally zero. Since this
p-value is less than the significance level of 0.05, we reject the null hypothesis.

This suggests that fatal crash status is not independent of involved vehicle type. In other
words, the fatal crash rate differs across vehicle types in this dataset.

The plot shows that motorcycles, motorbikes, and motorscooters had some of the highest fatal
crash involvement rates among the common vehicle types. Motorcycle had the highest fatal crash
rate in this analysis, at about 1.7%. Other vehicle types such as E-Bike, Tanker, Dump, and
E-Scooter also appeared among the higher-risk groups.

However, this result does not prove that vehicle type directly causes fatal crashes. Vehicle
type may be related to other factors such as speed, road location, crash type, driver behavior,
exposure, or whether the person is protected inside a vehicle. Therefore, this analysis should
be interpreted as an association between vehicle type involvement and fatal crash status, not
as proof of causation.

### 3.2 Hypothesis 2 — Rush Hour vs. Non-Rush-Hour Injuries

We test whether the mean number of injuries per crash during rush hours (7–10 AM and 3–6 PM) is
significantly different from the mean number of injuries during non-rush-hour crashes.

**H0:** The mean number of persons injured per crash is the same during rush hour and non-rush hour.
**H1:** The mean number of persons injured per crash is different between rush hour and non-rush hour.

We use an **independent-samples t-test** since we are comparing the means of a continuous
variable (injuries per crash) between rush-hour crashes and non-rush-hour crashes.


```python
rush_am = df[df["hour"].between(7, 10)]["number_of_persons_injured"].dropna()
rush_pm = df[df["hour"].between(15, 18)]["number_of_persons_injured"].dropna()
nonrush = df[~df["hour"].between(7, 10) & ~df["hour"].between(15, 18)]["number_of_persons_injured"].dropna()

t_stat_am, p_value_am = ttest_ind(rush_am, nonrush, equal_var=True)
t_stat_pm, p_value_pm = ttest_ind(rush_pm, nonrush, equal_var=True)

print("AM Rush Hour")
print("Mean injuries :", round(rush_am.mean(), 3))
print("T-stats :", round(t_stat_am, 3))
print("p-value :", round(p_value_am, 3))
if p_value_am < 0.05:
    print("Result: Null Hypothesis does not stand")
else:
    print("Result: Null hypothesis stands.")

print()
print("PM Rush Hour")
print("Mean injuries :", round(rush_pm.mean(), 3))
print("T-stats :", round(t_stat_pm, 3))
print("p-value :", round(p_value_pm, 3))
if p_value_pm < 0.05:
    print("Result: Null Hypothesis does not stand")
else:
    print("Result: Null hypothesis stands.")

print()
print("Non-rush hour mean injuries:", nonrush.mean())
```

    AM Rush Hour
    Mean injuries : 0.284
    T-stats : -52.202
    p-value : 0.0
    Result: Null Hypothesis does not stand
    
    PM Rush Hour
    Mean injuries : 0.331
    T-stats : -17.555
    p-value : 0.0
    Result: Null Hypothesis does not stand
    
    Non-rush hour mean injuries: 0.35121364979199743



```python
hourly_mean = df.groupby("hour")["number_of_persons_injured"].mean()

bar_colors = ["red" if (7 <= h <= 10 or 15 <= h <= 18) else "green" for h in hourly_mean.index]

plt.figure(figsize=(10, 4))
hourly_mean.plot(kind="bar", color=bar_colors)
plt.title("Mean Injuries by Hour of Day")
plt.xlabel("Hour of Day")
plt.ylabel("Mean Persons Injured per Crash")
plt.xticks(rotation=0, ha="right")
plt.tight_layout()
plt.show()

hourly_crashes = df.groupby("hour")["collision_id"].count()

bar_colors = ["red" if (7 <= h <= 10 or 15 <= h <= 18) else "green" for h in hourly_crashes.index]

plt.figure(figsize=(10, 4))
hourly_crashes.plot(kind="bar", color=bar_colors)
plt.title("Crash Count by Hour of Day")
plt.xlabel("Hour of Day")
plt.ylabel("Number of Crashes")
plt.xticks(rotation=0, ha="right")
plt.tight_layout()
plt.show()
```


    
![png](checkpoint3_files/checkpoint3_12_0.png)
    



    
![png](checkpoint3_files/checkpoint3_12_1.png)
    


The t-test produced a t-statistic of -52.20 for the morning rush hour (7–10 AM) and -17.56 for
the afternoon rush hour (3–6 PM). In both cases, the p-values were around 0.0, well below the
significance level of 0.05. Because of this, we reject the null hypothesis.

This means there is a statistically significant difference in the average number of injuries
per crash between rush hour and non-rush-hour times. In other words, crashes that happen during
rush hour do not have the same average injury rate as those that happen at non-rush-hour times
of day.

Looking at the graph, the average number of injuries per crash during the morning rush hour was
about 0.28, while the afternoon rush hour averaged around 0.33. Both of these values were lower
than the non-rush-hour average of 0.35 injuries per crash. Even though more crashes happen
during rush hour because there are more vehicles on the road, the crashes themselves are, on
average, *less* severe — the opposite of what we initially expected.

It is important to remember that these results only show a relationship, not a cause-and-effect
connection. Rush hour does not necessarily cause fewer injuries. Other factors, such as slower
traffic speeds due to congestion, increased driver awareness, different types of collisions, or
changing road conditions, could all contribute to the lower average number of injuries. Overall,
the analysis suggests that time of day does matter for crash severity.

### 3.3 Hypothesis 3 — High-Accident Intersections and Fatality Rates

We test whether the number of persons killed at a high-accident intersection is significantly
different from a non-high-accident intersection, comparing the top 5 intersections with the
most accidents against all other intersections.

**H0:** There is no significant difference in the number of people killed at top-5 high-accident
intersections compared to non-top-5 intersections.
**H1:** There is a significant difference in the number of people killed at top-5 high-accident
intersections compared to non-top-5 intersections.

We use the **Mann-Whitney U test** because the number of persons killed per crash is
non-normally distributed (mostly zeros with rare high values), and we want to compare ranks
rather than assume a normal distribution.


```python
# Hypothesis 3: Top high-accident intersections vs non-top intersections

h3_df = df.copy()

# Clean street columns
h3_df["on_street_name"] = h3_df["on_street_name"].fillna("").astype(str).str.strip().str.lower()
h3_df["off_street_name"] = h3_df["off_street_name"].fillna("").astype(str).str.strip().str.lower()

# Keep only rows where both street names exist
h3_df = h3_df[
    (h3_df["on_street_name"] != "") &
    (h3_df["off_street_name"] != "")
].copy()

print("Rows after removing missing streets:", len(h3_df))

# Sort street pairs row-by-row so flipped intersections count together
street_pairs = np.sort(
    h3_df[["on_street_name", "off_street_name"]].values,
    axis=1
)

h3_df["street_1"] = street_pairs[:, 0]
h3_df["street_2"] = street_pairs[:, 1]

# Count crashes per intersection
intersections = (
    h3_df
    .groupby(["street_1", "street_2"])
    .size()
    .sort_values(ascending=False)
)

print("Number of unique intersections:", len(intersections))
print(intersections.head(10))

# Top 5 intersections with the most accidents
top_intersections = intersections.head(5).index

# Create tuple column
h3_df["top_intersections"] = list(zip(h3_df["street_1"], h3_df["street_2"]))

# Make sure deaths are numeric
h3_df["number_of_persons_killed"] = pd.to_numeric(
    h3_df["number_of_persons_killed"],
    errors="coerce"
).fillna(0)

# Get the persons killed from top intersections and non-top intersections
top_persons_killed = h3_df[
    h3_df["top_intersections"].isin(top_intersections)
]["number_of_persons_killed"]

diff_persons_killed = h3_df[
    ~h3_df["top_intersections"].isin(top_intersections)
]["number_of_persons_killed"]

print("Top sample size:", len(top_persons_killed))
print("Non-top sample size:", len(diff_persons_killed))

# Test difference using Mann-Whitney U
mwu_stat, p_value_man = mannwhitneyu(
    top_persons_killed,
    diff_persons_killed,
    alternative="two-sided"
)

print("Mann-Whitney U statistic:", round(mwu_stat, 3))
print("p-value:", round(p_value_man, 3))

if p_value_man < 0.05:
    print("Result: Rejected the Null Hypothesis.")
else:
    print("Result: Failed to reject the Null Hypothesis.")
```

    Rows after removing missing streets: 1398677
    Number of unique intersections: 82620
    street_1                   street_2           
    flatbush avenue extension  tillary street         1211
    bruckner boulevard         east 138 street        1106
    brookville boulevard       rockaway boulevard     1067
    flatbush avenue            grand army plaza       1028
    major deegan expressway    west fordham road       947
    bruckner boulevard         hunts point avenue      908
    atlantic avenue            pennsylvania avenue     882
    2 avenue                   east 59 street          858
    linden boulevard           pennsylvania avenue     804
    queens boulevard           woodhaven boulevard     754
    dtype: int64
    Top sample size: 5359
    Non-top sample size: 1393318
    Mann-Whitney U statistic: 3734239193.5
    p-value: 0.683
    Result: Failed to reject the Null Hypothesis.



```python
# Plot intersections with the most deaths

deaths = (
    h3_df
    .groupby(["street_1", "street_2"])["number_of_persons_killed"]
    .sum()
    .sort_values(ascending=False)
)

top_10_intersections = deaths.head(10)

street_names = [
    f"{s1.title()} & {s2.title()}"
    for s1, s2 in top_10_intersections.index
]

counts = top_10_intersections.to_numpy()

plt.figure(figsize=(10, 4))

plt.barh(street_names, counts)

plt.title("Number of Deaths at Top Intersections")
plt.xlabel("Number of Deaths")
plt.ylabel("Intersection")

plt.tight_layout()
plt.show()
```


    
![png](checkpoint3_files/checkpoint3_16_0.png)
    


The Mann-Whitney U test resulted in a p-value of 0.683. Since p ≥ 0.05, we fail to reject the
null hypothesis.

This means there is not enough statistical evidence to say that crashes at the top-5
high-accident intersections have a significantly different number of deaths compared to crashes
at non-top-5 intersections.

Even though some intersections have far more crashes overall, this does not necessarily mean
each crash at those intersections is more deadly. Most crashes have zero deaths, so the number
of deaths per crash stays very low in both groups. The plot shows the intersections with the
highest *total* number of deaths, which helps illustrate that fatal crashes are rare and
concentrated in a small number of intersections in absolute terms — but this doesn't translate
into a higher *per-crash* fatality rate at those specific locations.

---
## 4. Primary Analysis — Machine Learning

Our Data Analysis showed that vehicle type (Hypothesis 1) and time of day (Hypothesis 2) are both
significantly associated with crash outcomes, while intersection level crash frequency
(Hypothesis 3) is not. Our research question asks *whether* a crash will be fatal and
*which* factors drive that risk, so the regression doesn't fit a categorical target, and clustering wouldn't let us predict fatality
for a new crash or rank feature importance.

We chose Random Forest classification because it works well with both categorical and numerical data, captures complex relationships without requiring strong assumptions, and shows which features are most important in predicting fatal crashes.


```python
# Feature selection
FEATURE_COLS = [
    "hour",
    "number_of_persons_injured",
    "number_of_pedestrians_injured",
    "number_of_cyclist_injured",
    "number_of_motorist_injured",
    "borough",
    "vehicle_type_code1",
    "contributing_factor_vehicle_1",
]
TARGET_COL = "fatal_crash"

ml_df = df[FEATURE_COLS + [TARGET_COL]].dropna()
print(f"ML dataset shape: {ml_df.shape}")
print(f"Class balance:\n{ml_df[TARGET_COL].value_counts(normalize=True)}")
```

    ML dataset shape: (1562184, 9)
    Class balance:
    fatal_crash
    False    0.998678
    True     0.001322
    Name: proportion, dtype: float64



```python
# Converting text to numbers for Random Forest and keeping the top categories for
# each column.
cat_cols = ["borough", "vehicle_type_code1", "contributing_factor_vehicle_1"]

K = 20
for col in cat_cols:
    top_k = ml_df[col].value_counts().head(K).index
    ml_df[col] = ml_df[col].where(ml_df[col].isin(top_k), other="OTHER")

ml_encoded = pd.get_dummies(ml_df, columns=cat_cols, drop_first=True)

X = ml_encoded.drop(columns=[TARGET_COL])
y = ml_encoded[TARGET_COL]

print(f"Feature matrix shape: {X.shape}")
```

    Feature matrix shape: (1562184, 48)



```python
# Train / test split (80/20)
seed = 42
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=seed, stratify=y
)
print(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")
```

    Train: 1249747 rows | Test: 312437 rows



```python
# Model
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight="balanced",
    random_state=seed,
    n_jobs=-1
)
```


```python
# Cross-validation on the training set
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
cv_scores = cross_val_score(rf, X_train, y_train, cv=skf, scoring="roc_auc")
print(f"CV ROC-AUC: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
```

    CV ROC-AUC: 0.781 (+/- 0.011)



```python
# Train and evaluate test set
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print(classification_report(y_test, y_pred))
```

    Accuracy: 0.814
                  precision    recall  f1-score   support
    
           False       1.00      0.81      0.90    312024
            True       0.00      0.58      0.01       413
    
        accuracy                           0.81    312437
       macro avg       0.50      0.70      0.45    312437
    weighted avg       1.00      0.81      0.90    312437
    


---
## 5. Visualization
**── Plot 1: Confusion Matrix ──────────────────────────────────────────────────**

The confusion matrix below illustrates how well our Random Forest (RF) classifier was able to correctly predict `Fatal` and `Non-Fatal` crashes on the test dataset. Our RF model correctly classified almost all Non-Fatal crashes as Non-Fatal (precision), but only correctly classified ~81% of all Non-Fatal crashes (recall).

When it came to identifying Fatal crashes, our model performed poorly. Only ~58% of Fatal crashes out of all Fatal crashes were correctly identified, and classified ~0.06% of Fatal crashes that were actually Non-Fatal.

This reveals that our RF model is severely underfitted for Fatal crashes. We can see why this is happening based on our dataset's class distribution: ~99.8% of the samples are Non-Fatal while ~0.01% are Fatal. This makes it difficult for the decision trees in RF to learn the natural splitting of features in Fatal samples.


The Random Forest (`rf`) is already trained on `X_train`/`y_train` and evaluated on `X_test`/`y_test`
from Section 4 — use those directly below.


```python
ConfusionMatrixDisplay.from_estimator(rf, X_test, y_test, display_labels=["Non-Fatal", "Fatal"])
```




    <sklearn.metrics._plot.confusion_matrix.ConfusionMatrixDisplay at 0x3fe1a8dd0>




    
![png](checkpoint3_files/checkpoint3_26_1.png)
    


**── Plot 2: Feature Importances (Random Forest)───────────────────────────────**

The bar chart below indicates which features provided the most Information Gain across all the Decision Trees within the Random Forest model. Based on the results, the most important factor was the time of day (hour). Motorcycles provided the most out of all vehicle types, which was double compared to sedans. Then, driving behaviors such as disregarding traffic control, driving unsafely, and failure to yield the right of way were top contributors for decreasing the impurity/distinguishing between the types of crashes. Lastly, the number of persons injured also provided more information; this could be due to persons killed being a subset of person injured, but further exploration and testing would be required to verify any correlation.


```python
rf_df = pd.DataFrame({
    "Features" : X.columns,
    "Importance" : rf.feature_importances_
}).sort_values("Importance", ascending=True)

plt.figure()
plt.title("Top 15 Most Important Features")
plt.xlabel("Importance")
plt.ylabel("Features")

plt.barh(rf_df["Features"].tail(15), rf_df["Importance"].tail(15), color="darkblue")
```




    <BarContainer object of 15 artists>




    
![png](checkpoint3_files/checkpoint3_28_1.png)
    


**── Plot 3: ROC curve ──────────────────────────────────────────────────**

The *Receiver Operating Characteristic* is the line drawn, which shows the how the adjustment of the confidence threshold affects the classification of data samples in the dataset. The *Area Under the Curve* returns a value between 0 and 1, and we found that 0.78 was calculated. That means, we should adjust the RF model to have a confidence threshold of 0.78 before it can decide the classification of a data sample. By changing the threshold to 0.78, we will be able to find the a balance between the True Positive Rate and False Positive Rate for our model. This will improve (decrease) the number of predictions for Non-Fatal crashes that our RF model makes where the true classification of the sample is a Fatal crash. Since we would like to maximize our model's ability to identify Fatal crashes as actual Fatal crashes, this would be an important adjusted to make.



```python
RocCurveDisplay.from_estimator(rf, X_test, y_test, name="Random Forest")
```




    <sklearn.metrics._plot.roc_curve.RocCurveDisplay at 0x443398f90>




    
![png](checkpoint3_files/checkpoint3_30_1.png)
    


---
## 6. Insights and Conclusions

**[TODO: Write 3–5 paragraphs addressing the points below. Delete these prompts when done.]**

- **Answer your research questions**: What did the ML model reveal about which factors predict crash fatality? Did the results confirm or surprise you relative to the EDA findings?
- **Model performance**: How well did the model perform (accuracy, precision, recall, AUC)? What are the limitations? (class imbalance, missing data, feature gaps)
- **Real-world implications**: What should city planners, law enforcement, or drivers take away? Are there specific boroughs, vehicle types, or times of day that warrant targeted intervention?
- **Future work**: What would you do with more time? (more features, deep learning, spatial analysis with `geopandas`, time-series forecasting, etc.)
- **Informed reader check**: After reading this tutorial, does a reader unfamiliar with NYC traffic data now understand the problem, the data, and the findings? Would a data-science-literate reader learn something new?
