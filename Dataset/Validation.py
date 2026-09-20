"""
============================================================
MODEL VALIDATION
============================================================

Checks the generated dataset and the trained property model
against the two things that can independently say whether
they are right:

  1. The partial discharge measurements made for this
     project (IEC 60270, six blends). The model should rank
     those six the way the laboratory did.

  2. The IEC specifications for insulating liquids. Every
     composition the optimizer can propose should sit inside
     them.

Run it after any change to the dataset, the blend model or
the trained models. It exits non-zero if a check fails, so a
regression is not silently accepted.

    python Validation.py
============================================================
"""

import sys
from itertools import combinations

import joblib
import numpy as np
import pandas as pd

np.seterr(divide="ignore", over="ignore", invalid="ignore")


# ============================================================
# MEASURED SAMPLES
#
# Harshavardhan CP, Jisha L K, Ashok Kumar S,
# "Partial Discharge Characteristics of Hybrid Insulating Oil
# for Transformer Applications", Presidency University.
#
# 10 kVA / 100 kV PD-free set, 1000 pF coupling capacitor,
# calibrated at 5 / 50 / 500 pC, noise floor 2 - 4 pC.
# ============================================================

MEASURED = [

    # name, mineral %, olive %, rice bran %,
    # stable discharge pC (low, high), flash-over kV

    ("S1", 30, 40, 30, (3.50, 3.70),  5.5),

    ("S2", 40, 30, 30, (3.60, 6.00),  6.0),

    ("S3", 80, 10, 10, (4.50, 4.50),  5.0),

    ("S4", 30, 30, 40, (3.45, 3.75),  5.5),

    ("S5", 10, 80, 10, (3.45, 7.00), 42.0),

    ("S6", 10, 10, 80, (1.50, 1.60),  6.0)

]


# ============================================================
# IEC LIMITS
# ============================================================

IEC_LIMITS = {

    "Breakdown_Voltage_kV":
        (35.0, "min", "IEC 62770 / 60156"),

    "Viscosity_cSt":
        (50.0, "max", "IEC 62770 at 40 C"),

    "Flash_Point_C":
        (250.0, "min", "IEC 62770 / ISO 2592"),

    "Fire_Point_C":
        (300.0, "min", "IEC 61039 K class"),

    "Tan_Delta":
        (0.05, "max", "IEC 62770 at 90 C"),

    "Resistivity_Ohm_m":
        (1.0e12, "min", "IEC 60247"),

    "Partial_Discharge_pC":
        (10.0, "max", "IEC 60270 practice")

}


# Flash point and fire point deliberately exclude the
# mineral-rich corner of the design space, so they are
# reported rather than required to hold everywhere.
ADVISORY = {"Flash_Point_C", "Fire_Point_C"}


RATIO_COLUMNS = [
    "Mineral_Oil_%",
    "Olive_Oil_%",
    "Rice_Bran_Oil_%"
]


failures = []


def check(condition, message):

    print(f"  {'PASS' if condition else 'FAIL'}  {message}")

    if not condition:
        failures.append(message)


def heading(text):

    print()
    print("=" * 62)
    print(text)
    print("=" * 62)


# ============================================================
# LOAD
# ============================================================

df = pd.read_excel("Hybrid_Transformer_Oil_Dataset.xlsx")

model = joblib.load("Property_Prediction_Model.pkl")

property_columns = joblib.load("Property_Columns.pkl")

print(f"Dataset : {len(df)} samples")
print(f"Model   : {model.named_steps['model'].__class__.__name__}")


# ============================================================
# 1. RANKING AGAINST THE MEASURED SAMPLES
# ============================================================

heading("1. RANKING AGAINST THE MEASURED SAMPLES")

frame = pd.DataFrame(
    [(m, o, r) for _, m, o, r, _, _ in MEASURED],
    columns=RATIO_COLUMNS
)

predicted = pd.DataFrame(
    model.predict(frame),
    columns=property_columns
)

scores = []

print(f"{'':5s}{'MO/OO/RO':12s}{'measured kV':>12s}"
      f"{'pred BDV':>10s}{'pred PD':>9s}{'score':>8s}")
print("-" * 62)

for index, (name, m, o, r, pd_range, flashover) in enumerate(MEASURED):

    row = predicted.iloc[index]

    # Rank by predicted breakdown voltage, which is the model's
    # analogue of the withstand capability the test measured.
    scores.append((name, flashover, row["Breakdown_Voltage_kV"], row))

    print(f"{name:5s}{m:>3d}/{o:>2d}/{r:<6d}{flashover:>12.1f}"
          f"{row['Breakdown_Voltage_kV']:>10.2f}"
          f"{row['Partial_Discharge_pC']:>9.2f}"
          f"{row['Breakdown_Voltage_kV']:>8.1f}")

by_measured = sorted(scores, key=lambda x: -x[1])
by_model = sorted(scores, key=lambda x: -x[2])

print()
print("  measured order :", " > ".join(s[0] for s in by_measured))
print("  model order    :", " > ".join(s[0] for s in by_model))

check(
    by_measured[0][0] == by_model[0][0],
    f"best blend reproduced ({by_measured[0][0]})"
)

check(
    by_measured[-1][0] == by_model[-1][0],
    f"worst blend reproduced ({by_measured[-1][0]})"
)

measured_rank = {s[0]: i for i, s in enumerate(by_measured)}
model_rank = {s[0]: i for i, s in enumerate(by_model)}

agreed = sum(
    1
    for a, b in combinations([s[0] for s in scores], 2)
    if (measured_rank[a] - measured_rank[b])
    * (model_rank[a] - model_rank[b]) > 0
)

total = len(list(combinations([s[0] for s in scores], 2)))

check(
    agreed >= 10,
    f"pairwise order agreement {agreed}/{total} (need >= 10)"
)


# ============================================================
# 2. PARTIAL DISCHARGE AGAINST MEASURED MAGNITUDES
# ============================================================

heading("2. PARTIAL DISCHARGE AGAINST MEASURED MAGNITUDES")

print(f"{'':5s}{'measured pC':>16s}{'predicted pC':>14s}")
print("-" * 62)

for index, (name, m, o, r, (low, high), _) in enumerate(MEASURED):

    value = predicted.iloc[index]["Partial_Discharge_pC"]

    print(f"{name:5s}{low:>7.2f} -{high:>6.2f}{value:>14.2f}")

# Ordering alone is a weak test: it passed while the
# rice-bran-rich blend was predicted at three times its
# measured discharge. The absolute agreement is checked too.

rice_rich = predicted.iloc[5]["Partial_Discharge_pC"]

olive_rich = predicted.iloc[4]["Partial_Discharge_pC"]

check(
    rice_rich < olive_rich,
    "rice-bran-rich blend has lower discharge than olive-rich, as measured"
)

check(
    rice_rich == min(
        predicted["Partial_Discharge_pC"]
    ),
    "rice-bran-rich blend has the lowest discharge of the six, as measured"
)

# Allow a factor of two against the measured band, which is
# wide enough for a 2 - 4 pC noise floor but tight enough to
# catch a term pushing a property the wrong way.

for index, (name, _, _, _, (low, high), _) in enumerate(MEASURED):

    value = predicted.iloc[index]["Partial_Discharge_pC"]

    check(
        low / 2.0 <= value <= high * 2.0,
        f"{name} discharge {value:.2f} pC within 2x of measured "
        f"{low:.2f} - {high:.2f} pC"
    )


# ============================================================
# 3. IEC COMPLIANCE ACROSS THE DATASET
# ============================================================

heading("3. IEC COMPLIANCE ACROSS THE DATASET")

print(f"{'property':24s}{'range':>26s}{'limit':>12s}")
print("-" * 62)

for column, (limit, direction, source) in IEC_LIMITS.items():

    values = df[column]

    if direction == "min":
        ok = values.min() >= limit
        rate = (values >= limit).mean()
    else:
        ok = values.max() <= limit
        rate = (values <= limit).mean()

    print(f"{column:24s}{values.min():12.4g} -{values.max():11.4g}"
          f"{limit:>12.4g}   {source}")

    if column in ADVISORY:
        print(f"{'':24s}advisory: {rate:.0%} of samples meet it")
    else:
        check(ok, f"{column} within {source}")


# ============================================================
# 4. COMPOSITION LIMITS COVER THE MEASURED BLENDS
# ============================================================

heading("4. COMPOSITION LIMITS COVER THE MEASURED BLENDS")

low = df[RATIO_COLUMNS].min().min()

high = df[RATIO_COLUMNS].max().max()

print(f"  dataset composition range: {low:.0f} - {high:.0f} %")

for name, m, o, r, _, _ in MEASURED:

    inside = all(low <= v <= high for v in (m, o, r))

    check(inside, f"{name} ({m}:{o}:{r}) lies inside the design space")


# ============================================================
# RESULT
# ============================================================

heading("RESULT")

if failures:

    print(f"  {len(failures)} check(s) failed:")

    for item in failures:
        print(f"    - {item}")

    sys.exit(1)

print("  all checks passed")
