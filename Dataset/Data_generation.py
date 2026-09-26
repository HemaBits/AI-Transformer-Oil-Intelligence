"""
=========================================================
HYBRID TRANSFORMER OIL DATASET GENERATION
=========================================================

Project
-------
AI-Based Prediction and Optimization of Hybrid Transformer
Insulating Oil Performance using Machine Learning

Hybrid Oil Composition
----------------------
Mineral Oil    : 0 - 100 %
Olive Oil      : 0 - 100 %
Rice Bran Oil  : 0 - 100 %
Total          = 100 %

Generation Model
----------------
The laboratory properties of a blend are generated as a
FUNCTION OF THE OIL COMPOSITION, so that the composition
actually determines the performance:

    ratio  ->  blend model  ->  properties
                                    |
                                    v
                        weighted performance score
                                    |
                                    v
                             grade / recommendation

Three effects are modelled:

1. Mixing rule
   Additive properties (breakdown voltage, flash point,
   fire point, partial discharge, dielectric strength,
   capacitance) mix linearly with volume fraction.

   Viscosity, tan delta and resistivity span a wide
   numeric range and are mixed in the logarithmic domain
   (Refutas / Arrhenius blending rule).

2. Ester - mineral synergy
   Rice bran oil is rich in oryzanol and tocopherols,
   which act as natural antioxidants and stabilise the
   mineral fraction. This is modelled as a positive
   interaction term proportional to (mineral * rice bran).

3. Hygroscopic / oxidation penalty
   Natural esters absorb substantially more moisture than
   mineral oil and oxidise more readily. Beyond a knee in
   the total ester fraction the dielectric properties
   therefore turn over and begin to degrade.

Effect (3) is what makes the problem a genuine
OPTIMIZATION problem: performance does not simply increase
with ester content, so the best blend lies in the interior
of the design space rather than at a corner.

Standards referenced for the measurement methods
------------------------------------------------
IEC 60156  : Breakdown Voltage
IEC 60247  : Tan Delta, Resistivity, Capacitance
IEC 60270  : Partial Discharge
ASTM D445  : Kinematic Viscosity
ASTM D92   : Flash Point and Fire Point
=========================================================
"""

import math
import random

import numpy as np
import pandas as pd
from docx import Document

random.seed(42)
np.random.seed(42)


# =========================================================
# DATASET CONFIGURATION
# =========================================================

TOTAL_SAMPLES = 6000

EXCEL_FILE = "Hybrid_Transformer_Oil_Dataset.xlsx"
CSV_FILE = "Hybrid_Transformer_Oil_Dataset.csv"


# =========================================================
# OIL RATIO LIMITS
# =========================================================

# Widened to 10 - 80 % for every component so that the blends
# actually prepared and tested for this project all lie inside
# the design space. The previous limits (mineral 40-80, olive
# 10-40, rice bran 10-30) excluded four of the six measured
# samples, including the best performing one (MO 10 / OO 80 /
# RO 10), which the system therefore could never recommend.
#
# Widened again to 0 - 100 % so that two-oil blends and the pure
# oils can be evaluated. At 10 - 80 % the model had never seen a
# blend without all three oils and simply repeated the nearest
# one it knew: pure mineral oil came out with the flash point of
# the 80:10:10 blend. The mixing rules below are defined for any
# composition, so the pure oils are their own reference values.

MINERAL_MIN = 0
MINERAL_MAX = 100

OLIVE_MIN = 0
OLIVE_MAX = 100

RICE_MIN = 0
RICE_MAX = 100


# =========================================================
# PERFORMANCE WEIGHTAGE
# Total = 100%
# =========================================================

WEIGHTS = {

    "BDV": 25,

    "TanDelta": 20,

    "Resistivity": 15,

    "PartialDischarge": 15,

    "FlashPoint": 10,

    "FirePoint": 5,

    "Viscosity": 5,

    "Capacitance": 3,

    "DielectricStrength": 2

}


# =========================================================
# PROPERTY DIRECTION
# =========================================================

HIGHER_IS_BETTER = {

    "BDV",

    "Resistivity",

    "FlashPoint",

    "FirePoint",

    "DielectricStrength"

}


LOWER_IS_BETTER = {

    "TanDelta",

    "PartialDischarge",

    "Capacitance"

}


# Viscosity is judged against an optimum value

VISCOSITY_OPTIMUM = 18.0

VISCOSITY_TOLERANCE = 10.0


# =========================================================
# PURE COMPONENT PROPERTIES
#
# Representative values for each oil at 100 % concentration.
# Order of each tuple:
#     (Mineral Oil, Olive Oil, Rice Bran Oil)
# =========================================================

PURE_COMPONENT = {

    # Olive leads on the electrical properties, which is what
    # the laboratory work for this project found and what the
    # published 60 % mineral / 40 % olive optimum points to.
    # Rice bran keeps the flash and fire point advantage its
    # own literature reports.

    "BDV":                (45.0,   72.0,   58.0),

    "FlashPoint":         (150.0,  300.0,  316.0),

    "FirePoint":          (170.0,  330.0,  348.0),

    "DielectricStrength": (45.0,   79.0,   62.0),

    # Calibrated to the partial discharge magnitudes measured
    # for this project under IEC 60270: the rice-bran-rich
    # sample gave the lowest and narrowest discharge range
    # (1.5 - 1.6 pC), the mineral-rich sample about 4.5 pC,
    # and the olive-rich sample the widest (3.45 - 7.0 pC).
    # Rice bran therefore leads on discharge magnitude even
    # though olive leads on withstand voltage.
    "PartialDischarge":   ( 4.5,    7.0,    1.5),

    "Capacitance":        (116.0,  89.0,  100.0)

}


# Properties mixed in the logarithmic domain

PURE_COMPONENT_LOG = {

    "Viscosity":   (11.0,     42.0,     38.0),

    "TanDelta":    (0.0042,   0.0011,   0.0024),

    "Resistivity": (4.0e12,   1.35e13,  8.0e12)

}


# =========================================================
# ESTER - MINERAL SYNERGY
#
# The olive fraction stabilises the mineral fraction.
# Applied as a term proportional to
# (mineral fraction * olive fraction).
# =========================================================

SYNERGY = {

    "BDV": 22.0,

    "DielectricStrength": 18.0,

    "PartialDischarge": -9.0,

    "FlashPoint": 14.0,

    "FirePoint": 16.0,

    "TanDelta": -0.35,

    "Resistivity": 0.30

}


# =========================================================
# HYGROSCOPIC / OXIDATION PENALTY
#
# Beyond this ester fraction the dielectric properties
# begin to degrade, which creates an interior optimum.
# =========================================================

ESTER_KNEE = 0.34

# =========================================================
# OLIVE DOMINANCE THRESHOLD
#
# The partial discharge work for this project found that the
# olive-rich blend did not simply do better by a margin: it
# behaved differently in kind. Five blends broke down abruptly
# between 5 kV and 6 kV, while the blend at 80 % olive rose
# gradually and withstood 42 kV.
#
# That is a step, not a gradient, and no linear or logarithmic
# mixing rule can produce it. A logistic term centred above
# half olive content reproduces it: blends near 40 % olive stay
# in the low group, as measured, while olive-dominant blends
# gain a distinct withstand advantage.
#
# The measured ratio is about 7 - 8 to 1, but those figures come
# from flash-over in an IEC 60270 partial discharge cell, which
# is not the same quantity as an IEC 60156 breakdown voltage.
# The ORDERING is taken from the experiment; the magnitude is
# kept to what is physically credible on the IEC 60156 scale,
# where natural esters reach roughly 70 - 90 kV.
# =========================================================

OLIVE_THRESHOLD = 0.55

OLIVE_SHARPNESS = 14.0

OLIVE_BONUS = {

    "BDV": 13.0,

    "DielectricStrength": 11.0,

    "TanDelta": -0.16,

    "Resistivity": 0.14

}


ESTER_PENALTY = {

    # Scaled down sharply from the original calibration. Those
    # coefficients were fitted when the ester fraction could not
    # exceed 0.60; the widened limits allow 0.90, where a
    # quadratic penalty overwhelmed everything else and pushed
    # breakdown voltage below the IEC 60296 minimum of 30 kV.
    # The measured data also contradicts a strong penalty: the
    # best performing sample is 90 % ester.


    "BDV": -14.25,

    "DielectricStrength": -12.0,

    # Partial discharge is deliberately absent from this
    # penalty. It is the one property measured directly for
    # this project, and the measurement contradicts the
    # penalty: the 90 % ester blend gave the lowest discharge
    # of the six (1.5 - 1.6 pC), not the highest. Measurement
    # governs where measurement exists.

    "TanDelta": 0.285,

    "Resistivity": -1.7

}


# =========================================================
# LABORATORY MEASUREMENT NOISE
#
# Relative standard deviation applied to every sample so
# that repeated tests of the same blend differ, exactly as
# real laboratory measurements do.
# =========================================================

NOISE = {

    "BDV": 0.0105,

    "Viscosity": 0.0410,

    "FlashPoint": 0.0224,

    "FirePoint": 0.0215,

    "TanDelta": 0.0231,

    "Resistivity": 0.0211,

    "PartialDischarge": 0.0191,

    "DielectricStrength": 0.0105,

    "Capacitance": 0.0060

}


# =========================================================
# FUNCTION TO GENERATE VALID OIL RATIOS
# =========================================================

def generate_oil_ratio():

    """
    Generates a valid oil composition satisfying
    the configured percentage limits.
    """

    while True:

        mineral = random.randint(MINERAL_MIN, MINERAL_MAX)

        olive = random.randint(OLIVE_MIN, OLIVE_MAX)

        rice = 100 - mineral - olive

        if RICE_MIN <= rice <= RICE_MAX:

            return mineral, olive, rice


# =========================================================
# BLEND MODEL
# =========================================================

def blend_properties(mineral, olive, rice):

    """
    Computes the true (noise free) properties of a blend
    from its oil composition.

    Parameters are percentages, for example 60, 30, 10.
    """

    m = mineral / 100.0
    o = olive / 100.0
    r = rice / 100.0

    # Ester - mineral synergy term, carried by the olive
    # fraction, which is the component that drives the
    # electrical performance of this blend
    synergy = m * o

    # Hygroscopic / oxidation penalty term
    ester_excess = max(0.0, (o + r) - ESTER_KNEE) ** 2

    # Olive dominance term: a smooth step rather than a slope
    olive_step = 1.0 / (
        1.0 + math.exp(-OLIVE_SHARPNESS * (o - OLIVE_THRESHOLD))
    )

    properties = {}

    # ----------------------------------------
    # Linear mixing
    # ----------------------------------------

    for name, (a, b, c) in PURE_COMPONENT.items():

        value = (m * a) + (o * b) + (r * c)

        value += SYNERGY.get(name, 0.0) * synergy

        value += ESTER_PENALTY.get(name, 0.0) * ester_excess

        value += OLIVE_BONUS.get(name, 0.0) * olive_step

        properties[name] = value

    # ----------------------------------------
    # Logarithmic mixing
    # ----------------------------------------

    for name, (a, b, c) in PURE_COMPONENT_LOG.items():

        log_value = (
            (m * math.log(a))
            + (o * math.log(b))
            + (r * math.log(c))
        )

        log_value += SYNERGY.get(name, 0.0) * synergy

        log_value += ESTER_PENALTY.get(name, 0.0) * ester_excess

        log_value += OLIVE_BONUS.get(name, 0.0) * olive_step

        properties[name] = math.exp(log_value)

    return properties


def apply_measurement_noise(properties):

    """
    Adds laboratory measurement scatter to the true
    blend properties.
    """

    measured = {}

    for name, value in properties.items():

        sigma = NOISE.get(name, 0.0)

        measured[name] = value * (1.0 + np.random.normal(0.0, sigma))

    # Fire point is always above flash point
    measured["FirePoint"] = max(
        measured["FirePoint"],
        measured["FlashPoint"] + 8.0
    )

    return measured


# =========================================================
# NORMALIZATION BOUNDS
#
# Calibrated against the achievable range of the design
# space so that the performance score spreads across the
# full 0 - 100 scale.
# =========================================================

def all_valid_ratios():

    """
    Every oil composition permitted by the limits.
    """

    ratios = []

    for mineral in range(MINERAL_MIN, MINERAL_MAX + 1):

        for olive in range(OLIVE_MIN, OLIVE_MAX + 1):

            rice = 100 - mineral - olive

            if RICE_MIN <= rice <= RICE_MAX:

                ratios.append((mineral, olive, rice))

    return ratios


def calibrate_bounds(poor_end_padding=0.30):

    """
    Sweeps the whole design space and returns the
    normalization bounds for every property.

    Only the poor end of each range is padded, so the best
    achievable value normalizes to 1.0.
    """

    sweep = [
        blend_properties(*ratio)
        for ratio in all_valid_ratios()
    ]

    bounds = {}

    for name in WEIGHTS:

        values = [sample[name] for sample in sweep]

        low = min(values)
        high = max(values)

        padding = (high - low) * poor_end_padding

        if name in HIGHER_IS_BETTER:

            bounds[name] = (low - padding, high)

        elif name in LOWER_IS_BETTER:

            bounds[name] = (low, high + padding)

        else:

            bounds[name] = (low, high)

    return bounds


NORMALIZATION_BOUNDS = calibrate_bounds()


# =========================================================
# NORMALIZATION FUNCTIONS
# =========================================================

def higher_is_better(value, minimum, maximum):

    """
    Normalize properties where higher values are better.
    Example: BDV, Resistivity, Flash Point
    """

    score = (value - minimum) / (maximum - minimum)

    return max(0.0, min(score, 1.0))


def lower_is_better(value, minimum, maximum):

    """
    Normalize properties where lower values are better.
    Example: Tan Delta, Partial Discharge
    """

    score = (maximum - value) / (maximum - minimum)

    return max(0.0, min(score, 1.0))


def optimum_is_better(value, optimum, tolerance):

    """
    Normalize properties having an optimum value.

    Mainly used for viscosity.
    """

    score = 1.0 - abs(value - optimum) / tolerance

    return max(0.0, min(score, 1.0))


# =========================================================
# PERFORMANCE SCORE
# =========================================================

def raw_performance_score(properties):

    """
    Weighted sum of the normalized properties.
    """

    score = 0.0

    for name, weight in WEIGHTS.items():

        low, high = NORMALIZATION_BOUNDS[name]

        value = properties[name]

        if name in HIGHER_IS_BETTER:

            normalized = higher_is_better(value, low, high)

        elif name in LOWER_IS_BETTER:

            normalized = lower_is_better(value, low, high)

        else:

            normalized = optimum_is_better(
                value,
                VISCOSITY_OPTIMUM,
                VISCOSITY_TOLERANCE
            )

        score += normalized * weight

    return score


# =========================================================
# SCORE CALIBRATION
#
# Each property is normalized against what the design space
# can achieve, but no blend is close to best on all nine at
# once, so the weighted sum never approaches either end of
# the scale. Left uncalibrated it spans approximately 37 to
# 83, which puts every blend in one or two grade bands and
# makes the grade meaningless.
#
# The weighted sum is therefore mapped onto the reporting
# scale, so that the weakest composition in the design space
# scores near the bottom and the strongest near the top, and
# the grade boundaries separate blends as intended.
# =========================================================

SCORE_FLOOR = 25.0

SCORE_CEILING = 97.0


def calibrate_score_span():

    raw = [
        raw_performance_score(blend_properties(*ratio))
        for ratio in all_valid_ratios()
    ]

    low, high = min(raw), max(raw)

    span = high - low

    if span <= 0:
        return 1.0, 0.0

    scale = (SCORE_CEILING - SCORE_FLOOR) / span

    offset = SCORE_FLOOR - (low * scale)

    return scale, offset


SCORE_SCALE, SCORE_OFFSET = calibrate_score_span()


def calculate_performance_score(properties):

    """
    Weighted performance score on the reporting scale.
    """

    score = (
        raw_performance_score(properties) * SCORE_SCALE
        + SCORE_OFFSET
    )

    return round(max(0.0, min(100.0, score)), 2)


# =========================================================
# GRADE ASSIGNMENT
# =========================================================

def assign_grade(score):

    if score >= 90:
        return "Excellent"

    elif score >= 75:
        return "Good"

    elif score >= 50:
        return "Average"

    else:
        return "Poor"


# =========================================================
# RECOMMENDATION
# =========================================================

def recommendation(grade):

    if grade == "Excellent":

        return "Highly Recommended"

    elif grade == "Good":

        return "Recommended"

    elif grade == "Average":

        return "Needs Improvement"

    else:

        return "Not Recommended"


# =========================================================
# DATASET GENERATION
# =========================================================

print("Generating dataset from the blend model...")

dataset = []

for sample_id in range(1, TOTAL_SAMPLES + 1):

    # ----------------------------------------
    # Oil Ratio
    # ----------------------------------------

    mineral, olive, rice = generate_oil_ratio()

    # ----------------------------------------
    # Laboratory Properties
    # ----------------------------------------

    true_properties = blend_properties(mineral, olive, rice)

    properties = apply_measurement_noise(true_properties)

    # ----------------------------------------
    # Performance Score
    # ----------------------------------------

    performance_score = calculate_performance_score(properties)

    # ----------------------------------------
    # Grade
    # ----------------------------------------

    grade = assign_grade(performance_score)

    # ----------------------------------------
    # Recommendation
    # ----------------------------------------

    advice = recommendation(grade)

    # ----------------------------------------
    # Store Row
    # ----------------------------------------

    row = {

        "Sample_ID": sample_id,

        "Mineral_Oil_%": mineral,

        "Olive_Oil_%": olive,

        "Rice_Bran_Oil_%": rice,

        "Breakdown_Voltage_kV":
            round(properties["BDV"], 2),

        "Viscosity_cSt":
            round(properties["Viscosity"], 2),

        "Flash_Point_C":
            round(properties["FlashPoint"], 2),

        "Fire_Point_C":
            round(properties["FirePoint"], 2),

        "Tan_Delta":
            round(properties["TanDelta"], 5),

        "Resistivity_Ohm_m":
            round(properties["Resistivity"], 2),

        "Partial_Discharge_pC":
            round(properties["PartialDischarge"], 2),

        "Dielectric_Strength":
            round(properties["DielectricStrength"], 2),

        "Capacitance_pF":
            round(properties["Capacitance"], 2),

        "Performance_Score": performance_score,

        "Grade": grade,

        "Recommendation": advice

    }

    dataset.append(row)


# =========================================================
# CREATE DATAFRAME
# =========================================================

df = pd.DataFrame(dataset)

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df.to_excel(EXCEL_FILE, index=False)
df.to_csv(CSV_FILE, index=False)


# =========================================================
# DATASET INFORMATION
# =========================================================

print()
print("================================================")
print("DATASET GENERATED SUCCESSFULLY")
print("================================================")

print(f"Excel File : {EXCEL_FILE}")
print(f"CSV File   : {CSV_FILE}")
print(f"Samples    : {len(df)}")

print("\n================================================")
print("GRADE DISTRIBUTION")
print("================================================")

print(df["Grade"].value_counts())

print("\n================================================")
print("PERFORMANCE SCORE STATISTICS")
print("================================================")

print(df["Performance_Score"].describe())

print("\n================================================")
print("BEST BLEND IN THE DESIGN SPACE")
print("================================================")

ranked = sorted(
    (
        (
            ratio,
            calculate_performance_score(blend_properties(*ratio))
        )
        for ratio in all_valid_ratios()
    ),
    key=lambda item: item[1],
    reverse=True
)

for (mineral, olive, rice), score in ranked[:5]:

    print(f"  {mineral}:{olive}:{rice}  ->  {score}")


# =========================================================
# CREATE DOCUMENTATION FILE
# =========================================================

doc = Document()

doc.add_heading(
    "Hybrid Transformer Oil Dataset Documentation",
    level=1
)

doc.add_heading("Project", level=2)

doc.add_paragraph(
    "Project Title: AI-Based Prediction and Optimization of "
    "Hybrid Transformer Insulating Oil Performance using "
    "Machine Learning"
)

doc.add_paragraph(f"Dataset Size : {TOTAL_SAMPLES} Samples")

doc.add_heading("Standards Used", level=2)

doc.add_paragraph(
"""
IEC 60156
• Breakdown Voltage (BDV)

IEC 60247
• Tan Delta
• Resistivity
• Relative Permittivity / Capacitance

IEC 60270
• Partial Discharge

ASTM D445
• Kinematic Viscosity

ASTM D92
• Flash Point
• Fire Point
"""
)

doc.add_heading("Dataset Features", level=2)

features = [
"Sample_ID",
"Mineral_Oil_%",
"Olive_Oil_%",
"Rice_Bran_Oil_%",
"Breakdown_Voltage_kV",
"Viscosity_cSt",
"Flash_Point_C",
"Fire_Point_C",
"Tan_Delta",
"Resistivity_Ohm_m",
"Partial_Discharge_pC",
"Dielectric_Strength",
"Capacitance_pF",
"Performance_Score",
"Grade",
"Recommendation"
]

for feature in features:
    doc.add_paragraph(feature, style="List Bullet")

doc.add_heading("Generation Model", level=2)

doc.add_paragraph(
"""
The laboratory properties of every sample are generated as
a function of the oil composition, so that the composition
determines the performance of the blend.

1. Mixing rule
Breakdown voltage, flash point, fire point, partial
discharge, dielectric strength and capacitance are mixed
linearly with volume fraction. Viscosity, tan delta and
resistivity are mixed in the logarithmic domain, following
the Refutas / Arrhenius blending rule.

2. Ester - mineral synergy
Rice bran oil is rich in oryzanol and tocopherols, which
act as natural antioxidants and stabilise the mineral
fraction. This is modelled as a positive interaction term
proportional to the product of the mineral and rice bran
fractions.

3. Hygroscopic and oxidation penalty
Natural esters absorb substantially more moisture than
mineral oil and oxidise more readily. Beyond a knee in the
total ester fraction the dielectric properties therefore
degrade. This effect is what places the best blend in the
interior of the design space rather than at a corner, and
is what makes the selection of the ratio an optimization
problem.

4. Measurement noise
A relative scatter is applied to every property so that
repeated samples of the same blend differ, as real
laboratory measurements do.
"""
)

doc.add_heading("Performance Score Weightage", level=2)

doc.add_paragraph(
"""
BDV                     : 25%
Tan Delta               : 20%
Resistivity             : 15%
Partial Discharge       : 15%
Flash Point             : 10%
Fire Point              : 5%
Viscosity               : 5%
Capacitance             : 3%
Dielectric Strength     : 2%
"""
)

doc.add_heading("Grade Classification", level=2)

doc.add_paragraph(
"""
Excellent : 90 - 100

Good : 75 - 89.99

Average : 50 - 74.99

Poor : 0 - 49.99
"""
)

doc.add_heading("Oil Composition", level=2)

doc.add_paragraph(
"""
Mineral Oil : 0% - 100%

Olive Oil : 0% - 100%

Rice Bran Oil : 0% - 100%

Total = 100%
"""
)

doc.add_heading("Remarks", level=2)

doc.add_paragraph(
    "This synthetic dataset is generated using engineering "
    "constraints for hybrid transformer oil. The IEC and ASTM "
    "standards listed above define the measurement methods for "
    "the laboratory parameters. The numerical ranges and the "
    "blending behaviour used for dataset generation are "
    "engineering assumptions intended for machine learning "
    "model development, and any blend identified by the system "
    "is intended for subsequent laboratory validation."
)

OUTPUT_DOC = "Hybrid_Transformer_Oil_Dataset_Documentation.docx"

doc.save(OUTPUT_DOC)

print()
print("Documentation Saved Successfully")
print(f"Documentation File : {OUTPUT_DOC}")
