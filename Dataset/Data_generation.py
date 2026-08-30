"""
=========================================================
PROJECT TITLE
=========================================================

AI-Based Prediction of Hybrid Transformer Insulating Oil
Performance using Machine Learning

Dataset Generator Script

Author : Hema K R
Dataset Size : 6000 Samples

=========================================================
STANDARDS USED
=========================================================

Electrical Tests
----------------
IEC 60156
Measurement of Breakdown Voltage (BDV)

IEC 60247
Measurement of
• Relative Permittivity
• Tan Delta
• Resistivity

IEC 60270
Measurement of Partial Discharge

Thermal Tests
-------------
ASTM D445
Kinematic Viscosity

ASTM D92
Flash Point
Fire Point

NOTE

IEC standards specify HOW to measure the
properties.

For hybrid transformer oil
(Mineral + Olive + Rice Bran),
no official IEC specification exists.

Therefore the numerical limits below are
engineering ranges collected from published
research on vegetable insulating oils,
mineral oils and hybrid transformer oils.

The ranges are intended ONLY for
Machine Learning dataset generation.

=========================================================
"""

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

OUTPUT_FILE = "Hybrid_Transformer_Oil_Dataset.xlsx"

# =========================================================
# PERFORMANCE WEIGHTAGE
# Total = 100%
# =========================================================

WEIGHTS = {

    "BDV":25,

    "TanDelta":20,

    "Resistivity":15,

    "PartialDischarge":15,

    "FlashPoint":10,

    "FirePoint":5,

    "Viscosity":5,

    "Capacitance":3,

    "DielectricStrength":2

}

# =========================================================
# GRADE LIMITS
# =========================================================

GRADE_LIMITS = {

    "Excellent":(90,100),

    "Good":(75,89.99),

    "Average":(50,74.99),

    "Poor":(0,49.99)

}

# =========================================================
# ENGINEERING PROPERTY RANGES
# =========================================================

PROPERTY_RANGES = {

"Excellent":{

"BDV":(70,85),

"Viscosity":(16,19),

"FlashPoint":(235,260),

"FirePoint":(250,285),

"TanDelta":(0.0005,0.0015),

"Resistivity":(9e12,1.2e13),

"PartialDischarge":(0,5),

"DielectricStrength":(70,85),

"Capacitance":(88,95)

},

"Good":{

"BDV":(60,69),

"Viscosity":(18,21),

"FlashPoint":(225,235),

"FirePoint":(240,255),

"TanDelta":(0.0015,0.0030),

"Resistivity":(7e12,9e12),

"PartialDischarge":(5,10),

"DielectricStrength":(60,69),

"Capacitance":(95,103)

},

"Average":{

"BDV":(45,59),

"Viscosity":(20,23),

"FlashPoint":(210,225),

"FirePoint":(225,240),

"TanDelta":(0.0030,0.0055),

"Resistivity":(5e12,7e12),

"PartialDischarge":(10,20),

"DielectricStrength":(45,59),

"Capacitance":(103,112)

},

"Poor":{

"BDV":(30,44),

"Viscosity":(23,28),

"FlashPoint":(190,210),

"FirePoint":(205,225),

"TanDelta":(0.0055,0.0090),

"Resistivity":(2e12,5e12),

"PartialDischarge":(20,40),

"DielectricStrength":(30,44),

"Capacitance":(112,125)

}

}

# =========================================================
# OIL RATIO LIMITS
# =========================================================

"""
Hybrid Oil Composition

Mineral Oil
40–80%

Olive Oil
10–40%

Rice Bran Oil
10–30%

Total = 100%

Random combinations satisfying these limits
will be generated.
"""

MINERAL_MIN = 40
MINERAL_MAX = 80

OLIVE_MIN = 10
OLIVE_MAX = 40

RICE_MIN = 10
RICE_MAX = 30

# =========================================================
# FUNCTION TO GENERATE VALID OIL RATIOS
# =========================================================

def generate_oil_ratio():

    """
    Generates a valid oil composition.

    Mineral Oil : 40–80 %
    Olive Oil   : 10–40 %
    Rice Bran   : 10–30 %

    Total = 100 %
    """

    while True:

        mineral = random.randint(MINERAL_MIN, MINERAL_MAX)

        olive = random.randint(OLIVE_MIN, OLIVE_MAX)

        rice = 100 - mineral - olive

        if RICE_MIN <= rice <= RICE_MAX:

            return mineral, olive, rice


# =========================================================
# GENERIC RANDOM VALUE FUNCTION
# =========================================================

def random_value(low, high, decimals=2):

    return round(random.uniform(low, high), decimals)


# =========================================================
# PROPERTY GENERATORS
# =========================================================

def generate_bdv(grade):

    low, high = PROPERTY_RANGES[grade]["BDV"]

    return random_value(low, high)


def generate_viscosity(grade):

    low, high = PROPERTY_RANGES[grade]["Viscosity"]

    return random_value(low, high)


def generate_flash_point(grade):

    low, high = PROPERTY_RANGES[grade]["FlashPoint"]

    return random_value(low, high)


def generate_fire_point(grade, flash_point):

    low, high = PROPERTY_RANGES[grade]["FirePoint"]

    minimum_fire_point = max(low, flash_point + 10)

    return random_value(minimum_fire_point, high)

def generate_tan_delta(grade):

    low, high = PROPERTY_RANGES[grade]["TanDelta"]

    return round(random.uniform(low, high), 5)


def generate_resistivity(grade):

    low, high = PROPERTY_RANGES[grade]["Resistivity"]

    return round(random.uniform(low, high), 2)


def generate_partial_discharge(grade):

    low, high = PROPERTY_RANGES[grade]["PartialDischarge"]

    return random_value(low, high)


def generate_dielectric_strength(grade):

    low, high = PROPERTY_RANGES[grade]["DielectricStrength"]

    return random_value(low, high)


def generate_capacitance(grade):

    low, high = PROPERTY_RANGES[grade]["Capacitance"]

    return random_value(low, high)


# =========================================================
# GENERATE COMPLETE SAMPLE
# =========================================================

def generate_properties(grade):

    properties = {}

    properties["BDV"] = generate_bdv(grade)

    properties["Viscosity"] = generate_viscosity(grade)

    properties["FlashPoint"] = generate_flash_point(grade)
    properties["FirePoint"] = generate_fire_point(
        grade,
        properties["FlashPoint"]
    )

    properties["TanDelta"] = generate_tan_delta(grade)

    properties["Resistivity"] = generate_resistivity(grade)

    properties["PartialDischarge"] = generate_partial_discharge(grade)

    properties["DielectricStrength"] = generate_dielectric_strength(grade)

    properties["Capacitance"] = generate_capacitance(grade)

    return properties

# =========================================================
# NORMALIZATION FUNCTIONS
# =========================================================

def higher_is_better(value, minimum, maximum):
    """
    Normalize properties where higher values are better.
    Example:
    BDV, Resistivity, Flash Point
    """
    score = (value - minimum) / (maximum - minimum)

    score = max(0, min(score, 1))

    return score


def lower_is_better(value, minimum, maximum):
    """
    Normalize properties where lower values are better.
    Example:
    Tan Delta, Partial Discharge
    """
    score = (maximum - value) / (maximum - minimum)

    score = max(0, min(score, 1))

    return score


def optimum_is_better(value, optimum, tolerance):
    """
    Normalize properties having an optimum value.

    Mainly used for viscosity.
    """

    score = 1 - abs(value - optimum) / tolerance

    score = max(0, min(score, 1))

    return score


# =========================================================
# PERFORMANCE SCORE
# =========================================================

def calculate_performance_score(properties):

    score = 0

    # -----------------------------------------
    # Breakdown Voltage
    # -----------------------------------------

    bdv = higher_is_better(
        properties["BDV"],
        30,
        85
    )

    score += bdv * WEIGHTS["BDV"]

    # -----------------------------------------
    # Tan Delta
    # -----------------------------------------

    tan = lower_is_better(
        properties["TanDelta"],
        0.0005,
        0.0090
    )

    score += tan * WEIGHTS["TanDelta"]

    # -----------------------------------------
    # Resistivity
    # -----------------------------------------

    resistivity = higher_is_better(
        properties["Resistivity"],
        2e12,
        1.2e13
    )

    score += resistivity * WEIGHTS["Resistivity"]

    # -----------------------------------------
    # Partial Discharge
    # -----------------------------------------

    pd = lower_is_better(
        properties["PartialDischarge"],
        0,
        40
    )

    score += pd * WEIGHTS["PartialDischarge"]

    # -----------------------------------------
    # Flash Point
    # -----------------------------------------

    flash = higher_is_better(
        properties["FlashPoint"],
        190,
        260
    )

    score += flash * WEIGHTS["FlashPoint"]

    # -----------------------------------------
    # Fire Point
    # -----------------------------------------

    fire = higher_is_better(
        properties["FirePoint"],
        205,
        285
    )

    score += fire * WEIGHTS["FirePoint"]

    # -----------------------------------------
    # Viscosity
    # -----------------------------------------

    viscosity = optimum_is_better(
        properties["Viscosity"],
        optimum=18,
        tolerance=10
    )

    score += viscosity * WEIGHTS["Viscosity"]

    # -----------------------------------------
    # Capacitance
    # Lower values are preferred
    # -----------------------------------------

    cap = lower_is_better(
        properties["Capacitance"],
        88,
        125
    )

    score += cap * WEIGHTS["Capacitance"]

    # -----------------------------------------
    # Dielectric Strength
    # -----------------------------------------

    dielectric = higher_is_better(
        properties["DielectricStrength"],
        30,
        85
    )

    score += dielectric * WEIGHTS["DielectricStrength"]

    return round(score, 2)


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

dataset = []

# Balanced dataset
# 1500 samples per class

GRADE_DISTRIBUTION = {

    "Excellent": 1500,

    "Good": 1500,

    "Average": 1500,

    "Poor": 1500

}

sample_id = 1

# =========================================================
# GENERATE DATA
# =========================================================

for grade in GRADE_DISTRIBUTION:

    total = GRADE_DISTRIBUTION[grade]

    print(f"Generating {grade} samples...")

    for i in range(total):

        # ----------------------------------------
        # Oil Ratio
        # ----------------------------------------

        mineral, olive, rice = generate_oil_ratio()

        # ----------------------------------------
        # Laboratory Properties
        # ----------------------------------------

        properties = generate_properties(grade)

        # ----------------------------------------
        # Calculate Performance Score
        # ----------------------------------------

        performance_score = calculate_performance_score(properties)

        # ----------------------------------------
        # Recalculate Grade
        # ----------------------------------------

        predicted_grade = assign_grade(performance_score)

        # ----------------------------------------
        # Recommendation
        # ----------------------------------------

        advice = recommendation(predicted_grade)

        # ----------------------------------------
        # Store Row
        # ----------------------------------------

        row = {

            "Sample_ID": sample_id,

            "Mineral_Oil_%": mineral,

            "Olive_Oil_%": olive,

            "Rice_Bran_Oil_%": rice,

            "Breakdown_Voltage_kV":
                properties["BDV"],

            "Viscosity_cSt":
                properties["Viscosity"],

            "Flash_Point_C":
                properties["FlashPoint"],

            "Fire_Point_C":
                properties["FirePoint"],

            "Tan_Delta":
                properties["TanDelta"],

            "Resistivity_Ohm_m":
                properties["Resistivity"],

            "Partial_Discharge_pC":
                properties["PartialDischarge"],

            "Dielectric_Strength":
                properties["DielectricStrength"],

            "Capacitance_pF":
                properties["Capacitance"],

            "Performance_Score":
                performance_score,

            "Grade":
                predicted_grade,

            "Recommendation":
                advice

        }

        dataset.append(row)

        sample_id += 1

# =========================================================
# CREATE DATAFRAME
# =========================================================

df = pd.DataFrame(dataset)

print()

print("Dataset Generated Successfully")

print(df.head())

print()

print(df.describe())

print()

print(df["Grade"].value_counts())


# =========================================================
# SHUFFLE DATASET
# =========================================================

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("\nDataset shuffled successfully.")

# =========================================================
# SAVE DATASET
# =========================================================

EXCEL_FILE = "Hybrid_Transformer_Oil_Dataset.xlsx"
CSV_FILE = "Hybrid_Transformer_Oil_Dataset.csv"

df.to_excel(EXCEL_FILE, index=False)
df.to_csv(CSV_FILE, index=False)

print("\nFiles Saved Successfully")
print("--------------------------------")
print(f"Excel File : {EXCEL_FILE}")
print(f"CSV File   : {CSV_FILE}")

# =========================================================
# DATASET INFORMATION
# =========================================================

print("\n================================================")
print("DATASET INFORMATION")
print("================================================")

print(df.info())

print("\n================================================")
print("FIRST FIVE ROWS")
print("================================================")

print(df.head())

print("\n================================================")
print("LAST FIVE ROWS")
print("================================================")

print(df.tail())

print("\n================================================")
print("GRADE DISTRIBUTION")
print("================================================")

print(df["Grade"].value_counts())

print("\n================================================")
print("PERFORMANCE SCORE STATISTICS")
print("================================================")

print(df["Performance_Score"].describe())

print("\n================================================")
print("CORRELATION MATRIX")
print("================================================")

numeric_columns = [
    "Breakdown_Voltage_kV",
    "Viscosity_cSt",
    "Flash_Point_C",
    "Fire_Point_C",
    "Tan_Delta",
    "Resistivity_Ohm_m",
    "Partial_Discharge_pC",
    "Dielectric_Strength",
    "Capacitance_pF",
    "Performance_Score"
]

print(df[numeric_columns].corr())

# =========================================================
# SUMMARY
# =========================================================

print("\n================================================")
print("PROJECT SUMMARY")
print("================================================")

print(f"Total Samples        : {len(df)}")
print(f"Total Features       : {len(df.columns)}")
print(f"Output File (Excel)  : {EXCEL_FILE}")
print(f"Output File (CSV)    : {CSV_FILE}")

print("\nDataset Generation Completed Successfully.")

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
    "Project Title: AI-Based Prediction of Hybrid Transformer "
    "Insulating Oil Performance using Machine Learning"
)

doc.add_paragraph("Dataset Size : 6000 Samples")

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
Mineral Oil : 40% - 80%

Olive Oil : 10% - 40%

Rice Bran Oil : 10% - 30%

Total = 100%
"""
)

doc.add_heading("Remarks", level=2)

doc.add_paragraph(
"This synthetic dataset is generated using engineering "
"constraints for hybrid transformer oil. The IEC and ASTM "
"standards listed above define the measurement methods for "
"the laboratory parameters. The numerical ranges used for "
"dataset generation are engineering assumptions intended "
"for machine learning model development."
)

OUTPUT_DOC = "Hybrid_Transformer_Oil_Dataset_Documentation.docx"

doc.save(OUTPUT_DOC)

print()

print("Documentation Saved Successfully")

print(f"Documentation File : {OUTPUT_DOC}")