"""
============================================================
HYBRID TRANSFORMER OIL - BLEND OPTIMIZATION ENGINE
============================================================

Answers the question the project is built around:

    "Given the required transformer oil performance, and a
     set of possible oil compositions, which composition
     satisfies the requirements most effectively?"

Pipeline
--------

    required properties  (given by the user, or the
                          project reference standard)
              |
              v
    candidate oil ratios  (every valid composition, or a
                           list supplied by the user)
              |
              v
    ML model predicts the properties of each ratio
              |
              v
    predicted properties compared with the requirements
              |
              v
    weighted requirement-match score per ratio
              |
              v
    ratios ranked, best composition returned

The shortlisted composition is intended for subsequent
laboratory validation, not as a replacement for it.
============================================================
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# numpy built against Apple's Accelerate BLAS emits spurious
# divide-by-zero and overflow warnings from matmul. The fitted
# values are finite; this is a BLAS artefact, not a failure.
np.seterr(divide="ignore", over="ignore", invalid="ignore")


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"


# ============================================================
# LOAD MODELS
# ============================================================

property_model = joblib.load(
    MODEL_DIR / "Property_Prediction_Model.pkl"
)

PROPERTY_COLUMNS = joblib.load(
    MODEL_DIR / "Property_Columns.pkl"
)

performance_model = joblib.load(
    MODEL_DIR / "Linear_Regression_Performance.pkl"
)


RATIO_COLUMNS = [
    "Mineral_Oil_%",
    "Olive_Oil_%",
    "Rice_Bran_Oil_%"
]


# ============================================================
# OIL RATIO LIMITS
# ============================================================

MINERAL_MIN, MINERAL_MAX = 40, 80

OLIVE_MIN, OLIVE_MAX = 10, 40

RICE_MIN, RICE_MAX = 10, 30


# ============================================================
# PROPERTY WEIGHTAGE
# Total = 100
# ============================================================

PROPERTY_WEIGHTS = {
    "Breakdown_Voltage_kV": 25,
    "Tan_Delta": 20,
    "Resistivity_Ohm_m": 15,
    "Partial_Discharge_pC": 15,
    "Flash_Point_C": 10,
    "Fire_Point_C": 5,
    "Viscosity_cSt": 5,
    "Capacitance_pF": 3,
    "Dielectric_Strength": 2
}


# ============================================================
# PROPERTY DIRECTION
#
# A requirement means different things depending on the
# property. For breakdown voltage the requirement is a
# minimum, for tan delta it is a maximum, and for viscosity
# it is a target value.
# ============================================================

HIGHER_IS_BETTER = {
    "Breakdown_Voltage_kV",
    "Flash_Point_C",
    "Fire_Point_C",
    "Resistivity_Ohm_m",
    "Dielectric_Strength"
}


LOWER_IS_BETTER = {
    "Tan_Delta",
    "Partial_Discharge_pC",
    "Capacitance_pF"
}


OPTIMUM_IS_BETTER = {
    "Viscosity_cSt"
}


# Allowed deviation from the target, as a fraction of the
# target, before an optimum-type property scores zero.
OPTIMUM_TOLERANCE = 0.45


# ============================================================
# REFERENCE STANDARD
#
# Used when the user does not state a requirement. These are
# the values a good hybrid blend is expected to reach.
# ============================================================

REFERENCE_REQUIREMENTS = {
    "Breakdown_Voltage_kV": 54.0,
    "Viscosity_cSt": 18.0,
    "Flash_Point_C": 210.0,
    "Fire_Point_C": 235.0,
    "Tan_Delta": 0.0030,
    "Resistivity_Ohm_m": 5.8e12,
    "Partial_Discharge_pC": 17.5,
    "Dielectric_Strength": 56.0,
    "Capacitance_pF": 108.0
}


# ============================================================
# CANDIDATE RATIOS
# ============================================================

def valid_ratios():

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


def is_valid_ratio(mineral, olive, rice):

    """
    Checks a single composition against the limits.
    """

    if abs((mineral + olive + rice) - 100) > 0.01:
        return False

    return (
        MINERAL_MIN <= mineral <= MINERAL_MAX
        and OLIVE_MIN <= olive <= OLIVE_MAX
        and RICE_MIN <= rice <= RICE_MAX
    )


# ============================================================
# PROPERTY PREDICTION
# ============================================================

def predict_properties(ratios):

    """
    Predicts the laboratory properties of every candidate
    composition in one pass.

    Returns a DataFrame with one row per ratio.
    """

    frame = pd.DataFrame(ratios, columns=RATIO_COLUMNS)

    predicted = property_model.predict(frame)

    result = pd.DataFrame(
        predicted,
        columns=PROPERTY_COLUMNS
    )

    for index, column in enumerate(RATIO_COLUMNS):
        result.insert(index, column, frame[column].values)

    return result


def predict_performance_scores(frame):

    """
    Intrinsic performance score of each blend, from the
    existing performance model.
    """

    model_input = frame[RATIO_COLUMNS + PROPERTY_COLUMNS]

    scores = performance_model.predict(model_input)

    return [
        round(float(max(0.0, min(100.0, score))), 2)
        for score in scores
    ]


# ============================================================
# REQUIREMENT MATCHING
# ============================================================

def match_score(actual, required, property_name):

    """
    How well one predicted property satisfies its
    requirement, on a 0 - 100 scale.

    Meeting or beating a requirement scores 100. Falling
    short is penalised in proportion to the shortfall.
    """

    if required is None or pd.isna(actual):
        return 0.0

    actual = float(actual)
    required = float(required)

    if property_name in OPTIMUM_IS_BETTER:

        if required == 0:
            return 100.0 if actual == 0 else 0.0

        deviation = abs(actual - required) / abs(required)

        score = 100.0 * (1.0 - deviation / OPTIMUM_TOLERANCE)

        return max(0.0, min(100.0, score))

    if property_name in HIGHER_IS_BETTER:

        if actual >= required:
            return 100.0

        if required == 0:
            return 100.0

        return max(0.0, 100.0 * (actual / required))

    if property_name in LOWER_IS_BETTER:

        if actual <= required:
            return 100.0

        if actual == 0:
            return 100.0

        return max(0.0, 100.0 * (required / actual))

    return 0.0


def satisfies(actual, required, property_name):

    """
    Whether a predicted property meets its requirement.
    """

    if required is None or pd.isna(actual):
        return False

    actual = float(actual)
    required = float(required)

    if property_name in HIGHER_IS_BETTER:
        return actual >= required

    if property_name in LOWER_IS_BETTER:
        return actual <= required

    if property_name in OPTIMUM_IS_BETTER:

        if required == 0:
            return actual == 0

        deviation = abs(actual - required) / abs(required)

        return deviation <= OPTIMUM_TOLERANCE

    return False


def resolve_requirements(requirements=None):

    """
    Fills in the reference standard for any property the
    user did not specify.

    Returns the requirements and the list of property names
    that fell back to the reference standard.
    """

    resolved = dict(REFERENCE_REQUIREMENTS)

    defaulted = list(REFERENCE_REQUIREMENTS.keys())

    if requirements:

        for name, value in requirements.items():

            if name in resolved and value is not None:

                resolved[name] = float(value)

                if name in defaulted:
                    defaulted.remove(name)

    return resolved, defaulted


# ============================================================
# OPTIMIZATION
# ============================================================

def optimize_blend(requirements=None, candidate_ratios=None, top_n=10):

    """
    Ranks candidate oil compositions by how well their
    predicted properties satisfy the requirements.

    requirements
        Property name -> required value. Any property left
        out falls back to the reference standard.

    candidate_ratios
        List of (mineral, olive, rice) tuples. Defaults to
        every valid composition.

    top_n
        How many ranked compositions to return.
    """

    resolved, defaulted = resolve_requirements(requirements)

    if candidate_ratios:

        ratios = [
            tuple(ratio) for ratio in candidate_ratios
            if is_valid_ratio(*ratio)
        ]

        rejected = [
            list(ratio) for ratio in candidate_ratios
            if not is_valid_ratio(*ratio)
        ]

    else:

        ratios = valid_ratios()

        rejected = []

    if not ratios:

        return {
            "success": False,
            "message": "No valid oil composition was supplied.",
            "rejected_ratios": rejected,
            "results": []
        }

    # --------------------------------------------------------
    # Predict the properties of every candidate
    # --------------------------------------------------------

    frame = predict_properties(ratios)

    performance_scores = predict_performance_scores(frame)

    # --------------------------------------------------------
    # Compare against the requirements
    # --------------------------------------------------------

    results = []

    total_weight = sum(PROPERTY_WEIGHTS.values())

    for position, row in frame.iterrows():

        weighted = 0.0

        property_scores = {}

        predicted_properties = {}

        requirements_met = {}

        for name, weight in PROPERTY_WEIGHTS.items():

            actual = row[name]

            required = resolved.get(name)

            score = match_score(actual, required, name)

            weighted += score * weight

            property_scores[name] = round(score, 2)

            predicted_properties[name] = round(float(actual), 5)

            requirements_met[name] = satisfies(actual, required, name)

        mineral = int(row["Mineral_Oil_%"])
        olive = int(row["Olive_Oil_%"])
        rice = int(row["Rice_Bran_Oil_%"])

        results.append({

            "Mineral_Oil_%": mineral,

            "Olive_Oil_%": olive,

            "Rice_Bran_Oil_%": rice,

            "Ratio": f"{mineral}:{olive}:{rice}",

            "Requirement_Match_%": round(weighted / total_weight, 2),

            "Performance_Score": performance_scores[position],

            "Requirements_Met": sum(requirements_met.values()),

            "Requirements_Total": len(requirements_met),

            "All_Requirements_Met": all(requirements_met.values()),

            "Predicted_Properties": predicted_properties,

            "Property_Scores": property_scores,

            "Requirement_Status": requirements_met

        })

    # --------------------------------------------------------
    # Rank
    #
    # Meeting a requirement scores 100, so the match figure
    # saturates and cannot separate blends that all satisfy
    # the requirements. Blends are therefore ordered first by
    # whether they satisfy everything, then by how many
    # requirements they meet, and only then by intrinsic
    # quality. This answers the question the project asks:
    # among the compositions that satisfy the requirements,
    # which one performs best?
    # --------------------------------------------------------

    results.sort(
        key=lambda item: (
            item["All_Requirements_Met"],
            item["Requirements_Met"],
            item["Performance_Score"],
            item["Requirement_Match_%"]
        ),
        reverse=True
    )

    ranked = results[:top_n]

    for position, item in enumerate(ranked, start=1):
        item["Rank"] = position

    return {

        "success": True,

        "requirements_used": resolved,

        "defaulted_requirements": defaulted,

        "candidates_evaluated": len(results),

        "rejected_ratios": rejected,

        "best_ratio": ranked[0] if ranked else None,

        "count": len(ranked),

        "results": ranked

    }
