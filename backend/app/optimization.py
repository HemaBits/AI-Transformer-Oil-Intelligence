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

# 10 - 80 % for every component, so that every blend prepared
# and tested for this project lies inside the design space.
# The previous limits excluded four of the six measured
# samples, the best one among them.
#
# Now 0 - 100 %, so a two-oil blend or a single pure oil can be
# evaluated too. Must match the limits the dataset was generated
# with in Dataset/Data_generation.py: outside them the property
# model has no data and only repeats the nearest blend it knows.

MINERAL_MIN, MINERAL_MAX = 0, 100

OLIVE_MIN, OLIVE_MAX = 0, 100

RICE_MIN, RICE_MAX = 0, 100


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
    "Capacitance_pF",
    "Viscosity_cSt"
}


# IEC 62770 states viscosity as a maximum, not a target, so it
# is treated the same way as the other ceilings rather than
# penalising an ester-rich blend for being viscous.

OPTIMUM_IS_BETTER = set()


# Allowed deviation from the target, as a fraction of the
# target, before an optimum-type property scores zero.
# IEC 60296 caps mineral oil at 12 cSt, but IEC 62770 allows a
# natural ester up to roughly 50 cSt. An ester-rich blend is not
# defective for being viscous, so the tolerance is wide enough to
# accept the ester range rather than judging every blend against
# a mineral oil figure.

OPTIMUM_TOLERANCE = 1.10


# ============================================================
# REFERENCE STANDARD
#
# Used when the user does not state a requirement. These are
# the values a good hybrid blend is expected to reach.
# ============================================================

# The reference standard is taken from the IEC specifications
# for insulating liquids rather than from a percentile of this
# dataset. An earlier version used the 70th percentile of the
# generated data, which is not a standard at all: it fails 30 %
# of blends on every property by construction, and across nine
# properties that made satisfying all of them essentially
# arbitrary.
#
#   Breakdown voltage   min 35 kV     IEC 62770, measured per IEC 60156
#   Viscosity at 40 C   max 50 cSt    IEC 62770
#   Flash point         min 250 C     IEC 62770, ISO 2592 Cleveland open cup
#   Fire point          min 300 C     less-flammable K class, IEC 61039
#   Tan delta at 90 C   max 0,05      IEC 62770, measured per IEC 60247
#   Resistivity         min 1e12      IEC 60247
#   Partial discharge   max 10 pC     IEC 60270 acceptance practice
#
# Dielectric strength and capacitance have no directly
# applicable limit in these standards; the values below are
# engineering assumptions and are marked as such.

REFERENCE_REQUIREMENTS = {
    "Breakdown_Voltage_kV": 35.0,
    "Viscosity_cSt": 50.0,
    "Flash_Point_C": 250.0,
    "Fire_Point_C": 300.0,
    "Tan_Delta": 0.05,
    "Resistivity_Ohm_m": 1.0e12,
    "Partial_Discharge_pC": 10.0,
    "Dielectric_Strength": 50.0,
    "Capacitance_pF": 110.0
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

    # Four places, not two: at two, blends 0.006 apart printed
    # as the same 91.78 and a page sorting on them could put the
    # lower one first.
    return [
        round(float(max(0.0, min(100.0, score))), 4)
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


def check_requirements(properties, requirements):

    """
    One blend's properties against resolved requirements: which
    are met, how many, and the weighted match on a 0 - 100 scale.
    Shared by the optimizer and by /predict, so a blend typed in
    by hand is judged exactly as the search judges it.
    """

    total_weight = sum(PROPERTY_WEIGHTS.values())

    weighted = 0.0

    scores = {}

    met = {}

    for name, weight in PROPERTY_WEIGHTS.items():

        actual = properties[name]

        required = requirements.get(name)

        score = match_score(actual, required, name)

        weighted += score * weight

        scores[name] = round(score, 2)

        met[name] = bool(satisfies(actual, required, name))

    return {
        "match_percent": round(weighted / total_weight, 2),
        "scores": scores,
        "met": met,
        "met_count": sum(met.values()),
        "total": len(met),
        "all_met": all(met.values())
    }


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

    for position, row in frame.iterrows():

        check = check_requirements(row, resolved)

        predicted_properties = {
            name: round(float(row[name]), 5)
            for name in PROPERTY_WEIGHTS
        }

        mineral = int(row["Mineral_Oil_%"])
        olive = int(row["Olive_Oil_%"])
        rice = int(row["Rice_Bran_Oil_%"])

        results.append({

            "Mineral_Oil_%": mineral,

            "Olive_Oil_%": olive,

            "Rice_Bran_Oil_%": rice,

            "Ratio": f"{mineral}:{olive}:{rice}",

            "Requirement_Match_%": check["match_percent"],

            "Performance_Score": performance_scores[position],

            "Requirements_Met": check["met_count"],

            "Requirements_Total": check["total"],

            "All_Requirements_Met": check["all_met"],

            "Predicted_Properties": predicted_properties,

            "Property_Scores": check["scores"],

            "Requirement_Status": check["met"]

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

    # Counting requirements met as a separate tier ranked a
    # blend meeting 8 of 9 modestly above one meeting 7 of 9
    # superbly, which buries genuinely strong candidates. The
    # count is reported but no longer outranks quality: blends
    # that satisfy everything come first, and the rest are
    # ordered by how well they actually perform.

    results.sort(
        key=lambda item: (
            item["All_Requirements_Met"],
            item["Performance_Score"],
            item["Requirements_Met"],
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


# ============================================================
# DESIGN SPACE
# ============================================================

_design_space_cache = None


def design_space():

    """
    Every valid composition with its predicted properties and
    intrinsic performance score.

    The score does not depend on what a user requires, only on
    the blend, so the whole sweep is computed once and reused.
    """

    global _design_space_cache

    if _design_space_cache is not None:
        return _design_space_cache

    ratios = valid_ratios()

    frame = predict_properties(ratios)

    scores = predict_performance_scores(frame)

    # Returned as parallel arrays rather than a row of objects
    # per composition: the same numbers, without repeating every
    # key 2556 times, which is the difference between a ~790 KB
    # payload and a ~200 KB one.

    compact = {
        "m": [int(v) for v in frame["Mineral_Oil_%"]],
        "o": [int(v) for v in frame["Olive_Oil_%"]],
        "r": [int(v) for v in frame["Rice_Bran_Oil_%"]],
        "score": [round(float(v), 2) for v in scores],
        "values": {
            column: [
                float(f"{value:.4g}")
                for value in frame[column]
            ]
            for column in PROPERTY_COLUMNS
        }
    }

    _design_space_cache = compact

    return compact
