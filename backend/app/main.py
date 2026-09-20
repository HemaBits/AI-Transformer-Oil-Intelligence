from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional
import joblib
import pandas as pd
from pathlib import Path
import sqlite3
import hashlib
import secrets
import time
import aiosmtplib
from email.message import EmailMessage
import os
from dotenv import load_dotenv
from app.optimization import (
    optimize_blend,
    predict_properties,
    is_valid_ratio,
    REFERENCE_REQUIREMENTS,
    PROPERTY_COLUMNS,
    RATIO_COLUMNS
)

load_dotenv()

print("SMTP USER:", os.getenv("SMTP_USERNAME"))
print("SMTP PASS:", bool(os.getenv("SMTP_PASSWORD")))
# ============================================================
# PROJECT DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

FRONTEND_DIR = BASE_DIR.parent / "frontend"

DATABASE = BASE_DIR / "users.db"


# ============================================================
# LOAD ML MODELS
# ============================================================

model = joblib.load(
    MODEL_DIR / "Final_SVM_Model.pkl"
)

label_encoder = joblib.load(
    MODEL_DIR / "Final_Label_Encoder.pkl"
)

performance_model = joblib.load(
    MODEL_DIR / "Linear_Regression_Performance.pkl"
)


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Transformer Oil Intelligence API",
    description="AI-based Hybrid Transformer Oil Analysis System",
    version="1.0.0"
)


# ============================================================
# DISABLE HTML CACHING
#
# The browser was serving pages from cache after the files had
# changed, so edits appeared not to have taken effect and a
# page would keep running an older script against a newer API.
# Pages are small and served locally, so there is nothing to
# gain by caching them.
# ============================================================

@app.middleware("http")
async def no_cache_html(request, call_next):

    response = await call_next(request)

    content_type = response.headers.get("content-type", "")

    if "text/html" in content_type:

        response.headers["Cache-Control"] = (
            "no-store, no-cache, must-revalidate, max-age=0"
        )

        response.headers["Pragma"] = "no-cache"

        response.headers["Expires"] = "0"

        # A matching ETag lets a browser reuse the old body.
        # MutableHeaders has no pop(), so delete by key.
        for header in ("etag", "last-modified"):

            if header in response.headers:
                del response.headers[header]

    return response


# ============================================================
# DATABASE
# ============================================================

def get_db():

    conn = sqlite3.connect(DATABASE)

    conn.row_factory = sqlite3.Row

    return conn


def initialize_database():

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            username TEXT NOT NULL,

            email TEXT UNIQUE NOT NULL,

            password_hash TEXT NOT NULL
        )
    """)

    # Add password-reset columns if they don't already exist

    cursor.execute("PRAGMA table_info(users)")
    columns = [row[1] for row in cursor.fetchall()]

    if "reset_code" not in columns:
        cursor.execute("""
            ALTER TABLE users
            ADD COLUMN reset_code TEXT
        """)

    if "reset_expiry" not in columns:
        cursor.execute("""
            ALTER TABLE users
            ADD COLUMN reset_expiry REAL
        """)

    if "reset_attempts" not in columns:
        cursor.execute("""
            ALTER TABLE users
            ADD COLUMN reset_attempts INTEGER DEFAULT 0
        """)

    conn.commit()
    conn.close()


initialize_database()


# ============================================================
# OTP POLICY
# ============================================================

# How long an OTP stays valid
OTP_VALIDITY_SECONDS = 300

# A new OTP cannot be requested until this long after the last
# one, which stops the address being mail-bombed
OTP_RESEND_INTERVAL_SECONDS = 60

# Wrong guesses allowed before the OTP is thrown away, which
# stops a six digit code being brute forced inside its window
OTP_MAX_ATTEMPTS = 5


def clear_reset_code(cursor, email):

    """
    Invalidates any outstanding OTP for an account.
    """

    cursor.execute(
        """
        UPDATE users
        SET reset_code = NULL,
            reset_expiry = NULL,
            reset_attempts = 0
        WHERE email = ?
        """,
        (email,)
    )


def register_failed_attempt(conn, cursor, email, attempts):

    """
    Counts a wrong OTP guess and discards the code once too
    many have been made.
    """

    attempts = (attempts or 0) + 1

    if attempts >= OTP_MAX_ATTEMPTS:

        clear_reset_code(cursor, email)

        conn.commit()

        raise HTTPException(
            status_code=429,
            detail=(
                "Too many incorrect attempts. "
                "Please request a new OTP."
            )
        )

    cursor.execute(
        """
        UPDATE users
        SET reset_attempts = ?
        WHERE email = ?
        """,
        (attempts, email)
    )

    conn.commit()

    remaining = OTP_MAX_ATTEMPTS - attempts

    raise HTTPException(
        status_code=400,
        detail=f"Invalid OTP. {remaining} attempt(s) remaining."
    )


# ============================================================
# PASSWORD FUNCTIONS
# ============================================================

def hash_password(password: str):

    return hashlib.sha256(
        password.encode("utf-8")
    ).hexdigest()


def verify_password(password: str, password_hash: str):

    return hash_password(password) == password_hash


# ============================================================
# INPUT DATA MODEL
# ============================================================

class OilSample(BaseModel):

    """
    A sample to be graded.

    Only the composition is required. Any property that is not
    supplied is predicted from the composition, so a blend can
    be graded before it has been prepared and measured.
    """

    Mineral_Oil_Percent: float
    Olive_Oil_Percent: float
    Rice_Bran_Oil_Percent: float

    Breakdown_Voltage_kV: Optional[float] = None
    Viscosity_cSt: Optional[float] = None
    Flash_Point_C: Optional[float] = None
    Fire_Point_C: Optional[float] = None
    Tan_Delta: Optional[float] = None
    Resistivity_Ohm_m: Optional[float] = None
    Partial_Discharge_pC: Optional[float] = None
    Dielectric_Strength: Optional[float] = None
    Capacitance_pF: Optional[float] = None


# ============================================================
# AUTHENTICATION MODELS
# ============================================================

class SignupRequest(BaseModel):

    username: str
    email: str
    password: str


class LoginRequest(BaseModel):

    email: str
    password: str


class ForgotPasswordRequest(BaseModel):

    email: str


class VerifyOTPRequest(BaseModel):

    email: str
    otp: str


class ResetPasswordRequest(BaseModel):

    email: str
    otp: str
    new_password: str


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return FileResponse(
        FRONTEND_DIR / "login.html"
    )


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }


# ============================================================
# SIGNUP
# ============================================================

@app.post("/signup")
def signup_user(user: SignupRequest):

    username = user.username.strip()

    email = str(user.email).strip().lower()

    password = user.password


    if not username:

        raise HTTPException(
            status_code=400,
            detail="Username is required."
        )


    if len(password) < 6:

        raise HTTPException(
            status_code=400,
            detail="Password must contain at least 6 characters."
        )


    conn = get_db()

    cursor = conn.cursor()


    try:

        # Check whether email already exists

        cursor.execute(
            "SELECT id FROM users WHERE email = ?",
            (email,)
        )

        existing_user = cursor.fetchone()


        if existing_user:

            raise HTTPException(
                status_code=400,
                detail="An account with this email already exists."
            )


        # Check username

        cursor.execute(
            "SELECT id FROM users WHERE username = ?",
            (username,)
        )

        existing_username = cursor.fetchone()


        if existing_username:

            raise HTTPException(
                status_code=400,
                detail="Username already exists."
            )


        # Hash password

        hashed_password = hash_password(password)


        # IMPORTANT:
        # Database column is password_hash

        cursor.execute(
            """
            INSERT INTO users
            (username, email, password_hash)
            VALUES (?, ?, ?)
            """,
            (
                username,
                email,
                hashed_password
            )
        )


        conn.commit()


        return {
            "status": "success",
            "message": "Account created successfully."
        }


    finally:

        conn.close()


# ============================================================
# LOGIN
# ============================================================

@app.post("/login")
def login_user(user: LoginRequest):

    email = str(user.email).strip().lower()

    password = user.password


    conn = get_db()

    cursor = conn.cursor()


    try:

        cursor.execute(
            """
            SELECT *
            FROM users
            WHERE email = ?
            """,
            (email,)
        )

        db_user = cursor.fetchone()


        if not db_user:

            raise HTTPException(
                status_code=401,
                detail="Invalid email or password."
            )


        # IMPORTANT:
        # Database column is password_hash

        if not verify_password(
            password,
            db_user["password_hash"]
        ):

            raise HTTPException(
                status_code=401,
                detail="Invalid email or password."
            )


        return {

            "status": "success",

            "message": "Login successful.",

            "username": db_user["username"],

            "email": db_user["email"]

        }


    finally:

        conn.close()

# ============================================================
# FORGOT PASSWORD
# ============================================================

@app.post("/forgot-password")
async def forgot_password(request: ForgotPasswordRequest):

    email = str(request.email).strip().lower()

    conn = get_db()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            SELECT id, reset_expiry
            FROM users
            WHERE email = ?
            """,
            (email,)
        )

        user = cursor.fetchone()

        if not user:
            raise HTTPException(
                status_code=404,
                detail="No account found with this email."
            )

        # Refuse to resend while a freshly issued OTP is still
        # within its resend interval
        if user["reset_expiry"]:

            issued_at = (
                user["reset_expiry"] - OTP_VALIDITY_SECONDS
            )

            since_issued = time.time() - issued_at

            if since_issued < OTP_RESEND_INTERVAL_SECONDS:

                wait = int(
                    OTP_RESEND_INTERVAL_SECONDS - since_issued
                )

                raise HTTPException(
                    status_code=429,
                    detail=(
                        "An OTP was sent recently. "
                        f"Please wait {wait} second(s)."
                    )
                )

        # Generate 6-digit OTP
        otp = str(
            secrets.randbelow(900000) + 100000
        )

        expiry = time.time() + OTP_VALIDITY_SECONDS

        cursor.execute(
            """
            UPDATE users
            SET reset_code = ?,
                reset_expiry = ?,
                reset_attempts = 0
            WHERE email = ?
            """,
            (
                otp,
                expiry,
                email
            )
        )

        conn.commit()

        # ====================================================
        # SEND OTP EMAIL
        # ====================================================

        message = EmailMessage()

        message["From"] = os.getenv("SMTP_USERNAME")
        message["To"] = email
        message["Subject"] = "Transformer Oil Intelligence - Password Reset OTP"

        message.set_content(
            f"""
Hello,

Your password reset OTP is:

{otp}

This OTP is valid for 5 minutes.

If you did not request a password reset, please ignore this email.

Regards,
Transformer Oil Intelligence
"""
        )

        await aiosmtplib.send(
            message,
            hostname=os.getenv("SMTP_HOST"),
            port=int(os.getenv("SMTP_PORT")),
            start_tls=True,
            username=os.getenv("SMTP_USERNAME"),
            password=os.getenv("SMTP_PASSWORD")
        )

        return {
            "status": "success",
            "message": "OTP sent successfully."
        }

    except HTTPException:

        # "No account found" and the resend limit are deliberate
        # responses. Without this they would be caught below and
        # reported as an email failure.
        raise

    except Exception as e:

        print("EMAIL ERROR:", repr(e))

        raise HTTPException(
            status_code=500,
            detail="Failed to send OTP email."
        )

    finally:

        conn.close()

# ============================================================
# VERIFY OTP
# ============================================================

@app.post("/verify-otp")
def verify_otp(request: VerifyOTPRequest):

    email = str(request.email).strip().lower()

    otp = request.otp.strip()


    conn = get_db()

    cursor = conn.cursor()


    try:

        cursor.execute(
            """
            SELECT reset_code, reset_expiry, reset_attempts
            FROM users
            WHERE email = ?
            """,
            (email,)
        )

        user = cursor.fetchone()


        if not user:

            raise HTTPException(
                status_code=404,
                detail="Account not found."
            )


        if not user["reset_code"] or not user["reset_expiry"]:

            raise HTTPException(
                status_code=400,
                detail="No OTP has been requested."
            )


        if user["reset_expiry"] < time.time():

            clear_reset_code(cursor, email)

            conn.commit()

            raise HTTPException(
                status_code=400,
                detail="OTP has expired."
            )


        if not secrets.compare_digest(user["reset_code"], otp):

            register_failed_attempt(
                conn,
                cursor,
                email,
                user["reset_attempts"]
            )


        return {

            "status": "success",

            "message": "OTP verified successfully."

        }


    finally:

        conn.close()


# ============================================================
# RESET PASSWORD
# ============================================================

@app.post("/reset-password")
def reset_password(request: ResetPasswordRequest):

    email = str(request.email).strip().lower()

    otp = request.otp.strip()

    new_password = request.new_password


    if len(new_password) < 6:

        raise HTTPException(
            status_code=400,
            detail="Password must contain at least 6 characters."
        )


    conn = get_db()

    cursor = conn.cursor()


    try:

        cursor.execute(
            """
            SELECT reset_code, reset_expiry, reset_attempts
            FROM users
            WHERE email = ?
            """,
            (email,)
        )

        user = cursor.fetchone()


        if not user:

            raise HTTPException(
                status_code=404,
                detail="Account not found."
            )


        if not user["reset_code"] or not user["reset_expiry"]:

            raise HTTPException(
                status_code=400,
                detail="No OTP has been requested."
            )


        if user["reset_expiry"] < time.time():

            clear_reset_code(cursor, email)

            conn.commit()

            raise HTTPException(
                status_code=400,
                detail="OTP has expired."
            )


        if not secrets.compare_digest(user["reset_code"], otp):

            register_failed_attempt(
                conn,
                cursor,
                email,
                user["reset_attempts"]
            )


        new_password_hash = hash_password(
            new_password
        )


        cursor.execute(
            """
            UPDATE users

            SET password_hash = ?,
                reset_code = NULL,
                reset_expiry = NULL,
                reset_attempts = 0

            WHERE email = ?
            """,
            (
                new_password_hash,
                email
            )
        )


        conn.commit()


        return {

            "status": "success",

            "message":
                "Password reset successfully."

        }


    finally:

        conn.close()


# ============================================================
# PREDICTION
# ============================================================

@app.post("/predict")
def predict_oil(sample: OilSample):

    """
    Grades an oil sample.

    Supply measured properties and they are used as given.
    Supply only the composition and the properties are
    predicted from it first.

    The second path is the meaningful one. The grade is a
    deterministic function of the nine properties, so handing
    the model all nine and asking for the grade only recovers
    a formula that is already known in closed form: dropping
    the composition from those inputs does not change the
    answer. Predicting the properties from the composition is
    what the system is actually for.
    """

    # --------------------------------------------------------
    # VALIDATE OIL COMPOSITION
    # --------------------------------------------------------

    mineral = sample.Mineral_Oil_Percent
    olive = sample.Olive_Oil_Percent
    rice = sample.Rice_Bran_Oil_Percent

    if abs((mineral + olive + rice) - 100) > 0.01:

        return {
            "status": "error",
            "message": "Oil percentages must add up to 100%"
        }

    if not is_valid_ratio(mineral, olive, rice):

        return {
            "status": "error",
            "message": (
                "Each oil must be between 10% and 80% "
                "of the blend."
            )
        }

    # --------------------------------------------------------
    # RESOLVE THE PROPERTIES
    # --------------------------------------------------------

    supplied = {

        "Breakdown_Voltage_kV": sample.Breakdown_Voltage_kV,
        "Viscosity_cSt": sample.Viscosity_cSt,
        "Flash_Point_C": sample.Flash_Point_C,
        "Fire_Point_C": sample.Fire_Point_C,
        "Tan_Delta": sample.Tan_Delta,
        "Resistivity_Ohm_m": sample.Resistivity_Ohm_m,
        "Partial_Discharge_pC": sample.Partial_Discharge_pC,
        "Dielectric_Strength": sample.Dielectric_Strength,
        "Capacitance_pF": sample.Capacitance_pF

    }

    missing = [
        name for name, value in supplied.items()
        if value is None
    ]

    properties = {
        name: value
        for name, value in supplied.items()
        if value is not None
    }

    if missing:

        predicted = predict_properties(
            [(mineral, olive, rice)]
        ).iloc[0]

        for name in missing:
            properties[name] = float(predicted[name])

    # --------------------------------------------------------
    # PREPARE MODEL INPUT
    # --------------------------------------------------------

    row = {
        "Mineral_Oil_%": mineral,
        "Olive_Oil_%": olive,
        "Rice_Bran_Oil_%": rice
    }

    row.update(
        {name: properties[name] for name in PROPERTY_COLUMNS}
    )

    input_data = pd.DataFrame([row])

    # ========================================================
    # PERFORMANCE SCORE
    # ========================================================

    performance_score = performance_model.predict(input_data)[0]

    performance_score = max(0, min(100, performance_score))

    # ========================================================
    # GRADE
    # ========================================================

    predicted_class = label_encoder.inverse_transform(
        model.predict(input_data)
    )[0]

    # ========================================================
    # RECOMMENDATION
    # ========================================================

    recommendations = {
        "Excellent": "Highly Recommended",
        "Good": "Recommended",
        "Average": "Needs Improvement",
        "Poor": "Not Recommended"
    }

    recommendation = recommendations.get(
        predicted_class,
        "Further Analysis Required"
    )

    # ========================================================
    # RESPONSE
    # ========================================================

    return {

        "status": "success",

        "ratio": f"{int(mineral)}:{int(olive)}:{int(rice)}",

        "prediction": {

            "performance_score":
                round(float(performance_score), 2),

            "grade": predicted_class,

            "recommendation": recommendation

        },

        "properties": {
            name: round(float(value), 5)
            for name, value in properties.items()
        },

        "predicted_properties": missing,

        "measured_properties": [
            name for name in supplied if name not in missing
        ]

    }


# ============================================================
# BLEND OPTIMIZATION
#
# Given the required transformer oil performance, finds the
# oil composition whose predicted properties satisfy those
# requirements most effectively.
#
# Every property is optional. Anything the user leaves out
# falls back to the project reference standard.
# ============================================================

class OptimizationRequest(BaseModel):

    Breakdown_Voltage_kV: Optional[float] = None
    Viscosity_cSt: Optional[float] = None
    Flash_Point_C: Optional[float] = None
    Fire_Point_C: Optional[float] = None
    Tan_Delta: Optional[float] = None
    Resistivity_Ohm_m: Optional[float] = None
    Partial_Discharge_pC: Optional[float] = None
    Dielectric_Strength: Optional[float] = None
    Capacitance_pF: Optional[float] = None

    # Optional list of [mineral, olive, rice] compositions to
    # compare. Defaults to every valid composition.
    candidate_ratios: Optional[List[List[float]]] = None

    top_n: int = 10


@app.get("/reference-standard")
def reference_standard():

    """
    The required property values used when the user does not
    state their own.
    """

    return {
        "success": True,
        "reference_standard": REFERENCE_REQUIREMENTS
    }


@app.post("/optimize")
def optimize(data: OptimizationRequest):

    """
    Ranks oil compositions by how well they satisfy the
    stated requirements.
    """

    requirements = {
        name: value
        for name, value in data.dict().items()
        if name in REFERENCE_REQUIREMENTS and value is not None
    }

    return optimize_blend(
        requirements=requirements,
        candidate_ratios=data.candidate_ratios,
        top_n=data.top_n
    )


@app.post("/analyze-ratios")
def analyze_ratios(data: OptimizationRequest):

    """
    Retained for the existing dashboard. Same behaviour as
    /optimize.
    """

    return optimize(data)


# ============================================================
# SERVE FRONTEND
#
# Mounted last, because it serves the site from the root path
# and would otherwise shadow the API routes above.
# ============================================================

app.mount(
    "/",
    StaticFiles(
        directory=FRONTEND_DIR,
        html=True
    ),
    name="frontend"
)
