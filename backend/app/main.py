from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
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

    conn.commit()
    conn.close()


initialize_database()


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

    Mineral_Oil_Percent: float
    Olive_Oil_Percent: float
    Rice_Bran_Oil_Percent: float

    Breakdown_Voltage_kV: float
    Viscosity_cSt: float
    Flash_Point_C: float
    Fire_Point_C: float
    Tan_Delta: float
    Resistivity_Ohm_m: float
    Partial_Discharge_pC: float
    Dielectric_Strength: float
    Capacitance_pF: float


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
            SELECT id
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

        # Generate 6-digit OTP
        otp = str(
            secrets.randbelow(900000) + 100000
        )

        # OTP valid for 5 minutes
        expiry = time.time() + 300

        cursor.execute(
            """
            UPDATE users
            SET reset_code = ?,
                reset_expiry = ?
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
            SELECT reset_code, reset_expiry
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


        if not user["reset_code"]:

            raise HTTPException(
                status_code=400,
                detail="No OTP has been requested."
            )


        if user["reset_expiry"] < time.time():

            raise HTTPException(
                status_code=400,
                detail="OTP has expired."
            )


        if user["reset_code"] != otp:

            raise HTTPException(
                status_code=400,
                detail="Invalid OTP."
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
            SELECT reset_code, reset_expiry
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


        if user["reset_code"] != otp:

            raise HTTPException(
                status_code=400,
                detail="Invalid OTP."
            )


        if not user["reset_expiry"]:

            raise HTTPException(
                status_code=400,
                detail="OTP is invalid."
            )


        if user["reset_expiry"] < time.time():

            raise HTTPException(
                status_code=400,
                detail="OTP has expired."
            )


        new_password_hash = hash_password(
            new_password
        )


        cursor.execute(
            """
            UPDATE users

            SET password_hash = ?,
                reset_code = NULL,
                reset_expiry = NULL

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

    # --------------------------------------------------------
    # VALIDATE OIL COMPOSITION
    # --------------------------------------------------------

    total_oil = (
        sample.Mineral_Oil_Percent
        + sample.Olive_Oil_Percent
        + sample.Rice_Bran_Oil_Percent
    )


    if abs(total_oil - 100) > 0.01:

        return {

            "status": "error",

            "message":
                "Oil percentages must add up to 100%"

        }


    # --------------------------------------------------------
    # PREPARE MODEL INPUT
    # --------------------------------------------------------

    input_data = pd.DataFrame([{

        "Mineral_Oil_%":
            sample.Mineral_Oil_Percent,

        "Olive_Oil_%":
            sample.Olive_Oil_Percent,

        "Rice_Bran_Oil_%":
            sample.Rice_Bran_Oil_Percent,

        "Breakdown_Voltage_kV":
            sample.Breakdown_Voltage_kV,

        "Viscosity_cSt":
            sample.Viscosity_cSt,

        "Flash_Point_C":
            sample.Flash_Point_C,

        "Fire_Point_C":
            sample.Fire_Point_C,

        "Tan_Delta":
            sample.Tan_Delta,

        "Resistivity_Ohm_m":
            sample.Resistivity_Ohm_m,

        "Partial_Discharge_pC":
            sample.Partial_Discharge_pC,

        "Dielectric_Strength":
            sample.Dielectric_Strength,

        "Capacitance_pF":
            sample.Capacitance_pF

    }])


    # ========================================================
    # PERFORMANCE SCORE
    # ========================================================

    performance_score = performance_model.predict(
        input_data
    )[0]


    performance_score = max(
        0,
        min(100, performance_score)
    )


    # ========================================================
    # SVM GRADE
    # ========================================================

    prediction = model.predict(
        input_data
    )


    predicted_class = label_encoder.inverse_transform(
        prediction
    )[0]


    # ========================================================
    # RECOMMENDATION
    # ========================================================

    recommendations = {

        "Excellent":
            "Highly Recommended",

        "Good":
            "Recommended",

        "Average":
            "Needs Improvement",

        "Poor":
            "Not Recommended"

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

        "prediction": {

            "performance_score":
                round(
                    float(performance_score),
                    2
                ),

            "grade":
                predicted_class,

            "recommendation":
                recommendation

        }

    }


# ============================================================
# SERVE FRONTEND
# ============================================================

app.mount(
    "/",
    StaticFiles(
        directory=FRONTEND_DIR,
        html=True
    ),
    name="frontend"
)