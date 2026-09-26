from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional
import joblib
import pandas as pd
from pathlib import Path
import asyncio
import json
import re
import urllib.request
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
    design_space,
    predict_properties,
    is_valid_ratio,
    check_requirements,
    resolve_requirements,
    REFERENCE_REQUIREMENTS,
    PROPERTY_COLUMNS,
    RATIO_COLUMNS
)

load_dotenv()

SMTP_READY = all([
    os.getenv("SMTP_HOST"),
    os.getenv("SMTP_PORT"),
    os.getenv("SMTP_USERNAME"),
    os.getenv("SMTP_PASSWORD")
])

# Render's free plan blocks outgoing SMTP ports, so a connection
# to Gmail hangs until it times out. Brevo's API sends over
# HTTPS instead, which is not blocked, and is used whenever its
# key is set.
BREVO_API_KEY = os.getenv("BREVO_API_KEY")

# The address the email says it is from. Brevo only sends from an
# address verified in its dashboard.
EMAIL_FROM = os.getenv("EMAIL_FROM") or os.getenv("SMTP_USERNAME")

EMAIL_READY = bool(BREVO_API_KEY and EMAIL_FROM) or SMTP_READY

# Long enough for a slow server, short enough that the person
# waiting on the page is not left looking at a spinner.
EMAIL_TIMEOUT_SECONDS = 15

print(
    "Email delivery:",
    "Brevo API" if BREVO_API_KEY and EMAIL_FROM
    else "SMTP" if SMTP_READY
    else "not configured"
)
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
#
# Render's free plan keeps no files between restarts, so the
# SQLite file, and every account in it, was erased by each
# deploy. With DATABASE_URL set (a Neon Postgres URL) accounts,
# sessions and settings live there instead and survive. Without
# it, SQLite is used, which is all local development needs.
# ============================================================

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()

if DATABASE_URL:

    import psycopg
    from psycopg.rows import dict_row

    INTEGRITY_ERRORS = (sqlite3.IntegrityError, psycopg.IntegrityError)

else:

    INTEGRITY_ERRORS = (sqlite3.IntegrityError,)


class PostgresCursor:

    """
    Accepts the SQLite "?" placeholders the queries are written
    with, so each query is written once for both databases.
    """

    def __init__(self, cursor):
        self._cursor = cursor

    def execute(self, sql, params=()):
        self._cursor.execute(sql.replace("?", "%s"), params)
        return self

    def fetchone(self):
        return self._cursor.fetchone()

    def fetchall(self):
        return self._cursor.fetchall()


class PostgresConnection:

    def __init__(self, conn):
        self._conn = conn

    def cursor(self):
        return PostgresCursor(self._conn.cursor())

    def commit(self):
        self._conn.commit()

    def close(self):
        # anything not committed is rolled back, as with SQLite
        self._conn.close()


def get_db():

    if DATABASE_URL:

        return PostgresConnection(
            psycopg.connect(
                DATABASE_URL,
                row_factory=dict_row,
                connect_timeout=10
            )
        )

    conn = sqlite3.connect(DATABASE)

    conn.row_factory = sqlite3.Row

    return conn


def initialize_postgres(cursor):

    # DOUBLE PRECISION, not REAL: Postgres REAL is 32-bit and
    # cannot hold a Unix timestamp to the second.

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
            username TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            reset_code TEXT,
            reset_expiry DOUBLE PRECISION,
            reset_attempts INTEGER DEFAULT 0
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS user_settings (
            user_id INTEGER PRIMARY KEY REFERENCES users (id),
            requirements TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users (id),
            created DOUBLE PRECISION NOT NULL,
            expires DOUBLE PRECISION NOT NULL
        )
    """)


def initialize_sqlite(cursor):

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

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS user_settings (

            user_id INTEGER PRIMARY KEY,

            requirements TEXT NOT NULL,

            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)

    # Sessions. A login issues a token; the token is what proves
    # who the caller is on later requests.

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (

            token TEXT PRIMARY KEY,

            user_id INTEGER NOT NULL,

            created REAL NOT NULL,

            expires REAL NOT NULL,

            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)


def initialize_database():

    conn = get_db()
    cursor = conn.cursor()

    try:

        if DATABASE_URL:
            initialize_postgres(cursor)
        else:
            initialize_sqlite(cursor)

        conn.commit()

    finally:
        conn.close()

    print(
        "Account storage:",
        "Postgres (persistent)" if DATABASE_URL
        else "SQLite file (erased on redeploy)"
    )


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

# Work factor for PBKDF2. Raising it makes each guess more
# expensive for an attacker and is barely noticeable here.
HASH_ITERATIONS = 240000


def hash_password(password: str):

    """
    Hashes a password with PBKDF2-HMAC-SHA256 and a per-user
    salt.

    Plain SHA-256 was used before. It is unsalted and fast, so
    identical passwords produced identical hashes and the whole
    table could be attacked with one precomputed set of digests.
    """

    salt = secrets.token_hex(16)

    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        HASH_ITERATIONS
    ).hex()

    return f"pbkdf2_sha256${HASH_ITERATIONS}${salt}${digest}"


def verify_password(password: str, password_hash: str):

    """
    Checks a password against either format.

    Accounts created before this change still hold a bare
    SHA-256 digest, so those are still accepted and rehashed on
    the next successful login.
    """

    if not password_hash:
        return False

    if password_hash.startswith("pbkdf2_sha256$"):

        try:
            _, iterations, salt, digest = password_hash.split("$")
        except ValueError:
            return False

        candidate = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            int(iterations)
        ).hex()

        return secrets.compare_digest(candidate, digest)

    # legacy, unsalted
    legacy = hashlib.sha256(
        password.encode("utf-8")
    ).hexdigest()

    return secrets.compare_digest(legacy, password_hash)


def needs_rehash(password_hash: str):

    return not (password_hash or "").startswith("pbkdf2_sha256$")


# One @, something either side, and a dot in the domain. Enough
# to refuse "notanemail" without rejecting real addresses; the
# reset email is what proves an address actually works.
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def is_valid_email(email: str):

    return bool(EMAIL_PATTERN.match(email)) and len(email) <= 254


# ============================================================
# SESSIONS
# ============================================================

SESSION_LIFETIME_SECONDS = 60 * 60 * 12


def create_session(cursor, user_id):

    token = secrets.token_urlsafe(32)

    now = time.time()

    cursor.execute(
        """
        INSERT INTO sessions (token, user_id, created, expires)
        VALUES (?, ?, ?, ?)
        """,
        (token, user_id, now, now + SESSION_LIFETIME_SECONDS)
    )

    return token


def user_for_token(token: str):

    """
    The account a token belongs to, or None if the token is
    unknown or has expired. Expired rows are removed as they are
    encountered.
    """

    if not token:
        return None

    conn = get_db()
    cursor = conn.cursor()

    try:

        row = cursor.execute(
            """
            SELECT sessions.token, sessions.expires,
                   users.id, users.username, users.email
            FROM sessions
            JOIN users ON users.id = sessions.user_id
            WHERE sessions.token = ?
            """,
            (token,)
        ).fetchone()

        if not row:
            return None

        if row["expires"] < time.time():

            cursor.execute(
                "DELETE FROM sessions WHERE token = ?",
                (token,)
            )

            conn.commit()

            return None

        return {
            "id": row["id"],
            "username": row["username"],
            "email": row["email"]
        }

    finally:
        conn.close()


def token_from_request(request: Request):

    header = request.headers.get("authorization", "")

    if header.lower().startswith("bearer "):
        return header[7:].strip()

    return ""


def require_user(request: Request):

    """
    FastAPI dependency for routes that need a signed-in user.
    """

    user = user_for_token(token_from_request(request))

    if not user:

        raise HTTPException(
            status_code=401,
            detail="Please sign in to continue."
        )

    return user


# ============================================================
# DEMO ACCOUNT
# ============================================================

def seed_demo_account():

    """
    Creates one login if the accounts table is empty.

    A free host keeps no disk across restarts, so the table can
    come back empty and anyone opening the link would have
    nothing to sign in with. It only ever runs on an empty
    table, so it cannot touch real accounts.
    """

    email = os.getenv("DEMO_EMAIL")
    password = os.getenv("DEMO_PASSWORD")

    if not email or not password:
        return

    conn = get_db()
    cursor = conn.cursor()

    try:

        existing = cursor.execute(
            "SELECT COUNT(*) AS n FROM users"
        ).fetchone()["n"]

        if existing:
            return

        cursor.execute(
            """
            INSERT INTO users (username, email, password_hash)
            VALUES (?, ?, ?)
            """,
            ("Demo", email.strip().lower(), hash_password(password))
        )

        conn.commit()

        print("Demo account created for", email)

    finally:
        conn.close()


seed_demo_account()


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

    # The public landing page. Signing in is reached from it,
    # rather than being the first thing a visitor meets.
    return FileResponse(
        FRONTEND_DIR / "index.html"
    )


# ============================================================
# HEALTH CHECK
# ============================================================

# HEAD as well as GET: uptime monitors often send HEAD, and a
# GET-only route answers those with 404.
@app.api_route("/health", methods=["GET", "HEAD"])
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


    if not is_valid_email(email):

        raise HTTPException(
            status_code=400,
            detail="Please enter a valid email address."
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

        # The UNIQUE constraint on email is the final guard: two
        # sign-ups with one address at the same moment both pass
        # the check above, and the second must still be refused.
        try:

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

        except INTEGRITY_ERRORS:

            raise HTTPException(
                status_code=400,
                detail="An account with this email already exists."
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


        # Upgrade a legacy hash now that the password is known
        if needs_rehash(db_user["password_hash"]):

            cursor.execute(
                """
                UPDATE users
                SET password_hash = ?
                WHERE id = ?
                """,
                (hash_password(password), db_user["id"])
            )

        token = create_session(cursor, db_user["id"])

        conn.commit()

        return {

            "status": "success",

            "message": "Login successful.",

            "token": token,

            "username": db_user["username"],

            "email": db_user["email"]

        }


    finally:

        conn.close()

# ============================================================
# SESSION
# ============================================================

@app.get("/me")
def current_user(request: Request):

    """
    Who the caller is. Used by a page to decide whether to show
    itself or send the visitor to the login screen.
    """

    user = user_for_token(token_from_request(request))

    if not user:

        raise HTTPException(
            status_code=401,
            detail="Not signed in."
        )

    return {"status": "success", "user": user}


@app.post("/logout")
def logout(request: Request):

    token = token_from_request(request)

    if token:

        conn = get_db()
        cursor = conn.cursor()

        try:
            cursor.execute(
                "DELETE FROM sessions WHERE token = ?",
                (token,)
            )
            conn.commit()
        finally:
            conn.close()

    return {"status": "success", "message": "Signed out."}


# ============================================================
# PROFILE AND SETTINGS
# ============================================================

class PasswordChangeRequest(BaseModel):

    current_password: str
    new_password: str


class SettingsRequest(BaseModel):

    requirements: dict


@app.get("/profile")
def profile(user=Depends(require_user)):

    conn = get_db()
    cursor = conn.cursor()

    try:

        row = cursor.execute(
            "SELECT username, email FROM users WHERE id = ?",
            (user["id"],)
        ).fetchone()

        sessions = cursor.execute(
            "SELECT COUNT(*) AS n FROM sessions WHERE user_id = ?",
            (user["id"],)
        ).fetchone()["n"]

        return {
            "status": "success",
            "profile": {
                "username": row["username"],
                "email": row["email"],
                "active_sessions": sessions
            }
        }

    finally:
        conn.close()


@app.post("/change-password")
def change_password(
    data: PasswordChangeRequest,
    request: Request,
    user=Depends(require_user)
):

    if len(data.new_password) < 6:

        raise HTTPException(
            status_code=400,
            detail="Password must contain at least 6 characters."
        )

    conn = get_db()
    cursor = conn.cursor()

    try:

        row = cursor.execute(
            "SELECT password_hash FROM users WHERE id = ?",
            (user["id"],)
        ).fetchone()

        if not verify_password(
            data.current_password,
            row["password_hash"]
        ):

            raise HTTPException(
                status_code=400,
                detail="Your current password is not correct."
            )

        cursor.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (hash_password(data.new_password), user["id"])
        )

        # Every other session is ended and this one kept, so
        # changing the password signs out other devices without
        # signing out the person doing it.
        cursor.execute(
            """
            DELETE FROM sessions
            WHERE user_id = ? AND token != ?
            """,
            (user["id"], token_from_request(request))
        )

        conn.commit()

        return {
            "status": "success",
            "message": (
                "Password changed. Any other device signed in to "
                "this account has been signed out."
            )
        }

    finally:
        conn.close()


def saved_requirements(user_id):

    """
    The requirement values this account has customised. Empty
    for an account that has never saved any.
    """

    conn = get_db()
    cursor = conn.cursor()

    try:

        row = cursor.execute(
            "SELECT requirements FROM user_settings WHERE user_id = ?",
            (user_id,)
        ).fetchone()

        if not row:
            return {}

        stored = json.loads(row["requirements"])

        return {
            key: value
            for key, value in stored.items()
            if key in REFERENCE_REQUIREMENTS
        }

    finally:
        conn.close()


@app.get("/settings")
def get_settings(user=Depends(require_user)):

    """
    The requirement values this account uses when a field is
    left blank. Defaults to the IEC reference standard.
    """

    conn = get_db()
    cursor = conn.cursor()

    try:

        row = cursor.execute(
            "SELECT requirements FROM user_settings WHERE user_id = ?",
            (user["id"],)
        ).fetchone()

        saved = json.loads(row["requirements"]) if row else {}

        merged = dict(REFERENCE_REQUIREMENTS)

        merged.update({
            key: value
            for key, value in saved.items()
            if key in REFERENCE_REQUIREMENTS
        })

        return {
            "status": "success",
            "requirements": merged,
            "defaults": REFERENCE_REQUIREMENTS,
            "customised": sorted(saved.keys())
        }

    finally:
        conn.close()


@app.put("/settings")
def save_settings(
    data: SettingsRequest,
    user=Depends(require_user)
):

    cleaned = {}

    for key, value in (data.requirements or {}).items():

        if key not in REFERENCE_REQUIREMENTS:
            continue

        if value is None:
            continue

        try:
            cleaned[key] = float(value)
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=400,
                detail=f"{key} must be a number."
            )

    conn = get_db()
    cursor = conn.cursor()

    try:

        cursor.execute(
            """
            INSERT INTO user_settings (user_id, requirements)
            VALUES (?, ?)
            ON CONFLICT(user_id) DO UPDATE SET requirements = ?
            """,
            (user["id"], json.dumps(cleaned), json.dumps(cleaned))
        )

        conn.commit()

        return {
            "status": "success",
            "message": "Settings saved.",
            "customised": sorted(cleaned.keys())
        }

    finally:
        conn.close()


# ============================================================
# EMAIL
# ============================================================

def send_with_brevo(to_address, subject, body):

    payload = json.dumps({
        "sender": {
            "name": "OilBlend AI",
            "email": EMAIL_FROM
        },
        "to": [{"email": to_address}],
        "subject": subject,
        "textContent": body
    }).encode("utf-8")

    request = urllib.request.Request(
        "https://api.brevo.com/v3/smtp/email",
        data=payload,
        method="POST",
        headers={
            "api-key": BREVO_API_KEY,
            "content-type": "application/json",
            "accept": "application/json"
        }
    )

    # urlopen raises on any 4xx or 5xx, which the caller reports
    with urllib.request.urlopen(
        request,
        timeout=EMAIL_TIMEOUT_SECONDS
    ) as response:
        return response.status


async def send_email(to_address, subject, body):

    if BREVO_API_KEY and EMAIL_FROM:

        # urllib blocks, so it runs off the event loop
        await asyncio.to_thread(
            send_with_brevo, to_address, subject, body
        )

        return

    message = EmailMessage()

    message["From"] = EMAIL_FROM
    message["To"] = to_address
    message["Subject"] = subject

    message.set_content(body)

    await aiosmtplib.send(
        message,
        hostname=os.getenv("SMTP_HOST"),
        port=int(os.getenv("SMTP_PORT")),
        start_tls=True,
        username=os.getenv("SMTP_USERNAME"),
        password=os.getenv("SMTP_PASSWORD"),
        timeout=EMAIL_TIMEOUT_SECONDS
    )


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

        # Checked before a code is stored. Storing one first
        # started the resend timer for an email that was never
        # sent, so a retry was told to wait for a code that
        # would never arrive.
        if not EMAIL_READY:

            raise HTTPException(
                status_code=503,
                detail=(
                    "Password reset by email is not configured "
                    "on this deployment."
                )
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

        await send_email(
            email,
            "OilBlend AI - Password Reset OTP",
            f"""
Hello,

Your password reset OTP is:

{otp}

This OTP is valid for 5 minutes.

If you did not request a password reset, please ignore this email.

Regards,
OilBlend AI
"""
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

        # Brevo explains a refusal in the response body, e.g. an
        # unverified sender, which repr() alone would not show
        detail = e.read().decode("utf-8", "replace") if hasattr(e, "read") else ""

        print("EMAIL ERROR:", repr(e), detail)

        # The code never reached the user, so it must not block
        # an immediate retry through the resend interval.
        clear_reset_code(cursor, email)

        conn.commit()

        raise HTTPException(
            status_code=500,
            detail=(
                "Could not send the OTP email. "
                "Please try again."
            )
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

        # Anyone already signed in on this account is signed out,
        # which is the point of resetting a password you think
        # someone else may know.
        cursor.execute(
            """
            DELETE FROM sessions
            WHERE user_id IN (
                SELECT id FROM users WHERE email = ?
            )
            """,
            (email,)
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
def predict_oil(sample: OilSample, user=Depends(require_user)):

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
                "Each oil must be between 0% and 100% "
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
                round(float(performance_score), 4),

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
        ],

        # Judged against the same requirements the optimizer
        # uses: the account's saved values, IEC for the rest.
        # Without it the page ranked typed-in blends on score
        # alone, and one failing its flash and fire limits sat
        # above blends that passed.
        "requirements": check_requirements(
            properties,
            resolve_requirements(saved_requirements(user["id"]))[0]
        )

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


@app.get("/design-space")
def get_design_space(user=Depends(require_user)):

    """
    Every valid composition with its predicted properties and
    score, for plotting the whole search rather than its answer.
    """

    space = design_space()

    return {
        "status": "success",
        "count": len(space["m"]),
        "properties": PROPERTY_COLUMNS,
        "requirements": REFERENCE_REQUIREMENTS,
        "space": space
    }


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
def optimize(data: OptimizationRequest, user=Depends(require_user)):

    """
    Ranks oil compositions by how well they satisfy the
    stated requirements.
    """

    # What the account saved fills in first, then anything typed
    # on the page overrides it for this request.
    requirements = saved_requirements(user["id"])

    requirements.update({
        name: value
        for name, value in data.dict().items()
        if name in REFERENCE_REQUIREMENTS and value is not None
    })

    return optimize_blend(
        requirements=requirements,
        candidate_ratios=data.candidate_ratios,
        top_n=data.top_n
    )


@app.post("/analyze-ratios")
def analyze_ratios(data: OptimizationRequest, user=Depends(require_user)):

    """
    Retained for the existing dashboard. Same behaviour as
    /optimize.
    """

    return optimize(data, user)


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
