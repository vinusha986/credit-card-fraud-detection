import sqlite3
import json
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "fraud_platform.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def initialize_database():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_ref TEXT UNIQUE NOT NULL,
                transaction_time REAL,
                amount REAL NOT NULL,
                prediction INTEGER NOT NULL,
                risk_score REAL NOT NULL,
                model_name TEXT,
                input_data TEXT,
                created_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS investigation_cases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_ref TEXT UNIQUE NOT NULL,
                transaction_id INTEGER NOT NULL,
                priority TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Open',
                assigned_to TEXT,
                notes TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(transaction_id)
                    REFERENCES transactions(id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                action TEXT NOT NULL,
                entity_type TEXT,
                entity_id TEXT,
                details TEXT,
                created_at TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_transaction_prediction
            ON transactions(prediction)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_case_status
            ON investigation_cases(status)
        """)


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def log_action(
    action,
    entity_type=None,
    entity_id=None,
    details=None
):

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO audit_logs (
                action,
                entity_type,
                entity_id,
                details,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            action,
            entity_type,
            str(entity_id) if entity_id is not None else None,
            json.dumps(details, default=str),
            now_utc()
        ))


def save_transaction(
    transaction_ref,
    transaction_time,
    amount,
    prediction,
    risk_score,
    model_name,
    input_data
):

    with get_connection() as conn:

        cursor = conn.execute("""
            INSERT INTO transactions (
                transaction_ref,
                transaction_time,
                amount,
                prediction,
                risk_score,
                model_name,
                input_data,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            transaction_ref,
            transaction_time,
            amount,
            int(prediction),
            float(risk_score),
            model_name,
            json.dumps(input_data, default=str),
            now_utc()
        ))

        transaction_id = cursor.lastrowid

    log_action(
        "TRANSACTION_SAVED",
        "transaction",
        transaction_id,
        {"reference": transaction_ref}
    )

    return transaction_id


def get_transactions(limit=500):

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT *
            FROM transactions
            ORDER BY id DESC
            LIMIT ?
        """, (int(limit),)).fetchall()

    return [dict(row) for row in rows]


def search_transactions(
    search_text="",
    prediction=None,
    min_amount=None,
    max_amount=None,
    limit=500
):

    query = "SELECT * FROM transactions WHERE 1=1"
    params = []

    if search_text:
        query += " AND transaction_ref LIKE ?"
        params.append(f"%{search_text}%")

    if prediction is not None:
        query += " AND prediction = ?"
        params.append(int(prediction))

    if min_amount is not None:
        query += " AND amount >= ?"
        params.append(float(min_amount))

    if max_amount is not None:
        query += " AND amount <= ?"
        params.append(float(max_amount))

    query += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))

    with get_connection() as conn:

        rows = conn.execute(
            query, params
        ).fetchall()

    return [dict(row) for row in rows]


def create_case(
    transaction_id,
    priority="High",
    assigned_to=None,
    notes=""
):

    case_ref = (
        "CASE-"
        + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
    )

    timestamp = now_utc()

    with get_connection() as conn:

        cursor = conn.execute("""
            INSERT INTO investigation_cases (
                case_ref,
                transaction_id,
                priority,
                status,
                assigned_to,
                notes,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, 'Open', ?, ?, ?, ?)
        """, (
            case_ref,
            int(transaction_id),
            priority,
            assigned_to,
            notes,
            timestamp,
            timestamp
        ))

        case_id = cursor.lastrowid

    log_action(
        "CASE_CREATED",
        "case",
        case_id,
        {"case_ref": case_ref}
    )

    return case_id


def get_cases(status=None):

    query = """
        SELECT
            c.*,
            t.transaction_ref,
            t.amount,
            t.risk_score,
            t.prediction
        FROM investigation_cases c
        JOIN transactions t
        ON c.transaction_id = t.id
    """

    params = []

    if status:
        query += " WHERE c.status = ?"
        params.append(status)

    query += " ORDER BY c.id DESC"

    with get_connection() as conn:

        rows = conn.execute(
            query, params
        ).fetchall()

    return [dict(row) for row in rows]


def update_case_status(
    case_id,
    status,
    notes=None
):

    allowed_statuses = [
        "Open",
        "Under Investigation",
        "Resolved",
        "Closed"
    ]

    if status not in allowed_statuses:
        raise ValueError("Invalid case status")

    with get_connection() as conn:

        existing = conn.execute(
            "SELECT id FROM investigation_cases WHERE id = ?",
            (int(case_id),)
        ).fetchone()

        if existing is None:
            raise ValueError("Case not found")

        if notes is None:
            conn.execute("""
                UPDATE investigation_cases
                SET status = ?, updated_at = ?
                WHERE id = ?
            """, (status, now_utc(), int(case_id)))

        else:
            conn.execute("""
                UPDATE investigation_cases
                SET status = ?, notes = ?, updated_at = ?
                WHERE id = ?
            """, (
                status,
                notes,
                now_utc(),
                int(case_id)
            ))

    log_action(
        "CASE_STATUS_UPDATED",
        "case",
        case_id,
        {"new_status": status}
    )


def get_audit_logs(limit=500):

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT *
            FROM audit_logs
            ORDER BY id DESC
            LIMIT ?
        """, (int(limit),)).fetchall()

    return [dict(row) for row in rows]


def get_database_statistics():

    with get_connection() as conn:

        total = conn.execute(
            "SELECT COUNT(*) FROM transactions"
        ).fetchone()[0]

        fraud = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE prediction = 1"
        ).fetchone()[0]

        genuine = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE prediction = 0"
        ).fetchone()[0]

        cases = conn.execute(
            "SELECT COUNT(*) FROM investigation_cases"
        ).fetchone()[0]

        open_cases = conn.execute(
            """
            SELECT COUNT(*)
            FROM investigation_cases
            WHERE status IN ('Open', 'Under Investigation')
            """
        ).fetchone()[0]

    return {
        "total_transactions": total,
        "fraud_predictions": fraud,
        "genuine_predictions": genuine,
        "total_cases": cases,
        "open_cases": open_cases
    }


if __name__ == "__main__":

    initialize_database()

    print("=" * 45)
    print("FRAUD PLATFORM DATABASE")
    print("=" * 45)

    print("Database initialized successfully!")

    print(f"Database location: {DB_PATH}")

    print("\nDatabase statistics:")

    print(
        json.dumps(
            get_database_statistics(),
            indent=4
        )
    )

    print("\nTables created:")
    print("- transactions")
    print("- investigation_cases")
    print("- audit_logs")

    print("\nDatabase setup completed!")