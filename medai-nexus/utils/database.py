import sqlite3

# =========================
# CONNECT DATABASE
# =========================

conn = sqlite3.connect("users.db")
cursor = conn.cursor()

# =========================
# USERS TABLE
# =========================

cursor.execute("""
CREATE TABLE IF NOT EXISTS users(

    username TEXT,
    password TEXT
)
""")

# =========================
# HISTORY TABLE
# =========================

cursor.execute("""
CREATE TABLE IF NOT EXISTS history(

    patient_name TEXT,
    disease TEXT,
    prediction TEXT,
    confidence REAL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
)
""")

# =========================
# COMMIT CHANGES
# =========================

conn.commit()
print("Database Created Successfully")