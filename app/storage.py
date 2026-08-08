import sqlite3
from datetime import datetime

conn = sqlite3.connect("safety.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS logs (
    time TEXT,
    person INTEGER,
    helmet INTEGER,
    vest INTEGER,
    risk INTEGER,
    heart INTEGER
)
""")

def save_record(stats):
    cursor.execute("""
    INSERT INTO logs VALUES (?, ?, ?, ?, ?, ?)
    """, (
        str(datetime.now()),
        stats["person"],
        int(stats["helmet"]),
        int(stats["vest"]),
        stats["risk"],
        stats["heart"]
    ))
    conn.commit()