import sqlite3

DB_PATH = "database.sqlite"
TABLES = ["video_detail", "user_record", "user_record_detail"]


def main():
    conn = sqlite3.connect(DB_PATH)
    try:
        cur = conn.cursor()
        for table in TABLES:
            cur.execute(f"PRAGMA table_info({table})")
            print(table, cur.fetchall())
    finally:
        conn.close()


if __name__ == "__main__":
    main()
