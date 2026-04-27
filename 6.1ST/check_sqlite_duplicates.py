import sqlite3

DB_PATH = "database.sqlite"


def main():
    conn = sqlite3.connect(DB_PATH)
    try:
        cur = conn.cursor()
        cur.execute("SELECT video_id, COUNT(*) FROM video_detail GROUP BY video_id HAVING COUNT(*) > 1 LIMIT 5")
        rows = cur.fetchall()
        if rows:
            print("video_detail duplicates (video_id):", rows)
        else:
            print("video_detail duplicates (video_id): none")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
