import sqlite3
import pymysql

SQLITE_DB = "database.sqlite"

MYSQL_CONFIG = {
    "host": "localhost",
    "user": "app_user",
    "password": "517970",
    "database": "classroom_ai",
    "port": 3306,
    "charset": "utf8mb4",
}

TABLES = ["video_detail", "user_record", "user_record_detail"]


def migrate_table(table_name, sqlite_conn, mysql_conn):
    s_cur = sqlite_conn.cursor()
    s_cur.execute(f"SELECT * FROM {table_name}")
    rows = s_cur.fetchall()

    if not rows:
        print(f"{table_name}: no rows, skipped")
        return

    col_names = [desc[0] for desc in s_cur.description]
    cols = ", ".join(col_names)
    placeholders = ", ".join(["%s"] * len(col_names))
    sql = f"INSERT INTO {table_name} ({cols}) VALUES ({placeholders})"

    with mysql_conn.cursor() as m_cur:
        m_cur.executemany(sql, rows)
    mysql_conn.commit()
    print(f"{table_name}: migrated {len(rows)} rows")


def main():
    sqlite_conn = sqlite3.connect(SQLITE_DB)
    mysql_conn = pymysql.connect(**MYSQL_CONFIG)

    try:
        for table_name in TABLES:
            migrate_table(table_name, sqlite_conn, mysql_conn)
    finally:
        sqlite_conn.close()
        mysql_conn.close()


if __name__ == "__main__":
    main()
