import pymysql

MYSQL_CONFIG = {
    "host": "localhost",
    "user": "app_user",
    "password": "517970",
    "database": "classroom_ai",
    "port": 3306,
    "charset": "utf8mb4",
}

TABLES = ["video_detail", "user_record", "user_record_detail"]


def main():
    conn = pymysql.connect(**MYSQL_CONFIG)
    try:
        with conn.cursor() as cur:
            for table in TABLES:
                cur.execute(f"SHOW TABLES LIKE '{table}'")
                if not cur.fetchone():
                    print(f"{table}: not found")
                    continue
                cur.execute(f"SELECT COUNT(*) FROM {table}")
                count = cur.fetchone()[0]
                print(f"{table}: {count} rows")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
