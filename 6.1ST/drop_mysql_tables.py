import pymysql

MYSQL_CONFIG = {
    "host": "localhost",
    "user": "app_user",
    "password": "517970",
    "database": "classroom_ai",
    "port": 3306,
    "charset": "utf8mb4",
}

TABLES = ["user_record_detail", "user_record", "video_detail"]


def main():
    conn = pymysql.connect(**MYSQL_CONFIG)
    try:
        with conn.cursor() as cur:
            for table in TABLES:
                cur.execute(f"DROP TABLE IF EXISTS {table}")
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    main()
