import pymysql

DB_CONFIG = {
    "host": "localhost",
    "user": "app_user",
    "password": "517970",
    "database": "classroom_ai",
    "port": 3306,
    "charset": "utf8mb4",
}

SQL_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS video_detail (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        video_id VARCHAR(128) NOT NULL,
        video_name VARCHAR(255) NOT NULL,
        video_time VARCHAR(10) NOT NULL,
        video_st VARCHAR(10) NOT NULL,
        video_action VARCHAR(255),
        INDEX idx_video_detail_video_time (video_id, video_time)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """,
    """
    CREATE TABLE IF NOT EXISTS user_record (
        user_record_id VARCHAR(128) PRIMARY KEY,
        user_id VARCHAR(128) NOT NULL,
        video_id VARCHAR(128) NOT NULL,
        video_size INT NOT NULL,
        state TINYINT NOT NULL DEFAULT 0,
        CONSTRAINT chk_user_record_video_size CHECK (video_size IN (6, 12, 18, 24, 30)),
        CONSTRAINT chk_user_record_state CHECK (state IN (0, 1)),
        CONSTRAINT fk_user_record_video FOREIGN KEY (video_id) REFERENCES video_detail(video_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """,
    """
    CREATE TABLE IF NOT EXISTS user_record_detail (
        detail_id BIGINT AUTO_INCREMENT PRIMARY KEY,
        user_record_id VARCHAR(128) NOT NULL,
        video_time VARCHAR(10) NOT NULL,
        video_st VARCHAR(10) NOT NULL,
        video_action VARCHAR(255),
        createtime TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        CONSTRAINT fk_user_record_detail FOREIGN KEY (user_record_id) REFERENCES user_record(user_record_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """,
    "CREATE INDEX idx_video_detail_name ON video_detail(video_name);",
    "CREATE INDEX idx_user_record_user ON user_record(user_id);",
    "CREATE INDEX idx_user_record_video ON user_record(video_id);",
    "CREATE INDEX idx_user_record_detail_record ON user_record_detail(user_record_id);",
]

def main():
    conn = pymysql.connect(**DB_CONFIG)
    try:
        with conn.cursor() as cursor:
            for stmt in SQL_STATEMENTS:
                cursor.execute(stmt)
        conn.commit()
        print("MySQL tables created successfully.")
    finally:
        conn.close()

if __name__ == "__main__":
    main() 