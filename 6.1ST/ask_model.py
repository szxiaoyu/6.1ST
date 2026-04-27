import base64
import os
import pymysql
import json
##25年9月26号修改
import sys
#添加当前项目目录到python路径
sdk_path = os.path.join(os.path.dirname(__file__), "volcengine-python-sdk-master")
sys.path.append(sdk_path)
#volcenginesdkarkruntime文件夹相对路径导入
from volcenginesdkarkruntime import Ark

DB_CONFIG = {
    "host": "localhost",
    "user": "app_user",
    "password": "517970",
    "database": "classroom_ai",
    "port": 3306,
    "charset": "utf8mb4",
}

# 初始化大模型Client
client = Ark(
    api_key="9504bbc0-98ab-4ca7-8f46-feebb046a557",
)


#以下是未修改原版本
'''
from volcenginesdkarkruntime import ark

# 数据库文件名
DB_CONFIG = {
    "host": "localhost",
    "user": "app_user",
    "password": "517970",
    "database": "classroom_ai",
    "port": 3306,
    "charset": "utf8mb4",
}

# 初始化大模型Client
client = ark(
    api_key="9504bbc0-98ab-4ca7-8f46-feebb046a557",
)
'''

# 将图片转为Base64编码
def encode_image(image_path):
    with open(image_path, "rb") as image_file:#二进制形式“rb”打开文件
        return base64.b64encode(image_file.read()).decode('utf-8')

# 查询数据库
def query_db(video_id, video_time):
    conn = pymysql.connect(**DB_CONFIG)
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT video_st, video_action FROM video_detail WHERE video_id=%s AND video_time=%s",
                (video_id, video_time)
            )
            row = cursor.fetchone()
    finally:
        conn.close()
    if row:
        return {"video_st": row[0], "video_action": row[1]}
    return None

# 插入数据库
def insert_db(video_id, video_time, video_st, video_action):
    conn = pymysql.connect(**DB_CONFIG)
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                "INSERT INTO video_detail (video_id, video_name, video_time, video_st, video_action) VALUES (%s, %s, %s, %s, %s)",
                (video_id, "", video_time, video_st, video_action)
            )
        conn.commit()
    finally:
        conn.close()

# 主函数
def ask_model(video_id, video_time, image_path):
    # 1. 查询数据库
    result = query_db(video_id, video_time)
    print("查询结果：", result)
    if result:
        print("数据库已存在，直接返回：", result)
        return result

    # 2. 读取图片并转base64
    ext = os.path.splitext(image_path)[-1].lower()
    if ext == ".png":
        img_format = "png"
    elif ext in [".jpg", ".jpeg"]:
        img_format = "jpeg"
    elif ext == ".webp":
        img_format = "webp"
    else:
        raise ValueError("不支持的图片格式")
    base64_image = encode_image(image_path)

    # 3. 调用大模型
    prompt = "识别图片中是否包含教师讲话、教师板书、教师演示、教师提问、教师点名行为。如果有则返回以下json数据格式{\"video_st\":\"T\",\"video_action\":\"教师板书\"}video_action为具体的行为中的一种。如果没有以上行为或者画面中未看到老师，则返回{\"video_st\":\"S\",\"video_action\":\"其他\"}。数据返回格式严格执行此json格式。"
    response = client.chat.completions.create(
        model="doubao-1.5-vision-pro-250328",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/{img_format};base64,{base64_image}"
                        },
                    },
                    {
                        "type": "text",
                        "text": prompt,
                    },
                ],
            }
        ],
    )
    # 4. 解析返回内容
    content = response.choices[0].message.content
    try:
        # 兼容模型返回内容为字符串或代码块
        if isinstance(content, str):
            json_str = content.strip()
        else:
            json_str = content[0].get("text", "").strip()
        # 去除代码块标记
        if json_str.startswith("```json"):
            json_str = json_str[7:]
        if json_str.endswith("```"):
            json_str = json_str[:-3]
        result_json = json.loads(json_str)
        video_st = result_json.get("video_st", "")
        video_action = result_json.get("video_action", "")
    except Exception as e:
        print("解析大模型返回内容失败：", e)
        raise

    # 5. 插入数据库
    insert_db(video_id, video_time, video_st, video_action)
    print("大模型识别并入库：", result_json)
    return result_json

# 示例调用
if __name__ == "__main__":
    # 替换为实际参数
    video_id = "1234567890"
    video_time = "00:06"
    image_path = "test2.png"
    result = ask_model(video_id, video_time, image_path)
    print(result)