# 课堂师生行为智能识别系统

基于深度学习的课堂师生行为智能识别系统，采用 YOLOv8 目标检测算法和大语言模型实现师生行为的自动识别与 S-T 分析。

## 项目简介

本系统是一个智能化的课堂师生行为分析工具，能够自动识别课堂视频中的教师和学生行为：

### 教师行为
- 👄 教师讲话
- ✍️ 教师板书
- 📋 教师演示
- ❓ 教师提问
- 👆 教师点名

### 学生行为
- 📖 学生阅读
- ✍️ 学生书写
- 🙋 学生举手
- 💬 学生讨论
- 👀 学生听讲

系统采用 Flask + Vue.js 技术栈，支持视频上传、实时识别、数据分析和可视化展示等功能。

## 技术栈

### 后端
- **Flask** - Web 框架
- **Flask-SocketIO** - WebSocket 实时通信
- **Flask-CORS** - 跨域资源共享
- **YOLOv8 (Ultralytics)** - 目标检测算法
- **OpenCV** - 计算机视觉处理
- **PyMySQL** - MySQL 数据库连接
- **火山引擎大模型 API** - 多模态语义理解

### 前端
- **Vue.js** - 前端框架
- **Element UI** - UI 组件库
- **Socket.IO Client** - WebSocket 客户端
- **Axios** - HTTP 客户端

### 深度学习
- **PyTorch** - 深度学习框架
- **YOLOv8s** - 师生行为检测模型

## 系统架构

```
┌─────────────────────────────────────────────────────┐
│                    前端表示层                         │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐              │
│  │视频导入 │  │行为识别 │  │S-T分析 │              │
│  └─────────┘  └─────────┘  └─────────┘              │
└──────────────────────┬──────────────────────────────┘
                       │ HTTP / WebSocket
┌──────────────────────▼──────────────────────────────┐
│                   业务逻辑层                         │
│  ┌───────────┐  ┌───────────┐  ┌───────────┐       │
│  │视频处理   │  │行为检测   │  │大模型集成 │       │
│  └───────────┘  └───────────┘  └───────────┘       │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────┐
│                   数据访问层                         │
│              MySQL 数据库 (缓存)                      │
└─────────────────────────────────────────────────────┘
```

## 功能特性

### 1. 视频管理
- 支持 MP4、AVI、MOV 等常见视频格式
- 最大支持 500MB 视频文件
- 演示视频库管理（支持双视角：T视角/S视角）

### 2. 行为识别
- 基于 YOLOv8 的实时目标检测
- 支持自定义帧间隔（6s/12s/18s/24s/30s）
- 逐帧手动控制识别流程
- 识别结果可视化标注
- 支持多目标同时识别

### 3. 大模型辅助
- 火山引擎豆包视觉大模型二次验证
- 智能缓存机制，避免重复调用
- 显著降低 API 调用成本

### 4. 数据分析
- S-T 课堂教学分析
- 行为频次统计
- Rt-Ch 互动模式分析（讲授型/对话型/练习型）
- 数据导出（CSV 格式）

### 5. 实时通信
- WebSocket 双向通信
- 实时视频帧推送
- 检测进度可视化

### 6. 视频切片
- 支持自定义切片时长
- 自动生成关键帧图片
- 便于快速浏览和标注

## 安装部署

### 环境要求
- Python 3.8+
- MySQL 5.7+ (可选，默认使用 SQLite)
- Windows 10+ / Linux / macOS

### 1. 克隆项目
```bash
git clone https://github.com/yourusername/classroom-behavior-recognition.git
cd classroom-behavior-recognition
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

### 3. 配置数据库（可选）

如果使用 MySQL 数据库：
```sql
CREATE DATABASE classroom_ai DEFAULT CHARSET=utf8mb4;
CREATE USER 'app_user'@'localhost' IDENTIFIED BY 'your_password';
GRANT ALL PRIVILEGES ON classroom_ai.* TO 'app_user'@'localhost';
FLUSH PRIVILEGES;
```

然后修改 `ask_model.py` 中的数据库配置：
```python
DB_CONFIG = {
    "host": "localhost",
    "user": "app_user",
    "password": "your_password",
    "database": "classroom_ai",
    "port": 3306,
    "charset": "utf8mb4",
}
```

### 4. 配置火山引擎 API

在 `ask_model.py` 中配置您的 API 密钥：
```python
client = Ark(
    api_key="your_api_key",
)
```

### 5. 准备模型文件

将训练好的 YOLOv8 模型文件 `best.pt` 放到以下路径：
```
weights/yolov8s/weights/best.pt
```

### 6. 初始化数据库
```bash
python init_db.py
```

### 7. 运行系统
```bash
python run.py
```

访问 http://localhost:5000 即可使用系统。

## 项目结构

```
6.1ST/
├── run.py                      # Flask 主应用
├── ask_model.py                # 大模型集成模块
├── user_record.py              # 视频切片模块
├── init_db.py                  # 数据库初始化
├── requirements.txt             # Python 依赖
├── templates/                   # HTML 模板
│   ├── video.html             # 视频导入页面
│   ├── detection.html          # 行为识别页面
│   └── analysis.html           # S-T 分析页面
├── static/                      # 静态资源
│   ├── uploads/               # 上传视频目录
│   ├── results/               # 分析结果目录
│   └── demo/                   # 演示视频目录
├── weights/                     # 模型权重目录
├── 毕业论文初稿.md              # 项目论文
├── 数据库设计报告.md            # 数据库设计文档
└── 业务流程图.png              # 系统业务流程图
```

## 数据库设计

系统使用关系型数据库存储识别结果，包含三张表：

1. **video_detail** - 视频帧级识别结果缓存表
2. **user_record** - 用户会话记录表
3. **user_record_detail** - 会话明细表

详见 [数据库设计报告.md](./数据库设计报告.md)

## S-T 分析说明

S-T 分析是课堂教学分析的重要方法：

- **T (Teacher)** - 教师活动时间
- **S (Student)** - 学生活动时间

通过 Rt（师生比）和 Ch（互动度）两个指标，可以将课堂分为：
- 📚 **讲授型** - 教师讲授为主
- 💬 **对话型** - 师生互动频繁
- ✍️ **练习型** - 学生活动为主

## 使用说明

### 视频识别流程

1. **上传视频**：在视频导入页面选择本地视频文件上传
2. **选择场景**：可选择预设的演示场景（双视角）
3. **开始检测**：设置帧间隔参数，点击开始识别
4. **查看结果**：系统自动逐帧处理，实时展示识别结果
5. **人工校正**：可手动修改识别错误的标签
6. **导出数据**：检测完成后导出 CSV 格式结果

### S-T 分析流程

1. **导入数据**：上传已导出的 CSV 文件或使用识别结果
2. **查看分析**：系统自动生成 S-T 分析图表
3. **解读结果**：查看 Rt-Ch 散点图，判断课堂互动模式

## API 接口

| 接口 | 方法 | 描述 |
|------|------|------|
| `/api/load_model` | POST | 加载检测模型 |
| `/api/start_detection` | POST | 开始检测 |
| `/api/stop_detection` | POST | 停止检测 |
| `/api/next_frame` | POST | 下一帧 |
| `/api/upload_video` | POST | 上传视频 |
| `/api/export_data` | POST | 导出数据 |
| `/api/import_data` | POST | 导入数据 |
| `/api/get_scenes` | GET | 获取演示场景 |
| `/api/slice_video` | POST | 视频切片 |
| `/api/ask_model` | POST | 大模型分析 |

## 开发指南

### 添加新的行为类型

1. 重新训练 YOLOv8 模型，添加新的类别
2. 更新 `run.py` 中的类别名称
3. 更新 `ask_model.py` 中的提示词

### 更换大模型

修改 `ask_model.py` 中的模型配置：
```python
response = client.chat.completions.create(
    model="your_model_name",
    messages=[...]
)
```

## 性能优化

- GPU 加速：系统支持 CUDA 加速，请确保安装了 CUDA 驱动
- 缓存机制：大模型识别结果自动缓存，相同场景无需重复调用
- 多线程处理：检测任务在独立线程中执行，不阻塞主线程

## 常见问题

**Q: 模型加载失败？**
A: 请检查模型文件路径是否正确，确保 `weights/yolov8s/weights/best.pt` 存在。

**Q: 大模型调用失败？**
A: 请检查 API 密钥是否正确，网络连接是否正常。

**Q: 视频无法播放？**
A: 请确保视频格式为支持的格式（MP4/AVI/MOV），文件大小不超过 500MB。

**Q: 如何添加学生行为识别？**
A: 需要重新训练 YOLOv8 模型，添加学生行为的标注数据。

## 论文文档

本项目附带完整的毕业论文，详见 [毕业论文初稿.md](./毕业论文初稿.md)

## 许可证

本项目仅供学术研究和学习使用。

## 致谢

- [Ultralytics](https://github.com/ultralytics/ultralytics) - YOLOv8 实现
- [火山引擎](https://www.volcengine.com/) - 大模型 API 支持
- [Flask](https://flask.palletsprojects.com/) - Web 框架
- [Vue.js](https://vuejs.org/) - 前端框架
