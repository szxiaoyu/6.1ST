from flask import Flask, request, jsonify, send_file, send_from_directory, render_template
from flask_cors import CORS                                                                 #设置跨域访问
from flask_socketio import SocketIO, emit                                                   #实时双向通信；发送事件和数据
import os                                                                                   #处理文件和目录路径
import cv2                                                                                  #视觉核心库，处理图像、视频的读取、处理、显示和保存
import numpy as np                                                                          #多维数组处理（图像）
from ultralytics import YOLO                                                                #加载和运行YOLO目标检测模型（本项目中用于行为分析）
from PIL import Image, ImageDraw, ImageFont                                                 #图像编辑和绘制
import base64                                                                               #将图像转换为Base64字符串用于JSON嵌入或网络传输
import time                                                                                 #时间相关操作，延迟/代码执行时间等
from threading import Thread, Lock                                                          #多线程；线程锁，防止多个线程同时修改全局变量等
import pandas as pd                                                                         #用于处理表格等数据
from io import BytesIO, StringIO                                                            #内存中处理二进制数据；内存中处理字符串数据
import matplotlib.pyplot as plt                                                             #生成可视化图表（热力图、统计图等）
import uuid                                                                                 #生成唯一标识符
import logging                                                                              #记录运行日志
from datetime import datetime                                                               #处理时间戳（记录操作时间、生成时间等）
import json                                                                                 #解析和生成JSON数据
from user_record import save_video_slices                                                   #自定义模块
import glob                                                                                 #匹配文件路径（批量查找）
from ask_model import ask_model                                                             #自定义模块

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 添加新的配置类
class Config:
    UPLOAD_FOLDER = 'static/uploads'
    RESULTS_FOLDER = 'static/results'
    ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov'}
    ALLOWED_DATA_EXTENSIONS = {'csv'}
    MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB
    MODEL_CONFIDENCE = 0.5  # 模型置信度阈值
    DEFAULT_VIDEO = 'static/uploads/default.mp4'
    DEMO_FOLDER = 'static/demo'  # 添加演示视频目录配置

# 创建 Flask 应用
def create_app():
    app = Flask(__name__)
    CORS(app, resources={r"/*": {"origins": "*"}})#允许跨域访问
    
    socketio = SocketIO(
        app,
        cors_allowed_origins="*",
        async_mode='threading',
        logger=True,
        engineio_logger=True,
        ping_timeout=60,
        ping_interval=25,
        always_connect=True,
        manage_session=False
    )
    
    # 修改 Jinja2 的分隔符，避免与 Vue.js 冲突
    app.jinja_env.variable_start_string = '[['
    app.jinja_env.variable_end_string = ']]'
    
    # 应用配置
    app.config.from_object(Config)
    
    # 添加文件类型检查函数
    def allowed_video_file(filename):
        return '.' in filename and \
            filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_VIDEO_EXTENSIONS']
            
    def allowed_data_file(filename):
        return '.' in filename and \
            filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_DATA_EXTENSIONS']
    
    # 确保必要的目录存在
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)
    os.makedirs(app.config['DEMO_FOLDER'], exist_ok=True)  # 确保演示视频目录存在
    
    # 配置日志
    logging.basicConfig(
        filename='app.log',
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # 获取当前文件的绝对路径并设置模型路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, 'weights', 'yolov8s', 'weights', 'best.pt')
    
    # 行为检测器类
    class BehaviorDetector:
        def __init__(self):
            self.model = None
            self.current_frame = None
            self.is_running = False
            self.detection_thread = None
            self.frame_count = 0
            self.current_results = []
            self.table_data = []  # 存储原始数据
            self.modified_data = []  # 存储修改后的数据
            self.lock = Lock()
            self.session_id = None
            self.confidence_threshold = app.config['MODEL_CONFIDENCE']
            self.detection_stats = {
                'total_frames': 0,
                'detected_actions': {},
                'processing_time': 0
            }
            self.frame_interval = 5
            self.waiting_for_next = False
            self.analysis_data = None  # 用于存储导入的分析数据
            
        def load_model(self):
            try:
                print(f"尝试加载模型，路径: {model_path}")
                if not os.path.exists(model_path):
                    print(f"模型文件不存在: {model_path}")
                    return False
                self.model = YOLO(model_path)
                print("模型加载成功")
                return True
            except Exception as e:
                print(f"模型加载失败: {str(e)}")
                return False
                
        def start_detection(self, video_path, frame_interval=5):
            try:
                if self.is_running:
                    return False
                
                self.frame_interval = frame_interval
                self.waiting_for_next = True
                
                if not self.model:
                    if not self.load_model():
                        return False
                
                self.is_running = True
                self.frame_count = 0  # 重置帧计数器
                self.table_data = []  # 清空表格数据
                self.detection_thread = Thread(target=self._detection_loop, args=(video_path,))
                self.detection_thread.daemon = True
                self.detection_thread.start()
                return True
                
            except Exception as e:
                print(f"启动检测失败: {str(e)}")
                self.is_running = False
                return False
            
        def stop_detection(self):
            try:
                self.is_running = False
                if self.detection_thread and self.detection_thread.is_alive():
                    self.detection_thread.join(timeout=5)  # 等待最多5秒
                self.detection_thread = None
                print("检测已停止")
            except Exception as e:
                print(f"停止检测时出错: {str(e)}")
            
        def _detection_loop(self, video_path):
            try:
                print(f"开始打开视频: {video_path}")
                cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    error_msg = f"无法打开视频: {video_path}"
                    print(error_msg)
                    return
                
                print(f"成功打开视频: {video_path}")
                #获取帧率
                fps = cap.get(cv2.CAP_PROP_FPS)
                frame_interval = 1.0 / fps if fps > 0 else 0.033
                
                frame_count = 0
                skip_frames = 5
                
                while self.is_running:
                    ret, frame = cap.read()     #直接创建并赋值
                    if not ret:
                        print("视频读取完成或出错")
                        break
                    
                    frame_count += 1
                    self.frame_count = frame_count  # 更新类的帧计数器
                    
                    if frame_count % self.frame_interval == 0:
                        # 等待"下一帧"信号
                        while self.waiting_for_next and self.is_running:
                            time.sleep(0.1)
                        
                        # 处理当前帧
                        try:
                            # 执行检测
                            results = self.model(frame, conf=self.confidence_threshold)
                            detected_actions = []
                            
                            # 收集所有检测框
                            all_boxes = []
                            for r in results:
                                boxes = r.boxes
                                for box in boxes:
                                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                                    cls = int(box.cls[0])
                                    conf = float(box.conf[0])
                                    center_y = (y1 + y2) // 2
                                    center_x = (x1 + x2) // 2
                                    all_boxes.append({
                                        'box': (x1, y1, x2, y2),
                                        'cls': cls,
                                        'conf': conf,
                                        'center': (center_x, center_y)
                                    })
                            
                            # 按照从上到下，从左到右排序
                            row_threshold = 50
                            rows = {}
                            
                            for box in all_boxes:
                                center_y = box['center'][1]
                                assigned = False
                                for row_y in rows.keys():
                                    if abs(center_y - row_y) < row_threshold:
                                        rows[row_y].append(box)
                                        assigned = True
                                        break
                                if not assigned:
                                    rows[center_y] = [box]
                            
                            # 对每一行内部按x坐标排序，并按y坐标对行排序
                            sorted_rows = sorted(rows.keys())
                            action_number = 1

                            for row_y in sorted_rows:
                                row_boxes = sorted(rows[row_y], key=lambda x: x['center'][0])
                                for box in row_boxes:
                                    x1, y1, x2, y2 = box['box']#解构
                                    cls = box['cls']
                                    conf = box['conf']

                                    # 绘制检测框
                                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)    #坐标、颜色、线条宽度

                                    # 计算标签位置（框的中心）
                                    box_center_x = (x1 + x2) // 2
                                    box_center_y = (y1 + y2) // 2

                                    # 分别绘制编号和行为标签
                                    number_label = f"#{action_number}"
                                    action_label = f"{self.model.names[cls]}"

                                    # 使用不同的字体大小和样式
                                    # 编号放在框的中心，使用较大字体
                                    # 编号放在框的中心，使用更大字体，不带背景
                                    frame = self.put_chinese_text(
                                        frame,
                                        number_label,
                                        (box_center_x - 20, box_center_y),  # 稍微调整位置以居中
                                        font_size=48,  # 增大字体
                                        font_color=(255, 255, 255)  # 白色
                                    )

                                    # 行为标签放在框的上方，使用较大字体和更深的颜色
                                    frame = self.put_chinese_text(
                                        frame,
                                        action_label,
                                        (x1, y1),  # 稍微调整位置以适应更大的字体
                                        font_size=32,  # 增大字体
                                        font_color=(0, 200, 0)  # 更深的绿色
                                    )

                                    # 添加到检测结果
                                    detected_actions.append({
                                        'number': action_number,
                                        'action': self.model.names[cls],
                                        'confidence': conf,
                                        'position': {'x': x1, 'y': y1}
                                    })

                                    action_number += 1
                                    self.current_frame = frame.copy()

                            # 发送处理后的帧和检测结果
                            if self.session_id:
                                try:
                                    # 转换图像格式
                                    _, buffer = cv2.imencode('.jpg', frame)
                                    frame_base64 = f"data:image/jpeg;base64,{base64.b64encode(buffer).decode()}"
                                    
                                    # 发送数据
                                    socketio.emit('frame_update', {
                                        'frame': frame_base64,
                                        'actions': detected_actions,
                                        'frame_count': frame_count  # 使用当前帧计数
                                    }, room=self.session_id)
                                    
                                    # 更新表格数据
                                    self.update_table_data(detected_actions)
                                    
                                    print(f"已发送第 {frame_count} 帧，检测到 {len(detected_actions)} 个行为")
                                    
                                    # 发送帧后等待下一帧信号
                                    self.waiting_for_next = True
                                    
                                except Exception as e:
                                    print(f"发送帧 {frame_count} 时出错: {str(e)}")
                        
                        except Exception as e:
                            print(f"处理帧 {frame_count} 时出错: {str(e)}")
                            continue
                    
                    time.sleep(frame_interval)
            
            except Exception as e:
                print(f"视频处理主循环出错: {str(e)}")
            finally:
                if cap:
                    cap.release()
                print("视频处理完成，释放资源")
            
        def update_table_data(self, detected_actions):
            if detected_actions:
                current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                self.table_data.append({
                    'frame_id': self.frame_count,
                    'time': current_time,
                    'actions': [
                        {
                            'number': action['number'],
                            'action': action['action'],
                            'confidence': action['confidence']
                        }
                        for action in detected_actions
                    ]
                })
                
        def put_chinese_text(self, frame, text, position, font_size=20, font_color=(0, 255, 0), background_color=None):
            """增强版文字绘制函数，支持背景色和不同颜色"""
            pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))     #将图像转换为RGB格式
            draw = ImageDraw.Draw(pil_image)
            
            try:
                font_path = os.path.join('msyh.ttc') if os.name == 'nt' else "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
                font = ImageFont.truetype(font_path, font_size)
            except IOError:
                return frame    #如果字体加载失败，则返回原图像
            
            # 获取文本大小
            bbox = draw.textbbox(position, text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            
            # 如果需要绘制背景
            if background_color:
                # 绘制略大于文本的背景矩形
                padding = 4
                background_bbox = [
                    position[0] - padding,
                    position[1] - padding,
                    position[0] + text_width + padding,
                    position[1] + text_height + padding
                ]
                draw.rectangle(background_bbox, fill=background_color)
            
            # 绘制文本
            draw.text(position, text, font=font, fill=font_color)
            #图像转换回BGR格式
            return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        def get_frame(self):
            return self.current_frame
            
        def get_table_data(self):
            return self.table_data
        
        def create_rt_ch_plot(self):
            """创建 Rt-Ch 图"""
            try:
                plt.rcParams['font.sans-serif'] = ['SimHei']
                plt.rcParams['axes.unicode_minus'] = False
                
                fig, ax = plt.subplots(figsize=(8, 8))
                
                # 绘制边界
                x = np.linspace(0, 1, 100)
                y = 1 - x
                
                # 绘制主要区域
                plt.plot([0, 1], [0, 0], 'k-', linewidth=2)  # 底边
                plt.plot([0, 0], [0, 1], 'k-', linewidth=2)  # 左边
                plt.plot([0, 1], [1, 0], 'k-', linewidth=2)  # 斜边
                
                # 添加区域分隔线
                plt.plot([0.3, 0.7], [0.7, 0.3], 'k--', linewidth=1)
                
                # 添加文本标签
                plt.text(0.15, 0.15, '练习型', fontsize=12, ha='center', va='center')
                plt.text(0.5, 0.5, '对话型\n混合型', fontsize=12, ha='center', va='center')
                plt.text(0.85, 0.15, '讲授型', fontsize=12, ha='center', va='center')
                
                # 添加红点标记
                plt.plot(0.85, 0.15, 'ro', markersize=8)
                
                # 设置坐标轴
                plt.xlim(-0.1, 1.1)
                plt.ylim(-0.1, 1.1)
                plt.xlabel('Rt', fontsize=12)
                plt.ylabel('Ch', fontsize=12)
                
                # 设置背景网格
                plt.grid(True, linestyle='--', alpha=0.3)
                
                # 保存图片
                save_path = os.path.join('static', 'uploads', 'rt-ch.png')
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                plt.close()
                
                return True, save_path
            except Exception as e:
                print(f"创建 Rt-Ch 图失败: {str(e)}")
                return False, str(e)
        
        def analyze_st_data(self,data):
            """分析导入的数据"""
            try:
                if data is None:
                    return None
                    
                # 这里可以添加更多的数据分析逻辑
                analysis_result = {
                    'total_records': len(data),
                    'unique_actions': data['识别结果'].unique().tolist(),
                    'time_range': [
                        data['识别时间'].min(),
                        data['识别时间'].max()
                    ]
                }
                
                return analysis_result
                
            except Exception as e:
                print(f"分析数据时出错: {str(e)}")
                return None
        
        def save_detection_results(self):
            """保存检测结果到文件"""
            try:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                results_dir = os.path.join('static', 'results')
                os.makedirs(results_dir, exist_ok=True)
                
                # 保存表格数据
                df = pd.DataFrame(self.table_data)
                df.to_csv(os.path.join(results_dir, f'detection_results_{timestamp}.csv'), index=False)
                
                # 保存分析结果
                analysis = self.analyze_st_data(self.table_data)
                if analysis:
                    with open(os.path.join(results_dir, f'analysis_{timestamp}.json'), 'w') as f:
                        json.dump(analysis, f, indent=4)
                
                return True
            except Exception as e:
                logging.error(f"保存检测结果失败: {str(e)}")
                return False

        def reset_stats(self):
            """重置检测统计信息"""
            self.detection_stats = {
                'total_frames': 0,
                'detected_actions': {},
                'processing_time': 0
            }
        
        def get_stats(self):
            """获取检测统计信息"""
            return self.detection_stats
        
        def _update_stats(self, detected_actions, process_time):
            """更新检测统计信息"""
            self.detection_stats['total_frames'] += 1
            self.detection_stats['processing_time'] += process_time
            
            # 使用 action['action'] 而不是整个字典作为键
            for action in detected_actions:#在检测列表中
                action_name = action['action']
                if action_name in self.detection_stats['detected_actions']:#在对象属性里的字典
                    self.detection_stats['detected_actions'][action_name] += 1
                else:
                    self.detection_stats['detected_actions'][action_name] = 1

        def update_action(self, frame_id, action_number, new_action):
            """更新指定帧中指定编号的行为"""
            # 在原始数据中查找并更新
            for frame_data in self.table_data:
                if frame_data['frame_id'] == frame_id:
                    for action in frame_data['actions']:
                        if action['number'] == action_number:
                            action['action'] = new_action
                            # 保存修改后的数据
                            modified_frame = frame_data.copy()
                            modified_frame['is_modified'] = True
                            if modified_frame not in self.modified_data:
                                self.modified_data.append(modified_frame)
                            return True
            return False

        def get_export_data(self):
            """获取导出数据，优先使用修改后的数据"""
            export_data = []
            processed_frames = set()

            # 首先添加修改过的数据
            for frame in self.modified_data:
                frame_id = frame['frame_id']
                processed_frames.add(frame_id)
                for action in frame['actions']:
                    export_data.append({
                        '识别编号': f"{action['number']}",
                        '关键帧': f"Frame_{frame_id}",
                        '识别时间': frame['time'],
                        '识别结果': action['action'],
                        '置信度': f"{action['confidence']:.1%}"
                    })

            # 添加未修改的原始数据
            for frame in self.table_data:
                if frame['frame_id'] not in processed_frames:
                    for action in frame['actions']:
                        export_data.append({
                            '识别编号': f"{action['number']}",
                            '关键帧': f"Frame_{frame['frame_id']}",
                            '识别时间': frame['time'],
                            '识别结果': action['action'],
                            '置信度': f"{action['confidence']:.1%}"
                        })

            return export_data

    detector = BehaviorDetector()
    
    @app.route('/')
    def index():
        return send_from_directory('templates', 'video.html')  # 默认显示视频导入页面

    @app.route('/video')
    def video():
        return send_from_directory('templates', 'video.html')

    @app.route('/detection')
    def detection():
        return send_from_directory('templates', 'detection.html')

    @app.route('/analysis')
    def analysis():
        return send_from_directory('templates', 'analysis.html')

    # WebSocket 事件处理
    @socketio.on('connect')
    def handle_connect():
        print(f"Client connected: {request.sid}")
        detector.session_id = request.sid
        emit('connected', {'status': 'connected', 'sid': request.sid})
    
    @socketio.on('disconnect')
    def handle_disconnect():
        print(f"Client disconnected: {request.sid}")
        detector.session_id = None
    
    # 静态文件路由
    @app.route('/static/<path:filename>')
    def serve_static(filename):
        return send_from_directory('static', filename)
    
    # API 路由
    @app.route('/api/load_model', methods=['POST'])
    def load_model():
        success = detector.load_model()
        return jsonify({'success': success})

    @app.route('/api/start_detection', methods=['POST'])
    def start_detection():
        try:
            video_path = request.json.get('video_path')
            frame_interval = request.json.get('frame_interval', 5)  # 获取帧间隔参数
            
            if not video_path:
                return jsonify({'error': '没有提供视频路径'}), 400
            
            print(f"开始处理视频，路径: {video_path}, 帧间隔: {frame_interval}")
            
            # 修改路径处理
            video_path = os.path.join(os.getcwd(), video_path)
            if not os.path.exists(video_path):
                print(f"视频文件不存在: {video_path}")
                return jsonify({'error': f'视频文件不存在: {video_path}'}), 400
            
            # 确保模型已加载
            if not detector.model:
                print("正在加载模型...")
                if not detector.load_model():
                    return jsonify({'error': '模型加载失败'}), 500
            
            # 停止之前的检测（如果有）
            if detector.is_running:
                detector.stop_detection()
                time.sleep(1)
            
            # 启动新的检测
            success = detector.start_detection(video_path, frame_interval)
            if success:
                print(f"检测启动成功，使用帧间隔: {frame_interval}")
                return jsonify({'success': True})
            else:
                print("检测启动失败")
                return jsonify({'error': '启动检测失败'}), 500
            
        except Exception as e:
            print(f"启动检测时出错: {str(e)}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/stop_detection', methods=['POST'])
    def stop_detection():
        detector.stop_detection()
        return jsonify({'success': True})
    
    @app.route('/api/get_frame', methods=['GET'])
    def get_frame():
        frame = detector.get_frame()
        return jsonify({'frame': frame})
    
    @app.route('/api/get_table_data', methods=['GET'])
    def get_table_data():
        data = detector.get_table_data()
        return jsonify({'data': data})
    
    @app.route('/api/upload_video', methods=['POST'])
    def upload_video():
        if 'file' not in request.files:
            return jsonify({'error': '没有文件上传'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': '没有选择文件'}), 400

        if not allowed_video_file(file.filename):
            return jsonify({'error': '不支持的文件格式'}), 400

        if file:
            try:
                filename = '112233.mp4'
                save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(save_path)
                return jsonify({
                    'success': True,
                    'filename': str(uuid.uuid4()) + '.mp4',
                    'path': save_path
                })
            except Exception as e:
                logging.error(f"文件上传失败: {str(e)}")
                return jsonify({'error': '文件上传失败'}), 500
    
    @app.route('/api/export_data', methods=['POST'])
    def export_data():
        try:
            if detector.is_running:
                return jsonify({'error': '请先停止识别再导出数据'}), 400
            
            data = detector.get_export_data()
            
            if not data:
                return jsonify({'error': '没有可导出的数据'}), 400
            
            # 创建DataFrame并保存为CSV
            df = pd.DataFrame(data)
            output = StringIO()
            df.to_csv(output, index=False, encoding='utf-8-sig')
            
            csv_data = output.getvalue().encode('utf-8-sig')
            mem = BytesIO()
            mem.write(csv_data)
            mem.seek(0)
            
            return send_file(
                mem,
                mimetype='text/csv',
                as_attachment=True,
                download_name='behavior_detection.csv'
            )
        except Exception as e:
            print(f"导出数据时出错: {str(e)}")
            return jsonify({'error': '导出数据失败'}), 500
    
    @app.route('/api/create_rt_ch_plot', methods=['POST'])
    def create_rt_ch_plot():
        success, result = detector.create_rt_ch_plot()
        if success:
            return jsonify({
                'success': True,
                'image_path': result
            })
        return jsonify({
            'success': False,
            'error': result
        }), 400
    
    @app.route('/api/import_data', methods=['POST'])
    def import_data():
        try:
            if 'file' not in request.files:
                return jsonify({'error': '没有文件上传'}), 400
            
            file = request.files['file']
            if file.filename == '':
                return jsonify({'error': '没有选择文件'}), 400
            
            if not file.filename.endswith('.csv'):
                return jsonify({'error': '请上传CSV文件'}), 400
            
            # 读取CSV文件
            df = pd.read_csv(file, encoding='utf-8-sig')
            
            # 处理数据
            analysis_data = {
                'data': df.to_dict('records'),
                'columns': [
                    {'prop': col, 'label': col, 'width': None}
                    for col in df.columns
                ]
            }
            
            # 保存数据供后续分析使用
            detector.analysis_data = df
            
            return jsonify({
                'success': True,
                'analysis': analysis_data
            })
            
        except Exception as e:
            print(f"导入数据时出错: {str(e)}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/analyze_st_data', methods=['POST'])
    def analyze_st_data():
        data = request.json.get('data')
        if not data:
            return jsonify({'error': '没有数据可分析'}), 400
        
        result = detector.analyze_st_data(data)
        if result:
            return jsonify({
                'success': True,
                'analysis': result
            })
        return jsonify({
            'success': False,
            'error': '分析失败'
        }), 400
    
    @app.route('/api/get_st_images', methods=['GET'])
    def get_st_images():
        """获取 S-T 分析相关的图片"""
        images = {
            'st_code': 'static/uploads/s-t-1.png',
            'st_interaction1': 'static/uploads/s-t-2.png',
            'st_interaction2': 'static/uploads/s-t-3.png',
            'rt_ch': 'static/uploads/rt-ch.png'
        }
        
        # 检查文件是否存在
        for key, path in images.items():
            if not os.path.exists(path):
                return jsonify({
                    'error': f'图片文件不存在: {key}'
                }), 404
        
        return jsonify({
            'success': True,
            'images': images
        })
    
    @app.route('/api/import_st_data', methods=['POST'])
    def import_st_data():
        """导入 S-T 分析数据"""
        if 'file' not in request.files:
            return jsonify({'error': '没有文件上传'}), 400
        
        file = request.files['file']
        if file.filename == '' or not file.filename.endswith('.csv'):
            return jsonify({'error': '无效的文件格式'}), 400
        
        try:
            # 读取 CSV 文件
            df = pd.read_csv(file)
            data = df.to_dict('records')
            
            # 分析数据
            analysis = detector.analyze_st_data(data)
            if not analysis:
                return jsonify({'error': '数据分析失败'}), 400
            
            return jsonify({
                'success': True,
                'data': data,
                'analysis': analysis
            })
        except Exception as e:
            return jsonify({
                'error': f'处理数据失败: {str(e)}'
            }), 400
    
    @app.route('/api/save_results', methods=['POST'])
    def save_results():
        """保存当前检测结果"""
        success = detector.save_detection_results()
        return jsonify({'success': success})
    
    @app.route('/api/get_detection_status', methods=['GET'])
    def get_detection_status():
        """获取检测状态"""
        return jsonify({
            'is_running': detector.is_running,
            'frame_count': detector.frame_count,
            'model_loaded': detector.model is not None
        })
    
    @app.route('/api/get_stats', methods=['GET'])
    def get_stats():
        """获取检测统计信息"""
        return jsonify({
            'success': True,
            'stats': detector.get_stats()
        })
    
    @app.route('/api/reset_stats', methods=['POST'])
    def reset_stats():
        """重置检测统计信息"""
        detector.reset_stats()
        return jsonify({'success': True})
    
    @app.route('/api/get_config', methods=['GET'])
    def get_config():
        """获取当前配置信息"""
        return jsonify({
            'success': True,
            'config': {
                'model_confidence': app.config['MODEL_CONFIDENCE'],
                'allowed_video_extensions': list(app.config['ALLOWED_VIDEO_EXTENSIONS']),
                'allowed_data_extensions': list(app.config['ALLOWED_DATA_EXTENSIONS']),
                'max_content_length': app.config['MAX_CONTENT_LENGTH']
            }
        })
    
    @app.route('/api/check_status', methods=['GET'])
    def check_status():
        return jsonify({
            'websocket_connected': detector.session_id is not None,
            'is_detecting': detector.is_running,
            'model_loaded': detector.model is not None
        })
    
    @app.route('/api/next_frame', methods=['POST'])
    def next_frame():
        detector.waiting_for_next = False
        return jsonify({'success': True})
    
    @app.route('/api/update_action', methods=['POST'])#更新指定帧中指定编号的行为
    def update_action():
        try:
            data = request.json
            frame_id = data.get('frame_id')
            action_number = data.get('action_number')
            new_action = data.get('new_action')
            
            if not all([frame_id, action_number, new_action]):
                return jsonify({'error': '参数不完整'}), 400
            
            success = detector.update_action(frame_id, action_number, new_action)
            return jsonify({'success': success})
        except Exception as e:
            print(f"更新行为时出错: {str(e)}")
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/get_scenes')#获取场景
    def get_scenes():
        demo_path = os.path.join(BASE_DIR, 'static', 'demo')
        scenes = []
        for d in os.listdir(demo_path):
            full_path = os.path.join(demo_path, d)
            if os.path.isdir(full_path):
                t_video = os.path.join(full_path, f"{d}-T视角.mp4")
                s_video = os.path.join(full_path, f"{d}-S视角.mp4")
                if os.path.exists(t_video) and os.path.exists(s_video):#确保双视角场景都存在
                    scenes.append(d)
        return jsonify({'success': True, 'scenes': scenes})
    
    @app.route('/api/slice_video', methods=['POST'])
    def api_slice_video():
        data = request.json
        scene = data.get('scene')
        slice_size = int(data.get('slice_size'))
        video_path = os.path.join(BASE_DIR, 'static', 'demo', scene, f"{scene}-T视角.mp4")
        output_dir = os.path.join(BASE_DIR, 'static', 'demo', scene, str(slice_size))
        if not os.path.exists(video_path):
            return jsonify({"success": False, "msg": "视频文件不存在"})
        save_video_slices(scene, slice_size, video_path, output_dir)
        return jsonify({"success": True, "msg": "切片完成"})
    
    @app.route('/api/get_slice_count')
    def get_slice_count():
        scene = request.args.get('scene')
        slice_duration = request.args.get('slice_duration')
        if not scene or not slice_duration:
            return jsonify({'success': False, 'msg': '参数缺失', 'count': 0})

        # 构造图片目录路径
        img_dir = os.path.join(BASE_DIR, 'static', 'demo', scene, str(slice_duration))
        if not os.path.isdir(img_dir):
            return jsonify({'success': True, 'count': 0})

        # 统计 png 图片数量
        img_list = glob.glob(os.path.join(img_dir, '*.png'))
        count = len(img_list)
        return jsonify({'success': True, 'count': count})
    
    @app.route('/api/ask_model', methods=['POST'])
    def api_ask_model():
        data = request.json
        video_id = data.get('video_id')
        video_time = data.get('video_time')
        image_path = data.get('image_path')
        if not all([video_id, video_time, image_path]):
            return jsonify({'success': False, 'msg': '参数缺失'})
        try:
            # 1. 大模型分析结果
            result = ask_model(video_id, video_time, image_path)
            
            # 2. 结合 YOLO 模型进行单张图片分析作为参考补充
            if detector.model is None:
                detector.load_model()
            
            yolo_results_str = ""
            if detector.model:
                try:
                    full_image_path = os.path.join(BASE_DIR, image_path.lstrip('/'))
                    if os.path.exists(full_image_path):
                        frame = cv2.imread(full_image_path)
                        if frame is not None:
                            res = detector.model(frame, conf=detector.confidence_threshold)
                            action_counts = {}
                            for r in res:
                                for box in r.boxes:
                                    cls = int(box.cls[0])
                                    action_name = detector.model.names[cls]
                                    action_counts[action_name] = action_counts.get(action_name, 0) + 1
                            
                            if action_counts:
                                parts = []
                                for act, cnt in action_counts.items():
                                    if cnt > 1:
                                        parts.append(f"{act}({cnt}人)")
                                    else:
                                        parts.append(act)
                                yolo_results_str = "、".join(parts)
                            else:
                                yolo_results_str = "未检测到特定行为"
                except Exception as e:
                    print(f"YOLO 单图分析错误: {e}")
            
            if not yolo_results_str:
                yolo_results_str = "模型未就绪或未检测"
                
            # 将YOLO结果加入返回数据中
            if result is None:
                result = {}
            result['yolo_action'] = yolo_results_str

            return jsonify({'success': True, 'data': result})
        except Exception as e:
            return jsonify({'success': False, 'msg': str(e)})
    
    # 添加全局错误处理
    @app.errorhandler(404)
    def not_found_error(error):
        return jsonify({'error': '请求的资源不存在'}), 404
    
    @app.errorhandler(500)
    def internal_error(error):
        return jsonify({'error': '服务器内部错误'}), 500
    
    # 确保默认视频存在
    def ensure_default_video():
        default_video_path = os.path.join(os.getcwd(), Config.DEFAULT_VIDEO)
        if not os.path.exists(default_video_path):
            print(f"警告: 默认视频不存在: {default_video_path}")
        return os.path.exists(default_video_path)
    
    # 确保默认视频存在
    ensure_default_video()
    
    return app

if __name__ == '__main__':
    app = create_app()
    
    # 从环境变量获取配置
    port = int(os.environ.get('FLASK_RUN_PORT', 10001))
    host = os.environ.get('FLASK_RUN_HOST', '0.0.0.0')
    
    print(f"Starting server on {host}:{port}")
    
    app.run(
        host=host,
        port=port,
        debug=False,
        use_reloader=False
    )