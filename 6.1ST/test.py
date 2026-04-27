#本文件用于测试volenginesdkarkruntime是否导入成功
#若缺失核心包，可到https://github.com/volcengine/volcengine-python-sdk重新获取最新版本火山引擎sdk所有核心包

import sys
import os

sdk_path = os.path.join(os.path.dirname(__file__), "volcengine-python-sdk-master")
#添加当前项目目录到python路径
sys.path.append(sdk_path)

try:
    from volcenginesdkarkruntime import Ark
    print("✅ 导入成功！")
    print("Ark 类:", Ark)
except ImportError as e:
    print(f"❌ 导入失败: {e}")