import cv2
import numpy as np
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont

class DetectionVisualizer:
    def __init__(self, class_names=None):
        self.class_names =['人', '自行车', '汽车', '摩托车', '飞机', '公共汽车', '火车', '卡车', '船', '交通信号灯',
                           '消防栓', '停车标志', '停车收费表', '长凳', '鸟', '猫', '狗', '马', '羊', '牛', '大象',
                           '熊', '斑马', '长颈鹿', '背包', '雨伞', '手提包', '领带', '手提箱', '飞盘', '滑雪板',
                           '滑雪板', '运动球', '风筝', '棒球棒', '棒球手套', '滑板', '冲浪板', '网球拍', '瓶子',
                           '酒杯', '杯子', '叉子', '刀子', '勺子', '碗', '香蕉', '苹果', '三明治', '橙子', '西兰花',
                           '胡萝卜', '热狗', '披萨', '甜甜圈', '蛋糕', '椅子', '沙发', '盆栽植物', '床', '餐桌', '马桶',
                           '电视', '笔记本电脑', '鼠标', '遥控器', '键盘', '手机', '微波炉', '烤箱', '烤面包机', '水槽',
                           '冰箱', '书', '时钟', '花瓶', '剪刀', '泰迪熊', '吹风机', '牙刷']
        self.colors = np.random.uniform(0, 255, size=(len(class_names) if class_names else 80, 3))

    def put_chinese_text(self,img, text, position, font_size=30, color=(0, 255, 0)):
        """
        在图像上添加中文文本

        参数:
            img: OpenCV图像 (BGR格式)
            text: 中文文本
            position: 文本位置 (x, y)
            font_size: 字体大小
            color: 颜色 (B, G, R格式)

        返回:
            添加了文本的图像
        """
        # 将BGR转换为RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # 转换为PIL图像
        pil_img = Image.fromarray(img_rgb)
        draw = ImageDraw.Draw(pil_img)

        # 尝试不同系统的字体路径
        font_paths = [
            "simhei.ttf",  # 当前目录
            "C:/Windows/Fonts/simhei.ttf",  # Windows
            "C:/Windows/Fonts/msyh.ttc",  # Windows 微软雅黑
            "/System/Library/Fonts/PingFang.ttc",  # macOS
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",  # Linux
        ]

        font = None
        for font_path in font_paths:
            try:
                font = ImageFont.truetype(font_path, font_size)
                break
            except Exception:
                continue

        if font is None:
            # 如果找不到字体，使用默认字体（可能无法显示中文）
            font = ImageFont.load_default()
            print("警告: 未找到中文字体，可能无法正确显示中文")

        # 绘制文本
        draw.text(position, text, font=font, fill=color)

        # 转换回OpenCV格式 (BGR)
        img_with_text = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return img_with_text

    def draw_detections(self, image, detections):
        """在图像上绘制检测结果"""
        img = image.copy()
        for det in detections:
            bbox = det[:4].astype(int)
            conf = det[4]
            cls_id = int(det[5])
            
            color = self.colors[cls_id]
            label = f"{self.class_names[cls_id] if self.class_names else cls_id} {conf:.2f}"
            
            cv2.rectangle(img, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            #cv2.putText(img, label, (bbox[0], bbox[1] - 10),
                       #cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            img=self.put_chinese_text(img, label, (bbox[0], bbox[1] - 28),)
            
        return img
    
    def save_detection_image(self, image, detections, output_path):
        """保存带有检测结果的图像"""
        img_with_det = self.draw_detections(image, detections)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{output_path}/detection_{timestamp}.jpg"
        cv2.imwrite(filename, img_with_det)
        return filename 