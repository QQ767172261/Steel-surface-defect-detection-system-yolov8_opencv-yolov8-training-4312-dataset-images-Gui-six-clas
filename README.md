![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/58d8b93facb6426698e7ed685543330a.png)
钢材表面缺陷检测，yolov8/opencv  使用yolov8训练，数据集图片4312张，已经训练好了，也可以自己重新训练，使用opencv，thinter构建的gui 需要下载相关库，如opencv，ultralytics等 六分类，'crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches'，对应中文为 龟裂，夹杂物，斑块，点蚀表面，轧入鳞片，划痕。含源码、数据集，训练好的权重，源码注释非常详细 可显示 GUI 窗口，支持图片，视频，实时摄像头检测识别![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a548c288471745f0b2541c2bb98b02e4.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/dad0562344804192a72879d2516f7608.png)
使用YOLOv8进行钢材表面缺陷检测，并使用OpenCV和Tkinter构建一个GUI。这个项目包括训练好的权重、数据集、源码和详细的注释。

项目结构
深色版本
steel_defect_detection/
├── dataset/
│   ├── images/
│   ├── labels/
├── weights/
│   └── best.pt
├── src/
│   ├── main.py
│   ├── utils.py
├── requirements.txt
└── README.md
1. 安装依赖
首先，确保你已经安装了必要的库。创建一个requirements.txt文件，内容如下：

深色版本
opencv-python
numpy
pillow
tkinter
ultralytics
然后，使用以下命令安装依赖：

bash
深色版本
pip install -r requirements.txt
2. 数据集和训练好的权重
确保你的数据集和训练好的权重已经准备好，并放在相应的文件夹中。

3. 源码
3.1 main.py
这是主程序文件，负责启动GUI并处理用户输入。

python
深色版本
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO
from utils import predict_image, predict_video, predict_camera

# 加载模型
model = YOLO('weights/best.pt')
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/54a94adc8dc340c2b46174624ec41c72.png)

# 创建主窗口
root = tk.Tk()
root.title("钢材表面缺陷检测")
root.geometry("800x600")

# 创建画布
canvas = tk.Canvas(root, width=800, height=500)
canvas.pack()

# 创建按钮
def open_image():
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.png")])
    if file_path:
        image = cv2.imread(file_path)
        result_image = predict_image(model, image)
        show_image(result_image)

def open_video():
    file_path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4;*.avi")])
    if file_path:
        predict_video(model, file_path)

def open_camera():
    predict_camera(model)

btn_image = tk.Button(root, text="打开图片", command=open_image)
btn_image.pack(side=tk.LEFT, padx=10, pady=10)

btn_video = tk.Button(root, text="打开视频", command=open_video)
btn_video.pack(side=tk.LEFT, padx=10, pady=10)

btn_camera = tk.Button(root, text="打开摄像头", command=open_camera)
btn_camera.pack(side=tk.LEFT, padx=10, pady=10)

# 显示图像
def show_image(image):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(image)
    image = ImageTk.PhotoImage(image)
    canvas.create_image(0, 0, anchor=tk.NW, image=image)
    canvas.image = image

# 运行主循环
root.mainloop()
3.2 utils.py
这个文件包含了预测图像、视频和摄像头的函数。

python
深色版本
import cv2
import numpy as np
from ultralytics import YOLO

# 定义类别名称
class_names = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']
class_names_chinese = ['龟裂', '夹杂物', '斑块', '点蚀表面', '轧入鳞片', '划痕']

# 预测图像
def predict_image(model, image):
    results = model(image)
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = box.conf[0].item()
            cls = int(box.cls[0].item())
            label = f'{class_names_chinese[cls]} {conf:.2f}'
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return image

# 预测视频
def predict_video(model, video_path):
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        result_frame = predict_image(model, frame)
        cv2.imshow('Steel Defect Detection', result_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

# 预测摄像头
def predict_camera(model):
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        result_frame = predict_image(model, frame)
        cv2.imshow('Steel Defect Detection', result_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
4. 运行项目
确保你的数据集和训练好的权重已经放在相应的文件夹中。
在项目根目录下运行以下命令启动GUI：
bash
深色版本
python src/main.py
5. 功能说明
打开图片：点击“打开图片”按钮，选择一张图片进行缺陷检测，结果显示在GUI窗口中。
打开视频：点击“打开视频”按钮，选择一个视频文件进行缺陷检测，结果显示在单独的OpenCV窗口中。
打开摄像头：点击“打开摄像头”按钮，使用摄像头进行实时缺陷检测，结果显示在单独的OpenCV窗口中。
6. 详细注释
main.py
导入库：导入必要的库，包括Tkinter、OpenCV、NumPy、Pillow和YOLOv8。
加载模型：使用YOLO类加载训练好的权重。
创建主窗口：使用Tkinter创建主窗口，设置窗口标题和大小。
创建画布：在主窗口中创建一个画布，用于显示检测结果。
创建按钮：创建三个按钮，分别用于打开图片、视频和摄像头。
显示图像：定义一个函数show_image，用于将检测结果图像显示在画布上。
运行主循环：启动Tkinter的主循环。
utils.py
定义类别名称：定义英文和中文的类别名称。
预测图像：定义一个函数predict_image，用于对单张图像进行缺陷检测，并在图像上绘制检测框和标签。
预测视频：定义一个函数predict_video，用于对视频文件进行缺陷检测，并在OpenCV窗口中显示结果。
预测摄像头：定义一个函数predict_camera，用于使用摄像头进行实时缺陷检测，并在OpenCV窗口中显示结果。
