import streamlit as st
import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn
from pathlib import Path

# 页面配置
st.set_page_config(page_title="AI 垃圾识别系统", page_icon="♻️")
st.title("♻️ 基于 CNN 的智能垃圾分类系统")

# 类别和模型路径（根据你的数据集修改）
CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
MODEL_PATH = Path(__file__).resolve().parent.parent / 'models' / 'best_model.pth'


# 缓存模型，避免每次点击刷新都重新加载
@st.cache_resource
def load_model():
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(CLASS_NAMES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    model.eval()
    return model


model = load_model()

# 图像预处理（必须与训练时保持一致）
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 界面：上传图片
uploaded_file = st.file_uploader("请上传一张垃圾图片...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='上传的图片', width=300)  # 适配新版streamlit

    if st.button("开始识别"):
        with st.spinner('模型推理中...'):
            # 推理
            img_tensor = transform(image).unsqueeze(0)  # 增加 batch 维度
            with torch.no_grad():
                outputs = model(img_tensor)
                probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                predicted_idx = torch.argmax(probabilities).item()
                predicted_class = CLASS_NAMES[predicted_idx]
                confidence = probabilities[predicted_idx].item()

            # 显示结果
            st.success(f"**识别结果：** {predicted_class}")
            st.info(f"**置信度：** {confidence * 100:.2f}%")