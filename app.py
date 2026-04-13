import streamlit as st
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import matplotlib.pyplot as plt

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Advanced Pneumonia Detection API",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for advanced look
st.markdown("""
<style>
    .main {
        background-color: #0E1117;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #00d4ff;
    }
    .stButton>button {
        color: white;
        background-color: #00d4ff;
        border-radius: 8px;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #0093b2;
        border-color: #0093b2;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
    }
    .normal-text {
        color: #00ff88;
    }
    .pneumonia-text {
        color: #ff4444;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# MODEL ARCHITECTURE (From Notebook)
# ==========================================
class ChannelAttention(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.mx  = nn.AdaptiveMaxPool2d(1)
        self.fc  = nn.Sequential(nn.Linear(ch, ch//r, bias=False), nn.ReLU(),
                                  nn.Linear(ch//r, ch, bias=False))
    def forward(self, x):
        b, c = x.shape[:2]
        return x * torch.sigmoid(self.fc(self.avg(x).view(b,c)) + self.fc(self.mx(x).view(b,c))).view(b,c,1,1)

class SpatialAttention(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k//2, bias=False)
    def forward(self, x):
        return x * torch.sigmoid(self.conv(torch.cat([x.mean(1,keepdim=True), x.max(1,keepdim=True)[0]], 1)))

class CBAM(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        self.ca = ChannelAttention(ch, r)
        self.sa = SpatialAttention()
    def forward(self, x): return self.sa(self.ca(x))

class DualBackboneFusionNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Using the exact configuration from the notebook
        self.bb1 = timm.create_model('tf_efficientnetv2_s.in21k_ft_in1k', pretrained=False, num_classes=0)
        self.bb2 = timm.create_model('convnext_tiny.fb_in22k_ft_in1k', pretrained=False, num_classes=0)
        f1, f2 = self.bb1.num_features, self.bb2.num_features
        self.cbam1 = CBAM(f1)
        self.cbam2 = CBAM(f2)
        self.pool1 = nn.AdaptiveAvgPool2d(1)
        self.pool2 = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(f1+f2, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(512, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        f1 = self.pool1(self.cbam1(self.bb1.forward_features(x))).flatten(1)
        f2 = self.pool2(self.cbam2(self.bb2.forward_features(x))).flatten(1)
        return self.head(torch.cat([f1, f2], 1))

# ==========================================
# GRAD-CAM++ IMPLEMENTATION
# ==========================================
class GradCAMPP:
    def __init__(self, model, target_layer):
        self.model = model
        self.grads = None
        self.acts = None
        target_layer.register_forward_hook(self._save_act)
        target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, m, i, o): self.acts = o.detach()
    def _save_grad(self, m, gi, go): self.grads = go[0].detach()

    def generate(self, x, cls=None):
        self.model.eval()
        out = self.model(x)
        if cls is None: cls = out.argmax(1).item()
        self.model.zero_grad()
        out[0, cls].backward()
        g, a = self.grads[0], self.acts[0]
        g2, g3 = g**2, g**3
        alpha = g2 / (2*g2 + a.sum((1,2), keepdim=True)*g3 + 1e-7)
        w = (alpha * F.relu(g)).sum((1,2))
        cam = F.relu((w.unsqueeze(-1).unsqueeze(-1) * a).sum(0))
        cam = (cam - cam.min()) / (cam.max() + 1e-7)
        return cam.cpu().numpy()

def get_backbone_target_layer(model):
    target = None
    for name, module in model.bb1.named_modules():
        if isinstance(module, nn.Conv2d):
            target = module
    return target


# ==========================================
# UTILS & PIPELINE
# ==========================================
@st.cache_resource
def load_model():
    model = DualBackboneFusionNet()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    weights_path = 'best_model.pth'
    if os.path.exists(weights_path):
        ckpt = torch.load(weights_path, map_location=device)
        # Handle dict from checkpoint (the notebook saves it with 'state' key)
        if 'state' in ckpt:
            model.load_state_dict(ckpt['state'])
        else:
            model.load_state_dict(ckpt)
    model.to(device)
    model.eval()
    return model, device

def get_transforms():
    return A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ToTensorV2(),
    ])

# ==========================================
# UI LAYOUT
# ==========================================

st.title("🫁 Advanced Pneumonia Detection System")
st.markdown("### Powered by Dual-Backbone Fusion, CBAM & Grad-CAM++")

# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2865/2865910.png", width=100)
    st.header("Settings & Info")
    
    threshold = st.slider("Classification Threshold", min_value=0.1, max_value=0.9, value=0.50, step=0.01, help="Threshold for Pneumonia classification.")
    
    st.markdown("---")
    st.markdown("### Model Architecture")
    st.markdown("""
    - **Backbones**: EfficientNetV2-S + ConvNeXt-Tiny
    - **Attention Mechanism**: CBAM (Channel & Spatial)
    - **Explainability**: Grad-CAM++
    """)
    st.markdown("---")
    st.info("⚠️ **Disclaimer:** This tool is for educational & research purposes. It is not an alternative to professional medical diagnosis.")

# Main Interface
col1, col2 = st.columns([1, 1.5])

with col1:
    st.markdown("#### Upload Chest X-Ray")
    uploaded_file = st.file_uploader("Choose a JPG/PNG image", type=['jpg', 'jpeg', 'png'])
    
    if uploaded_file is not None:
        # Read image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        st.image(img_rgb, caption='Uploaded X-Ray', use_column_width=True)

with col2:
    if uploaded_file is None:
        st.info("👈 Please upload an X-Ray image on the left to see the analysis.")
    else:
        st.markdown("#### Analysis Results")
        
        with st.spinner('Running inference & Grad-CAM++ analysis...'):
            try:
                # Load Model
                model, device = load_model()
                
                # Preprocess
                transform = get_transforms()
                img_t = transform(image=img_rgb)['image'].unsqueeze(0).to(device)
                img_t.requires_grad = True
                
                # Predict
                with torch.no_grad():
                    logits = model(img_t)
                    probs = F.softmax(logits, 1)[0]
                    normal_p = probs[0].item() * 100
                    pneumonia_p = probs[1].item() * 100
                    
                is_pneumonia = (probs[1].item() > threshold)
                
                # Grad-CAM++
                target_layer = get_backbone_target_layer(model)
                gcam = GradCAMPP(model, target_layer)
                
                img_t2 = transform(image=img_rgb)['image'].unsqueeze(0).to(device)
                img_t2.requires_grad = True
                
                cam = gcam.generate(img_t2)
                cam = cv2.resize(cam, (224, 224))
                
                img_np = img_t[0].detach().cpu().numpy().transpose(1, 2, 0)
                img_np = (img_np * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]).clip(0, 1)
                
                hm = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
                hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB) / 255.0
                overlay = 0.6 * img_np + 0.4 * hm
                
                # Plotting Results Display
                st.markdown("---")
                
                # Prediction Banner
                if is_pneumonia:
                    st.error(f"🚑 **PNEUMONIA DETECTED** (Confidence: {pneumonia_p:.1f}%)")
                else:
                    st.success(f"✅ **NORMAL** (Confidence: {normal_p:.1f}%)")
                    
                # Metrics
                mcol1, mcol2 = st.columns(2)
                mcol1.metric("Pneumonia Probability", f"{pneumonia_p:.2f}%")
                mcol2.metric("Normal Probability", f"{normal_p:.2f}%")
                
                # Grad-CAM Display
                st.markdown("##### AI Attention Map (Grad-CAM++)")
                
                fig, ax = plt.subplots(figsize=(6, 6))
                ax.imshow(overlay)
                ax.axis('off')
                
                # Remove margins
                fig.tight_layout(pad=0)
                st.pyplot(fig)
                
                st.caption("The heatmap shows where the deep learning model focused its attention to make the prediction.")
                
            except Exception as e:
                st.error(f"An error occurred during inference: {e}")
                st.markdown("Please ensure `best_model.pth` is in the same directory and `timm` is installed.")
