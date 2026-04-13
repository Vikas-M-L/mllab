# mllab - Advanced Pneumonia Detection System 🫁

This repository contains an advanced Machine Learning project for detecting Pneumonia from Chest X-Ray images. The project features a deep learning pipeline built with PyTorch and an interactive web application built with Streamlit.

## Features 🚀
- **Dual-Backbone Architecture:** Combines `EfficientNetV2-S` and `ConvNeXt-Tiny` for robust feature extraction.
- **Attention Mechanism:** Integrates CBAM (Convolutional Block Attention Module) utilizing Channel and Spatial attention.
- **Explainable AI (XAI):** Implements **Grad-CAM++** to generate visual heatmaps, highlighting the specific regions of the lung that the model focused on to make its prediction.
- **Advanced Training Techniques:** Focal Loss, Label Smoothing, CutMix, MixUp, Stochastic Weight Averaging (SWA), and 5-View Test-Time Augmentation (TTA).
- **Interactive UI:** A dark-themed Streamlit dashboard for real-time inference and visualization.

## Project Structure 📂
- `app.py`: The Streamlit web application for real-time inference and Grad-CAM++ visualization.
- `Pneumonia_Detection_Final_(1) (1).ipynb`: The complete Jupyter Notebook containing data downloading, preprocessing, model training, evaluation, and visualizations.
- `best_model.pth`: The trained PyTorch model weights (must be generated/downloaded via the notebook and placed in the root directory).

## Installation & Setup ⚙️

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Vikas-M-L/mllab.git
   cd mllab
   ```

2. **Install the required dependencies:**
   Make sure you have Python 3.8+ installed. Run the following command:
   ```bash
   pip install streamlit timm albumentations opencv-python matplotlib seaborn torch torchvision torchmetrics scikit-learn
   ```

3. **Download Model Weights:**
   Run the setup cells in the provided Jupyter Notebook to train the model, or download your already trained `best_model.pth` and place it in the same folder as `app.py`.

## Running the Web App 🏃‍♂️
To launch the Streamlit interface, run:
```bash
streamlit run app.py
```
This will open the web application in your default browser. Click on "Browse files" to upload a `.jpg` or `.png` Chest X-Ray and view the prediction along with the AI attention map.

## Disclaimer ⚠️
This project is intended for **educational and research purposes only**. It is not a substitute for professional medical advice, diagnosis, or treatment.
