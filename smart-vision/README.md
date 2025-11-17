# Smart Vision System

Smart Vision is a computer vision application for fruit/vegetable freshness detection using transfer learning (ResNet18) with a dual-head architecture. It includes:
- Streamlit-based UI
- OCR (pytesseract)
- MongoDB logging
- Optional OpenAI visual reasoning

## Setup
```
pip install -r requirements.txt
python train.py --data_dir dataset --epochs 10
streamlit run streamlit_app.py
```
