import streamlit as st, torch, os, time, cv2, numpy as np
from PIL import Image
from model import load_model
from utils import preprocess_pil, decode_predictions, image_to_base64
from mongodb_helper import MongoHelper
from dotenv import load_dotenv
import pytesseract, openai, json

load_dotenv()
OPENAI_API_KEY=os.getenv('OPENAI_API_KEY')
MONGO_URI=os.getenv('MONGO_URI')
OPENAI_MODEL=os.getenv('OPENAI_MODEL','gpt-4o-mini')
if OPENAI_API_KEY: openai.api_key=OPENAI_API_KEY

st.set_page_config(page_title='Smart Vision', layout='wide')
st.title('Smart Vision - Freshness Detection')

@st.cache_resource
def get_model():
    return load_model('best_resnet18_dual.pth', device='cpu', num_types=9)

model=get_model()
class_names=['apple','banana','bitter_gourd','capsicum','cucumber','okra','orange','potato','tomato']
mongo=None
try: mongo=MongoHelper(uri=MONGO_URI)
except: pass

img_file=st.file_uploader('Upload image',type=['jpg','png','jpeg'])
if img_file:
    img=Image.open(img_file).convert('RGB')
    st.image(img,use_column_width=True)
    x=preprocess_pil(img)
    with torch.no_grad(): t,f=model(x)
    preds=decode_predictions(t,f,class_names)
    st.write(preds)
    result={'timestamp':time.time(),'pred':preds,'image_b64':image_to_base64(img)}
    if mongo: mongo.insert_result(doc=result)
    gray=cv2.cvtColor(np.array(img),cv2.COLOR_RGB2GRAY)
    _,th=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    cont,_=cv2.findContours(255-th,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    count=sum(1 for c in cont if cv2.contourArea(c)>500)
    st.write('Approx item count:',count)
