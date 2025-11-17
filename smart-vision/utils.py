import base64, io, torch
from PIL import Image
from torchvision import transforms

def image_to_base64(img):
    buf = io.BytesIO()
    img.save(buf, format='JPEG')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()

def preprocess_pil(img, device='cpu', size=224):
    t = transforms.Compose([
        transforms.Resize((size,size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    return t(img).unsqueeze(0).to(device)

def decode_predictions(type_logits, fresh_logits, class_names):
    t_pred = torch.softmax(type_logits, dim=1)
    f_pred = torch.softmax(fresh_logits, dim=1)
    type_idx = t_pred.argmax(1).item()
    fresh_idx = f_pred.argmax(1).item()
    return {
        "type": class_names[type_idx],
        "freshness": "fresh" if fresh_idx==0 else "spoiled",
        "type_conf": t_pred[0,type_idx].item(),
        "fresh_conf": f_pred[0,fresh_idx].item()
    }
