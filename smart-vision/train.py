import os
import argparse
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import ResNet18DualHead
from PIL import Image

def get_transforms(img_size=224):
    train_t = transforms.Compose([
        transforms.Resize((img_size,img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(0.1,0.1,0.1,0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    val_t = transforms.Compose([
        transforms.Resize((img_size,img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    return train_t, val_t

def make_dual_label_dataset(root_dir):
    samples = []
    class_names = []
    for idx, type_name in enumerate(sorted(os.listdir(root_dir))):
        typedir = os.path.join(root_dir, type_name)
        if not os.path.isdir(typedir): continue
        class_names.append(type_name)
        for freshness in ['fresh', 'spoiled']:
            subdir = os.path.join(typedir, freshness)
            if not os.path.isdir(subdir): continue
            for fname in os.listdir(subdir):
                if fname.lower().endswith(('.jpg','.png','.jpeg')):
                    path = os.path.join(subdir, fname)
                    samples.append((path, idx, 0 if freshness=='fresh' else 1))
    return samples, class_names

class DualDataset(torch.utils.data.Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, i):
        path, type_label, fresh_label = self.samples[i]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(type_label), torch.tensor(fresh_label)

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_t, val_t = get_transforms(args.img_size)
    train_samples, class_names = make_dual_label_dataset(os.path.join(args.data_dir,'train'))
    val_samples, _ = make_dual_label_dataset(os.path.join(args.data_dir,'val'))
    train_loader = DataLoader(DualDataset(train_samples, train_t), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(DualDataset(val_samples, val_t), batch_size=args.batch_size)
    model = ResNet18DualHead(num_types=len(class_names), pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    best_val_acc = 0.0
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for imgs, type_lbls, fresh_lbls in tqdm(train_loader, desc=f"Train {epoch}"):
            imgs, type_lbls, fresh_lbls = imgs.to(device), type_lbls.to(device), fresh_lbls.to(device)
            optimizer.zero_grad()
            t_logits, f_logits = model(imgs)
            loss = criterion(t_logits, type_lbls) + criterion(f_logits, fresh_lbls)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
        print(f"Epoch {epoch} loss {running_loss/len(train_loader.dataset):.4f}")
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, type_lbls, fresh_lbls in val_loader:
                imgs = imgs.to(device)
                t_logits, f_logits = model(imgs)
                t_pred = t_logits.argmax(1).cpu()
                f_pred = f_logits.argmax(1).cpu()
                correct += ((t_pred==type_lbls)&(f_pred==fresh_lbls)).sum().item()
                total += imgs.size(0)
        acc = correct/total
        print(f"Val acc {acc:.3f}")
        if acc>best_val_acc:
            best_val_acc = acc
            torch.save(model.state_dict(), args.save_path)
            print("Saved best model.")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--data_dir',default='dataset')
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch_size',type=int,default=32)
    p.add_argument('--img_size',type=int,default=224)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--save_path',default='best_resnet18_dual.pth')
    args=p.parse_args()
    train(args)
