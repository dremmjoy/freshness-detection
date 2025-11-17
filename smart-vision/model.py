import torch
import torch.nn as nn
import torchvision.models as models

class ResNet18DualHead(nn.Module):
    def __init__(self, num_types=9, freeze_backbone=False, pretrained=True):
        super().__init__()
        backbone = models.resnet18(pretrained=pretrained)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.type_head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_types)
        )
        self.freshness_head = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        feat = self.backbone(x)
        type_logits = self.type_head(feat)
        fresh_logits = self.freshness_head(feat)
        return type_logits, fresh_logits

def load_model(path=None, device='cpu', num_types=9):
    m = ResNet18DualHead(num_types=num_types, pretrained=False)
    if path:
        state = torch.load(path, map_location=device)
        m.load_state_dict(state)
    m.to(device)
    m.eval()
    return m
