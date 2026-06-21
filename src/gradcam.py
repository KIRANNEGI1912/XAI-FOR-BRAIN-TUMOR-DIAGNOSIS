import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from src.model import BrainTumorCNN
from torchvision import transforms
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "brain_model.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = BrainTumorCNN().to(device)
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

features = []
def hook(module, input, output):
    features.append(output)

model.conv3.register_forward_hook(hook)

def grad_cam(img_path):
    img = Image.open(img_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    input_tensor = transform(img).unsqueeze(0).to(device)

    output = model(input_tensor)
    class_idx = output.argmax().item()
    output[0, class_idx].backward()

    grads = model.conv3.weight.grad.mean(dim=[1,2,3]).cpu().numpy()
    fmap = features[0].detach().cpu().numpy()[0]

    cam = np.zeros(fmap.shape[1:])
    for i, w in enumerate(grads):
        cam += w * fmap[i]

    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (224,224))
    cam /= cam.max()

    plt.imshow(cam, cmap="jet")
    plt.axis("off")
    plt.show()
