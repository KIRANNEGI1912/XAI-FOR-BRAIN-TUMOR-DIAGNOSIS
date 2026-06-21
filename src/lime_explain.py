import os
import torch
import numpy as np
from lime import lime_image
from skimage.segmentation import mark_boundaries
from model import BrainTumorCNN
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "brain_model.pth")

model = BrainTumorCNN()
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

def predict(images):
    images = torch.tensor(images).permute(0,3,1,2).float()
    with torch.no_grad():
        outputs = model(images)
    return outputs.numpy()

img_path = os.path.join(BASE_DIR, "dataset", "test", "glioma", os.listdir(os.path.join(BASE_DIR, "dataset", "test", "glioma"))[0])
img = Image.open(img_path).resize((224,224))
img_np = np.array(img)

explainer = lime_image.LimeImageExplainer()
explanation = explainer.explain_instance(img_np, predict, top_labels=1, num_samples=1000)

temp, mask = explanation.get_image_and_mask(explanation.top_labels[0], positive_only=True)
plt.imshow(mark_boundaries(temp/255.0, mask))
plt.axis("off")
plt.show()
