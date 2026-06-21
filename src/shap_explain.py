import os
import torch
import shap
import numpy as np
from model import BrainTumorCNN

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "brain_model.pth")

model = BrainTumorCNN()
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

background = torch.rand((10,3,224,224))
test_img = torch.rand((1,3,224,224))

explainer = shap.DeepExplainer(model, background)
shap_values = explainer.shap_values(test_img)

shap.image_plot(shap_values, test_img.numpy())
