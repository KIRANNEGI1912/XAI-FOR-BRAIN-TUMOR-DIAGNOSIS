import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from src.model import BrainTumorCNN

def test_model_forward():
    model = BrainTumorCNN()
    x = torch.randn(1,3,224,224)
    y = model(x)
    assert y.shape == (1,4)
    print(" Model forward pass test passed")