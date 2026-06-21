# predict.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import cv2
from lime import lime_image
import shap
from skimage.segmentation import mark_boundaries

# ----------------------------
# Step 1: Define class labels
# ----------------------------
CLASS_NAMES = ['glioma', 'meningioma', 'no_tumor', 'pituitary']

# ----------------------------
# Step 2: Define your CNN architecture
# ----------------------------
class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()
        # Replace this with your actual CNN architecture
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(128 * 28 * 28, 256)  # Adjust based on your input size
        self.fc2 = nn.Linear(256, len(CLASS_NAMES))
        
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)  # Flatten
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ----------------------------
# Step 3: Load trained model
# ----------------------------
def load_model(model_path):
    model = CNNModel()
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    return model

# ----------------------------
# Step 4: Preprocess input image
# ----------------------------
def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),  # Adjust if your training image size was different
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    return image_tensor, np.array(image.resize((224, 224)))

# ----------------------------
# Step 5: Predict function
# ----------------------------
def predict(model, image_tensor):
    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs, 1)
        class_name = CLASS_NAMES[predicted.item()]
        probabilities = torch.softmax(outputs, dim=1)
        confidence = probabilities[0][predicted.item()].item()
    return class_name, confidence, outputs

# ----------------------------
# Step 6: Grad-CAM implementation
# ----------------------------
def grad_cam(model, image_tensor, class_idx=None):
    model.eval()
    # Forward pass
    features = []
    gradients = []

    def save_features_hook(module, input, output):
        features.append(output)

    def save_grads_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    # Register hooks on last conv layer (conv3 here)
    model.conv3.register_forward_hook(save_features_hook)
    model.conv3.register_backward_hook(save_grads_hook)

    output = model(image_tensor)
    if class_idx is None:
        class_idx = torch.argmax(output, dim=1).item()
    # Backward pass
    model.zero_grad()
    loss = output[0, class_idx]
    loss.backward()

    # Grad-CAM computation
    grads = gradients[0][0].cpu().data.numpy()
    fmap = features[0][0].cpu().data.numpy()
    weights = np.mean(grads, axis=(1, 2))
    cam = np.zeros(fmap.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * fmap[i]
    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (224, 224))
    cam -= np.min(cam)
    cam /= np.max(cam) + 1e-8
    return cam

# ----------------------------
# Step 7: LIME explanation
# ----------------------------
def lime_explain(model, img_array):
    def batch_predict(images):
        model.eval()
        batch = torch.stack([transforms.ToTensor()(Image.fromarray(im)).float() for im in images], dim=0)
        batch = batch.clone()
        batch = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])(batch)
        with torch.no_grad():
            logits = model(batch)
            return torch.softmax(logits, dim=1).cpu().numpy()
    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(img_array, batch_predict, top_labels=1, hide_color=0, num_samples=1000)
    temp, mask = explanation.get_image_and_mask(explanation.top_labels[0], positive_only=True, num_features=5, hide_rest=False)
    return mark_boundaries(temp / 255.0, mask)


# ----------------------------
# Step 8: Main interactive function
# ----------------------------
if __name__ == "__main__":
    print("===== Brain Tumor Classification with Explainable AI =====")
    model_path = input("Enter path to trained CNN model (.pth): ").strip()
    image_path = input("Enter path to brain MRI image: ").strip()

    # Load model
    model = load_model(model_path)

    # Preprocess image
    image_tensor, img_array = preprocess_image(image_path)

    # Predict
    tumor_type, confidence, outputs = predict(model, image_tensor)

    print("\n===== Prediction Result =====")
    print(f"Predicted Tumor Type: {tumor_type}")
    print(f"Confidence: {confidence*100:.2f}%")

    # Grad-CAM
    cam = grad_cam(model, image_tensor)
    plt.figure(figsize=(6,6))
    plt.imshow(img_array)
    plt.imshow(cam, cmap='jet', alpha=0.5)  # Overlay heatmap
    plt.title(f'Grad-CAM for {tumor_type}')
    plt.axis('off')
    plt.show()

    # LIME
    lime_img = lime_explain(model, img_array)
    plt.figure(figsize=(6,6))
    plt.imshow(lime_img)
    plt.title(f'LIME explanation for {tumor_type}')
    plt.axis('off')
    plt.show()

    