import torch
import torchvision.transforms as transforms
import cv2
import torch.nn as nn
from torchvision import models

# -----------------------
# Class names (same order as training)
# -----------------------
class_names = ['Dry', 'Normal', 'Oily']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------
# Load model architecture
# -----------------------
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 3)

model.load_state_dict(torch.load("skin_model.pth", map_location=device))
model = model.to(device)
model.eval()

# -----------------------
# Image transform
# -----------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -----------------------
# Start webcam
# -----------------------
cap = cv2.VideoCapture(0)
print("Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = transform(frame).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img)
        _, predicted = torch.max(outputs, 1)
        label = class_names[predicted.item()]

    cv2.putText(frame, f"Skin Type: {label}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2)

    cv2.imshow("REAL Skin Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()