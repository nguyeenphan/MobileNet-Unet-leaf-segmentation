import os
import cv2
import torch
import numpy as np
from glob import glob
from tqdm import tqdm
from torchvision.transforms import Compose, Resize, ToTensor
from nets.MobileNetV2_unet import MobileNetV2_unet
from PIL import Image
from config import IMG_DIR

# --- Config ---
IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps")
MODEL_PATH = "models/ori_model/best_model.pth"   # chỉnh lại nếu cần
OUT_DIR = "outputs/predict_ori_augmented_500"              # folder output

# --- Dataset ---
test_images_dir = os.path.join(IMG_DIR, "test_images")
test_files = sorted(glob(f"{test_images_dir}/*.png"))

# --- Transform ---
transform = Compose([
    Resize((IMG_SIZE, IMG_SIZE)),
    ToTensor(),
])

# --- Helper: ensure output dir ---
os.makedirs(OUT_DIR, exist_ok=True)

# --- Load Model ---
print(f"🟢 Loading model from {MODEL_PATH}")
model = MobileNetV2_unet()
state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

# --- Evaluate ---
print(f"🚀 Running inference on {len(test_files)} test images...")
for img_path in tqdm(test_files):
    # Read & preprocess image
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)


    # Forward pass
    with torch.no_grad():
        pred = model(img_tensor)
        pred_mask = pred.squeeze().cpu().numpy()
        pred_mask = (pred_mask > 0.5).astype(np.uint8) * 255  # thresholding
        pred_mask = cv2.resize(pred_mask, (224, 224), interpolation=cv2.INTER_NEAREST)

    # Resize back to original size
    pred_mask = cv2.resize(pred_mask, (img.shape[1], img.shape[0]))

    # Save predicted mask
    base_name = os.path.basename(img_path)
    out_path = os.path.join(OUT_DIR, base_name)
    cv2.imwrite(out_path, pred_mask)

print(f"Done! Predicted masks saved in: {OUT_DIR}")
