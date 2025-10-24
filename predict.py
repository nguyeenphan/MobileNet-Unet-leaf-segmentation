import os
import imageio
import numpy as np
from tqdm import tqdm
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from glob import glob

from nets.MobileNetV2_unet import MobileNetV2_unet

WEIGHT_PATH = "./models/ori_model/last_model.pth"
TEST_DIR = "./data/ori/test_images"
SAVE_PATH = "./outputs/predict_masks_new"

# --- transforms ---
trans = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

inv_normalize = transforms.Normalize(
    mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
    std=[1/0.229, 1/0.224, 1/0.225]
)

def reverse_transform(inp: torch.Tensor) -> np.ndarray:
    """Undo normalization to get back uint8 RGB."""
    inp = inv_normalize(inp)
    inp = inp.cpu().numpy().transpose((1, 2, 0))
    inp = np.clip(inp, 0, 1)
    inp = (inp * 255).astype(np.uint8)
    return inp

class ParseTestset(Dataset):
    def __init__(self, img_paths, transform=None):
        self.img_paths = img_paths
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        image_path = self.img_paths[idx]
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (224, 224))
        _, filename = os.path.split(image_path)
        if self.transform:
            image = self.transform(image)
        return image, filename

if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"running on: {device}")

    model = MobileNetV2_unet().to(device)
    model.load_state_dict(torch.load(WEIGHT_PATH, map_location=device))
    model.eval()

    test_img_paths = sorted(glob(os.path.join(TEST_DIR, "*.png")))
    print(f"found {len(test_img_paths)} images")

    test_set = ParseTestset(test_img_paths, transform=trans)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0)

    os.makedirs(SAVE_PATH, exist_ok=True)

    # NEW: no_grad to avoid autograd overhead
    with torch.no_grad():
        for img_batch, img_names in tqdm(test_loader):
            img_batch = img_batch.to(device)  # [B,3,H,W]
            logits = model(img_batch)         # [B,1,H',W'] expected

            # Ensure seg map matches input size
            logits = F.interpolate(
                logits,
                size=(img_batch.shape[2], img_batch.shape[3]),
                mode="bilinear",
                align_corners=False,
            )

            # If your model outputs 2 classes, uncomment the softmax+argmax path:
            # probs = torch.softmax(logits, dim=1)[:,1:2]  # foreground channel
            # Otherwise, with 1-channel sigmoid:
            probs = torch.sigmoid(logits)  # [B,1,H,W]

            for img_t, prob_t, filename in zip(img_batch, probs, img_names):
                # Reverse the image normalization to uint8 RGB
                img_np = reverse_transform(img_t)  # HxWx3 uint8

                # CHANGED: threshold at 0.5, squeeze to HxW
                mask = (prob_t.squeeze(0).cpu().numpy() >= 0.5).astype(np.uint8)  # 0/1, HxW

                # CHANGED: make a 0/255 uint8 mask for OpenCV
                mask_255 = (mask * 255).astype(np.uint8)  # HxW

                # Keep RGB where mask==1
                # Option A (safe, explicit broadcasting):
                result = img_np.copy()
                result[mask == 0] = 0  # background to black; foreground keeps original RGB

                # Option B (OpenCV bitwise_and works too):
                # result = cv2.bitwise_and(img_np, img_np, mask=mask_255)

                savename = os.path.join(SAVE_PATH, filename)
                imageio.imwrite(savename, result)
