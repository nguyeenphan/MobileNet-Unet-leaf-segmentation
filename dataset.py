import re
from glob import glob
import cv2
import numpy as np
from torch.utils.data import Dataset
import torch

from config import IMG_DIR

def get_img_files(split="train"):
    """
    Get paired lists of image and mask files for a given split.

    Args:
        split (str): Dataset split, e.g., "train", "val", or "test".

    Returns:
        (np.ndarray, np.ndarray): Arrays of image files and corresponding mask files.
    """
    img_dir = f"{IMG_DIR}/{split}_images"
    img_files = sorted(glob(f"{img_dir}/*.png"))
    mask_files = [re.sub(f"{split}_images", f"{split}_masks", f) for f in img_files]
    return np.array(img_files), np.array(mask_files)

class MaskDataset(Dataset):
    """
    PyTorch dataset for image-mask segmentation pairs.
    """
    def __init__(self, img_files, mask_files, transform=None, mask_transform=None, mask_axis=0):
        self.img_files = img_files
        self.mask_files = mask_files
        self.transform = transform
        self.mask_transform = mask_transform
        self.mask_axis = mask_axis

    def __getitem__(self, idx):
        # Read and convert image to RGB
        img = cv2.imread(self.img_files[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Read and extract mask channel
        mask = cv2.imread(self.mask_files[idx])
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
        mask = mask[:, :, self.mask_axis]

        # Apply joint transformations
        if self.transform is not None:
            augmented = self.transform(image=img, mask=mask)
            img = augmented["image"]
            mask = augmented["mask"]
        else:
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
            mask = torch.from_numpy(mask).float()

        # Optional additional mask transformation
        if self.mask_transform is not None:
            mask_np = mask
            if isinstance(mask_np, torch.Tensor):
                mask_np = mask_np.squeeze().cpu().numpy()
            augmented_mask = self.mask_transform(image=mask_np)
            mask = augmented_mask["image"]

        # Ensure tensors and normalization
        if isinstance(img, np.ndarray):
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).float()

        if isinstance(img, torch.Tensor):
            if img.dtype != torch.float32:
                img = img.float()
            if img.max().item() > 1.0:
                img = img / 255.0

        if isinstance(mask, torch.Tensor):
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            mask = mask.float()
            max_mask_val = mask.max().item()
            thr = 0.5 if max_mask_val <= 1.0 else 127.5
            mask = (mask > thr).float()

        return img, mask

    def __len__(self):
        return len(self.img_files)

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    mask = cv2.imread(f"{IMG_DIR}/train_masks/00000.png")
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
    mask = mask[:, :, 0]
    print(mask.shape)
    plt.imshow(mask)
    plt.show()
