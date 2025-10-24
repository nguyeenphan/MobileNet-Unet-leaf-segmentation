import argparse
import logging
import os

import albumentations as A
import numpy as np
import pandas as pd
import torch
import warnings
from albumentations.pytorch import ToTensorV2
from torch.optim import Adam
from torch.utils.data import DataLoader

from dataset import MaskDataset, get_img_files
from loss import dice_loss
from nets.MobileNetV2_unet import MobileNetV2_unet
from trainer import Trainer

warnings.filterwarnings("ignore")

np.random.seed(1)
torch.backends.cudnn.deterministic = True
torch.manual_seed(1)

BATCH_SIZE = 8
LR = 1e-4
N_EPOCHS = 1000
IMG_SIZE = 224

EXPERIMENT = "ori_model"
OUT_DIR = f"models/{EXPERIMENT}"


# --- Data Loaders ---
def get_data_loaders(
    train_data,
    val_data,
    img_size = 224,
):

    train_imgs, train_masks = train_data
    val_imgs, val_masks = val_data

    train_transform = A.Compose(
        [
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.8),
            A.RandomGamma(p=0.8),
            ToTensorV2(),
        ],
        is_check_shapes=False,
    )

    val_transform = A.Compose(
        [
            A.Resize(img_size, img_size),
            ToTensorV2(),
        ],
        is_check_shapes=False,
    )

    train_loader = DataLoader(
        MaskDataset(train_imgs, train_masks, train_transform),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        MaskDataset(val_imgs, val_masks, val_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    return train_loader, val_loader


# --- Helpers ---
def save_best_model(model, df_hist):
    best_row = df_hist.sort_values("val_loss").head(1)
    best_val = best_row["val_loss"].iloc[0]
    last_val = df_hist["val_loss"].iloc[-1]

    if last_val <= best_val:
        torch.save(model.state_dict(), f"{OUT_DIR}/best_model.pth")
        print(f"Saved new best model (val_loss={best_val:.6f})")


def write_on_board(df_hist):
    return None


def log_hist(df_hist):
    last = df_hist.tail(1)
    best = df_hist.sort_values("val_loss").head(1)
    summary = pd.concat((last, best)).reset_index(drop=True)
    summary["name"] = ["Last", "Best"]
    logger.debug(summary[["name", "epoch", "train_loss", "val_loss"]])
    logger.debug("")


# --- Main Training Function ---
def run_training(img_size):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("Using device:", device)

    model = MobileNetV2_unet().to(device)
    optimizer = Adam(model.parameters(), lr=LR)
    criterion = dice_loss(scale=2)

    # --- Dataset ---
    train_imgs, train_masks = get_img_files("train")
    val_imgs, val_masks = get_img_files("val")

    train_loader, val_loader = get_data_loaders(
        (train_imgs, train_masks),
        (val_imgs, val_masks),
        img_size,
    )

    def on_after_epoch(m, df_hist):
        save_best_model(m, df_hist)
        write_on_board(df_hist)
        log_hist(df_hist)

    trainer = Trainer((train_loader, val_loader), criterion, device, on_after_epoch)
    hist = trainer.train(model, optimizer, num_epochs=N_EPOCHS)

    # Save final history & checkpoints
    hist.to_csv(f"{OUT_DIR}/history.csv", index=False)
    torch.save(model.state_dict(), f"{OUT_DIR}/last_model.pth")
    print("Training complete! Models saved to:", OUT_DIR)


# --- Entry Point ---
if __name__ == "__main__":
    if not os.path.exists(OUT_DIR):
        os.makedirs(OUT_DIR)

    os.makedirs("outputs", exist_ok=True)

    logger = logging.getLogger("logger")
    logger.setLevel(logging.DEBUG)
    if not logger.hasHandlers():
        logger.addHandler(logging.FileHandler(filename=f"outputs/{EXPERIMENT}.log"))

    parser = argparse.ArgumentParser()
    parser.add_argument("--img_size", type=int, default=IMG_SIZE, help="image size")
    args, _ = parser.parse_known_args()
    print(args)

    run_training(**vars(args))
