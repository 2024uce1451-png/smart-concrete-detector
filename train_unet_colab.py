# Run in Google Colab (Runtime -> Change runtime type -> T4 GPU)
# Install: !pip install -q segmentation-models-pytorch albumentations

import os, cv2, torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp

class CrackDataset(Dataset):
    def __init__(self, img_dir, mask_dir, size=512):
        self.files = sorted(os.listdir(img_dir))
        self.img_dir, self.mask_dir, self.size = img_dir, mask_dir, size

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]
        img = cv2.resize(cv2.cvtColor(cv2.imread(os.path.join(self.img_dir, name)), cv2.COLOR_BGR2RGB), (self.size, self.size))
        mask = cv2.resize(cv2.imread(os.path.join(self.mask_dir, name), cv2.IMREAD_GRAYSCALE), (self.size, self.size))
        img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        mask = torch.from_numpy((mask > 127).astype(np.float32)).unsqueeze(0)
        return img, mask

def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=1).to(device)
    loss_fn = smp.losses.DiceLoss(mode="binary")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    train_ds = CrackDataset("dataset/train/images", "dataset/train/masks")
    loader = DataLoader(train_ds, batch_size=8, shuffle=True)

    for epoch in range(25):
        model.train()
        total_loss = 0.0
        for imgs, masks in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            opt.zero_grad()
            loss = loss_fn(model(imgs), masks)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/25 | Dice Loss: {total_loss/len(loader):.4f}")

    torch.save(model.state_dict(), "unet_crack.pth")
    print("Saved unet_crack.pth — download and place it inside smart_crack_detector/models/")

if __name__ == "__main__":
    train()
