import os
import numpy as np
from sklearn.model_selection import train_test_split

img_dir = "./data/train_arr/"
mask_dir = "./data/train_mask_arr/"

# 1. Gather paired filenames
img_files = sorted(os.listdir(img_dir))
mask_files = [f[:-4] + "_mask.npy" for f in img_files]

# 2. Label each pair: 0 = blank mask, 1 = contains nerve
has_nerve = [
    int(np.any(np.load(os.path.join(mask_dir, m)) > 0))
    for m in mask_files
]

# 3. Split: 85% train, 15% val
train_img, val_img, train_mask, val_mask = train_test_split(
    img_files, mask_files,
    test_size=0.15,
    random_state=42,
    stratify=has_nerve
)

print(f"Train: {len(train_img)} | Val: {len(val_img)}")


os.makedirs("./data/splits/", exist_ok=True)

np.save("./data/splits/train_img_list.npy", train_img)
np.save("./data/splits/val_img_list.npy", val_img)
np.save("./data/splits/train_mask_list.npy", train_mask)
np.save("./data/splits/val_mask_list.npy", val_mask)


assert all(img[:-4] + "_mask.npy" == m for img, m in zip(train_img, train_mask)), "Train mismatch!"
assert all(img[:-4] + "_mask.npy" == m for img, m in zip(val_img, val_mask)), "Val mismatch!"
print("All image-mask pairs match!")