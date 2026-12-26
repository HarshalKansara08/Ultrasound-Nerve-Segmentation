import os
import numpy as np
import cv2 

#training data directory
train_data_dir = "./data/train/"
#testing data directory
test_data_dir = "./data/test/"

train_file = []
train_mask_file = []
test_file = []

train_img = []
train_mask = []
test_img = []

#training img
for f in os.listdir(train_data_dir):
        if "mask" not in f:
            train_file.append(train_data_dir + f)
        

#training mask
for f in train_file:
        train_mask_file.append(f[:-4] + "_mask.tif")

# testing files
for f in os.listdir(test_data_dir):
        test_file.append(test_data_dir + f)

# check if mask doesn't exist for some files in training data
for f in os.listdir(train_data_dir):
       if(("mask" in f)):
              if((train_data_dir+f) not in train_mask_file):
                print("\nMask for " + f + " does not exist!")

print("Loading Training images...\n")
for i in train_file:
    print(f"\rloading {i:<50}", end="", flush=True)
    train_img.append(cv2.imread(i, cv2.IMREAD_GRAYSCALE))

print("\n\nLoading Training masks...\n")
for i in train_mask_file:
    print(f"\rloading {i:<50}", end="", flush=True)
    train_mask.append(cv2.imread(i, cv2.IMREAD_GRAYSCALE))

print("\n\nLoading testing images...\n")
for i in test_file:
    print(f"\rloading {i:<50}", end="", flush=True)
    test_img.append(cv2.imread(i, cv2.IMREAD_GRAYSCALE))
      

print("\n\nTrain images loaded: ", len(train_img), " | None count:", sum(x is None for x in train_img))
print("Train masks loaded: ", len(train_mask), " | None count:", sum(x is None for x in train_mask))
print("Test images loaded: ", len(test_img), " | None count:", sum(x is None for x in test_img))

print("\nSaving training images as arrays....")

name=0
for im in train_img:
    filename = train_file[name]
    name+=1
    filename = filename[13::]
    filename = filename[:-4:]
    np.save(("./data/train_arr/" + filename + ".npy"), im)

name=0
for im in train_mask:
    filename = train_mask_file[name]
    name+=1
    filename = filename[13::]
    filename = filename[:-4:]
    np.save(("./data/train_mask_arr/" + filename + ".npy"), im)

name=0
for im in test_img:
    filename = test_file[name]
    name+=1
    filename = filename[12::]
    filename = filename[:-4:]
    np.save(("./data/test_arr/" + filename + ".npy"), im)

print("\n!!Arrays Saved!!")