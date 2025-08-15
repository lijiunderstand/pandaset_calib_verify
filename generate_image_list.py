import os
import random

# set image directory and output directory
image_dir = '/home/lijie/data/calibrationVerification/pandaset-kitti-new3/training/image_2'  
output_dir = '/home/lijie/data/calibrationVerification/pandaset-kitti-new3/ImageSets'

# create output directory if it does not exist
os.makedirs(output_dir, exist_ok=True)

# get all image file names (assuming image files end with .jpg)
image_files = [f for f in os.listdir(image_dir) if f.endswith('.jpg')]

## sort image by names
# image_files.sort()

random.shuffle(image_files)

# set split ratios
train_ratio = 0.7
val_ratio = 0.2
test_ratio = 0.1

# calculate sizes for each dataset
total_images = len(image_files)
train_size = int(total_images * train_ratio)
val_size = int(total_images * val_ratio)
test_size = total_images - train_size - val_size

# split dataset
train_files = image_files[:train_size]
val_files = image_files[train_size:train_size + val_size]
test_files = image_files[train_size + val_size:]

# merge train and val
trainval_files = train_files + val_files

# write file lists to text files
def write_to_file(file_list, file_path):
    with open(file_path, 'w') as f:
        for file_name in file_list:
            f.write(f"{file_name.split('.')[0]}\n")
            # file_number = int(file_name.split('.')[0])
            # f.write(f"{file_number}\n")

write_to_file(train_files, os.path.join(output_dir, 'train.txt'))
write_to_file(val_files, os.path.join(output_dir, 'val.txt'))
write_to_file(test_files, os.path.join(output_dir, 'test.txt'))
write_to_file(trainval_files, os.path.join(output_dir, 'trainval.txt'))

print("Generate ImageSets files done. train.txt, val.txt, test.txt, trainval.txt")