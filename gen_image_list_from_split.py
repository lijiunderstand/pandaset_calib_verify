import os
import random

# set image directory and output directory
split_dir = '/home/lijie/data/calibrationVerification/pandaset-kitti-new'  
output_dir = '/home/lijie/data/calibrationVerification/pandaset-kitti-new/ImageSets'

# create output directory if it does not exist
os.makedirs(output_dir, exist_ok=True)

training_dir = os.path.join(split_dir, 'training')
testing_dir = os.path.join(split_dir, 'testing')
val_dir = os.path.join(split_dir, 'val')

train_files = [f for f in os.listdir(os.path.join(training_dir, 'image_2')) if f.endswith('.jpg')]
test_files = [f for f in os.listdir(os.path.join(testing_dir, 'image_2')) if f.endswith('.jpg')]
# val_files = test_files.copy()  # Assuming validation set is same as test set for this example
val_files = [f for f in os.listdir(os.path.join(val_dir, 'image_2')) if f.endswith('.jpg')]


# merge train and val
trainval_files = train_files + val_files

# write file lists to text files
def write_to_file(file_list, file_path):
    with open(file_path, 'w') as f:
        for file_name in file_list:
            f.write(f"{file_name.split('.')[0]}\n")

write_to_file(train_files, os.path.join(output_dir, 'train.txt'))
write_to_file(val_files, os.path.join(output_dir, 'val.txt'))
write_to_file(test_files, os.path.join(output_dir, 'test.txt'))
write_to_file(trainval_files, os.path.join(output_dir, 'trainval.txt'))

print("Generate ImageSets files done. train.txt, val.txt, test.txt, trainval.txt")