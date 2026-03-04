import json
import os

# Base path to data
data_dir = r'F:\文件资料\吴轲\1-资料归档\小论文\OTS-MAN_tezhengkeshihua_GCN_ok\filelists\cifar\cifar\data'

# Classes to process
classes = {
    'BPH2': 0,
    'MS2': 1,
    'ZC2': 2
}

# Build image list
image_names = []
image_labels = []

for class_name, class_id in classes.items():
    class_dir = os.path.join(data_dir, class_name)
    if os.path.exists(class_dir):
        for img_file in sorted(os.listdir(class_dir)):
            if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(class_dir, img_file)
                # Convert to forward slashes for cross-platform compatibility
                img_path = img_path.replace('\\', '/')
                image_names.append(img_path)
                image_labels.append(class_id)

print(f"Total images found: {len(image_names)}")

# Create base.json with first 80 images (assuming 80% for training)
split_idx = int(len(image_names) * 0.8)
base_data = {
    'label_names': list(classes.keys()),
    'image_names': image_names[:split_idx],
    'image_labels': image_labels[:split_idx]
}

# Create val.json with next 10 images
val_split_end = split_idx + int(len(image_names) * 0.1)
val_data = {
    'label_names': list(classes.keys()),
    'image_names': image_names[split_idx:val_split_end],
    'image_labels': image_labels[split_idx:val_split_end]
}

# Create novel.json with remaining images
novel_data = {
    'label_names': list(classes.keys()),
    'image_names': image_names[val_split_end:],
    'image_labels': image_labels[val_split_end:]
}

# Save files
for fname, data in [('filelists/cifar/base.json', base_data), 
                     ('filelists/cifar/val.json', val_data),
                     ('filelists/cifar/novel.json', novel_data)]:
    with open(fname, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)
    print(f'Generated {fname} with {len(data["image_names"])} images')

print('Done!')
