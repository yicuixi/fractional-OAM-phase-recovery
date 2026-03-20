import os
import shutil
import numpy as np
from collections import defaultdict

def split_dataset(data_root, save_dir, train_ratio=0.7, val_ratio=0.15):
    """
    Dataset splitting function.
    data_root: directory containing all images
    save_dir: directory to save train/val/test splits
    """
    # Create save directories
    os.makedirs(save_dir, exist_ok=True)
    train_dir = os.path.join(save_dir, 'train')
    val_dir = os.path.join(save_dir, 'val')
    test_dir = os.path.join(save_dir, 'test')
    
    for dir_path in [train_dir, val_dir, test_dir]:
        if os.path.exists(dir_path):
            shutil.rmtree(dir_path)
        os.makedirs(dir_path)

    # Collect all images
    images_by_class = defaultdict(list)
    
    # Iterate over all images
    for img_name in os.listdir(data_root):
        if not img_name.endswith('.png'):
            continue
            
        # Extract l-value and turbulence strength from filename
        l_match = img_name.split('_')[0]  # Get the 'l=1.0' part
        
        # Add image to corresponding class
        images_by_class[l_match].append(os.path.join(data_root, img_name))

    # Print overall statistics
    total_images = sum(len(imgs) for imgs in images_by_class.values())
    print(f"\nTotal images found: {total_images}")
    
    # Split and copy for each class
    for l_val, img_list in images_by_class.items():
        n_images = len(img_list)
        if n_images == 0:
            continue
            
        print(f"\nProcessing {l_val}: {n_images} images")
        
        # Shuffle image list randomly
        np.random.shuffle(img_list)
        
        # Calculate split points
        train_idx = int(n_images * train_ratio)
        val_idx = int(n_images * (train_ratio + val_ratio))
        
        # Split dataset
        train_files = img_list[:train_idx]
        val_files = img_list[train_idx:val_idx]
        test_files = img_list[val_idx:]
        
        # Copy files
        for src in train_files:
            dst = os.path.join(train_dir, os.path.basename(src))
            shutil.copy2(src, dst)
            
        for src in val_files:
            dst = os.path.join(val_dir, os.path.basename(src))
            shutil.copy2(src, dst)
            
        for src in test_files:
            dst = os.path.join(test_dir, os.path.basename(src))
            shutil.copy2(src, dst)
        
        print(f"  Split: Train={len(train_files)}, Val={len(val_files)}, Test={len(test_files)}")

    # Print final statistics
    final_train = len(os.listdir(train_dir))
    final_val = len(os.listdir(val_dir))
    final_test = len(os.listdir(test_dir))
    print(f"\nFinal dataset statistics:")
    print(f"Train: {final_train} images")
    print(f"Val: {final_val} images")
    print(f"Test: {final_test} images")
    print(f"Total: {final_train + final_val + final_test} images")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Split mixed dataset into train/val/test")
    parser.add_argument("--data_root", type=str, default="./data/mixed/images",
                        help="Root directory containing all images")
    parser.add_argument("--save_dir", type=str, default="./data/mixed/split",
                        help="Directory to save the split dataset")
    parser.add_argument("--train_ratio", type=float, default=0.7, help="Training set ratio")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="Validation set ratio")
    args = parser.parse_args()
    
    try:
        split_dataset(args.data_root, args.save_dir, train_ratio=args.train_ratio, val_ratio=args.val_ratio)
        print("\nDataset split completed successfully!")
    except Exception as e:
        print(f"\nError occurred: {str(e)}")
