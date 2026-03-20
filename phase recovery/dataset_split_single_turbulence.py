import torch
import numpy as np
from torch.utils.data import Dataset
import os
from PIL import Image
import shutil
from datetime import datetime
import time
import random

class TurbulenceDataset(Dataset):
    def __init__(self, distorted_root_dir, clean_dir, samples_per_strength=250):
        """
        Initialize the dataset.
        samples_per_strength: number of samples to draw per strength level
        """
        self.image_pairs = []
        self.samples_per_strength = samples_per_strength
        
        # Iterate over strength levels (l=1.0 to l=1.9)
        for l in range(10):
            strength = f"l=1.{l}"
            strength_dir = os.path.join(distorted_root_dir, strength)
            
            if not os.path.exists(strength_dir):
                print(f"Skipping {strength}: Directory not found")
                continue
                
            # Corresponding clean image
            clean_img_path = os.path.join(clean_dir, f"l=1.{l}.png")
            
            if not os.path.exists(clean_img_path):
                print(f"Warning: Clean image not found for {strength}")
                continue
            
            # Get all images under this strength level
            print(f"Processing {strength}...")
            all_images = [f for f in os.listdir(strength_dir) 
                         if f.endswith(('.png', '.jpg', '.jpeg'))]
            
            # Print warning if insufficient images
            if len(all_images) < samples_per_strength:
                print(f"Warning: Only {len(all_images)} images available for {strength}, " 
                      f"less than requested {samples_per_strength}")
                selected_images = all_images
            else:
                # Randomly select the specified number of images
                selected_images = random.sample(all_images, samples_per_strength)
            
            # Add selected image pairs to the dataset
            for img_name in selected_images:
                self.image_pairs.append({
                    'distorted': os.path.join(strength_dir, img_name),
                    'clean': clean_img_path,
                    'strength': strength
                })
            
            print(f"Selected {len(selected_images)} images for {strength}")
        
        print(f"\nTotal selected dataset size: {len(self.image_pairs)}")
    
    def __len__(self):
        return len(self.image_pairs)
    
    def __getitem__(self, idx):
        return self.image_pairs[idx]

def prepare_data_split(dataset_size, train_ratio=0.7, val_ratio=0.15):
    """Prepare indices for dataset splitting."""
    indices = list(range(dataset_size))
    np.random.shuffle(indices)
    
    train_split = int(dataset_size * train_ratio)
    val_split = int(dataset_size * (train_ratio + val_ratio))
    
    train_indices = indices[:train_split]
    val_indices = indices[train_split:val_split]
    test_indices = indices[val_split:]
    
    return train_indices, val_indices, test_indices

def copy_files_with_progress(dataset, indices, target_dir, set_name):
    """Copy files and display progress."""
    print(f"\nCopying {set_name} files...")
    total = len(indices)
    start_time = time.time()
    
    for i, idx in enumerate(indices, 1):
        src_path = dataset.image_pairs[idx]['distorted']
        dst_path = os.path.join(target_dir, os.path.basename(src_path))
        
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        
        try:
            shutil.copy2(src_path, dst_path)
        except Exception as e:
            print(f"Error copying {src_path}: {str(e)}")
            continue
        
        if i % 50 == 0 or i == total:
            elapsed_time = time.time() - start_time
            progress = (i / total) * 100
            estimated_total = (elapsed_time / i) * total
            remaining_time = estimated_total - elapsed_time
            
            print(f"Progress: {i}/{total} ({progress:.1f}%) "
                  f"| Elapsed: {elapsed_time:.1f}s "
                  f"| Remaining: {remaining_time:.1f}s")

def split_and_copy_dataset(data_root_dir, clean_dir, save_dir, 
                          samples_per_strength=250,
                          train_ratio=0.7, val_ratio=0.15):
    """Main function: load dataset, split and copy files."""
    print(f"Starting dataset split and copy process at {datetime.now()}")
    print(f"Source directory: {data_root_dir}")
    print(f"Save directory: {save_dir}")
    print(f"Samples per strength level: {samples_per_strength}")
    
    # Create dataset
    print("\nLoading dataset...")
    dataset = TurbulenceDataset(data_root_dir, clean_dir, samples_per_strength)
    
    # Split dataset
    print("\nSplitting dataset...")
    train_indices, val_indices, test_indices = prepare_data_split(
        len(dataset), train_ratio, val_ratio
    )
    
    print(f"\nSplit sizes:")
    print(f"Train: {len(train_indices)}")
    print(f"Validation: {len(val_indices)}")
    print(f"Test: {len(test_indices)}")
    
    # Create save directories
    os.makedirs(save_dir, exist_ok=True)
    train_dir = os.path.join(save_dir, 'train')
    val_dir = os.path.join(save_dir, 'val')
    test_dir = os.path.join(save_dir, 'test')
    
    for dir_path in [train_dir, val_dir, test_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    # Copy files
    copy_files_with_progress(dataset, train_indices, train_dir, 'training')
    copy_files_with_progress(dataset, val_indices, val_dir, 'validation')
    copy_files_with_progress(dataset, test_indices, test_dir, 'testing')
    
    # Save index information
    split_info = {
        'train_indices': train_indices,
        'val_indices': val_indices,
        'test_indices': test_indices
    }
    split_path = os.path.join(save_dir, 'split_info.pth')
    torch.save(split_info, split_path)
    
    print(f"\nProcess completed at {datetime.now()}")
    print(f"Split information saved to: {split_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Split turbulence dataset into train/val/test")
    parser.add_argument("--data_root", type=str, default="./data/turbulence",
                        help="Root directory of turbulence images")
    parser.add_argument("--clean_dir", type=str, default="./data/clean",
                        help="Directory of clean images")
    parser.add_argument("--save_dir", type=str, default="./data/split",
                        help="Directory to save the split dataset")
    parser.add_argument("--samples_per_strength", type=int, default=250,
                        help="Number of images to sample per strength level")
    args = parser.parse_args()
    
    try:
        split_and_copy_dataset(
            data_root_dir=args.data_root,
            clean_dir=args.clean_dir,
            save_dir=args.save_dir,
            samples_per_strength=args.samples_per_strength
        )
    except Exception as e:
        print(f"\nError occurred: {str(e)}")
