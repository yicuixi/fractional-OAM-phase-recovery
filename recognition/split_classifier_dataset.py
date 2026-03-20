import os
import re
import csv
import shutil
import numpy as np
from collections import defaultdict
from tqdm import tqdm
import torch
from torchvision import transforms
from PIL import Image
from torch.nn import functional as F

def parse_filename(filename):
    """Parse filename to extract l-value and strength"""
    # Match filename format with 0.1 resolution
    l_match = re.search(r'l=(\d+\.\d+)', filename)
    
    # Match strength notation
    strength_match = re.search(r'(\d+e-\d+)\.png$', filename)
    
    l_value = None
    if l_match:
        l_value = float(l_match.group(1))
    
    strength = None
    if strength_match:
        strength = strength_match.group(1)
    
    # If strength still cannot be parsed, try common strength formats from filename
    if strength is None:
        common_strengths = ['5e-13', '5e-14', '5e-15']
        for s in common_strengths:
            if s in filename:
                strength = s
                break
    
    return l_value, strength

def load_image(image_path):
    """Load image for quality evaluation"""
    try:
        image = Image.open(image_path)
        if image.mode != 'L':
            image = image.convert('L')
        
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])
        return transform(image)
    except Exception as e:
        print(f"Error loading image {image_path}: {str(e)}")
        return None

def calculate_image_quality(image_path, reference_path=None):
    """Calculate image quality (uses image's own statistics if no reference is provided)"""
    try:
        # Load image
        image = load_image(image_path)
        if image is None:
            return 0, 0
        
        if reference_path and os.path.exists(reference_path):
            # If reference image is available, calculate PSNR and SSIM
            reference = load_image(reference_path)
            if reference is None:
                return 0, 0
            
            # Calculate MSE
            mse = F.mse_loss(image, reference).item()
            # Calculate PSNR
            psnr = 20 * np.log10(1.0 / np.sqrt(mse)) if mse > 0 else 100
            
            # Calculate SSIM
            C1 = (0.01 * 1.0) ** 2
            C2 = (0.03 * 1.0) ** 2
            
            mu1 = F.avg_pool2d(image.unsqueeze(0), 3, 1, padding=1)
            mu2 = F.avg_pool2d(reference.unsqueeze(0), 3, 1, padding=1)
            
            mu1_sq = mu1 ** 2
            mu2_sq = mu2 ** 2
            mu1_mu2 = mu1 * mu2
            
            sigma1_sq = F.avg_pool2d(image.unsqueeze(0) ** 2, 3, 1, padding=1) - mu1_sq
            sigma2_sq = F.avg_pool2d(reference.unsqueeze(0) ** 2, 3, 1, padding=1) - mu2_sq
            sigma12 = F.avg_pool2d(image.unsqueeze(0) * reference.unsqueeze(0), 3, 1, padding=1) - mu1_mu2
            
            ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                      ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
            ssim = ssim_map.mean().item()
            
            return psnr, ssim
        else:
            # If no reference image, use the image's own statistical properties
            # Calculate SNR and sharpness metric
            mean = torch.mean(image).item()
            std = torch.std(image).item()
            snr = mean / std if std > 0 else 0
            
            # Calculate image sharpness (measured by gradient variance)
            grad_x = torch.abs(image[:, 1:] - image[:, :-1])
            grad_y = torch.abs(image[1:, :] - image[:-1, :])
            
            grad_magnitude = torch.sqrt(torch.mean(grad_x**2) + torch.mean(grad_y**2)).item()
            
            # Return SNR and gradient variance as quality metrics
            return snr, grad_magnitude
    except Exception as e:
        print(f"Error calculating image quality for {image_path}: {str(e)}")
        return 0, 0

def find_clean_image(clean_dir, l_value, strength):
    """Find the corresponding clean reference image"""
    if not clean_dir or not os.path.exists(clean_dir):
        return None
    
    # Try direct match
    potential_path = os.path.join(clean_dir, f"l={l_value:.2f}_{strength}.png")
    if os.path.exists(potential_path):
        return potential_path
    
    # Try other possible formats
    variants = [
        f"l={l_value:.2f}-{strength}.png",
        f"{l_value:.2f}_{strength}.png",
        f"{strength}.png"
    ]
    
    for variant in variants:
        potential_path = os.path.join(clean_dir, variant)
        if os.path.exists(potential_path):
            return potential_path
    
    # Try to find any file containing the strength
    for file in os.listdir(clean_dir):
        if file.endswith('.png') and strength in file:
            if l_value is None or str(l_value) in file:
                return os.path.join(clean_dir, file)
    
    return None

def scan_and_process_images(denoised_dir, exclude_dirs=None, clean_dir=None, excluded_keywords=None):
    """Scan denoised directory and organize images, excluding files from specific directories and paths with certain keywords"""
    print(f"Scanning directory: {denoised_dir}")
    
    if excluded_keywords:
        print(f"Will exclude file paths containing these keywords: {', '.join(excluded_keywords)}")
    
    if exclude_dirs:
        print(f"Will exclude files from these directories: {', '.join(exclude_dirs)}")
    
    # Collect files to exclude
    excluded_files = set()
    if exclude_dirs:
        for dir_path in exclude_dirs:
            if os.path.exists(dir_path):
                for file in os.listdir(dir_path):
                    if file.endswith('.png'):
                        excluded_files.add(file)
    
    print(f"Found {len(excluded_files)} files to exclude from exclusion directories")
    
    # Organize images by l-value and strength
    images_by_category = defaultdict(lambda: defaultdict(list))
    total_images = 0
    excluded_count = 0
    
    # Only process files in the specified directory, no recursive subdirectories
    files = [f for f in os.listdir(denoised_dir) if f.endswith('.png')]
    print(f"Found {len(files)} PNG files")
    
    for file in files:
        # Check if in exclusion list
        if file in excluded_files:
            excluded_count += 1
            continue
            
        # Check if contains excluded keywords
        if excluded_keywords and any(kw in file for kw in excluded_keywords):
            excluded_count += 1
            continue
        
        file_path = os.path.join(denoised_dir, file)
        l_value, strength = parse_filename(file)
        
        if l_value is not None and strength is not None:
            images_by_category[l_value][strength].append({
                'path': file_path,
                'filename': file
            })
            total_images += 1
    
    print(f"Successfully organized {total_images} images, excluded {excluded_count} files")
    print(f"Total {len(images_by_category)} l-values and "
          f"{sum(len(strengths) for strengths in images_by_category.values())} strength combinations")
    
    # Print image count for each category and strength
    for l_value in sorted(images_by_category.keys()):
        category_count = sum(len(images) for images in images_by_category[l_value].values())
        print(f"  l={l_value:.2f}: {category_count} images")
        for strength in sorted(images_by_category[l_value].keys()):
            print(f"    Strength {strength}: {len(images_by_category[l_value][strength])} images")
    
    return images_by_category, total_images

def evaluate_image_quality(images_by_category, clean_dir=None, output_file=None):
    """Evaluate quality of each image and sort"""
    print("Evaluating image quality...")
    
    # Prepare quality data storage
    quality_data = []
    
    # Scan images
    total_images = sum(sum(len(imgs) for imgs in strengths.values()) 
                     for strengths in images_by_category.values())
    
    with tqdm(total=total_images, desc="Evaluating quality") as pbar:
        for l_value in sorted(images_by_category.keys()):
            for strength in sorted(images_by_category[l_value].keys()):
                images = images_by_category[l_value][strength]
                
                # Find clean reference image
                reference_path = None
                if clean_dir:
                    reference_path = find_clean_image(clean_dir, l_value, strength)
                
                # Process each image
                for image_info in images:
                    image_path = image_info['path']
                    
                    # Calculate quality
                    psnr, ssim = calculate_image_quality(image_path, reference_path)
                    
                    # Save quality data
                    image_info['psnr'] = psnr
                    image_info['ssim'] = ssim
                    
                    quality_data.append({
                        'filename': image_info['filename'],
                        'l_value': l_value,
                        'strength': strength,
                        'psnr': psnr,
                        'ssim': ssim
                    })
                    
                    pbar.update(1)
    
    # Save quality evaluation results to CSV (if needed)
    if output_file:
        with open(output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['filename', 'l_value', 'strength', 'psnr', 'ssim'])
            writer.writeheader()
            for item in quality_data:
                writer.writerow(item)
        print(f"Quality evaluation results saved to: {output_file}")
    
    # Print statistics
    print("\nQuality evaluation statistics:")
    for l_value in sorted(images_by_category.keys()):
        print(f"\nl-value = {l_value:.2f}")
        for strength in sorted(images_by_category[l_value].keys()):
            images = images_by_category[l_value][strength]
            if not images:
                continue
                
            psnr_values = [img['psnr'] for img in images]
            ssim_values = [img['ssim'] for img in images]
            
            print(f"  Strength {strength}: {len(images)} images")
            if psnr_values:
                print(f"    Average PSNR: {np.mean(psnr_values):.2f} +/- {np.std(psnr_values):.2f}")
                print(f"    Average SSIM: {np.mean(ssim_values):.4f} +/- {np.std(ssim_values):.4f}")
    
    return images_by_category, quality_data

def split_trainval_dataset(images_by_category, output_dir, train_per_class=9, val_per_class=6):
    """Split training and validation sets based on representative distribution"""
    # Create output directories
    train_dir = os.path.join(output_dir, "train")
    val_dir = os.path.join(output_dir, "val")
    
    for directory in [train_dir, val_dir]:
        os.makedirs(directory, exist_ok=True)
        # Clear existing files
        for file in os.listdir(directory):
            file_path = os.path.join(directory, file)
            if os.path.isfile(file_path):
                os.remove(file_path)
    
    # Calculate number of images needed per strength
    common_strengths = ['5e-13', '5e-14', '5e-15']
    strength_count = len(common_strengths)
    
    train_per_strength = train_per_class // strength_count  # Training images per strength
    val_per_strength = val_per_class // strength_count      # Validation images per strength
    
    print(f"\nSplitting dataset...")
    print(f"Training set: {train_per_class} per class ({train_per_strength} per strength) -> {train_dir}")
    print(f"Validation set: {val_per_class} per class ({val_per_strength} per strength) -> {val_dir}")
    
    # Statistics
    train_count = val_count = 0
    train_by_category = defaultdict(int)
    val_by_category = defaultdict(int)
    
    # Record selected images
    selected_images = {
        'train': [],
        'val': []
    }
    
    # Process each l-value category
    for l_value in sorted(images_by_category.keys()):
        print(f"\nProcessing l={l_value:.2f}")
        
        # Training and validation images for all strengths
        all_train_images = []
        all_val_images = []
        
        # Process each strength
        for strength in common_strengths:
            if strength not in images_by_category[l_value] or not images_by_category[l_value][strength]:
                print(f"  Warning: l={l_value}, strength={strength} has no available images")
                continue
            
            images = images_by_category[l_value][strength]
            
            # Check if there are enough images
            total_needed = train_per_strength + val_per_strength
            if len(images) < total_needed:
                print(f"  Warning: l={l_value}, strength={strength} has insufficient images ({len(images)}/{total_needed})")
                # Adjust number of images per group, maintaining ratio
                if len(images) == 0:
                    continue
                    
                available = len(images)
                # Ensure validation set has at least 1 image (if possible)
                remaining = available
                if remaining <= 0:
                    val_imgs = 0
                    train_imgs = 0
                else:
                    val_imgs = min(val_per_strength, max(1, int(remaining * 0.4)))
                    train_imgs = available - val_imgs
            else:
                train_imgs = train_per_strength
                val_imgs = val_per_strength
            
            # Sort images by PSNR
            sorted_images = sorted(images, key=lambda x: x['psnr'])
            
            # Sample from the entire distribution
            if train_imgs > 0:
                train_indices = np.linspace(0, len(sorted_images)-1, train_imgs).astype(int)
                strength_train_images = [sorted_images[i] for i in train_indices]
                all_train_images.extend(strength_train_images)
            else:
                strength_train_images = []
            
            # Avoid indices already used for training
            remaining_indices = [i for i in range(len(sorted_images)) if i not in (train_indices if train_imgs > 0 else [])]
            
            if val_imgs > 0 and remaining_indices:
                if len(remaining_indices) <= val_imgs:
                    strength_val_images = [sorted_images[i] for i in remaining_indices]
                else:
                    val_step = len(remaining_indices) / val_imgs
                    val_indices = [remaining_indices[int(i * val_step)] for i in range(val_imgs)]
                    strength_val_images = [sorted_images[i] for i in val_indices]
                all_val_images.extend(strength_val_images)
            else:
                strength_val_images = []
            
            # Record selected images and print strength-level statistics
            print(f"  Strength {strength}: {len(strength_train_images)} train, {len(strength_val_images)} val")
            
            # Print PSNR and SSIM statistics for each set
            train_psnr = [img['psnr'] for img in strength_train_images]
            train_ssim = [img['ssim'] for img in strength_train_images]
            val_psnr = [img['psnr'] for img in strength_val_images]
            val_ssim = [img['ssim'] for img in strength_val_images]
            
            if train_psnr:
                print(f"    Train PSNR: {np.mean(train_psnr):.2f} +/- {np.std(train_psnr):.2f}, SSIM: {np.mean(train_ssim):.4f} +/- {np.std(train_ssim):.4f}")
            if val_psnr:
                print(f"    Val PSNR: {np.mean(val_psnr):.2f} +/- {np.std(val_psnr):.2f}, SSIM: {np.mean(val_ssim):.4f} +/- {np.std(val_ssim):.4f}")
        
        # Copy files to output directory
        for img in all_train_images:
            filename = os.path.basename(img['path'])
            selected_images['train'].append(f"{l_value:.1f}_{strength}: {filename}")
            dst_path = os.path.join(train_dir, filename)
            shutil.copy2(img['path'], dst_path)
            train_count += 1
            train_by_category[f"{l_value:.2f}"] += 1
        
        for img in all_val_images:
            filename = os.path.basename(img['path'])
            selected_images['val'].append(f"{l_value:.1f}_{strength}: {filename}")
            dst_path = os.path.join(val_dir, filename)
            shutil.copy2(img['path'], dst_path)
            val_count += 1
            val_by_category[f"{l_value:.2f}"] += 1
        
        # Print image count for each category
        print(f"  Category l={l_value:.2f} total: {len(all_train_images)} train, {len(all_val_images)} val")
    
    # Print statistics
    print("\nDataset split statistics:")
    print(f"Training set: {train_count} files")
    print(f"Validation set: {val_count} files")
    
    # Save list of selected images
    for subset, images in selected_images.items():
        if images:
            with open(os.path.join(output_dir, f"{subset}_images.txt"), 'w') as f:
                f.write("\n".join(images))
    
    return train_count, val_count

def main():
    """Main function"""
    print("=" * 80)
    print("Train/Val Split (Excluding Existing Test Set)")
    print("=" * 80)
    
    # Set paths - for 0.1 resolution dataset
    denoised_dir = "data/split_data0.01/result/denoised"  # Denoised image directory
    clean_dir = "data/split_data0.01/clean"  # Clean reference image directory (if available)
    test_dir = "data/split_data0.01/external_test_dataset/external_test"  # Test set directory (to exclude)
    output_dir = "data/split_data0.01/3"  # Output directory
    quality_csv = os.path.join(output_dir, "image_quality.csv")  # Quality evaluation results
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Parameter settings
    train_per_class = 3  # Training images per l-value class (3 per strength)
    val_per_class = 3    # Validation images per l-value class (2 per strength)
    
    # Excluded keywords
    excluded_keywords = ["augmented", "split_dataset", "train", "val", "test", "_aug"]
    
    # Directories to exclude
    exclude_dirs = [test_dir]
    
    print(f"Denoised image directory: {denoised_dir}")
    print(f"Clean reference directory: {clean_dir}")
    print(f"Test set directory: {test_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Training images per class: {train_per_class} ({train_per_class//3} per strength)")
    print(f"Validation images per class: {val_per_class} ({val_per_class//3} per strength)")
    print("=" * 80)
    
    # Scan directory and organize images (automatically exclude files from specified directories)
    images_by_category, total_images = scan_and_process_images(
        denoised_dir, exclude_dirs, clean_dir, excluded_keywords
    )
    
    # Evaluate image quality
    images_by_category, quality_data = evaluate_image_quality(
        images_by_category, clean_dir, quality_csv
    )
    
    # Split training and validation sets
    train_count, val_count = split_trainval_dataset(
        images_by_category, output_dir, 
        train_per_class, val_per_class
    )
    
    print("\nProcessing complete!")
    print(f"Total images processed: {total_images}")
    print(f"Training images split: {train_count}")
    print(f"Validation images split: {val_count}")
    print(f"Quality evaluation results saved at: {quality_csv}")
    print(f"Train/val sets saved at: {output_dir}")

if __name__ == "__main__":
    main()
