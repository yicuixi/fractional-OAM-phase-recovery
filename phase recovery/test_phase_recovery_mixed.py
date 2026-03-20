import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
import os
from pathlib import Path
import random
from torch.nn import functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm
import torchvision.utils as vutils
import unet_ra
from collections import defaultdict

def load_state_dict_with_module_prefix(model, state_dict):
    """Handle model state dicts with 'module.' prefix."""
    if list(state_dict.keys())[0].startswith('module.'):
        new_state_dict = {}
        for key, value in state_dict.items():
            name = key[7:]  # Remove 'module.' prefix
            new_state_dict[name] = value
        return new_state_dict
    return state_dict

def calculate_psnr(img1, img2):
    """Calculate PSNR."""
    mse = torch.mean((img1 - img2) ** 2)
    if mse < 1.0e-10:
        return float('inf')
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

def calculate_ssim(img1, img2, max_val=1.0):
    """Calculate SSIM."""
    # If input is normalized to [-1,1], convert to [0,1] first
    img1 = img1 * 0.5 + 0.5
    img2 = img2 * 0.5 + 0.5
    
    C1 = (0.01 * max_val) ** 2
    C2 = (0.03 * max_val) ** 2
    
    mu1 = F.avg_pool2d(img1, 3, 1, padding=1)
    mu2 = F.avg_pool2d(img2, 3, 1, padding=1)
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.avg_pool2d(img1 ** 2, 3, 1, padding=1) - mu1_sq
    sigma2_sq = F.avg_pool2d(img2 ** 2, 3, 1, padding=1) - mu2_sq
    sigma12 = F.avg_pool2d(img1 * img2, 3, 1, padding=1) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

def load_image(image_path):
    """Load and preprocess an image."""
    image = Image.open(image_path)
    if image.mode != 'L':
        image = image.convert('L')
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    return transform(image).unsqueeze(0)

def plot_results(original, denoised, clean, save_path):
    """Plot comparison results."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    def denormalize(tensor):
        tensor = tensor.squeeze().cpu().numpy()
        tensor = tensor * 0.5 + 0.5
        return np.clip(tensor, 0, 1)
    
    # Plot original turbulent image
    axes[0].imshow(denormalize(original), cmap='gray')
    axes[0].set_title('Original')
    axes[0].axis('off')
    
    # Plot denoised result
    axes[1].imshow(denormalize(denoised), cmap='gray')
    axes[1].set_title('Denoised')
    axes[1].axis('off')
    
    # Plot clean image
    axes[2].imshow(denormalize(clean), cmap='gray')
    axes[2].set_title('Clean')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def save_image(tensor, save_path):
    """Save a tensor as an image."""
    tensor = tensor.squeeze().cpu()
    tensor = tensor * 0.5 + 0.5
    tensor = torch.clamp(tensor, 0, 1)
    vutils.save_image(tensor, save_path)

def test_sample_images(model_path, test_dir, clean_dir, output_dir, samples_per_strength=2):
    """Test a few sample images per strength level."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print("Loading model...")
    model = unet_ra.ResAttUNet(in_channels=1, out_channels=1)
    checkpoint = torch.load(model_path)
    
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
        
    state_dict = load_state_dict_with_module_prefix(model, state_dict)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    # Create results file
    results_file = os.path.join(output_dir, 'test_results.txt')
    with open(results_file, 'w') as f:
        f.write("Test Results Summary\n")
        f.write("=" * 50 + "\n\n")
    
    # Group images by l-value and turbulence strength
    images_by_group = {}
    for img_name in os.listdir(test_dir):
        if not img_name.endswith('.png'):
            continue
        
        # Parse l-value and turbulence strength from filename
        parts = img_name.split('_')
        l_value = parts[0]  # 'l=1.0'
        turb_strength = parts[-1].split('.')[0]  # '5e-13'
        
        key = (l_value, turb_strength)
        if key not in images_by_group:
            images_by_group[key] = []
        images_by_group[key].append(img_name)
    
    overall_results = {'psnr': [], 'ssim': []}
    
    # Process each group of samples
    for (l_value, turb_strength), images in images_by_group.items():
        print(f"\nProcessing {l_value}, {turb_strength}")
        # Randomly select samples
        selected_images = random.sample(images, min(samples_per_strength, len(images)))
        group_results = []
        
        # Get corresponding clean image
        clean_path = os.path.join(clean_dir, f"{l_value}_{turb_strength}.png")
        if not os.path.exists(clean_path):
            print(f"Clean image not found: {clean_path}")
            continue
            
        clean_img = load_image(clean_path).to(device)
        
        for img_name in selected_images:
            try:
                # Load image
                img_path = os.path.join(test_dir, img_name)
                noisy_img = load_image(img_path).to(device)
                
                # Denoise
                with torch.no_grad():
                    denoised = model(noisy_img)
                
                # Calculate metrics
                psnr = calculate_psnr(denoised, clean_img).cpu().item()
                ssim = calculate_ssim(denoised, clean_img)
                
                # Save comparison plot
                save_path = os.path.join(output_dir, f"comparison_{l_value}_{turb_strength}_{img_name}")
                plot_results(noisy_img, denoised, clean_img, save_path)
                
                # Record results
                result = {
                    'image': img_name,
                    'psnr': psnr,
                    'ssim': ssim
                }
                group_results.append(result)
                overall_results['psnr'].append(psnr)
                overall_results['ssim'].append(ssim)
                
                print(f"PSNR: {psnr:.2f} dB, SSIM: {ssim:.4f}")
                
            except Exception as e:
                print(f"Error processing {img_name}: {str(e)}")
        
        # Record results for this group
        with open(results_file, 'a') as f:
            f.write(f"\n{l_value}, {turb_strength} Results\n")
            f.write("-" * 30 + "\n")
            for result in group_results:
                f.write(f"Image: {result['image']}\n")
                f.write(f"PSNR: {result['psnr']:.2f} dB\n")
                f.write(f"SSIM: {result['ssim']:.4f}\n")
                f.write("-" * 20 + "\n")
    
    # Record overall average results
    if overall_results['psnr']:
        avg_psnr = np.mean(overall_results['psnr'])
        std_psnr = np.std(overall_results['psnr'])
        avg_ssim = np.mean(overall_results['ssim'])
        std_ssim = np.std(overall_results['ssim'])
        
        with open(results_file, 'a') as f:
            f.write("\nOverall Results\n")
            f.write("=" * 50 + "\n")
            f.write(f"Average PSNR: {avg_psnr:.2f} ± {std_psnr:.2f} dB\n")
            f.write(f"Average SSIM: {avg_ssim:.4f} ± {std_ssim:.4f}\n")
    
        print("\nTest completed!")
        print(f"Average PSNR: {avg_psnr:.2f} ± {std_psnr:.2f} dB")
        print(f"Average SSIM: {avg_ssim:.4f} ± {std_ssim:.4f}")
    
    print(f"Results saved to {output_dir}")

def process_full_dataset(model_path, test_dir, clean_dir, output_dir):
    """Process the full dataset."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory and results file
    os.makedirs(output_dir, exist_ok=True)
    results_file = os.path.join(output_dir, 'test_results.txt')
    print(f"\nCreating results file: {results_file}")
    with open(results_file, 'w') as f:
        f.write("Test Results Summary\n")
        f.write("=" * 50 + "\n\n")
    
    # Load model
    print("\nLoading model...")
    model = unet_ra.ResAttUNet(in_channels=1, out_channels=1)
    checkpoint = torch.load(model_path)
    
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
        
    state_dict = load_state_dict_with_module_prefix(model, state_dict)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    # Group images by l-value and turbulence strength
    print("\nGrouping images by l value and turbulence strength...")
    images_by_group = {}  # {(l_value, turb_strength): [images]}
    strength_metrics = defaultdict(lambda: {'psnr': [], 'ssim': []})
    
    for img_name in os.listdir(test_dir):
        if not img_name.endswith('.png'):
            continue
            
        # Parse l-value and turbulence strength from filename
        parts = img_name.split('_')
        l_value = parts[0]  # 'l=1.0'
        turb_strength = parts[-1].split('.')[0]  # '5e-13'
        
        key = (l_value, turb_strength)
        if key not in images_by_group:
            images_by_group[key] = []
        images_by_group[key].append(img_name)
    
    print(f"Found images for {len(images_by_group)} different combinations")
    for (l_val, turb), imgs in images_by_group.items():
        print(f"{l_val}, {turb}: {len(imgs)} images")
    
    total_psnr = []
    total_ssim = []
    total_processed = 0
    
    # Process each group
    for (l_value, turb_strength), images in images_by_group.items():
        print(f"\nProcessing {l_value}, {turb_strength}: {len(images)} images")
        group_psnr = []
        group_ssim = []
        
        # Get corresponding clean image
        clean_path = os.path.join(clean_dir, f"{l_value}_{turb_strength}.png")
        if not os.path.exists(clean_path):
            print(f"Clean image not found: {clean_path}")
            continue
            
        clean_img = load_image(clean_path).to(device)
        
        for img_name in tqdm(images, desc=f"Processing {l_value}_{turb_strength}"):
            try:
                img_path = os.path.join(test_dir, img_name)
                noisy_img = load_image(img_path).to(device)
                
                # Denoise
                with torch.no_grad():
                    denoised = model(noisy_img)
                
                # Calculate metrics
                psnr = calculate_psnr(denoised, clean_img)
                ssim = calculate_ssim(denoised, clean_img)
                
                group_psnr.append(psnr)
                group_ssim.append(ssim)
                total_psnr.append(psnr)
                total_ssim.append(ssim)
                
                # Add to strength-grouped metrics
                strength_metrics[turb_strength]['psnr'].append(psnr)
                strength_metrics[turb_strength]['ssim'].append(ssim)
                
                total_processed += 1
                
                # Save denoised image
                save_path = os.path.join(output_dir, f"{img_name}")
                save_image(denoised, save_path)
                
            except Exception as e:
                print(f"Error processing {img_name}: {str(e)}")
        
        # Write results for this group
        if group_psnr:
            with open(results_file, 'a') as f:
                group_psnr = [p.cpu().item() if torch.is_tensor(p) else p for p in group_psnr]
                group_ssim = [s.cpu().item() if torch.is_tensor(s) else s for s in group_ssim]
                
                avg_psnr = np.mean(group_psnr)
                std_psnr = np.std(group_psnr)
                avg_ssim = np.mean(group_ssim)
                std_ssim = np.std(group_ssim)
                
                f.write(f"\n{l_value}, {turb_strength} Results\n")
                f.write("-" * 30 + "\n")
                f.write(f"Processed images: {len(group_psnr)}\n")
                f.write(f"Average PSNR: {avg_psnr:.2f} ± {std_psnr:.2f} dB\n")
                f.write(f"Average SSIM: {avg_ssim:.4f} ± {std_ssim:.4f}\n")
    
    # Write per-strength statistics
    with open(results_file, 'a') as f:
        f.write("\nStrength Level Statistics\n")
        f.write("=" * 30 + "\n\n")
        
        for strength in sorted(strength_metrics.keys()):
            psnr_values = [p.cpu().item() if torch.is_tensor(p) else p 
                          for p in strength_metrics[strength]['psnr']]
            ssim_values = [s.cpu().item() if torch.is_tensor(s) else s 
                          for s in strength_metrics[strength]['ssim']]
            
            avg_psnr = np.mean(psnr_values)
            std_psnr = np.std(psnr_values)
            avg_ssim = np.mean(ssim_values)
            std_ssim = np.std(ssim_values)
            
            f.write(f"Strength {strength} Overall Results\n")
            f.write("-" * 30 + "\n")
            f.write(f"Total images: {len(psnr_values)}\n")
            f.write(f"Average PSNR: {avg_psnr:.2f} ± {std_psnr:.2f} dB\n")
            f.write(f"Average SSIM: {avg_ssim:.4f} ± {std_ssim:.4f}\n\n")
    
    # Write overall statistics
    if total_processed > 0:
        total_psnr = [p.cpu().item() if torch.is_tensor(p) else p for p in total_psnr]
        total_ssim = [s.cpu().item() if torch.is_tensor(s) else s for s in total_ssim]
        
        avg_psnr = np.mean(total_psnr)
        std_psnr = np.std(total_psnr)
        avg_ssim = np.mean(total_ssim)
        std_ssim = np.std(total_ssim)
        
        with open(results_file, 'a') as f:
            f.write("\nOverall Results\n")
            f.write("=" * 50 + "\n")
            f.write(f"Total processed images: {total_processed}\n")
            f.write(f"Average PSNR: {avg_psnr:.2f} ± {std_psnr:.2f} dB\n")
            f.write(f"Average SSIM: {avg_ssim:.4f} ± {std_ssim:.4f}\n")
        
        print(f"\nProcessing completed!")
        print(f"Total processed images: {total_processed}")
        print(f"Average PSNR: {avg_psnr:.2f} ± {std_psnr:.2f} dB")
        print(f"Average SSIM: {avg_ssim:.4f} ± {std_ssim:.4f}")
    
    print(f"\nResults saved to {results_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Test UNet model on mixed turbulence dataset")
    parser.add_argument("--model_path", type=str, default="./checkpoints/best_model.pth",
                        help="Path to the trained model checkpoint")
    parser.add_argument("--test_dir", type=str, default="./data/test",
                        help="Test data directory")
    parser.add_argument("--clean_dir", type=str, default="./data/clean",
                        help="Clean images directory")
    parser.add_argument("--output_dir", type=str, default="./results/denoised",
                        help="Output directory for results")
    parser.add_argument("--mode", type=str, choices=["sample", "full"], default="full",
                        help="Test mode: 'sample' for sample images, 'full' for full dataset")
    parser.add_argument("--samples_per_strength", type=int, default=1,
                        help="Number of samples per strength level (only for 'sample' mode)")
    args = parser.parse_args()
    
    print(f"Model path: {args.model_path}")
    print(f"Test directory: {args.test_dir}")
    print(f"Clean directory: {args.clean_dir}")
    print(f"Output directory: {args.output_dir}")
    
    try:
        if args.mode == "sample":
            test_sample_images(args.model_path, args.test_dir, args.clean_dir, 
                             args.output_dir, samples_per_strength=args.samples_per_strength)
        else:
            process_full_dataset(args.model_path, args.test_dir, args.clean_dir, args.output_dir)
        
    except Exception as e:
        print(f"Error during processing: {str(e)}")
