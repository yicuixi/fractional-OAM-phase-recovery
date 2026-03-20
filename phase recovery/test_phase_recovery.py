import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
import os
import random
from torch.nn import functional as F
import matplotlib.pyplot as plt
from unet_ra import ResAttUNet
from tqdm import tqdm
import torchvision.utils as vutils

def load_state_dict_with_module_prefix(model, state_dict):
    """Handle model state dicts with 'module.' prefix."""
    if list(state_dict.keys())[0].startswith('module.'):
        new_state_dict = {}
        for key, value in state_dict.items():
            name = key[7:]  # Remove 'module.' prefix
            new_state_dict[name] = value
        return new_state_dict
    return state_dict

def calculate_psnr(img1, img2, max_val=1.0):
    """Calculate PSNR."""
    mse = torch.mean((img1 - img2) ** 2)
    if mse < 1e-10:
        return float('inf')
    return 20 * torch.log10(max_val / torch.sqrt(mse))

def calculate_ssim(img1, img2, max_val=1.0):
    """Calculate SSIM."""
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
    axes[0].set_title('Turbulent Image')
    axes[0].axis('off')
    
    # Plot denoised result
    axes[1].imshow(denormalize(denoised), cmap='gray')
    axes[1].set_title('Denoised Result')
    axes[1].axis('off')
    
    # Plot clean image
    axes[2].imshow(denormalize(clean), cmap='gray')
    axes[2].set_title('Clean Image')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def test_sample_images(model_path, test_dir, clean_dir, output_dir, samples_per_strength=2):
    """Test a few sample images per strength level."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print("Loading model...")
    model = ResAttUNet(in_channels=1, out_channels=1)
    checkpoint = torch.load(model_path)
    
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
        
    state_dict = load_state_dict_with_module_prefix(model, state_dict)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    # Organize test images by strength level
    print("Organizing test images...")
    strength_images = {}
    for img_name in os.listdir(test_dir):
        if img_name.startswith('l='):
            strength = img_name.split('_')[0]
            if strength not in strength_images:
                strength_images[strength] = []
            strength_images[strength].append(img_name)
    
    # Create results file
    results_file = os.path.join(output_dir, 'test_results.txt')
    with open(results_file, 'w') as f:
        f.write("Test Results Summary\n")
        f.write("=" * 50 + "\n\n")
    
    # Test samples for each strength level
    overall_results = {
        'psnr': [], 'ssim': []
    }
    
    for strength, images in strength_images.items():
        print(f"\nProcessing strength level: {strength}")
        
        # Randomly select samples
        selected_images = random.sample(images, min(samples_per_strength, len(images)))
        strength_results = []
        
        for img_name in selected_images:
            print(f"Processing image: {img_name}")
            
            # Load images
            img_path = os.path.join(test_dir, img_name)
            clean_path = os.path.join(clean_dir, f"{strength}.png")
            
            try:
                noisy_img = load_image(img_path).to(device)
                clean_img = load_image(clean_path).to(device)
                
                # Denoise
                with torch.no_grad():
                    denoised = model(noisy_img)
                
                # Calculate metrics
                psnr = calculate_psnr(denoised, clean_img).item()
                ssim = calculate_ssim(denoised, clean_img).item()
                
                # Save results
                save_path = os.path.join(output_dir, f"comparison_{img_name[:-4]}.png")
                plot_results(noisy_img, denoised, clean_img, save_path)
                
                # Record results
                result = {
                    'image': img_name,
                    'psnr': psnr,
                    'ssim': ssim
                }
                strength_results.append(result)
                
                # Update overall results
                overall_results['psnr'].append(psnr)
                overall_results['ssim'].append(ssim)
                
                print(f"PSNR: {psnr:.2f} dB, SSIM: {ssim:.4f}")
                
            except Exception as e:
                print(f"Error processing {img_name}: {str(e)}")
        
        # Record results for this strength level
        with open(results_file, 'a') as f:
            f.write(f"\nStrength Level: {strength}\n")
            f.write("-" * 30 + "\n")
            for result in strength_results:
                f.write(f"Image: {result['image']}\n")
                f.write(f"PSNR: {result['psnr']:.2f} dB\n")
                f.write(f"SSIM: {result['ssim']:.4f}\n")
                f.write("-" * 20 + "\n")
    
    # Record overall average results
    avg_psnr = np.mean(overall_results['psnr'])
    avg_ssim = np.mean(overall_results['ssim'])
    std_psnr = np.std(overall_results['psnr'])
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
    
def save_image(tensor, save_path):
    """Save a tensor as an image."""
    tensor = tensor.squeeze().cpu()
    tensor = tensor * 0.5 + 0.5
    tensor = torch.clamp(tensor, 0, 1)
    vutils.save_image(tensor, save_path)

def process_full_dataset(model_path, input_dir, output_dir, filter_pattern=None):
    """Process an entire dataset using the trained model."""
    import re as regex
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print("Loading model...")
    model = ResAttUNet(in_channels=1, out_channels=1)
    checkpoint = torch.load(model_path)
    
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
        
    state_dict = load_state_dict_with_module_prefix(model, state_dict)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    # Get all image files
    image_files = [f for f in os.listdir(input_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    # Apply filter condition
    if filter_pattern:
        image_files = [f for f in image_files if regex.search(filter_pattern, f)]
        print(f"Filtered to {len(image_files)} images matching pattern: {filter_pattern}")
    else:
        print(f"Found {len(image_files)} images to process")
    
    # Create subdirectories
    original_dir = os.path.join(output_dir, 'original')
    denoised_dir = os.path.join(output_dir, 'denoised')
    os.makedirs(original_dir, exist_ok=True)
    os.makedirs(denoised_dir, exist_ok=True)
    
    # Process each image
    for img_name in tqdm(image_files, desc="Processing images"):
        try:
            # Load image
            img_path = os.path.join(input_dir, img_name)
            img = load_image(img_path).to(device)
            
            # Save original image (single channel)
            original_save_path = os.path.join(original_dir, img_name)
            save_image(img, original_save_path)
            
            # Denoise
            with torch.no_grad():
                denoised = model(img)
            
            # Save denoised image
            denoised_save_path = os.path.join(denoised_dir, img_name)
            save_image(denoised, denoised_save_path)
            
        except Exception as e:
            print(f"Error processing {img_name}: {str(e)}")
    
    print(f"\nProcessing completed! Denoised images saved to {output_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Test UNet model for turbulence phase recovery")
    parser.add_argument("--model_path", type=str, default="./checkpoints/best_model.pth",
                        help="Path to the trained model checkpoint")
    parser.add_argument("--test_dir", type=str, default="./data/test",
                        help="Test data directory")
    parser.add_argument("--clean_dir", type=str, default="./data/clean",
                        help="Clean images directory")
    parser.add_argument("--output_dir", type=str, default="./results",
                        help="Output directory for results")
    parser.add_argument("--filter_pattern", type=str, default=None,
                        help="Regex pattern to filter images (e.g. r'l=1\\.5_.*5e-14')")
    parser.add_argument("--mode", type=str, choices=["sample", "full"], default="full",
                        help="Test mode: 'sample' for sample images, 'full' for full dataset")
    parser.add_argument("--samples_per_strength", type=int, default=2,
                        help="Number of samples per strength level (only for 'sample' mode)")
    args = parser.parse_args()
    
    try:
        if args.mode == "sample":
            test_sample_images(args.model_path, args.test_dir, args.clean_dir, 
                             args.output_dir, samples_per_strength=args.samples_per_strength)
        else:
            process_full_dataset(args.model_path, args.test_dir, args.output_dir, 
                               filter_pattern=args.filter_pattern)
    except Exception as e:
        print(f"An error occurred during testing: {str(e)}")
