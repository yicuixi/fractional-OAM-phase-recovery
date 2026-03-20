import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import unet_ra
from torch.nn import functional as F
from tqdm import tqdm
import matplotlib.colors as mcolors

def hex_to_rgb(hex_color):
        """Convert hex color to RGB tuple"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        
def adjust_color_brightness(hex_color, factor):
        """Adjust color brightness"""
        r, g, b = hex_to_rgb(hex_color)
        r = min(255, int(r * factor))
        g = min(255, int(g * factor))
        b = min(255, int(b * factor))
        return f'#{r:02x}{g:02x}{b:02x}'

class OcclusionAnalyzer:
    def __init__(self, model_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = self.load_model(model_path)
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.Grayscale(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def load_model(self, model_path):
        model = unet_ra.ResAttUNet(in_channels=1, out_channels=1)
        checkpoint = torch.load(model_path)
        state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
        if list(state_dict.keys())[0].startswith('module.'):
            new_state_dict = {k[7:]: v for k, v in state_dict.items()}
            state_dict = new_state_dict
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        return model

    def analyze_multiple_sizes(self, test_img_path, clean_img_path, output_dir, 
                             occlusion_sizes=[5, 7, 10], max_shift=40, step=10):
        """Analyze the effect of different occlusion sizes"""
        os.makedirs(output_dir, exist_ok=True)
        all_results = {}
        
        # Calculate metrics for the original image
        test_img = self.load_and_preprocess(test_img_path)
        clean_img = self.load_and_preprocess(clean_img_path)
        original_metrics = self.calculate_metrics(test_img, clean_img)
        
        print(f"\nOriginal image metrics:")
        print(f"PSNR: {original_metrics['psnr']:.2f} dB")
        print(f"SSIM: {original_metrics['ssim']:.4f}\n")
        
        for size in occlusion_sizes:
            print(f"\nAnalyzing occlusion size: {size}x{size}")
            results = self.analyze_robustness(
                test_img_path, 
                clean_img_path, 
                os.path.join(output_dir, f'size_{size}'),
                occlusion_size=size,
                max_shift=max_shift,
                step=step
            )
            all_results[size] = results
        
        # Plot comparison across different sizes
        self.plot_size_comparison(all_results, output_dir, original_metrics)
        
        return all_results

    def plot_size_comparison(self, all_results, output_dir, original_metrics):
        """Plot comparison across different occlusion sizes"""
        # PSNR comparison
        plt.figure(figsize=(12, 6))
        sizes = []
        psnrs = []
        stds = []
        
        # Add original PSNR as reference line
        plt.axhline(y=original_metrics['psnr'], color='r', linestyle='--', 
                   label=f'Original PSNR: {original_metrics["psnr"]:.2f} dB')
        
        for size, results in all_results.items():
            sizes.append(size)
            psnrs.append(results['df']['psnr'].mean())
            stds.append(results['df']['psnr'].std())
        
        plt.errorbar(sizes, psnrs, yerr=stds, fmt='o-', capsize=5)
        plt.title('Average PSNR vs Occlusion Size')
        plt.xlabel('Occlusion Size (pixels)')
        plt.ylabel('PSNR (dB)')
        plt.grid(True)
        plt.legend()
        plt.savefig(os.path.join(output_dir, 'psnr_size_comparison.png'))
        plt.close()
        
        # SSIM comparison
        plt.figure(figsize=(12, 6))
        plt.axhline(y=original_metrics['ssim'], color='r', linestyle='--',
                   label=f'Original SSIM: {original_metrics["ssim"]:.4f}')
        
        ssims = [results['df']['ssim'].mean() for results in all_results.values()]
        ssim_stds = [results['df']['ssim'].std() for results in all_results.values()]
        
        plt.errorbar(sizes, ssims, yerr=ssim_stds, fmt='o-', capsize=5)
        plt.title('Average SSIM vs Occlusion Size')
        plt.xlabel('Occlusion Size (pixels)')
        plt.ylabel('SSIM')
        plt.grid(True)
        plt.legend()
        plt.savefig(os.path.join(output_dir, 'ssim_size_comparison.png'))
        plt.close()
        
        # Save statistics
        stats_df = pd.DataFrame({
            'Occlusion_Size': sizes,
            'Avg_PSNR': psnrs,
            'Std_PSNR': stds,
            'Avg_SSIM': ssims,
            'Std_SSIM': ssim_stds
        })
        stats_df.to_excel(os.path.join(output_dir, 'size_comparison_stats.xlsx'), index=False)

    def analyze_robustness(self, test_img_path, clean_img_path, output_dir, 
                          occlusion_size=5, max_shift=40, step=10):
        """Analyze the effect of a single occlusion size"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Load images
        print("Loading images...")
        test_img = self.load_and_preprocess(test_img_path)
        clean_img = self.load_and_preprocess(clean_img_path)
        
        # Save original comparison
        with torch.no_grad():
            original_denoised = self.model(test_img)
        self.save_comparison(
            test_img, original_denoised, clean_img,
            os.path.join(output_dir, 'original_comparison.png')
        )
        
        # Occlusion analysis
        results = []
        shifts = range(-max_shift, max_shift + step, step)
        total_steps = len(shifts) ** 2
        
        with tqdm(total=total_steps) as pbar:
            for dx in shifts:
                for dy in shifts:
                    # Add occlusion
                    occluded_test = self.add_occlusion(test_img, occlusion_size, dx, dy)
                    
                    # Denoising
                    with torch.no_grad():
                        denoised = self.model(occluded_test)
                    
                    # Calculate metrics
                    metrics = self.calculate_metrics(denoised, clean_img)
                    
                    results.append({
                        'dx': dx,
                        'dy': dy,
                        'psnr': metrics['psnr'],
                        'ssim': metrics['ssim']
                    })
                    
                    # Save comparison images at key positions
                    if (dx == 0 and dy == 0) or abs(dx) == max_shift or abs(dy) == max_shift:
                        self.save_comparison(
                            occluded_test, denoised, clean_img,
                            os.path.join(output_dir, f'comparison_dx{dx}_dy{dy}.png')
                        )
                    
                    pbar.update(1)
        
        df = pd.DataFrame(results)
        
        # Save results
        excel_path = os.path.join(output_dir, f'occlusion_results_{occlusion_size}x{occlusion_size}.xlsx')
        df.to_excel(excel_path, index=False)
        
        # Visualize results
        self.visualize_results(df, output_dir, occlusion_size)
        
        # Print summary statistics
        print(f"\nSummary Statistics for {occlusion_size}x{occlusion_size} occlusion:")
        print(f"Average PSNR: {df['psnr'].mean():.2f} +/- {df['psnr'].std():.2f} dB")
        print(f"Average SSIM: {df['ssim'].mean():.4f} +/- {df['ssim'].std():.4f}")
        
        return {'df': df}

    def load_and_preprocess(self, image_path):
        image = Image.open(image_path).convert('RGB')
        return self.transform(image).unsqueeze(0).to(self.device)

    def add_occlusion(self, image, occlusion_size, dx, dy):
        """Add square occlusion"""
        masked = image.clone()
        h, w = image.shape[2:]
        center_x = w // 2 + dx
        center_y = h // 2 + dy
        
        half_size = occlusion_size // 2
        x1 = max(0, center_x - half_size)
        x2 = min(w, center_x + half_size + occlusion_size % 2)
        y1 = max(0, center_y - half_size)
        y2 = min(h, center_y + half_size + occlusion_size % 2)
        
        masked[:, :, y1:y2, x1:x2] = -1  # Add black occlusion
        return masked

    def calculate_metrics(self, denoised, clean):
        """Calculate PSNR and SSIM"""
        mse = torch.mean((denoised - clean) ** 2)
        psnr = 20 * torch.log10(1.0 / torch.sqrt(mse))
        
        denoised_norm = denoised * 0.5 + 0.5
        clean_norm = clean * 0.5 + 0.5
        ssim = self.calculate_ssim(denoised_norm, clean_norm)
        
        return {
            'psnr': psnr.item(),
            'ssim': ssim.item()
        }

    def calculate_ssim(self, img1, img2):
        """Calculate SSIM"""
        C1 = (0.01 * 1.0) ** 2
        C2 = (0.03 * 1.0) ** 2
        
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

    def visualize_results(self, df, output_dir, occlusion_size):
        """Generate scatter plot with point size determined by SSIM and color based on PSNR"""
        # Unified color scheme: yellow to red gradient (same for all plots)
        yellow_color = "#E9C46A"  # Yellow - low PSNR
        red_color = "#EA8379"     # Red - high PSNR
        
        # Color for grid lines (intermediate color)
        base_color = "#E9A070"  # Orange-yellow
        
        # Create flattened scatter plot (aspect ratio ~2:1)
        plt.figure(figsize=(16, 8))  # Flattened design, increased height
        
        # Set Times New Roman font
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
        
        # Force PSNR color range to 0-45dB regardless of actual data range
        min_psnr = 0
        max_psnr = 45
        
        # Create colormap - gradient from yellow to red
        # Higher PSNR = more red; lower PSNR = more yellow
        n_colors = 256
        
        # Create gradient from yellow to red
        gradient = []
        yellow_rgb = hex_to_rgb(yellow_color)
        red_rgb = hex_to_rgb(red_color)
        
        for i in range(n_colors):
            # Calculate blend ratio - higher value = closer to red
            ratio = i / (n_colors - 1)
            
            # Linear blend from yellow to red
            r = int(yellow_rgb[0] * (1 - ratio) + red_rgb[0] * ratio)
            g = int(yellow_rgb[1] * (1 - ratio) + red_rgb[1] * ratio)
            b = int(yellow_rgb[2] * (1 - ratio) + red_rgb[2] * ratio)
            
            gradient.append((r, g, b))
        
        # Convert gradient colors to 0-1 range
        color_array = np.array(gradient) / 255.0
        cmap = mcolors.ListedColormap(color_array)
        
        # Find min and max SSIM values
        min_ssim = df['ssim'].min()
        max_ssim = df['ssim'].max()
        
        # Significantly increase point size (scale up by 2.5x proportionally)
        normalized_sizes = (200 + ((df['ssim'] - min_ssim) / (max_ssim - min_ssim)) * 800) * 2.5
        
        # Ensure we process the complete dataset
        print(f"Total data points: {len(df)}")
        unique_x = sorted(df['dx'].unique())
        unique_y = sorted(df['dy'].unique())
        print(f"Unique x coordinates: {len(unique_x)}, values: {unique_x}")
        print(f"Unique y coordinates: {len(unique_y)}, values: {unique_y}")
        
        # Set scaling factor while maintaining relative positions
        scale_factor = 1.5  # Expansion factor - adjustable
        
        # Create modified data point positions
        scaled_x = df['dx'] * scale_factor
        scaled_y = df['dy'] * scale_factor
        
        # Get current matplotlib figure and axes
        fig = plt.gcf()
        ax = plt.gca()
        
        # Create scatter plot with custom gradient and expanded coordinates
        scatter = ax.scatter(scaled_x, scaled_y,
                            c=df['psnr'],
                            s=normalized_sizes,  # Use large point sizes
                            cmap=cmap,
                            alpha=0.9,
                            vmin=min_psnr,
                            vmax=max_psnr)
        
        # Add colorbar
        cbar = plt.colorbar(scatter)
        # Ensure colorbar labels show full range
        cbar.set_ticks([0, 5, 10, 15, 20, 25, 30, 35, 40, 45])
        cbar.ax.tick_params(labelsize=32)  # Colorbar tick font size
        
        # Dynamically calculate axis range based on actual data point min and max
        min_x_data = scaled_x.min()
        max_x_data = scaled_x.max()
        min_y_data = scaled_y.min()
        max_y_data = scaled_y.max()
        
        # Add margins to prevent points from being too close to edges
        x_margin = (max_x_data - min_x_data) * 0.1
        y_margin = (max_y_data - min_y_data) * 0.1
        
        # Set axis range based on actual data distribution
        ax.set_xlim(min_x_data - x_margin, max_x_data + x_margin)
        ax.set_ylim(min_y_data - y_margin, max_y_data + y_margin)
        
        # Show only ticks like -40, -20, 0, 20, 40
        major_ticks = [-40, -20, 0, 20, 40]
        major_ticks_scaled = [t * scale_factor for t in major_ticks]
        
        # Set tick positions and labels
        ax.set_xticks(major_ticks_scaled)
        ax.set_xticklabels(major_ticks, fontsize=48)
        ax.set_yticks(major_ticks_scaled)
        ax.set_yticklabels(major_ticks, fontsize=48)
        
        # Move tick labels inside the axes and enlarge them
        ax.tick_params(axis='both', which='both', direction='in', labelsize=48, pad=5)
        
        # Add dashed grid lines matching the point colors
        ax.grid(True, linestyle='--', alpha=0.6, color=base_color, linewidth=1.5)
        # Set grid lines below data points
        ax.set_axisbelow(True)
        
        # Add white background
        ax.set_facecolor('white')
        
        # Save high-resolution image
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'robustness_scatter_{occlusion_size}x{occlusion_size}.png'), 
                dpi=300, bbox_inches='tight')
        
        plt.close()
        
        # Save data statistics
        with open(os.path.join(output_dir, f'stats_{occlusion_size}x{occlusion_size}.txt'), 'w') as f:
            f.write(f"PSNR range: {df['psnr'].min():.2f} - {df['psnr'].max():.2f} dB\n")
            f.write(f"SSIM range: {df['ssim'].min():.4f} - {df['ssim'].max():.4f}\n")
            f.write(f"Total points: {len(df)}\n")
            f.write(f"Unique x positions: {', '.join(map(str, sorted([int(x) for x in unique_x])))}\n")
            f.write(f"Unique y positions: {', '.join(map(str, sorted([int(y) for y in unique_y])))}\n")

    def save_image(self, tensor, path):
        """Save image"""
        image = tensor.squeeze().cpu().numpy()
        image = (image + 1) / 2 * 255  # Convert from [-1,1] to [0,255]
        image = np.clip(image, 0, 255).astype(np.uint8)
        Image.fromarray(image).save(path)

    def save_comparison(self, input_img, denoised, clean, save_path):
        """Save image comparison"""
        # Ensure output directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        images = [input_img, denoised, clean]
        titles = ['Input with occlusion', 'Denoised', 'Clean']
        
        for ax, img, title in zip(axes, images, titles):
            img_np = img.squeeze().cpu().numpy()
            img_np = (img_np + 1) / 2  # Convert from [-1,1] to [0,1]
            ax.imshow(img_np, cmap='gray', vmin=0, vmax=1)  # Explicitly specify value range
            ax.set_title(title)
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight', format='png')  # Explicitly specify format
        plt.close('all')  # Ensure all figures are closed

    def generate_coverage_test_datasets(self, test_data_dir, output_base_dir, block_size=10):
        """
        Generate versions of the test set with different occlusion coverage rates
        
        Parameters:
            test_data_dir: Original test set directory
            output_base_dir: Base path for output directory
            block_size: Occlusion block size (default 10x10)
        """
        # Image size is 256x256
        image_area = 256 * 256
        block_area = block_size * block_size
        
        # Different coverage rates and corresponding number of occlusion blocks
        coverage_configs = {
            '10': int(0.10 * image_area / block_area),  # ~65 blocks
            '20': int(0.20 * image_area / block_area),  # ~130 blocks
            '30': int(0.30 * image_area / block_area),  # ~195 blocks
            '40': int(0.40 * image_area / block_area),  # ~260 blocks
            '50': int(0.50 * image_area / block_area)   # ~325 blocks
        }
        
        # Load all test images
        test_images = [f for f in os.listdir(test_data_dir) if f.endswith('.png')]
        print(f"Found {len(test_images)} test images")
        
        # Generate dataset for each coverage rate
        for coverage, num_blocks in coverage_configs.items():
            output_dir = os.path.join(output_base_dir, f'coverage_{coverage}')
            os.makedirs(output_dir, exist_ok=True)
            print(f"\nGenerating dataset for {coverage}% coverage ({num_blocks} blocks)")
            
            # Process each test image
            for img_name in tqdm(test_images, desc=f"Coverage {coverage}%"):
                # Load image
                img_path = os.path.join(test_data_dir, img_name)
                test_img = self.load_and_preprocess(img_path)
                
                # Generate random occlusion positions
                occluded = test_img.clone()
                for _ in range(num_blocks):
                    # Random position, ensuring within image bounds
                    dx = np.random.randint(0, 256 - block_size)
                    dy = np.random.randint(0, 256 - block_size)
                    
                    # Add occlusion
                    occluded[:, :, dy:dy+block_size, dx:dx+block_size] = -1
                
                # Process through denoising model
                with torch.no_grad():
                    denoised = self.model(occluded)
                
                # Build output filename: keep original filename, add coverage info
                save_name = f"{os.path.splitext(img_name)[0]}.png"
                self.save_image(denoised, os.path.join(output_dir, save_name))
                
            print(f"Generated {len(test_images)} images with {coverage}% coverage")

    def generate_comparison_figure(self, test_img_path, clean_img_path, coverage_configs, output_base_dir, block_size=10):
        """Generate a 2-row 3-column comparison figure"""
        # Create 2x3 subplot layout
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Load test and clean images
        test_img = self.load_and_preprocess(test_img_path)
        clean_img = self.load_and_preprocess(clean_img_path)
        
        # Row 1: original, clean, 10% occlusion
        self.show_image(test_img, axes[0, 0], 'Turbulent Image')
        self.show_image(clean_img, axes[0, 1], 'Clean Image')
        
        # Generate occluded images
        coverage_list = ['10', '20', '30', '40']
        
        # 10% occlusion at end of row 1
        occluded = self.add_random_occlusions(test_img, coverage_configs[coverage_list[0]], block_size)
        self.show_image(occluded, axes[0, 2], f'{coverage_list[0]}% Occlusion')
        
        # 20%, 30%, 40% occlusion in row 2
        for i, coverage in enumerate(coverage_list[1:], 0):
            occluded = self.add_random_occlusions(test_img, coverage_configs[coverage], block_size)
            self.show_image(occluded, axes[1, i], f'{coverage}% Occlusion')
        
        # Adjust layout
        plt.tight_layout()
        # Save image
        plt.savefig(os.path.join(output_base_dir, 'occlusion_comparison.png'), 
                    dpi=300, bbox_inches='tight')
        plt.close()
        
    def add_random_occlusions(self, image, num_blocks, block_size):
        """Add random occlusions"""
        occluded = image.clone()
        for _ in range(num_blocks):
            dx = np.random.randint(0, 256 - block_size)
            dy = np.random.randint(0, 256 - block_size)
            occluded[:, :, dy:dy+block_size, dx:dx+block_size] = -1
        return occluded

    def show_image(self, tensor, ax, title):
        """Display image"""
        img = tensor.squeeze().cpu().numpy()
        img = (img + 1) / 2  # Convert from [-1,1] to [0,1]
        ax.imshow(img, cmap='gray')
        ax.set_title(title)
        ax.axis('off')

def main():
    # Configuration parameters
    model_path = 'data/split_data0.1/result/best_model.pth'
    test_img_path = 'data/split_data0.1/test/l=1.0_2074_5e-13.png'
    clean_img_path = 'data/split_data0.1/clean/l=1.0_5e-13.png'
    output_dir = 'data/split_data0.1/occlusion_output'
    data_dir = 'data/split_data0.01/train'
    test_data_dir = 'data/split_data0.1/test_matched'
    output_base_dir = 'data/split_data0.1/occlusion_coverage'
    
    # Create analyzer and run analysis
    analyzer = OcclusionAnalyzer(model_path)

    results = analyzer.analyze_multiple_sizes(
        test_img_path,
        clean_img_path,
        output_dir,
        occlusion_sizes=[30,50,75,100],  # Test multiple occlusion sizes
        max_shift=40,
        step=10
    )
''' 
    analyzer.generate_coverage_test_datasets(test_data_dir, output_base_dir)

     # Calculate number of occlusion blocks needed for different coverage rates
    image_area = 256 * 256  # Image size
    block_size = 10  # Occlusion block size
    block_area = block_size * block_size
    
    coverage_configs = {
        '10': int(0.10 * image_area / block_area),  # ~65 blocks
        '20': int(0.20 * image_area / block_area),  # ~130 blocks
        '30': int(0.30 * image_area / block_area),  # ~195 blocks
        '40': int(0.40 * image_area / block_area),  # ~260 blocks
        '50': int(0.50 * image_area / block_area)   # ~325 blocks
    }

    # Generate comparison figure
    analyzer.generate_comparison_figure(test_img_path, clean_img_path, coverage_configs, output_base_dir, block_size)
    '''
if __name__ == "__main__":
    main()
