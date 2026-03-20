import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from unet_ra import ResAttUNet
import os
from torch.nn import functional as F
import matplotlib.pyplot as plt
from datetime import datetime
import psutil
import GPUtil
import time
import random
import shutil
from tqdm import tqdm
from torchvision.transforms import functional as TF

def set_seed(seed):
    """Set seeds for all random number generators."""
    import random
    random.seed(seed)
    
    import numpy as np
    np.random.seed(seed)
    
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU
    
    # Additional deterministic settings
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set seed for DataLoader worker processes
    def seed_worker(worker_id):
        worker_seed = seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        
    return seed_worker

class TurbulenceDataAugmentation:
    """Generate and save augmented paired images (noisy/clean)."""
    def __init__(self):
        # Augmentation parameter settings
        self.noise_levels = [0.02, 0.03, 0.04, 0.05]  # Extra noise levels
        self.rotate_angles = [-5, -3, -2, -1, 1, 2, 3, 5]  # Rotation angles
        self.brightness_factors = [0.9, 0.95, 1.05, 1.1]  # Brightness adjustment factors
        self.contrast_factors = [0.9, 0.95, 1.05, 1.1]  # Contrast adjustment factors
        self.scale_factors = [0.95, 0.98, 1.02, 1.05]  # Scale factors
        self.blend_ratios = [0.7, 0.8, 0.9]  # Blend ratios between original and augmented
    
    def generate_augmented_pairs(self, distorted_path, clean_path, save_dir, num_copies=10):
        """Generate multiple augmented versions for each image pair and save them.
        
        Args:
            distorted_path: path to the turbulence-distorted image
            clean_path: path to the corresponding clean image
            save_dir: directory to save augmented images
            num_copies: number of augmented copies to generate per pair
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Load original images
        distorted_img = Image.open(distorted_path).convert('L')
        clean_img = Image.open(clean_path).convert('L')
        
        # Get filename
        base_name = os.path.splitext(os.path.basename(distorted_path))[0]
        strength = base_name.split('_')[0]  # Assumes strength info is the first part of filename
        
        # Generate augmented copies
        for i in range(num_copies):
            # Convert to tensor for processing
            distorted_tensor = transforms.ToTensor()(distorted_img)
            clean_tensor = transforms.ToTensor()(clean_img)
            
            # Select which augmentation methods to apply
            methods = random.sample(['noise', 'rotate', 'brightness', 'contrast', 'scale', 'blend'], 
                                    k=random.randint(1, 3))  # Randomly select 1-3 augmentation methods
            
            if 'noise' in methods:
                # Add extra noise only to the distorted image, leave clean unchanged
                noise_level = random.choice(self.noise_levels)
                noise = torch.randn_like(distorted_tensor) * noise_level
                distorted_tensor = torch.clamp(distorted_tensor + noise, 0, 1)
            
            if 'rotate' in methods:
                # Apply same rotation to both images
                angle = random.choice(self.rotate_angles)
                distorted_pil = transforms.ToPILImage()(distorted_tensor)
                clean_pil = transforms.ToPILImage()(clean_tensor)
                
                distorted_pil = TF.rotate(distorted_pil, angle)
                clean_pil = TF.rotate(clean_pil, angle)
                
                distorted_tensor = transforms.ToTensor()(distorted_pil)
                clean_tensor = transforms.ToTensor()(clean_pil)
            
            if 'brightness' in methods:
                # Adjust brightness for distorted image
                brightness = random.choice(self.brightness_factors)
                distorted_tensor = distorted_tensor * brightness
                distorted_tensor = torch.clamp(distorted_tensor, 0, 1)
            
            if 'contrast' in methods:
                # Adjust contrast for distorted image
                contrast = random.choice(self.contrast_factors)
                mean = distorted_tensor.mean()
                distorted_tensor = (distorted_tensor - mean) * contrast + mean
                distorted_tensor = torch.clamp(distorted_tensor, 0, 1)
            
            if 'scale' in methods:
                # Apply same scaling to both images
                scale = random.choice(self.scale_factors)
                distorted_pil = transforms.ToPILImage()(distorted_tensor)
                clean_pil = transforms.ToPILImage()(clean_tensor)
                
                new_size = (int(distorted_pil.width * scale), int(distorted_pil.height * scale))
                distorted_pil = distorted_pil.resize(new_size, Image.BILINEAR)
                clean_pil = clean_pil.resize(new_size, Image.BILINEAR)
                
                # Restore to original size
                distorted_pil = distorted_pil.resize((distorted_img.width, distorted_img.height), Image.BILINEAR)
                clean_pil = clean_pil.resize((clean_img.width, clean_img.height), Image.BILINEAR)
                
                distorted_tensor = transforms.ToTensor()(distorted_pil)
                clean_tensor = transforms.ToTensor()(clean_pil)
            
            if 'blend' in methods:
                # Blend original and augmented distorted image
                ratio = random.choice(self.blend_ratios)
                original_tensor = transforms.ToTensor()(distorted_img)
                distorted_tensor = distorted_tensor * ratio + original_tensor * (1 - ratio)
            
            # Save augmented image pair
            aug_distorted = transforms.ToPILImage()(distorted_tensor)
            aug_clean = transforms.ToPILImage()(clean_tensor)
            
            # Save paths
            aug_distorted_path = os.path.join(save_dir, f"{strength}_aug{i}_{base_name}.png")
            aug_clean_path = os.path.join(save_dir, f"{strength}_aug{i}.png")
            
            aug_distorted.save(aug_distorted_path)
            # Only save the clean reference image once
            if not os.path.exists(aug_clean_path):
                aug_clean.save(aug_clean_path)

def generate_augmented_dataset(data_dir, clean_dir, aug_dir, num_copies=5):
    """Generate augmented data for the entire dataset.
    
    Args:
        data_dir: directory containing distorted images
        clean_dir: directory containing clean images
        aug_dir: directory to save augmented images
        num_copies: number of augmented samples to generate per original sample
    """
    os.makedirs(aug_dir, exist_ok=True)
    augmentor = TurbulenceDataAugmentation()
    
    # Copy original data
    print("Copying original dataset...")
    for img_name in os.listdir(data_dir):
        if img_name.endswith(('.png', '.jpg', '.jpeg')):
            strength = img_name.split('_')[0]  # Assumes strength info is the first part of filename
            clean_img_name = f"{strength}.png"
            clean_img_path = os.path.join(clean_dir, clean_img_name)
            
            if not os.path.exists(clean_img_path):
                print(f"Warning: Clean image not found for {img_name}")
                continue
            
            # Copy original image
            shutil.copy(os.path.join(data_dir, img_name), os.path.join(aug_dir, img_name))
            if not os.path.exists(os.path.join(aug_dir, clean_img_name)):
                shutil.copy(clean_img_path, os.path.join(aug_dir, clean_img_name))
    
    # Generate augmented data
    print("Generating augmented data...")
    for img_name in tqdm(os.listdir(data_dir)):
        if img_name.endswith(('.png', '.jpg', '.jpeg')):
            strength = img_name.split('_')[0]
            clean_img_path = os.path.join(clean_dir, f"{strength}.png")
            
            if not os.path.exists(clean_img_path):
                continue
            
            augmentor.generate_augmented_pairs(
                os.path.join(data_dir, img_name),
                clean_img_path,
                aug_dir,
                num_copies
            )
    
    print(f"Augmented dataset generation complete, saved to {aug_dir}")

class TrainingMonitor:
    def __init__(self, log_dir):
        """Initialize training monitor."""
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.start_time = None
        self.epoch_start_time = None
        self.log_file = os.path.join(log_dir, f'training_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
        
        # Initialize log file
        with open(self.log_file, 'w') as f:
            f.write("Training Resource Usage Log\n")
            f.write("=" * 50 + "\n\n")
            
            # Record system information
            f.write("System Information:\n")
            f.write(f"CPU Count: {psutil.cpu_count()}\n")
            f.write(f"Total RAM: {psutil.virtual_memory().total / (1024**3):.2f} GB\n")
            if torch.cuda.is_available():
                f.write(f"GPU: {torch.cuda.get_device_name(0)}\n")
                f.write(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB\n")
            f.write("\n" + "=" * 50 + "\n\n")
    
    def start_training(self):
        """Called when training starts."""
        self.start_time = time.time()
        self.log_entry("Training Started")
    
    def start_epoch(self):
        """Called at the start of each epoch."""
        self.epoch_start_time = time.time()
    
    def end_epoch(self, epoch, metrics):
        """Called at the end of each epoch."""
        epoch_time = time.time() - self.epoch_start_time
        total_time = time.time() - self.start_time
        
        # Get resource usage
        cpu_percent = psutil.cpu_percent()
        memory = psutil.virtual_memory()
        gpu_stats = []
        if torch.cuda.is_available():
            for gpu in GPUtil.getGPUs():
                gpu_stats.append({
                    'id': gpu.id,
                    'memory_used': gpu.memoryUsed,
                    'memory_total': gpu.memoryTotal,
                    'gpu_load': gpu.load * 100
                })
        
        # Write to log
        self.log_entry(
            f"Epoch {epoch} Completed\n"
            f"Time taken: {epoch_time:.2f}s\n"
            f"Total training time: {total_time/3600:.2f}h\n"
            f"CPU Usage: {cpu_percent}%\n"
            f"RAM Usage: {memory.used/1024**3:.2f}GB/{memory.total/1024**3:.2f}GB ({memory.percent}%)\n"
            f"Metrics:\n"
            f"  Train - Loss: {metrics['train_loss']:.6f}, PSNR: {metrics['train_psnr']:.2f}, "
            f"SSIM: {metrics['train_ssim']:.4f}\n"
            f"  Val - Loss: {metrics['val_loss']:.6f}, PSNR: {metrics['val_psnr']:.2f}, "
            f"SSIM: {metrics['val_ssim']:.4f}\n"
        )
        
        if gpu_stats:
            for gpu in gpu_stats:
                self.log_entry(
                    f"GPU {gpu['id']} Stats:\n"
                    f"  Memory: {gpu['memory_used']}MB/{gpu['memory_total']}MB "
                    f"({gpu['memory_used']/gpu['memory_total']*100:.1f}%)\n"
                    f"  Load: {gpu['gpu_load']:.1f}%\n"
                )
    
    def get_total_time(self):
        """Get total training time in hours."""
        return (time.time() - self.start_time) / 3600
    
    def log_entry(self, message):
        """Write a log entry."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_file, 'a') as f:
            f.write(f"\n[{timestamp}]\n{message}\n{'-' * 40}\n")

class AdaptiveMixedLoss(nn.Module):
    def __init__(self, alpha=0.7):
        super().__init__()
        self.alpha = alpha
        self.l1_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()
        
    def forward(self, pred, target):
        l1 = self.l1_loss(pred, target)
        mse = self.mse_loss(pred, target)
        ssim_loss = 1 - calculate_ssim(pred, target)
        
        # Adaptive weights
        total = l1 + mse + ssim_loss
        w1 = (mse / total).detach()
        w2 = (l1 / total).detach()
        w3 = (ssim_loss / total).detach()
        
        return w1 * mse + w2 * l1 + w3 * ssim_loss

class TurbulenceDataset(Dataset):
    def __init__(self, data_dir, clean_dir, transform=None, use_augmentation=False, aug_prob=0.5):
        self.transform = transform
        self.use_augmentation = use_augmentation  # Whether to use online data augmentation
        self.aug_prob = aug_prob                  # Probability of applying online augmentation
        self.image_pairs = []
        
        # Online augmentation parameters
        self.noise_levels = [0.01, 0.015, 0.02]
        self.rotate_angles = [-3, -2, -1, 1, 2, 3]
        self.brightness_factors = [0.95, 0.98, 1.02, 1.05]
        
        # Iterate over all images in the data directory
        for img_name in os.listdir(data_dir):
            if img_name.endswith(('.png', '.jpg', '.jpeg')):
                strength = img_name.split('_')[0]  
                clean_img_path = os.path.join(clean_dir, f"{strength}.png")
                
                if not os.path.exists(clean_img_path):
                    print(f"Warning: Clean image not found for {img_name}")
                    continue
                
                self.image_pairs.append({
                    'distorted': os.path.join(data_dir, img_name),
                    'clean': clean_img_path,
                    'strength': strength
                })
        
        print(f"Dataset size: {len(self.image_pairs)}")
    
    def apply_online_augmentation(self, distorted_tensor, clean_tensor):
        """Apply online data augmentation.
        
        Note:
        1. Some augmentations apply only to the noisy image (e.g. extra noise)
        2. Some augmentations must be applied to both images for consistency (e.g. rotation)
        """
        if random.random() < 0.3:  # Add extra noise
            noise_level = random.choice(self.noise_levels)
            noise = torch.randn_like(distorted_tensor) * noise_level
            distorted_tensor = torch.clamp(distorted_tensor + noise, 0, 1)
        
        if random.random() < 0.3:  # Rotation
            angle = random.choice(self.rotate_angles)
            distorted_pil = transforms.ToPILImage()(distorted_tensor)
            clean_pil = transforms.ToPILImage()(clean_tensor)
            
            distorted_pil = TF.rotate(distorted_pil, angle)
            clean_pil = TF.rotate(clean_pil, angle)
            
            distorted_tensor = transforms.ToTensor()(distorted_pil)
            clean_tensor = transforms.ToTensor()(clean_pil)
        
        if random.random() < 0.3:  # Brightness adjustment
            brightness = random.choice(self.brightness_factors)
            distorted_tensor = torch.clamp(distorted_tensor * brightness, 0, 1)
        
        return distorted_tensor, clean_tensor
    
    def __getitem__(self, idx):
        image_pair = self.image_pairs[idx]
        distorted = Image.open(image_pair['distorted']).convert('L')
        clean = Image.open(image_pair['clean']).convert('L')
        
        # Apply basic transforms
        if self.transform:
            distorted = self.transform(distorted)
            clean = self.transform(clean)
        
        # Apply online data augmentation
        if self.use_augmentation and random.random() < self.aug_prob:
            distorted, clean = self.apply_online_augmentation(distorted, clean)
        
        return distorted, clean, image_pair['strength']
    
    def __len__(self):
        return len(self.image_pairs)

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

def plot_metrics(metrics, save_dir):
    """Plot detailed training metrics."""
    plt.figure(figsize=(20, 10))
    
    # Loss curve
    plt.subplot(2, 3, 1)
    plt.plot(metrics['train_loss'], label='Train')
    plt.plot(metrics['val_loss'], label='Validation')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # PSNR curve
    plt.subplot(2, 3, 2)
    plt.plot(metrics['train_psnr'], label='Train')
    plt.plot(metrics['val_psnr'], label='Validation')
    plt.title('PSNR')
    plt.xlabel('Epoch')
    plt.ylabel('PSNR (dB)')
    plt.legend()
    
    # SSIM curve
    plt.subplot(2, 3, 3)
    plt.plot(metrics['train_ssim'], label='Train')
    plt.plot(metrics['val_ssim'], label='Validation')
    plt.title('SSIM')
    plt.xlabel('Epoch')
    plt.ylabel('SSIM')
    plt.legend()
    
    # MSE curve
    plt.subplot(2, 3, 4)
    plt.plot(metrics['train_mse'], label='Train')
    plt.plot(metrics['val_mse'], label='Validation')
    plt.title('MSE')
    plt.xlabel('Epoch')
    plt.ylabel('MSE')
    plt.legend()
    
    # MAE curve
    plt.subplot(2, 3, 5)
    plt.plot(metrics['train_mae'], label='Train')
    plt.plot(metrics['val_mae'], label='Validation')
    plt.title('MAE')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'training_metrics_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'))
    plt.close()

class EarlyStopping:
    def __init__(self, patience=8, min_delta=0.1, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_value = None
        self.counter = 0
        self.best_epoch = 0
        
    def __call__(self, current_value, epoch):
        if self.best_value is None:
            self.best_value = current_value
            self.best_epoch = epoch
            return False
            
        if self.mode == 'max':
            if current_value > self.best_value + self.min_delta:
                self.best_value = current_value
                self.counter = 0
                self.best_epoch = epoch
            else:
                self.counter += 1
        else:  # mode == 'min'
            if current_value < self.best_value - self.min_delta:
                self.best_value = current_value
                self.counter = 0
                self.best_epoch = epoch
            else:
                self.counter += 1
                
        return self.counter >= self.patience

def validate_model(model, val_loader, criterion, device):
    """Validate model performance."""
    model.eval()
    metrics_by_strength = {}
    
    with torch.no_grad():
        for distorted, clean, strength in val_loader:
            distorted, clean = distorted.to(device), clean.to(device)
            outputs = model(distorted)
            
            # Calculate multiple metrics
            loss = criterion(outputs, clean).item()
            psnr = calculate_psnr(outputs, clean).item()
            ssim = calculate_ssim(outputs, clean).item()
            mse = F.mse_loss(outputs, clean).item()
            mae = F.l1_loss(outputs, clean).item()
            
            # Record by strength
            if strength[0] not in metrics_by_strength:
                metrics_by_strength[strength[0]] = {
                    'loss': [], 'psnr': [], 'ssim': [], 
                    'mse': [], 'mae': []
                }
            
            metrics = metrics_by_strength[strength[0]]
            metrics['loss'].append(loss)
            metrics['psnr'].append(psnr)
            metrics['ssim'].append(ssim)
            metrics['mse'].append(mse)
            metrics['mae'].append(mae)
    
    # Calculate and print average metrics per strength level
    for strength, metrics in metrics_by_strength.items():
        print(f"\nStrength {strength} averages:")
        for metric_name, values in metrics.items():
            avg_value = np.mean(values)
            print(f"{metric_name.upper()}: {avg_value:.4f}")
    
    # Return averages across all samples
    return {
        'loss': np.mean([m for metrics in metrics_by_strength.values() for m in metrics['loss']]),
        'psnr': np.mean([m for metrics in metrics_by_strength.values() for m in metrics['psnr']]),
        'ssim': np.mean([m for metrics in metrics_by_strength.values() for m in metrics['ssim']]),
        'mse': np.mean([m for metrics in metrics_by_strength.values() for m in metrics['mse']]),
        'mae': np.mean([m for metrics in metrics_by_strength.values() for m in metrics['mae']])
    }

def train_model(train_dir, val_dir, clean_dir, save_dir, num_epochs=100, pretrained_model_path=None, use_transfer_learning=False, use_data_augmentation=False, num_aug_copies=5):
    """Main training function.
    
    Args:
        train_dir: training data directory
        val_dir: validation data directory
        clean_dir: clean images directory
        save_dir: model save directory
        num_epochs: number of training epochs
        pretrained_model_path: path to pretrained model for transfer learning
        use_transfer_learning: whether to use transfer learning
        use_data_augmentation: whether to use data augmentation
        num_aug_copies: number of augmented copies per sample
    """
    seed = 3
    seed_worker = set_seed(seed)
    print(f"Random seed set to: {seed}")
    
    # Initialize monitor
    monitor = TrainingMonitor(save_dir)
    monitor.start_training()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Data preprocessing
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.Grayscale(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    # Handle data augmentation
    if use_data_augmentation:
        print("Using data augmentation...")
        aug_train_dir = os.path.join(save_dir, 'augmented_train')
        generate_augmented_dataset(train_dir, clean_dir, aug_train_dir, num_aug_copies)
        train_dir = aug_train_dir  # Use the augmented dataset
    
    # Create datasets and data loaders
    train_dataset = TurbulenceDataset(
        train_dir, 
        clean_dir, 
        transform, 
        use_augmentation=use_data_augmentation  # Whether to use online data augmentation
    )
    val_dataset = TurbulenceDataset(val_dir, clean_dir, transform)

    g_seed = torch.Generator()
    g_seed.manual_seed(seed)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g_seed
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g_seed
    )
    
    # Initialize model
    model = ResAttUNet(in_channels=1, out_channels=1)
    
    # Load pretrained model if specified and transfer learning is enabled
    if pretrained_model_path and use_transfer_learning:
        print(f"Loading pre-trained model from {pretrained_model_path}")
        checkpoint = torch.load(pretrained_model_path, map_location=device)
        
        # Try to load model weights, handle potential model structure differences
        try:
            model.load_state_dict(checkpoint['model_state_dict'])
            print("Successfully loaded pre-trained model weights")
        except Exception as e:
            print(f"Error loading pre-trained model: {e}")
            
            # Try loading partial weights (e.g. when model structure differs slightly)
            try:
                pretrained_dict = checkpoint['model_state_dict']
                model_dict = model.state_dict()
                
                # Filter out mismatched weights
                pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
                model_dict.update(pretrained_dict)
                model.load_state_dict(model_dict)
                print(f"Loaded {len(pretrained_dict)}/{len(model_dict)} layers from pre-trained model")
            except Exception as e2:
                print(f"Could not load partial weights: {e2}")
                print("Initializing model with random weights")
    
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model = model.to(device)
    print("Model initialized")
    
    # Define loss function
    criterion = AdaptiveMixedLoss()
    
    # Set optimizer and learning rate - adjusted for few-shot scenarios
    if use_transfer_learning:
        print("Using transfer learning with different learning rates for encoder and decoder")
        # Split model parameters into encoder and decoder groups
        encoder_params = []
        decoder_params = []
        
        # If DataParallel, access the module attribute
        if isinstance(model, nn.DataParallel):
            m = model.module
        else:
            m = model
        
        # Group parameters by name
        for name, param in m.named_parameters():
            if 'down' in name or 'inc' in name:  # Downsampling path and initial conv belong to encoder
                encoder_params.append(param)
            else:  # Upsampling path and output conv belong to decoder
                decoder_params.append(param)
        
        # Use smaller learning rates for few-shot adaptation
        encoder_lr = 5e-5
        decoder_lr = 1e-4
        
        optimizer = torch.optim.AdamW([
            {'params': encoder_params, 'lr': encoder_lr},
            {'params': decoder_params, 'lr': decoder_lr}
        ], weight_decay=1e-4)
        
        print(f"Learning rates - Encoder: {encoder_lr}, Decoder: {decoder_lr}")
    else:
        print("Using standard learning rate for all parameters")
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0002, weight_decay=1e-4)
    
    # Learning rate scheduler - slower decay
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='max',
        factor=0.7,  # Slower decay
        patience=7,  # Longer patience
        verbose=True,
        min_lr=1e-6
    )
    
    # Add early stopping - increased patience
    early_stopping = EarlyStopping(patience=10, min_delta=0.05, mode='max')
    
    # Record training progress
    metrics = {
        'train_loss': [], 'train_psnr': [], 'train_ssim': [], 'train_mse': [], 'train_mae': [],
        'val_loss': [], 'val_psnr': [], 'val_ssim': [], 'val_mse': [], 'val_mae': []
    }
    
    best_val_psnr = 0
    best_metrics = None
    
    # Training loop
    for epoch in range(num_epochs):
        monitor.start_epoch()
        model.train()
        
        # Initialize per-epoch metrics collection
        epoch_metrics = {
            'loss': [], 'psnr': [], 'ssim': [], 'mse': [], 'mae': []
        }
        
        for batch_idx, (distorted, clean, _) in enumerate(train_loader):
            distorted, clean = distorted.to(device), clean.to(device)
            
            # Multiple parameter updates (multi-step training per mini-batch)
            accumulated_loss = 0
            
            for step in range(3):  # 3 updates per batch
                optimizer.zero_grad()
                outputs = model(distorted)
                loss = criterion(outputs, clean)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                accumulated_loss += loss.item()
                
                # Only keep the outputs from the last step for metric calculation
                if step == 2:
                    final_outputs = outputs
            
            # Record average loss
            avg_loss = accumulated_loss / 3
            epoch_metrics['loss'].append(avg_loss)
            
            # Compute metrics using the last update's outputs
            with torch.no_grad():
                psnr = calculate_psnr(final_outputs, clean)
                ssim = calculate_ssim(final_outputs, clean)
                mse = F.mse_loss(final_outputs, clean)
                mae = F.l1_loss(final_outputs, clean)
            
            # Record batch metrics
            epoch_metrics['psnr'].append(psnr.item())
            epoch_metrics['ssim'].append(ssim.item())
            epoch_metrics['mse'].append(mse.item())
            epoch_metrics['mae'].append(mae.item())
            
            if batch_idx % 10 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}] "
                      f"Batch [{batch_idx+1}/{len(train_loader)}] "
                      f"Loss: {avg_loss:.6f} "
                      f"PSNR: {psnr.item():.2f} "
                      f"SSIM: {ssim.item():.4f}")
        
        # Calculate training set average metrics
        avg_metrics = {
            metric: np.mean(values) 
            for metric, values in epoch_metrics.items()
        }
        
        # Record training metrics
        metrics['train_loss'].append(avg_metrics['loss'])
        metrics['train_psnr'].append(avg_metrics['psnr'])
        metrics['train_ssim'].append(avg_metrics['ssim'])
        metrics['train_mse'].append(avg_metrics['mse'])
        metrics['train_mae'].append(avg_metrics['mae'])
        
        # Validation
        val_metrics = validate_model(model, val_loader, criterion, device)
        
        # Record validation metrics
        metrics['val_loss'].append(val_metrics['loss'])
        metrics['val_psnr'].append(val_metrics['psnr'])
        metrics['val_ssim'].append(val_metrics['ssim'])
        metrics['val_mse'].append(val_metrics['mse'])
        metrics['val_mae'].append(val_metrics['mae'])
        
        # Update learning rate
        scheduler.step(val_metrics['psnr'])
        
        # Get current learning rate
        if isinstance(optimizer.param_groups, list) and len(optimizer.param_groups) > 1:
            lr_info = "Learning Rates: " + ", ".join([f"Group {i}: {group['lr']:.2e}" for i, group in enumerate(optimizer.param_groups)])
        else:
            lr_info = f"Learning Rate: {optimizer.param_groups[0]['lr']:.2e}"
        
        # Record epoch results
        monitor.end_epoch(epoch + 1, {
            'train_loss': avg_metrics['loss'],
            'train_psnr': avg_metrics['psnr'],
            'train_ssim': avg_metrics['ssim'],
            'val_loss': val_metrics['loss'],
            'val_psnr': val_metrics['psnr'],
            'val_ssim': val_metrics['ssim']
        })
        
        # Save best model
        if val_metrics['psnr'] > best_val_psnr:
            best_val_psnr = val_metrics['psnr']
            best_metrics = val_metrics
            
            # Save checkpoint
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            save_path = os.path.join(save_dir, f'best_model_{timestamp}.pth')
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_psnr': best_val_psnr,
                'metrics': metrics,
                'transfer_learning': use_transfer_learning,
                'data_augmentation': use_data_augmentation
            }, save_path)
            
            print(f"\nSaved best model with validation PSNR: {best_val_psnr:.2f}")
        
        print(f"\nEpoch {epoch+1} Summary:")
        print(lr_info)
        print(f"Train - Loss: {avg_metrics['loss']:.6f}, PSNR: {avg_metrics['psnr']:.2f}, "
              f"SSIM: {avg_metrics['ssim']:.4f}")
        print(f"Val - Loss: {val_metrics['loss']:.6f}, PSNR: {val_metrics['psnr']:.2f}, "
              f"SSIM: {val_metrics['ssim']:.4f}")
        print("-" * 50)
        
        # Plot and save metrics
        plot_metrics(metrics, save_dir)
        
        # Check early stopping
        if early_stopping(val_metrics['psnr'], epoch):
            print(f"\nEarly stopping triggered! Best PSNR: {early_stopping.best_value:.2f} "
                  f"at epoch {early_stopping.best_epoch}")
            print(f"No improvement for {early_stopping.counter} epochs")
            break
    
    # Training finished, save final state
    final_metrics = {
        'best_psnr': best_val_psnr,
        'final_epoch': epoch,
        'early_stopped': epoch < num_epochs - 1,
        'total_time': monitor.get_total_time(),
        'transfer_learning_used': use_transfer_learning,
        'data_augmentation_used': use_data_augmentation
    }
    
    # Save final model and metrics
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    final_path = os.path.join(save_dir, f'final_model_{timestamp}.pth')
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'final_metrics': final_metrics,
        'metrics': metrics,
    }, final_path)
    
    print(f"\nTraining Finished!")
    print(f"Best validation PSNR: {best_val_psnr:.2f}")
    print(f"Total training time: {final_metrics['total_time']:.2f} hours")
    
    return model, metrics

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Training script for turbulence phase recovery")
    parser.add_argument("--mode", type=int, choices=[1, 2, 3, 4], default=1,
                        help="Training mode: 1=standard, 2=augmentation, 3=transfer learning, 4=transfer+augmentation")
    parser.add_argument("--save_dir", type=str, default="./checkpoints/result",
                        help="Directory to save results")
    parser.add_argument("--train_dir", type=str, default="./data/train",
                        help="Training data directory")
    parser.add_argument("--val_dir", type=str, default="./data/val",
                        help="Validation data directory")
    parser.add_argument("--clean_dir", type=str, default="./data/clean",
                        help="Clean images directory")
    parser.add_argument("--pretrained_model", type=str, default=None,
                        help="Path to pretrained model for transfer learning")
    parser.add_argument("--num_aug_copies", type=int, default=5,
                        help="Number of augmented copies per sample")
    parser.add_argument("--num_epochs", type=int, default=100,
                        help="Number of training epochs")
    args = parser.parse_args()

    use_transfer_learning = args.mode in [3, 4]
    use_data_augmentation = args.mode in [2, 4]

    model, metrics = train_model(
        args.train_dir, 
        args.val_dir, 
        args.clean_dir, 
        args.save_dir,
        num_epochs=args.num_epochs,
        pretrained_model_path=args.pretrained_model,
        use_transfer_learning=use_transfer_learning,
        use_data_augmentation=use_data_augmentation,
        num_aug_copies=args.num_aug_copies
    )
