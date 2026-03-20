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
from collections import defaultdict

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
    def __init__(self, data_dir, clean_dir, transform=None):
        self.transform = transform
        self.image_pairs = []
        
        # Get clean image list and mapping
        clean_images = {}
        for img_name in os.listdir(clean_dir):
            if img_name.endswith('.png'):
                parts = img_name.split('_')
                if len(parts) >= 2:
                    l_val = parts[0]  # 'l=1.0'
                    turb = parts[1].split('.')[0]  # '5e-13'
                    key = f"{l_val}_{turb}"
                    clean_images[key] = img_name
                    print(f"Added clean image mapping: {key} -> {img_name}")

        # Iterate over turbulence images
        for img_name in os.listdir(data_dir):
            if img_name.endswith('.png'):
                parts = img_name.split('_')
                if len(parts) >= 3:
                    l_val = parts[0]  # 'l=1.0'
                    turb = parts[2].split('.')[0]  # '5e-13'
                    key = f"{l_val}_{turb}"
                    
                    if key in clean_images:
                        clean_img_name = clean_images[key]
                        self.image_pairs.append({
                            'distorted': os.path.join(data_dir, img_name),
                            'clean': os.path.join(clean_dir, clean_img_name)
                        })
                    else:
                        print(f"Warning: No matching clean image for {key}")
        
        print(f"\nFound {len(self.image_pairs)} image pairs")
        
        if len(self.image_pairs) > 0:
            print("\nFirst few pairs:")
            for i in range(min(3, len(self.image_pairs))):
                print(f"Pair {i+1}:")
                print(f"  Distorted: {self.image_pairs[i]['distorted']}")
                print(f"  Clean: {self.image_pairs[i]['clean']}")
    
    def __len__(self):
        return len(self.image_pairs)
    
    def __getitem__(self, idx):
        image_pair = self.image_pairs[idx]
        distorted = Image.open(image_pair['distorted'])
        clean = Image.open(image_pair['clean'])
        
        if self.transform:
            distorted = self.transform(distorted)
            clean = self.transform(clean)
        
        return distorted, clean
    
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
    metrics = defaultdict(list)
    
    with torch.no_grad():
        for distorted, clean in val_loader:
            distorted, clean = distorted.to(device), clean.to(device)
            outputs = model(distorted)
            
            # Calculate multiple metrics
            loss = criterion(outputs, clean).item()
            psnr = calculate_psnr(outputs, clean).item()
            ssim = calculate_ssim(outputs, clean).item()
            mse = F.mse_loss(outputs, clean).item()
            mae = F.l1_loss(outputs, clean).item()
            
            # Record metrics
            metrics['loss'].append(loss)
            metrics['psnr'].append(psnr)
            metrics['ssim'].append(ssim)
            metrics['mse'].append(mse)
            metrics['mae'].append(mae)
    
    # Return averages across all samples
    return {
        'loss': np.mean(metrics['loss']),
        'psnr': np.mean(metrics['psnr']),
        'ssim': np.mean(metrics['ssim']),
        'mse': np.mean(metrics['mse']),
        'mae': np.mean(metrics['mae'])
    }

def train_model(train_dir, val_dir, clean_dir, save_dir, pretrained_path=None, num_epochs=50):
    """
    Main training function with transfer learning support.
    Args:
        train_dir: training data directory
        val_dir: validation data directory
        clean_dir: clean images directory
        save_dir: directory to save results
        pretrained_path: path to pretrained model for transfer learning
        num_epochs: number of training epochs
    """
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
    
    # Create datasets and data loaders
    train_dataset = TurbulenceDataset(train_dir, clean_dir, transform)
    val_dataset = TurbulenceDataset(val_dir, clean_dir, transform)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    # Check pretrained model configuration (if available)
    if pretrained_path:
        print("\nChecking pretrained model configuration...")
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        print("\nPretrained model layers configuration:")
        for key, value in checkpoint['model_state_dict'].items():
            if 'encoder.0' in key:
                print(f"{key}: {value.shape}")
        print("\n")
        
        # Get feature configuration from pretrained model
        first_layer_shape = next(v.shape for k, v in checkpoint['model_state_dict'].items() 
                               if 'encoder.0.conv1.weight' in k)
        initial_features = first_layer_shape[0]
        features = [initial_features, initial_features*2, initial_features*4, initial_features*8]
        print(f"Using features configuration: {features}")
    else:
        features = [32, 64, 128, 256]  # Default configuration
    
    # Initialize model
    model = ResAttUNet(in_channels=1, out_channels=1, features=features)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    
    # Load pretrained weights (if available)
    if pretrained_path:
        print(f"\nLoading pretrained model from {pretrained_path}")
        if isinstance(model, nn.DataParallel):
            model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint['model_state_dict'])
        print("Pretrained model loaded successfully")
    
    model = model.to(device)
    print("Model initialized")
    
    # Define loss function and optimizer
    criterion = AdaptiveMixedLoss()
    initial_lr = 0.0001 if pretrained_path else 0.0002
    optimizer = torch.optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='max',
        factor=0.5,
        patience=5,
        verbose=True,
        min_lr=1e-6
    )
    
    # Add early stopping
    early_stopping = EarlyStopping(patience=8, min_delta=0.1, mode='max')
    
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
        epoch_metrics = {
            'loss': [], 'psnr': [], 'ssim': [], 'mse': [], 'mae': []
        }
        
        for batch_idx, (distorted, clean) in enumerate(train_loader):
            distorted, clean = distorted.to(device), clean.to(device)
            
            optimizer.zero_grad()
            outputs = model(distorted)
            
            loss = criterion(outputs, clean)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            with torch.no_grad():
                psnr = calculate_psnr(outputs, clean)
                ssim = calculate_ssim(outputs, clean)
                mse = F.mse_loss(outputs, clean)
                mae = F.l1_loss(outputs, clean)
            
            # Record batch metrics
            epoch_metrics['loss'].append(loss.item())
            epoch_metrics['psnr'].append(psnr.item())
            epoch_metrics['ssim'].append(ssim.item())
            epoch_metrics['mse'].append(mse.item())
            epoch_metrics['mae'].append(mae.item())
            
            if batch_idx % 50 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}] "
                      f"Batch [{batch_idx+1}/{len(train_loader)}] "
                      f"Loss: {loss.item():.6f} "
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
        current_lr = optimizer.param_groups[0]['lr']
        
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
                'metrics': metrics
            }, save_path)
            
            print(f"\nSaved best model with validation PSNR: {best_val_psnr:.2f}")
        
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"Learning Rate: {current_lr:.2e}")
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
        'total_time': monitor.get_total_time()
    }
    
    print(f"\nTraining Finished!")
    print(f"Best validation PSNR: {best_val_psnr:.2f}")
    print(f"Total training time: {final_metrics['total_time']:.2f} hours")
    
    return model, metrics

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Training script for mixed turbulence dataset")
    parser.add_argument("--save_dir", type=str, default="./checkpoints/result",
                        help="Directory to save results")
    parser.add_argument("--train_dir", type=str, default="./data/train",
                        help="Training data directory")
    parser.add_argument("--val_dir", type=str, default="./data/val",
                        help="Validation data directory")
    parser.add_argument("--clean_dir", type=str, default="./data/clean",
                        help="Clean images directory")
    parser.add_argument("--pretrained_path", type=str, default=None,
                        help="Path to pretrained model for transfer learning")
    parser.add_argument("--num_epochs", type=int, default=50,
                        help="Number of training epochs")
    args = parser.parse_args()
    
    model, metrics = train_model(args.train_dir, args.val_dir, args.clean_dir, args.save_dir, 
                                 pretrained_path=args.pretrained_path, num_epochs=args.num_epochs)
