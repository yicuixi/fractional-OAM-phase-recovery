import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import re
import numpy as np
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from datetime import datetime
from time import time
import random

class SimpleOAMAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // 4),
            nn.BatchNorm1d(channels // 4),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 4, channels),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c = x.size()[:2]
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class OAMDataAugmentation:
    """Class for generating augmented data and saving to disk"""
    def __init__(self):
        self.noise_levels = [0.02, 0.03, 0.04]
        self.rotate_angles = [-3, -2, -1, 1, 2, 3]
        self.brightness_factors = [0.9, 0.95, 1.05, 1.1]
    
    def generate_augmented_images(self, image_path, save_dir, num_copies=5):
        """Generate multiple augmented versions for each image and save"""
        img = Image.open(image_path).convert('L')
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        
        for i in range(num_copies):
            # Convert to tensor for processing
            img_tensor = transforms.ToTensor()(img)
            
            # Randomly apply augmentations
            # 1. Add noise
            noise_level = random.choice(self.noise_levels)
            noise = torch.randn_like(img_tensor) * noise_level
            img_tensor = torch.clamp(img_tensor + noise, 0, 1)
           
            # 2. Rotation
            angle = random.choice(self.rotate_angles)
            img_pil = transforms.ToPILImage()(img_tensor)
            img_pil = transforms.functional.rotate(img_pil, angle)

            # 3. Adjust brightness
            brightness = random.choice(self.brightness_factors)
            img_tensor = transforms.ToTensor()(img_pil) * brightness
            img_tensor = torch.clamp(img_tensor, 0, 1)
            
            # Save augmented image
            aug_img = transforms.ToPILImage()(img_tensor)
            save_path = os.path.join(save_dir, f"{base_name}_aug{i}.png")
            aug_img.save(save_path)

class OAMDataset(Dataset):
    def __init__(self, data_dir, transform=None, use_augmentation=False):
        self.transform = transform  # Base transform
        self.use_augmentation = use_augmentation  # Whether to use online augmentation
        self.images = []
        self.labels = []
        
        for img_name in os.listdir(data_dir):
            if img_name.endswith('.png') and 'l=' in img_name:
                l_match = re.search(r'l=(\d+\.\d+)', img_name)
                if l_match:
                    l_value = float(l_match.group(1))
                    label = int(round((l_value - 1.00) * 100))
                    self.images.append(os.path.join(data_dir, img_name))
                    self.labels.append(label)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert('L')
        
        if self.transform:
            image = self.transform(image)  # Apply base transform
        
        return image, label

class OAMClassifier(nn.Module):
    def __init__(self, num_classes=10):
        super(OAMClassifier, self).__init__()
        
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        #self.ca1 = SimpleOAMAttention(128)
        
        self.block2 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.ca2 = SimpleOAMAttention(512)
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        #x = self.ca1(x)
        x = self.block2(x)
        x = self.ca2(x)
        x = self.classifier(x)
        return x

def generate_augmented_dataset(source_dir, target_dir, num_copies=5):
    """Generate augmented data for the entire dataset"""
    os.makedirs(target_dir, exist_ok=True)
    augmentor = OAMDataAugmentation()
    
    # Copy original data
    for img_name in os.listdir(source_dir):
        if img_name.endswith('.png'):
            src_path = os.path.join(source_dir, img_name)
            dst_path = os.path.join(target_dir, img_name)
            Image.open(src_path).save(dst_path)
    
    # Generate augmented data
    for img_name in tqdm(os.listdir(source_dir), desc="Generating augmented images"):
        if img_name.endswith('.png'):
            src_path = os.path.join(source_dir, img_name)
            augmentor.generate_augmented_images(src_path, target_dir, num_copies)

def run_single_experiment(seed, config):
    """Run a single experiment"""
    setup_seed(seed)
    start_time = time()
    
    # Initialize save directory
    current_date = datetime.now().strftime("%Y%m%d")
    save_dir = os.path.join(config['base_save_dir'], f"results{current_date}_seed{seed}")
    os.makedirs(save_dir, exist_ok=True)

    transform_train = transforms.Compose([
        transforms.Resize((256, 256)),
        #transforms.RandomRotation(3),  # Reduced rotation angle to maintain feature stability
        #transforms.ColorJitter(brightness=0.1),  # Slight brightness adjustment
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # Prepare datasets and loaders
    train_dataset = OAMDataset(config['train_dir'], transform=transform_train)
    val_dataset = OAMDataset(config['val_dir'], transform=config['transform'])
    test_dataset = OAMDataset(config['test_dir'], transform=config['transform'])
    
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=2)
    
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = OAMClassifier().to(device)

     # Transfer learning setup
    if config.get('use_transfer', False):
        print("Loading pretrained model for transfer learning...")
        # Modified way to load pretrained model
        pretrained_dict = torch.load(config['pretrained_path'], weights_only=True)['model_state_dict']
        model_dict = model.state_dict()
        
        # Filter mismatched weights
        pretrained_dict = {k: v for k, v in pretrained_dict.items() 
                          if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        
        # Freeze feature extraction layers
        for param in model.block1.parameters():
            param.requires_grad = False
        for param in model.block2.parameters():
            param.requires_grad = False
            
        # Set different learning rates for different layers
        optimizer = optim.AdamW([
            {'params': model.block1.parameters(), 'lr': config['lr'] * 0.01},
            {'params': model.block2.parameters(), 'lr': config['lr'] * 0.01},
            {'params': model.ca2.parameters(), 'lr': config['lr']},
            {'params': model.classifier.parameters(), 'lr': config['lr']}
        ], weight_decay=config['weight_decay'])
    else:
        optimizer = optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=2,
        eta_min=1e-6
    )
    
    # Modified early stopping parameters
    best_val_acc = 0
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 40  # Increased early stopping patience
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    for epoch in range(config['num_epochs']):  # config['num_epochs'] = 200
        # Training and validation
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        
        scheduler.step()
        
        # Early stopping check
        if val_loss < best_val_loss - 0.0003:  # Can lower this threshold, e.g. to 0.0003
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f'Early stopping triggered at epoch {epoch+1}')
            break
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # Only save necessary state
            save_dict = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_acc': best_val_acc
            }
            torch.save(save_dict, os.path.join(save_dir, f'best_model_{current_date}.pth'))
        
        # Record history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch+1}/{config['num_epochs']}")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
    
    # Test evaluation
    best_model = torch.load(os.path.join(save_dir, f'best_model_{current_date}.pth'), weights_only=True)
    model.load_state_dict(best_model['model_state_dict'])
    test_loss, test_acc, all_preds, all_labels = evaluate(model, test_loader, criterion, device)
    
    # Save results
    save_results(history, all_preds, all_labels, test_acc, save_dir, current_date, time() - start_time)
    
    return {
        'seed': seed,
        'test_acc': test_acc,
        'best_val_acc': best_val_acc,
        'training_time': time() - start_time
    }

def main():
    # 1. Base configuration
    base_config = {
        'base_save_dir': "data/split_data0.01/result/denoised",
        'train_dir': "data/split_data0.01/result/denoised/split_dataset/train",
        'val_dir': "data/split_data0.01/result/denoised/split_dataset/val",
        'test_dir': "data/split_data0.01/result/denoised/split_dataset/test",
        'transform': transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ]),
        'num_epochs': 200,
        'lr': 0.0002,
        'weight_decay': 5e-4
    }

    # 2. Training scenario selection
    print("Please select a training scenario:")
    print("1. Direct training (original dataset)")
    print("2. Train after data augmentation (generate 5x data)")
    print("3. Transfer learning from 0.1 dataset")
    choice = input("Enter your choice (1-3): ")

    if choice == '1':
        # Direct training
        print("Starting direct training...")
        run_single_experiment(42, base_config)

    elif choice == '2':
        # Data augmentation training
        print("Starting augmented dataset generation...")
        aug_train_dir = os.path.join(base_config['base_save_dir'], 'augmented_train')
        generate_augmented_dataset(base_config['train_dir'], aug_train_dir, num_copies=5)
        
        # Update configuration
        aug_config = base_config.copy()
        aug_config['train_dir'] = aug_train_dir
        
        list = [3579]
        print("Starting training on augmented dataset...")
        for i in list:
            print(f"seed = {i}")
            run_single_experiment(i, aug_config)

    elif choice == '3':
        2# Transfer learning
        print("Starting transfer learning...")
        transfer_config = base_config.copy()
        transfer_config.update({
            'use_transfer': True,
            'pretrained_path': './models/pretrained_0.1.pth',
            'lr': 0.0001  # Lower learning rate
        })
        run_single_experiment(42, transfer_config)

    else:
        print("Invalid choice!")

def train_epoch(model, loader, criterion, optimizer, device):
    """Train one epoch"""
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    for inputs, labels in tqdm(loader, desc='Training'):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        
        # Add gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    return total_loss / len(loader), 100. * correct / total

def evaluate(model, loader, criterion, device):
   """Evaluate model"""
   model.eval()
   total_loss, correct, total = 0, 0, 0
   all_preds, all_labels = [], []
   
   with torch.no_grad():
       for inputs, labels in loader:
           inputs, labels = inputs.to(device), labels.to(device)
           outputs = model(inputs)
           loss = criterion(outputs, labels)
           
           total_loss += loss.item()
           _, predicted = outputs.max(1)
           total += labels.size(0)
           correct += predicted.eq(labels).sum().item()
           
           all_preds.extend(predicted.cpu().numpy())
           all_labels.extend(labels.cpu().numpy())
   
   return total_loss / len(loader), 100. * correct / total, all_preds, all_labels

def save_results(history, all_preds, all_labels, test_acc, save_dir, current_date, total_time):
   """Save experiment results"""
   # Save training history
   pd.DataFrame(history).to_excel(os.path.join(save_dir, f'training_history_{current_date}.xlsx'), index=False)
   
   # Plot confusion matrix
   plt.figure(figsize=(12, 10))
   sns.heatmap(confusion_matrix(all_labels, all_preds), 
               annot=True, fmt='d', cmap='Blues',
               xticklabels=[f'{1.0+i*0.01:.2f}' for i in range(10)],
               yticklabels=[f'{1.0+i*0.01:.2f}' for i in range(10)])
   plt.title(f'Confusion Matrix (Test Acc: {test_acc:.2f}%)')
   plt.ylabel('True Label')
   plt.xlabel('Predicted Label')
   plt.savefig(os.path.join(save_dir, f'confusion_matrix_{current_date}.png'))
   plt.close()
   
   # Plot training curves
   plt.figure(figsize=(12, 4))
   plt.subplot(1, 2, 1)
   plt.plot(history['train_loss'], label='Train')
   plt.plot(history['val_loss'], label='Validation')
   plt.title('Loss Curves')
   plt.xlabel('Epoch')
   plt.ylabel('Loss')
   plt.legend()
   
   plt.subplot(1, 2, 2)
   plt.plot(history['train_acc'], label='Train')
   plt.plot(history['val_acc'], label='Validation')
   plt.title('Accuracy Curves')
   plt.xlabel('Epoch')
   plt.ylabel('Accuracy (%)')
   plt.legend()
   
   plt.tight_layout()
   plt.savefig(os.path.join(save_dir, f'training_curves_{current_date}.png'))
   plt.close()

def setup_seed(seed):
   """Set random seed"""
   torch.manual_seed(seed)
   torch.cuda.manual_seed_all(seed)
   np.random.seed(seed)
   random.seed(seed)
   torch.backends.cudnn.deterministic = True
   torch.backends.cudnn.benchmark = False

if __name__ == "__main__":
   main()
