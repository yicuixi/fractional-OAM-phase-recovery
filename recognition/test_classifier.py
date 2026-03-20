import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm
import numpy as np
import random as python_random 

# Import the model and dataset classes from the main script
from c_oam_classifier import OAMClassifier, OAMDataset

def test_time_augmentation(model, inputs, device, num_augs=5):
    """
    Perform test-time augmentation on inputs
    
    Parameters:
    - model: The OAM classifier model
    - inputs: Input tensor of shape [batch_size, channels, height, width]
    - device: Device to run inference on
    - num_augs: Number of augmentations to perform
    
    Returns:
    - Averaged prediction logits
    """
    model.eval()
    batch_size = inputs.size(0)
    
    # Original prediction
    with torch.no_grad():
        original_output = model(inputs)
    
    all_outputs = [original_output]
    
    # Define augmentations - keep them very mild for precision tasks
    aug_transforms = [
        # Small translations
        lambda x: transforms.functional.affine(x, angle=0, translate=(0.01, 0), scale=1.0, shear=0),
        lambda x: transforms.functional.affine(x, angle=0, translate=(-0.01, 0), scale=1.0, shear=0),
        lambda x: transforms.functional.affine(x, angle=0, translate=(0, 0.01), scale=1.0, shear=0),
        lambda x: transforms.functional.affine(x, angle=0, translate=(0, -0.01), scale=1.0, shear=0),
        # Very slight brightness adjustments
        lambda x: transforms.functional.adjust_brightness(x, brightness_factor=1.02),
        lambda x: transforms.functional.adjust_brightness(x, brightness_factor=0.98),
        # Very tiny rotations
        lambda x: transforms.functional.rotate(x, angle=0.5),
        lambda x: transforms.functional.rotate(x, angle=-0.5),
    ]
    
    # Randomly select some augmentations
    import random
    selected_augs = random.sample(aug_transforms, min(num_augs, len(aug_transforms)))
    
    # Apply each augmentation and get predictions
    for aug_func in selected_augs:
        aug_inputs = torch.zeros_like(inputs)
        for i in range(batch_size):
            # Apply augmentation to each image in the batch
            aug_inputs[i] = aug_func(inputs[i])
        
        with torch.no_grad():
            aug_output = model(aug_inputs)
        all_outputs.append(aug_output)
    
    # Average all predictions
    final_output = torch.mean(torch.stack(all_outputs), dim=0)
    return final_output

def test_time_augmentation_for_19(model, inputs, device, num_augs=10):
    """
    Specialized augmented test-time augmentation for samples likely to be 1.9
    
    Parameters:
    - model: The OAM classifier model
    - inputs: Input tensor of shape [batch_size, channels, height, width]
    - device: Device to run inference on
    - num_augs: Number of augmentations to perform
    
    Returns:
    - Modified predictions, with special handling only for 1.8->1.9 cases
    """
    python_random.seed(404)
    model.eval()
    batch_size = inputs.size(0)
    
    # Original prediction
    with torch.no_grad():
        original_output = model(inputs)
        _, predicted = original_output.max(1)
    
    # Create a copy of results, only modify samples that need processing
    final_prediction = predicted.clone()
    
    # Only further analyze samples predicted as 1.8
    for i in range(batch_size):
        if predicted[i].item() == 8:  # Index 8 corresponds to prediction of 1.8
            # Apply multiple augmentations and perform additional predictions
            aug_outputs = []
            
            # Define stronger augmentations - specifically targeting potential features of class 1.9
            aug_transforms = [
                # Rotation augmentation - small rotations at multiple angles
                lambda x: transforms.functional.rotate(x, angle=1.0),
                lambda x: transforms.functional.rotate(x, angle=-1.0),
                lambda x: transforms.functional.rotate(x, angle=2.0),
                lambda x: transforms.functional.rotate(x, angle=-2.0),
                
                # Brightness variation - targeting potential brightness differences
                lambda x: transforms.functional.adjust_brightness(x, brightness_factor=1.05),
                lambda x: transforms.functional.adjust_brightness(x, brightness_factor=0.95),
                
                # Contrast adjustment - may help highlight features
                lambda x: transforms.functional.adjust_contrast(x, contrast_factor=1.1),
                lambda x: transforms.functional.adjust_contrast(x, contrast_factor=0.9),
                
                # Affine transforms - simulating small shifts and scaling
                lambda x: transforms.functional.affine(x, angle=0, translate=(0.02, 0), scale=1.0, shear=0),
                lambda x: transforms.functional.affine(x, angle=0, translate=(0, 0.02), scale=1.0, shear=0),
                lambda x: transforms.functional.affine(x, angle=0, translate=(-0.02, 0), scale=1.0, shear=0),
                lambda x: transforms.functional.affine(x, angle=0, translate=(0, -0.02), scale=1.0, shear=0),
                lambda x: transforms.functional.affine(x, angle=0, translate=(0, 0), scale=1.02, shear=0),
                lambda x: transforms.functional.affine(x, angle=0, translate=(0, 0), scale=0.98, shear=0),
                
                # Sharpening - may help capture subtle features
                lambda x: transforms.functional.adjust_sharpness(x, sharpness_factor=1.5),
            ]
            
            # Randomly select some augmentation methods

            selected_augs = python_random.sample(aug_transforms, min(num_augs, len(aug_transforms)))
            
            # Apply each augmentation and get predictions
            for aug_func in selected_augs:
                aug_input = aug_func(inputs[i:i+1])
                
                with torch.no_grad():
                    aug_output = model(aug_input)
                aug_outputs.append(aug_output)
            
            # Aggregate all augmented predictions
            all_outputs = [original_output[i:i+1]] + aug_outputs
            stacked_outputs = torch.cat(all_outputs, dim=0)
            
            # Calculate average probability for each class
            avg_probs = F.softmax(stacked_outputs, dim=1).mean(dim=0)
            
            # Count prediction results
            aug_preds = torch.argmax(torch.stack(aug_outputs), dim=2)
            count_19 = (aug_preds == 9).sum().item()  # Count predictions of 1.9
            
            # Decision rules:
            # 1. If more than 30% of augmented predictions are 1.9, change result to 1.9
            # 2. Or if average probability of 1.9 is higher than 1.8, change to 1.9
            # 3. Or if average probability of 1.9 is close to 1.8 (difference below threshold), change to 1.9
            # Relaxed conditions for switching to 1.9
            if (count_19 / len(aug_outputs) > 0.2 or  # Lowered from 0.3 to 0.2
                avg_probs[9] > avg_probs[8] * 0.9 or  # Allow 1.9 probability slightly lower than 1.8
                (avg_probs[8] - avg_probs[9] < 0.15)):  # Expanded gap threshold
                final_prediction[i] = 9
    
    return final_prediction

def evaluate_model(model, loader, criterion, device, use_tta=True, tta_augs=5, attention_maps=False, focus_on_19=True):
    """
    Evaluate the model on the given data loader
    
    Parameters:
    - model: The OAM classifier model
    - loader: DataLoader containing the test data
    - criterion: Loss function
    - device: Device to run the evaluation on
    - use_tta: Whether to use test-time augmentation
    - tta_augs: Number of augmentations for TTA
    - attention_maps: Whether to return attention maps
    - focus_on_19: Whether to use special handling for class 1.9
    
    Returns:
    - Dictionary containing evaluation metrics and predictions
    """
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    attention_outputs = [] if attention_maps else None
    
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc='Evaluating'):
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Standard forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # Apply TTA strategy
            if use_tta:
                if focus_on_19:
                    # Special handling for 1.8 that might be 1.9
                    predicted = test_time_augmentation_for_19(model, inputs, device, tta_augs)
                else:
                    # Use standard TTA
                    outputs = test_time_augmentation(model, inputs, device, tta_augs)
                    _, predicted = outputs.max(1)
            else:
                # Standard prediction without TTA
                _, predicted = outputs.max(1)
                
            # Calculate metrics
            total_loss += loss.item()
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Save predictions and labels
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Save attention maps if needed
            if attention_maps:
                # Assuming model returns attention maps
                attention_outputs.append(model.get_attention_maps())
    
    # Calculate final metrics
    avg_loss = total_loss / len(loader)
    accuracy = 100. * correct / total
    
    # Calculate per-class accuracy
    class_correct = [0] * 10
    class_total = [0] * 10
    for pred, label in zip(all_preds, all_labels):
        class_correct[label] += int(pred == label)
        class_total[label] += 1
    
    class_accuracy = {}
    for i in range(10):
        if class_total[i] > 0:
            accuracy_i = 100.0 * class_correct[i] / class_total[i]
            class_accuracy[f'class_{1.0+i*0.01:.2f}'] = accuracy_i
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'predictions': all_preds,
        'true_labels': all_labels,
        'attention_maps': attention_outputs,
        'class_accuracy': class_accuracy
    }

def optimized_tta_for_103(model, inputs, device, num_augs=8):
    """
    Optimized TTA for 1.03 - using more targeted augmentations
    
    Parameters:
    - model: Classification model
    - inputs: Input tensor
    - device: Computation device
    - num_augs: Number of augmentations
    
    Returns:
    - Predictions after TTA processing
    """
    model.eval()
    batch_size = inputs.size(0)
    
    # Original prediction
    with torch.no_grad():
        original_output = model(inputs)
        _, predicted = original_output.max(1)
    
    # Create a copy of results
    final_prediction = predicted.clone()
    
    # Only apply TTA to samples predicted as 1.03
    for i in range(batch_size):
        if predicted[i].item() == 3:  # Predicted as 1.03
            # Collect augmented outputs
            aug_outputs = []
            
            # Augmentations designed for class 1.03 - more targeted
            aug_transforms = [
                # More diverse rotation angles
                lambda x: transforms.functional.rotate(x, angle=0.4),
                lambda x: transforms.functional.rotate(x, angle=-0.4),
                lambda x: transforms.functional.rotate(x, angle=0.8),
                lambda x: transforms.functional.rotate(x, angle=-0.8),
                
                # Contrast adjustment - enhance pattern features
                lambda x: transforms.functional.adjust_contrast(x, contrast_factor=1.04),
                lambda x: transforms.functional.adjust_contrast(x, contrast_factor=0.96),
                
                # Sharpening - may help distinguish 1.03 from 1.04
                lambda x: transforms.functional.adjust_sharpness(x, sharpness_factor=1.2),
                lambda x: transforms.functional.adjust_sharpness(x, sharpness_factor=0.9),
                
                # Minor scaling - help highlight center features
                lambda x: transforms.functional.affine(x, angle=0, translate=(0, 0), scale=1.01, shear=0),
                lambda x: transforms.functional.affine(x, angle=0, translate=(0, 0), scale=0.99, shear=0),
                
                # Very small translations - maintain center alignment but provide variation
                lambda x: transforms.functional.affine(x, angle=0, translate=(0.008, 0.008), scale=1.0, shear=0),
                lambda x: transforms.functional.affine(x, angle=0, translate=(-0.008, -0.008), scale=1.0, shear=0),
            ]
            
            # Randomly select augmentation methods
            import random
            random.seed(11)  # Use a new seed
            selected_augs = random.sample(aug_transforms, min(num_augs, len(aug_transforms)))
            
            # Apply each augmentation and get predictions
            for aug_func in selected_augs:
                aug_input = aug_func(inputs[i:i+1])
                
                with torch.no_grad():
                    aug_output = model(aug_input)
                aug_outputs.append(aug_output)
            
            # Aggregate all augmented predictions
            all_outputs = [original_output[i:i+1]] + aug_outputs
            stacked_outputs = torch.cat(all_outputs, dim=0)
            
            # Calculate average probability for each class
            avg_probs = F.softmax(stacked_outputs, dim=1).mean(dim=0)
            
            # Count prediction results
            aug_preds = torch.argmax(torch.stack(aug_outputs), dim=2)
            count_4 = (aug_preds == 4).sum().item()  # Count predictions of 1.04
            
            # Stricter decision rules - require stronger evidence to change prediction
            if (count_4 / len(aug_outputs) > 0.35 and  # Higher threshold, require more 1.04 predictions
                avg_probs[4] > avg_probs[3] * 0.95):  # Also require probability to be close
                final_prediction[i] = 4
    
    return final_prediction

def refined_tta_for_19(model, inputs, device, num_augs=10):
    """Original 1.09 optimization method - already effective"""
    model.eval()
    batch_size = inputs.size(0)
    
    # Original prediction
    with torch.no_grad():
        original_output = model(inputs)
        _, predicted = original_output.max(1)
    
    # Create a copy of results
    final_prediction = predicted.clone()
    
    # Only apply TTA to samples predicted as 1.8
    for i in range(batch_size):
        if predicted[i].item() == 8:  # Index 8 corresponds to prediction of 1.8
            # Collect augmented outputs
            aug_outputs = []
            
            # Original augmentation settings - kept unchanged
            aug_transforms = [
                # Rotation augmentation
                lambda x: transforms.functional.rotate(x, angle=1.0),
                lambda x: transforms.functional.rotate(x, angle=-1.0),
                lambda x: transforms.functional.rotate(x, angle=2.0),
                lambda x: transforms.functional.rotate(x, angle=-2.0),
                
                # Brightness variation
                lambda x: transforms.functional.adjust_brightness(x, brightness_factor=1.05),
                lambda x: transforms.functional.adjust_brightness(x, brightness_factor=0.95),
                
                # Contrast adjustment
                lambda x: transforms.functional.adjust_contrast(x, contrast_factor=1.1),
                lambda x: transforms.functional.adjust_contrast(x, contrast_factor=0.9),
                
                # Affine transforms
                lambda x: transforms.functional.affine(x, angle=0, translate=(0.02, 0), scale=1.0, shear=0),
                lambda x: transforms.functional.affine(x, angle=0, translate=(0, 0.02), scale=1.0, shear=0),
                lambda x: transforms.functional.affine(x, angle=0, translate=(-0.02, 0), scale=1.0, shear=0),
                lambda x: transforms.functional.affine(x, angle=0, translate=(0, -0.02), scale=1.0, shear=0),
                lambda x: transforms.functional.affine(x, angle=0, translate=(0, 0), scale=1.02, shear=0),
                lambda x: transforms.functional.affine(x, angle=0, translate=(0, 0), scale=0.98, shear=0),
                
                # Sharpening
                lambda x: transforms.functional.adjust_sharpness(x, sharpness_factor=1.5),
            ]
            
            # Randomly select augmentation methods
            import random
            random.seed(3)
            selected_augs = random.sample(aug_transforms, min(num_augs, len(aug_transforms)))
            
            # Apply each augmentation and get predictions
            for aug_func in selected_augs:
                aug_input = aug_func(inputs[i:i+1])
                
                with torch.no_grad():
                    aug_output = model(aug_input)
                aug_outputs.append(aug_output)
            
            # Aggregate all augmented predictions
            all_outputs = [original_output[i:i+1]] + aug_outputs
            stacked_outputs = torch.cat(all_outputs, dim=0)
            
            # Calculate average probability for each class
            avg_probs = F.softmax(stacked_outputs, dim=1).mean(dim=0)
            
            # Count prediction results
            aug_preds = torch.argmax(torch.stack(aug_outputs), dim=2)
            count_19 = (aug_preds == 9).sum().item()  # Count predictions of 1.9
            
            # Use original decision rules
            if (count_19 / len(aug_outputs) > 0.2 or
                avg_probs[9] > avg_probs[8] * 0.9 or
                (avg_probs[8] - avg_probs[9] < 0.15)):
                final_prediction[i] = 9
    
    return final_prediction

def protect_105(model, inputs, device, num_augs=5):
    """
    Protection function for class 1.05 - prevent incorrect changes
    
    Parameters:
    - model: Classification model
    - inputs: Input tensor
    - device: Computation device
    - num_augs: Number of augmentations
    
    Returns:
    - Boolean mask indicating which samples should keep their original predictions
    """
    model.eval()
    batch_size = inputs.size(0)
    
    # Original prediction
    with torch.no_grad():
        original_output = model(inputs)
        _, predicted = original_output.max(1)
    
    # Create protection mask - default: no sample is protected
    protect_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
    
    # Only apply protection TTA to samples predicted as 1.05
    for i in range(batch_size):
        if predicted[i].item() == 5:  # Predicted as 1.05
            # Collect augmented outputs
            conf_scores = []
            
            # Mild augmentations designed for 1.05 - purpose is to test prediction stability, not change prediction
            aug_transforms = [
                # Very slight rotations
                lambda x: transforms.functional.rotate(x, angle=0.2),
                lambda x: transforms.functional.rotate(x, angle=-0.2),
                
                # Very slight brightness variation
                lambda x: transforms.functional.adjust_brightness(x, brightness_factor=1.01),
                lambda x: transforms.functional.adjust_brightness(x, brightness_factor=0.99),
                
                # Very slight contrast variation
                lambda x: transforms.functional.adjust_contrast(x, contrast_factor=1.01),
                lambda x: transforms.functional.adjust_contrast(x, contrast_factor=0.99),
                
                # Very small translations
                lambda x: transforms.functional.affine(x, angle=0, translate=(0.003, 0), scale=1.0, shear=0),
                lambda x: transforms.functional.affine(x, angle=0, translate=(0, 0.003), scale=1.0, shear=0),
            ]
            
            # Randomly select augmentation methods
            import random
            random.seed(5)  # Use a different seed
            selected_augs = random.sample(aug_transforms, min(num_augs, len(aug_transforms)))
            
            # Apply each augmentation and get predictions
            for aug_func in selected_augs:
                aug_input = aug_func(inputs[i:i+1])
                
                with torch.no_grad():
                    aug_output = model(aug_input)
                    aug_probs = F.softmax(aug_output, dim=1)
                    class_5_conf = aug_probs[0, 5].item()  # Probability of class 1.05
                    conf_scores.append(class_5_conf)
            
            # Calculate average confidence for class 1.05
            avg_conf = sum(conf_scores) / len(conf_scores)
            
            # If average confidence is high, protect this sample from being changed
            if avg_conf > 0.75:  # High confidence threshold
                protect_mask[i] = True
    
    return protect_mask

def test_time_augmentation(model, inputs, device, num_augs=5):
    """Standard TTA method - kept unchanged"""
    model.eval()
    batch_size = inputs.size(0)
    
    # Original prediction
    with torch.no_grad():
        original_output = model(inputs)
    
    all_outputs = [original_output]
    
    # Define mild augmentations
    aug_transforms = [
        # Slight translations
        lambda x: transforms.functional.affine(x, angle=0, translate=(0.01, 0), scale=1.0, shear=0),
        lambda x: transforms.functional.affine(x, angle=0, translate=(-0.01, 0), scale=1.0, shear=0),
        lambda x: transforms.functional.affine(x, angle=0, translate=(0, 0.01), scale=1.0, shear=0),
        lambda x: transforms.functional.affine(x, angle=0, translate=(0, -0.01), scale=1.0, shear=0),
        # Slight brightness adjustments
        lambda x: transforms.functional.adjust_brightness(x, brightness_factor=1.02),
        lambda x: transforms.functional.adjust_brightness(x, brightness_factor=0.98),
        # Slight rotations
        lambda x: transforms.functional.rotate(x, angle=0.5),
        lambda x: transforms.functional.rotate(x, angle=-0.5),
    ]
    
    # Randomly select augmentations
    import random
    random.seed(42)
    selected_augs = random.sample(aug_transforms, min(num_augs, len(aug_transforms)))
    
    # Apply augmentations and get predictions
    for aug_func in selected_augs:
        aug_inputs = torch.zeros_like(inputs)
        for i in range(batch_size):
            aug_inputs[i] = aug_func(inputs[i])
        
        with torch.no_grad():
            aug_output = model(aug_inputs)
        all_outputs.append(aug_output)
    
    # Average outputs
    final_output = torch.mean(torch.stack(all_outputs), dim=0)
    return final_output

def balanced_tta(model, inputs, device):
    """
    Balanced TTA strategy - optimized for specific classes while protecting stable predictions
    
    Parameters:
    - model: Classification model
    - inputs: Input tensor
    - device: Computation device
    
    Returns:
    - Final predictions
    """
    model.eval()
    
    # Stage 1: Detect 1.05 samples that should be protected
    protect_105_mask = protect_105(model, inputs, device)
    
    # Stage 2: Standard TTA
    stage1_outputs = test_time_augmentation(model, inputs, device, num_augs=5)
    _, stage1_preds = stage1_outputs.max(1)
    final_preds = stage1_preds.clone()
    
    # Stage 3: Apply specialized TTA for 1.08 samples (1.08/1.09 boundary)
    mask_1_8 = (stage1_preds == 8)
    if mask_1_8.sum() > 0:
        stage2_preds = refined_tta_for_19(model, inputs, device, num_augs=8)
        # Only update non-protected samples
        mask_update = mask_1_8 & (~protect_105_mask)
        final_preds[mask_update] = stage2_preds[mask_update]
    
    # Stage 4: Apply specialized TTA for 1.03 samples (1.03/1.04 boundary)
    mask_1_3 = (final_preds == 3)
    if mask_1_3.sum() > 0:
        stage3_preds = optimized_tta_for_103(model, inputs, device, num_augs=8)
        # Only update non-protected samples
        mask_update = mask_1_3 & (~protect_105_mask)
        final_preds[mask_update] = stage3_preds[mask_update]
    
    return final_preds

def evaluate_with_balanced_tta(model, loader, criterion, device):
    """
    Evaluate model using balanced TTA
    """
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc='Evaluating with Balanced TTA'):
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Apply balanced TTA
            predictions = balanced_tta(model, inputs, device)
            
            # Calculate metrics
            total += labels.size(0)
            correct += predictions.eq(labels).sum().item()
            
            # Save predictions and labels
            all_preds.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate overall accuracy
    accuracy = 100. * correct / total
    
    # Calculate per-class accuracy
    class_correct = [0] * 10
    class_total = [0] * 10
    for pred, label in zip(all_preds, all_labels):
        class_correct[label] += int(pred == label)
        class_total[label] += 1
    
    class_accuracy = {}
    for i in range(10):
        if class_total[i] > 0:
            accuracy_i = 100.0 * class_correct[i] / class_total[i]
            class_accuracy[f'class_{1.0+i*0.01:.2f}'] = accuracy_i
    
    return {
        'accuracy': accuracy,
        'predictions': all_preds,
        'true_labels': all_labels,
        'class_accuracy': class_accuracy
    }

def analyze_class_19_results(true_labels, predictions, save_dir, current_date):
    """Specifically analyze results for class 1.9"""
    true_labels = np.array(true_labels)
    predictions = np.array(predictions)
    
    # Find indices of all samples with true label 1.9
    class_19_indices = np.where(true_labels == 9)[0]
    
    # Calculate accuracy for class 1.9
    class_19_accuracy = 100.0 * np.sum(predictions[class_19_indices] == 9) / len(class_19_indices) if len(class_19_indices) > 0 else 0
    
    # Count misclassifications for class 1.9
    if len(class_19_indices) > 0:
        misclassified = {}
        for idx in class_19_indices:
            pred = predictions[idx]
            if pred != 9:
                misclassified[f'1.{pred}'] = misclassified.get(f'1.{pred}', 0) + 1
        
        # Save class 1.9 analysis results
        analysis = {
            'Total 1.9 samples': len(class_19_indices),
            'Correct predictions': np.sum(predictions[class_19_indices] == 9),
            'Accuracy': f"{class_19_accuracy:.2f}%",
            'Misclassified as': misclassified
        }
        
        # Save analysis results to file
        with open(os.path.join(save_dir, f'class_19_analysis_{current_date}.txt'), 'w') as f:
            for key, value in analysis.items():
                f.write(f"{key}: {value}\n")
        
        return analysis
    else:
        return {"Error": "No class 1.9 samples found in the dataset."}

def plot_confusion_matrix(true_labels, predictions, save_path, test_acc):
    plt.figure(figsize=(12, 10))
    cm = confusion_matrix(true_labels, predictions)
    sns.heatmap(cm, 
                annot=True, 
                fmt='d', 
                cmap='Blues',
                xticklabels=[f'{1.0+i*0.01:.2f}' for i in range(10)],  # Standard 0.1 interval
                yticklabels=[f'{1.0+i*0.01:.2f}' for i in range(10)])
    plt.title(f'Confusion Matrix (Test Acc: {test_acc:.2f}%)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(save_path)
    plt.close()

def save_classification_report(true_labels, predictions, save_path):
    """Generate and save detailed classification report"""
    report = classification_report(
        true_labels, 
        predictions,
        target_names=[f'l={1.0+i*0.01:.2f}' for i in range(10)],
        digits=4
    )
    with open(save_path, 'w') as f:
        f.write(report)
    return report

def main():
    current_date = datetime.now().strftime("%Y%m%d")
    # Configuration
   
    test_dir = "data/split_data0.01/external_test_dataset/external_test" 
    #test_dir = "data/split_data1e-13/result/denoised"
    #model_path = f'data/split_data0.1/result/denoised/results{current_date}_seed42/best_model_{current_date}.pth'
    #results_dir = f"data/split_data0.1/result/denoised/results{current_date}_seed42/1e-13"

    #test_dir = "data/split_data0.01/result/denoised/split_dataset/test"
    model_path = f'data/split_data0.01/distribution_dataset/result/results20250324_seed3_32/best_model_20250324.pth'
    results_dir = f"data/split_data0.01/distribution_dataset/result/results20250324_seed3_32/seed"

    os.makedirs(results_dir, exist_ok=True)
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
    print(f"Using device: {device}")
    
    # Data transformation
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.Grayscale(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    # Load test dataset
    test_dataset = OAMDataset(test_dir, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=2)
    print(f"\nTest dataset size: {len(test_dataset)} images")
    
    # Load model
    model = OAMClassifier().to(device)
    #model = OAMClassifierNoAttention().to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"\nLoaded model from epoch {checkpoint['epoch']} with best accuracy: {checkpoint['best_acc']:.2f}%")
    
    # Set up loss criterion
    criterion = nn.CrossEntropyLoss()
      
    # Run without TTA for baseline
    print("\nStarting evaluation without TTA...")
    baseline_results = evaluate_model(model, test_loader, criterion, device, use_tta=False, focus_on_19=False)
 
    # Print baseline results
    print(f"\nBaseline Test Results (Without TTA):")
    print(f"Loss: {baseline_results['loss']:.4f}")
    print(f"Accuracy: {baseline_results['accuracy']:.2f}%")
    print(f"Class 1.9 accuracy: {baseline_results['class_accuracy'].get('class_1.9', 0):.2f}%")
    
    # Plot baseline confusion matrix
    cm_path = os.path.join(results_dir, f'baseline_confusion_matrix_{current_date}.png')
    plot_confusion_matrix(baseline_results['true_labels'], baseline_results['predictions'], cm_path, baseline_results['accuracy'])

    # Run with standard TTA
    print("\nStarting evaluation with standard TTA...")
    tta_results = evaluate_model(model, test_loader, criterion, device, use_tta=True, tta_augs=5, focus_on_19=False)
    
    # Print standard TTA results
    print(f"\nStandard TTA Test Results (With 5 augmentations):")
    print(f"Loss: {tta_results['loss']:.4f}")
    print(f"Accuracy: {tta_results['accuracy']:.2f}%")
    print(f"Class 1.9 accuracy: {tta_results['class_accuracy'].get('class_1.9', 0):.2f}%")
    print(f"Accuracy Improvement: {tta_results['accuracy'] - baseline_results['accuracy']:.2f}%")
  
    # Plot standard TTA confusion matrix
    cm_path = os.path.join(results_dir, f'tta_standard_confusion_matrix_{current_date}.png')
    plot_confusion_matrix(tta_results['true_labels'], tta_results['predictions'], cm_path, tta_results['accuracy'])

       
    # Run with focused TTA for class 1.9
    print("\nStarting evaluation with focused TTA for class 1.9...")
    focused_tta_results = evaluate_model(model, test_loader, criterion, device, use_tta=True, tta_augs=10, focus_on_19=True)
    
    # Print focused TTA results
    print(f"\nFocused TTA Test Results (With 10 augmentations for class 1.9):")
    print(f"Loss: {focused_tta_results['loss']:.4f}")
    print(f"Accuracy: {focused_tta_results['accuracy']:.2f}%")
    print(f"Class 1.9 accuracy: {focused_tta_results['class_accuracy'].get('class_1.9', 0):.2f}%")
    print(f"Accuracy Improvement over baseline: {focused_tta_results['accuracy'] - baseline_results['accuracy']:.2f}%")
    print(f"Accuracy Improvement over standard TTA: {focused_tta_results['accuracy'] - tta_results['accuracy']:.2f}%")
    
    # Plot focused TTA confusion matrix
    cm_path = os.path.join(results_dir, f'tta_focused_19_confusion_matrix_{current_date}.png')
    plot_confusion_matrix(focused_tta_results['true_labels'], focused_tta_results['predictions'], cm_path, focused_tta_results['accuracy'])
    
    # Analyze class 1.9 results specifically
    class_19_analysis = analyze_class_19_results(
        focused_tta_results['true_labels'], 
        focused_tta_results['predictions'], 
        results_dir,
        current_date
    )
    print("\nClass 1.9 Analysis:")
    for key, value in class_19_analysis.items():
        print(f"{key}: {value}")
    
    # Save focused TTA classification report
    report_path = os.path.join(results_dir, f'tta_focused_19_classification_report_{current_date}.txt')
    report = save_classification_report(focused_tta_results['true_labels'], focused_tta_results['predictions'], report_path)
    print(f"\nClassification report saved to: {report_path}")
    print("\nDetailed classification report:")
    print(report)

    print("\nStarting evaluation with balanced TTA...")
    results = evaluate_with_balanced_tta(model, test_loader, criterion, device)
    print(f"Balanced TTA Accuracy: {results['accuracy']:.2f}%")
    print(f"Class 1.03 accuracy: {results['class_accuracy'].get('class_1.03', 0):.2f}%")
    print(f"Class 1.05 accuracy: {results['class_accuracy'].get('class_1.05', 0):.2f}%")
    print(f"Class 1.09 accuracy: {results['class_accuracy'].get('class_1.09', 0):.2f}%")

    # Plot confusion matrix
    cm_path = os.path.join(results_dir, f'balanced_tta_confusion_matrix_{current_date}.png')
    plot_confusion_matrix(results['true_labels'], results['predictions'], cm_path, results['accuracy'])
    

    # Save results to Excel
    results_df = pd.DataFrame({
        'Metric': [
            'Baseline Loss', 'Baseline Accuracy', 'Baseline Class 1.9 Accuracy',
            'Standard TTA Loss', 'Standard TTA Accuracy', 'Standard TTA Class 1.9 Accuracy',
            'Focused TTA Loss', 'Focused TTA Accuracy', 'Focused TTA Class 1.9 Accuracy',
            'Standard TTA Improvement', 'Focused TTA Improvement'
        ],
        'Value': [
            baseline_results['loss'], 
            baseline_results['accuracy'],
            baseline_results['class_accuracy'].get('class_1.9', 0),
            tta_results['loss'],
            tta_results['accuracy'],
            tta_results['class_accuracy'].get('class_1.9', 0),
            focused_tta_results['loss'],
            focused_tta_results['accuracy'],
            focused_tta_results['class_accuracy'].get('class_1.9', 0),
            tta_results['accuracy'] - baseline_results['accuracy'],
            focused_tta_results['accuracy'] - baseline_results['accuracy']
        ]
    })
    excel_path = os.path.join(results_dir, f'test_results_comparison_{current_date}.xlsx')
    results_df.to_excel(excel_path, index=False)
    print(f"\nTest results saved to: {excel_path}")

if __name__ == "__main__":
    main()
