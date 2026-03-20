import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torchvision import transforms
from PIL import Image
import numpy as np
import re
import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import random
import time
import os
import json
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np

# TensorRT Engine Wrapper Class
class TensorRTInferenceWrapper:
    """TensorRT inference engine wrapper class"""
    def __init__(self, engine_path):
        """Initialize TensorRT engine
        
        Args:
            engine_path: Path to TensorRT engine file
        """
        self.engine_path = engine_path
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = None
        self.context = None
        self.bindings = []
        self.input_shape = (1, 1, 256, 256)  # Consistent with training
        self.output_shape = (1, 10)  # 10 classes
        self.input_buffer = None
        self.output_buffer = None
        
        # Load engine
        self.load_engine()
    
    def load_engine(self):
        """Load TensorRT engine"""
        print(f"Loading TensorRT engine: {self.engine_path}")
        try:
            with open(self.engine_path, 'rb') as f:
                engine_data = f.read()
                self.engine = self.runtime.deserialize_cuda_engine(engine_data)
                
                if not self.engine:
                    raise RuntimeError("Engine loading failed")
                
                # Create execution context
                self.context = self.engine.create_execution_context()
                print("Engine loaded successfully")
                
                # Allocate input/output memory
                self.allocate_buffers()
        except Exception as e:
            print(f"Error loading engine: {e}")
            raise
    
    def allocate_buffers(self):
        """Allocate GPU memory for input and output"""
        self.input_buffer = cuda.mem_alloc(trt.volume(self.input_shape) * 4)  # FP32 = 4 bytes
        self.output_buffer = cuda.mem_alloc(trt.volume(self.output_shape) * 4)
        self.bindings = [int(self.input_buffer), int(self.output_buffer)]
    
    def infer(self, input_data):
        """Execute inference
        
        Args:
            input_data: numpy array with shape (1, 1, 256, 256)
                
        Returns:
            Prediction result: numpy array with shape (1, 10)
        """
        if not self.context:
            raise RuntimeError("Engine not yet initialized")
        
        # Ensure input shape is correct
        if input_data.shape != self.input_shape:
            raise ValueError(f"Input shape error: expected {self.input_shape}, got {input_data.shape}")
        
        # Important: explicitly set input dimensions (handle dynamic batching)
        try:
            # Try newer TensorRT API
            self.context.set_binding_shape(0, input_data.shape)
            print(f"Set input binding shape: {input_data.shape}")
        except AttributeError:
            try:
                # Try alternative API
                self.context.set_optimization_profile_async(0, 0)
                for i in range(self.engine.num_bindings):
                    if self.engine.binding_is_input(i):
                        self.context.set_binding_shape(i, input_data.shape)
                print(f"Set input shape using fallback method: {input_data.shape}")
            except Exception as e:
                print(f"Warning: unable to set input dimensions: {e}, attempting direct execution")
        
        # Prepare input data
        input_data = input_data.astype(np.float32)
        cuda.memcpy_htod(self.input_buffer, input_data)
        
        # Execute inference
        self.context.execute_v2(self.bindings)
        
        # Get output
        output = np.zeros(self.output_shape, dtype=np.float32)
        cuda.memcpy_dtoh(output, self.output_buffer)
        
        return output

# Helper function: Softmax implementation
def softmax(x):
    """Implement softmax function"""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()

# ====== Utility Functions ======

def setup_seed(seed):
    """Set random seed to ensure reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_and_prepare_image(input_image_path, image_size=100):
    """Load and preprocess input image"""
    input_image = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)
    if input_image is None:
        print("Creating test image...")
        x = np.linspace(0, 1, image_size)
        y = np.linspace(0, 1, image_size)
        X, Y = np.meshgrid(x, y)
        input_image = (X * Y * 255).astype(np.uint8)
    else:
        input_image = cv2.resize(input_image, (image_size, image_size))
    
    # Create reference image (4-bit quantization)
    reference_image = np.zeros_like(input_image)
    for y in range(image_size):
        for x in range(image_size):
            pixel_value = input_image[y, x]
            quantized_value = min(int(pixel_value * 15 / 255), 15)
            reference_image[y, x] = int(quantized_value * 255 / 15)
            
    return input_image, reference_image

def encode_pixel(pixel_value, max_value=255):
    """Encode pixel value to 4 bits"""
    quantized = min(int(pixel_value * 15 / max_value), 15)
    return [
        (quantized >> 3) & 1,  # bit3 (MSB)
        (quantized >> 2) & 1,  # bit2
        (quantized >> 1) & 1,  # bit1
        quantized & 1          # bit0 (LSB)
    ]

def decode_pixel(bits, max_value=255):
    """Decode 4 bits to pixel value"""
    quantized = (bits[0] << 3) | (bits[1] << 2) | (bits[2] << 1) | bits[3]
    return int(quantized * max_value / 15)

def visualize_and_save_results_english(input_image, reference_image, decoded_image, output_dir, base_name, metrics):
    """Visualize and save results with English labels"""
    # Save images
    ext = ".png"
    reference_file_path = os.path.join(output_dir, f"{base_name}_reference{ext}")
    output_file_path = os.path.join(output_dir, f"{base_name}_{metrics['encoding_mode']}{ext}")
    result_only_path = os.path.join(output_dir, f"{base_name}_result{ext}")
    
    cv2.imwrite(reference_file_path, reference_image)
    cv2.imwrite(output_file_path, decoded_image)
    cv2.imwrite(result_only_path, decoded_image)  # Save result separately
    
    # Visualize comparison
    plt.figure(figsize=(18, 6))
    
    plt.subplot(1, 3, 1)
    plt.title("Original Image")
    plt.imshow(input_image, cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.title("Reference Image")
    plt.imshow(reference_image, cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.title("Received Image")
    plt.imshow(decoded_image, cmap='gray')
    plt.axis('off')
    
    # Build title text in English
    title_text = f'BER: {metrics["error_rate"]:.2f}%\n'
    title_text += f'vs Original: PSNR: {metrics["original_psnr"]:.2f}dB, SSIM: {metrics["original_ssim"]:.4f}\n'
    title_text += f'vs Reference: PSNR: {metrics["reference_psnr"]:.2f}dB, SSIM: {metrics["reference_ssim"]:.4f}\n'
    
    # Add encoding mode and turbulence information
    encoding_name = {
        "error_correction": "Standard Error Correction",
        "error_correction_mixed": "Mixed Turbulence Error Correction",
        "error_correction_uep": "Unequal Error Protection (UEP)",
        "error_correction_mixed_uep": "Mixed Turbulence UEP"
    }.get(metrics["encoding_mode"], metrics["encoding_mode"])
    
    if "turbulence_strengths" in metrics:
        if isinstance(metrics["turbulence_strengths"], list):
            turb_str = ", ".join(metrics["turbulence_strengths"])
            title_text += f'Mixed Turbulence: {turb_str}, '
    elif "turbulence_strength" in metrics:
        title_text += f'Turbulence Strength: {metrics["turbulence_strength"]}, '
    
    title_text += f'Encoding: {encoding_name}'
    
    plt.suptitle(title_text)
    plt.tight_layout()
    
    # Save comparison figure
    comparison_filename = os.path.join(output_dir, f"{base_name}_visual_comparison.png")
    plt.savefig(comparison_filename, dpi=200, bbox_inches='tight')
    plt.close()  # Close figure to avoid display in notebook

# ====== Configuration Class ======

class AppConfig:
    """Application configuration"""
    def __init__(self):
        # Base directories (configurable via environment variable or default relative path)
        self.base_dir = os.environ.get("OAM_DATA_DIR", os.path.join(".", "Data"))
        
        # Models configuration
        self.models_dir = {
            "0.1": f"{self.base_dir}/split_data0.1/distribution_dataset/result/results20250328_seed3_15/best_model_20250328.pth",
            "0.01": [
                f"{self.base_dir}/split_data0.01/distribution_dataset/result/results20250325_seed3_20/best_model_20250325.pth",
                f"{self.base_dir}/split_data0.01/distribution_dataset/result/results20250324_seed3_32/best_model_20250324.pth", 
                f"{self.base_dir}/split_data0.01/distribution_dataset/result/results20250324_seed3_64/best_model_20250324.pth"
            ],
            "0.01_single": f"{self.base_dir}/split_data0.01/distribution_dataset/result/results20250324_seed3_32/best_model_20250324.pth"
        }
        
        # Batch sizes corresponding to 0.01 resolution models
        self.batch_sizes = [20, 32, 64]
        
        # Output directories
        self.output_dir = f"{self.base_dir}/Transmission"
        self.denoised_image_dir_template = f"{self.base_dir}/split_data{{}}/result/denoised"
        self.weights_dir = f"{self.base_dir}/ensemble_weights"
        
        # Turbulence settings for mixed mode
        self.turbulence_strengths = ["5e-13", "5e-14", "5e-15"]
        self.turbulence_weights = {
            "equal": {"5e-13": 1/3, "5e-14": 1/3, "5e-15": 1/3},
            "stronger_weak": {"5e-13": 0.2, "5e-14": 0.3, "5e-15": 0.5},
            "stronger_strong": {"5e-13": 0.5, "5e-14": 0.3, "5e-15": 0.2}
        }
        
    def get_denoised_image_dir(self, resolution):
        return self.denoised_image_dir_template.format(resolution)
    
    def get_exclude_paths(self, resolution):
        """Get exclude paths based on resolution"""
        return [
            f"{self.base_dir}/split_data{resolution}/distribution_dataset/train",
            f"{self.base_dir}/split_data{resolution}/distribution_dataset/val"
        ]
    
    def get_weights_path(self, resolution, suffix=""):
        """Get weights file path"""
        os.makedirs(self.weights_dir, exist_ok=True)
        return os.path.join(self.weights_dir, f"ensemble_weights_{resolution}{suffix}.pth")

# ====== Model Definition ======

class SimpleOAMAttention(nn.Module):
    """Simple OAM attention mechanism"""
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

class OAMClassifier(nn.Module):
    """OAM classifier with simple structure and OAM attention mechanism"""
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
        x = self.block2(x)
        x = self.ca2(x)
        x = self.classifier(x)
        return x

# ====== Dataset Class ======

class OAMDataset(Dataset):
    """OAM dataset"""
    def __init__(self, data_dir, transform=None, excluded_dirs=None):
        self.transform = transform
        self.images = []
        self.labels = []
        
        # Exclusion list
        if excluded_dirs is None:
            excluded_dirs = []
        
        # Process images in main folder
        for img_name in os.listdir(data_dir):
            img_path = os.path.join(data_dir, img_name)
            
            # Skip subfolders
            if os.path.isdir(img_path):
                continue
                
            # Skip non-PNG files
            if not img_name.endswith('.png'):
                continue
                
            # Check if in exclusion list
            skip = False
            for excluded_dir in excluded_dirs:
                if excluded_dir and img_path.startswith(excluded_dir):
                    skip = True
                    break
            if skip:
                continue
            
            # Parse l value as label
            if 'l=' in img_name:
                l_match = re.search(r'l=(\d+\.\d+)', img_name)
                if l_match:
                    l_value = float(l_match.group(1))
                    # Calculate class index based on resolution
                    if abs(l_value - round(l_value, 1)) < 0.05:  # 0.1 resolution
                        label = int(round((l_value - 1.00) * 10))
                    else:  # 0.01 resolution
                        label = int(round((l_value - 1.00) * 100))
                    
                    # Ensure label is in 0-9 range
                    if 0 <= label <= 9:
                        self.images.append(img_path)
                        self.labels.append(label)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        image = Image.open(img_path).convert('L')  # Convert to grayscale
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# ====== Base Classifier ======

class BaseOAMClassifier:
    """Base OAM classifier"""
    def __init__(self, denoised_image_dir, oam_resolution='0.1'):
        self.oam_resolution = oam_resolution
        self.denoised_image_dir = denoised_image_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.Grayscale(),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
        
        # Pre-analyze directory of images, organize by l-value and turbulence strength
        self.images_by_l_and_turb = self._analyze_image_directory()
        
    def _analyze_image_directory(self, exclude_paths=None):
        """Analyze image directory, organize by l-value and turbulence strength, and exclude specific paths
        
        Args:
            exclude_paths: List of paths to exclude
        """
        images_by_l_and_turb = {}
        
        # Set default exclude paths
        if exclude_paths is None:
            exclude_paths = []
        
        # Get all denoised image files
        denoised_files = [f for f in os.listdir(self.denoised_image_dir) if f.endswith('.png')]
        print(f"Found {len(denoised_files)} image files")
        
        # Exclude files from specific paths
        excluded_image_names = set()
        if exclude_paths:
            print("Excluding images from these paths:")
            for path in exclude_paths:
                print(f"  - {path}")
                if os.path.exists(path):
                    for file in os.listdir(path):
                        if file.endswith('.png'):
                            excluded_image_names.add(file)
            print(f"Found {len(excluded_image_names)} images to exclude")
        
        excluded_count = 0
        included_count = 0
        
        # Parse each filename to extract l-value and turbulence strength
        for img_name in denoised_files:
            # Check if in exclusion list
            if img_name in excluded_image_names:
                excluded_count += 1
                continue
                
            # Use regex to match l-value and turbulence strength
            l_match = re.search(r'l=(\d+\.\d+)', img_name)
            turb_match = re.search(r'(5e-1[345])', img_name)
            
            if l_match and turb_match:
                l_value = float(l_match.group(1))
                turb_strength = turb_match.group(1)
                
                # Create compound key
                if l_value not in images_by_l_and_turb:
                    images_by_l_and_turb[l_value] = {}
                
                if turb_strength not in images_by_l_and_turb[l_value]:
                    images_by_l_and_turb[l_value][turb_strength] = []
                
                images_by_l_and_turb[l_value][turb_strength].append(img_name)
                included_count += 1
        
        # Output available l-values and turbulence strengths
        available_l_values = sorted(images_by_l_and_turb.keys())
        print(f"Available l-values: {available_l_values}")
        
        # Collect all available turbulence strengths
        all_turb_strengths = set()
        for l_value in images_by_l_and_turb:
            for turb in images_by_l_and_turb[l_value]:
                all_turb_strengths.add(turb)
        print(f"Available turbulence strengths: {sorted(all_turb_strengths)}")
        
        if exclude_paths:
            print(f"Excluded {excluded_count} images, included {included_count} images")
        
        return images_by_l_and_turb
    
    def _get_image_for_digit(self, digit, turb_strength):
        """Get image for specific digit and turbulence strength, avoiding training images"""
        target_l = 1.0 + digit * (0.1 if self.oam_resolution == '0.1' else 0.01)
        
        # Try to find exact match for l-value and turbulence strength
        if target_l in self.images_by_l_and_turb and turb_strength in self.images_by_l_and_turb[target_l]:
            # Ensure there are available images
            available_images = self.images_by_l_and_turb[target_l][turb_strength]
            
            # Filter out images used for training weights
            if hasattr(self, 'train_image_names') and self.train_image_names:
                test_images = [img for img in available_images if img not in self.train_image_names]
                
                # If found enough test images, use them
                if test_images:
                    return random.choice(test_images)
            
            # If no training set info or can't find test images, use all available images
            if available_images:
                return random.choice(available_images)
        
        # If can't find exact match, try to find strength match but closest l-value
        if turb_strength in [turb for l_val in self.images_by_l_and_turb.values() 
                                for turb in l_val.keys()]:
            # Find all l-values that include this strength
            matching_l_values = [(l_val, abs(l_val - target_l)) 
                                for l_val in self.images_by_l_and_turb 
                                if turb_strength in self.images_by_l_and_turb[l_val]]
            # Sort by closeness to target l-value
            matching_l_values.sort(key=lambda x: x[1])
            
            # Try to find images not used for training
            for l_val, _ in matching_l_values:
                available_images = self.images_by_l_and_turb[l_val][turb_strength]
                
                # Filter out images used for training weights
                if hasattr(self, 'train_image_names') and self.train_image_names:
                    test_images = [img for img in available_images if img not in self.train_image_names]
                    if test_images:
                        closest_l = l_val
                        print(f"Warning: Using l-value={closest_l:.2f} (closest to {target_l:.2f}) image")
                        return random.choice(test_images)
                
                # If can't filter, use all available images
                if available_images:
                    closest_l = l_val
                    print(f"Warning: Using l-value={closest_l:.2f} (closest to {target_l:.2f}) image")
                    return random.choice(available_images)
        
        # Finally try other strengths
        print(f"Warning: Cannot find image for l-value={target_l:.2f} and strength={turb_strength}, trying other strengths")
        
        # Try other strengths, first with exact l-value match
        if target_l in self.images_by_l_and_turb:
            for other_strength in self.images_by_l_and_turb[target_l]:
                available_images = self.images_by_l_and_turb[target_l][other_strength]
                
                # Filter out images used for training weights
                if hasattr(self, 'train_image_names') and self.train_image_names:
                    test_images = [img for img in available_images if img not in self.train_image_names]
                    if test_images:
                        print(f"Warning: Using strength={other_strength} (instead of {turb_strength}) image")
                        return random.choice(test_images)
                
                # If can't filter, use all available images
                if available_images:
                    print(f"Warning: Using strength={other_strength} (instead of {turb_strength}) image")
                    return random.choice(available_images)
        
        # If still can't find, use any available image
        for l_value in self.images_by_l_and_turb:
            for strength in self.images_by_l_and_turb[l_value]:
                available_images = self.images_by_l_and_turb[l_value][strength]
                
                # Filter out images used for training weights
                if hasattr(self, 'train_image_names') and self.train_image_names:
                    test_images = [img for img in available_images if img not in self.train_image_names]
                    if test_images:
                        print(f"Warning: Using alternate l-value={l_value:.2f} and alternate strength={strength} image")
                        return random.choice(test_images)
                
                # If can't filter, use all available images
                if available_images:
                    print(f"Warning: Using alternate l-value={l_value:.2f} and alternate strength={strength} image")
                    return random.choice(available_images)
        
        raise ValueError("Cannot find any available images, check path and exclusion settings")
    
    def _classify_image(self, image_path):
        """Classify image - implemented by subclass"""
        raise NotImplementedError("Subclass must implement _classify_image method")
    
    def process_image_error_correction(self, input_image_path, output_dir, turb_strength, image_size=100):
        """Basic error correction encoding"""
        print(f"Processing image with standard error correction: {input_image_path}")
        print(f"Using turbulence strength: {turb_strength}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate output filename
        output_filename = os.path.basename(input_image_path)
        base_name, ext = os.path.splitext(output_filename)
        
        # Load and prepare image
        input_image, reference_image = load_and_prepare_image(input_image_path, image_size)
        
        # Output original image information
        print(f"Input image size: {input_image.shape}")
        print(f"Input image pixel range: {input_image.min()} to {input_image.max()}")
        
        # Create array to store decoded image
        decoded_image = np.zeros((image_size, image_size), dtype=np.uint8)
        
        # Statistics variables
        correct_pixels = 0
        total_pixels = image_size * image_size
        
        # Start timing
        start_time = time.time()
        
        # Process each pixel
        for y in tqdm(range(image_size), desc="Decoding image"):
            for x in range(image_size):
                # Get pixel value and encode to 4 bits
                bits = encode_pixel(input_image[y, x])
                
                try:
                    # Use triple redundancy for each bit
                    decoded_bits = []
                    
                    for bit_pos, bit in enumerate(bits):
                        # Use OAM value to transmit each bit
                        bit_votes = []
                        for _ in range(3):  # Triple redundancy
                            oam_value = bit_pos if bit == 0 else bit_pos + 5
                            oam_image_file = self._get_image_for_digit(oam_value, turb_strength)
                            oam_image_path = os.path.join(self.denoised_image_dir, oam_image_file)
                            pred, _ = self._classify_image(oam_image_path)
                            
                            if pred is None:
                                pred = random.randint(0, 9)
                                
                            # Map prediction to bit (0-4 => 0, 5-9 => 1)
                            received_bit = 1 if (pred - bit_pos) >= 5 else 0
                            bit_votes.append(received_bit)
                        
                        # Majority voting
                        decoded_bit = 1 if sum(bit_votes) >= 2 else 0
                        decoded_bits.append(decoded_bit)
                    
                    # Convert decoded bits to pixel value
                    decoded_value = decode_pixel(decoded_bits)
                    decoded_image[y, x] = decoded_value
                    
                    # Check correctness against reference image
                    if reference_image[y, x] == decoded_value:
                        correct_pixels += 1
                        
                except Exception as e:
                    print(f"Error processing pixel ({x},{y}): {e}")
                    decoded_image[y, x] = 0
        
        elapsed_time = time.time() - start_time
        
        # Calculate error rate based on reference image
        error_rate = 100.0 * (1.0 - correct_pixels / total_pixels)
        
        # Calculate metrics for original image and reference image
        original_psnr = peak_signal_noise_ratio(input_image, decoded_image)
        original_ssim = structural_similarity(input_image, decoded_image)
        
        # Calculate metrics for reference image
        reference_psnr = peak_signal_noise_ratio(reference_image, decoded_image)
        reference_ssim = structural_similarity(reference_image, decoded_image)
        
        # Compile results
        result = {
            'error_rate': error_rate,
            'original_psnr': original_psnr,
            'original_ssim': original_ssim,
            'reference_psnr': reference_psnr,
            'reference_ssim': reference_ssim,
            'time_elapsed': elapsed_time,
            'turbulence_strength': turb_strength,
            'encoding_mode': 'error_correction'
        }
        
        # Visualize and save results
        visualize_and_save_results_english(
            input_image, reference_image, decoded_image, 
            output_dir, base_name, result
        )
        
        # Print results
        print("\nProcessing Results:")
        print(f"Total Pixels: {total_pixels}")
        print(f"Correct Pixels: {correct_pixels}")
        print(f"Bit Error Rate: {error_rate:.2f}%")
        print(f"Relative to Original - PSNR: {original_psnr:.2f} dB, SSIM: {original_ssim:.4f}")
        print(f"Relative to Reference - PSNR: {reference_psnr:.2f} dB, SSIM: {reference_ssim:.4f}")
        print(f"Processing Time: {elapsed_time:.2f} seconds")
        
        return result
    
    def process_image_error_correction_mixed(self, input_image_path, output_dir, turbulence_weights, image_size=100):
        """Mixed turbulence strength error correction encoding"""
        print(f"Processing image with mixed turbulence error correction: {input_image_path}")
        print(f"Using turbulence weights: {turbulence_weights}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate output filename
        output_filename = os.path.basename(input_image_path)
        base_name, ext = os.path.splitext(output_filename)
        
        # Load and prepare image
        input_image, reference_image = load_and_prepare_image(input_image_path, image_size)
        
        # Create array to store decoded image
        decoded_image = np.zeros((image_size, image_size), dtype=np.uint8)
        
        # Statistics variables
        correct_pixels = 0
        total_pixels = image_size * image_size
        
        # Track turbulence strength usage
        turb_usage_count = {turb: 0 for turb in turbulence_weights.keys()}
        
        # Start timing
        start_time = time.time()
        
        # Process each pixel
        for y in tqdm(range(image_size), desc="Decoding image with mixed turbulence"):
            for x in range(image_size):
                # Get pixel value and encode to 4 bits
                bits = encode_pixel(input_image[y, x])
                
                try:
                    # Use triple redundancy for each bit
                    decoded_bits = []
                    
                    for bit_pos, bit in enumerate(bits):
                        # Use OAM value to transmit each bit
                        bit_votes = []
                        for _ in range(3):  # Triple redundancy
                            # Select turbulence strength based on provided weights
                            selected_turb = random.choices(
                                list(turbulence_weights.keys()),
                                weights=list(turbulence_weights.values()),
                                k=1
                            )[0]
                            turb_usage_count[selected_turb] += 1
                            
                            oam_value = bit_pos if bit == 0 else bit_pos + 5
                            oam_image_file = self._get_image_for_digit(oam_value, selected_turb)
                            oam_image_path = os.path.join(self.denoised_image_dir, oam_image_file)
                            pred, _ = self._classify_image(oam_image_path)
                            
                            if pred is None:
                                pred = random.randint(0, 9)
                                
                            # Map prediction to bit (0-4 => 0, 5-9 => 1)
                            received_bit = 1 if (pred - bit_pos) >= 5 else 0
                            bit_votes.append(received_bit)
                        
                        # Majority voting
                        decoded_bit = 1 if sum(bit_votes) >= 2 else 0
                        decoded_bits.append(decoded_bit)
                    
                    # Convert decoded bits to pixel value
                    decoded_value = decode_pixel(decoded_bits)
                    decoded_image[y, x] = decoded_value
                    
                    # Check correctness against reference image
                    if reference_image[y, x] == decoded_value:
                        correct_pixels += 1
                        
                except Exception as e:
                    print(f"Error processing pixel ({x},{y}): {e}")
                    decoded_image[y, x] = 0
        
        elapsed_time = time.time() - start_time
        
        # Calculate error rate based on reference image
        error_rate = 100.0 * (1.0 - correct_pixels / total_pixels)
        
        # Calculate metrics for original image and reference image
        original_psnr = peak_signal_noise_ratio(input_image, decoded_image)
        original_ssim = structural_similarity(input_image, decoded_image)
        
        # Calculate metrics for reference image
        reference_psnr = peak_signal_noise_ratio(reference_image, decoded_image)
        reference_ssim = structural_similarity(reference_image, decoded_image)
        
        # Calculate turbulence usage percentages
        total_transmissions = sum(turb_usage_count.values())
        turb_usage_percent = {turb: (count / total_transmissions) * 100 
                             for turb, count in turb_usage_count.items()}
        
        # Format turbulence mix string for display
        turb_mix_str = ", ".join([f"{turb}: {turb_usage_percent[turb]:.1f}%" 
                                 for turb in turbulence_weights.keys()])
        
        # Compile results
        result = {
            'error_rate': error_rate,
            'original_psnr': original_psnr,
            'original_ssim': original_ssim,
            'reference_psnr': reference_psnr,
            'reference_ssim': reference_ssim,
            'time_elapsed': elapsed_time,
            'turbulence_strengths': list(turbulence_weights.keys()),
            'turbulence_weights': turbulence_weights,
            'turbulence_usage': turb_usage_percent,
            'encoding_mode': 'error_correction_mixed'
        }
        
        # Visualize and save results
        visualize_and_save_results_english(
            input_image, reference_image, decoded_image, 
            output_dir, base_name, result
        )
        
        # Print results
        print("\nProcessing Results:")
        print(f"Total Pixels: {total_pixels}")
        print(f"Correct Pixels: {correct_pixels}")
        print(f"Bit Error Rate: {error_rate:.2f}%")
        print(f"Relative to Original - PSNR: {original_psnr:.2f} dB, SSIM: {original_ssim:.4f}")
        print(f"Relative to Reference - PSNR: {reference_psnr:.2f} dB, SSIM: {reference_ssim:.4f}")
        print(f"Turbulence Usage: {turb_mix_str}")
        print(f"Processing Time: {elapsed_time:.2f} seconds")
        
        return result
    
    def process_image_error_correction_uep(self, input_image_path, output_dir, turb_strength, image_size=100):
        """Unequal Error Protection (UEP) encoding"""
        print(f"Processing image with UEP error correction: {input_image_path}")
        
        # Define UEP redundancy levels (from most to least important bit)
        redundancy_levels = [10, 8, 6, 4]  # bit3, bit2, bit1, bit0
        print(f"UEP redundancy levels: bit3={redundancy_levels[0]}, bit2={redundancy_levels[1]}, bit1={redundancy_levels[2]}, bit0={redundancy_levels[3]}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate output filename
        output_filename = os.path.basename(input_image_path)
        base_name, ext = os.path.splitext(output_filename)
        
        # Load and prepare image
        input_image, reference_image = load_and_prepare_image(input_image_path, image_size)
        
        # Create array to store decoded image
        decoded_image = np.zeros((image_size, image_size), dtype=np.uint8)
        
        # Statistics variables
        correct_pixels = 0
        total_pixels = image_size * image_size
        bit_errors = {3: 0, 2: 0, 1: 0, 0: 0}
        bit_totals = {3: 0, 2: 0, 1: 0, 0: 0}
        
        # Start timing
        start_time = time.time()
        
        # Process each pixel
        for y in tqdm(range(image_size), desc="Decoding image with UEP"):
            for x in range(image_size):
                # Get pixel value and encode to 4 bits
                bits = encode_pixel(input_image[y, x])
                
                try:
                    decoded_bits = []
                    
                    # Apply different protection levels for each bit
                    for bit_pos, bit in enumerate(bits):
                        redundancy = redundancy_levels[bit_pos]
                        bit_votes = []
                        
                        for _ in range(redundancy):
                            oam_value = bit_pos if bit == 0 else bit_pos + 5
                            oam_image_file = self._get_image_for_digit(oam_value, turb_strength)
                            oam_image_path = os.path.join(self.denoised_image_dir, oam_image_file)
                            pred, _ = self._classify_image(oam_image_path)
                            
                            if pred is None:
                                pred = random.randint(0, 9)
                                
                            # Map prediction to bit
                            received_bit = 1 if (pred - bit_pos) >= 5 else 0
                            bit_votes.append(received_bit)
                        
                        # Majority voting
                        decoded_bit = 1 if sum(bit_votes) > len(bit_votes) // 2 else 0
                        decoded_bits.append(decoded_bit)
                        
                        # Track bit-specific errors
                        bit_totals[bit_pos] += 1
                        if decoded_bit != bit:
                            bit_errors[bit_pos] += 1
                    
                    # Convert decoded bits to pixel value
                    decoded_value = decode_pixel(decoded_bits)
                    decoded_image[y, x] = decoded_value
                    
                    # Check correctness against reference image
                    if reference_image[y, x] == decoded_value:
                        correct_pixels += 1
                        
                except Exception as e:
                    print(f"Error processing pixel ({x},{y}): {e}")
                    decoded_image[y, x] = 0
        
        elapsed_time = time.time() - start_time
        
        # Calculate error rate based on reference image
        error_rate = 100.0 * (1.0 - correct_pixels / total_pixels)
        
        # Calculate metrics for original image and reference image
        original_psnr = peak_signal_noise_ratio(input_image, decoded_image)
        original_ssim = structural_similarity(input_image, decoded_image)
        
        # Calculate metrics for reference image
        reference_psnr = peak_signal_noise_ratio(reference_image, decoded_image)
        reference_ssim = structural_similarity(reference_image, decoded_image)
        
        # Calculate bit-specific error rates
        bit_error_rates = {pos: (errors / bit_totals[pos]) * 100 if bit_totals[pos] > 0 else 0 
                         for pos, errors in bit_errors.items()}
        bit_error_str = ", ".join([f"bit{pos}: {rate:.2f}%" for pos, rate in bit_error_rates.items()])
        
        # Compile results
        result = {
            'error_rate': error_rate,
            'original_psnr': original_psnr,
            'original_ssim': original_ssim,
            'reference_psnr': reference_psnr,
            'reference_ssim': reference_ssim,
            'time_elapsed': elapsed_time,
            'turbulence_strength': turb_strength,
            'encoding_mode': 'error_correction_uep',
            'redundancy_levels': redundancy_levels,
            'bit_error_rates': bit_error_rates
        }
        
        # Visualize and save results
        visualize_and_save_results_english(
            input_image, reference_image, decoded_image, 
            output_dir, base_name, result
        )
        
        # Print results
        print("\nProcessing Results (UEP):")
        print(f"Total Pixels: {total_pixels}")
        print(f"Correct Pixels: {correct_pixels}")
        print(f"Bit Error Rate: {error_rate:.2f}%")
        print(f"Relative to Original - PSNR: {original_psnr:.2f} dB, SSIM: {original_ssim:.4f}")
        print(f"Relative to Reference - PSNR: {reference_psnr:.2f} dB, SSIM: {reference_ssim:.4f}")
        print(f"Bit-specific Error Rates: {bit_error_str}")
        print(f"Processing Time: {elapsed_time:.2f} seconds")
        
        return result

# TensorRT version of OAM classifier
class TensorRTOAMClassifier(BaseOAMClassifier):
    """OAM classifier using TensorRT engine"""
    def __init__(self, engine_path, denoised_image_dir, oam_resolution='0.1'):
        super().__init__(denoised_image_dir, oam_resolution)
        
        # Load TensorRT engine
        self.trt_engine = TensorRTInferenceWrapper(engine_path)
        print(f"TensorRT classifier initialization complete: {engine_path}")
    
    def _classify_image(self, image_path):
        """Classify image using TensorRT engine"""
        try:
            # Load image
            image = Image.open(image_path).convert('L')
            image_tensor = self.transform(image)
            
            # Convert to numpy array and add batch dimension
            input_data = image_tensor.numpy()
            if len(input_data.shape) == 3:
                input_data = np.expand_dims(input_data, axis=0)
            
            # Execute TensorRT inference
            output = self.trt_engine.infer(input_data)
            
            # Process results (take index of max value as predicted class)
            probabilities = softmax(output[0])
            predicted_class = np.argmax(probabilities)
            
            return predicted_class, probabilities
                
        except Exception as e:
            print(f"TensorRT inference error: {e}")
            return None, None
        
# ====== Single Model Classifier ======

class SingleModelOAMClassifier(BaseOAMClassifier):
    """Single model OAM classifier"""
    def __init__(self, model_path, denoised_image_dir, oam_resolution='0.1'):
        super().__init__(denoised_image_dir, oam_resolution)
        
        # Load model
        print(f"Loading single model: {model_path}")
        self.model = OAMClassifier().to(self.device)
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            self.model.eval()
            print("Model loaded successfully")
        except Exception as e:
            print(f"Failed to load model: {e}")
    
    def _classify_image(self, image_path):
        """Classify image using a single model"""
        try:
            # Load image
            image = Image.open(image_path).convert('L')
            image_tensor = self.transform(image)
            
            # Classify
            with torch.no_grad():
                input_tensor = image_tensor.unsqueeze(0).to(self.device)
                output = self.model(input_tensor)
                probabilities = torch.softmax(output, dim=1)
                predicted = torch.argmax(probabilities, dim=1)
                
                return predicted.item(), probabilities[0].cpu().numpy()
                
        except Exception as e:
            print(f"Error classifying image: {e}")
            return None, None

# ====== Ensemble Classifier ======

class EnsembleOAMClassifier(BaseOAMClassifier):
    """Ensemble OAM classifier with post-training weight learning"""
    def __init__(self, model_paths, batch_sizes, denoised_image_dir, oam_resolution='0.01', load_weights=True, exclude_paths=None):
        self.oam_resolution = oam_resolution
        self.denoised_image_dir = denoised_image_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.Grayscale(),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
        
        # Use exclusion paths to analyze image directory
        config = AppConfig()
        if exclude_paths is None:
            exclude_paths = config.get_exclude_paths(oam_resolution)
        self.images_by_l_and_turb = self._analyze_image_directory(exclude_paths)
        
        # Load models
        self.models = []
        self.batch_sizes = batch_sizes
        self.num_classes = 10
        self.num_models = len(model_paths)
        
        print(f"Loading ensemble model, total {self.num_models}")
        for i, path in enumerate(model_paths):
            print(f"Loading model {i+1}/{self.num_models}: {path}")
            model = OAMClassifier().to(self.device)
            
            try:
                checkpoint = torch.load(path, map_location=self.device)
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    model.load_state_dict(checkpoint)
                model.eval()
                self.models.append(model)
                print(f"Model {i+1} loaded successfully")
            except Exception as e:
                print(f"Failed to load model: {e}")
        
        if len(self.models) == 0:
            print("Warning: No models loaded successfully!")
        
        # Initialize weights for each class
        self.weights_initialized = False
        self.initialize_weights(load_weights)
    
    def initialize_weights(self, load_weights=True):
        """Initialize or load weights"""
        config = AppConfig()
        
        if load_weights:
            # First try to find weights file with accuracy suffix
            weights_dir = config.weights_dir
            if os.path.exists(weights_dir):
                # Find matching weight files
                pattern = f"ensemble_weights_{self.oam_resolution}_acc*.pth"
                matching_files = [f for f in os.listdir(weights_dir) 
                                if f.startswith(f"ensemble_weights_{self.oam_resolution}_acc")]
                
                if matching_files:
                    # Sort by accuracy and select highest
                    best_file = sorted(matching_files, 
                                    key=lambda x: float(x.split('_acc')[1].split('.pth')[0]), 
                                    reverse=True)[0]
                    weights_path = os.path.join(weights_dir, best_file)
                    
                    try:
                        print(f"Loading pre-trained weights: {weights_path}")
                        self.class_weights = torch.load(weights_path, map_location=self.device)
                        print(f"Successfully loaded weight matrix, accuracy: {best_file.split('_acc')[1].split('.pth')[0]}%")
                        
                        # Also load training image information
                        train_info_path = os.path.join(config.weights_dir, f"weight_train_images_{self.oam_resolution}.txt")
                        if os.path.exists(train_info_path):
                            with open(train_info_path, 'r') as f:
                                self.train_image_names = set(line.strip() for line in f)
                            print(f"Loaded {len(self.train_image_names)} training image information")
                        
                        self.weights_initialized = True
                        return
                    except Exception as e:
                        print(f"Failed to load weights: {e}")
                
                # If cannot find weights with accuracy suffix, try standard name
                weights_path = config.get_weights_path(self.oam_resolution)
                if os.path.exists(weights_path):
                    try:
                        print(f"Trying to load standard weights: {weights_path}")
                        self.class_weights = torch.load(weights_path, map_location=self.device)
                        print(f"Successfully loaded weight matrix")
                        
                        # Also load training image information
                        train_info_path = os.path.join(config.weights_dir, f"weight_train_images_{self.oam_resolution}.txt")
                        if os.path.exists(train_info_path):
                            with open(train_info_path, 'r') as f:
                                self.train_image_names = set(line.strip() for line in f)
                            print(f"Loaded {len(self.train_image_names)} training image information")
                        
                        self.weights_initialized = True
                        return
                    except Exception as e:
                        print(f"Failed to load weights: {e}")
        
        # If not found or failed to load, initialize default weights
        print("No pre-trained weight file found or failed to load, using equal weights")
        self._init_default_weights()
        
    def _init_default_weights(self):
        """Initialize default equal weights"""
        self.class_weights = {}
        for class_idx in range(self.num_classes):
            # Equal weight for each model
            self.class_weights[class_idx] = torch.ones(len(self.models)).to(self.device) / len(self.models)
        self.weights_initialized = True
    
    def _classify_image(self, image_path):
        """Classify image using ensemble model"""
        if len(self.models) == 0:
            return None, None
            
        try:
            # Load image
            image = Image.open(image_path).convert('L')
            image_tensor = self.transform(image)
            
            # Get predictions from all models
            all_logits = []
            with torch.no_grad():
                input_tensor = image_tensor.unsqueeze(0).to(self.device)
                for model in self.models:
                    logits = model(input_tensor)
                    all_logits.append(logits)
            
            # Use simple average for initial class
            avg_logits = torch.zeros_like(all_logits[0])
            for logits in all_logits:
                avg_logits += logits
            avg_logits /= len(all_logits)
            initial_classes = torch.argmax(avg_logits, dim=1)
            
            # Use weights based on initial class to calculate final result
            batch_size = input_tensor.size(0)
            final_logits = torch.zeros_like(all_logits[0])
            
            for i in range(batch_size):
                class_idx = initial_classes[i].item()
                # Get weights for this class
                weights = self.class_weights[class_idx]
                
                # Calculate weighted average logits
                sample_logits = torch.zeros_like(all_logits[0][i])
                for j, logits in enumerate(all_logits):
                    sample_logits += weights[j] * logits[i]
                
                final_logits[i] = sample_logits
            
            # Convert to probabilities and get final prediction
            final_probs = torch.softmax(final_logits, dim=1)
            pred_classes = torch.argmax(final_probs, dim=1)
            
            return pred_classes.item(), final_probs[0].cpu().numpy()
                
        except Exception as e:
            print(f"Error classifying image: {e}")
            return None, None

# ====== Main Function ======

def main():
    """Main function"""
    # Set random seed for reproducibility
    setup_seed(42)
    
    # Initialize configuration
    config = AppConfig()
    
    # Get user input
    print("\n===== OAM Image Transmission Test =====")
    
    # 1. Select resolution
    print("\nSelect OAM resolution:")
    print("1. 0.1 resolution")
    print("2. 0.01 resolution")
    resolution_choice = input("Enter choice (1-2, default 2): ").strip() or "2"
    
    resolution = "0.1" if resolution_choice == "1" else "0.01"
    print(f"Selected: {resolution} resolution")
    
    # 2. Select model type
    print("\nSelect model type:")
    print("1. PyTorch original model")
    print("2. TensorRT engine")
    model_choice = input("Enter choice (1-2, default 1): ").strip() or "1"
    
    use_tensorrt = model_choice == "2"
    print(f"Selected: {'TensorRT engine' if use_tensorrt else 'PyTorch original model'}")
    
    # If TensorRT selected, choose precision
    tensorrt_precision = "fp32"
    if use_tensorrt:
        print("\nSelect TensorRT precision:")
        print("1. FP32 (full precision)")
        print("2. FP16 (half precision)")
        precision_choice = input("Enter choice (1-2, default 1): ").strip() or "1"
        tensorrt_precision = "fp32" if precision_choice == "1" else "fp16"
        print(f"Selected: {tensorrt_precision.upper()}")
    
    # 2. Select model type (0.01 resolution only)
    use_ensemble = True
    if resolution == "0.01":
        print("\nSelect model type:")
        print("1. Ensemble model (multi-model weighted)")
        print("2. Single model")
        model_choice = input("Enter choice (1-2, default 1): ").strip() or "1"
        
        use_ensemble = model_choice == "1"
        print(f"Selected: {'Ensemble model' if use_ensemble else 'Single model'}")
    
    # 3. Select encoding type
    print("\nSelect encoding method:")
    print("1. Standard encoding (3x redundancy per bit)")
    print("2. UEP unequal error protection (more redundancy for important bits)")
    encoding_choice = input("Enter choice (1-2, default 1): ").strip() or "1"
    
    encoding_type = "standard" if encoding_choice == "1" else "uep"
    print(f"Selected: {'Standard encoding' if encoding_type == 'standard' else 'UEP unequal error protection'}")
    
    # 4. Select turbulence mode
    print("\nSelect turbulence mode:")
    print("1. Single turbulence strength")
    print("2. Mixed turbulence strengths")
    turbulence_choice = input("Enter choice (1-2, default 1): ").strip() or "1"
    
    use_mixed_turbulence = turbulence_choice == "2"
    print(f"Selected: {'Mixed turbulence strengths' if use_mixed_turbulence else 'Single turbulence strength'}")
    
    # Set turbulence parameters based on selection
    if use_mixed_turbulence:
        print("\nSelect turbulence weighting scheme:")
        print("1. Equal weights (1/3 for each strength)")
        print("2. Favor weak turbulence (higher weight for weak strength)")
        print("3. Favor strong turbulence (higher weight for strong strength)")
        print("4. Custom weights")
        weighting_choice = input("Enter choice (1-4, default 1): ").strip() or "1"
        
        if weighting_choice == "1":
            turbulence_weights = config.turbulence_weights["equal"]
            weighting_scheme = "equal"
        elif weighting_choice == "2":
            turbulence_weights = config.turbulence_weights["stronger_weak"]
            weighting_scheme = "stronger_weak"
        elif weighting_choice == "3":
            turbulence_weights = config.turbulence_weights["stronger_strong"]
            weighting_scheme = "stronger_strong"
        else:  # Custom
            try:
                w_5e13 = float(input("Enter weight for 5e-13 (default 0.33): ") or "0.33")
                w_5e14 = float(input("Enter weight for 5e-14 (default 0.33): ") or "0.33")
                w_5e15 = float(input("Enter weight for 5e-15 (default 0.34): ") or "0.34")
                
                turbulence_weights = {
                    "5e-13": w_5e13,
                    "5e-14": w_5e14, 
                    "5e-15": w_5e15
                }
                
                # Normalize weights
                total = sum(turbulence_weights.values())
                turbulence_weights = {k: v/total for k, v in turbulence_weights.items()}
                weighting_scheme = "custom"
            except ValueError:
                print("Invalid input, using equal weights")
                turbulence_weights = config.turbulence_weights["equal"]
                weighting_scheme = "equal"
        
        print(f"Turbulence weights: {turbulence_weights}")
    else:
        # Select single turbulence strength
        print("\nSelect turbulence strength:")
        print("1. 5e-13 (strong turbulence)")
        print("2. 5e-14 (moderate turbulence)")
        print("3. 5e-15 (weak turbulence)")
        turb_choice = input("Enter choice (1-3, default 2): ").strip() or "2"
        
        if turb_choice == "1":
            turb_strength = "5e-13"
        elif turb_choice == "3":
            turb_strength = "5e-15"
        else:
            turb_strength = "5e-14"
        
        print(f"Selected: {turb_strength} turbulence strength")
    
    # 5. Select image format
    print("\nSelect input image format:")
    print("1. PNG (lossless, recommended)")
    print("2. JPG (lossy, not recommended)")
    format_choice = input("Enter choice (1-2, default 1): ").strip() or "1"
    
    use_png = format_choice == "1"
    print(f"Selected: {'PNG' if use_png else 'JPG'} format")
    
    # Set exclude paths
    exclude_paths = config.get_exclude_paths(resolution)
    
    # Initialize classifier
    denoised_image_dir = config.get_denoised_image_dir(resolution)
    
    if use_tensorrt:
        # Use TensorRT engine
        engine_path = os.path.join(config.base_dir, f"0.1_{tensorrt_precision}.trt")
        if not os.path.exists(engine_path):
            print(f"Error: TensorRT engine file not found: {engine_path}")
            print("Please run convert_to_trt.py first to convert the model")
            return
        
        classifier = TensorRTOAMClassifier(engine_path, denoised_image_dir, resolution)
    elif use_ensemble and resolution == "0.01":
        # Use ensemble model
        model_paths = config.models_dir[resolution]
        classifier = EnsembleOAMClassifier(
            model_paths,
            config.batch_sizes,
            denoised_image_dir,
            resolution,
            exclude_paths=exclude_paths
        )
    else:
        # Use single model
        if resolution == "0.01" and not use_ensemble:
            model_path = config.models_dir["0.01_single"]
        else:
            model_path = config.models_dir[resolution]
        classifier = SingleModelOAMClassifier(model_path, denoised_image_dir, resolution)
    
    # Select input image
    if use_png:
        input_image_path = os.path.join(config.base_dir, "Peppers.png")
    else:
        input_image_path = os.path.join(config.base_dir, "Peppers.jpg")
        print("\nWarning: Using JPG format may introduce lossy compression artifacts, affecting transmission quality.")
    
    # Check if image exists
    if not os.path.exists(input_image_path):
        print(f"Image not found: {input_image_path}, will create test image.")
    
    # Create output directory
    ensemble_suffix = "_ensemble" if use_ensemble and resolution == "0.01" else ""
    encoding_suffix = "_uep" if encoding_type == "uep" else ""
    
    if use_mixed_turbulence:
        turb_suffix = f"_mixed_{weighting_scheme}"
    else:
        turb_suffix = f"_{turb_strength}"
    
    output_dir = os.path.join(
        config.output_dir, 
        f"{resolution}{turb_suffix}{encoding_suffix}{ensemble_suffix}"
    )
    os.makedirs(output_dir, exist_ok=True)
    
    # Get image size
    image_size = int(input("\nEnter image size (default 100): ") or "100")
    
    # Process image based on selection
    print(f"\nStarting image transmission using {'standard' if encoding_type == 'standard' else 'UEP'} encoding...")
    
    # Process based on encoding type and turbulence mode
    if use_mixed_turbulence:
        if encoding_type == "uep":
            print("UEP under mixed turbulence is not yet implemented, using standard mixed turbulence encoding.")
            result = classifier.process_image_error_correction_mixed(
                input_image_path, 
                output_dir,
                turbulence_weights,
                image_size
            )
        else:  # standard
            result = classifier.process_image_error_correction_mixed(
                input_image_path, 
                output_dir,
                turbulence_weights,
                image_size
            )
    else:
        if encoding_type == "uep":
            result = classifier.process_image_error_correction_uep(
                input_image_path, 
                output_dir,
                turb_strength,
                image_size
            )
        else:  # standard
            result = classifier.process_image_error_correction(
                input_image_path, 
                output_dir,
                turb_strength,
                image_size
            )
    
    print("\nProcessing complete!")
    print(f"Results saved to: {output_dir}")

if __name__ == "__main__":
    main()