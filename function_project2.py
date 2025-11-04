import cv2
import os
import numpy as np
import torch
import torch.nn as nn
import zipfile
from PIL import Image

def extract_zip_if_needed(zip_path, extract_to):
    """Extracting the zip file if needed."""
    if not os.path.exists(extract_to):
        print(f"Extraction of {zip_path} to {extract_to}...")
        os.makedirs(extract_to, exist_ok=True)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print("Extraction finished successfully!")
    else:
        print(f"The directory {extract_to} already extracted, extraction ignored.")


def load_ground_truth(gt_file_path):
    """
    Loads the dataset ground truth from a text file.
    Expected format: one class index per line (ordered by image number)
    Returns a list of class indices.
    """
    class_indices = []
    
    if not os.path.exists(gt_file_path):
        print(f" ERROR: Ground truth file does not exist: {gt_file_path}")
        return class_indices

    try:
        # Verifying the size of the file
        file_size = os.path.getsize(gt_file_path)
        print(f"Ground truth file: {gt_file_path} ({file_size} bytes)")
        
        if file_size == 0:
            print(" ERROR: File is empty (0 bytes)!")
            return class_indices
        
        # Trying multiple encodings to read the file
        encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']
        lines = None
        
        for encoding in encodings:
            try:
                with open(gt_file_path, 'r', encoding=encoding) as f:
                    lines = f.readlines()
                    if len(lines) > 0:
                        print(f"Successfully read file with encoding: {encoding}")
                        break
            except (UnicodeDecodeError, Exception):
                continue
        
        if lines is None or len(lines) == 0:
            print(" ERROR: Could not read file with any encoding!")
            return class_indices
        
        print(f"Total lines read: {len(lines)}")
        
        # Parsing the lines
        for i, line in enumerate(lines):
            # Removing spaces and newlines
            line = line.strip()
            
            # Ignoring empty lines
            if not line:
                continue
            
            # Ignoring comments and other non-relevant lines
            if line.startswith('#') or line.startswith('//'):
                continue
            
            try:
                class_idx = int(line)
                class_indices.append(class_idx)
            except ValueError:
                # If the line contains more than one value, takes the last one
                parts = line.split()
                if len(parts) > 0:
                    try:
                        class_idx = int(parts[-1])
                        class_indices.append(class_idx)
                    except ValueError:
                        if i < 5:  # Displays only the first 5 errors
                            print(f" Warning: Could not parse line {i}: '{line[:50]}'")
        
        print(f" Loaded {len(class_indices)} class labels from ground truth")
        if len(class_indices) > 0:
            print(f" Class range: {min(class_indices)} to {max(class_indices)}")
            
    except Exception as e:
        print(f" ERROR reading ground truth file {gt_file_path}: {e}")
        import traceback
        traceback.print_exc()

    return class_indices


def build_class_mapping(train_gt, test_gt):
    """
    Constructs a mapping of classes to indices.
    train_gt and test_gt are now lists of class indices.
    Returns the sorted list of unique classes and the number of classes.
    """
    all_classes = set()
    
    all_classes.update(train_gt)
    all_classes.update(test_gt)
    
    classes = sorted(list(all_classes))
    num_classes = len(classes)
    
    print(f"Found {num_classes} unique classes")
    if num_classes > 0:
        print(f"Class indices range from {min(classes)} to {max(classes)}")
    
    return classes, num_classes


def random_color_jitter(img, brigthness=0.2, contrast=0.2, saturation=0.2):
    """
    Randomely changes the color of the image. Inspired by LeCun et al. [1998]

    Parameters : - img (numpy array)
                 - brigthness (float)
                 - contrast (float)
                 - saturation (float)

    Output : - img (numpy array)
    """

    img = img.astype(np.float32) / 255.0

    # Brightness control
    if np.random.rand() < 0.8:
        factor = 1.0 + np.random.uniform(-brigthness, brigthness)
        img = np.clip(img * factor, 0, 1)

    # Contrast control
    if np.random.rand() < 0.8:
        mean = np.mean(img, axis=(0, 1), keepdims=True)
        factor = 1.0 + np.random.uniform(-contrast, contrast)
        img = np.clip((img - mean) * factor + mean, 0, 1)

    # Saturation control
    if np.random.rand() < 0.8:
        hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] *= 1.0 + np.random.uniform(-saturation, saturation)
        hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
    return (img * 255).astype(np.uint8)


def cutout(img, cutout_size=16):
    """
    Cutout augmentation (DeVries & Taylor, 2017)
    "Improved Regularization of Convolutional Neural Networks with Cutout"

    Randomly masks out a square region in the image to prevent overfitting
    and improve robustness.

    Parameters:
        - img (numpy array): Image in (H, W, C) format
        - cutout_size (int): Size of the square cutout region

    Output:
        - img (numpy array): Image with cutout applied
    """
    h, w = img.shape[:2]

    # Random center for the cutout
    cx = np.random.randint(w)
    cy = np.random.randint(h)

    # Calculate cutout boundaries
    x1 = np.clip(cx - cutout_size // 2, 0, w)
    x2 = np.clip(cx + cutout_size // 2, 0, w)
    y1 = np.clip(cy - cutout_size // 2, 0, h)
    y2 = np.clip(cy + cutout_size // 2, 0, h)

    # Apply cutout (set region to 0)
    img[y1:y2, x1:x2] = 0

    return img

class LabelSmoothingCrossEntropy(nn.Module):
    """
    Label Smoothing Cross Entropy Loss (Szegedy et al., 2016)
    "Rethinking the Inception Architecture for Computer Vision"

    Prevents the model from becoming overconfident by smoothing the labels.
    This improves generalization and reduces overfitting.

    Parameters:
        - smoothing (float): Smoothing factor (typically 0.1)
    """

    def __init__(self, smoothing=0.1):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, pred, target):
        """
        pred: model predictions (logits) - shape: (batch_size, num_classes)
        target: ground truth labels - shape: (batch_size,)
        """
        n_classes = pred.size(-1)

        # Compute log softmax
        log_probs = torch.nn.functional.log_softmax(pred, dim=-1)

        # Create smoothed labels
        with torch.no_grad():
            # Start with uniform distribution
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (n_classes - 1))
            # Set the correct class to confidence value
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)

        # Compute loss
        loss = torch.mean(torch.sum(-true_dist * log_probs, dim=-1))
        return loss


class DenseLayer(nn.Module):
    """
    Dense Layer (Huang et al., 2017) - "Densely Connected Convolutional Networks"

    One dense bloc with batch norm, ReLU and convolution.
    Uses growth rate k to define the number of feature maps.
    """
    def __init__(self, in_channels, growth_rate, dropout_rate=0.2):
        super(DenseLayer, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, 4 * growth_rate, kernel_size=1, bias=False)
        
        self.bn2 = nn.BatchNorm2d(4 * growth_rate)
        self.conv2 = nn.Conv2d(4 * growth_rate, growth_rate, kernel_size=3, padding=1, bias=False)
        
        self.dropout = nn.Dropout(p=dropout_rate) if dropout_rate > 0 else None
    
    def forward(self, x):
        out = self.conv1(self.relu(self.bn1(x)))
        out = self.conv2(self.relu(self.bn2(out)))
        
        if self.dropout is not None:
            out = self.dropout(out)
        
        # Connexion dense : concatenation of the input and the output of the layer
        out = torch.cat([x, out], 1)
        return out


class DenseBlock(nn.Module):
    """
    Dense Block : contains multiple dense layers.
    
    Parameters:
        - in_channels: number of input channels
        - growth_rate: number of feature maps added by each layer in the block
        - num_layers: number of layers in the block
        - dropout_rate: dropout rate for each layer in the block (0 < dropout_rate <= 1)
    """
    def __init__(self, in_channels, growth_rate, num_layers, dropout_rate=0.2):
        super(DenseBlock, self).__init__()
        layers = []
        for i in range(num_layers):
            layers.append(
                DenseLayer(
                    in_channels + i * growth_rate,
                    growth_rate,
                    dropout_rate
                )
            )
        self.layers = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.layers(x)


class TransitionLayer(nn.Module):
    """
    Transition Layer : reduce the number of feature maps in a transition block.
    
    Used between two dense blocks.
    Applies batch norm, ReLU and convolution to reduce the number of feature maps.
    
    Parameters:
        - in_channels: number of input channels
        - out_channels: number of outputs channels
    """
    def __init__(self, in_channels, out_channels):
        super(TransitionLayer, self).__init__()
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
    
    def forward(self, x):
        out = self.conv(self.relu(self.bn(x)))
        out = self.pool(out)
        return out


class DenseNet(nn.Module):
    """
    DenseNet Architecture (Huang et al., 2017)
    "Densely Connected Convolutional Networks"
    
    Parameters:
        - growth_rate: number of feature maps added by each layer in each dense block
        - block_config: tuple defining the number of layers in each dense block (1st, 2nd, 3rd, 4th)
        - num_classes: number of output classes
        - compression: compression factor used in the transition layers
        - dropout_rate: dropout rate
        - num_init_features: intial number of feature maps in the first convolution layer
    """
    def __init__(self, growth_rate=12, block_config=(6, 12, 24, 16), 
                 num_classes=10, compression=0.5, dropout_rate=0.2, 
                 num_init_features=64):
        super(DenseNet, self).__init__()
        
        # First convolution layer
        self.features = nn.Sequential(
            nn.Conv2d(3, num_init_features, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(num_init_features),
            nn.ReLU(inplace=True)
        )
        
        # Dense Blocks and Transition Layers
        num_features = num_init_features
        for i, num_layers in enumerate(block_config):
            # Adding a dense block
            block = DenseBlock(
                in_channels=num_features,
                growth_rate=growth_rate,
                num_layers=num_layers,
                dropout_rate=dropout_rate
            )
            self.features.add_module(f'denseblock{i+1}', block)
            num_features = num_features + num_layers * growth_rate
            
            # Adding a transition layer
            if i != len(block_config) - 1:
                trans = TransitionLayer(
                    in_channels=num_features,
                    out_channels=int(num_features * compression)
                )
                self.features.add_module(f'transition{i+1}', trans)
                num_features = int(num_features * compression)
        
        # Final Batch Norm
        self.features.add_module('norm_final', nn.BatchNorm2d(num_features))
        self.features.add_module('relu_final', nn.ReLU(inplace=True))
        
        # Global Average Pooling and Classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(num_features, num_classes)
        
        # Weights initialisation
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        features = self.features(x)
        out = self.avgpool(features)
        out = torch.flatten(out, 1)
        out = self.classifier(out)
        return out


import torch.utils.data as data

class TinyImageNetDataset(data.Dataset):
    """
    PyTorch Dataset for TinyImageNet.
    Only loads the images if necessary (lazy loading).
    """
    def __init__(self, data_dir, class_indices, img_size=(128, 128), augment=False):
        """
        Parameters:
            - data_dir: Images directory
            - class_indices: Label list in order (0 to 199)
            - img_size: Desired size (if needed)
            - augment: If true, augment the data (random rotation, flip, color jittering)
        """
        self.data_dir = data_dir
        self.class_indices = class_indices
        self.img_size = img_size if isinstance(img_size, tuple) else (img_size, img_size)
        self.augment = augment
        
        # Collecting image paths
        self.image_paths = {}
        for root, dirs, files in os.walk(data_dir):
            for img_name in files:
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.JPEG')):
                    img_name_no_ext = os.path.splitext(img_name)[0]
                    try:
                        img_num = int(img_name_no_ext)
                        img_path = os.path.join(root, img_name)
                        self.image_paths[img_num] = img_path
                    except ValueError:
                        continue
        
        # Sort the paths by image number
        self.sorted_indices = sorted(self.image_paths.keys())
        
        # Ensures that we have enough labels
        self.num_samples = min(len(self.sorted_indices), len(class_indices))
        
        print(f"Dataset initialised with {self.num_samples} images (lazy loading)")
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        """Only loads the image if necessary (lazy loading)"""
        img_num = self.sorted_indices[idx]
        img_path = self.image_paths[img_num]
        class_idx = self.class_indices[idx]

        class_idx = class_idx - 1

        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

        # Loads image
        img = Image.open(img_path).convert('RGB')
        img = img.resize(self.img_size, Image.BILINEAR)
        img = np.array(img)
        
        # Applies augmentation (DeVries & Taylor, [2017]), (Lecun et al. [1998])
        if self.augment:
            img = self._apply_augmentation(img)
        
        # Normalise and transpose
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # (H,W,C) -> (C,H,W)

        img = (img - mean) / std

        return torch.from_numpy(img).float(), torch.tensor(class_idx, dtype=torch.long)
    
    def _apply_augmentation(self, img):
        """Data augmentation (DeVries & Taylor, [2017]), (Lecun et al. [1998])"""
        # Flip Horizontal
        if np.random.rand() < 0.5:
            img = cv2.flip(img, 1)
        
        # Random Rotation
        if np.random.rand() < 0.7:
            angle = np.random.randint(-15, 15)
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        
        # Random Crop with Padding
        if np.random.rand() < 0.8:
            margin = [[4, 4], [4, 4], [0, 0]]
            img = np.pad(img, margin)
            randw = np.random.randint(9)
            randl = np.random.randint(9)
            img = img[randw:randw + 128, randl:randl + 128]
        
        # Color Jittering
        if np.random.rand() < 0.8:
            img = random_color_jitter(img)
        
        # Gaussian Noise
        if np.random.rand() < 0.3:
            noise = np.random.normal(0, 5, img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        
        # Cutout
        if np.random.rand() < 0.5:
            img = cutout(img.copy(), cutout_size=16)

        return img
