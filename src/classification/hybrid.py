import torch
import torch.nn as nn
import timm
from dataclasses import dataclass
from torch.nn import functional as F


@dataclass
class ModelConfig:
    model_name: str = "convnextv2_nano.fcmae_ft_in22k_in1k"
    birads_classes: int = 5
    density_classes: int = 4
    binary_class: int = 1
    hidden_dim:int = 512
    in_chans: int = 3
    fusion: str = "concat"
    pretrained: bool = True

class DensityArgmaxGuidedModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        # Backbone
        self.cnn = timm.create_model(
            config.model_name,
            pretrained=config.pretrained,
            in_chans=config.in_chans,
            num_classes=0,
            drop_rate=0.3,
        )
        
        hidden_dim = self.cnn.num_features
        self.norm = nn.LayerNorm(hidden_dim)
        
        # Density classification head
        self.density_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, config.density_classes)
        )
        
        # Create individual binary classifiers for each density class
        self.binary_classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim // 2, config.binary_class)
            )
            for _ in range(config.density_classes)
        ])
        
        # Create a fallback classifier that works directly on features
        self.fallback_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, config.binary_class)
        )
        
        # During inference we'll use argmax, but during training we'll use this trick
        self.temperature = nn.Parameter(torch.ones(1) * 0.1)  # Low temperature for sharper distribution
        
    def forward(self, x, training=True):
        # Extract features
        features = self.cnn(x)
        features = self.norm(features)
        
        # Get density logits and class probabilities
        density_logits = self.density_head(features)
        
        if training:
            # During training: use softmax with temperature for approximating argmax
            density_probs = F.softmax(density_logits / self.temperature, dim=1)
            
            # Get binary predictions from each classifier
            binary_outputs = []
            for classifier in self.binary_classifiers:
                binary_outputs.append(classifier(features))
                
            # Stack and reshape: [batch_size, density_classes, 1]
            binary_stacked = torch.stack(binary_outputs, dim=1)
            
            # Weight the outputs by the density probabilities (approximates argmax selection)
            # This maintains differentiability while approximating discrete selection
            binary_logits = torch.sum(binary_stacked * density_probs.unsqueeze(-1), dim=1)
        else:
            # During inference: use actual argmax for density class selection
            density_indices = torch.argmax(density_logits, dim=1)
            
            # Select the appropriate binary classifier for each sample based on density class
            batch_size = features.shape[0]
            binary_logits = torch.zeros(batch_size, config.binary_class).to(features.device)
            
            # Apply each classifier to the appropriate samples
            for i in range(config.density_classes):
                # Create mask for samples with this density class
                mask = (density_indices == i)
                if mask.sum() > 0:  # If we have any samples with this density class
                    # Get predictions from the corresponding binary classifier
                    class_features = features[mask]
                    class_preds = self.binary_classifiers[i](class_features)
                    binary_logits[mask] = class_preds
        
        return {
            'binary_logits': binary_logits,
            'density_logits': density_logits
        }

class ImprovedCMMDModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        # Create backbone with stochastic depth for regularization
        self.cnn = timm.create_model(
            config.model_name,
            pretrained=config.pretrained,
            in_chans=config.in_chans,
            num_classes=0,  # Remove classifier to get features
            drop_rate=0.3,
        )
        
        hidden_dim = self.cnn.num_features
        
        self.norm = nn.LayerNorm(hidden_dim)
        # Feature enhancement module
        self.feature_enhancer = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        
        # Density head with deeper architecture
        self.density_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, config.density_classes)
        )
        
        # Binary classification head with attention to density
        self.binary_attention = nn.Sequential(
            nn.Linear(config.density_classes, config.density_classes),
            nn.Sigmoid()
        )
        
        self.binary_classifier = nn.Sequential(
            nn.Linear(hidden_dim + config.density_classes, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 4, config.binary_class)
        )

    def forward(self, x):
        # Extract features
        features = self.cnn(x)
        features = self.norm(features)
        # Enhance features
        enhanced_features = self.feature_enhancer(features)
        
        # Get density logits and probabilities
        density_logits = self.density_head(enhanced_features)
        density_probs = F.softmax(density_logits, dim=1)
        
        # Apply attention to density features
        attention_weights = self.binary_attention(density_probs)
        attended_density = density_probs * attention_weights
        
        # Concatenate features with attended density
        combined_features = torch.cat([enhanced_features, attended_density], dim=1)
        
        # Get final binary classification
        binary_logits = self.binary_classifier(combined_features)
        
        return {
            'binary_logits': binary_logits,
            'density_logits': density_logits,
            'density_probs': density_probs
        }

class CMMDBinaryModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.cnn = timm.create_model(
            config.model_name,
            pretrained=config.pretrained,
            in_chans=config.in_chans,
            num_classes=config.binary_class,
            drop_rate=0.3,
            drop_path_rate=0.1,
        )

    def forward(self, x):
        x = self.cnn(x)
        return x


class ConvNextv2Variant(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.cnn = timm.create_model(
            config.model_name,
            pretrained=config.pretrained,
            in_chans=config.in_chans,
            num_classes=config.birads_classes,
            drop_rate=0.2,
        )

    def forward(self, x):
        return self.cnn(x)


class ConvNextv2_Hybrid(nn.Module):
    """
    Multitask classifier with a shared ConvNeXt backbone and two heads:
      - Bi-RADS (primary)
      - Density (auxiliary)
    Returns logits only; losses are handled externally.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Create backbone as feature extractor (remove classifier, return pooled features)
        self.backbone = timm.create_model(
            config.model_name,
            pretrained=config.pretrained,
            in_chans=config.in_chans,
            num_classes=0,  # no classifier head, return features
            global_pool="avg",  # pooled features (B, C)
        )
        feat_dim = getattr(self.backbone, "num_features", None)
        if feat_dim is None:
            raise ValueError(
                "Backbone has no 'num_features'; check model_name or timm version."
            )

        self.dropout = nn.Dropout(p=0.2)
        self.layer_norm = nn.LayerNorm(feat_dim)
        # Task-specific heads
        self.birads_head = nn.Linear(feat_dim, config.birads_classes)
        self.density_head = nn.Linear(feat_dim, config.density_classes)

    def forward(self, x):
        feats = self.backbone(x)
        feats = self.dropout(feats)
        feats = self.layer_norm(feats)
        birads_logits = self.birads_head(feats)
        density_logits = self.density_head(feats)

        return {
            "birads_logits": birads_logits,
            "density_logits": density_logits,
        }


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, reduction="mean"):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # Calculate CE loss without reduction to get per-example losses
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        # Calculate the probability of the correct class p_t = exp(-ce_loss)
        pt = torch.exp(-ce_loss)
        # Calculate the focal loss term: (1 - pt)^gamma * ce_loss
        focal_term = (1 - pt) ** self.gamma * ce_loss

        # Apply the specified reduction
        if self.reduction == "mean":
            return focal_term.mean()
        elif self.reduction == "sum":
            return focal_term.sum()
        else:  # 'none'
            return focal_term
        

class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, reduction='mean'):
        super(BinaryFocalLoss, self).__init__()
        self.alpha = alpha  # Increased alpha to focus more on positive class
        self.gamma = gamma
        self.reduction = reduction
        self.eps = 1e-6  # Prevent log(0) errors
        
    def forward(self, inputs, targets):
        # Ensure inputs and targets have correct shape
        if inputs.shape != targets.shape:
            targets = targets.view(-1, 1)
        
        # Convert inputs to sigmoid probabilities
        probs = torch.sigmoid(inputs)
        
        # Calculate BCE directly for numerical stability
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        
        # Calculate probabilities for correct classes
        p_t = probs * targets + (1 - probs) * (1 - targets)
        p_t = torch.clamp(p_t, min=self.eps, max=1.0-self.eps)
        
        # Apply the focal term
        focal_weight = (1 - p_t) ** self.gamma
        
        # Apply the alpha weight factor (higher weight for positive class)
        alpha_factor = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        
        # Calculate final weighted loss
        focal_loss = alpha_factor * focal_weight * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
