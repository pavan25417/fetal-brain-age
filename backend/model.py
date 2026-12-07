import torch
import torch.nn as nn
import timm

class PlaneEncoder(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        # Load WITHOUT pretrained because we have 2 channels instead of 3
        self.backbone = timm.create_model(
            'convnextv2_tiny',
            pretrained=False,   
            in_chans=2,
            num_classes=0,
            global_pool='avg'
        )
        self.feat_dim = self.backbone.num_features
        if pretrained:
            self._load_imagenet_weights()

    def _load_imagenet_weights(self):
        """Start training from ImageNet weights. Not needed when loading our own trained weights."""

        # Fetch the 'already trained model' mentioned in the project report (ImageNet weights)
        print('Downloading pretrained ImageNet weights for ConvNeXt V2...')
        pretrained = timm.create_model(
            'convnextv2_tiny',
            pretrained=True,
            in_chans=3,
            num_classes=0,
            global_pool='avg'
        )
        pretrained_dict = pretrained.state_dict()
        model_dict = self.backbone.state_dict()
        
        compatible = {}
        for k, v in pretrained_dict.items():
            if k == 'stem.0.weight':
                # Average RGB channels and map to 2-channel input
                v_2ch = v.mean(dim=1, keepdim=True).repeat(1, 2, 1, 1)
                compatible[k] = v_2ch
            elif k in model_dict and v.shape == model_dict[k].shape:
                compatible[k] = v
        
        model_dict.update(compatible)
        self.backbone.load_state_dict(model_dict)
        print(f'Successfully loaded pretrained weights into {len(compatible)} layers.')

    def forward(self, x):
        return self.backbone(x)

class AttentionFusion(nn.Module):
    def __init__(self, feat_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feat_dim * 3, 128),
            nn.ReLU(),
            nn.Linear(128, 3),
            nn.Softmax(dim=1)
        )

    def forward(self, ax, cor, sag):
        combined = torch.cat([ax, cor, sag], dim=1)
        weights  = self.attention(combined)
        fused    = (weights[:, 0:1] * ax +
                    weights[:, 1:2] * cor +
                    weights[:, 2:3] * sag)
        return fused, weights

class FetalAgeModel(nn.Module):
    def __init__(self, pretrained_backbone: bool = True):
        super().__init__()
        self.encoder  = PlaneEncoder(pretrained=pretrained_backbone)
        feat_dim      = self.encoder.feat_dim
        self.fusion   = AttentionFusion(feat_dim)
        self.ga_min   = 19.0
        self.ga_max   = 42.0

        self.regressor = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, axial, coronal, sagittal):
        ax_f  = self.encoder(axial)
        cor_f = self.encoder(coronal)
        sag_f = self.encoder(sagittal)
        
        fused, weights = self.fusion(ax_f, cor_f, sag_f)
        
        age_norm = self.regressor(fused).squeeze(1)
        age_pred = age_norm * (self.ga_max - self.ga_min) + self.ga_min
        
        return age_pred, weights
