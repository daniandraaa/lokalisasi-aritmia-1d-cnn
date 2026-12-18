"""Dua model ablasi yang identik dengan CNN-PatchTST V14 kecuali komponen yang dibuang."""
import torch
from torch import nn
from research_v3.models import complete_patches
from research_v4.models import PatientModel, build_model
from src.models.cnn import CNNFeatureExtractor, PositionalEncoding


def head(d, config):
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.ReLU(inplace=True),
                         nn.Dropout(config['fc_dropout']), nn.Linear(d // 2, config['n_classes']))


def cnn_stride(config):
    return 2 ** len(config['cnn_kernels'])  # satu max-pool 2 per lapisan konvolusi


class CNNOnly(nn.Module):
    """CNN identik hybrid; fitur dirata-rata sepanjang waktu (tanpa Transformer)."""

    def __init__(self, config):
        super().__init__()
        self.dimension = config['cnn_channels'][-1]
        self.cnn = CNNFeatureExtractor(config['n_leads'], config['cnn_channels'], config['cnn_kernels'])
        self.classifier = head(self.dimension, config)

    def forward(self, inputs):
        pooled = self.cnn(inputs).mean(-1)
        return pooled, self.classifier(pooled)


class PatchTSTOnly(nn.Module):
    """Patch transformer tanpa CNN: 20 patch x 128 ms sinyal mentah (12 sadapan digabung) -> proyeksi linear.

    Grid token, positional encoding, Transformer, pooling berbobot dan head identik CNN-PatchTST V14.
    Bukan PatchTST channel-independent asli.
    """

    def __init__(self, config):
        super().__init__()
        d = self.dimension = config['cnn_channels'][-1]
        self.patch_samples = cnn_stride(config) * config['patch_size']
        self.patch_proj = nn.Linear(self.patch_samples * config['n_leads'], d)
        self.pos_enc = PositionalEncoding(d, dropout=config['transformer_dropout'])
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=config['transformer_heads'], dim_feedforward=d * 4,
                                           dropout=config['transformer_dropout'], batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=config['transformer_layers'])
        self.classifier = head(d, config)

    def forward(self, inputs):
        patches, weights = complete_patches(inputs.permute(0, 2, 1), self.patch_samples)
        tokens = self.transformer(self.pos_enc(self.patch_proj(patches)))
        pooled = (tokens * weights[None, :, None]).sum(1) / weights.sum()
        return pooled, self.classifier(pooled)


ARCHITECTURES = {'cnn_only': 'CNN saja', 'patchtst_only': 'PatchTST saja', 'cnn_patchtst': 'CNN-PatchTST'}


def build(name, config):
    if name == 'cnn_only':
        return PatientModel(CNNOnly(config), 'mean', config['n_classes'])
    if name == 'patchtst_only':
        return PatientModel(PatchTSTOnly(config), 'mean', config['n_classes'])
    if name == 'cnn_patchtst':
        return build_model('patchtst', 'mean', config, {})
    raise ValueError(name)
