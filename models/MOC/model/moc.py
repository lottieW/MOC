from torch import nn
import torch
from .revin import RevIN
import torch.nn.functional as F
from mamba_ssm.modules.mamba_simple import Mamba 

class MOC(nn.Module):
    def __init__(self, configs, device):
        super(MOC, self).__init__()
        self.input_channels = configs.input_channels
        self.project_channels = configs.project_channels
        self.hidden_size_mamba = configs.hidden_size_mamba
        self.hidden_size = configs.hidden_size
        self.encoder_droppin = configs.encoder_dropin
        self.encoder_dropout = configs.dropout
        self.d_state = configs.d_state
        self.d_conv = configs.d_conv
        self.expand = configs.expand
        self.device = device

        self.n_kernel = configs.n_kernel
        self.window_size = configs.window_size
        self.lambda1 = configs.lambda1
        self.lambda2 = configs.lambda2

        
        # local variables
        self.conv = nn.Conv2d(1, self.n_kernel, (self.window_size, 1))
        self.dropout_local = nn.Dropout(self.encoder_droppin)
        self.fc1 = nn.Linear(self.n_kernel * self.input_channels, self.hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(self.hidden_size, self.project_channels)

        # global variables
        self.dropout = nn.Dropout(self.encoder_droppin)
        self.encoder = nn.Sequential(
            Mamba(d_model=self.input_channels, d_state=self.d_state, d_conv=self.d_conv, expand=self.expand),
            nn.LayerNorm(self.input_channels),
            nn.Linear(self.input_channels, self.hidden_size, bias=False),
            nn.ReLU(inplace=True),
            nn.Dropout(self.encoder_droppin),
            Mamba(d_model=self.hidden_size, d_state=self.d_state, d_conv=self.d_conv, expand=self.expand),
            nn.LayerNorm(self.hidden_size),
        )

        self.dropout_out = nn.Dropout(self.encoder_dropout)

        self.projection_head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 2, bias=False),
            nn.LayerNorm(self.hidden_size // 2),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_size // 2, self.project_channels, bias=False),
        )

        self.fuse_head = nn.Sequential(
            nn.Linear(2 * self.project_channels, self.project_channels),
            nn.ReLU(inplace=True),
            nn.LayerNorm(self.project_channels)
        )


    def forward(self, x, return_latent=True, training=True):
        
        feat_local = x
        feat_global = x

        # Local feature extraction

        feat_local = feat_local.unsqueeze(dim=1).contiguous()
        feat_local = F.relu(self.conv(feat_local))
        feat_local = self.dropout(feat_local)
        
        out = torch.flatten(feat_local, start_dim=1).contiguous()
        
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)

        # global feature extraction

        input_encoder = feat_global

        input_encoder = (input_encoder - input_encoder.mean(dim=1, keepdim=True)) / (input_encoder.std(dim=1, keepdim=True) + 1e-5)

        enc_hidden = self.encoder(input_encoder)
        enc_hidden = self.dropout_out(enc_hidden)

        hidden = self.projection_head(enc_hidden[:, -1, :])

        # fuse

        z = torch.cat([out, hidden], dim=1)
        z = self.fuse_head(z)       

        return  z


