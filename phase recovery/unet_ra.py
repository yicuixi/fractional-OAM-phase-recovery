import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        # F_g: number of channels in upsampled features
        # F_l: number of channels in skip connection features
        # F_int: number of channels in intermediate layer
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels)
            )
        
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = self.relu(out)
        return out

class ResAttUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, features=[64, 128, 256, 512]):
        super().__init__()
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.attention_gates = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder
        in_ch = in_channels
        for feat in features:
            self.encoder.append(ResidualBlock(in_ch, feat))
            in_ch = feat

        # Bottleneck
        self.bottleneck = ResidualBlock(features[-1], features[-1]*2)

        # Decoder
        features = features[::-1]  # Reverse feature list
        for i in range(len(features)):
            # Attention gate: g is upsampled features, x is skip connection
            if i == 0:
                self.attention_gates.append(
                    AttentionGate(F_g=features[i], F_l=features[i], F_int=features[i]//2)
                )
            else:
                self.attention_gates.append(
                    AttentionGate(F_g=features[i], F_l=features[i], F_int=features[i]//2)
                )
            
            # Upsample
            if i == 0:
                self.decoder.append(
                    nn.ConvTranspose2d(features[i]*2, features[i], kernel_size=2, stride=2)
                )
            else:
                self.decoder.append(
                    nn.ConvTranspose2d(features[i-1], features[i], kernel_size=2, stride=2)
                )
            
            # Residual block
            self.decoder.append(ResidualBlock(features[i]*2, features[i]))

        # Final convolution
        self.final_conv = nn.Conv2d(features[-1], out_channels, kernel_size=1)

    def forward(self, x):
        skip_connections = []
        
        # Encoder
        for enc in self.encoder:
            x = enc(x)
            skip_connections.append(x)
            x = self.pool(x)
        
        x = self.bottleneck(x)
        
        # Decoder
        skip_connections = skip_connections[::-1]  # Reverse skip connections list
        
        for idx in range(0, len(self.decoder), 2):
            x = self.decoder[idx](x)  # Upsample
            skip = skip_connections[idx//2]
            
            # Attention gate
            attention_skip = self.attention_gates[idx//2](x, skip)
            
            # Concatenate
            x = torch.cat((attention_skip, x), dim=1)
            x = self.decoder[idx+1](x)  # Residual block
        
        x = self.final_conv(x)
        return x

if __name__ == "__main__":
    # Test code
    model = ResAttUNet()
    x = torch.randn(1, 3, 256, 256)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
