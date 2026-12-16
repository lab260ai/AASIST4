import torch, torch.nn as nn, torch.nn.functional as F


# Res2Net block matching Residual_block output dimensions
class Res2NetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, scale=4, first=False):
        super().__init__()
        assert out_channels % scale == 0, "out_channels must be divisible by scale"
        self.scale = scale
        self.width = out_channels // scale
        self.first = first

        # Match Residual_block: bn1 before first conv (except for first block)
        if not self.first:
            self.bn1 = nn.BatchNorm2d(in_channels)

        # First conv: kernel=(2,3), padding=(1,1) -> H+1 (same as Residual_block.conv1)
        self.conv1 = nn.Conv2d(in_channels, out_channels,
                               kernel_size=(2, 3), padding=(1, 1), stride=1)
        self.selu = nn.SELU(inplace=True)

        # Res2Net multi-scale convolutions with kernel=3, padding=1 (preserves size)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.convs = nn.ModuleList([
            nn.Conv2d(self.width, self.width, kernel_size=3, stride=1, padding=1)
            for _ in range(scale - 1)  # first chunk passes through directly
        ])

        # Final conv: kernel=(2,3), padding=(0,1) -> H-1 (same as Residual_block.conv2)
        self.conv_final = nn.Conv2d(out_channels, out_channels,
                                    kernel_size=(2, 3), padding=(0, 1), stride=1)

        # Downsample for residual (same as Residual_block)
        self.downsample = False
        if in_channels != out_channels:
            self.downsample = True
            self.conv_downsample = nn.Conv2d(in_channels, out_channels,
                                             padding=(0, 1), kernel_size=(1, 3), stride=1)

    def forward(self, x):
        identity = x

        # Pre-activation (same as Residual_block)
        if not self.first:
            out = self.bn1(x)
            out = self.selu(out)
        else:
            out = x

        # First conv (H+1)
        out = self.conv1(out)

        # Res2Net multi-scale processing
        out = self.bn2(out)
        out = self.selu(out)

        xs = torch.chunk(out, self.scale, dim=1)
        ys = []
        for s in range(self.scale):
            if s == 0:
                # First chunk passes through directly
                ys.append(xs[s])
            else:
                # Add previous output to current chunk, then convolve
                ys.append(self.convs[s - 1](xs[s] + ys[s - 1]))
        out = torch.cat(ys, dim=1)

        # Final conv (H-1, compensates for conv1's H+1)
        out = self.conv_final(out)

        # Downsample identity if needed (same as Residual_block)
        if self.downsample:
            identity = self.conv_downsample(identity)

        out += identity
        return out


class Residual_block(nn.Module):
    def __init__(self, nb_filts, first=False):
        super().__init__()
        self.first = first

        if not self.first:
            self.bn1 = nn.BatchNorm2d(num_features=nb_filts[0])
        self.conv1 = nn.Conv2d(in_channels=nb_filts[0],
                               out_channels=nb_filts[1],
                               kernel_size=(2, 3),
                               padding=(1, 1),
                               stride=1)
        self.selu = nn.SELU(inplace=True)

        self.bn2 = nn.BatchNorm2d(num_features=nb_filts[1])
        self.conv2 = nn.Conv2d(in_channels=nb_filts[1],
                               out_channels=nb_filts[1],
                               kernel_size=(2, 3),
                               padding=(0, 1),
                               stride=1)

        if nb_filts[0] != nb_filts[1]:
            self.downsample = True
            self.conv_downsample = nn.Conv2d(in_channels=nb_filts[0],
                                             out_channels=nb_filts[1],
                                             padding=(0, 1),
                                             kernel_size=(1, 3),
                                             stride=1)

        else:
            self.downsample = False

    def forward(self, x):
        identity = x
        if not self.first:
            out = self.bn1(x)
            out = self.selu(out)
        else:
            out = x

        # print('out',out.shape)
        out = self.conv1(out)

        # print('aft conv1 out',out.shape)
        out = self.bn2(out)
        out = self.selu(out)
        # print('out',out.shape)
        out = self.conv2(out)
        # print('conv2 out',out.shape)

        if self.downsample:
            identity = self.conv_downsample(identity)

        out += identity
        # out = self.mp(out)
        return out


class Encoder(nn.Module):
    def __init__(self, filts):
        super().__init__()

        self.first_bn = nn.BatchNorm2d(num_features=1)
        self.first_bn1 = nn.BatchNorm2d(num_features=64)

        self.selu = nn.SELU(inplace=True)
        self.enc = nn.Sequential(
            nn.Sequential(Residual_block(nb_filts=filts[1], first=True)),
            nn.Sequential(Residual_block(nb_filts=filts[2])),
            nn.Sequential(Residual_block(nb_filts=filts[3])),
            nn.Sequential(Residual_block(nb_filts=filts[4])),
            nn.Sequential(Residual_block(nb_filts=filts[4])),
            nn.Sequential(Residual_block(nb_filts=filts[4]))
        )

    def forward(self, x):

        x = x.transpose(1, 2)
        x = x.unsqueeze(dim=1)

        x = F.max_pool2d(torch.abs(x), (3, 3))
        x = self.first_bn(x)
        x = self.selu(x)

        # # get embeddings using encoder
        # # (#bs, #filt, #spec, #seq)

        x = self.enc(x)

        x = self.first_bn1(x)
        x = self.selu(x)

        return x


class Res2NetEncoder(nn.Module):
    def __init__(self, filts, scale=4):
        super().__init__()
        self.first_bn = nn.BatchNorm2d(num_features=1)
        # Use dynamic channel size from filts instead of hardcoded 64
        self.first_bn1 = nn.BatchNorm2d(num_features=filts[4][1])
        self.selu = nn.SELU(inplace=True)
        self.enc = nn.Sequential(
            nn.Sequential(Res2NetBlock(filts[1][0], filts[1][1], scale=scale, first=True)),
            nn.Sequential(Res2NetBlock(filts[2][0], filts[2][1], scale=scale)),
            nn.Sequential(Res2NetBlock(filts[3][0], filts[3][1], scale=scale)),
            nn.Sequential(Res2NetBlock(filts[4][0], filts[4][1], scale=scale)),
            nn.Sequential(Res2NetBlock(filts[4][0], filts[4][1], scale=scale)),
            nn.Sequential(Res2NetBlock(filts[4][0], filts[4][1], scale=scale))
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = x.unsqueeze(dim=1)
        x = F.max_pool2d(torch.abs(x), (3, 3))
        x = self.first_bn(x)
        x = self.selu(x)
        x = self.enc(x)
        x = self.first_bn1(x)
        x = self.selu(x)
        return x


# ConvNeXt block matching Residual_block output dimensions
class ConvNeXtBlock(nn.Module):
    def __init__(self, in_channels, out_channels, first=False, drop_path=0.0):
        super().__init__()
        self.first = first
        self.drop_path = drop_path

        # Pre-activation (same as Residual_block)
        if not self.first:
            self.bn1 = nn.BatchNorm2d(in_channels)

        # First conv: kernel=(2,3), padding=(1,1) -> H+1
        # (same as Residual_block.conv1)
        self.conv1 = nn.Conv2d(in_channels, out_channels,
                               kernel_size=(2, 3), padding=(1, 1), stride=1)
        self.selu = nn.SELU(inplace=True)

        # ConvNeXt-style: LayerNorm -> Depthwise -> LayerNorm ->
        # Pointwise -> GELU -> Pointwise
        self.ln1 = nn.LayerNorm(out_channels)
        # Depthwise conv with kernel=7 (standard ConvNeXt),
        # using symmetric kernel to preserve spatial dims
        self.dwconv = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=7, padding=3, stride=1,
            groups=out_channels)  # Depthwise: groups=out_channels

        self.ln2 = nn.LayerNorm(out_channels)
        # Pointwise convolutions (1x1) for channel mixing
        self.pwconv1 = nn.Conv2d(out_channels, out_channels * 4,
                                 kernel_size=1, stride=1)
        self.gelu = nn.GELU()
        self.pwconv2 = nn.Conv2d(out_channels * 4, out_channels,
                                 kernel_size=1, stride=1)

        # Final conv: kernel=(2,3), padding=(0,1) -> H-1
        # (same as Residual_block.conv2)
        self.conv2 = nn.Conv2d(out_channels, out_channels,
                               kernel_size=(2, 3), padding=(0, 1), stride=1)

        # Downsample for residual (same as Residual_block)
        self.downsample = False
        if in_channels != out_channels:
            self.downsample = True
            self.conv_downsample = nn.Conv2d(
                in_channels, out_channels,
                padding=(0, 1), kernel_size=(1, 3), stride=1)
        self.in_channels, self.out_channels = in_channels, out_channels

    def forward(self, x):
        identity = x

        # Pre-activation (same as Residual_block)
        if not self.first:
            # print(self.in_channels, self.out_channels, x.shape, self.bn1.weight.shape)
            out = self.bn1(x)
            out = self.selu(out)
        else:
            out = x

        # First conv (H+1)
        out = self.conv1(out)

        # ConvNeXt-style processing
        # LayerNorm expects (N, C, H, W) -> permute to (N, H, W, C)
        B, C, H, W = out.shape
        out_ln = out.permute(0, 2, 3, 1)  # (N, H, W, C)
        out_ln = self.ln1(out_ln)
        out_ln = out_ln.permute(0, 3, 1, 2)  # (N, C, H, W)

        # Depthwise convolution
        out = self.dwconv(out_ln)

        # Second LayerNorm
        out_ln = out.permute(0, 2, 3, 1)  # (N, H, W, C)
        out_ln = self.ln2(out_ln)
        out_ln = out_ln.permute(0, 3, 1, 2)  # (N, C, H, W)

        # Pointwise convolutions with GELU
        out = self.pwconv1(out_ln)
        out = self.gelu(out)
        out = self.pwconv2(out)

        # Final conv (H-1, compensates for conv1's H+1)
        out = self.conv2(out)

        # Downsample identity if needed (same as Residual_block)
        if self.downsample:
            identity = self.conv_downsample(identity)

        out += identity
        return out


class ConvNeXtEncoder(nn.Module):
    def __init__(self, filts, drop_path_rate=0.0):
        super().__init__()
        print("hello from convnext encoder")
        self.first_bn = nn.BatchNorm2d(num_features=1)
        # Use dynamic channel size from filts instead of hardcoded 64
        self.first_bn1 = nn.BatchNorm2d(num_features=filts[4][1])
        self.selu = nn.SELU(inplace=True)

        # Create drop_path rates for each block (linearly increasing)
        num_blocks = 6
        dpr = [drop_path_rate * (i / (num_blocks - 1))
               for i in range(num_blocks)]

        self.enc = nn.Sequential(
            nn.Sequential(ConvNeXtBlock(
                filts[1][0], filts[1][1], first=True, drop_path=dpr[0])),
            nn.Sequential(ConvNeXtBlock(
                filts[2][0], filts[2][1], drop_path=dpr[1])),
            nn.Sequential(ConvNeXtBlock(
                filts[3][0], filts[3][1], drop_path=dpr[2])),
            nn.Sequential(ConvNeXtBlock(
                filts[4][0], filts[4][1], drop_path=dpr[3])),
            nn.Sequential(ConvNeXtBlock(
                filts[4][0], filts[4][1], drop_path=dpr[4])),
            nn.Sequential(ConvNeXtBlock(
                filts[4][0], filts[4][1], drop_path=dpr[5]))
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = x.unsqueeze(dim=1)
        x = F.max_pool2d(torch.abs(x), (3, 3))
        x = self.first_bn(x)
        x = self.selu(x)
        x = self.enc(x)
        x = self.first_bn1(x)
        x = self.selu(x)
        return x
