import torch
from torch import nn
from torch.autograd import Variable
import torch.nn.functional as F
import torchaudio
import numpy as np
import math
from pathlib import Path


# Utility classes
class ChanelWiseStats(nn.Module):
    """Compute channel-wise statistics (mean and std)"""
    def __init__(self):
        super(ChanelWiseStats, self).__init__()
    
    def forward(self, x):
        # x shape: [batch, channels, height, width]
        mean = x.mean(dim=[2, 3], keepdim=False)  # [batch, channels]
        std = x.std(dim=[2, 3], keepdim=False)    # [batch, channels]
        stats = torch.stack([mean, std], dim=1)   # [batch, 2, channels]
        return stats


class View(nn.Module):
    """Reshape tensor"""
    def __init__(self, *shape):
        super(View, self).__init__()
        self.shape = shape
    
    def forward(self, x):
        return x.view(*self.shape)


class SincConv_fast(nn.Module):
    @staticmethod
    def to_mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    @staticmethod
    def to_hz(mel):
        return 700 * (10 ** (mel / 2595) - 1)

    def __init__(self, out_channels, kernel_size, sample_rate=16000, in_channels=1,
                 stride=1, padding=0, dilation=1, bias=False, groups=1, min_low_hz=0, min_band_hz=0):

        super(SincConv_fast,self).__init__()

        if in_channels != 1:
            msg = "SincConv only support one input channel (here, in_channels = {%i})" % (in_channels)
            raise ValueError(msg)

        self.out_channels = out_channels
        self.kernel_size = kernel_size

        if kernel_size%2==0:
            self.kernel_size=self.kernel_size+1

        self.stride = stride
        self.padding = padding
        self.dilation = dilation

        if bias:
            raise ValueError('SincConv does not support bias.')
        if groups > 1:
            raise ValueError('SincConv does not support groups.')

        self.sample_rate = sample_rate
        self.min_low_hz = min_low_hz
        self.min_band_hz = min_band_hz

        low_hz = 0
        high_hz = self.sample_rate / 2 - (self.min_low_hz + self.min_band_hz)

        mel = np.linspace(self.to_mel(low_hz),
                          self.to_mel(high_hz),
                          self.out_channels + 1)
        hz = self.to_hz(mel)

        self.low_hz_ = nn.Parameter(torch.Tensor(hz[:-1]).view(-1, 1))

        self.band_hz_ = nn.Parameter(torch.Tensor(np.diff(hz)).view(-1, 1))
        n_lin=torch.linspace(0, (self.kernel_size/2)-1, steps=int((self.kernel_size/2)))
        self.window_=0.54-0.46*torch.cos(2*math.pi*n_lin/self.kernel_size);

        n = (self.kernel_size - 1) / 2.0
        self.n_ = 2*math.pi*torch.arange(-n, 0).view(1, -1) / self.sample_rate

    def forward(self, waveforms):

        self.n_ = self.n_.to(waveforms.device)


        self.window_ = self.window_.to(waveforms.device)

        low = self.min_low_hz  + torch.abs(self.low_hz_)

        high = torch.clamp(low + self.min_band_hz + torch.abs(self.band_hz_),self.min_low_hz,self.sample_rate/2)
        band=(high-low)[:,0]

        f_times_t_low = torch.matmul(low, self.n_)
        f_times_t_high = torch.matmul(high, self.n_)

        band_pass_left=((torch.sin(f_times_t_high)-torch.sin(f_times_t_low))/(self.n_/2))*self.window_
        band_pass_center = 2*band.view(-1,1)
        band_pass_right= torch.flip(band_pass_left,dims=[1])

        band_pass=torch.cat([band_pass_left,band_pass_center,band_pass_right],dim=1)


        band_pass = band_pass / (2*band[:,None])

        self.filters = (band_pass).view(
            self.out_channels, 1, self.kernel_size)

        return F.conv1d(waveforms, self.filters, stride=self.stride,
                        padding=self.padding, dilation=self.dilation,
                         bias=None, groups=1)


class ResBlock(nn.Module):
    def __init__(self, nb_filts, first=False):
        super().__init__()
        # for first res block in net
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

        self.mp = nn.MaxPool2d((1, 3))

    def forward(self, x):
        # original sample save
        original_x = x

        if not self.first:
            out = self.bn1(x)
            out = self.selu(out)

        else:
            out = x

        out = self.conv1(x)

        out = self.bn2(out)
        out = self.selu(out)
        out = self.conv2(out)

        # resizing original sample in case of size diff with out
        if self.downsample:
            original_x = self.conv_downsample(original_x)

        # adding original sample in the end of res block
        out += original_x
        out = self.mp(out)
        return out


class SE_Block(nn.Module):
    "credits: https://github.com/moskomule/senet.pytorch/blob/master/senet/se_module.py#L4"

    def __init__(self, c, r=8):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(c, c // r, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c // r, c, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        bs, c, _, _ = x.shape
        y = self.squeeze(x).view(bs, c)
        y = self.excitation(y).view(bs, c, 1, 1)
        return x * y.expand_as(x)


class Res2Block(nn.Module):
    def __init__(self, nb_filts, first=False, nums=4):
        super(Res2Block, self).__init__()
        self.nb_filts = nb_filts
        self.conv1 = nn.Conv2d(in_channels=nb_filts[0],
                               out_channels=nb_filts[1],
                               kernel_size=1,
                               padding=0,
                               stride=1)
        self.bn1 = nn.BatchNorm2d(num_features=nb_filts[1])
        self.relu = nn.ReLU(inplace=True)
        self.nums = nums
        self.SE = SE_Block(nb_filts[1])

        convs = []
        bns = []

        for i in range(self.nums):
            convs.append(nn.Conv2d(in_channels=(nb_filts[1] // self.nums),
                                   out_channels=(nb_filts[1] // self.nums),
                                   kernel_size=3,
                                   stride=1,
                                   padding=1))
            bns.append(nn.BatchNorm2d((nb_filts[1] // self.nums)))

        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)

        self.conv3 = nn.Conv2d(in_channels=nb_filts[1],
                               out_channels=nb_filts[1],
                               kernel_size=1,
                               padding=0,
                               stride=1)
        self.bn3 = nn.BatchNorm2d(nb_filts[1])

        if nb_filts[0] != nb_filts[1]:
            self.downsample = True
            self.conv_downsample = nn.Conv2d(in_channels=nb_filts[0],
                                             out_channels=nb_filts[1],
                                             padding=(0, 1),
                                             kernel_size=(1, 3),
                                             stride=1)
        else:
            self.downsample = False

        self.mp = nn.MaxPool2d((1, 3))

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        spx = torch.split(out, self.nb_filts[1] // self.nums, 1)
        for i in range(self.nums):
            if i == 0:
                sp = spx[i]
            else:
                sp += spx[i]
            sp = self.convs[i](sp)
            sp = self.bns[i](sp)

            if i == 0:
                out = sp
            else:
                out = torch.cat((out, sp), 1)
        out = self.conv3(out)
        out = self.bn3(out)
        out = self.SE(out)

        if self.downsample:
            residual = self.conv_downsample(residual)
        out += residual
        out = self.relu(out)
        out = self.mp(out)
        return out


class Encoder(nn.Module):
    def __init__(self, d_args, _block=Res2Block):
        super().__init__()

        self.d_args = d_args
        filts = d_args["filts"]

        self.first_bn = nn.BatchNorm2d(num_features=1)
        self.selu = nn.SELU(inplace=True)

        self.sinc_conv = SincConv_fast(out_channels=filts[0],
                              kernel_size=d_args["first_conv"],
                              )
        
        # Check which block type to use based on structure
        if _block == Res2Block:
            self.res_encoder = nn.Sequential(
                nn.Sequential(_block(nb_filts=filts[1], first=True)),
                nn.Sequential(_block(nb_filts=filts[2])),
                nn.Sequential(_block(nb_filts=filts[3])),
                nn.Sequential(_block(nb_filts=filts[4])),
                nn.Sequential(_block(nb_filts=filts[4])),
                nn.Sequential(_block(nb_filts=filts[4]))
            )
        else:
            # For ResBlock, no nested Sequential
            self.res_encoder = nn.Sequential(
                _block(nb_filts=filts[1], first=True),
                _block(nb_filts=filts[2]),
                _block(nb_filts=filts[3]),
                _block(nb_filts=filts[4]),
                _block(nb_filts=filts[4]),
                _block(nb_filts=filts[4])
            )

    def forward(self, x):
        x = x.unsqueeze(1)

        x = self.sinc_conv(x)
        x = x.unsqueeze(dim=1)

        x = F.max_pool2d(torch.abs(x), (3, 3))
        x = self.first_bn(x)
        x = self.selu(x)

        e = self.res_encoder(x)
        return e


class PrimaryCapsules(nn.Module):
    """
    This class create capsules and makes
    forward propagation through them
    """

    def __init__(self, num_capsules=10):
        super(PrimaryCapsules, self).__init__()

        self.num_capsules = num_capsules

        self.capsules = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 16, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(),
                ChanelWiseStats(),
                nn.Conv1d(2, 8, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm1d(8),
                nn.Conv1d(8, 1, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm1d(1),
                View(-1, 8)
            )
            for _ in range(num_capsules)
        ])

    def forward(self, x):
        results = [capsule(x) for capsule in self.capsules]
        result = torch.stack(results, dim=-1)
        return result


class RoutingMechanism(nn.Module):
    def __init__(self,
                 gpu_id,
                 num_input_capsules,
                 num_output_capsules,
                 data_in,
                 data_out,
                 num_iterations=2):
        super(RoutingMechanism, self).__init__()

        self.gpu_id = gpu_id
        self.num_iterations = num_iterations
        self.route_weights = nn.Parameter(torch.randn(
            num_output_capsules, num_input_capsules,
            data_out, data_in
        ))

    def squash(self, x, dim):
        squared_norm = (x ** 2).sum(dim=dim, keepdim=True)
        scale = squared_norm / (1 + squared_norm)
        return scale * x / (torch.sqrt(squared_norm))

    def forward(self, x, random, dropout, random_size=0.01):
        # x[batch, data, in_caps]

        x = x.transpose(2, 1)
        # x[batch, in_caps, data]

        if random:
            noise = Variable(random_size * torch.randn(*self.route_weights.size()))
            if self.gpu_id >= 0:
                noise = noise.cuda(self.gpu_id)
            route_weights = self.route_weights + noise  # w_ji + rand(size(w_ji))
        else:
            route_weights = self.route_weights

        priors = route_weights[:, None, :, :, :] @ x[None, :, :, :, None]

        # route_weights[out_caps, 1,     in_caps, data_out, data_in]
        # x            [1,        batch, in_caps, data_in, 1]
        # priors       [out_caps, batch, in_caps, data_out, 1]

        priors = self.squash(priors.transpose(1, 0), dim=3)  # sqush(w_ij u_i)
        # priors[batch, out_caps, in_caps, data_out, 1]

        if dropout > 0.0:
            drop = Variable(torch.FloatTensor(*priors.size())).bernoulli(1.0 - dropout)
            if self.gpu_id >= 0:
                drop = drop.cuda(self.gpu_id)
            priors = priors * drop

        logits = Variable(torch.zeros(*priors.size()))  # initialization b_ij =
        # logits[batch,out_caps,in_caps, data_out,1]

        if self.gpu_id >= 0:
            logits = logits.cuda(self.gpu_id)

        num_iterations = self.num_iterations

        for i in range(num_iterations):  # for r iterations do
            probs = F.softmax(logits, dim=2)  # a_j = softmax(b_j)
            outputs = self.squash((probs * priors).sum(dim=2, keepdim=True), dim=3)  # v_j=squash(a_ji * u_ji)

            logits = priors * outputs  # b_ij = v_j*u_ji

        # outputs[b, out_caps, 1, data_out, 1]
        outputs = outputs.squeeze()

        if len(outputs.shape) == 3:
            outputs = outputs.transpose(2, 1).contiguous()
        else:
            outputs = outputs.unsqueeze_(dim=0).transpose(2, 1).contiguous()

        return outputs


class CapsuleNet(nn.Module):
    """
    Switch model to eval mode during validation/inference.
    """
    def __init__(self, num_class, gpu_id, d_args, num_capsules=3, num_iterations=3, _block=Res2Block):
        super(CapsuleNet, self).__init__()

        self.num_class = num_class
        self.extractor = Encoder(d_args, _block=_block)
        self.fea_ext = PrimaryCapsules(num_capsules=num_capsules)
        self.routing_stats = RoutingMechanism(gpu_id=gpu_id,
                                              num_input_capsules=num_capsules,
                                              num_output_capsules=2,
                                              data_in=8,
                                              data_out=4,
                                              num_iterations=num_iterations)

    def forward(self, x, random=True, dropout=0.05, random_size=0.01):
        z = self.extractor(x)
        z = self.fea_ext(z)
        z = self.routing_stats(z, random, dropout, random_size=random_size)
        class_ = z.detach()
        class_ = class_.mean(dim=1)
        return z, class_


def load_audio(audio_path, target_sr=16000, max_samples=64600):
    """
    Load and preprocess audio file
    - Resample to target_sr
    - Trim or pad to max_samples length
    """
    waveform, sr = torchaudio.load(audio_path)
    
    # Convert to mono if stereo
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    
    # Resample if needed
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        waveform = resampler(waveform)
    
    # Trim or pad to max_samples
    if waveform.shape[1] > max_samples:
        waveform = waveform[:, :max_samples]
    elif waveform.shape[1] < max_samples:
        pad_length = max_samples - waveform.shape[1]
        waveform = F.pad(waveform, (0, pad_length))
    
    return waveform.squeeze(0)  # Remove channel dimension


def main():
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Model configuration
    d_args = {
        "nb_samp": 64600,
        "first_conv": 128,
        "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]]
    }
    
    num_class = 2
    gpu_id = 0 if torch.cuda.is_available() else -1
    num_capsules = 30
    num_iterations = 2
    
    # Model path
    model_dir = Path(__file__).parent
    model_path = model_dir / "new_capsules_changed_sinc_layer.pth"
    
    # Audio directory
    audio_dir = Path("/home/basil/audio_deepfakes/wavs")
    
    # Load model
    print("\nLoading model...")
    model = CapsuleNet(
        num_class=num_class,
        gpu_id=gpu_id,
        d_args=d_args,
        num_capsules=num_capsules,
        num_iterations=num_iterations,
        _block=ResBlock  # Use ResBlock instead of Res2Block
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    print("Model loaded successfully!")
    
    # Get all wav files
    wav_files = sorted(audio_dir.glob("*.wav"))
    
    print(f"\nFound {len(wav_files)} audio files")
    print("="*70)
    
    # Process each file
    with torch.no_grad():
        for wav_file in wav_files:
            try:
                # Load and preprocess audio
                waveform = load_audio(wav_file, target_sr=16000, max_samples=64600)
                waveform = waveform.unsqueeze(0).to(device)  # Add batch dimension
                
                # Forward pass (set random=False and dropout=0.0 for inference)
                output, class_output = model(waveform, random=False, dropout=0.0)
                
                # Get probabilities from class_output
                probs = torch.softmax(class_output, dim=1)
                pred_class = torch.argmax(probs, dim=1).item()
                confidence = probs[0, pred_class].item()
                
                # Print results
                label = "FAKE" if pred_class == 1 else "REAL"
                print(f"{wav_file.name:40s} | Prediction: {label:4s} | Confidence: {confidence:.4f}")
                print(f"  Probabilities - Real: {probs[0,0]:.4f}, Fake: {probs[0,1]:.4f}")
                
            except Exception as e:
                print(f"Error processing {wav_file.name}: {e}")
                import traceback
                traceback.print_exc()
    
    print("="*70)
    print("Inference complete!")


if __name__ == "__main__":
    main()

