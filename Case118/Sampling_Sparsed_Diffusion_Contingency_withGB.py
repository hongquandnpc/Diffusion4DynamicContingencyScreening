import os
import datetime
import math
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch.optim import Adam

from utils import TrainingRebuilder, Handler

import gc
torch.cuda.empty_cache()
gc.collect()

# Model Hyperparameters
""" FOLDERS """
# Determine the working study case, i.e. case30,...
study_case = 'Case118'   # Uppercase first letter to align with folder name

# Get directory path
"""
Please set the Main_path to the directory where you put the code and data folders.
"""
Main_path = os.path.dirname(os.path.abspath(__file__))

checkpoint_path = os.path.join(Main_path, f'checkpoint')

dataset_path = os.path.join(Main_path, f'Data_born/')

"""
The checkpoint file can be downloaded from the link below:
https://1drv.ms/f/c/7ef3614d7e315f3c/IgAZ8jNJpkOmQpDHRjF5N29IAehNDRIeCnEde0wYolpLZD4?e=b2Og0L
"""
checkpoint_file = os.path.join(checkpoint_path, 'best_checkpoint_case118_good.pth')


print(Main_path)
print(dataset_path)
print(checkpoint_file)
if not (os.path.exists(dataset_path) and os.path.exists(checkpoint_file)):
    raise Exception("Dataset path does not exist!")

Train_file = [
                #'Sparse_Training_case118_1000samples_rng0.csv',
                #'Sparse_Training_case118_1000samples_rng1.csv',   # load multiplier ~ 0.5 - 1.5
                #'Sparse_Training_case118_1000samples_rng2.csv',
                #'Sparse_Training_case118_1000samples_rng3.csv',
                #'Sparse_Training_case118_1000samples_rng4.csv',
                #'Sparse_Training_case118_1000samples_rng5.csv',
             ]

Test_file = ['Sparse_Testing_case118_100samples_rng1000.csv',        # load multiplier ~ 0.5 - 1.5
             ]

Test_Lambda_file = ['Sparse_Testing_Lambda_case118_100samples_rng100.csv',        # load multiplier ~ 0.5 - 1.5
             ]

cuda = True
DEVICE = torch.device("cuda:0" if cuda else "cpu")

timestep_embedding_dim = 256
n_layers = 8

hidden_dim = 256
n_timesteps = 1000
beta_minmax=[1e-5, 1e-2]
init_features = 12

scaleX = 1000.0  # scaling factor for input data: P, Q: 10x closest to the max value

train_batch_size = 32

# Training parameters
test_batch_size = 100
inference_batch_size = 100
lr = 1e-3
epochs = 1000000
early_stopping_patience = 1000
early_stopping_beginning = 1000
speedup_early_stopping_patience = 1000  # patience for early stopping for pretraining after improvement
max_shuffles = 5  # maximum number of shuffles during training

# Assign a threshold to validate the prediction: the rank of the contingency 
# less than the threshold rank of the contingencies in the test data will be 
# counted as a successful prediction
threshold = 0.5

seed = sum(datetime.datetime.now().timetuple())  # generate a random seed based on the current time
print(f"Random seed: {seed}")
hidden_dims = [hidden_dim for _ in range(n_layers)]
torch.manual_seed(seed)
np.random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
"""

STEP 1: LOAD DATASET

"""

### Obtaining data from sources ###
from utils import TensorPatcher

# Define the function to make scaling
def scale(X, scaleX=scaleX):
    return X/scaleX

def scale_zero_one(X):
    x_min = X.amin(axis=(0,1,2,3), keepdim=True)
    x_max = X.amax(axis=(0,1,2,3), keepdim=True)
    X = (X - x_min) / (x_max - x_min + 1e-8)
    return X

# Define the function to obtain the testing data
def Obtain_Merge(file_name, Data_path):
    # Load sparsed data    
    df = pd.read_csv(Data_path + file_name, header=None)
    
    # Rebuild original data from sparsed data by TrainingRebuilder
    rebuilder = TrainingRebuilder(df)
    X_set, Y_set, Z_set = rebuilder.rebuild_with_GB()
    N_bus, N_gen, N_branch, *_ = rebuilder.get_info()

    # Scale the P_b sample
    P_b = scale(X_set[:,:1,:,:])
    #P_b_patch = patcher.patch_tensor(P_b)

    # Scale the Q_b sample
    Q_b = scale(X_set[:,1:2,:,:])
    #Q_b_patch = patcher.patch_tensor(Q_b)

    # Scale the G_b sample
    G_b = scale_zero_one(X_set[:,2:3,:,:])
    #G_b_patch = patcher.patch_tensor(G_b)

    # Scale the B_b sample
    B_b = scale_zero_one(X_set[:,3:4,:,:])
    #B_b_patch = patcher.patch_tensor(B_b)

    # the P_cr sample
    P_cr = scale(Y_set[:,:1,:,:])
    #P_cr_patch = patcher.patch_tensor(P_cr)

    # the Q_cr sample
    Q_cr = scale(Y_set[:,1:2,:,:])
    #Q_cr_patch = patcher.patch_tensor(Q_cr)

    # the G_cr sample
    G_cr = scale_zero_one(Y_set[:,2:3,:,:])
    #G_cr_patch = patcher.patch_tensor(G_cr)

    # the B_cr sample
    B_cr = scale_zero_one(Y_set[:,3:4,:,:])
    #B_cr_patch = patcher.patch_tensor(B_cr)

    # Extract branch status without scaling
    branch_status_X = X_set[:,4:,:,:]
    branch_status_Y = Y_set[:,4:,:,:]

    # Group base to X and critic to Y
    X_set = np.concatenate((P_b, Q_b, G_b, B_b, branch_status_X), axis=1)
    Y_set = np.concatenate((P_cr, Q_cr, G_cr, B_cr, branch_status_Y), axis=1)

    return [X_set, Y_set, Z_set]


# Define the function to obtain the ranked contingency from testing data
def Extract_ranked_testdata(file_name, Data_path):
        
    df = pd.read_csv(Data_path + file_name, header=None)
    
    # Rebuild original data from sparsed data by TrainingRebuilder
    rebuilder = TrainingRebuilder(df)
    X_set, Y_set = rebuilder.rebuild_test_lambda()

    # Retrieve the metadata
    num_samples = rebuilder.__len__()
    N_bus, N_gen, N_branch, *_ = rebuilder.get_info()

    # Scale the P_b sample
    P_b = scale(X_set[:,:1,:,:])
    
    # Scale the Q_b sample
    Q_b = scale(X_set[:,1:2,:,:])
        
    # Extract branch status without scaling
    branch_status_X = X_set[:,2:,:,:]

    # Group base to X and critic to Y
    X_set = np.concatenate((P_b, Q_b, branch_status_X), axis=1)

    # Generate the branch dict for each sample in the test data
    branch_dict = []

    for i in range(num_samples):
        branch_dict_iter = {}
        for j in range(N_branch//3):
            lambda_val = Y_set[i, 3*j]
            from_bus = Y_set[i, 3*j + 1].item()
            to_bus = Y_set[i, 3*j + 2].item()
            if lambda_val not in branch_dict_iter:
                branch_dict_iter[lambda_val] = []
            branch_dict_iter[lambda_val].append((from_bus, to_bus))
            
        # Sort the branch_dict_iter by lambda values
        branch_dict_iter = dict(sorted(branch_dict_iter.items()))

        # Generate a new dict to append the branch dict at each iteration
        branch_dict.append({i+1: branch_dict_iter})

    return branch_dict

from torch.utils.data import TensorDataset, DataLoader, random_split

""" Load the dataset """
def load_dataset(file_name, Data_path, batch_size=train_batch_size, training=True):
    # Obtain the data from the sources
    [X_set, Y_set, Z_set] = Obtain_Merge(file_name, Data_path)

    # Convert X_set and Y_set to PyTorch tensors
    X_tensor = torch.tensor(X_set, dtype=torch.float32)
    Y_tensor = torch.tensor(Y_set, dtype=torch.float32)
    if training:
        Z_tensor = Z_set.detach().clone().requires_grad_(True)

        # Create a TensorDataset
        dataset = TensorDataset(X_tensor, Y_tensor, Z_tensor)

        return DataLoader(dataset, batch_size=batch_size, shuffle=False)
    else:
        # Create a TensorDataset
        dataset = TensorDataset(X_tensor, Y_tensor)

        return DataLoader(dataset, batch_size=batch_size, shuffle=False)

"""

STEP 2: DEFINE THE DIFFUSION MODEL

"""

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device, dtype=torch.float32) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

from collections import OrderedDict

class UNet(nn.Module):
    def __init__(self, in_channels, out_channels, init_features=6):
        super(UNet, self).__init__()

        features = init_features
        # Encoder x_target noised
        self.encoder1 = UNet._block(in_channels, features, name="enc1")
        self.pool1 = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        self.encoder2 = UNet._block(features, features * 4, name="enc2")
        self.pool2 = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        self.encoder3 = UNet._block(features * 4, features * 8, name="enc3")
        self.pool3 = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        self.encoder4 = UNet._block(features * 8, features * 16, name="enc4")
        self.pool4 = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        self.encoder5 = UNet._block(features * 16, features * 32, name="enc5")
        self.pool5 = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)

        # Encoder x_base without noise
        self.encoder11 = UNet._block(in_channels, features, name="enc1")
        self.pool11 = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        self.encoder22 = UNet._block(features, features * 4, name="enc2")
        self.pool22 = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        self.encoder33 = UNet._block(features * 4, features * 8, name="enc3")
        self.pool33 = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        self.encoder44 = UNet._block(features * 8, features * 16, name="enc4")
        self.pool44 = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        self.encoder55 = UNet._block(features * 16, features * 32, name="enc5")
        self.pool55 = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)

        # bottleneck
        self.bottleneck = UNet._block(features * 32, features * 64, name="bottleneck")
        self.bottleneckkk = UNet._block(features * 32, features * 64, name="bottleneck_x_base")

        self.upconv5 = nn.ConvTranspose2d(
            features * 64, features * 32, kernel_size=3, stride=2, padding=1
        )
        self.decoder5 = UNet._block((features * 32) * 2, features * 32, name="dec5")
        self.upconv4 = nn.ConvTranspose2d(
            features * 32, features * 16, kernel_size=3, stride=2, padding=1
        )
        self.decoder4 = UNet._block((features * 16) * 2, features * 16, name="dec4")
        self.upconv3 = nn.ConvTranspose2d(
            features * 16, features * 8, kernel_size=3, stride=2, padding=1
        )
        self.decoder3 = UNet._block((features * 8) * 2, features * 8, name="dec3")
        self.upconv2 = nn.ConvTranspose2d(
            features * 8, features * 4, kernel_size=3, stride=2, padding=1
        )
        self.decoder2 = UNet._block((features * 4) * 2, features * 4, name="dec2")
        self.upconv1 = nn.ConvTranspose2d(
            features * 4, features, kernel_size=3, stride=2, padding=1
        )
        self.decoder1 = UNet._block(features * 2, features, name="dec1")

        self.conv = nn.Conv2d(
            in_channels=features, out_channels=out_channels, kernel_size=1
        )

    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))
        
        bottleneck = self.bottleneck(self.pool6(enc4))

        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)
        return torch.sigmoid(self.conv(dec1))

    @staticmethod
    def _block(in_channels, features, name):
        return nn.Sequential(
            OrderedDict(
            [
            (name + "conv1", nn.Conv2d(in_channels, features, kernel_size=3, padding=1, bias=False)),
            (name + "norm1", nn.BatchNorm2d(features)),
            (name + "dropout1", nn.Dropout2d(0.1)),
            (name + "tanh1", nn.Tanh()),
            (name + "conv2", nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False)),
            (name + "norm2", nn.BatchNorm2d(features)),
            (name + "dropout2", nn.Dropout2d(0.1)),
            (name + "tanh2", nn.Tanh()),
            (name + "conv3", nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False)),
            (name + "norm3", nn.BatchNorm2d(features)),
            (name + "dropout3", nn.Dropout2d(0.1)),
            (name + "tanh3", nn.Tanh()),
            (name + "conv4", nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False)),
            (name + "norm4", nn.BatchNorm2d(features)),
            (name + "dropout4", nn.Dropout2d(0.1)),
            (name + "tanh4", nn.Tanh()),
            (name + "conv5", nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False)),
            (name + "norm5", nn.BatchNorm2d(features)),
            (name + "dropout5", nn.Dropout2d(0.1)),
            (name + "tanh5", nn.Tanh()),
            ]
            )
        )

"""

STEP 3: DEFINE DENOISER AND DIFFUSION CLASS

Denoiser and Diffusion class is adapted from the implementation of Jackson-Kang' denoising diffusion pytorch:
https://github.com/Jackson-Kang/Pytorch-Diffusion-Model-Tutorial.git

"""

class Denoiser(nn.Module):
    def __init__(self, in_channels, out_channels, init_features=6, timestep_embedding_dim=256):
        super(Denoiser, self).__init__()

        self.unet = UNet(in_channels, out_channels, init_features)
        self.timestep_embedding = SinusoidalPosEmb(timestep_embedding_dim)
        self.fc = nn.Linear(timestep_embedding_dim, init_features * 64)  # Adjusted for the bottleneck feature size

    def forward(self, x, t):
        # Embed the timestep
        device = x.device
        if not torch.is_tensor(t):
            t = torch.tensor(t, device=device)
        else:
            t = t.to(device)
        t_emb = self.timestep_embedding(t)
        t_emb = t_emb.to(device)  # Ensure t_emb is on the correct device
        t_emb = self.fc(t_emb)
        t_emb = t_emb[:, :, None, None]  # Reshape to (batch_size, channels, 1, 1)

        # Split the input into x_target and x_base
        x_base = x[:, :5]
        x_target = x[:, 5:]

        # Add the timestep embedding and x_base to the bottleneck layer of UNet
        # # Encoder x_target noised
        enc1 = self.unet.encoder1(x_target)
        enc2 = self.unet.encoder2(self.unet.pool1(enc1))
        enc3 = self.unet.encoder3(self.unet.pool2(enc2))
        enc4 = self.unet.encoder4(self.unet.pool3(enc3))
        enc5 = self.unet.encoder5(self.unet.pool4(enc4))

        # # Encoder x_base
        enc11 = self.unet.encoder11(x_base)
        enc22 = self.unet.encoder22(self.unet.pool11(enc11))
        enc33 = self.unet.encoder33(self.unet.pool22(enc22))
        enc44 = self.unet.encoder44(self.unet.pool33(enc33))
        enc55 = self.unet.encoder55(self.unet.pool44(enc44))

        bottleneck = self.unet.bottleneck(self.unet.pool5(enc5)) + t_emb + self.unet.bottleneckkk(self.unet.pool55(enc55))   

        dec5 = self.unet.upconv5(bottleneck)
        dec5 = F.interpolate(dec5, size=enc5.shape[2:], mode='bilinear', align_corners=False)
        dec5 = torch.cat((dec5, enc5), dim=1)
        dec5 = self.unet.decoder5(dec5)
        dec4 = self.unet.upconv4(dec5)
        #dec4 = self.unet.upconv4(bottleneck)
        dec4 = F.interpolate(dec4, size=enc4.shape[2:], mode='bilinear', align_corners=False)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.unet.decoder4(dec4)
        dec3 = self.unet.upconv3(dec4)
        dec3 = F.interpolate(dec3, size=enc3.shape[2:], mode='bilinear', align_corners=False)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.unet.decoder3(dec3)
        dec2 = self.unet.upconv2(dec3)
        dec2 = F.interpolate(dec2, size=enc2.shape[2:], mode='bilinear', align_corners=False)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.unet.decoder2(dec2)
        dec1 = self.unet.upconv1(dec2)
        dec1 = F.interpolate(dec1, size=enc1.shape[2:], mode='bilinear', align_corners=False)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.unet.decoder1(dec1)
        return self.unet.conv(dec1)

class Diffusion(nn.Module):
    def __init__(self, model, image_resolution=[3, 32, 32], n_times=1000, beta_minmax=[1e-5, 2e-5], device='cuda'):
    
        super(Diffusion, self).__init__()
    
        self.n_times = n_times
        self.img_C, self.img_H, self.img_W = image_resolution

        self.model = model
        
        # define linear variance schedule(betas)
        beta_1, beta_T = beta_minmax
        betas = torch.linspace(start=beta_1, end=beta_T, steps=n_times).to(device) # follows DDPM paper
        self.sqrt_betas = torch.sqrt(betas)
                                     
        # define alpha for forward diffusion kernel
        self.alphas = 1 - betas
        self.sqrt_alphas = torch.sqrt(self.alphas)
        alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1-alpha_bars)
        self.sqrt_alpha_bars = torch.sqrt(alpha_bars)
        
        self.device = device
    
    def extract(self, a, t, x_shape):
        """
            from lucidrains' implementation
                https://github.com/lucidrains/denoising-diffusion-pytorch/blob/beb2f2d8dd9b4f2bd5be4719f37082fe061ee450/denoising_diffusion_pytorch/denoising_diffusion_pytorch.py#L376
        """
        b, *_ = t.shape
        out = a.gather(-1, t)
        return out.reshape(b, *((1,) * (len(x_shape) - 1)))
    
    def scale_to_minus_one_to_one(self, x):
        # according to the DDPMs paper, normalization seems to be crucial to train reverse process network
        return x * 2 - 1
    
    def reverse_scale_to_zero_to_one(self, x):
        return (x + 1) * 0.5
    
    def make_noisy(self, x_tuple, t): 
        
        # Split x_tuple into x_base and x_target
        x_base, x_target = x_tuple

        # Obtain the current device:
        self.device = x_base.device

        # Extract a mask of branch status from x_target
        PQ_mask = torch.zeros_like(x_target[:, 0:2, :, :]).to(self.device)
        PQ_mask[x_target[:, 0:2, :, :] != 0] = 1
        brch_mask = x_target[:, 4:5, :, :].to(self.device)

        # perturb x_0 into x_t (i.e., take x_0 samples into forward diffusion kernels)
        epsilon_N = torch.randn_like(x_target).to(self.device)

        # Element-wise multiplication with the branch mask to enhance the learning of branch status
        epsilon_brch_mask = epsilon_N[:, 2:, :, :] * brch_mask
        epsilon_PQ_mask = epsilon_N[:, :2, :, :] * PQ_mask
        epsilon_N = torch.cat((epsilon_PQ_mask, epsilon_brch_mask), dim=1)

        # Scale to -1 ~ 1
        x_target = self.scale_to_minus_one_to_one(x_target)
        x_base = self.scale_to_minus_one_to_one(x_base)
        epsilon = x_target - x_base
        sqrt_alpha_bar = self.extract(self.sqrt_alpha_bars.to(self.device), t, x_target.shape)
        sqrt_one_minus_alpha_bar = self.extract(self.sqrt_one_minus_alpha_bars.to(self.device), t, x_target.shape)
     
        # Let's make noisy sample!: i.e., Forward process with fixed variance schedule
        #      i.e., sqrt(alpha_bar_t) * x_target + sqrt(1-alpha_bar_t) * epsilon + x_base
        #noisy_sample = x_target * sqrt_alpha_bar + epsilon * sqrt_one_minus_alpha_bar 
        noisy_sample = x_target * sqrt_alpha_bar + epsilon_N * sqrt_one_minus_alpha_bar
        noisy_sample = torch.cat((x_base, noisy_sample), dim=1)

        return noisy_sample.detach(), epsilon
    
    def forward(self, x_tuple):
        x_base, x_target = x_tuple
        
        B, _, _, _ = x_base.shape

        # Obtain the current device:
        self.device = x_base.device
        
        # (1) randomly choose diffusion time-step
        t = torch.randint(low=0, high=self.n_times, size=(B,)).long().to(self.device)
        
        # (2) forward diffusion process: perturb x_zeros with fixed variance schedule
        perturbed_images, epsilon = self.make_noisy(x_tuple, t)
        
        # (3) predict epsilon(noise) given perturbed data at diffusion-timestep t.
        pred_epsilon = self.model(perturbed_images, t)
        
        return perturbed_images, epsilon, pred_epsilon
    
    def denoise_at_t(self, x_t, x_base, x_noise_t, timestep, t, interval):
        B, _, _, _ = x_base.shape

        # Obtain the current device:
        self.device = x_base.device

        self.alphas = self.alphas.to(self.device)
        self.sqrt_alphas = self.sqrt_alphas.to(self.device)
        self.sqrt_alpha_bars = self.sqrt_alpha_bars.to(self.device)
        self.sqrt_one_minus_alpha_bars = self.sqrt_one_minus_alpha_bars.to(self.device)
        self.sqrt_betas = self.sqrt_betas.to(self.device)

        if not torch.is_tensor(timestep):
            timestep = torch.tensor(timestep, device=self.device)
        else:
            timestep = timestep.to(self.device)

        # Convert t to scalar for comparison
        t_scalar = t.item() if torch.is_tensor(t) else t
        # Convert interval to scalar for arithmetic
        interval_scalar = interval.item() if torch.is_tensor(interval) else interval

        if t_scalar > 1:
            z = torch.randn_like(x_base).to(self.device)
        else:
            z = torch.zeros_like(x_base).to(self.device)
        
        # at inference, we use predicted noise(epsilon) to restore perturbed data sample.
        epsilon_pred = self.model(x_t, timestep)
        
        alpha = self.extract(self.alphas, timestep, x_base.shape)
        sqrt_alpha = self.extract(self.sqrt_alphas, timestep, x_base.shape)
        sqrt_one_minus_alpha_bar = self.extract(self.sqrt_one_minus_alpha_bars, timestep, x_base.shape)
        sqrt_beta = self.extract(self.sqrt_betas, timestep, x_base.shape)

        x_target = x_base + epsilon_pred

        # denoise at time t, utilizing predicted noise
        if t_scalar > 1:
            # Ensure t_prev is not negative
            t_prev_val = max(0, t_scalar - interval_scalar)
            t_prev = torch.tensor([t_prev_val], device=self.device).long()
            sqrt_alpha_bar = self.extract(self.sqrt_alpha_bars, t_prev, x_target.shape)
            sqrt_one_minus_alpha_bar = self.extract(self.sqrt_one_minus_alpha_bars, t_prev, x_target.shape)
            x_t_minus_1 = sqrt_alpha_bar * x_target + sqrt_one_minus_alpha_bar * z
        else:
            x_t_minus_1 = x_target
        
        return x_t_minus_1.clamp(-1., 1)    # x_target
         
    def sample(self, test_loader, device=None):
        all_samples = []
        self.device = device if device is not None else self.device

        for x_base, x_target in test_loader:

            x_base = x_base.to(self.device)
            x_target = x_target.to(self.device)

            # Move all diffusion parameters to the correct device
            self.alphas = self.alphas.to(self.device)
            self.sqrt_alphas = self.sqrt_alphas.to(self.device)
            self.sqrt_alpha_bars = self.sqrt_alpha_bars.to(self.device)
            self.sqrt_one_minus_alpha_bars = self.sqrt_one_minus_alpha_bars.to(self.device)
            self.sqrt_betas = self.sqrt_betas.to(self.device)

            x_base = self.scale_to_minus_one_to_one(x_base)
            x_target = self.scale_to_minus_one_to_one(x_target)
            B, _, _, _ = x_base.shape
            x_base = x_base.to(self.device)
            x_target = x_target.to(self.device)

            # start from the given data, x_0
            # (1) randomly choose diffusion time-step   
            t = torch.randint(low=0, high=self.n_times, size=(B,)).long().to(self.device)
            
            epsilon_init = torch.randn_like(x_target).to(self.device)

            # Extract a mask of branch status from x_target
            PQ_mask = torch.zeros_like(x_base[:, 0:2, :, :]).to(self.device)
            PQ_mask[x_base[:, 0:2, :, :] != 0] = 1
            brch_mask = x_base[:, 4:5, :, :]

            # Element-wise multiplication with the branch mask to enhance the learning of branch status
            epsilon_brch_mask = epsilon_init[:, 2:, :, :] * brch_mask
            epsilon_PQ_mask = epsilon_init[:, :2, :, :] * PQ_mask
            epsilon_init = torch.cat((epsilon_PQ_mask, epsilon_brch_mask), dim=1)

            x_base_noisy = epsilon_init
            
            x_t = torch.cat((x_base, x_base_noisy), dim=1)
        
            # autoregressively denoise from x_T to x_0
            #     i.e., generate image from noise, x_T
            interval = 1
            for t in range(1000-1, -1, -interval):
                # Ensure timestep t is on the same device as input x
                if not torch.is_tensor(t):
                    t = torch.tensor(t, device=self.device)
                else:
                    t = t.to(self.device)

                timestep = torch.tensor([t]).repeat_interleave(x_t.size(0), dim=0).long().to(self.device)
                x_t = self.denoise_at_t(x_t, x_base, x_base_noisy, timestep, t, torch.tensor(interval).long().to(self.device))
                #print(x_t[0][0])
                x_base_noisy =  x_t
                # Convert tensor t to scalar for comparison
                t_scalar = t.item() if torch.is_tensor(t) else t
                if t_scalar > 0:# or t1>0 or t2>0 or t3>0:
                    x_t = torch.cat((x_base, x_base_noisy), dim=1)  
        
            # denormalize x_0 into 0 ~ 1 ranged values.
            x_0 = self.reverse_scale_to_zero_to_one(x_t)
            all_samples.append(x_0)    
        
        return torch.cat(all_samples, dim=0)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

"""

STEP 4: SAMPLING THE DIFFUSION MODEL

"""

from utils import TensorPatcher
import csv

# Loading the dataset for testing
test_loader = load_dataset(Test_file[0], dataset_path, batch_size=test_batch_size, training=False)

# Load sparsed data to obtain the original size
df = pd.read_csv(dataset_path + Test_file[0], header=None)
rebuilder = TrainingRebuilder(df)
N_bus, *_ = rebuilder.get_info()

# Load the dataset for testing
sample_X = next(iter(test_loader))[0]   # sample_X is patched already in test_loader
sample_Y = next(iter(test_loader))[1]   # sample_Y is patched already in test_loader
print("X_sample shape patched: ", sample_X.shape)
print("Y_sample shape patched: ", sample_Y.shape)
sample_X = sample_X.to(DEVICE)
sample_Y = sample_Y.to(DEVICE)

# Define the model, optimizer, and loss function
model = Denoiser(in_channels=sample_X.shape[1], 
                 out_channels=sample_X.shape[1], init_features=init_features).to(DEVICE)

# Load the model for sampling
img_size = sample_X.shape[1:]

# Use the original model for sampling
diffusion = Diffusion(model, image_resolution=img_size, n_times=n_timesteps, 
                      beta_minmax=beta_minmax, device=DEVICE).to(DEVICE)

optimizer = Adam(diffusion.parameters(), lr=lr)

# Check if the checkpoint file exists and load the checkpoint
if os.path.exists(checkpoint_file):
    checkpoint = torch.load(checkpoint_file)
    # If the checkpoint was saved with DataParallel, remove the 'module.' prefix
    state_dict = checkpoint['model_state_dict']
    if any(key.startswith('module.') for key in state_dict.keys()):
        # Remove 'module.' prefix from keys
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    
    if state_dict.keys() == model.state_dict().keys():
        model.load_state_dict(state_dict)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_loss = checkpoint['loss']
        avg_lambda = checkpoint['avg_lambda']
        print(f"Checkpoint loaded: start_epoch={start_epoch}, best_loss={best_loss}, avg_lambda={avg_lambda}")
    else:
        print("Checkpoint model state dict does not match current model state dict. Starting from scratch.")

model.eval()

print("Number of model parameters: ", count_parameters(diffusion))

# Sampling
with torch.no_grad():
    generated_sample = diffusion.sample(test_loader)    # generated_sample is patched already

    # Reconstruct the generated P_gen
    P_gen = generated_sample[:, :1, :, :].cpu()

    # Reconstruct the generated Q_gen
    Q_gen = generated_sample[:, 1:2, :, :].cpu()

    # Reconstruct the generated branch status
    Brch_gen = generated_sample[:, 4:5, :, :].cpu()  #skip G_gen and B_gen

    sample_X = sample_X.cpu()   
    sample_Y = sample_Y.cpu()   

    # Concatenate P, Q, and branch status
    rebuilt_generated_sample = torch.cat((P_gen, Q_gen, Brch_gen), dim=1)
    gen_sample_cpu = rebuilt_generated_sample.cpu().numpy()


rd_gend_sample = torch.round(rebuilt_generated_sample.clone())
print("Generated sample shape reconstructed: ", gen_sample_cpu.shape)

# Define a round function for gen samples
def round_tensor(tensor):
    shape = tensor.shape
    flat_tensor = tensor.flatten()
    rounded_flat_tensor = np.array([0 if 0 < x < 10 else np.round(x) for x in flat_tensor])
    return rounded_flat_tensor.reshape(shape)

# Ensure generated_sample is a tensor before calling cpu()
gen_PQspl = round_tensor(gen_sample_cpu[:,:2,:,:]*scaleX)
print(gen_PQspl.shape)
#print(f"Generated PQ samples: \n{gen_PQspl[:1,:,:,:]}")

# Update new load demand in Matlab
extr_P = np.diagonal(gen_PQspl[:, 0, :, :], axis1=1, axis2=2)
extr_Q = np.diagonal(gen_PQspl[:, 1, :, :], axis1=1, axis2=2)

# Round the generated branch status
gen_brch_status = np.zeros_like(gen_sample_cpu[:, 2, :, :])
gen_brch_status[gen_sample_cpu[:, 2, :, :] >= 1e-1] = 1.

# Calculate the preliminary differences
diff_X = sample_X[:, 4, :, :] - torch.tensor(gen_brch_status)
diff_Y = sample_X[:, 4, :, :] - sample_Y[:, 4, :, :]

# Find the indices where the differences are non-zero
indices_diff_X = torch.nonzero(diff_X)
indices_diff_Y = torch.nonzero(diff_Y)

print(indices_diff_X.shape)
print(indices_diff_Y.shape)
print(indices_diff_X)
#print(indices_diff_Y)
print("Sum of diff_X: ", torch.sum(torch.abs(diff_X)).item())
print("Sum of diff_Y: ", torch.sum(torch.abs(diff_Y)).item())
print("A sample branch of generated sample: ", gen_sample_cpu[0][2])
print("A sample branch status of generated sample: ", gen_brch_status[0])