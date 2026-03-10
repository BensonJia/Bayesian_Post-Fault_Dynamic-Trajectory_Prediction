from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import gpytorch
import torch
import torch.nn as nn
import torch.nn.functional as F


class ZBranch(nn.Module):
    def __init__(self, in_channels: int, channels: Sequence[int], t1_steps: int):
        super().__init__()
        c1, c2 = channels
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, c1, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(c1, c2, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.out_dim = c2 * t1_steps

    def forward(self, z_i: torch.Tensor) -> torch.Tensor:
        return self.net(z_i)


class GBranch(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: Sequence[int]):
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
        )
        self.out_dim = h2

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        return self.net(g)


class DeepKernelFeatureExtractor(nn.Module):
    def __init__(self, dz: int, n_bus: int, t1_steps: int, z_channels=(64, 128), g_dims=(128, 64), fusion_dim=256):
        super().__init__()
        self.z_branch = ZBranch(dz, z_channels, t1_steps)
        self.g_branch = GBranch(n_bus, g_dims)
        self.fusion = nn.Sequential(
            nn.Linear(self.z_branch.out_dim + self.g_branch.out_dim, fusion_dim),
            nn.ReLU(),
        )
        self.out_dim = fusion_dim

    def forward(self, z_i: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        z_feat = self.z_branch(z_i)
        g_feat = self.g_branch(g)
        return self.fusion(torch.cat([z_feat, g_feat], dim=-1))


class OutOfStepDetector(nn.Module):
    def __init__(self, dz: int, n_bus: int, n_gen: int, t1_steps: int):
        super().__init__()
        self.extractor = DeepKernelFeatureExtractor(
            dz=dz,
            n_bus=n_bus,
            t1_steps=t1_steps,
            z_channels=(64, 128),
            g_dims=(128, 64),
            fusion_dim=256,
        )
        self.head = nn.Linear(256, n_gen)

    def forward(self, z_i: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return self.head(self.extractor(z_i, g))


class LatentIndependentGP(gpytorch.models.ApproximateGP):
    def __init__(self, latent_dim: int, inducing_points: int):
        inducing = torch.linspace(-2.0, 2.0, inducing_points).view(1, inducing_points, 1).repeat(latent_dim, 1, 1)
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(
            inducing_points, batch_shape=torch.Size([latent_dim])
        )
        variational_strategy = gpytorch.variational.VariationalStrategy(
            self,
            inducing,
            variational_distribution,
            learn_inducing_locations=True,
        )
        super().__init__(variational_strategy)
        self.mean_module = gpytorch.means.ConstantMean(batch_shape=torch.Size([latent_dim]))
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(batch_shape=torch.Size([latent_dim])),
            batch_shape=torch.Size([latent_dim]),
        )
        self.latent_dim = latent_dim

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        # x: [latent_dim, batch, 1]
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

    def kl_divergence(self) -> torch.Tensor:
        return self.variational_strategy.kl_divergence().sum()


@dataclass
class SVDKROutput:
    mean: torch.Tensor
    var: torch.Tensor
    latent_mean: torch.Tensor
    latent_var: torch.Tensor


class SVDKR(nn.Module):
    def __init__(
        self,
        dz: int,
        n_bus: int,
        t1_steps: int,
        out_dim: int,
        latent_dim: int = 256,
        inducing_points: int = 32,
        z_channels=(64, 128),
        g_dims=(128, 64),
        fusion_dim=256,
    ):
        super().__init__()
        self.feature_extractor = DeepKernelFeatureExtractor(
            dz=dz,
            n_bus=n_bus,
            t1_steps=t1_steps,
            z_channels=z_channels,
            g_dims=g_dims,
            fusion_dim=fusion_dim,
        )
        self.to_latent = nn.Linear(self.feature_extractor.out_dim, latent_dim)
        self.latent_gp = LatentIndependentGP(latent_dim=latent_dim, inducing_points=inducing_points)
        self.mixing = nn.Parameter(torch.randn(latent_dim, out_dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.log_noise = nn.Parameter(torch.full((out_dim,), -3.0))
        self.out_dim = out_dim
        self.latent_dim = latent_dim

    def forward(self, z_i: torch.Tensor, g: torch.Tensor) -> SVDKROutput:
        feat = self.feature_extractor(z_i, g)
        zeta = self.to_latent(feat)
        gp_in = zeta.transpose(0, 1).unsqueeze(-1).contiguous()  # [latent_dim, batch, 1]
        posterior = self.latent_gp(gp_in)
        latent_mean = posterior.mean.transpose(0, 1).contiguous()  # [batch, latent_dim]
        latent_var = posterior.variance.transpose(0, 1).contiguous().clamp_min(1e-8)
        mean = latent_mean @ self.mixing + self.bias
        var = latent_var @ (self.mixing.pow(2)) + F.softplus(self.log_noise).unsqueeze(0)
        return SVDKROutput(mean=mean, var=var.clamp_min(1e-6), latent_mean=latent_mean, latent_var=latent_var)

    def loss(self, y_true: torch.Tensor, pred: SVDKROutput, beta_kl: float, batch_size: int) -> torch.Tensor:
        nll = 0.5 * (torch.log(pred.var) + (y_true - pred.mean).pow(2) / pred.var)
        nll = nll.mean()
        kl = self.latent_gp.kl_divergence() / max(1, batch_size)
        return nll + beta_kl * kl
