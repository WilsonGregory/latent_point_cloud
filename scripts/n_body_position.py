import argparse
import math
import pathlib
import time
from collections.abc import Callable, Sequence
from typing import Literal, Self

import equinox as eqx
import ginjax.geometric as geom
import ginjax.layers
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
from jax import random
from jaxtyping import Array, Float, PRNGKeyArray
from torch.utils.data import DataLoader, Dataset

from latent_point_cloud import training, utils
from latent_point_cloud.data_gen import n_body


class NBodyDataset(Dataset):
    input_images: Float[Array, "n_samples channels spatial"]
    last_positions: Float[Array, "n_samples n_bodies 1 D"]
    last_velocities: Float[Array, "n_samples n_bodies 1 D"]
    masses: Float[Array, "n_samples n_bodies"]

    def __init__(
        self: Self,
        root: pathlib.Path,
        data_type: Literal["train", "val", "test"],
        D: int,
        N: int,
        n_samples: int,
        n_bodies: int,
        initial_mass: Literal["identical", "linspace", "uniform"],
        initial_velocity: Literal["zero", "normal"],
        dt: float,
        T: float,
        key: PRNGKeyArray,
        image_dir: pathlib.Path | None = None,
    ) -> None:
        indices, masses, positions, velocities, _, _ = n_body.get_data(
            root / data_type,
            D,
            ("uniform-grid", N),
            n_samples,
            n_bodies,
            2.0,  # total_mass
            initial_mass,
            initial_velocity,
            dt,
            T,
            key,
            image_dir,
        )
        assert indices is not None

        self.masses = masses
        self.input_images = eqx.filter_vmap(n_body.get_input_image)(N, indices, self.masses)
        self.last_positions = positions[:, -1, :, None]
        self.last_velocities = velocities[:, -1, :, None]

    def __len__(self: Self) -> int:
        return len(self.input_images)

    def __getitem__(self: Self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        # output as numpy array to be handled automatically by pytorch's dataloader
        return np.array(self.input_images[idx]), np.array(self.last_positions[idx])

        # TODO: velocities are currently unused
        # return np.asarray(self.input_images[idx]), np.asarray(
        #     jnp.concat([self.last_positions[idx], self.last_velocities[idx]], axis=1)
        # )


def get_dataloaders(
    data_dir: pathlib.Path,
    D: int,
    N: int,
    n_bodies: int,
    dt: float,
    T: float,
    n_train: int,
    n_val: int,
    n_test: int,
    initial_mass: Literal["identical", "linspace", "uniform"],
    initial_velocity: Literal["zero", "normal"],
    key: PRNGKeyArray,
    batch_size: int,
    image_dir: pathlib.Path | None,
    plot_gif: bool,
) -> tuple[DataLoader[NBodyDataset], DataLoader[NBodyDataset], DataLoader[NBodyDataset]]:
    subkey1, subkey2, subkey3 = random.split(key, num=3)
    train_dataset = NBodyDataset(
        data_dir,
        "train",
        D,
        N,
        n_train,
        n_bodies,
        initial_mass,
        initial_velocity,
        dt,
        T,
        subkey1,
        image_dir if plot_gif else None,
    )

    val_dataset = NBodyDataset(
        data_dir, "val", D, N, n_val, n_bodies, initial_mass, initial_velocity, dt, T, subkey2
    )

    test_dataset = NBodyDataset(
        data_dir, "test", D, N, n_test, n_bodies, initial_mass, initial_velocity, dt, T, subkey3
    )
    # TODO: no normalization?

    train_dl = DataLoader(train_dataset, batch_size, shuffle=True)
    val_dl = DataLoader(val_dataset, batch_size, shuffle=False)
    test_dl = DataLoader(test_dataset, batch_size, shuffle=False)

    return train_dl, val_dl, test_dl


# Training


class MSE(training.Loss):
    def __call__(
        self: Self, x: Float[Array, "batch channels ..."], y: Float[Array, "batch channels ..."]
    ) -> Float[Array, ""]:
        # mean over batch, squared error over other stuff
        return jnp.mean(jnp.sum((x - y) ** 2, axis=tuple(range(1, x.ndim))))


# Models


class MLPOnly(eqx.Module):
    """
    An even simpler model, an mlp from the image to positions.
    """

    D: int
    n_particles: int
    activation_f: Callable

    layers: list[eqx.nn.Linear]
    decoder: eqx.nn.Linear

    def __init__(
        self: Self,
        D: int,
        in_c: int,
        n_particles: int,
        width: int,
        n_hidden_layers: int,
        spatial_size: int,
        activation_f: Callable = jax.nn.gelu,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.D = D
        self.n_particles = n_particles
        self.activation_f = activation_f

        key, subkey = random.split(key)
        self.layers = [eqx.nn.Linear(spatial_size * in_c, width, key=subkey)]
        for _ in range(n_hidden_layers):
            key, subkey = random.split(key)
            self.layers.append(eqx.nn.Linear(width, width, key=subkey))

        key, subkey = random.split(key)
        self.decoder = eqx.nn.Linear(width, n_particles * D * 2, key=subkey)

    def __call__(
        self: Self, x: Float[Array, "in_c spatial"]
    ) -> Float[Array, "n_particles out_c D"]:
        x = x.ravel()
        for layer in self.layers:
            x = self.activation_f(layer(x))

        x = self.decoder(x.ravel())
        positions = x[: self.n_particles * self.D].reshape(self.n_particles, self.D)
        velocities = x[self.n_particles * self.D : 2 * self.n_particles * self.D].reshape(
            self.n_particles, self.D
        )

        return positions[:, None]


class SimpleConv(eqx.Module):
    """
    A simple convolution model, takes in an image with in_c channels and outputs n_particles with
    positions and velocities. The model consists of convolution layers with nonlinearities,
    followed by a single fully connected linear layer to the output.
    """

    D: int
    n_particles: int
    activation_f: Callable

    layers: list[eqx.nn.Conv]
    decoder: eqx.nn.Linear

    def __init__(
        self: Self,
        D: int,
        in_c: int,
        n_particles: int,
        width: int,
        n_hidden_layers: int,
        spatial_size: int,
        kernel_size: int | Sequence[int] = 3,
        activation_f: Callable = jax.nn.gelu,
        *,
        key: PRNGKeyArray,
    ) -> None:
        assert n_hidden_layers > 0

        self.D = D
        self.n_particles = n_particles
        self.activation_f = activation_f

        key, subkey = random.split(key)
        self.layers = [eqx.nn.Conv(D, in_c, width, kernel_size, padding="SAME", key=subkey)]
        for _ in range(n_hidden_layers):
            key, subkey = random.split(key)
            self.layers.append(
                eqx.nn.Conv(D, width, width, kernel_size, padding="SAME", key=subkey)
            )

        key, subkey = random.split(key)
        self.decoder = eqx.nn.Linear(width * spatial_size, n_particles * D * 2, key=subkey)

    def __call__(
        self: Self, x: Float[Array, "in_c spatial"]
    ) -> Float[Array, "n_particles out_c D"]:
        for layer in self.layers:
            x = self.activation_f(layer(x))

        x = self.decoder(x.ravel())
        positions = x[: self.n_particles * self.D].reshape(self.n_particles, self.D)
        velocities = x[self.n_particles * self.D : 2 * self.n_particles * self.D].reshape(
            self.n_particles, self.D
        )

        return positions[:, None]
        # return jnp.stack([positions, velocities], axis=1)


class LowRankSpatialAttention(eqx.Module):
    """
    Low-Rank Spatial Attention (LRSA), from "Simple yet Effective: Low-Rank Spatial Attention for
    Neural Operators" (Yang et al., arXiv 2604.03582), adapted to map an image to particle
    positions.

    Each pixel is a point whose features are its image channels plus a Fourier encoding of its grid
    position, lifted to width d. Each block does global mixing as a low-rank factorization
    K ~ U G V^T with M << n_points latents, using only standard softmax attention:
        1. compress (V^T): M learnable latent queries cross-attend to the normalized points.
        2. process (G):    a pre-norm Transformer block (FFN, self-attention, FFN) on the latents.
        3. reconstruct (U): the normalized points cross-attend to the processed latents, and the
           result is added to the points as a residual.
    followed by a pre-norm pointwise FFN residual. Compression and reconstruction use independent
    attention weights (no tying), and every block has its own latent queries. Cost per block is
    O(n_points M + M^2).

    There is no decoder. The last block has n_particles latent tokens of dimension D and stops after
    step 2: its processed latents are the output positions. Normalizing a D-dimensional position
    would throw away its location (a LayerNorm of a 2-vector is always +-(1, -1) before the
    affine), so the latent sublayers of the last block have no norm.
    """

    class _Block(eqx.Module):
        latent_queries: Float[Array, "n_latents latent_width"]
        point_norm: eqx.nn.LayerNorm
        compress_attn: eqx.nn.MultiheadAttention
        latent_ffn_in_norm: eqx.nn.LayerNorm | eqx.nn.Identity
        latent_ffn_in: eqx.nn.MLP
        latent_attn_norm: eqx.nn.LayerNorm | eqx.nn.Identity
        latent_attn: eqx.nn.MultiheadAttention
        latent_ffn_out_norm: eqx.nn.LayerNorm | eqx.nn.Identity
        latent_ffn_out: eqx.nn.MLP
        reconstruct_attn: eqx.nn.MultiheadAttention | None
        ffn_norm: eqx.nn.LayerNorm | None
        ffn: eqx.nn.MLP | None

        def __init__(
            self: Self,
            width: int,
            n_latents: int,
            num_heads: int,
            ffn_width: int,
            activation_f: Callable,
            latent_width: int | None = None,
            reconstruct: bool = True,
            *,
            key: PRNGKeyArray,
        ) -> None:
            """
            args:
                width: feature width of the points
                n_latents: number of latent tokens
                num_heads: number of attention heads
                ffn_width: hidden width of the FFNs
                activation_f: activation of the FFNs
                latent_width: feature width of the latents, defaults to width. If it differs from
                    width, the latent sublayers have no norm.
                reconstruct: if false, the block only computes the latents (steps 1 and 2)
                key: key for initialization
            """
            latent_width = width if latent_width is None else latent_width
            head_size = width // num_heads  # set explicitly, latent_width may be < num_heads
            keys = random.split(key, num=7)

            def mlp(size: int, subkey: PRNGKeyArray) -> eqx.nn.MLP:
                return eqx.nn.MLP(size, size, ffn_width, 1, activation_f, key=subkey)

            def attn(
                query_size: int, kv_size: int, subkey: PRNGKeyArray
            ) -> eqx.nn.MultiheadAttention:
                return eqx.nn.MultiheadAttention(
                    num_heads,
                    query_size,
                    kv_size,
                    kv_size,
                    query_size,
                    qk_size=head_size,
                    vo_size=head_size,
                    key=subkey,
                )

            def latent_norm() -> eqx.nn.LayerNorm | eqx.nn.Identity:
                if latent_width == width:
                    return eqx.nn.LayerNorm(latent_width)
                return eqx.nn.Identity()

            self.latent_queries = 0.02 * random.normal(keys[0], (n_latents, latent_width))
            self.point_norm = eqx.nn.LayerNorm(width)
            self.compress_attn = attn(latent_width, width, keys[1])
            self.latent_ffn_in_norm = latent_norm()
            self.latent_ffn_in = mlp(latent_width, keys[2])
            self.latent_attn_norm = latent_norm()
            self.latent_attn = attn(latent_width, latent_width, keys[3])
            self.latent_ffn_out_norm = latent_norm()
            self.latent_ffn_out = mlp(latent_width, keys[4])
            if reconstruct:
                self.reconstruct_attn = attn(width, latent_width, keys[5])
                self.ffn_norm = eqx.nn.LayerNorm(width)
                self.ffn = mlp(width, keys[6])
            else:
                self.reconstruct_attn, self.ffn_norm, self.ffn = None, None, None

        def latents(
            self: Self, h_norm: Float[Array, "n_points width"]
        ) -> Float[Array, "n_latents latent_width"]:
            """Steps 1 and 2: compress the normalized points to latents and process them."""
            z = self.compress_attn(self.latent_queries, h_norm, h_norm)

            # each sublayer pre-norm with a residual
            z = z + jax.vmap(self.latent_ffn_in)(jax.vmap(self.latent_ffn_in_norm)(z))
            z_norm = jax.vmap(self.latent_attn_norm)(z)
            z = z + self.latent_attn(z_norm, z_norm, z_norm)
            return z + jax.vmap(self.latent_ffn_out)(jax.vmap(self.latent_ffn_out_norm)(z))

        def __call__(
            self: Self, h: Float[Array, "n_points width"]
        ) -> Float[Array, "n_points width"]:
            assert self.reconstruct_attn is not None
            assert self.ffn_norm is not None and self.ffn is not None
            h_norm = jax.vmap(self.point_norm)(h)
            z = self.latents(h_norm)

            # 3. reconstruction: points query the latents
            h = h + self.reconstruct_attn(h_norm, z, z)

            # pointwise FFN
            return h + jax.vmap(self.ffn)(jax.vmap(self.ffn_norm)(h))

    D: int
    n_particles: int
    n_freqs: int

    lift: eqx.nn.Linear
    blocks: list["LowRankSpatialAttention._Block"]
    out_block: "LowRankSpatialAttention._Block"

    def __init__(
        self: Self,
        D: int,
        in_c: int,
        n_particles: int,
        width: int,
        n_blocks: int,
        n_latents: int = 32,
        num_heads: int = 4,
        n_freqs: int = 4,
        ffn_mult: int = 2,
        activation_f: Callable = jax.nn.gelu,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        args:
            D: the dimension of the space
            in_c: number of image channels
            n_particles: number of particle positions to output
            width: the feature width d of the points and latents, divisible by num_heads
            n_blocks: number of LRSA blocks, including the last block that outputs the positions
            n_latents: the rank M, the number of latent tokens per block except the last, which
                has n_particles. The paper finds error saturates around M ~ 32 on static problems.
            num_heads: number of attention heads
            n_freqs: number of Fourier frequencies for the positional encoding
            ffn_mult: hidden width of the FFNs is ffn_mult * width
            activation_f: activation of the FFNs
            key: key for initialization
        """
        assert width % num_heads == 0, f"width {width} must be divisible by num_heads {num_heads}"
        assert n_blocks > 0, f"n_blocks must be at least 1, got {n_blocks}"

        self.D = D
        self.n_particles = n_particles
        self.n_freqs = n_freqs

        key, subkey = random.split(key)
        pos_c = D * (1 + 2 * n_freqs)  # raw positions, then sin and cos of each frequency
        self.lift = eqx.nn.Linear(in_c + pos_c, width, key=subkey)

        self.blocks = []
        for _ in range(n_blocks - 1):
            key, subkey = random.split(key)
            self.blocks.append(
                self._Block(width, n_latents, num_heads, ffn_mult * width, activation_f, key=subkey)
            )

        # last block: n_particles latent tokens of dimension D are the output positions
        key, subkey = random.split(key)
        self.out_block = self._Block(
            width,
            n_particles,
            num_heads,
            ffn_mult * width,
            activation_f,
            latent_width=D,
            reconstruct=False,
            key=subkey,
        )

    def __call__(
        self: Self, x: Float[Array, "in_c spatial"]
    ) -> Float[Array, "n_particles out_c D"]:
        spatial_dims = x.shape[1:]
        _, grid_positions = n_body.get_indices(spatial_dims)  # (spatial,D)
        grid_positions = grid_positions.reshape(-1, self.D)  # (n_points,D)

        # Fourier features of the positions, (n_points, D * (1 + 2 * n_freqs))
        freqs = jnp.pi * 2.0 ** jnp.arange(self.n_freqs)
        angles = (grid_positions[..., None] * freqs).reshape(len(grid_positions), -1)
        pos_features = jnp.concat([grid_positions, jnp.sin(angles), jnp.cos(angles)], axis=-1)

        points = x.reshape(x.shape[0], -1).T  # (n_points,in_c), same ordering as grid_positions
        h = jax.vmap(self.lift)(jnp.concat([points, pos_features], axis=-1))  # (n_points,width)

        for block in self.blocks:
            h = block(h)

        # (n_particles,D)
        positions = self.out_block.latents(jax.vmap(self.out_block.point_norm)(h))

        return positions[:, None]


class FullAttention(eqx.Module):
    """
    A Transformer over all pixels of the image. Each pixel is a token, embedded from its channels
    only, and every block is pre-norm full self-attention across all n_points tokens followed by a
    pre-norm pointwise FFN, each with a residual. Cost per block is O(n_points^2).

    Positions enter only through a relative positional encoding: a per-head bias added to the
    attention logits, b_h(i, j) = MLP_h(p_i - p_j), computed from the offset between the query and
    key pixel positions (a continuous relative position bias, as in Swin Transformer V2). Each block
    has its own bias MLP. Because the MLP takes continuous offsets, it does not depend on the image
    size.

    Output head: like TiersCNN, each token gets one logit per particle, a softmax over the tokens
    gives each particle a density over the pixels, and the particle's position is the expected grid
    position under that density. With no absolute positions anywhere, shifting the image shifts the
    densities and so shifts the output positions by the same amount (up to the image boundary).
    """

    class _Block(eqx.Module):
        num_heads: int
        attn_norm: eqx.nn.LayerNorm
        qkv: eqx.nn.Linear
        out_proj: eqx.nn.Linear
        rel_bias: eqx.nn.MLP
        ffn_norm: eqx.nn.LayerNorm
        ffn: eqx.nn.MLP

        def __init__(
            self: Self,
            D: int,
            width: int,
            num_heads: int,
            ffn_width: int,
            rel_bias_width: int,
            activation_f: Callable,
            *,
            key: PRNGKeyArray,
        ) -> None:
            keys = random.split(key, num=4)
            self.num_heads = num_heads
            self.attn_norm = eqx.nn.LayerNorm(width)
            self.qkv = eqx.nn.Linear(width, 3 * width, key=keys[0])
            self.out_proj = eqx.nn.Linear(width, width, key=keys[1])
            self.rel_bias = eqx.nn.MLP(D, num_heads, rel_bias_width, 1, activation_f, key=keys[2])
            self.ffn_norm = eqx.nn.LayerNorm(width)
            self.ffn = eqx.nn.MLP(width, width, ffn_width, 1, activation_f, key=keys[3])

        def __call__(
            self: Self,
            h: Float[Array, "n_points width"],
            rel_pos: Float[Array, "n_points n_points D"],
        ) -> Float[Array, "n_points width"]:
            n_points, width = h.shape
            head_size = width // self.num_heads

            q, k, v = jnp.split(jax.vmap(self.qkv)(jax.vmap(self.attn_norm)(h)), 3, axis=-1)
            q, k, v = (a.reshape(n_points, self.num_heads, head_size) for a in (q, k, v))

            logits = jnp.einsum("ihd,jhd->hij", q, k) / jnp.sqrt(head_size)
            bias = jnp.moveaxis(jax.vmap(jax.vmap(self.rel_bias))(rel_pos), -1, 0)  # (heads,i,j)
            weights = jax.nn.softmax(logits + bias, axis=-1)  # softmax over the keys j

            attn_out = jnp.einsum("hij,jhd->ihd", weights, v).reshape(n_points, width)
            h = h + jax.vmap(self.out_proj)(attn_out)

            return h + jax.vmap(self.ffn)(jax.vmap(self.ffn_norm)(h))

    D: int
    n_particles: int

    embed: eqx.nn.Linear
    blocks: list["FullAttention._Block"]
    out_norm: eqx.nn.LayerNorm
    out_logits: eqx.nn.Linear

    def __init__(
        self: Self,
        D: int,
        in_c: int,
        n_particles: int,
        width: int,
        n_blocks: int,
        num_heads: int = 4,
        ffn_mult: int = 2,
        rel_bias_width: int = 32,
        activation_f: Callable = jax.nn.gelu,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        args:
            D: the dimension of the space
            in_c: number of image channels
            n_particles: number of particle positions to output
            width: the token feature width, divisible by num_heads
            n_blocks: number of attention blocks
            num_heads: number of attention heads
            ffn_mult: hidden width of the FFNs is ffn_mult * width
            rel_bias_width: hidden width of the relative position bias MLPs
            activation_f: activation of the FFNs and bias MLPs
            key: key for initialization
        """
        assert width % num_heads == 0, f"width {width} must be divisible by num_heads {num_heads}"

        self.D = D
        self.n_particles = n_particles

        key, subkey = random.split(key)
        self.embed = eqx.nn.Linear(in_c, width, key=subkey)

        self.blocks = []
        for _ in range(n_blocks):
            key, subkey = random.split(key)
            self.blocks.append(
                self._Block(
                    D,
                    width,
                    num_heads,
                    ffn_mult * width,
                    rel_bias_width,
                    activation_f,
                    key=subkey,
                )
            )

        key, subkey = random.split(key)
        self.out_norm = eqx.nn.LayerNorm(width)
        self.out_logits = eqx.nn.Linear(width, n_particles, key=subkey)

    def __call__(
        self: Self, x: Float[Array, "in_c spatial"]
    ) -> Float[Array, "n_particles out_c D"]:
        spatial_dims = x.shape[1:]
        _, grid_positions = n_body.get_indices(spatial_dims)  # (spatial,D)
        grid_positions = grid_positions.reshape(-1, self.D)  # (spatial_flat,D)

        # offsets between every query pixel i and key pixel j, (spatial_flat,spatial_flat,D)
        rel_pos = grid_positions[:, None] - grid_positions[None]

        tokens = x.reshape(x.shape[0], -1).T  # (spatial_flat,in_c), same ordering as grid_positions
        h = jax.vmap(self.embed)(tokens)  # (spatial_flat,width)

        for block in self.blocks:
            h = block(h, rel_pos)

        logits = jax.vmap(self.out_logits)(jax.vmap(self.out_norm)(h))  # (spatial_flat,n_particles)
        density = jax.nn.softmax(logits, axis=0)  # each particle's density over the pixels
        positions = density.T @ grid_positions  # (n_particles,D)
        return positions[:, None]


class Transolver(eqx.Module):
    """
    Transolver (Wu et al., ICML 2024), following the structured mesh model of
    https://github.com/thuml/Transolver (PDE-Solving-StandardBenchmark/model/
    Transolver_Structured_Mesh_2D.py and Physics_Attention.py), written for any D.

    Each pixel is a point with features (grid position, image channels), lifted to width by an MLP.
    Each block is pre-norm Physics-Attention then a pre-norm MLP, each with a residual. Physics-
    Attention, per head:
        1. slice: conv projections x_mid, fx_mid of the points. A softmax over slice_num slices of
           Linear(x_mid) / temperature gives each point soft slice weights w, and each slice token
           is the w-weighted mean of fx_mid over the points.
        2. attention among the slice_num slice tokens.
        3. deslice: each point gets the w-weighted sum of the updated slice tokens, using the same
           w as the slice step.
    The last block ends with a LayerNorm and Linear to out_dim channels per point. Like the repo,
    every Linear is initialized N(0, 0.02^2) with zero bias (timm's trunc_normal_ with the default
    bounds of +-2 is effectively untruncated at std 0.02). This also overwrites the orthogonal init
    of in_project_slice, as in the repo. Dropout (0 by default in the repo) and unified_pos are
    omitted.

    The repo maps points to points, so the output head is not from the repo. The last block's
    out_dim is n_particles * D, so each point predicts every particle's position directly, and the
    output is the mean of those predictions over the points.
    """

    class _PhysicsAttention(eqx.Module):
        num_heads: int
        temperature: Float[Array, "heads 1 1"]
        in_project_x: eqx.nn.Conv
        in_project_fx: eqx.nn.Conv
        in_project_slice: eqx.nn.Linear
        to_q: eqx.nn.Linear
        to_k: eqx.nn.Linear
        to_v: eqx.nn.Linear
        to_out: eqx.nn.Linear

        def __init__(
            self: Self,
            D: int,
            width: int,
            num_heads: int,
            slice_num: int,
            kernel_size: int,
            *,
            key: PRNGKeyArray,
        ) -> None:
            keys = random.split(key, num=7)
            head_size = width // num_heads

            self.num_heads = num_heads
            self.temperature = 0.5 * jnp.ones((num_heads, 1, 1))
            self.in_project_x = eqx.nn.Conv(
                D, width, width, kernel_size, padding="SAME", key=keys[0]
            )
            self.in_project_fx = eqx.nn.Conv(
                D, width, width, kernel_size, padding="SAME", key=keys[1]
            )
            self.in_project_slice = eqx.nn.Linear(head_size, slice_num, key=keys[2])
            self.to_q = eqx.nn.Linear(head_size, head_size, use_bias=False, key=keys[3])
            self.to_k = eqx.nn.Linear(head_size, head_size, use_bias=False, key=keys[4])
            self.to_v = eqx.nn.Linear(head_size, head_size, use_bias=False, key=keys[5])
            self.to_out = eqx.nn.Linear(width, width, key=keys[6])

        def __call__(
            self: Self, h: Float[Array, "n_points width"], spatial_dims: tuple[int, ...]
        ) -> Float[Array, "n_points width"]:
            n_points, width = h.shape
            head_size = width // self.num_heads
            grid = h.T.reshape((width,) + spatial_dims)  # channels first for the convs

            def project(conv: eqx.nn.Conv) -> Float[Array, "heads n_points head_size"]:
                out = conv(grid).reshape(width, n_points).T  # (n_points,width)
                return out.reshape(n_points, self.num_heads, head_size).transpose(1, 0, 2)

            fx_mid = project(self.in_project_fx)
            x_mid = project(self.in_project_x)

            # (1) slice: weights (heads,n_points,slice_num), softmax over the slices
            slice_logits = jax.vmap(jax.vmap(self.in_project_slice))(x_mid)
            temperature = jnp.clip(self.temperature, 0.1, 5)
            slice_weights = jax.nn.softmax(slice_logits / temperature, axis=-1)
            slice_norm = jnp.sum(slice_weights, axis=1)  # (heads,slice_num)
            slice_tokens = jnp.einsum("hnc,hng->hgc", fx_mid, slice_weights)
            slice_tokens = slice_tokens / (slice_norm + 1e-5)[..., None]  # (heads,slice_num,c)

            # (2) attention among the slice tokens
            q, k, v = (
                jax.vmap(jax.vmap(proj))(slice_tokens) for proj in (self.to_q, self.to_k, self.to_v)
            )
            dots = jnp.einsum("hgc,hkc->hgk", q, k) * head_size**-0.5
            out_tokens = jnp.einsum("hgk,hkc->hgc", jax.nn.softmax(dots, axis=-1), v)

            # (3) deslice with the same weights, then merge the heads
            out = jnp.einsum("hgc,hng->hnc", out_tokens, slice_weights)
            out = out.transpose(1, 0, 2).reshape(n_points, width)
            return jax.vmap(self.to_out)(out)

    class _Block(eqx.Module):
        ln_1: eqx.nn.LayerNorm
        attn: "Transolver._PhysicsAttention"
        ln_2: eqx.nn.LayerNorm
        mlp: eqx.nn.MLP
        ln_3: eqx.nn.LayerNorm | None
        mlp2: eqx.nn.Linear | None

        def __init__(
            self: Self,
            D: int,
            width: int,
            num_heads: int,
            slice_num: int,
            kernel_size: int,
            mlp_ratio: int,
            activation_f: Callable,
            out_dim: int | None,
            *,
            key: PRNGKeyArray,
        ) -> None:
            """out_dim: if not None, this is the last block and it projects to out_dim channels."""
            keys = random.split(key, num=3)
            self.ln_1 = eqx.nn.LayerNorm(width)
            self.attn = Transolver._PhysicsAttention(
                D, width, num_heads, slice_num, kernel_size, key=keys[0]
            )
            self.ln_2 = eqx.nn.LayerNorm(width)
            # the repo's MLP with n_layers=0: Linear, activation, Linear
            self.mlp = eqx.nn.MLP(width, width, width * mlp_ratio, 1, activation_f, key=keys[1])
            if out_dim is None:
                self.ln_3, self.mlp2 = None, None
            else:
                self.ln_3 = eqx.nn.LayerNorm(width)
                self.mlp2 = eqx.nn.Linear(width, out_dim, key=keys[2])

        def __call__(
            self: Self, h: Float[Array, "n_points width"], spatial_dims: tuple[int, ...]
        ) -> Float[Array, "n_points channels"]:
            h = self.attn(jax.vmap(self.ln_1)(h), spatial_dims) + h
            h = jax.vmap(self.mlp)(jax.vmap(self.ln_2)(h)) + h
            if self.ln_3 is not None and self.mlp2 is not None:
                return jax.vmap(self.mlp2)(jax.vmap(self.ln_3)(h))
            return h

    D: int
    n_particles: int

    preprocess: eqx.nn.MLP
    blocks: list["Transolver._Block"]

    def __init__(
        self: Self,
        D: int,
        in_c: int,
        n_particles: int,
        width: int,
        n_blocks: int,
        num_heads: int = 8,
        slice_num: int = 32,
        mlp_ratio: int = 1,
        kernel_size: int = 3,
        activation_f: Callable = jax.nn.gelu,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """
        Defaults follow the repo's structured mesh Model.

        args:
            D: the dimension of the space
            in_c: number of image channels (fun_dim in the repo)
            n_particles: number of particle positions to output
            width: hidden width (n_hidden in the repo), divisible by num_heads
            n_blocks: number of Transolver blocks (n_layers in the repo)
            num_heads: number of attention heads
            slice_num: number of slices (physical states) per head
            mlp_ratio: hidden width of the block MLPs is mlp_ratio * width
            kernel_size: kernel size of the slice projection convolutions
            activation_f: activation of the MLPs
            key: key for initialization
        """
        assert width % num_heads == 0, f"width {width} must be divisible by num_heads {num_heads}"
        assert n_blocks > 0, f"n_blocks must be at least 1, got {n_blocks}"

        self.D = D
        self.n_particles = n_particles

        key, subkey = random.split(key)
        # the repo's MLP with n_layers=0: (space_dim + fun_dim) -> 2 * width -> width
        self.preprocess = eqx.nn.MLP(D + in_c, width, 2 * width, 1, activation_f, key=subkey)

        self.blocks = []
        for i in range(n_blocks):
            key, subkey = random.split(key)
            out_dim = n_particles * D if i == n_blocks - 1 else None
            self.blocks.append(
                self._Block(
                    D,
                    width,
                    num_heads,
                    slice_num,
                    kernel_size,
                    mlp_ratio,
                    activation_f,
                    out_dim,
                    key=subkey,
                )
            )

    def __call__(
        self: Self, x: Float[Array, "in_c spatial"]
    ) -> Float[Array, "n_particles out_c D"]:
        spatial_dims = x.shape[1:]
        _, grid_positions = n_body.get_indices(spatial_dims)  # (spatial,D)
        grid_positions = grid_positions.reshape(-1, self.D)  # (n_points,D)

        points = x.reshape(x.shape[0], -1).T  # (n_points,in_c), same ordering as grid_positions
        # like the repo, concatenate positions then function values
        h = jax.vmap(self.preprocess)(jnp.concat([grid_positions, points], axis=-1))

        for block in self.blocks:
            h = block(h, spatial_dims)  # the last block outputs (n_points,n_particles * D)

        # average each point's prediction of the positions over the points
        positions = jnp.mean(h, axis=0).reshape(self.n_particles, self.D)

        return positions[:, None]


class CNNDensity(eqx.Module):
    D: int
    n_particles: int
    activation_f: Callable

    conv_layers: list[eqx.nn.Conv]
    norm_layers: list[eqx.nn.LayerNorm]

    def __init__(
        self: Self,
        D: int,
        image_c: int,
        n_particles: int,
        conv_width: int,
        n_hidden_conv: int,
        kernel_size: int | Sequence[int] = 3,
        activation_f: Callable = jax.nn.gelu,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.D = D
        self.n_particles = n_particles
        self.activation_f = activation_f

        key, subkey = random.split(key)
        assert n_hidden_conv >= 1
        layer_widths = [image_c] + [conv_width] * n_hidden_conv + [n_particles]
        self.conv_layers = []
        self.norm_layers = []
        for i in range(len(layer_widths) - 2):
            in_c, out_c = layer_widths[i : i + 2]
            key, subkey = random.split(key)
            self.conv_layers.append(
                eqx.nn.Conv(D, in_c, out_c, kernel_size, padding="SAME", key=subkey)
            )
            self.norm_layers.append(eqx.nn.LayerNorm(out_c))

        key, subkey = random.split(key)
        in_c, out_c = layer_widths[-2:]
        self.conv_layers.append(
            eqx.nn.Conv(D, in_c, out_c, kernel_size, padding="SAME", key=subkey)
        )

    def __call__(
        self: Self, x: Float[Array, "in_c spatial"]
    ) -> Float[Array, "n_particles channels D"]:
        spatial_dims = x.shape[1:]
        assert spatial_dims == (spatial_dims[0],) * self.D, "spatial dims must be square"

        # pass it through the conv layers
        for conv, norm in zip(self.conv_layers[:-1], self.norm_layers):
            x = self.activation_f(conv(x))
            x = jax.vmap(norm)(x.reshape(len(x), -1).T).T.reshape(x.shape)

        x = self.conv_layers[-1](x)
        assert x.shape == (self.n_particles,) + spatial_dims
        x = x.reshape(len(x), -1)  # (n_particles,spatial) -> (n_particles,spatial_flat)

        # normalize it to a density, it adds to 1
        density = jax.nn.softmax(x, axis=1)  # (n_particles,spatial_flat)
        positions = n_body.get_indices(spatial_dims)[1].reshape(-1, self.D)  # (spatial_flat,D)
        particles = density @ positions  # (n_particles,D)

        return particles[:, None]


class EquivCNNDensity(eqx.Module):
    D: int
    n_particles: int

    class TransformerLayerNorm(eqx.Module):
        width: int
        layer_norm: eqx.nn.LayerNorm

        def __init__(self: Self, width: int) -> None:
            self.width = width
            self.layer_norm = eqx.nn.LayerNorm(width)

        def __call__(self: Self, x_multi_image: geom.MultiImage) -> geom.MultiImage:
            x = x_multi_image[((), 0)].reshape(self.width, -1).T  # (spatial_flat,width)
            # (width,spatial)
            x = jax.vmap(self.layer_norm)(x).T.reshape(
                (self.width,) + x_multi_image.get_spatial_dims()
            )
            return geom.MultiImage({((), 0): x}, x_multi_image.D, x_multi_image.is_torus)

    layers: list[
        ginjax.layers.ConvContract | ginjax.layers.VectorNeuronNonlinear | TransformerLayerNorm
    ]

    def __init__(
        self: Self,
        D: int,
        image_c: int,
        n_particles: int,
        conv_width: int,
        n_hidden_conv: int,
        conv_filters: geom.MultiImage,
        activation_f: Callable = jax.nn.gelu,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.D = D
        self.n_particles = n_particles

        in_keys = geom.Signature(((((), 0), image_c),))
        mid_keys = geom.Signature(((((), 0), conv_width),))
        out_keys = geom.Signature(((((), 0), n_particles),))

        assert n_hidden_conv >= 1
        sig_sequence = [in_keys] + [mid_keys] * n_hidden_conv + [out_keys]

        self.layers = []
        for i in range(len(sig_sequence) - 2):
            in_sig, out_sig = sig_sequence[i : i + 2]

            key, subkey1, subkey2 = random.split(key, num=3)
            self.layers.append(
                ginjax.layers.ConvContract(in_sig, out_sig, conv_filters, key=subkey1)
            )
            self.layers.append(
                ginjax.layers.VectorNeuronNonlinear(mid_keys, D, activation_f, key=subkey2)
            )
            self.layers.append(self.TransformerLayerNorm(conv_width))

        key, subkey = random.split(key)
        in_sig, out_sig = sig_sequence[-2:]
        self.layers.append(ginjax.layers.ConvContract(in_sig, out_sig, conv_filters, key=subkey))

    def __call__(
        self: Self, x: Float[Array, "in_c spatial"]
    ) -> Float[Array, "n_particles channels D"]:
        spatial_dims = x.shape[1:]

        x_multi_image = geom.MultiImage({((), 0): x}, self.D, is_torus=False)

        # pass it through the conv layers
        for layer in self.layers:
            x_multi_image = layer(x_multi_image)

        x = x_multi_image[((), 0)]  # (n_particles,spatial)
        assert x.shape == (self.n_particles,) + spatial_dims
        x = x.reshape(len(x), -1)  # (n_particles,spatial) -> (n_particles,spatial_flat)

        # normalize it to a density, it adds to 1
        density = jax.nn.softmax(x, axis=1)  # (n_particles,spatial_flat)
        positions = n_body.get_indices(spatial_dims)[1].reshape(-1, self.D)  # (spatial_flat,D)
        particles = density @ positions  # (n_particles,D)

        return particles[:, None]


def avg_relative_dist(positions: Float[Array, "batch n_particles 1 D"]) -> Float[Array, " batch"]:
    positions = positions[:, :, 0]
    n_particles = positions.shape[1]
    total_dist = jnp.sum(
        jnp.linalg.norm(positions[:, :, None] - positions[:, None], axis=-1), axis=(1, 2)
    )
    return total_dist / (n_particles**2 - n_particles)


def train_and_eval(
    data: tuple[DataLoader[NBodyDataset], DataLoader[NBodyDataset], DataLoader[NBodyDataset]],
    model: eqx.Module,
    model_name: str,
    lr: float,
    batch_size: int,
    epochs: int,
    model_dir: pathlib.Path | None = None,
    overwrite_save_model: bool = False,
    image_dir: pathlib.Path | None = None,
    verbose: int = 1,
    is_wandb: bool = False,
    wandb_project: str = "",
    args: argparse.Namespace | None = None,
    *,
    key: PRNGKeyArray,
) -> tuple[Float[Array, ""], ...]:
    if is_wandb:
        assert wandb_project != "", "wandb_project must be provided when is_wandb=True"

    train_dl, val_dl, test_dl = data
    assert isinstance(train_dl.dataset, NBodyDataset)

    mapper = training.Mapper(MSE())

    model_name_extended = f"{model_name}_L{len(train_dl.dataset)}_e{epochs}"

    key, subkey = random.split(key)
    n_params = training.count_params(model, train_dl.dataset[0][0], subkey)
    print(f"{model_name_extended} (lr:{lr:.0e}) params: {n_params:,}")

    model_path = model_dir / f"{model_name_extended}.eqx" if model_dir else None
    if model_path and model_path.is_file() and not overwrite_save_model:
        trained_model, _ = training.load(model_path, model)
    else:
        steps_per_epoch = math.ceil(len(train_dl.dataset) / batch_size)
        trained_model, _, _, _ = training.train(
            train_dl,
            mapper,
            model,
            epochs,
            optax.adamw(
                optax.warmup_cosine_decay_schedule(
                    1e-8, lr, 5 * steps_per_epoch, epochs * steps_per_epoch, 1e-7
                ),
                weight_decay=1e-5,
            ),
            val_dl,
            val_mapper=mapper,
            save_model=model_path,
            verbose=verbose,
            is_wandb=is_wandb,
            wandb_project=wandb_project,
            model_name=model_name_extended,
            args={
                **vars(args),
                "lr": lr,
                "model_name": model_name,
                "model_name_extended": model_name_extended,
            },
        )

    train_loss = training.evaluate_loop(mapper, trained_model, train_dl)
    print(f"Train Loss: {train_loss}")
    val_loss = training.evaluate_loop(mapper, trained_model, val_dl)
    print(f"Val Loss: {val_loss}")
    test_loss = training.evaluate_loop(mapper, trained_model, test_dl)
    print(f"Test Loss: {test_loss}")

    if image_dir is not None:
        test_x, test_y = next(iter(test_dl))
        test_x, test_y = jnp.array(test_x.numpy()), jnp.array(test_y.numpy())
        _, n_points, _, D = test_y.shape
        assert callable(trained_model)
        pred_y = trained_model(test_x[0])

        avg_dist_pred_y = float(avg_relative_dist(mapper.map(trained_model, test_x))[0])
        avg_dist_y = float(avg_relative_dist(test_y)[0])

        nrows, ncols = 1, 3
        _, axs = plt.subplots(
            nrows, ncols, figsize=(5 * ncols, 5 * nrows), subplot_kw={"box_aspect": 1}
        )
        n_body.plot_image(axs[0], test_x[0, 0], "input image")
        n_body.plot_bodies(
            axs[1],
            D,
            0,
            jnp.ones(n_points),
            test_y[None, 0, :, 0],
            None,
            None,
            f"truth (mean dist {avg_dist_y:.3f})",
        )
        n_body.plot_bodies(
            axs[2],
            D,
            0,
            jnp.ones(n_points),
            pred_y[None, :, 0],
            None,
            None,
            f"{model_name} prediction (mean dist {avg_dist_pred_y:.3f})",
        )

        plt.savefig(image_dir / f"{model_name}_sample_out.png")
        plt.close()

    return train_loss, val_loss, test_loss


def handleArgs() -> argparse.Namespace:
    """
    time uv run python3 scripts/n_body.py \
    --data-dir data/n_body/ --n-train 128 --n-val 128 --n-test 128 -N 16 \
    --total-time 1.5 \
    --image-dir images/n_body/
    """
    parser = utils.get_common_parser()

    # Data generation
    parser.add_argument("-D", help="the dimension of the space", type=int, default=2)
    parser.add_argument("-N", "--side-length", help="image side lengths", type=int)
    parser.add_argument(
        "--n-bodies", help="number of bodies to orbit each other", type=int, default=10
    )
    parser.add_argument("--dt", help="time increment for the simulation", type=float, default=0.01)
    parser.add_argument(
        "--total-time", help="total time for the simulation to run", type=float, default=10
    )
    parser.add_argument(
        "--initial-mass",
        help="What the set the initial masses to, in all cases they sum to 2. Identical sets all "
        "masses equal, linspace sets them to a fixed ratio, and uniform samples them from a "
        "uniform distribution. Default to uniform.",
        choices=["identical", "linspace", "uniform"],
        default="uniform",
    )
    parser.add_argument(
        "--initial-velocity",
        help="what to set the initial velocities to, either zero or normal for sampled from a "
        "normal distribution. Default to zero.",
        choices=["zero", "normal"],
        default="zero",
    )

    parser.add_argument(
        "--lr-range",
        help="benchmark model over the lr",
        type=lambda s: tuple(float(x) for x in s.split(",")) if isinstance(s, str) else None,
        default=None,
    )

    parser.add_argument(
        "--plot-gif",
        help="whether to plot the gif the input data",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    # need do to --wandb to activate, also need --wandb-entity your_wandb_name_here
    parser.add_argument("--wandb-project", help="the wandb project", type=str, default="n_body")

    return parser.parse_args()


if __name__ == "__main__":
    """
    This script learns models that take an image and preduct the positions of the n bodies.
    """
    args = handleArgs()

    if (args.lr_range is not None and len(args.lr_range) > 1) and args.model_dir is not None:
        raise ValueError(
            "args: --lr-range and --model-dir both in use, saved models do not save per lr but are "
            "overwritten."
        )

    key = random.PRNGKey(time.time_ns())
    data_dir = pathlib.Path(args.data_dir)  # don't let it be None
    image_dir = None if args.image_dir is None else pathlib.Path(args.image_dir)
    model_dir = None if args.model_dir is None else pathlib.Path(args.model_dir)

    key, subkey = random.split(key)
    data = get_dataloaders(
        data_dir,
        args.D,
        args.side_length,
        args.n_bodies,
        args.dt,
        args.total_time,
        args.n_train,
        args.n_val,
        args.n_test,
        args.initial_mass,
        args.initial_velocity,
        subkey,
        args.batch_size,
        image_dir,
        args.plot_gif,
    )

    kwargs = {
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "model_dir": model_dir,
        "overwrite_save_model": args.overwrite_save_model,
        "verbose": args.verbose,
        "is_wandb": args.wandb,
        "wandb_project": args.wandb_project,
        "image_dir": image_dir,
        "args": args,
    }

    operators = geom.make_all_operators(args.D)
    conv_filters = geom.get_invariant_filters(
        [1], [0], [0], args.D, operators, scale=geom.FilterScaling.ONE
    )

    key, *subkeys = random.split(key, num=10)
    model_list = [
        # {
        #     **kwargs,
        #     "model_name": "simple_conv",
        #     "model": SimpleConv(
        #         args.D, 1, args.n_bodies, 64, 3, args.side_length**args.D, key=subkeys[0]
        #     ),
        #     "lr": 1e-3,  # tuned, overfits
        # },
        # {
        #     **kwargs,
        #     "model_name": "LRSA",
        #     "model": LowRankSpatialAttention(
        #         args.D, 1, args.n_bodies, 64, 3, n_latents=8, key=subkeys[2]
        #     ),
        #     "lr": 1e-3,
        # },
        # {
        #     **kwargs,
        #     "model_name": "FullAttention",
        #     "model": FullAttention(args.D, 1, args.n_bodies, 64, 3, key=subkeys[3]),
        #     "lr": 1e-3,
        # },
        # {
        #     **kwargs,
        #     "model_name": "mlp_only",
        #     "model": MLPOnly(
        #         args.D, 1, args.n_bodies, 64, 0, args.side_length**args.D, key=subkeys[1]
        #     ),
        #     "lr": 1e-2,  # tuned, overfits massively
        # },
        {
            **kwargs,
            "model_name": "CNNDensity",
            "model": CNNDensity(
                args.D, 1, args.n_bodies, 64, n_hidden_conv=1, kernel_size=1, key=subkeys[1]
            ),
            "lr": 5e-2,  # tuned.
        },
        {
            **kwargs,
            "model_name": "EquivCNNDensity",
            "model": EquivCNNDensity(args.D, 1, args.n_bodies, 64, 1, conv_filters, key=subkeys[2]),
            "lr": 5e-2,
        },
        # {
        #     **kwargs,
        #     "model_name": "Transolver",
        #     "model": Transolver(args.D, 1, args.n_bodies, 64, 3, key=subkeys[5]),
        #     "lr": 1e-3,  # tuned, doesn't really learn it
        # },
    ]

    if args.lr_range is not None:
        # set the learning rates to each one in the lr_range
        model_list_ = []
        for lr in args.lr_range:
            model_list_ += [{**model_kwargs, "lr": lr} for model_kwargs in model_list]

        model_list = model_list_

    for model_kwargs in model_list:
        key, subkey = random.split(key)
        train_and_eval(data, **model_kwargs, key=subkey)
