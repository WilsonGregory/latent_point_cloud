import argparse
import itertools as it
import math
import os
import pathlib
import time
from collections.abc import Callable, Sequence
from typing import Literal, Self

import equinox as eqx
import ginjax.geometric as geom
import jax
import jax.numpy as jnp
import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
import optax
from jax import random
from jaxtyping import Array, Float, Int, PRNGKeyArray
from matplotlib.collections import LineCollection
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from latent_point_cloud import training, utils

G = 1  # the gravitational constant. These are not in actual units yet, so we can use 1.
TINY = 1e-5  # avoid divide by 0 issues
LETTERS = "abcdefghijklmnopqrstuvxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"

# PLOTTING
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def plot_image(
    ax: matplotlib.axes.Axes | None,
    img_data: Float[Array, " spatial"],
    title: str,
) -> None:
    geom.GeometricImage(img_data, 0, img_data.ndim).plot(ax, title, colorbar=True)


def plot_bodies(
    ax: matplotlib.axes.Axes | None,
    D: int,
    step: int,
    positions: Float[Array, "timesteps n_points D"],
    velocities: Float[Array, "timesteps n_points D"] | None,
    accs: Float[Array, "timesteps n_points D"] | None,
    masses: Float[Array, " n_points"],
    title: str,
) -> None:
    if ax is None:
        ax = plt.subplot(1, 1, 1)
        assert isinstance(ax, matplotlib.axes.Axes)

    current_pos = positions[step]
    ax.scatter(current_pos[..., 0], current_pos[..., 1], s=masses * 30, alpha=0.8)
    if velocities is not None:
        for one_pos, vel in zip(current_pos, velocities[step]):  # loop over n_bodies
            ax.annotate("", xytext=one_pos, xy=one_pos + vel, arrowprops={"arrowstyle": "->"})

    if accs is not None:
        for one_pos, force in zip(current_pos, accs[step]):  # loop over n_bodies
            ax.annotate("", xytext=one_pos, xy=one_pos + force, arrowprops={"arrowstyle": "->"})

    if step > 0:
        begin = max(0, step - 200)
        start_increments = positions[begin:step].reshape((-1, D))
        stop_increments = positions[begin + 1 : (step + 1)].reshape((-1, D))
        increments = [[start, stop] for start, stop in zip(start_increments, stop_increments)]
        lc = LineCollection(increments, alpha=0.5, linewidth=2, color="red")
        ax.add_collection(lc)

    ax.set_title(title)
    extent = float(jnp.max(jnp.abs(positions))) * 1.1  # 10% increase on the extent bounds
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-extent, extent)


def plot_pos(
    image_dir: pathlib.Path,
    data_name: str,
    positions: Float[Array, "timestep n_bodies D"],
    velocities: Float[Array, "timestep n_bodies D"],
    gravity_accs: Float[Array, "timestep n_bodies D"],
    ts: Float[Array, " timestep"],
    masses: Float[Array, " n_bodies"],
) -> None:
    D = positions.shape[-1]

    for step in range(len(positions)):
        plot_bodies(None, D, step, positions, velocities, gravity_accs, masses, f"t={ts[step]:.3f}")
        plt.savefig(image_dir / f"gravity_step{step}.png")
        plt.close()

    images = []
    frame_images = [x for x in os.listdir(image_dir) if "gravity_step" in x]
    for file_name in sorted(
        frame_images,
        key=lambda x: int(x[x.rfind("gravity_step") + len("gravity_step") : x.rfind(".png")]),
    ):
        images.append(Image.open(image_dir / file_name))
        os.remove(image_dir / file_name)

    # 2. Save as an animated GIF
    images[0].save(
        image_dir / f"{data_name}_animation.gif",
        save_all=True,  # Ensures all frames are included, not just the first one
        append_images=images[1:],  # Appends the rest of the frames
        duration=40,  # Duration of each frame in milliseconds (e.g., 200ms = 5 FPS)
        loop=0,  # 0 means infinite loop; omit or change for specific iterations
    )


# DATA GENERATION
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def get_indices(
    spatial_dims: tuple[int, ...],
) -> tuple[Int[Array, "spatial D"], Float[Array, "spatial D"]]:
    D = len(spatial_dims)
    if spatial_dims != (spatial_dims[0],) * D:
        raise NotImplementedError(f"get_indices: spatial_dims must be square, got {spatial_dims}")

    spatial_range = [jnp.arange(N) for N in spatial_dims]
    indices = jnp.stack(jnp.meshgrid(*spatial_range, indexing="ij"), axis=-1)

    spatial_linspace = [jnp.linspace(-1, 1, num=N) for N in spatial_dims]
    positions = jnp.stack(jnp.meshgrid(*spatial_linspace, indexing="ij"), axis=-1)
    # indices and positions need to use the same indexing so that rotations work properly.
    # But then when they are plotted (especially if using imshow), you need to make sure to swap
    # everything properly.
    return indices, positions


def get_initial_bodies_cloud(
    N: int, D: int, n_bodies: int, key: PRNGKeyArray, uniform_mass: bool, initial_velocity: bool
) -> tuple[
    Int[Array, "n_bodies D"],
    Float[Array, "n_bodies D"],
    Float[Array, " n_bodies"],
    Float[Array, "n_bodies D"],
]:
    """
    Generate the masses, positions, and initial velocities for n_bodies. If uniform_mass is false,
    the masses are sorted from highest mass to lowest mass.

    args:
        N: the size of the image to place them in.
        D: the dimension of the space
        n_bodies: the number of bodies in the simulation
        key: key for randomness
        uniform_mass: if true, all bodies have the same mass, otherwise they are uniform [0.5,1]
        initial_velocity: if true, generate random velocities from a normal distribution

    returns:
        the positions in D dimensions, masses, and velocities in D dimensions
    """
    if (N % 2) != 0:
        raise ValueError(f"Side length must be even, got {N}")

    subkey1, subkey2, subkey3 = random.split(key, num=3)
    indices, positions = get_indices((N,) * D)

    # Sample uniformly the cells: (spatial,D)
    choices = random.choice(subkey1, N**D, shape=(n_bodies, 1), replace=False, axis=0)
    indices = jnp.take_along_axis(indices.reshape(-1, D), choices, axis=0)
    positions = jnp.take_along_axis(positions.reshape(-1, D), choices, axis=0)

    # generate masses where the total mass is 20
    if uniform_mass:
        masses = 20 * jnp.ones(n_bodies) / n_bodies  # particles equal in size
    else:
        masses = jnp.sort(random.uniform(subkey2, shape=(n_bodies,), minval=0.5), descending=True)
        masses = masses * (2 / jnp.sum(masses))  # masses sum to 2

    if initial_velocity:
        velocities = random.normal(subkey3, shape=(n_bodies, D))
        velocities -= jnp.mean(masses[:, None] * velocities, 0) / jnp.mean(masses)
    else:
        velocities = jnp.zeros((n_bodies, D))

    return indices, positions, masses, velocities


def get_input_image(
    N: int, indices: Int[Array, "n_bodies D"], masses: Float[Array, " n_bodies"]
) -> Float[Array, "1 spatial"]:
    D = indices.shape[1]
    # likely a nice jax way of doing this, but this works
    point_mass = jnp.zeros((N,) * D)
    for (x, y), mass in zip(indices, masses):
        point_mass = point_mass.at[x, y].set(mass)

    return point_mass[None]


def compute_gravity_force(
    bodies_pos: Float[Array, "n_bodies D"],
    bodies_mass: Float[Array, " n_bodies"],
    softening: float,
) -> Float[Array, "n_bodies D"]:
    """
    Softening is an idea from https://github.com/pmocz/nbody-python/blob/master/nbody.py
    """
    n_bodies = len(bodies_pos)

    # along the diagonal of the first 2 elements will be the dist to itself, which should be 0
    r_vecs = bodies_pos[None] - bodies_pos[:, None]  # (n_bodies,n_bodies,D) antisymmetric
    r_cubed = jnp.sum(r_vecs**2, axis=-1, keepdims=True) + (softening**2)  # (n_bodies,n_bodies,1)
    # r_norm = jnp.linalg.norm(r_vecs, axis=-1, keepdims=True)  # (n_bodies,n_bodies,1) symmetric
    # r_vecs_unit = r_vecs / (r_norm + TINY)

    # (n_bodies,n_bodies,D)
    gravity_force = (G * bodies_mass[None, :, None] * r_vecs) / r_cubed
    diags = jnp.full(gravity_force.shape, jnp.eye(n_bodies)[..., None] != 0)
    gravity_force = jnp.where(diags, 0, gravity_force)  # set the diag vectors to 0
    return jnp.sum(gravity_force, axis=1)  # (n_bodies,D)


def integrate_over_time(
    positions: Float[Array, "n_bodies D"],
    masses: Float[Array, " n_bodies"],
    velocities: Float[Array, "n_bodies D"],
    dt: float,
    T: float,
) -> tuple[
    Float[Array, "timestep n_bodies D"],
    Float[Array, "timestep n_bodies D"],
    Float[Array, "timestep n_bodies D"],
    Float[Array, " timestep"],
]:
    """
    Given starting positions and masses, run the n-body simulation for a total of T time, in dt increments.
    There is probably very accurate code out there to do this I imagine?
    """

    gravity_acc = compute_gravity_force(positions, masses, 0.1)
    pos_history = [positions]
    vel_history = [velocities]
    gravity_history = [gravity_acc]
    t = 0.0
    ts = [t]
    while t < T:
        # kick-drift-kick from https://github.com/pmocz/nbody-python/blob/master/nbody.py
        # (1/2) kick
        velocities += gravity_acc * dt / 2.0

        # drift
        positions += velocities * dt

        # update accelerations
        gravity_acc = compute_gravity_force(positions, masses, 0.1)

        # (1/2) kick
        velocities += gravity_acc * dt / 2.0

        # update time
        t += dt

        pos_history.append(positions)
        vel_history.append(velocities)
        gravity_history.append(gravity_acc)
        ts.append(t)

    return (
        jnp.stack(pos_history),
        jnp.stack(vel_history),
        jnp.stack(gravity_history),
        jnp.stack(ts),
    )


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
        uniform_mass: bool,
        initial_velocity: bool,
        dt: float,
        T: float,
        key: PRNGKeyArray,
        image_dir: pathlib.Path | None = None,
    ) -> None:
        uniform_mass_str = "unif-mass" if uniform_mass else "no-unif-mass"
        initial_velocity_str = "initial-velocity" if initial_velocity else "no-initial-velocity"
        data_name = f"{D}D_L{n_samples}_N{N}_nbodies{n_bodies}_{uniform_mass_str}_{initial_velocity_str}_dt{dt}_T{T}"
        file_path = root / data_type / f"{data_name}.npy"
        (root / data_type).mkdir(exist_ok=True)  # construct train/val/test dir if its missing

        if file_path.is_file():
            data_dict = jnp.load(file_path, allow_pickle=True).item()
            masses = data_dict["masses"]
            indices = data_dict["indices"]  # (n_samples, n_bodies, D)
            positions = data_dict["positions"]  # (n_samples, timesteps, n_bodies, tensor)
            velocities = data_dict["velocities"]
            gravity_accs = data_dict["gravity_accs"]
            ts = data_dict["ts"]
        else:
            indices, initial_positions, masses, initial_velocities = eqx.filter_vmap(
                get_initial_bodies_cloud
            )(N, D, n_bodies, random.split(key, num=n_samples), uniform_mass, initial_velocity)

            # (n_samples, timesteps, n_bodies, tensor)
            positions, velocities, gravity_accs, ts = eqx.filter_vmap(integrate_over_time)(
                initial_positions, masses, initial_velocities, dt, T
            )

            # save positions, velocities, masses, and output positions, construct images at runtime
            jnp.save(
                file_path,
                {
                    "indices": indices,
                    "positions": positions,
                    "masses": masses,
                    "velocities": velocities,
                    "gravity_accs": gravity_accs,
                    "ts": ts,
                },
                allow_pickle=True,
            )

        self.masses = masses
        self.input_images = eqx.filter_vmap(get_input_image)(N, indices, self.masses)
        self.last_positions = positions[:, -1, :, None]
        self.last_velocities = velocities[:, -1, :, None]

        if image_dir is not None:
            plot_pos(
                image_dir,
                data_name,
                positions[0],
                velocities[0],
                gravity_accs[0],
                ts[0],
                masses[0],
            )

    def __len__(self: Self) -> int:
        return len(self.input_images)

    def __getitem__(self: Self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        # output as numpy array to be handled automatically by pytorch's dataloader
        return np.array(self.input_images[idx]), np.array(self.last_positions[idx])

        # TODO: velocities are currently unused
        # return np.asarray(self.input_images[idx]), np.asarray(
        #     jnp.concat([self.last_positions[idx], self.last_velocities[idx]], axis=1)
        # )


def get_data(
    data_dir: pathlib.Path,
    D: int,
    N: int,
    n_bodies: int,
    dt: float,
    T: float,
    n_train: int,
    n_val: int,
    n_test: int,
    uniform_mass: bool,
    initial_velocity: bool,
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
        uniform_mass,
        initial_velocity,
        dt,
        T,
        subkey1,
        image_dir if plot_gif else None,
    )

    val_dataset = NBodyDataset(
        data_dir, "val", D, N, n_val, n_bodies, uniform_mass, initial_velocity, dt, T, subkey2
    )

    test_dataset = NBodyDataset(
        data_dir, "test", D, N, n_test, n_bodies, uniform_mass, initial_velocity, dt, T, subkey3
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


class MSEPermPointLoss(training.Loss):
    """
    The MSE loss between points, taking the minimum over permutations of the points. This should be
    used as a metric at the end, not as a training loss.
    """

    def __call__(
        self: Self,
        x: Float[Array, "batch n_particles channels D"],
        y: Float[Array, "batch n_particles channels D"],
    ) -> Float[Array, ""]:
        losses = []
        for x_, y_ in zip(x, y):  # loop over batches
            losses_ = []
            for perm in it.permutations(range(len(x_))):
                x_perm = x_[jnp.array(perm)]
                losses_.append(jnp.sum((x_perm - y_) ** 2))

            losses.append(jnp.min(jnp.stack(losses_)))  # min over permutations of points

        return jnp.mean(jnp.stack(losses))  # mean over batch


class AggregateMapper(training.Mapper):
    """
    A mapper that expects the models to output the point positions, then computes the average
    pairwise distance between points, which is naturally a permutation invariant quantity.
    """

    def sum_inner(
        self: Self, positions: Float[Array, "batch n_particles 1 D"]
    ) -> Float[Array, " batch"]:
        positions = positions[:, :, 0]  # (batch, n_particles, D)
        # take the inner product for all pairs of positions, then sum over them
        return jnp.einsum("bnD,bmD->b", positions, positions)

    @eqx.filter_jit
    def __call__(
        self: Self,
        model: eqx.Module,
        x: Float[Array, "batch channels spatial"],
        y: Float[Array, "batch n_particles out_c D"],
    ) -> Float[Array, ""]:
        """
        Equivalent of the map_and_loss function.
        """
        pred_y = self.map(model, x)

        # take the inner product for all pairs of positions, then sum over them
        sum_inner_y = self.sum_inner(y)
        sum_inner_pred_y = self.sum_inner(pred_y)

        loss_outputs = [loss_f(sum_inner_pred_y, sum_inner_y) for loss_f in self.losses]

        # if we aren't reducing the batch dimension, we don't want to squeeze it out
        loss_outputs = jnp.stack(loss_outputs, axis=-1)
        if len(self.losses) == 1:
            squeeze_outputs = jnp.squeeze(loss_outputs, axis=0)
        else:
            squeeze_outputs = loss_outputs

        return squeeze_outputs


# Models


def count_params(model: eqx.Module) -> int:
    get_array_sizes = lambda m: [
        x.size for x in jax.tree_util.tree_leaves(m, is_leaf=eqx.is_array) if eqx.is_array(x)
    ]
    return sum(get_array_sizes(model))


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


class TiersCNN(eqx.Module):
    """
    Takes in an image with in_c channels and outputs n_particles with positions. This model
    consists of convolution layers with nonlinearities. It then normalizes each channel to the range
    0 to 1, applies n_particles tiers of gaussians (with small overlap) and sums over the positions
    to get
    followed by a single fully connected linear layer to the output.
    """

    D: int
    n_particles: int
    activation_f: Callable

    layers: list[eqx.nn.Conv]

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
        self.layers.append(
            eqx.nn.Conv(D, width, n_particles, kernel_size, padding="SAME", key=subkey)
        )

    def get_particle_density(
        self: Self, x: Float[Array, "in_c spatial"]
    ) -> Float[Array, "n_particles spatial"]:
        for layer in self.layers[:-1]:
            x = self.activation_f(layer(x))

        x = self.layers[-1](x)  # (n_particles,spatial)

        # # for each channel, set the the values vary spatially from 0 to 2.
        # x -= jnp.min(x, axis=tuple(range(1, 1 + self.D)), keepdims=True)  # set the min to 0
        # x /= jnp.max(x, axis=tuple(range(1, 1 + self.D)), keepdims=True)  # set the max to 0

        # I wonder if the gaussian means can be learned?
        # means of n_particles gaussians
        gaussian_means = jnp.linspace(1, 2, self.n_particles).reshape(
            (self.n_particles,) + (1,) * self.D
        )
        stdev = 1 / (2 * self.n_particles)  # this behaves like a temperature?
        var = stdev**2
        # ugh this has a feel of particles/mcmc stuff

        # one gaussian for each particle
        x = (1 / jnp.sqrt(2 * jnp.pi * var)) * jnp.exp(-((x - gaussian_means) ** 2) / (2 * var))
        # convert to a density over spatial dims. So spatially it should add up to 1.
        x /= jnp.sum(x, axis=tuple(range(1, 1 + self.D)), keepdims=True)

        return x

    def __call__(
        self: Self, x: Float[Array, "in_c spatial"]
    ) -> Float[Array, "n_particles out_c D"]:
        x = self.get_particle_density(x)
        spatial_dims = x.shape[1:]

        _, positions = get_indices(spatial_dims)  # (spatial,D)

        # (n_particles,D)
        x = jnp.sum(x[..., None] * positions[None], axis=tuple(range(1, 1 + self.D)))

        return x[:, None]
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
        _, grid_positions = get_indices(spatial_dims)  # (spatial,D)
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
        _, grid_positions = get_indices(spatial_dims)  # (spatial,D)
        grid_positions = grid_positions.reshape(-1, self.D)  # (n_points,D)

        # offsets between every query pixel i and key pixel j, (n_points,n_points,D)
        rel_pos = grid_positions[:, None] - grid_positions[None]

        tokens = x.reshape(x.shape[0], -1).T  # (n_points,in_c), same ordering as grid_positions
        h = jax.vmap(self.embed)(tokens)  # (n_points,width)

        for block in self.blocks:
            h = block(h, rel_pos)

        logits = jax.vmap(self.out_logits)(jax.vmap(self.out_norm)(h))  # (n_points,n_particles)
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
        _, grid_positions = get_indices(spatial_dims)  # (spatial,D)
        grid_positions = grid_positions.reshape(-1, self.D)  # (n_points,D)

        points = x.reshape(x.shape[0], -1).T  # (n_points,in_c), same ordering as grid_positions
        # like the repo, concatenate positions then function values
        h = jax.vmap(self.preprocess)(jnp.concat([grid_positions, points], axis=-1))

        for block in self.blocks:
            h = block(h, spatial_dims)  # the last block outputs (n_points,n_particles * D)

        # average each point's prediction of the positions over the points
        positions = jnp.mean(h, axis=0).reshape(self.n_particles, self.D)

        return positions[:, None]


class LatentPointCloud(eqx.Module):
    D: int
    n_particles: int
    activation_f: Callable

    conv_layers: list[eqx.nn.Conv]
    connecter_layers: list[eqx.nn.Linear]

    def __init__(
        self: Self,
        D: int,
        image_c: int,
        n_particles: int,
        conv_width: int,
        n_hidden_conv: int,
        spatial_dims: Sequence[int],
        connecter_width: int,
        n_hidden_connecter: int,
        kernel_size: int | Sequence[int] = 3,
        activation_f: Callable = jax.nn.gelu,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.D = D
        self.n_particles = n_particles
        self.activation_f = activation_f

        key, subkey = random.split(key)
        layer_widths = [image_c] + [conv_width] * n_hidden_conv
        self.conv_layers = []
        for i in range(len(layer_widths) - 1):
            in_c, out_c = layer_widths[i : i + 2]
            key, subkey = random.split(key)
            self.conv_layers.append(
                eqx.nn.Conv(D, in_c, out_c, kernel_size, padding="SAME", key=subkey)
            )

        last_c = layer_widths[-1]
        spatial_size = math.prod(spatial_dims)
        in_c = math.comb(spatial_size, 2) + spatial_size + spatial_size * last_c
        layer_widths = (
            [in_c] + [connecter_width] * n_hidden_connecter + [spatial_size * n_particles]
        )
        self.connecter_layers = []
        for i in range(len(layer_widths) - 1):
            in_c, out_c = layer_widths[i : i + 2]
            key, subkey = random.split(key)
            self.connecter_layers.append(eqx.nn.Linear(in_c, out_c, key=subkey))

    def getShiftA(
        self: Self, img_data: Float[Array, " spatial"]
    ) -> tuple[Float[Array, " D"], Float[Array, "D D"]]:
        spatial_dims = img_data.shape
        assert spatial_dims == (spatial_dims[0],) * self.D  # does it still need to be square?
        _, positions = get_indices(spatial_dims)  # (spatial,D)

        topk = self.D + 1
        # topk indices on the flattened image
        topk_pixel_idxs = jnp.argsort(img_data.ravel(), descending=True)[:topk]

        # topk indices as vectors on the d-dimensional image.
        topk_indices = positions.reshape(-1, self.D)[topk_pixel_idxs]  # (topk,D)

        assert topk_indices.shape == (topk, self.D)

        shift = topk_indices[0]  # (D,)
        A = topk_indices[1:].T  # (topk-1,D) -> (D,topk-1)

        return shift, A

    def shiftQR(
        self: Self, img_data: Float[Array, " spatial"]
    ) -> tuple[Float[Array, " D"], Float[Array, "D D"], Float[Array, "D D"]]:
        shift, A = self.getShiftA(img_data)

        A_minus_shift = A - shift[:, None]

        Q, R = jnp.linalg.qr(A_minus_shift)

        # set the diagonal to all positive
        sign_adjustment = jnp.diag(jnp.sign(jnp.diag(R)))
        Q = Q @ sign_adjustment
        R = sign_adjustment @ R

        return shift, Q, R

    def __call__(
        self: Self, x: Float[Array, "in_c spatial"]
    ) -> Float[Array, "n_particles channels D"]:
        # calculate at the beginning so argsort doesn't enter into the optimization
        shift, Q, _ = self.shiftQR(x[0])

        # pass it through the conv layers
        for layer in self.conv_layers[:-1]:
            x = self.activation_f(layer(x))

        x = self.conv_layers[-1](x)

        spatial_dims = x.shape[1:]
        x = x.reshape(x.shape[0], -1)  # (channels,spatial) -> (channels,spatial_flat)

        # rotate then translate
        _, positions = get_indices(spatial_dims)  # centered positions. (spatial,D)
        positions = positions.reshape(-1, self.D)  # (spatial_flat,D)
        canon_positions = (Q @ positions.T).T - shift[None]  # TODO: do I need to shift/rotate back?
        n_points = len(canon_positions)

        dots = canon_positions @ canon_positions.T  # (spatial_flat,spatial_flat)
        dots = dots[jnp.triu_indices(n_points)].reshape(-1)  # (n_points choose 2,)

        x = jnp.concat([dots, x.ravel()])

        for layer in self.connecter_layers[:-1]:
            x = self.activation_f(layer(x))

        coeffs = self.connecter_layers[-1](x).reshape(self.n_particles, n_points)
        # scalars are universal setup
        coeffs = coeffs / (jnp.sum(coeffs, axis=1, keepdims=True) + 1e-5)  # (n_particles,n_points)
        out = jnp.sum(coeffs[..., None] * canon_positions[None], axis=1)  # (n_particles,D)
        # out = jnp.sum(coeffs[..., None] * positions[None], axis=1)  # (n_particles,D)

        return out[:, None]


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
) -> tuple[Float[Array, ""], ...]:
    if is_wandb:
        assert wandb_project != "", "wandb_project must be provided when is_wandb=True"

    train_dl, val_dl, test_dl = data
    assert isinstance(train_dl.dataset, NBodyDataset)

    mapper = training.Mapper(MSE())
    # mapper = AggregateMapper(MSE())

    model_name_extended = f"{model_name}_L{len(train_dl.dataset)}_e{epochs}"
    print(f"{model_name_extended} params: {count_params(model):,}")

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

        nrows, ncols = 1, 1
        _, axs = plt.subplots(
            nrows, ncols, figsize=(5 * ncols, 5 * nrows), subplot_kw={"box_aspect": 1}
        )
        # plot_image(axs[0], test_x[0, 0], "input image")
        # plot_bodies(
        #     axs[1],
        #     D,
        #     0,
        #     test_y[None, 0, :, 0],
        #     None,
        #     None,
        #     jnp.ones(n_points),
        #     f"truth (mean dist {avg_dist_y:.3f})",
        # )
        plot_bodies(
            axs,
            D,
            0,
            pred_y[None, :, 0],
            None,
            None,
            jnp.ones(n_points),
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
        "--uniform-mass",
        help="use uniform masses",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--initial-velocity",
        help="if true, give the bodies initial velocities",
        action=argparse.BooleanOptionalAction,
        default=False,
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
    args = handleArgs()

    key = random.PRNGKey(time.time_ns())
    data_dir = pathlib.Path(args.data_dir)  # don't let it be None
    image_dir = None if args.image_dir is None else pathlib.Path(args.image_dir)
    model_dir = None if args.model_dir is None else pathlib.Path(args.model_dir)

    key, subkey = random.split(key)
    data = get_data(
        data_dir,
        args.D,
        args.side_length,
        args.n_bodies,
        args.dt,
        args.total_time,
        args.n_train,
        args.n_val,
        args.n_test,
        args.uniform_mass,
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
        # # {
        # #     **kwargs,
        # #     "model_name": "tiers_cnn",
        # #     "model": TiersCNN(
        # #         args.D, 1, args.n_bodies, 64, 3, args.side_length**args.D, key=subkeys[0]
        # #     ),
        # #     "lr": 1e-3,
        # # },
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
            "model_name": "LatentPointCloud",
            "model": LatentPointCloud(
                args.D, 1, args.n_bodies, 64, 2, (args.side_length,) * args.D, 32, 2, key=subkeys[1]
            ),
            "lr": 5e-4,  # tuned. For L=10240, use 5e-3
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
        train_and_eval(data, **model_kwargs)
