import argparse
import math
import pathlib
import time
from collections.abc import Callable, Sequence
from typing import Literal, Self

import equinox as eqx
import ginjax.geometric as geom
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
from jax import random
from jaxtyping import Array, Float, PRNGKeyArray
from torch.utils.data import DataLoader, Dataset

from latent_point_cloud import models, training, utils
from latent_point_cloud.data_gen import n_body

"""
The purpose of this script is to have longer rollouts of the n_body experiment. This requires 
1. Being able to handle initial velocities, because velocities build over time
2. Swapping to use the larger rendered images, because the original tiny images with a single
    activated pixel can not handle the granularity after we get off the grid.

Currently the output is still a point cloud, not an image. But we may be swapping to an image output
if I can figure out how to handle the weird gradients in that case.
"""


class NBodyDataset(Dataset):
    D: int
    initial_position: tuple[Literal["uniform-grid"], int] | tuple[Literal["uniform-cloud"], float]
    n_simulation_traj: int
    n_bodies: int
    initial_mass: Literal["identical", "linspace", "uniform"]
    initial_velocity: Literal["zero", "normal"]
    dt: float
    T_max: float

    N: int
    integrator_steps: int
    int_steps_per_em_step: int
    samples_per_traj: int
    past_steps: int
    future_steps: int

    masses: Float[Array, "n_samples n_bodies"]
    positions: Float[Array, "n_samples timesteps n_bodies D"]
    velocities: Float[Array, "n_samples timesteps n_bodies D"]
    images: Float[Array, "n_samples timesteps spatial"]

    def __init__(
        self: Self,
        root: pathlib.Path,
        D: int,
        N: int,
        initial_extent: float,
        n_simulation_traj: int,
        n_bodies: int,
        total_mass: float,
        initial_mass: Literal["identical", "linspace", "uniform"],
        initial_velocity: Literal["zero", "normal"],
        integrator_dt: float,
        T_max: float,
        key: PRNGKeyArray,
        emulator_dt: float,
        past_steps: int,
        future_steps: int = 1,
        image_dir: pathlib.Path | None = None,
    ) -> None:
        self.D = D
        self.initial_position = ("uniform-cloud", initial_extent)
        self.n_simulation_traj = n_simulation_traj
        self.n_bodies = n_bodies
        self.initial_mass = initial_mass
        self.initial_velocity = initial_velocity
        self.integrator_dt = integrator_dt
        self.T_max = T_max

        assert emulator_dt >= integrator_dt

        self.N = N
        self.n_simulation_traj = n_simulation_traj
        self.past_steps = past_steps
        self.future_steps = future_steps

        _, masses, positions, velocities, _, _ = n_body.get_data(
            root,
            D,
            self.initial_position,
            n_simulation_traj,
            n_bodies,
            total_mass,
            initial_mass,
            initial_velocity,
            integrator_dt,
            T_max,
            key,
            image_dir,
        )

        # TODO: should maybe be as numpy arrays?
        self.masses = masses
        self.positions = positions
        self.velocities = velocities

        self.integrator_steps = positions.shape[1]
        # how many integrator steps to take per emulator step. Since we save all the integrator
        # steps, we can generate training points from all of them by overlapping the sections.
        self.int_steps_per_em_step = round(emulator_dt / integrator_dt)

        # number of data points we can make from each simulation trajectory
        self.samples_per_traj = (
            self.integrator_steps - (past_steps + future_steps - 1) * self.int_steps_per_em_step
        )
        assert self.samples_per_traj >= 1

        vmap_render = eqx.filter_vmap(
            jax.vmap(n_body.render_bodies, in_axes=(None, 0, None, None, None, None))
        )
        # (n_simulation_traj,timesteps,spatial)
        self.images = vmap_render(masses, positions, N, 2, 1.0, "clip")

    def __len__(self: Self) -> int:
        return self.n_simulation_traj * self.samples_per_traj

    def __getitem__(
        self: Self, idx: int
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        returns:
            tuple of input images of shape (past_steps,spatial) and output
            masses: (n_bodies,)
            positions: (future_steps,n_bodies,D)
            velocities: (future_steps,n_bodies,D)
        """
        # output as numpy array to be handled automatically by pytorch's dataloader
        traj_idx, int_step_start = divmod(idx, self.samples_per_traj)

        imgs = []
        for i in range(self.past_steps):
            step_idx = int_step_start + self.int_steps_per_em_step * i
            imgs.append(self.images[traj_idx, step_idx])

        rollout_positions = []
        rollout_velocities = []
        for i in range(self.past_steps, self.past_steps + self.future_steps):
            step_idx = int_step_start + self.int_steps_per_em_step * i
            rollout_positions.append(self.positions[traj_idx, step_idx])
            rollout_velocities.append(self.velocities[traj_idx, step_idx])

        return np.stack(imgs), (
            np.array(self.masses[traj_idx]),
            np.stack(rollout_positions),
            np.stack(rollout_velocities),
        )

    def __str__(self: Self) -> str:
        return n_body.get_data_name(
            self.D,
            self.initial_position,
            self.n_simulation_traj,
            self.n_bodies,
            self.initial_mass,
            self.initial_velocity,
            self.integrator_dt,
            self.T_max,
        )


def get_dataloaders(
    data_dir: pathlib.Path,
    D: int,
    N: int,
    initial_extent: float,
    n_bodies: int,
    dt: float,
    T_max: float,
    total_mass: float,
    n_train: int,
    n_val: int,
    n_test: int,
    initial_mass: Literal["identical", "linspace", "uniform"],
    initial_velocity: Literal["zero", "normal"],
    key: PRNGKeyArray,
    emulator_dt: float,
    past_steps: int,
    batch_size: int,
    image_dir: pathlib.Path | None,
    plot_gif: bool,
) -> tuple[DataLoader[NBodyDataset], DataLoader[NBodyDataset], DataLoader[NBodyDataset]]:
    subkey1, subkey2, subkey3 = random.split(key, num=3)
    train_dataset = NBodyDataset(
        data_dir / "train",
        D,
        N,
        initial_extent,
        n_train,
        n_bodies,
        total_mass,
        initial_mass,
        initial_velocity,
        dt,
        T_max,
        subkey1,
        emulator_dt,
        past_steps,
    )

    val_dataset = NBodyDataset(
        data_dir / "val",
        D,
        N,
        initial_extent,
        n_val,
        n_bodies,
        total_mass,
        initial_mass,
        initial_velocity,
        dt,
        T_max,
        subkey2,
        emulator_dt,
        past_steps,
    )

    test_dataset = NBodyDataset(
        data_dir / "test",
        D,
        N,
        initial_extent,
        n_test,
        n_bodies,
        total_mass,
        initial_mass,
        initial_velocity,
        dt,
        T_max,
        subkey3,
        emulator_dt,
        past_steps,
        image_dir=image_dir if plot_gif else None,
    )
    # TODO: no normalization?

    train_dl = DataLoader(train_dataset, batch_size, shuffle=True)
    val_dl = DataLoader(val_dataset, batch_size, shuffle=False)
    test_dl = DataLoader(test_dataset, batch_size, shuffle=False)

    return train_dl, val_dl, test_dl


# Training


class MassPosVelMapper(training.Mapper):
    mass_in_loss: bool

    def __init__(
        self: Self, losses: training.Loss | Sequence[training.Loss], mass_in_loss: bool
    ) -> None:
        """
        Constructor, takes a list of losses.

        args:
            losses: a sequence of losses, must be at least 1
        """
        super().__init__(losses)
        self.mass_in_loss = mass_in_loss

    @eqx.filter_jit
    def __call__(
        self: Self,
        model: eqx.Module,
        x: Float[Array, "batch spatial"],
        y: tuple[
            Float[Array, "batch n_bodies"],
            Float[Array, "batch n_bodies D"],
            Float[Array, "batch n_bodies D"],
        ],
    ) -> Float[Array, ""]:
        """
        Equivalent of the map_and_loss function.
        """
        y_mass, y_pos, y_vel = y
        pred_mass, pred_pos, pred_vel = self.map(model, x)
        # loss is the sum of the loss of the position and velocity. This makes sense for MSE, does
        # it still make sense for a relative error measure?
        if self.mass_in_loss:
            loss_outputs = [
                loss_f(pred_mass, y_mass) + loss_f(pred_pos, y_pos) + loss_f(pred_vel, y_vel)
                for loss_f in self.losses
            ]
        else:
            loss_outputs = [
                loss_f(pred_pos, y_pos) + loss_f(pred_vel, y_vel) for loss_f in self.losses
            ]

        loss_outputs = jnp.stack(loss_outputs, axis=-1)
        if len(self.losses) == 1:  # squeeze out losses if there is just 1
            loss_outputs = jnp.squeeze(loss_outputs, axis=-1)  # () or (batch,)

        return loss_outputs  # (), (batch,), (losses,), or (batch,losses)


# Models


class ZeroBaseline(eqx.Module):
    D: int
    n_bodies: int
    total_mass: float

    def __init__(self: Self, D: int, n_bodies: int, total_mass: float) -> None:
        self.D = D
        self.n_bodies = n_bodies
        self.total_mass = total_mass

    def __call__(
        self: Self, x: Float[Array, "in_c spatial"], n_steps: int = 1
    ) -> tuple[
        Float[Array, " n_bodies"],
        Float[Array, "n_steps n_bodies D"],
        Float[Array, "n_steps n_bodies D"],
    ]:
        return (
            jnp.ones(self.n_bodies) * (self.total_mass / self.n_bodies),
            jnp.zeros((n_steps, self.n_bodies, self.D)),
            jnp.zeros((n_steps, self.n_bodies, self.D)),
        )


class TemporalPointCloudTransformer(eqx.Module):
    """
    A point cloud transformer.
    """

    class CrossBlock(eqx.Module):
        n_time: int
        n_points: int
        num_heads: int

        attn_norm: eqx.nn.LayerNorm
        q_proj: eqx.nn.Linear
        k_proj: eqx.nn.Linear
        v_proj: eqx.nn.Linear
        out_proj: eqx.nn.Linear
        rel_bias: eqx.nn.MLP
        ffn_norm: eqx.nn.LayerNorm
        ffn: eqx.nn.MLP

        def __init__(
            self: Self,
            D: int,
            n_time: int,
            n_points: int,
            width: int,
            num_heads: int,
            ffn_width: int,
            rel_bias_width: int,
            activation_f: Callable,
            *,
            key: PRNGKeyArray,
        ) -> None:
            keys = random.split(key, num=6)
            self.n_time = n_time
            self.n_points = n_points
            self.num_heads = num_heads
            self.attn_norm = eqx.nn.LayerNorm(width)
            self.q_proj = eqx.nn.Linear(width, width, key=keys[0])
            self.k_proj = eqx.nn.Linear(width, width, key=keys[1])
            self.v_proj = eqx.nn.Linear(width, width, key=keys[2])
            self.out_proj = eqx.nn.Linear(width, width, key=keys[3])
            self.rel_bias = eqx.nn.MLP(
                D + 1, num_heads, rel_bias_width, 1, activation_f, key=keys[4]
            )
            self.ffn_norm = eqx.nn.LayerNorm(width)
            self.ffn = eqx.nn.MLP(width, width, ffn_width, 1, activation_f, key=keys[5])

        def __call__(
            self: Self,
            h: Float[Array, "n_time*n_points width"],
            rel_pos: Float[Array, "n_time*n_points n_time*n_points D+1"],
        ) -> Float[Array, "n_points width"]:
            width = h.shape[-1]
            h_last = h.reshape(self.n_time, self.n_points, width)[-1]  # (n_point,width)
            head_size = width // self.num_heads

            q = jax.vmap(self.q_proj)(jax.vmap(self.attn_norm)(h_last))  # (n_point,width)
            k = jax.vmap(self.k_proj)(jax.vmap(self.attn_norm)(h))  # (n_time*n_point,width)
            v = jax.vmap(self.v_proj)(jax.vmap(self.attn_norm)(h))  # (n_time*n_point,width)
            q, k, v = (a.reshape(len(a), self.num_heads, head_size) for a in (q, k, v))
            # (n_time*n_point,n_heads,head_size) or (n_point,n_heads,head_size)

            logits = jnp.einsum("ihd,jhd->hij", q, k) / jnp.sqrt(head_size)

            # (n_points,n_time*n_points,D+1)
            rel_pos = rel_pos.reshape((self.n_time, self.n_points) + rel_pos.shape[1:])[-1]
            bias = jnp.moveaxis(jax.vmap(jax.vmap(self.rel_bias))(rel_pos), -1, 0)  # (heads,i,j)
            weights = jax.nn.softmax(logits + bias, axis=-1)  # softmax over the keys j

            attn_out = jnp.einsum("hij,jhd->ihd", weights, v).reshape(self.n_points, width)
            h_last = h_last + jax.vmap(self.out_proj)(attn_out)

            return h_last + jax.vmap(self.ffn)(jax.vmap(self.ffn_norm)(h_last))

    D: int
    n_time: int
    n_points: int

    encoder: eqx.nn.Linear
    blocks: list[models.SelfAttention]
    cross_block: CrossBlock
    out_norm: eqx.nn.LayerNorm
    decoder: eqx.nn.Linear

    def __init__(
        self: Self,
        D: int,
        in_c: int,
        out_c: int,
        n_time: int,
        n_points: int,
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
        self.n_time = n_time
        self.n_points = n_points

        key, subkey = random.split(key)
        self.encoder = eqx.nn.Linear(in_c, width, key=subkey)

        self.blocks = []
        for _ in range(n_blocks):
            key, subkey = random.split(key)
            self.blocks.append(
                models.SelfAttention(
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
        self.cross_block = self.CrossBlock(
            D,
            n_time,
            n_points,
            width,
            num_heads,
            ffn_mult * width,
            rel_bias_width,
            activation_f,
            key=subkey,
        )

        key, subkey = random.split(key)
        self.out_norm = eqx.nn.LayerNorm(width)
        self.decoder = eqx.nn.Linear(width, out_c, key=subkey)

    def __call__(
        self: Self,
        x: Float[Array, "n_time n_points in_c"],
        positions: Float[Array, "n_time n_points D"],
    ) -> Float[Array, "n_particles out_c"]:
        # (n_time, n_points, 1)
        time_positions = jnp.full(positions.shape[:2], jnp.arange(len(x))[:, None])[..., None]
        positions = jnp.concat([positions, time_positions], axis=-1)  # (n_time,n_points,D+1)
        positions = positions.reshape(-1, self.D + 1)  # (n_time*n_points,D+1)

        rel_pos = positions[:, None] - positions[None]  # (n_time*n_points,n_time*n_points,D+1)
        x = x.reshape(-1, x.shape[-1])  # (n_time*n_points,in_c)

        x = jax.vmap(self.encoder)(x)  # (n_time*n_points,width)

        for block in self.blocks:
            x = block(x, rel_pos)

        x = self.cross_block(x, rel_pos)  # (n_points,width)

        return jax.vmap(self.decoder)(jax.vmap(self.out_norm)(x))  # (n_points,out_c)


class DensityDynamicsModel(eqx.Module):
    """
    A model which takes multiple past steps of image inputs and outputs the positions of the n
    bodies at some future time. An identical CNN encoder is run on each input image and outputs
    n_bodies + 1 fields. The first n_bodies are normalized to spatial densities and used with
    the grid positions to plot the positions. Then densities are then used to generate a mass field.

    The position and masses are then input to a transformer model to compute the velocity of each
    body at the final input step. The final positions, velocities, and masses are then input to the
    exact n_body.integrate_over_time function to run the n-body dynamics for some specified amount
    of time. Again, the time should be relatively short or the model will struggle to learn it.
    """

    D: int
    n_bodies: int
    integrator_dt: float
    T_max: float
    emulator_dt: float

    cnn_encoder: models.EquivCNN | models.CNN
    velocity_predictor: TemporalPointCloudTransformer

    def __init__(
        self: Self,
        D: int,
        n_bodies: int,
        integrator_dt: float,
        T_max: float,
        emulator_dt: float,
        cnn_encoder: models.EquivCNN | models.CNN,
        velocity_predictor: TemporalPointCloudTransformer,
    ) -> None:
        self.D = D
        self.n_bodies = n_bodies
        self.integrator_dt = integrator_dt
        self.T_max = T_max
        self.emulator_dt = emulator_dt

        self.cnn_encoder = cnn_encoder
        self.velocity_predictor = velocity_predictor

    def forward_image(
        self: Self, x: Float[Array, "in_c spatial"]
    ) -> tuple[Float[Array, " n_bodies"], Float[Array, "n_bodies D"]]:
        """
        For a single image, compute the masses and positions of the particles
        """
        spatial_dims = x.shape[1:]

        x = self.cnn_encoder(x)
        assert x.shape == (self.n_bodies + 1,) + spatial_dims
        x = x.reshape(self.n_bodies + 1, -1)  # (n_bodies + 1, spatial_flat)
        x_pos, x_mass = x[: self.n_bodies], x[-1]

        # normalize it to a density, it adds to 1
        density = jax.nn.softmax(x_pos, axis=1)  # (n_bodies,spatial_flat)
        grid = n_body.get_indices(spatial_dims)[1].reshape(-1, self.D)  # (spatial_flat,D)
        initial_positions = density @ grid  # (n_bodies,D)

        masses = density @ x_mass.ravel()  # (n_bodies,)
        return masses, initial_positions

    def predict_velocity(
        self: Self,
        masses: Float[Array, " n_bodies"],
        positions: Float[Array, "past_steps n_bodies D"],
    ) -> Float[Array, "n_bodies D"]:
        """
        Given masses and the positions over the past steps, predict the velocity at the final past
        step.

        args:
            masses: the bodies masses, shape (n_bodies,)
            positions: the positions of the bodies, shape (past_steps, n_bodies, D)

        returns:
            the velocities at the final past step, shape (n_bodies,D)
        """
        # (past_steps,n_bodies,1)
        masses = jnp.full(positions.shape[:2], masses[None, :])[..., None]
        return self.velocity_predictor(jnp.concat([masses, positions], axis=-1), positions)

    def predict_particles(
        self: Self, x: Float[Array, "past_steps spatial"], n_steps: int = 1
    ) -> tuple[
        Float[Array, " n_bodies"],
        Float[Array, "T_max*future_steps n_bodies D"],
        Float[Array, "T_max*future_steps n_bodies D"],
        Float[Array, "T_max*future_steps n_bodies D"],
    ]:
        # (past_steps,n_bodies), (past_steps,n_bodies,D)
        # Instead of treating each past_step as a channel into the CNN, we apply the same CNN to
        # each past step to independently deduce their masses and positions.
        masses, initial_positions = jax.vmap(self.forward_image)(x[:, None])
        # each image corresponds to the same n_bodies, and we assume masses are constant in time
        masses = jnp.mean(masses, axis=0)

        # this is the velocity at the most recent past step
        initial_velocities = self.predict_velocity(masses, initial_positions)

        # TODO: either use integrate_over_time, or learn this part
        positions, velocities, accelerations, _ = n_body.integrate_over_time(
            masses,
            initial_positions[-1],
            initial_velocities,
            self.integrator_dt,
            self.emulator_dt * n_steps,
        )

        return masses, positions, velocities, accelerations

    def __call__(
        self: Self, x: Float[Array, "past_steps spatial"], n_steps: int = 1
    ) -> tuple[
        Float[Array, " n_bodies"],
        Float[Array, "n_steps n_bodies D"],
        Float[Array, "n_steps n_bodies D"],
    ]:
        if n_steps != 1:
            raise NotImplementedError(
                f"EquivCNNDensity::__call__: n_steps must be 1, got {n_steps}"
            )

        masses, positions, velocities, _ = self.predict_particles(x, n_steps)
        return masses, positions[-n_steps:], velocities[-n_steps:]  # the last position


def train_and_eval(
    data: tuple[DataLoader[NBodyDataset], DataLoader[NBodyDataset], DataLoader[NBodyDataset]],
    model: eqx.Module,
    model_name: str,
    lr: float,
    batch_size: int,
    epochs: int,
    mass_in_loss: bool,
    model_dir: pathlib.Path | None = None,
    overwrite_save_model: bool = False,
    image_dir: pathlib.Path | None = None,
    plot_gif: bool = False,
    verbose: int = 1,
    is_wandb: bool = False,
    wandb_project: str = "",
    args: argparse.Namespace | None = None,
) -> tuple[Float[Array, ""], ...]:
    if is_wandb:
        assert wandb_project != "", "wandb_project must be provided when is_wandb=True"

    train_dl, val_dl, test_dl = data
    assert isinstance(train_dl.dataset, NBodyDataset)

    mapper = MassPosVelMapper(training.MSE(), mass_in_loss)

    model_name_extended = f"{model_name}_L{len(train_dl.dataset)}_e{epochs}"

    n_params = training.count_params(model)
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

    # print(jnp.mean(batched_test_loss))  # should match above
    # print(jnp.min(batched_test_loss), jnp.max(batched_test_loss))
    # # HERE: plot a histogram
    # _, ax = plt.subplots(figsize=(6, 4))
    # ax.hist(np.asarray(batched_test_loss), bins=50)
    # ax.axvline(float(jnp.mean(batched_test_loss)), color="black", linestyle="--", label="mean")
    # ax.set_xlabel("Test loss (position + velocity squared error)")
    # ax.set_ylabel("Number of test samples")
    # ax.set_title(f"{model_name_extended} test loss distribution")
    # ax.legend()
    # plt.tight_layout()

    # if image_dir is not None:
    #     plt.savefig(image_dir / f"{model_name_extended}_test_loss_hist.png")
    # else:
    #     plt.show()
    # plt.close()

    if image_dir is not None:
        test_x, test_y = next(iter(test_dl))
        # test_x: (gpus, batch_per_gpu, past_steps, spatial)
        # test_y: (gpus, batch_per_gpu, future_steps, n_bodies, D), (gpus, batch_per_gpu, future_steps, n_bodies, D)
        test_x, test_y = training.tensor_to_jax(test_x), training.tensor_to_jax(test_y)

        # # Plot the test sample with the highest loss instead of the first one. test_dl is not
        # # shuffled, so the index into batched_test_loss is the index into test_dl.dataset.
        # batched_test_loss = training.batched_evaluate_loop(
        #     MassPosVelMapper(training.BatchedMSE(), mass_in_loss), trained_model, test_dl
        # )
        # worst_idx = int(jnp.argmax(batched_test_loss))
        # print(f"Plotting worst test sample {worst_idx}, loss: {batched_test_loss[worst_idx]:.3e}")
        # # collate a batch of 1 the same way test_dl does, shape (1, 1, ...) = (gpus, batch_per_gpu, ...)
        # test_x, test_y = training.tensor_to_jax(test_dl.collate_fn([test_dl.dataset[worst_idx]]))
        # # test_x, test_y = training.tensor_to_jax(test_x), training.tensor_to_jax(test_y)

        # Here!
        # Plot the predicted density field of each body, and the mass field, for each past step of
        # the first test sample. This repeats the steps of DensityDynamicsModel.forward_image,
        # because forward_image only returns the masses and positions.
        assert isinstance(trained_model, DensityDynamicsModel)
        n_bodies = trained_model.n_bodies
        assert args is not None
        nrows, ncols = args.past_steps, n_bodies + 1
        _, axs = plt.subplots(
            nrows,
            ncols,
            figsize=(5 * ncols, 5 * nrows),
            subplot_kw={"box_aspect": 1},
            squeeze=False,
        )
        for i in range(args.past_steps):
            img = test_x[0, 0, i]  # (spatial)
            fields = trained_model.cnn_encoder(img[None])  # (n_bodies + 1, spatial)
            # softmax over the flattened spatial dims, same as forward_image
            densities = jax.nn.softmax(fields[:n_bodies].reshape(n_bodies, -1), axis=1).reshape(
                (n_bodies,) + img.shape
            )
            for b in range(n_bodies):
                n_body.plot_image(axs[i, b], densities[b], f"step {i}, body {b} density")
            n_body.plot_image(axs[i, n_bodies], fields[-1], f"step {i}, mass field")

        plt.savefig(image_dir / f"{model_name}_{test_dl.dataset}_densities.png")
        plt.close()

        assert isinstance(trained_model, DensityDynamicsModel)  # tmp
        # shape (gpus, batch_per_gpu, ...)
        pred_masses, pred_positions, pred_velocities, pred_accelerations = jax.vmap(
            jax.vmap(trained_model.predict_particles)
        )(test_x)

        mass_mse = training.MSE()(pred_masses[0, 0, None], test_y[0][0, 0, None])
        pos_mse = training.MSE()(pred_positions[0, 0, -1:], test_y[1][0, 0, -1:])
        vel_mse = training.MSE()(pred_velocities[0, 0, -1:], test_y[2][0, 0, -1:])

        assert args is not None
        nrows, ncols = 1, args.past_steps + 2
        _, axs = plt.subplots(
            nrows, ncols, figsize=(5 * ncols, 5 * nrows), subplot_kw={"box_aspect": 1}
        )
        for i in range(args.past_steps):
            n_body.plot_image(axs[i], test_x[0, 0, i], f"input image {i}")

        # maybe should use render image here instead?
        n_body.plot_bodies(
            axs[args.past_steps],
            trained_model.D,
            0,
            test_y[0][0, 0],
            test_y[1][0, 0, 0, None],
            test_y[2][0, 0, 0, None],
            None,
            "truth",
        )
        n_body.plot_bodies(
            axs[args.past_steps + 1],
            trained_model.D,
            0,
            pred_masses[0, 0],  # predicted masses are bad
            pred_positions[0, 0, -1:],
            pred_velocities[0, 0, -1:],
            None,
            f"{model_name} (m,p,v: {mass_mse:.2e},{pos_mse:.2e},{vel_mse:.2e})",
        )

        plt.savefig(image_dir / f"{model_name}_{test_dl.dataset}_sample_out.png")
        plt.close()

        if plot_gif:
            n_body.plot_pos(
                image_dir,
                f"{model_name}_{test_dl.dataset}",
                pred_masses[0, 0],
                pred_positions[0, 0],
                pred_velocities[0, 0],
                pred_accelerations[0, 0],
                jnp.arange(len(pred_positions[0, 0])) * trained_model.integrator_dt,
            )

    return train_loss, val_loss, test_loss


def handleArgs() -> argparse.Namespace:
    """
    time uv run python3 scripts/n_body_rollouts.py \
    --data-dir data/n_body/ --n-train 128 --n-val 128 --n-test 128 \
    -N 64 --n-bodies 3 --initial-mass uniform \
    --T-max 0.1 --dt 0.01 --emulator-dt 0.02 --past-steps 2 \
    --image-dir images/n_body/dynamics/ --model-dir data/n_body/runs/dynamics/
    """
    parser = utils.get_common_parser()

    # Data generation
    parser.add_argument("-D", help="the dimension of the space", type=int, default=2)
    parser.add_argument("-N", "--side-length", help="image side lengths", type=int, default=256)
    parser.add_argument(
        "--initial-extent",
        help="bounding box to generate the initial points inside, up to 1.0. Defaults to 0.75.",
        type=float,
        default=0.75,
    )
    parser.add_argument(
        "--n-bodies", help="number of bodies to orbit each other", type=int, default=10
    )
    parser.add_argument("--dt", help="time increment for the integrator", type=float, default=0.01)
    parser.add_argument(
        "--T-max", help="total time for the simulation to run", type=float, default="10.0"
    )
    parser.add_argument("--total-mass", help="total mass of all bodies", type=float, default=2.0)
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

    # Emulator setup
    parser.add_argument(
        "--emulator-dt", help="timestep increment of the emulator", type=float, default=0.1
    )
    parser.add_argument(
        "--past-steps", help="number of past steps to use as input", type=int, default=2
    )

    parser.add_argument(
        "--lr-range",
        help="benchmark model over the lr",
        type=lambda s: tuple(float(x) for x in s.split(",")) if isinstance(s, str) else None,
        default=None,
    )
    parser.add_argument(
        "--mass-in-loss",
        help="whether to train on the mass",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    parser.add_argument(
        "--plot-gif",
        help="whether to plot the gif the input data",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    # need do to --wandb to activate, also need --wandb-entity your_wandb_name_here
    parser.add_argument(
        "--wandb-project", help="the wandb project", type=str, default="n_body_dynamics"
    )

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

    kwargs = {
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "mass_in_loss": args.mass_in_loss,
        "model_dir": model_dir,
        "overwrite_save_model": args.overwrite_save_model,
        "verbose": args.verbose,
        "is_wandb": args.wandb,
        "wandb_project": args.wandb_project,
        "image_dir": image_dir,
        "plot_gif": args.plot_gif,
        "args": args,
    }

    operators = geom.make_all_operators(args.D)
    conv_filters = geom.get_invariant_filters(
        [1], [0], [0], args.D, operators, scale=geom.FilterScaling.ONE
    )

    T_range = args.T_max

    # model label -> (len(T_range), n_trials) array of test losses
    key, subkey = random.split(key)
    data = get_dataloaders(
        data_dir,
        args.D,
        args.side_length,
        args.initial_extent,
        args.n_bodies,
        args.dt,
        args.T_max,
        args.total_mass,
        args.n_train,
        args.n_val,
        args.n_test,
        args.initial_mass,
        args.initial_velocity,
        subkey,
        args.emulator_dt,
        args.past_steps,
        args.batch_size,
        image_dir,
        args.plot_gif,
    )

    key, *subkeys = random.split(key, num=10)
    model_list = [
        {
            **kwargs,
            "model_name": "EquivDensityDynamics",
            "model": DensityDynamicsModel(
                args.D,
                args.n_bodies,
                args.dt,
                args.T_max,
                args.emulator_dt,
                models.EquivCNN(args.D, 1, args.n_bodies + 1, 64, 2, conv_filters, key=subkeys[0]),
                TemporalPointCloudTransformer(
                    args.D,
                    args.D + 1,
                    args.D,
                    args.past_steps,
                    args.n_bodies,
                    64,
                    3,
                    key=subkeys[1],
                ),
            ),
            "lr": 5e-4,
        },
        # {
        #     **kwargs,
        #     "model_name": "ZeroBaseline",
        #     "model": ZeroBaseline(args.D, args.n_bodies, args.total_mass),
        #     "lr": 1,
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
        _, _, test_loss = train_and_eval(data, **model_kwargs)

# IDEAS:
# Are the particles going out of bounds?
# Can we add more restrictions on the transformer?
# Can we handle the relative position better in the transformer?
# look at some examples of ones performing well/badly and see whats happening
