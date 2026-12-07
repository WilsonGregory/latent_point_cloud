import argparse
import math
import pathlib
import time
from collections.abc import Callable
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
    N: int
    integrator_steps: int
    steps_per_integrator_step: int
    samples_per_traj: int
    past_steps: int
    future_steps: int

    masses: Float[Array, "n_samples n_bodies"]
    positions: Float[Array, "n_samples n_bodies D"]
    velocities: Float[Array, "n_samples n_bodies D"]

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
        assert emulator_dt >= integrator_dt

        self.N = N
        self.n_simulation_traj = n_simulation_traj
        self.past_steps = past_steps
        self.future_steps = future_steps

        _, masses, positions, velocities, _, _ = n_body.get_data(
            root,
            D,
            ("uniform-cloud", initial_extent),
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
        self.steps_per_integrator_step = int(integrator_dt // emulator_dt)

        # number of data points we can make from each simulation trajectory
        self.samples_per_traj = (
            self.integrator_steps - (past_steps + future_steps - 1) * self.steps_per_integrator_step
        )

    def __len__(self: Self) -> int:
        return self.n_simulation_traj * self.samples_per_traj

    def __getitem__(self: Self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        # output as numpy array to be handled automatically by pytorch's dataloader
        traj_idx = idx // self.n_simulation_traj
        int_step_start = idx % self.n_simulation_traj

        imgs = []
        for i in range(self.past_steps + self.future_steps):
            step_idx = int_step_start + self.steps_per_integrator_step * i
            imgs.append(
                n_body.render_bodies(
                    self.masses[traj_idx], self.positions[traj_idx, step_idx], self.N
                )
            )

        img_arr = np.stack(imgs)
        return img_arr[: self.past_steps], img_arr[self.past_steps :]


def get_dataloaders(
    data_dir: pathlib.Path,
    D: int,
    N: int,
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
        0.5,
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
        0.5,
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
        0.5,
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


class MSE(training.Loss):
    def __call__(
        self: Self, x: Float[Array, "batch channels ..."], y: Float[Array, "batch channels ..."]
    ) -> Float[Array, ""]:
        # mean over batch, squared error over other stuff
        return jnp.mean(jnp.sum((x - y) ** 2, axis=tuple(range(1, x.ndim))))


# Models


class EquivCNNDensity(eqx.Module):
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

    D: int
    past_steps: int
    future_steps: int
    n_bodies: int
    dt: float
    emulator_dt: float
    total_mass: float

    layers: list[
        ginjax.layers.ConvContract | ginjax.layers.VectorNeuronNonlinear | TransformerLayerNorm
    ]
    density_decode: ginjax.layers.ConvContract
    mass_decode: ginjax.layers.ConvContract

    def __init__(
        self: Self,
        D: int,
        past_steps: int,
        future_steps: int,
        n_bodies: int,
        dt: float,
        emulator_dt: float,
        total_mass: float,
        conv_width: int,
        n_hidden_conv: int,
        conv_filters: geom.MultiImage,
        activation_f: Callable = jax.nn.gelu,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.D = D
        self.n_bodies = n_bodies
        self.dt = dt
        self.emulator_dt = emulator_dt
        self.total_mass = total_mass
        self.past_steps = past_steps
        assert future_steps == 1
        self.future_steps = future_steps

        input_sig = geom.Signature(((((), 0), 1),))
        mid_sig = geom.Signature(((((), 0), conv_width),))
        density_sig = geom.Signature(((((), 0), n_bodies),))
        mass_sig = geom.Signature(((((), 0), 1),))

        assert n_hidden_conv >= 1
        sig_sequence = [input_sig] + [mid_sig] * n_hidden_conv

        self.layers = []
        for i in range(len(sig_sequence) - 1):
            in_sig, out_sig = sig_sequence[i : i + 2]

            key, subkey1, subkey2 = random.split(key, num=3)
            self.layers.append(
                ginjax.layers.ConvContract(in_sig, out_sig, conv_filters, key=subkey1)
            )
            self.layers.append(
                ginjax.layers.VectorNeuronNonlinear(out_sig, D, activation_f, key=subkey2)
            )
            self.layers.append(self.TransformerLayerNorm(conv_width))

        key, subkey1, subkey2 = random.split(key, num=3)
        self.density_decode = ginjax.layers.ConvContract(
            sig_sequence[-1], density_sig, conv_filters, key=subkey1
        )
        self.mass_decode = ginjax.layers.ConvContract(
            sig_sequence[-1], mass_sig, conv_filters, key=subkey2
        )

    def forward_image(
        self: Self, x: Float[Array, " spatial"]
    ) -> tuple[Float[Array, " n_bodies"], Float[Array, "n_bodies D"]]:
        """
        For a single image, compute the masses and positions of the particles
        """
        spatial_dims = x.shape

        x_multi_image = geom.MultiImage({((), 0): x[None]}, self.D, is_torus=False)

        # pass it through the conv layers
        for layer in self.layers:
            x_multi_image = layer(x_multi_image)

        x_pos = self.density_decode(x_multi_image)[((), 0)]  # (n_bodies,spatial)
        x_pos = x_pos.reshape(len(x_pos), -1)  # (n_bodies,spatial_flat)

        # normalize it to a density, it adds to 1
        density = jax.nn.softmax(x_pos, axis=1)  # (n_bodies,spatial_flat)
        grid_positions = n_body.get_indices(spatial_dims)[1].reshape(-1, self.D)  # (spatial_flat,D)
        initial_positions = density @ grid_positions  # (n_bodies,D)

        mass_field = self.mass_decode(x_multi_image)[((), 0)]  # (1,spatial)
        masses = density @ jax.nn.softplus(mass_field.reshape(-1))  # positive masses
        masses = masses * (self.total_mass / jnp.sum(masses))  # this feels slightly like cheating?

        return masses, initial_positions

    def predict_particles(
        self: Self, x: Float[Array, "past_steps spatial"]
    ) -> tuple[
        Float[Array, " n_bodies"],
        Float[Array, "T_max*future_steps n_bodies D"],
        Float[Array, "T_max*future_steps n_bodies D"],
        Float[Array, "T_max*future_steps n_bodies D"],
    ]:
        # (past_steps,n_bodies), (past_steps,n_bodies,D)
        masses, initial_positions = jax.vmap(self.forward_image)(x)
        masses = jnp.mean(masses, axis=0)  # assume that masses do not vary over time

        # TODO: adjust this function for past_steps > 2
        positions_1, velocities_1, accelerations, _ = n_body.integrate_over_time(
            masses,
            initial_positions[0],
            jnp.zeros((self.n_bodies, self.D)),
            self.dt,
            self.emulator_dt,
        )

        velocities_0 = (positions_1[-1] - initial_positions[1]) / self.emulator_dt
        # should be the case now that if I input velocities_0 in the above integrate_over_time, it
        # will return initial_positions[1]. This relationship is linear. Hmm, is it though?
        # Over any single step it is linear, but for multiple integrator steps it is not.

        velocities = velocities_0 + velocities_1[-1]

        # TODO: either use integrate_over_time, or learn this part
        positions, velocities, accelerations, _ = n_body.integrate_over_time(
            masses, initial_positions[-1], velocities, self.dt, self.emulator_dt * self.future_steps
        )

        return masses, positions, velocities, accelerations

    def __call__(
        self: Self, x: Float[Array, "past_steps spatial"]
    ) -> Float[Array, "future_steps spatial"]:
        N = x.shape[1]
        masses, positions, _, _ = self.predict_particles(x)  # (n_bodies,), (T_max, n_bodies, D)
        assert self.future_steps == 1  # for now
        last_positions = positions[-1]  # (n_bodies, D)
        return n_body.render_bodies(masses, last_positions, N)[None]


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
    plot_gif: bool = False,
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
        test_x, test_y = training.tensor_to_jax(test_x), training.tensor_to_jax(test_y)
        assert isinstance(trained_model, EquivCNNDensity)  # tmp

        # (gpus,batch_per_gpu,future_steps,spatial)
        pred_y = jax.vmap(jax.vmap(trained_model))(test_x)

        vmax = float(jnp.max(jnp.concat([test_x[0, 0], test_y[0, 0], pred_y[0, 0]], axis=0)))

        nrows, ncols = 1, trained_model.past_steps + 2 * trained_model.future_steps
        _, axs = plt.subplots(
            nrows, ncols, figsize=(5 * ncols, 5 * nrows), subplot_kw={"box_aspect": 1}
        )
        for i in range(trained_model.past_steps):
            n_body.plot_image(
                axs[i], test_x[0, 0, i], f"input image {i}", vmin=0.0, vmax=vmax, cmap="Blues"
            )

        ax_idx = trained_model.past_steps
        for i in range(trained_model.future_steps):
            n_body.plot_image(
                axs[ax_idx + i], test_y[0, 0, i], f"truth {i}", vmin=0.0, vmax=vmax, cmap="Blues"
            )

        ax_idx = trained_model.past_steps + trained_model.future_steps
        for i in range(trained_model.future_steps):
            n_body.plot_image(
                axs[ax_idx + i],
                pred_y[0, 0, i],
                f"{model_name} prediction {i}",
                vmin=0.0,
                vmax=vmax,
                cmap="Blues",
            )

        plt.savefig(image_dir / f"{model_name}_sample_out.png")
        plt.close()

        # if plot_gif:
        #     n_body.plot_pos(
        #         image_dir,
        #         model_name,
        #         pred_masses[0, 0],
        #         pred_positions[0, 0],
        #         pred_velocities[0, 0],
        #         pred_accelerations[0, 0],
        #         jnp.arange(len(pred_positions[0, 0])) * trained_model.dt,
        #     )

    return train_loss, val_loss, test_loss


def handleArgs() -> argparse.Namespace:
    """
    time uv run python3 scripts/n_body_dynamics_images.py \
    --data-dir data/n_body/ --n-train 128 --n-val 128 --n-test 128 \
    --T-max 0.02 --initial-mass uniform --n-bodies 3 \
    --emulator-dt 0.01 -e 6 \
    --image-dir images/n_body/dynamics_images/ --plot-gif \
    --model-dir data/n_body/runs/dynamics_images/
    """
    parser = utils.get_common_parser()

    # Data generation
    parser.add_argument("-D", help="the dimension of the space", type=int, default=2)
    parser.add_argument("-N", "--side-length", help="image side lengths", type=int, default=256)
    parser.add_argument(
        "--n-bodies", help="number of bodies to orbit each other", type=int, default=10
    )
    parser.add_argument("--dt", help="time increment for the simulation", type=float, default=0.01)
    parser.add_argument(
        "--T-max", help="total time for the simulation to run", type=float, default=10.0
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

    kwargs = {
        "batch_size": args.batch_size,
        "epochs": args.epochs,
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

    key, *subkeys = random.split(key, num=10)
    model_list = [
        {
            **kwargs,
            "model_name": "EquivCNNDensity",
            "model": EquivCNNDensity(
                args.D,
                args.past_steps,
                1,  # future_steps
                args.n_bodies,
                args.dt,
                args.emulator_dt,
                args.total_mass,
                64,
                1,
                conv_filters,
                key=subkeys[0],
            ),
            "lr": 1e-2,
        },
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
