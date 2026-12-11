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


def plot_results(
    results: dict[str, np.ndarray],
    T_range: Sequence[float],
    n_trials: int,
    image_dir: pathlib.Path | None,
) -> None:
    _, ax = plt.subplots(figsize=(6, 4))
    for label, model_results in results.items():
        mean_results = model_results.mean(axis=1)
        std_results = model_results.std(axis=1)

        line = ax.plot(T_range, mean_results, marker="x", label=label)[0]
        ax.fill_between(
            T_range,
            mean_results - std_results,
            mean_results + std_results,
            alpha=0.3,
            color=line.get_color(),
        )
        ax.scatter(
            np.repeat(T_range, n_trials),
            model_results.reshape(-1),
            s=12,
            alpha=0.5,
            color=line.get_color(),
        )
    ax.set_xscale("log")
    ax.set_xlabel("T_max")
    ax.set_ylabel("Test MSE")
    ax.set_title(f"Test loss vs. T_max ({n_trials} trials, mean ± std)")
    ax.legend()
    plt.tight_layout()

    if image_dir is not None:
        plt.savefig(image_dir / f"test_loss_vs_T_max_{n_trials}trials.png")
    else:
        plt.show()
    plt.close()


class NBodyDataset(Dataset):
    D: int
    initial_position: tuple[Literal["uniform-grid"], int] | tuple[Literal["uniform-cloud"], float]
    n_samples: int
    n_bodies: int
    initial_mass: Literal["identical", "linspace", "uniform"]
    initial_velocity: Literal["zero", "normal"]
    dt: float
    T_max: float

    input_images: Float[Array, "n_samples channels spatial"]
    last_positions: Float[Array, "n_samples n_bodies D"]
    last_velocities: Float[Array, "n_samples n_bodies D"]
    last_times: Float[Array, " n_samples"]
    masses: Float[Array, "n_samples n_bodies"]

    def __init__(
        self: Self,
        root: pathlib.Path,
        data_type: Literal["train", "val", "test"],
        D: int,
        N: int,
        n_samples: int,
        n_bodies: int,
        total_mass: float,
        initial_mass: Literal["identical", "linspace", "uniform"],
        initial_velocity: Literal["zero", "normal"],
        dt: float,
        T_max: float,
        key: PRNGKeyArray,
        image_dir: pathlib.Path | None = None,
    ) -> None:
        self.D = D
        self.initial_position = ("uniform-grid", N)
        self.n_samples = n_samples
        self.n_bodies = n_bodies
        self.initial_mass = initial_mass
        self.initial_velocity = initial_velocity
        self.dt = dt
        self.T_max = T_max

        indices, masses, positions, velocities, _, ts = n_body.get_data(
            root / data_type,
            self.D,
            self.initial_position,
            self.n_samples,
            self.n_bodies,
            total_mass,
            self.initial_mass,
            self.initial_velocity,
            self.dt,
            self.T_max,
            key,
            image_dir,
        )
        assert indices is not None

        self.masses = masses
        self.input_images = eqx.filter_vmap(n_body.get_input_image)(N, indices, self.masses)

        self.last_positions = positions[:, -1]
        self.last_velocities = velocities[:, -1]
        self.last_times = ts[:, -1]

    def __len__(self: Self) -> int:
        return len(self.input_images)

    def __getitem__(self: Self, idx: int) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
        # output as numpy array to be handled automatically by pytorch's dataloader
        return (
            (np.array(self.input_images[idx]), np.array(self.last_times[idx])),
            np.array(self.last_positions[idx]),
        )

    def __str__(self: Self) -> str:
        return n_body.get_data_name(
            self.D,
            self.initial_position,
            self.n_samples,
            self.n_bodies,
            self.initial_mass,
            self.initial_velocity,
            self.dt,
            self.T_max,
        )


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
        total_mass,
        initial_mass,
        initial_velocity,
        dt,
        T_max,
        subkey1,
    )

    val_dataset = NBodyDataset(
        data_dir,
        "val",
        D,
        N,
        n_val,
        n_bodies,
        total_mass,
        initial_mass,
        initial_velocity,
        dt,
        T_max,
        subkey2,
    )

    test_dataset = NBodyDataset(
        data_dir,
        "test",
        D,
        N,
        n_test,
        n_bodies,
        total_mass,
        initial_mass,
        initial_velocity,
        dt,
        T_max,
        subkey3,
        image_dir if plot_gif else None,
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


class ZeroBaseline(eqx.Module):
    D: int
    n_particles: int

    def __init__(self: Self, D: int, n_particles: int) -> None:
        self.D = D
        self.n_particles = n_particles

    def __call__(
        self: Self, x: tuple[Float[Array, "in_c spatial"], Float[Array, ""]]
    ) -> Float[Array, "n_particles D"]:
        return jnp.zeros((self.n_particles, self.D))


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
    n_particles: int
    dt: float  # I don't want these to get tuned
    T_max: float
    total_mass: float

    layers: list[
        ginjax.layers.ConvContract | ginjax.layers.VectorNeuronNonlinear | TransformerLayerNorm
    ]
    density_decode: ginjax.layers.ConvContract
    mass_decode: ginjax.layers.ConvContract

    def __init__(
        self: Self,
        D: int,
        image_c: int,
        n_particles: int,
        dt: float,
        T_max: float,
        total_mass: float,
        conv_width: int,
        n_hidden_conv: int,
        conv_filters: geom.MultiImage,
        activation_f: Callable = jax.nn.gelu,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.D = D
        self.n_particles = n_particles
        self.dt = dt
        self.T_max = T_max
        self.total_mass = total_mass

        input_sig = geom.Signature(((((), 0), image_c),))
        mid_sig = geom.Signature(((((), 0), conv_width),))
        density_sig = geom.Signature(((((), 0), n_particles),))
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

    def predict_particles(
        self: Self, x: tuple[Float[Array, "in_c spatial"], Float[Array, ""]]
    ) -> tuple[
        Float[Array, " n_particles"],
        Float[Array, "T_max n_particles D"],
        Float[Array, "T_max n_particles D"],
        Float[Array, "T_max n_particles D"],
    ]:
        image, t = x
        spatial_dims = image.shape[1:]

        x_multi_image = geom.MultiImage({((), 0): image}, self.D, is_torus=False)

        # pass it through the conv layers
        for layer in self.layers:
            x_multi_image = layer(x_multi_image)

        x_pos = self.density_decode(x_multi_image)[((), 0)]  # (n_particles,spatial)
        x_pos = x_pos.reshape(len(x_pos), -1)  # (n_particles,spatial_flat)

        # normalize it to a density, it adds to 1
        density = jax.nn.softmax(x_pos, axis=1)  # (n_particles,spatial_flat)
        grid_positions = n_body.get_indices(spatial_dims)[1].reshape(-1, self.D)  # (spatial_flat,D)
        initial_positions = density @ grid_positions  # (n_particles,D)

        mass_field = self.mass_decode(x_multi_image)[((), 0)]  # (1,spatial)
        masses = density @ jax.nn.softplus(mass_field.reshape(-1))  # positive masses
        masses = masses * (self.total_mass / jnp.sum(masses))  # this feels slightly like cheating?

        velocities = jnp.zeros((self.n_particles, self.D))

        positions, velocities, accelerations, _ = n_body.integrate_over_time(
            masses, initial_positions, velocities, self.dt, self.T_max, t
        )

        return masses, positions, velocities, accelerations

    def __call__(
        self: Self, x: tuple[Float[Array, "in_c spatial"], Float[Array, ""]]
    ) -> Float[Array, "n_particles D"]:
        _, positions, _, _ = self.predict_particles(x)
        return positions[-1]  # the last position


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
        assert callable(trained_model)
        assert isinstance(trained_model, EquivCNNDensity)  # tmp
        D, n_bodies = trained_model.D, trained_model.n_particles
        # shape (gpus, batch_per_gpu, ...)
        pred_masses, pred_positions, pred_velocities, pred_accelerations = jax.vmap(
            jax.vmap(trained_model.predict_particles)
        )(test_x)

        mse = MSE()(pred_positions[0, 0, -1], test_y[0, 0])

        nrows, ncols = 1, 3
        _, axs = plt.subplots(
            nrows, ncols, figsize=(5 * ncols, 5 * nrows), subplot_kw={"box_aspect": 1}
        )
        n_body.plot_image(axs[0], test_x[0][0, 0, 0], "input image")
        n_body.plot_bodies(
            axs[1], D, 0, jnp.ones(n_bodies), test_y[0, 0, None], None, None, "truth"
        )
        n_body.plot_bodies(
            axs[2],
            D,
            0,
            pred_masses[0, 0],  # predicted masses are bad
            pred_positions[0, 0, -1:],
            None,
            None,
            f"{model_name} prediction (mse: {mse:.3e})",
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
                jnp.arange(len(pred_positions[0, 0])) * trained_model.dt,
            )

    return train_loss, val_loss, test_loss


def handleArgs() -> argparse.Namespace:
    """
    time uv run python3 scripts/n_body_dynamics.py \
    --data-dir data/n_body/ --n-train 128 --n-val 128 --n-test 128 -N 16 \
    --T-max 0.01 --n-bodies 3 --initial-mass uniform \
    --image-dir images/n_body/dynamics/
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
        "--T-max",
        help="total time for the simulation to run. Can also be a range of values",
        type=lambda s: tuple(float(x) for x in s.split(",")) if isinstance(s, str) else None,
        default="10.0",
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

    T_range = args.T_max

    # model label -> (len(T_range), n_trials) array of test losses
    results: dict[str, np.ndarray] = {}
    for i, T_max in enumerate(T_range):
        key, subkey = random.split(key)
        data = get_dataloaders(
            data_dir,
            args.D,
            args.side_length,
            args.n_bodies,
            args.dt,
            T_max,
            args.total_mass,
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
        for t in range(args.n_trials):  # num trials
            print(f"T_max={T_max}, trial {t}")
            key, *subkeys = random.split(key, num=10)
            model_list = [
                {
                    **kwargs,
                    "model_name": "EquivCNNDensity",
                    "model": EquivCNNDensity(
                        args.D,
                        1,
                        args.n_bodies,
                        args.dt,
                        T_max,
                        args.total_mass,
                        64,
                        1,
                        conv_filters,
                        key=subkeys[2],
                    ),
                    "lr": 1e-2,
                },
                {
                    **kwargs,
                    "model_name": "ZeroBaseline",
                    "model": ZeroBaseline(args.D, args.n_bodies),
                    "lr": 1,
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
                _, _, test_loss = train_and_eval(data, **model_kwargs, key=subkey)

                label = model_kwargs["model_name"]
                if args.lr_range is not None:
                    label = f"{label} (lr={model_kwargs['lr']:.0e})"

                if label not in results:
                    results[label] = np.full((len(T_range), args.n_trials), np.nan)
                results[label][i, t] = test_loss

    plot_results(results, T_range, args.n_trials, image_dir)
