import argparse
import math
import pathlib
import time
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


class NBodyDataset(Dataset):
    n_bodies: int
    input_images: Float[Array, "n_samples channels spatial"]
    positions: Float[Array, "n_samples n_bodies D"]
    velocities: Float[Array, "n_samples n_bodies D"]
    masses: Float[Array, "n_samples n_bodies"]

    def __init__(
        self: Self,
        root: pathlib.Path,
        data_type: Literal["train", "val", "test"],
        D: int,
        N: int,
        initial_position: tuple[Literal["uniform-grid"], int]
        | tuple[Literal["uniform-cloud"], float],
        n_samples: int,
        n_bodies: int,
        initial_mass: Literal["identical", "linspace", "uniform"],
        initial_velocity: Literal["zero", "normal"],
        dt: float,
        T: float,
        key: PRNGKeyArray,
        image_dir: pathlib.Path | None = None,
    ) -> None:
        self.n_bodies = n_bodies
        indices, masses, positions, velocities, _, _ = n_body.get_data(
            root / data_type,
            D,
            initial_position,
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

        self.masses = masses
        self.positions = positions[:, -1]  # last timestep
        self.velocities = velocities[:, -1]
        if initial_position[0] == "uniform-grid":
            assert indices is not None
            input_images = eqx.filter_vmap(n_body.get_input_image)(N, indices, self.masses)
        elif initial_position[0] == "uniform-cloud":
            input_images = eqx.filter_vmap(n_body.render_bodies)(masses, self.positions, N)
        else:
            raise ValueError(
                f"Initial position must be uniform-grid or uniform-cloud, got {initial_position[0]}"
            )

        self.input_images = input_images[:, None]

    def __len__(self: Self) -> int:
        return len(self.input_images)

    def __getitem__(self: Self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        # output as numpy array to be handled automatically by pytorch's dataloader
        return np.array(self.input_images[idx]), np.array(self.positions[idx])


def get_dataloaders(
    data_dir: pathlib.Path,
    D: int,
    N: int,
    initial_position: tuple[Literal["uniform-grid"], int] | tuple[Literal["uniform-cloud"], float],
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
        initial_position,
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
        data_dir,
        "val",
        D,
        N,
        initial_position,
        n_val,
        n_bodies,
        initial_mass,
        initial_velocity,
        dt,
        T,
        subkey2,
    )

    test_dataset = NBodyDataset(
        data_dir,
        "test",
        D,
        N,
        initial_position,
        n_test,
        n_bodies,
        initial_mass,
        initial_velocity,
        dt,
        T,
        subkey3,
    )
    # TODO: no normalization?

    train_dl = DataLoader(train_dataset, batch_size, shuffle=True)
    val_dl = DataLoader(val_dataset, batch_size, shuffle=False)
    test_dl = DataLoader(test_dataset, batch_size, shuffle=False)

    return train_dl, val_dl, test_dl


# Models


class CNNDensity(eqx.Module):
    """
    A model which takes images as input and outputs the positions of the n bodies at some future
    time. A CNN encoder computes n_bodies + 1 fields. The first n_bodies are normalized to spatial
    densities and used with the grid positions to plot the positions. Then densities are then used
    to generate a mass field which is the input to the n_body.integrate_over_time function to run
    the n-body dynamics for some specified amount of time. This time should typically be short, or
    the model will have a hard time learning it.
    """

    D: int
    n_bodies: int
    dt: float
    T_max: float

    cnn_encoder: models.CNN | models.EquivCNN

    def __init__(
        self: Self,
        D: int,
        n_bodies: int,
        dt: float,
        T_max: float,
        cnn_encoder: models.CNN | models.EquivCNN,
    ) -> None:
        self.D = D
        self.n_bodies = n_bodies
        self.dt = dt
        self.T_max = T_max
        self.cnn_encoder = cnn_encoder

    def __call__(self: Self, x: Float[Array, "in_c spatial"]) -> Float[Array, "n_bodies D"]:
        spatial_dims = x.shape[1:]

        x = self.cnn_encoder(x)
        assert x.shape == (self.n_bodies + 1,) + spatial_dims
        x = x.reshape(self.n_bodies + 1, -1)  # (n_bodies + 1, spatial_flat)
        x_pos, x_mass = x[: self.n_bodies], x[-1]

        # normalize it to a density, it adds to 1
        density = jax.nn.softmax(x_pos, axis=1)  # (n_bodies,spatial_flat)
        grid = n_body.get_indices(spatial_dims)[1].reshape(-1, self.D)  # (spatial_flat,D)
        initial_positions = density @ grid  # (n_bodies,D)

        masses = density @ x_mass.ravel()  # could enforce positive, sum to 2 masses

        velocities = jnp.zeros((self.n_bodies, self.D))  # I don't think there's a smarter way

        positions, _, _, _ = n_body.integrate_over_time(
            masses, initial_positions, velocities, self.dt, self.T_max
        )

        return positions[-1]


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

    mapper = training.Mapper(training.MSE())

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

    if image_dir is not None:
        test_x, test_y = next(iter(test_dl))
        test_x, test_y = jnp.array(test_x.numpy()), jnp.array(test_y.numpy())
        _, n_points, D = test_y.shape
        assert callable(trained_model)
        pred_y = trained_model(test_x[0])

        mse = training.MSE()(pred_y, test_y[0])

        nrows, ncols = 1, 3
        _, axs = plt.subplots(
            nrows, ncols, figsize=(5 * ncols, 5 * nrows), subplot_kw={"box_aspect": 1}
        )
        n_body.plot_image(axs[0], test_x[0, 0], "input image")
        n_body.plot_bodies(axs[1], D, 0, jnp.ones(n_points), test_y[None, 0], None, None, "truth")
        n_body.plot_bodies(
            axs[2],
            D,
            0,
            jnp.ones(n_points),
            pred_y[None],
            None,
            None,
            f"{model_name} prediction (mse: {mse:.3e})",
        )

        assert isinstance(test_dl.dataset, NBodyDataset)
        plt.savefig(image_dir / f"{model_name}_nbodies{test_dl.dataset.n_bodies}_sample_out.png")
        plt.close()

    return train_loss, val_loss, test_loss


def handleArgs() -> argparse.Namespace:
    """
    A typical small image, single pixel run:
    time uv run python3 scripts/n_body_position.py \
    --data-dir data/n_body/ --n-train 128 --n-val 128 --n-test 128 \
    -N 16 --n-bodies 3 --T-max 0.01 \
    --image-dir images/n_body/position/

    A typical large rendered image run:
    time uv run python3 scripts/n_body_position.py \
    --data-dir data/n_body/ --n-train 128 --n-val 128 --n-test 128 \
    --rendered -N 64 --n-bodies 3 --T-max 0.01 \
    --image-dir images/n_body/position/rendered/
    """
    parser = utils.get_common_parser()

    # Data generation
    parser.add_argument("-D", help="the dimension of the space", type=int, default=2)
    parser.add_argument("-N", "--side-length", help="image side lengths", type=int)
    parser.add_argument(
        "--rendered",
        help="use the n_body.render_images function to generate the images, should be larger",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--n-bodies", help="number of bodies to orbit each other", type=int, default=10
    )
    parser.add_argument("--dt", help="time increment for the simulation", type=float, default=0.01)
    parser.add_argument(
        "--T-max", help="total time for the simulation to run", type=float, default=10.0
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
        ("uniform-cloud", 1.0) if args.rendered else ("uniform-grid", args.side_length),
        args.n_bodies,
        args.dt,
        args.T_max,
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

    key, *subkeys = random.split(key, num=10)
    if args.rendered:
        conv_filters = geom.get_invariant_filters(
            [3], [0], [0], args.D, operators, scale=geom.FilterScaling.ONE
        )
        model_list = [
            {
                **kwargs,
                "model_name": "EquivCNNDensity",
                "model": CNNDensity(
                    args.D,
                    args.n_bodies,
                    args.dt,
                    args.T_max,
                    models.EquivCNN(
                        args.D, 1, args.n_bodies + 1, 64, 2, conv_filters, key=subkeys[0]
                    ),
                ),
                "lr": 1e-3,  # tuned
            },
            {
                **kwargs,
                "model_name": "CNNDensity",
                "model": CNNDensity(
                    args.D,
                    args.n_bodies,
                    args.dt,
                    args.T_max,
                    models.CNN(args.D, 1, args.n_bodies + 1, 64, 2, key=subkeys[1]),
                ),
                "lr": 1e-3,  # untuned
            },
        ]
    else:
        conv_filters = geom.get_invariant_filters(
            [1], [0], [0], args.D, operators, scale=geom.FilterScaling.ONE
        )
        model_list = [
            {
                **kwargs,
                "model_name": "EquivCNNDensity",
                "model": CNNDensity(
                    args.D,
                    args.n_bodies,
                    args.dt,
                    args.T_max,
                    models.EquivCNN(
                        args.D, 1, args.n_bodies + 1, 64, 1, conv_filters, key=subkeys[0]
                    ),
                ),
                "lr": 2e-2,  # tuned
            },
            {
                **kwargs,
                "model_name": "EquivCNNDensity",
                "model": CNNDensity(
                    args.D,
                    args.n_bodies,
                    args.dt,
                    args.T_max,
                    models.CNN(args.D, 1, args.n_bodies + 1, 64, 1, kernel_size=1, key=subkeys[1]),
                ),
                "lr": 2e-2,  # tuned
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
        train_and_eval(data, **model_kwargs)
