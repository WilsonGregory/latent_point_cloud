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
    D: int
    n_bodies: int
    activation_f: Callable

    conv_layers: list[eqx.nn.Conv]
    norm_layers: list[models.TransformerNorm]

    def __init__(
        self: Self,
        D: int,
        image_c: int,
        n_bodies: int,
        conv_width: int,
        n_hidden_conv: int,
        kernel_size: int | Sequence[int] = 3,
        activation_f: Callable = jax.nn.gelu,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.D = D
        self.n_bodies = n_bodies
        self.activation_f = activation_f

        key, subkey = random.split(key)
        assert n_hidden_conv >= 1
        layer_widths = [image_c] + [conv_width] * n_hidden_conv + [n_bodies]
        self.conv_layers = []
        self.norm_layers = []
        for i in range(len(layer_widths) - 2):
            in_c, out_c = layer_widths[i : i + 2]
            key, subkey = random.split(key)
            self.conv_layers.append(
                eqx.nn.Conv(D, in_c, out_c, kernel_size, padding="SAME", key=subkey)
            )
            self.norm_layers.append(models.TransformerNorm(out_c, axis=0))

        key, subkey = random.split(key)
        in_c, out_c = layer_widths[-2:]
        self.conv_layers.append(
            eqx.nn.Conv(D, in_c, out_c, kernel_size, padding="SAME", key=subkey)
        )

    def __call__(self: Self, x: Float[Array, "in_c spatial"]) -> Float[Array, "n_particles D"]:
        spatial_dims = x.shape[1:]
        assert spatial_dims == (spatial_dims[0],) * self.D, "spatial dims must be square"

        # pass it through the conv layers
        for conv, norm in zip(self.conv_layers[:-1], self.norm_layers):
            x = norm(self.activation_f(conv(x)))

        x = self.conv_layers[-1](x)
        assert x.shape == (self.n_bodies,) + spatial_dims
        x = x.reshape(self.n_bodies, -1)  # (n_particles,spatial) -> (n_particles,spatial_flat)

        # normalize it to a density, it adds to 1
        density = jax.nn.softmax(x, axis=1)  # (n_particles,spatial_flat)
        grid = n_body.get_indices(spatial_dims)[1].reshape(-1, self.D)  # (spatial_flat,D)
        return density @ grid  # (n_particles,D)


class EquivCNNDensity(eqx.Module):
    class EquivCNNNBlock(eqx.Module):
        conv: ginjax.layers.ConvContract
        nonlinearity: ginjax.layers.VectorNeuronNonlinear | eqx.nn.Identity
        norm: ginjax.layers.LayerWrapper | eqx.nn.Identity

        def __init__(
            self: Self,
            D: int,
            in_sig: geom.Signature,
            out_sig: geom.Signature,
            activation_f: Callable | None = jax.nn.gelu,
            use_norm: bool = True,
            *,
            key: PRNGKeyArray,
        ) -> None:

            subkey1, subkey2 = random.split(key)
            self.conv = ginjax.layers.ConvContract(in_sig, out_sig, conv_filters, key=subkey1)
            if activation_f is None:
                self.nonlinearity = eqx.nn.Identity()
            else:
                self.nonlinearity = ginjax.layers.VectorNeuronNonlinear(
                    out_sig, D, activation_f, key=subkey2
                )

            if use_norm:
                self.norm = ginjax.layers.LayerWrapper(
                    models.TransformerNorm(out_sig[0][1], axis=0), out_sig
                )
            else:
                self.norm = eqx.nn.Identity()

        def __call__(self: Self, x: geom.MultiImage) -> geom.MultiImage:
            return self.norm(self.nonlinearity(self.conv(x)))

    D: int
    n_bodies: int
    dt: float
    T_max: float

    layers: list[EquivCNNNBlock]
    density_decode: ginjax.layers.ConvContract
    mass_decode: ginjax.layers.ConvContract

    def __init__(
        self: Self,
        D: int,
        image_c: int,
        n_bodies: int,
        dt: float,
        T_max: float,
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
        self.T_max = T_max

        in_keys = geom.Signature(((((), 0), image_c),))
        mid_keys = geom.Signature(((((), 0), conv_width),))
        density_keys = geom.Signature(((((), 0), n_bodies),))
        mass_keys = geom.Signature(((((), 0), 1),))

        assert n_hidden_conv >= 1
        sig_sequence = [in_keys] + [mid_keys] * n_hidden_conv

        self.layers = []
        for i in range(len(sig_sequence) - 1):
            in_sig, out_sig = sig_sequence[i : i + 2]
            key, subkey = random.split(key)
            self.layers.append(self.EquivCNNNBlock(D, in_sig, out_sig, activation_f, key=subkey))

        key, subkey1, subkey2 = random.split(key, num=3)
        self.density_decode = ginjax.layers.ConvContract(
            sig_sequence[-1], density_keys, conv_filters, key=subkey1
        )
        self.mass_decode = ginjax.layers.ConvContract(
            sig_sequence[-1], mass_keys, conv_filters, key=subkey2
        )

    def __call__(self: Self, x: Float[Array, "in_c spatial"]) -> Float[Array, "n_bodies D"]:
        spatial_dims = x.shape[1:]
        x_multi_image = geom.MultiImage({((), 0): x}, self.D, is_torus=False)

        # pass it through the conv layers
        for layer in self.layers:
            x_multi_image = layer(x_multi_image)

        x_pos = self.density_decode(x_multi_image)[((), 0)]  # (n_bodies,spatial)
        assert x_pos.shape == (self.n_bodies,) + spatial_dims
        x_pos = x_pos.reshape(self.n_bodies, -1)  # (n_bodies,spatial) -> (n_bodies,spatial_flat)

        # normalize it to a density, it adds to 1
        density = jax.nn.softmax(x_pos, axis=1)  # (n_bodies,spatial_flat)
        grid = n_body.get_indices(spatial_dims)[1].reshape(-1, self.D)  # (spatial_flat,D)
        initial_positions = density @ grid  # (n_bodies,D)

        mass_field = self.mass_decode(x_multi_image)[((), 0)]  # (1,spatial)
        masses = density @ mass_field.ravel()  # could enforce positive, sum to 2 masses

        velocities = jnp.zeros((self.n_bodies, self.D))  # I don't think there's a smarter way

        positions, velocities, _, _ = n_body.integrate_over_time(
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
    --rendered -N 256 --n-bodies 3 --T-max 0.01 \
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
                "model": EquivCNNDensity(
                    args.D,
                    1,
                    args.n_bodies,
                    args.dt,
                    args.T_max,
                    64,
                    3,
                    conv_filters,
                    key=subkeys[2],
                ),
                "lr": 1e-3,  # tuned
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
                "model": EquivCNNDensity(
                    args.D,
                    1,
                    args.n_bodies,
                    args.dt,
                    args.T_max,
                    64,
                    1,
                    conv_filters,
                    key=subkeys[2],
                ),
                "lr": 2e-2,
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
