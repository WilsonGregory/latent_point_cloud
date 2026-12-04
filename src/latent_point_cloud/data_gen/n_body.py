import os
import pathlib
from typing import Literal

import equinox as eqx
import ginjax.geometric as geom
import jax
import jax.numpy as jnp
import matplotlib.axes
import matplotlib.pyplot as plt
from jax import random
from jaxtyping import Array, Float, Int, PRNGKeyArray
from matplotlib.collections import LineCollection
from PIL import Image

G = 1  # the gravitational constant. These are not in actual units yet, so we can use 1.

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
    masses: Float[Array, " n_points"],
    positions: Float[Array, "timesteps n_points D"],
    velocities: Float[Array, "timesteps n_points D"] | None,
    accs: Float[Array, "timesteps n_points D"] | None,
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
        for one_pos, acc in zip(current_pos, accs[step]):  # loop over n_bodies
            ax.annotate("", xytext=one_pos, xy=one_pos + acc, arrowprops={"arrowstyle": "->"})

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
    masses: Float[Array, " n_bodies"],
    positions: Float[Array, "timestep n_bodies D"],
    velocities: Float[Array, "timestep n_bodies D"],
    gravity_accs: Float[Array, "timestep n_bodies D"],
    ts: Float[Array, " timestep"],
) -> None:
    D = positions.shape[-1]

    for step in range(len(positions)):
        plot_bodies(None, D, step, masses, positions, velocities, gravity_accs, f"t={ts[step]:.3f}")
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
    N: int,
    D: int,
    n_bodies: int,
    key: PRNGKeyArray,
    total_mass: float,
    initial_mass: Literal["identical", "linspace", "uniform"],
    initial_velocity: Literal["zero", "normal"],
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
        initial_mass: if true, all bodies have the same mass, otherwise they are uniform [0.5,1]
        initial_velocity: zero initial velocity, or normal to sample from a normal distribution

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

    if initial_mass == "identical":
        masses = jnp.ones(n_bodies)
    elif initial_mass == "linspace":
        masses = jnp.flip(jnp.linspace(0.5, 1, n_bodies))
    elif initial_mass == "uniform":
        masses = jnp.sort(random.uniform(subkey2, shape=(n_bodies,), minval=0.5), descending=True)
    else:
        raise ValueError(f"get_initial_bodies_cloud: invalid initial_mass={initial_mass}")

    masses = total_mass * (masses / jnp.sum(masses))

    if initial_velocity == "zero":
        velocities = jnp.zeros((n_bodies, D))
    elif initial_velocity == "normal":
        velocities = random.normal(subkey3, shape=(n_bodies, D))
        velocities -= jnp.mean(masses[:, None] * velocities, 0) / jnp.mean(masses)
    else:
        raise ValueError(f"get_initial_bodies_cloud: invalid initial_velocity={initial_velocity}")

    return indices, positions, masses, velocities


def get_input_image(
    N: int, indices: Int[Array, "n_bodies D"], masses: Float[Array, " n_bodies"]
) -> Float[Array, "1 spatial"]:
    """
    Place each body's mass at its pixel on an (N,)*D image, for any dimension D. Bodies are sampled
    without replacement, so no two share a pixel.
    """
    D = indices.shape[1]
    point_mass = jnp.zeros((N,) * D).at[tuple(indices.T)].set(masses)
    return point_mass[None]


def compute_gravity_acc(
    bodies_pos: Float[Array, "n_bodies D"],
    bodies_mass: Float[Array, " n_bodies"],
    softening: float,
) -> Float[Array, "n_bodies D"]:
    """
    Compute the acceleration due to gravity.
    Softening is an idea from https://github.com/pmocz/nbody-python/blob/master/nbody.py
    """
    n_bodies = len(bodies_pos)

    # along the diagonal of the first 2 elements will be the dist to itself, which should be 0
    r_vecs = bodies_pos[None] - bodies_pos[:, None]  # (n_bodies,n_bodies,D) antisymmetric
    r_cubed = jnp.sum(r_vecs**2, axis=-1, keepdims=True) + (softening**2)  # (n_bodies,n_bodies,1)
    r_cubed = r_cubed ** (1.5)  # square root to get the norm, then cube

    # (n_bodies,n_bodies,D)
    gravity_force = (G * bodies_mass[None, :, None] * r_vecs) / r_cubed
    diags = jnp.full(gravity_force.shape, jnp.eye(n_bodies)[..., None] != 0)
    gravity_force = jnp.where(diags, 0, gravity_force)  # set the diag vectors to 0
    return jnp.sum(gravity_force, axis=1)  # (n_bodies,D)


def integrate_over_time(
    masses: Float[Array, " n_bodies"],
    positions: Float[Array, "n_bodies D"],
    velocities: Float[Array, "n_bodies D"],
    dt: float,
    T_max: float,
    t: Float[Array, ""] | None = None,
) -> tuple[
    Float[Array, "timesteps n_bodies D"],
    Float[Array, "timesteps n_bodies D"],
    Float[Array, "timesteps n_bodies D"],
    Float[Array, " timesteps"],
]:
    """
    Run the n-body simulation with kick-drift-kick integration in dt increments, returning the
    trajectories of positions, velocities, accelerations, and the times, each with
    round(T_max / dt) + 1 timesteps (including the initial state).

    T_max is a concrete float that fixes the number of steps. If t is given, it may be a traced value
    (e.g. a model input under vmap/jit) with t <= T_max: the state only updates for the first
    round(t / dt) steps and is then frozen, so the trajectories and times after t repeat their
    values at t, and the last entry is the state at t. Uses lax.scan, so it is differentiable.
    """
    max_steps = round(T_max / dt)
    n_steps = max_steps if t is None else jnp.round(t / dt).astype(int)
    acc = compute_gravity_acc(positions, masses, 0.1)

    def step(carry, i):
        pos, vel, acc = carry
        # kick-drift-kick from https://github.com/pmocz/nbody-python/blob/master/nbody.py
        vel_half = vel + acc * dt / 2.0  # (1/2) kick
        new_pos = pos + vel_half * dt  # drift
        new_acc = compute_gravity_acc(new_pos, masses, 0.1)
        new_vel = vel_half + new_acc * dt / 2.0  # (1/2) kick
        active = i < n_steps  # once past t, keep the state frozen

        new_pos = jnp.where(active, new_pos, pos)
        new_vel = jnp.where(active, new_vel, vel)
        new_acc = jnp.where(active, new_acc, acc)

        # carry the state forward, and also output it for the history
        return (new_pos, new_vel, new_acc), (new_pos, new_vel, new_acc)

    init = (positions, velocities, acc)
    _, (pos_hist, vel_hist, acc_hist) = jax.lax.scan(step, init, jnp.arange(max_steps))

    # prepend the initial state, (max_steps + 1, n_bodies, D)
    pos_hist = jnp.concat([positions[None], pos_hist], axis=0)
    vel_hist = jnp.concat([velocities[None], vel_hist], axis=0)
    acc_hist = jnp.concat([acc[None], acc_hist], axis=0)

    ts = jnp.minimum(jnp.arange(max_steps + 1), n_steps) * dt

    return pos_hist, vel_hist, acc_hist, ts


def get_data(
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
) -> tuple[
    Float[Array, "n_samples n_bodies D"],
    Float[Array, "n_samples n_bodies"],
    Float[Array, "n_samples timesteps n_bodies D"],
    Float[Array, "n_samples timesteps n_bodies D"],
    Float[Array, "n_samples timesteps n_bodies D"],
    Float[Array, "n_samples timesteps"],
]:
    data_name = f"{D}D_L{n_samples}_N{N}_nbodies{n_bodies}_{initial_mass}-mass_{initial_velocity}-velocity_dt{dt}_T{T_max}"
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
        )(
            N,
            D,
            n_bodies,
            random.split(key, num=n_samples),
            total_mass,
            initial_mass,
            initial_velocity,
        )

        # (n_samples, timesteps, n_bodies, tensor)
        positions, velocities, gravity_accs, ts = eqx.filter_vmap(integrate_over_time)(
            masses, initial_positions, initial_velocities, dt, T_max
        )

        # save positions, velocities, masses, and output positions, construct images at runtime
        jnp.save(
            file_path,
            {
                "indices": indices,
                "masses": masses,
                "positions": positions,
                "velocities": velocities,
                "gravity_accs": gravity_accs,
                "ts": ts,
            },
            allow_pickle=True,
        )

    if image_dir is not None:
        plot_pos(
            image_dir,
            data_name,
            masses[0],
            positions[0],
            velocities[0],
            gravity_accs[0],
            ts[0],
        )

    return indices, masses, positions, velocities, gravity_accs, ts
