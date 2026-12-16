import pathlib
from typing import Literal

import equinox as eqx
import ginjax.geometric as geom
import jax
import jax.numpy as jnp
import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
from jax import random
from jaxtyping import Array, Float, Int, PRNGKeyArray
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from PIL import Image

G = 1  # the gravitational constant. These are not in actual units yet, so we can use 1.

# PLOTTING
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def plot_image(
    ax: matplotlib.axes.Axes | None,
    img_data: Float[Array, " spatial"],
    title: str,
    **kwargs,
) -> None:
    geom.GeometricImage(img_data, 0, img_data.ndim).plot(ax, title, colorbar=True, **kwargs)


def plot_bodies(
    ax: matplotlib.axes.Axes | None,
    D: int,
    step: int,
    masses: Float[Array, " n_points"],
    positions: Float[Array, "timesteps n_points D"],
    velocities: Float[Array, "timesteps n_points D"] | None,
    accs: Float[Array, "timesteps n_points D"] | None,
    title: str,
    extent: float = 1.0,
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
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-extent, extent)


def render_bodies(
    masses: Float[Array, " n_points"],
    positions: Float[Array, "n_points D"],
    N: int = 256,
    radius_px: float = 3.0,
    extent: float = 1.0,
    style: Literal["clip", "gaussian"] = "clip",
) -> Float[Array, " spatial"]:
    """
    Render the bodies at a single timestep as an image of shape (N, N), without matplotlib. The
    pixel centers are the grid from get_indices((N, N), extent), so the first and last pixel
    centers sit exactly on -extent and extent and the spacing is 2 * extent / (N - 1). Only the
    first two coordinates of each position are used. How each body is drawn depends on `style`:

    - "clip": a disk of radius `radius_px` pixels whose value is the body's mass everywhere inside
      it. The edge is antialiased over one pixel: a pixel's value ramps linearly from the full mass
      to 0 as its center goes from half a pixel inside the circle to half a pixel outside. The
      gradient with respect to positions comes only from the antialiased edge pixels.
    - "gaussian": a Gaussian bump whose peak value is the body's mass, with standard deviation
      radius_px pixels, cut off at `radius_px`. The gaussian's value at `radius_px` is subtracted
      and the result rescaled so the peak is still the mass, so the value falls continuously to 0
      at `radius_px` and is 0 outside it. The gradient with respect to positions comes from every
      pixel inside the cutoff, and is 0 outside it.

    Overlapping bodies add linearly, so where bodies overlap the value is the sum of their
    contributions. The axes follow the ginjax / get_indices "ij" convention: axis 0 is x and axis 1
    is y, both increasing with the index, so img[i, j] is the pixel at (x_i, y_j). This is not the
    (row, column) convention of imshow; plot with plot_image (GeometricImage.plot), which handles
    the ordering. Pure JAX, so it can be jitted, vmapped, and differentiated with respect to masses
    and positions. `style` must be a static Python string, not a traced value.
    """
    n_bodies, D = positions.shape
    _, grid = get_indices((N,) * D, extent)  # (spatial, D)
    pixel_size = 2 * extent / (N - 1)  # spacing of the linspace grid in coordinates

    # offsets from each body to each pixel center, in pixel units
    positions = positions.reshape((n_bodies,) + (1,) * D + (D,))
    offsets = (grid[None] - positions) / pixel_size  # (n_points, spatial, D)
    dist_sq = jnp.sum(offsets**2, axis=-1)  # (n_points, spatial)

    if style == "clip":
        # clamp before the sqrt so its gradient stays finite when a body sits exactly on a pixel
        # center
        dist = jnp.sqrt(jnp.maximum(dist_sq, 1e-12))  # (n_points, spatial)
        # 1 inside the disk, 0 outside, with a linear ramp one pixel wide across the edge
        bodies = jnp.clip(radius_px - dist + 0.5, 0.0, 1.0)
    elif style == "gaussian":
        sigma = radius_px  # in pixels
        bodies = jnp.exp(-dist_sq / (2 * sigma**2))  # 1 at the center
        # Subtract the value at radius_px so the gaussian goes continuously to 0 there, clip to 0
        # outside it, then rescale so the peak is still 1.
        edge = jnp.exp(-(radius_px**2) / (2 * sigma**2))
        bodies = jnp.maximum(bodies - edge, 0.0) / (1 - edge)
    else:
        raise ValueError(f"render_bodies: style must be clip or gaussian, got {style}")

    return jnp.einsum("n,n...->...", masses, bodies)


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

    # One in-memory figure reused for every frame. It is not registered with pyplot, so there is
    # nothing to close and no global figure state is touched.
    fig = Figure()  # default figsize/dpi, same as the plt.subplot figure used before
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)

    images = []
    for step in range(len(positions)):
        ax.clear()  # plot_bodies sets the title and limits again on each call
        plot_bodies(ax, D, step, masses, positions, velocities, gravity_accs, f"t={ts[step]:.3f}")
        canvas.draw()
        # copy the RGBA buffer, because the canvas reuses it on the next draw
        images.append(Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB"))

    # Save as an animated GIF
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
    spatial_dims: tuple[int, ...], extent: float = 1.0
) -> tuple[Int[Array, "spatial D"], Float[Array, "spatial D"]]:
    D = len(spatial_dims)
    if spatial_dims != (spatial_dims[0],) * D:
        raise NotImplementedError(f"get_indices: spatial_dims must be square, got {spatial_dims}")

    spatial_range = [jnp.arange(N) for N in spatial_dims]
    indices = jnp.stack(jnp.meshgrid(*spatial_range, indexing="ij"), axis=-1)

    spatial_linspace = [jnp.linspace(-extent, extent, num=N) for N in spatial_dims]
    positions = jnp.stack(jnp.meshgrid(*spatial_linspace, indexing="ij"), axis=-1)
    # indices and positions need to use the same indexing so that rotations work properly.
    # But then when they are plotted (especially if using imshow), you need to make sure to swap
    # everything properly.
    return indices, positions


def gen_masses(
    n_bodies: int,
    total_mass: float | None,
    initial_mass: Literal["identical", "linspace", "uniform"],
    key: PRNGKeyArray,
) -> Float[Array, " n_bodies"]:
    """
    Generate the masses of each body. If total mass is provided, they are normalized to the total
    mass. The masses are then sorted in descending order.

    args:
        n_bodies: the number of bodies in the simulation
        total_mass: the total mass of the bodies
        initial_mass: How to generate the masses. If 'identical', all the masses are the same. If
            'linspace', they are generated by linspace(0.5,1,n_bodies). If 'uniform', they are
            sampled form a uniform distribution [0.5,1].

    returns: A jax array of the masses.
    """
    if initial_mass == "identical":
        masses = jnp.ones(n_bodies)
    elif initial_mass == "linspace":
        masses = jnp.flip(jnp.linspace(0.5, 1, n_bodies))
    elif initial_mass == "uniform":
        masses = jnp.sort(random.uniform(key, shape=(n_bodies,), minval=0.5), descending=True)
    else:
        raise ValueError(f"gen_masses: invalid initial_mass={initial_mass}")

    if total_mass is not None:
        masses = total_mass * (masses / jnp.sum(masses))

    return masses


def gen_velocities(
    D: int,
    n_bodies: int,
    initial_velocity: Literal["zero", "normal"],
    masses: Float[Array, " n_bodies"],
    key: PRNGKeyArray,
) -> Float[Array, "n_bodies D"]:
    """
    Generate the initial velocities of each body.
    """
    if initial_velocity == "zero":
        velocities = jnp.zeros((n_bodies, D))
    elif initial_velocity == "normal":
        velocities = random.normal(key, shape=(n_bodies, D))
        velocities -= jnp.mean(masses[:, None] * velocities, 0) / jnp.mean(masses)
    else:
        raise ValueError(f"gen_velocities: invalid initial_velocity={initial_velocity}")

    return velocities


def gen_initial_bodies(
    initial_position: tuple[Literal["uniform-grid"], int] | tuple[Literal["uniform-cloud"], float],
    D: int,
    n_bodies: int,
    key: PRNGKeyArray,
    total_mass: float,
    initial_mass: Literal["identical", "linspace", "uniform"],
    initial_velocity: Literal["zero", "normal"],
) -> tuple[
    Int[Array, "n_bodies D"] | None,
    Float[Array, " n_bodies"],
    Float[Array, "n_bodies D"],
    Float[Array, "n_bodies D"],
]:
    """
    Generate the masses, positions, and initial velocities for n_bodies. The masses are sorted from
    highest mass to lowest mass.

    args:
        initial_position: how to choose the initial positions, a tuple consisting of the key and any
            parameters. For uniform-grid, the indices are sampled uniformly without replacement from
            a grid with sidelength N. For uniform-cloud, the positions are sampled uniformly from a
            square box given by the extent value.
        D: the dimension of the space
        n_bodies: the number of bodies in the simulation
        key: key for randomnesss
        total_mass: the total mass of the bodies
        initial_mass: How to generate the masses. If 'identical', all the masses are the same. If
            'linspace', they are generated by linspace(0.5,1,n_bodies). If 'uniform', they are
            sampled form a uniform distribution [0.5,1].
        initial_velocity: zero initial velocity, or normal to sample from a normal distribution

    returns:
        An array of the indices if uniform-grid, or None if uniform-cloud, the masses, positions and
        velocities of the n_bodies.
    """
    subkey1, subkey2, subkey3 = random.split(key, num=3)
    if initial_position[0] == "uniform-grid":
        N = initial_position[1]
        if (N % 2) != 0:
            raise ValueError(f"gen_initial_bodies: Side length must be even, got {N}")

        indices, positions = get_indices((N,) * D)

        # Sample uniformly the cells: (spatial,D)
        choices = random.choice(subkey1, N**D, shape=(n_bodies, 1), replace=False, axis=0)
        indices = jnp.take_along_axis(indices.reshape(-1, D), choices, axis=0)
        positions = jnp.take_along_axis(positions.reshape(-1, D), choices, axis=0)

    elif initial_position[0] == "uniform-cloud":
        extent = initial_position[1]
        if extent > 1.0:
            raise ValueError(f"gen_initial_bodies: Extent must be at most 1.0, got {extent}.")

        indices = None
        positions = random.uniform(subkey1, shape=(n_bodies, D), minval=-extent, maxval=extent)
    else:
        raise ValueError(
            "gen_initial_bodies: Initial position must be uniform-grid or uniform-cloud."
        )

    masses = gen_masses(n_bodies, total_mass, initial_mass, subkey2)
    velocities = gen_velocities(D, n_bodies, initial_velocity, masses, subkey3)

    return indices, masses, positions, velocities


def get_input_image(
    N: int, indices: Int[Array, "n_bodies D"], masses: Float[Array, " n_bodies"]
) -> Float[Array, " spatial"]:
    """
    Place each body's mass at its pixel on an (N,)*D image, for any dimension D. Bodies are sampled
    without replacement, so no two share a pixel.
    """
    D = indices.shape[1]
    point_mass = jnp.zeros((N,) * D).at[tuple(indices.T)].set(masses)
    return point_mass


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


def get_data_name(
    D: int,
    initial_position: tuple[Literal["uniform-grid"], int] | tuple[Literal["uniform-cloud"], float],
    n_samples: int,
    n_bodies: int,
    initial_mass: Literal["identical", "linspace", "uniform"],
    initial_velocity: Literal["zero", "normal"],
    dt: float,
    T_max: float,
) -> str:
    return (
        f"{D}D_L{n_samples}_{'-'.join(map(str, initial_position))}_nbodies{n_bodies}_"
        f"{initial_mass}-mass_{initial_velocity}-velocity_dt{dt}_T{T_max}"
    )


def get_data(
    root: pathlib.Path,
    D: int,
    initial_position: tuple[Literal["uniform-grid"], int] | tuple[Literal["uniform-cloud"], float],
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
    Float[Array, "n_samples n_bodies D"] | None,
    Float[Array, "n_samples n_bodies"],
    Float[Array, "n_samples timesteps n_bodies D"],
    Float[Array, "n_samples timesteps n_bodies D"],
    Float[Array, "n_samples timesteps n_bodies D"],
    Float[Array, "n_samples timesteps"],
]:
    """
    Generate the masses, positions, and initial velocities for n_bodies. The masses are sorted from
    highest mass to lowest mass.

    args:
        root: directory to save the data, it will be created if it doesn't exist
        initial_position: how to choose the initial positions, a tuple consisting of the key and any
            parameters. For uniform-grid, the indices are sampled uniformly without replacement from
            a grid with sidelength N. For uniform-cloud, the positions are sampled uniformly from a
            square box given by the extent value.
        D: the dimension of the space
        n_bodies: the number of bodies in the simulation
        total_mass: the total mass of the n_bodies
        initial_mass: How to generate the masses. If 'identical', all the masses are the same. If
            'linspace', they are generated by linspace(0.5,1,n_bodies). If 'uniform', they are
            sampled form a uniform distribution [0.5,1].
        initial_velocity: zero initial velocity, or normal to sample from a normal distribution
        dt: Time increment for the numerical integrator
        T_max: total time of the simulation
        key: key for randomnesss
        image_dir: directory to save a gif of the first sample.

    returns:
        An array of the indices if uniform-grid, or None if uniform-cloud, the masses, positions,
        velocities, accelerations, and timesteps of the n_bodies.
    """
    data_name = get_data_name(
        D, initial_position, n_samples, n_bodies, initial_mass, initial_velocity, dt, T_max
    )
    file_path = root / f"{data_name}.npy"
    root.mkdir(exist_ok=True)  # construct train/val/test dir if its missing

    if file_path.is_file():
        data_dict = jnp.load(file_path, allow_pickle=True).item()
        masses = data_dict["masses"]
        indices = data_dict["indices"]  # (n_samples, n_bodies, D) or none
        positions = data_dict["positions"]  # (n_samples, timesteps, n_bodies, tensor)
        velocities = data_dict["velocities"]
        gravity_accs = data_dict["gravity_accs"]
        ts = data_dict["ts"]
    else:
        indices, masses, initial_positions, initial_velocities = eqx.filter_vmap(
            gen_initial_bodies
        )(
            initial_position,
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
