import math
import time
from collections.abc import Callable, Sequence
from typing import Self

import equinox as eqx
import ginjax.layers
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import tqdm
from ginjax import geometric as geom
from jax import random
from jaxtyping import Array, Float, Int, PRNGKeyArray

TINY = 1e-5


def get_indices(
    spatial_dims: tuple[int, ...],
) -> tuple[Int[Array, "spatial D"], Int[Array, "spatial D"]]:
    D = len(spatial_dims)
    spatial_range = [jnp.arange(N) for N in spatial_dims]
    indices = jnp.stack(jnp.meshgrid(*spatial_range, indexing="ij"), axis=-1)  # [0...N-1]

    centralizer = (jnp.array(spatial_dims).reshape((1,) * D + (D,)) - 1) / 2
    return indices, indices - centralizer


def vector_image_loglog(image: geom.GeometricImage) -> geom.GeometricImage:
    normed_image = jnp.linalg.norm(image.data, axis=-1, keepdims=True)
    return geom.GeometricImage(
        image.data * (jnp.log1p(jnp.log1p(normed_image)) / normed_image), 0, D
    )


def toroidal_center_of_mass(image: geom.GeometricImage) -> Float[Array, " D"]:
    indices, centered_indices = get_indices(image.spatial_dims)
    indices_norm = jnp.linalg.norm(centered_indices, axis=-1)
    ff = jnp.max(indices_norm) - indices_norm
    ff_norm = ff / jnp.sum(ff)
    conv_filter = geom.GeometricFilter(ff_norm, 0, D)

    convolved_image = image.convolve_with(conv_filter)
    idx = indices.reshape(-1, image.D)[jnp.argmax(convolved_image.data.ravel())]
    return idx


def getshiftA(image: geom.GeometricImage) -> tuple[Float[Array, " D"], Float[Array, "D D"]]:
    spatial_dims = image.spatial_dims
    spatial_range = [jnp.arange(N) for N in spatial_dims]
    # (spatial,D)
    indices = jnp.stack(jnp.meshgrid(*spatial_range, indexing="ij"), axis=-1)  # [0...N-1]

    spatial_dims_arr = jnp.array(spatial_dims)
    centralizer = (spatial_dims_arr - 1) / 2  # (D,)
    centered_indices = indices - centralizer.reshape((1,) * D + (D,))

    topk = image.D + 1
    # topk indices on the flattened image
    topk_pixel_idxs = jnp.argsort(image.data.ravel(), descending=True)[:topk]

    # topk indices as vectors on the d-dimensional image.
    topk_indices = centered_indices.reshape(-1, image.D)[topk_pixel_idxs]  # (topk,D)

    assert topk_indices.shape == (topk, image.D)

    shift = topk_indices[0]  # (D,)
    A = topk_indices[1:].T  # (topk-1,D) -> (D,topk-1)

    return shift, A


def shiftQR(
    image: geom.GeometricImage,
) -> tuple[Float[Array, " D"], Float[Array, "D D"], Float[Array, "D D"]]:
    shift, A = getshiftA(image)

    A_minus_shift = A - shift[:, None]
    if image.is_torus == (True,) * image.D:
        # indices are centralized, so uncentralize, get remainder, then recentralize
        spatial_dims_arr = jnp.array(image.spatial_dims)
        centralizer = (spatial_dims_arr - 1) / 2  # (D,)
        A_minus_shift = jnp.remainder(A_minus_shift + centralizer, spatial_dims_arr) - centralizer

    Q, R = jnp.linalg.qr(A_minus_shift)

    # set the diagonal to all positive
    sign_adjustment = jnp.diag(jnp.sign(jnp.diag(R)))
    Q = Q @ sign_adjustment
    R = sign_adjustment @ R

    return shift, Q, R


def testShiftQREquivariance(D: int, N: int, key: PRNGKeyArray) -> None:

    spatial_dims = (N,) * D
    spatial_dims_arr = jnp.array(spatial_dims)
    centralizer = (spatial_dims_arr - 1) / 2

    # First test the it is true on the torus
    key, subkey = random.split(key)
    img1 = geom.GeometricImage(random.uniform(subkey, shape=spatial_dims), 0, D, is_torus=True)

    translations = img1.key_array()
    rotations = geom.make_all_operators(D)

    for translation in translations:
        for rotation in rotations:
            shift, Q, R = shiftQR(img1)

            # rotate then translate, so inverse needs to translate, then rotate
            shift_, Q_, R_ = shiftQR(img1.times_gg_precise(rotation).translate(translation))

            # shift_ = rotation @ shift + translation
            transformed_shift = (
                jnp.remainder(rotation @ shift + translation + centralizer, spatial_dims_arr)
                - centralizer
            )

            assert jnp.allclose(transformed_shift, shift_), (
                f"Does {rotation} @ {shift} + {translation} = {shift_}?"
            )

            assert jnp.allclose(rotation @ Q, Q_), f"Does {rotation} @ {Q} = {Q_}?"

            # test that R is invariant to transformations
            assert jnp.allclose(R, R_), f"Does R={R} equal R_={R_}?"

    # Now test not on the torus.
    # pad N in every direction
    img2 = geom.GeometricImage(jnp.pad(img1.data, N), 0, D, is_torus=False)
    for translation in translations:
        for rotation in rotations:
            shift, Q, R = shiftQR(img2)
            transformed_img = img2.times_gg_precise(rotation).translate(translation)
            shift_, Q_, R_ = shiftQR(transformed_img)

            # shift_ = rotation @ shift + translation
            transformed_shift = rotation @ shift + translation
            if not jnp.allclose(transformed_shift, shift_):
                img2.plot()
                transformed_img.plot()
                print(translation)
                print(rotation)
                print(shift)
                print(shift_)
                plt.show()

            assert jnp.allclose(transformed_shift, shift_), (
                f"Does {rotation} @ {shift} + {translation} = {shift_}?"
            )

            if not jnp.allclose(rotation @ Q, Q_):
                img2.plot()
                transformed_img.plot()
                print(translation)
                print(rotation)
                print(Q)
                print(Q_)
                plt.show()

            assert jnp.allclose(rotation @ Q, Q_), f"Does {rotation} @ {Q} = {Q_}?"

            if not jnp.allclose(R, R_):
                img2.plot()
                transformed_img.plot()
                print(translation)
                print(rotation)
                print(R)
                print(R_)
                plt.show()

            # test that R is invariant to transformations
            assert jnp.allclose(R, R_), f"Does R={R} equal R_={R_}?"


def testCenterOfMassEquivariance(D: int, N: int) -> None:
    """
    Test that the center of mass function is translation equivariant, both on the torus and off
    the torus. The two below statements are equivalent.
    1. CoM(translated_A) = CoM(A) + translation (on or off torus)
    2. CoM(translated_A) - translation = CoM(A)
    """
    spatial_dims = (N,) * D
    spatial_dims_arr = jnp.array(spatial_dims)
    centralizer = (spatial_dims_arr - 1) / 2

    # First test the it is true on the torus
    img1 = geom.GeometricImage(random.uniform(subkey, shape=spatial_dims), 0, D, is_torus=True)

    translations = img1.key_array()
    rotations = geom.make_all_operators(D)

    for translation in translations:
        for rotation in rotations:
            idx = toroidal_center_of_mass(img1)
            # rotate then translate, so inverse needs to translate, then rotate
            transformed_idx = toroidal_center_of_mass(
                img1.times_gg_precise(rotation).translate(translation)
            )

            # do g^{-1} @ (centered_idx - translation)
            # translate back on the torus
            untranslate_idx = jnp.remainder(transformed_idx - translation, spatial_dims_arr)
            # rotate back
            restored_idx = rotation.T @ (untranslate_idx - centralizer) + centralizer

            assert jnp.allclose(restored_idx, idx), (
                f"Does {rotation.T} @ {transformed_idx - centralizer} - {translation} = {idx - centralizer}?"
            )

    # Now test not on the torus.
    # pad N in every direction
    img2 = geom.GeometricImage(jnp.pad(img1.data, N), 0, D, is_torus=False)
    centralizer = (jnp.array(img2.spatial_dims) - 1) / 2
    for translation in translations:
        for rotation in rotations:
            idx = toroidal_center_of_mass(img2)
            # rotate then translate, so inverse needs to translate, then rotate

            transformed_idx = toroidal_center_of_mass(
                img2.times_gg_precise(rotation).translate(translation)
            )

            # do g^{-1} @ (centered_idx - translation)
            # translate back, then rotate back
            restored_idx = rotation.T @ (transformed_idx - translation - centralizer) + centralizer

            assert jnp.allclose(restored_idx, idx), (
                f"Does {rotation.T} @ {transformed_idx - centralizer} - {translation} = {idx - centralizer}?"
            )


def testVecsOnlyEquivariance(D: int, N: int, key: PRNGKeyArray) -> None:
    """
    What I want:
    model(translated_A) = model(A) - translation
    """
    spatial_dims = (N,) * D
    key, subkey = random.split(key)
    vecs_model = VecsOnlyModel(math.prod(spatial_dims), 1, 32, subkey)

    # First test that it is true on the torus
    img1 = geom.GeometricImage(random.uniform(subkey, shape=spatial_dims), 0, D, is_torus=True)

    translations = img1.key_array()
    rotations = geom.make_all_operators(D)

    # Now test that it is true not on the torus.
    # pad N in every direction
    img2 = geom.GeometricImage(jnp.pad(img1.data, N), 0, D, is_torus=False)
    key, subkey = random.split(key)
    vecs_model = VecsOnlyModel(math.prod(img2.spatial_dims), 1, 32, subkey)
    centralizer = (jnp.array(img2.spatial_dims) - 1) / 2
    for translation in tqdm.tqdm(translations):
        for rotation in rotations:
            shift, Q, _ = shiftQR(img2)

            # rotate then translate
            transformed_img2 = img2.times_gg_precise(rotation).translate(translation)
            shift_, Q_, _ = shiftQR(transformed_img2)

            positions = img2.key_array().reshape(-1, D) - centralizer[None]  # (spatial_flat,D)

            out1 = vecs_model((Q @ positions.T).T - shift[None])  # (1,D)
            out2 = vecs_model((Q_ @ positions.T).T - shift_[None])

            # rotate then translate out1
            transformed_out1 = (
                jnp.einsum("ij,lj->li", rotation, out1, precision=jax.lax.Precision.HIGHEST)
                - translation[None]
            )

            if not jnp.allclose(out2, transformed_out1, rtol=1e-3, atol=1e-3):
                print("diff, translation, rotation, out1, out2, transformed_out1")
                print(jnp.max(jnp.abs(out2 - transformed_out1)))
                print(translation)
                print(rotation)
                print(out1)
                print(out2)
                print(transformed_out1)

            assert jnp.allclose(out2, transformed_out1, rtol=1e-3, atol=1e-3), (
                f"Does {out2} = {rotation} @ {out1} - {translation} ?"
            )


def testVecsScalarsEquivariance(D: int, N: int, key: PRNGKeyArray) -> None:
    """
    What I want:
    model(translated_A) = model(A) - translation
    """
    spatial_dims = (N,) * D

    # First test that it is true on the torus
    key, subkey = random.split(key)
    img1 = geom.GeometricImage(random.uniform(subkey, shape=spatial_dims), 0, D, is_torus=True)

    translations = img1.key_array()
    rotations = geom.make_all_operators(D)

    # Now test that it is true not on the torus.
    # pad N in every direction
    img2 = geom.GeometricImage(jnp.pad(img1.data, N), 0, D, is_torus=False)
    key, subkey = random.split(key)
    model = VecsScalarsModel(math.prod(img2.spatial_dims), 1, 32, subkey)
    centralizer = (jnp.array(img2.spatial_dims) - 1) / 2
    for translation in tqdm.tqdm(translations):
        for rotation in rotations:
            shift, Q, _ = shiftQR(img2)

            # rotate then translate
            transformed_img2 = img2.times_gg_precise(rotation).translate(translation)
            shift_, Q_, _ = shiftQR(transformed_img2)

            positions = img2.key_array().reshape(-1, D) - centralizer[None]  # (spatial_flat,D)

            out1 = model((Q @ positions.T).T - shift[None], img2.data.ravel())  # (1,D)
            out2 = model((Q_ @ positions.T).T - shift_[None], transformed_img2.data.ravel())

            # rotate then translate out1
            transformed_out1 = (
                jnp.einsum("ij,lj->li", rotation, out1, precision=jax.lax.Precision.HIGHEST)
                - translation[None]
            )

            if not jnp.allclose(out2, transformed_out1, rtol=1e-2, atol=1e-2):
                print("diff, translation, rotation, out1, out2, transformed_out1")
                print(jnp.max(jnp.abs(out2 - transformed_out1)))
                print(translation)
                print(rotation)
                print(out1)
                print(out2)
                print(transformed_out1)

            assert jnp.allclose(out2, transformed_out1, rtol=1e-2, atol=1e-2), (
                f"Does {out2} = {rotation} @ {out1} - {translation} ?"
            )


def testModelEquivariance(
    model: Callable[[Float[Array, "1 spatial"]], Float[Array, "n_particles channels D"]],
    D: int,
    N: int,
    key: PRNGKeyArray,
    is_torus: bool,
    rotations: Sequence[np.ndarray] | None = None,
    atol: float = 1e-3,
) -> None:
    """
    What I want:
    model(g * A) = g * model(A), where g * A rotates then translates the image, and g acts on the
    output particles by rotating then translating them. The particles must live in centered index
    coordinates, so a translation of tau pixels moves the particles by tau.

    The model takes a single-channel image of shape (1,spatial) and returns particles of shape
    (n_particles,channels,D), matching LatentPointCloud.__call__.

    args:
        model: the model to test
        D: dimension of the images
        N: side length of the random test image
        key: random key
        is_torus: if True, test on an (N,)*D torus and compare outputs modulo N. If False, pad the
            image by N in every direction, translate without wrapping, and compare directly.
        rotations: the rotations to test, defaults to all of geom.make_all_operators(D)
        atol: absolute tolerance of the comparison
    """
    if rotations is None:
        rotations = geom.make_all_operators(D)

    key, subkey = random.split(key)
    data = random.uniform(subkey, shape=(N,) * D)
    translations = geom.GeometricImage(data, 0, D).key_array()

    if is_torus:
        img = geom.GeometricImage(data, 0, D, is_torus=True)
    else:
        # pad N in every direction so translations by up to N-1 don't push content off the image
        img = geom.GeometricImage(jnp.pad(data, N), 0, D, is_torus=False)

    spatial_dims_arr = jnp.array(img.spatial_dims)

    out1 = model(img.data[None])  # (n_particles,channels,D)
    for translation in tqdm.tqdm(translations):
        for rotation in rotations:
            # rotate then translate
            transformed_img = img.times_gg_precise(rotation).translate(translation)
            out2 = model(transformed_img.data[None])  # (n_particles,channels,D)

            # rotate then translate out1
            transformed_out1 = (
                jnp.einsum("ij,...j->...i", rotation, out1, precision=jax.lax.Precision.HIGHEST)
                + translation
            )

            diff = out2 - transformed_out1
            if is_torus:
                # compare on the torus: wrap the difference into [-N/2, N/2)
                diff = jnp.remainder(diff + spatial_dims_arr / 2, spatial_dims_arr) - (
                    spatial_dims_arr / 2
                )

            if not jnp.allclose(diff, 0, atol=atol):
                print("diff, translation, rotation, out1, out2, transformed_out1")
                print(jnp.max(jnp.abs(diff)))
                print(translation)
                print(rotation)
                print(out1)
                print(out2)
                print(transformed_out1)

            assert jnp.allclose(diff, 0, atol=atol), (
                f"Does {out2} = {rotation} @ {out1} + {translation}"
                + (f" (mod {img.spatial_dims})?" if is_torus else "?")
            )


class VecsOnlyModel(eqx.Module):
    first: eqx.nn.Linear
    second: eqx.nn.Linear

    out_points: int

    def __init__(self: Self, n_points: int, out_points: int, width: int, key: PRNGKeyArray) -> None:
        self.out_points = out_points
        subkey1, subkey2 = random.split(key)
        in_c = math.comb(n_points, 2) + n_points
        self.first = eqx.nn.Linear(in_c, width, key=subkey1)
        self.second = eqx.nn.Linear(width, out_points * n_points, key=subkey2)

    def __call__(self: Self, vecs: Float[Array, "n_points D"]) -> Float[Array, "out_points D"]:
        n_points = vecs.shape[0]
        centered_vecs = vecs - jnp.mean(vecs, axis=0)
        dots = centered_vecs @ centered_vecs.T  # (n_points,n_points)
        dots = dots[jnp.triu_indices(n_points)].reshape(-1)  # (in_c,)

        coeffs = self.second(jax.nn.gelu(self.first(dots))).reshape(self.out_points, n_points)
        # Scalars are universal setup, coeffs have to add up to 1 for n_points
        coeffs = coeffs / (jnp.sum(coeffs, axis=1, keepdims=True) + 1e-5)  # (out_points,n_points)
        return coeffs @ vecs  # (out_points,D)


class VecsScalarsModel(eqx.Module):
    first: eqx.nn.Linear
    second: eqx.nn.Linear

    out_points: int

    def __init__(self: Self, n_points: int, out_points: int, width: int, key: PRNGKeyArray) -> None:
        self.out_points = out_points
        subkey1, subkey2 = random.split(key)
        in_c = math.comb(n_points, 2) + n_points + n_points
        self.first = eqx.nn.Linear(in_c, width, key=subkey1)
        self.second = eqx.nn.Linear(width, n_points * out_points, key=subkey2)

    def __call__(
        self: Self, vecs: Float[Array, "n_points D"], scalars: Float[Array, " n_points"]
    ) -> Float[Array, "out_c D"]:
        n_points = vecs.shape[0]
        centered_vecs = vecs - jnp.mean(vecs, axis=0)
        dots = centered_vecs @ centered_vecs.T  # (n_points,n_points)
        dots = dots[jnp.triu_indices(n_points)].reshape(-1)  # (n_points choose 2,)

        coeffs = self.second(jax.nn.gelu(self.first(jnp.concat([dots, scalars])))).reshape(
            self.out_points, n_points
        )
        # Scalars are universal setup, coeffs have to add up to 1 for n_points
        coeffs = coeffs / (jnp.sum(coeffs, axis=1, keepdims=True) + 1e-5)  # (out_points,n_points)
        return coeffs @ vecs  # (out_points,D)


class EquivCNNDensity(eqx.Module):
    D: int
    n_particles: int
    is_torus: bool

    layers: list[ginjax.layers.ConvContract | ginjax.layers.VectorNeuronNonlinear]

    def __init__(
        self: Self,
        D: int,
        image_c: int,
        n_particles: int,
        conv_width: int,
        n_hidden_conv: int,
        conv_filters: geom.MultiImage,
        is_torus: bool,
        activation_f: Callable = jax.nn.gelu,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.D = D
        self.n_particles = n_particles
        self.is_torus = is_torus

        in_keys = geom.Signature(((((), 0), image_c),))
        mid_keys = geom.Signature(((((), 0), conv_width),))
        out_keys = geom.Signature(((((), 0), n_particles),))

        key, subkey = random.split(key)
        self.layers = [ginjax.layers.ConvContract(in_keys, mid_keys, conv_filters, key=subkey)]

        for _ in range(n_hidden_conv):
            key, subkey1, subkey2 = random.split(key, num=3)
            self.layers.append(
                ginjax.layers.VectorNeuronNonlinear(mid_keys, D, activation_f, key=subkey1)
            )
            self.layers.append(
                ginjax.layers.ConvContract(mid_keys, mid_keys, conv_filters, key=subkey2)
            )

        key, subkey1, subkey2 = random.split(key, num=3)
        self.layers.append(
            ginjax.layers.VectorNeuronNonlinear(mid_keys, D, activation_f, key=subkey1)
        )
        self.layers.append(
            ginjax.layers.ConvContract(mid_keys, out_keys, conv_filters, key=subkey2)
        )

    def __call__(
        self: Self, x: Float[Array, "in_c spatial"]
    ) -> Float[Array, "n_particles channels D"]:
        spatial_dims = x.shape[1:]

        x_multi_image = geom.MultiImage({((), 0): x}, self.D, is_torus=self.is_torus)

        # pass it through the conv layers
        for layer in self.layers:
            x_multi_image = layer(x_multi_image)

        x = x_multi_image[((), 0)]  # (n_particles,spatial)
        assert x.shape == (self.n_particles,) + spatial_dims
        x = x.reshape(len(x), -1)  # (n_particles,spatial) -> (n_particles,spatial_flat)

        # normalize it to a density, it adds to 1
        density = (x**2) / (jnp.sum(x**2, axis=1, keepdims=True) + TINY)
        # density = jax.nn.softmax(x, axis=1)  # (n_particles,spatial_flat)

        particles = density_to_particles(density, spatial_dims, self.is_torus)  # (n_particles,D)

        return particles[:, None]


def density_to_particles(
    density: Float[Array, "n_particles spatial_flat"],
    spatial_dims: tuple[int, ...],
    is_torus: bool,
) -> Float[Array, "n_particles D"]:
    """
    Turn each particle's density over the pixels into a position in centered index coordinates.
    Off the torus this is the density-weighted mean of the centered indices. On the torus it is
    the circular mean along each axis: map each coordinate to an angle on the circle, average the
    unit vectors under the density, then map the mean angle back. A translation of t pixels
    rotates every angle by 2*pi*t/N, so the result moves by t (mod N) exactly, no matter how the
    density is spread across the wrap.
    """
    D = len(spatial_dims)
    indices = get_indices(spatial_dims)[0]  # (spatial,D)
    centralizer = (jnp.array(spatial_dims).reshape((1,) * D + (D,)) - 1) / 2
    centered_indices = (indices - centralizer).reshape(-1, D)  # (spatial_flat,D)

    if is_torus:
        spatial_dims_arr = jnp.array(spatial_dims)  # (D,)
        angles = 2 * jnp.pi * centered_indices / spatial_dims_arr[None]  # (spatial_flat,D)
        mean_cos = density @ jnp.cos(angles)  # (n_particles,D)
        mean_sin = density @ jnp.sin(angles)  # (n_particles,D)
        mean_angles = jnp.arctan2(mean_sin, mean_cos)  # in (-pi, pi]
        return mean_angles * spatial_dims_arr[None] / (2 * jnp.pi)  # (n_particles,D)
    else:
        return density @ centered_indices  # (n_particles,D)


class LatentPointCloud(eqx.Module):
    D: int
    n_particles: int
    activation_f: Callable
    is_torus: bool

    conv_layers: list[eqx.nn.Conv]

    def __init__(
        self: Self,
        D: int,
        image_c: int,
        n_particles: int,
        conv_width: int,
        n_hidden_conv: int,
        kernel_size: int | Sequence[int] = 3,
        activation_f: Callable = jax.nn.gelu,
        padding_mode: str = "ZEROS",
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.D = D
        self.n_particles = n_particles
        self.activation_f = activation_f
        self.is_torus = padding_mode == "CIRCULAR"

        key, subkey = random.split(key)
        layer_widths = [image_c] + [conv_width] * n_hidden_conv + [self.n_particles]
        self.conv_layers = []
        for i in range(len(layer_widths) - 1):
            in_c, out_c = layer_widths[i : i + 2]
            key, subkey = random.split(key)
            self.conv_layers.append(
                eqx.nn.Conv(
                    D,
                    in_c,
                    out_c,
                    kernel_size,
                    padding="SAME",
                    padding_mode=padding_mode,
                    key=subkey,
                )
            )

    def __call__(
        self: Self, x: Float[Array, "in_c spatial"]
    ) -> Float[Array, "n_particles channels D"]:
        spatial_dims = x.shape[1:]

        # pass it through the conv layers
        for layer in self.conv_layers[:-1]:
            x = self.activation_f(layer(x))

        x = self.conv_layers[-1](x)
        assert x.shape == (self.n_particles,) + spatial_dims
        x = x.reshape(len(x), -1)  # (n_particles,spatial) -> (n_particles,spatial_flat)

        # normalize it to a density, it adds to 1
        density = (x**2) / (jnp.sum(x**2, axis=1, keepdims=True) + TINY)
        # density = jax.nn.softmax(x, axis=1)  # (n_particles,spatial_flat)

        particles = density_to_particles(density, spatial_dims, self.is_torus)  # (n_particles,D)

        return particles[:, None]


D = 2
N = 9
n_points = 10

key = random.PRNGKey(seed=time.time_ns())
key, subkey = random.split(key)
vecs = random.normal(subkey, shape=(n_points, D))
scalars = random.normal(subkey, shape=(n_points,))

key, subkey = random.split(key)
vecs_scalars_model = VecsScalarsModel(n_points, 1, 32, subkey)

key, subkey1, subkey2 = random.split(key, num=3)
for translation, rotation in zip(
    random.normal(subkey1, shape=(5, D)), random.orthogonal(subkey2, D, shape=(5,))
):
    vecs_prime = jnp.einsum("ij,bj->bi", rotation, vecs) - translation[None]
    first = vecs_scalars_model(vecs_prime, scalars)[0]
    second = rotation @ vecs_scalars_model(vecs, scalars)[0] - translation
    assert jnp.allclose(first, second, rtol=1e-3, atol=1e-3), f"{jnp.max(jnp.abs(first - second))}"

testCenterOfMassEquivariance(D, N)
print("Passed Center of Mass equivariance checks.")

key, subkey = random.split(key)
testShiftQREquivariance(D, N, subkey)
print("Passed shiftQR equivariance checks.")

key, subkey = random.split(key)
testVecsOnlyEquivariance(D, N, subkey)
print("Passed VecsOnlyModel equivariance checks.")

key, subkey = random.split(key)
testVecsScalarsEquivariance(D, N, subkey)
print("Passed VecsScalarsModel equivariance checks.")

identity_only = [np.eye(D, dtype=int)]  # LatentPointCloud's convs aren't rotation equivariant

key, subkey1, subkey2 = random.split(key, num=3)
torus_model = LatentPointCloud(
    D, 1, n_particles=4, conv_width=16, n_hidden_conv=2, padding_mode="CIRCULAR", key=subkey1
)
testModelEquivariance(torus_model, D, N, subkey2, is_torus=True, rotations=identity_only)
print("Passed LatentPointCloud torus equivariance checks.")

operators = geom.make_all_operators(D)
conv_filters = geom.get_invariant_filters([N], [0], [0], D, operators, scale=geom.FilterScaling.ONE)
key, subkey1, subkey2 = random.split(key, num=3)
torus_model = EquivCNNDensity(D, 1, n_points, 16, 2, conv_filters, is_torus=True, key=subkey1)
testModelEquivariance(torus_model, D, N, subkey2, is_torus=True)
print("Passed EquivCNNDensity torus equivariance checks.")

# key, subkey1, subkey2 = random.split(key, num=3)
# model = EquivCNNDensity(D, 1, n_points, 16, 2, conv_filters, is_torus=False, key=subkey1)
# testModelEquivariance(model, D, N, subkey2, is_torus=False, rotations=identity_only)
# print("Passed EquivCNNDensity equivariance checks.")

print("Passed all tests!")
