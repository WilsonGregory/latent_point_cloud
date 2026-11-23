import itertools as it
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from ginjax import geometric as geom
from jaxtyping import Array, Float

TINY = 1e-5

# A representation of the discrete group E(d) = T ⋊ G (torus translations T, signed permutations
# G) is stored as the pair (translation matrices, rotation matrices), each of shape
# (n_elements, dim, dim). All matrices use the column convention: rho(h) @ x is the action of h on
# the flattened x. Every rep here is orthogonal, so rho(h)^{-1} = rho(h).T.
Rep = tuple[Float[Array, "n_tau D D"], Float[Array, "n_gg D D"]]


def getTranslationRepr(img: geom.GeometricImage, tau: Float[Array, " D"]) -> Float[Array, "D D"]:
    img_basis = jnp.eye(img.data.size)
    columns = [
        geom.GeometricImage(basis_elem.reshape(img.data.shape), img.parity, img.D, img.is_torus)
        .translate(tau)
        .data.ravel()
        for basis_elem in img_basis
    ]
    return jnp.stack(columns, axis=1)


def getOdRepr(img: geom.GeometricImage, gg: np.ndarray) -> Float[Array, "D D"]:
    img_basis = jnp.eye(img.data.size)
    columns = [
        geom.GeometricImage(basis_elem.reshape(img.data.shape), img.parity, img.D, img.is_torus)
        .times_gg_precise(gg)
        .data.ravel()
        for basis_elem in img_basis
    ]
    return jnp.stack(columns, axis=1)


def image_rep(img: geom.GeometricImage) -> Rep:
    translations = img.key_array()
    rotations = geom.make_all_operators(img.D)
    tau_reprs = jnp.stack([getTranslationRepr(img, tau) for tau in translations])
    gg_reprs = jnp.stack([getOdRepr(img, gg) for gg in rotations])
    return tau_reprs, gg_reprs


def get_unique_rows(
    arr: Float[Array, "a b"], method: Literal["unique", "svd"] = "unique"
) -> Float[Array, "c b"]:
    """
    Reduce a matrix to its unique rows, including rows that are scalings of each other.
    """
    if method == "unique":
        # remove rows of all zeros
        arr = arr[~jnp.isclose(jnp.sum(jnp.abs(arr), axis=1), 0.0, rtol=TINY, atol=TINY)]
        # Scale rows so that they all add up to 1
        arr /= jnp.sum(jnp.abs(arr), axis=1, keepdims=True)
        # D4 operators are only +/- 1, but D8 are fractions so tiny values distinct from 0 are there
        arr = jnp.round(arr, 5)
        # get the leading signs of each row
        leading_signs = jnp.sign(arr[(jnp.arange(len(arr)), jnp.argmax(arr != 0, axis=1))])
        # set the leading signs to positive
        arr = arr * leading_signs[:, None]
        # jax unique has issues (https://github.com/jax-ml/jax/issues/17370), do it with numpy
        amps = jnp.array(np.unique(np.array(arr), axis=0))

        # set the amps to generally positive
        signs = jnp.sign(jnp.sum(amps, axis=1, keepdims=True))
        # if signs is 0, just want to multiply by 1
        signs = jnp.where(signs == 0, jnp.ones(signs.shape), signs)
        amps = amps * signs

        # scale the largest value to 1
        amps /= jnp.max(jnp.abs(amps), axis=1, keepdims=True)
    elif method == "svd":
        _, S, Vh = jnp.linalg.svd(arr)  # we have U @ jnp.diag(S) @ Vh

        print(S)
        sbig = S > TINY
        print("Nonzero elements", jnp.sum(sbig))

        amps = Vh[: len(S)][sbig]

        # set the amps to generally positive
        signs = jnp.sign(jnp.sum(amps, axis=1, keepdims=True))
        # if signs is 0, just want to multiply by 1
        signs = jnp.where(signs == 0, jnp.ones(signs.shape), signs)
        amps = amps * signs

        # scale the largest value to 1
        amps /= jnp.max(jnp.abs(amps), axis=1, keepdims=True)

        # make sure that the zeros are zeros.
        amps = jnp.where(jnp.abs(amps) < TINY, 0.0, amps)
    else:
        raise NotImplementedError(f"get_unique_rows: Method {method} not implemented.")

    return amps


def get_equivariant_maps(in_rep: Rep, out_rep: Rep) -> Float[Array, "n_maps out_dim in_dim"]:
    """
    Find a basis of linear maps M with rho_out(h) M = M rho_in(h) for all h in E(d) = T ⋊ G.

    Every h is uniquely tau * gg, so the group average factors into a translation average followed
    by a rotation average:
        P(M) = mean_gg rho_out(gg)^{-1} [mean_tau rho_out(tau)^{-1} M rho_in(tau)] rho_in(gg).
    This is the projection onto maps that are equivariant to the whole group, not just to T or just
    to G.
    """
    in_tau, in_gg = in_rep
    out_tau, out_gg = out_rep
    in_dim, out_dim = in_tau.shape[-1], out_tau.shape[-1]

    map_basis = jnp.eye(out_dim * in_dim).reshape(-1, out_dim, in_dim)

    # rho^{-1} = rho.T, so rho_out^{-1}[i, j] = rho_out[j, i]
    averaged = jnp.einsum("tji,bjk,tkl->bil", out_tau, map_basis, in_tau) / len(in_tau)
    averaged = jnp.einsum("gji,bjk,gkl->bil", out_gg, averaged, in_gg) / len(in_gg)

    # each row is an equivariant map, now do SVD to reduce them.
    X = averaged.reshape(len(map_basis), -1)
    return get_unique_rows(X, "svd").reshape(-1, out_dim, in_dim)


def check_equivariance(maps: Float[Array, "n out in"], in_rep: Rep, out_rep: Rep) -> float:
    """Max over maps and group generators of |rho_out(h) M - M rho_in(h)|."""
    if len(maps) == 0:
        return 0.0

    errs = []
    for rho_in, rho_out in zip(in_rep, out_rep):
        diff = jnp.einsum("hij,njk->nhik", rho_out, maps) - jnp.einsum(
            "nij,hjk->nhik", maps, rho_in
        )
        errs.append(jnp.max(jnp.abs(diff)))
    return float(max(errs))


def report(
    name: str, maps: Float[Array, "n out in"], in_rep: Rep, out_rep: Rep, first_n_maps: int
) -> None:
    err = check_equivariance(maps, in_rep, out_rep)
    print(f"{name}: {len(maps)} equivariant maps, max equivariance error {err}")
    for equiv_map in maps[:first_n_maps]:
        print(jnp.around(equiv_map, decimals=2))


def get_Ed_image_maps(D: int, N: int, first_n_maps: int) -> None:
    """scalar image -> scalar image"""
    rep = image_rep(geom.GeometricImage(jnp.ones((N,) * D), 0, D, is_torus=True))
    report("scalar image -> scalar image", get_equivariant_maps(rep, rep), rep, rep, first_n_maps)


def augmented_translation(tau: np.ndarray) -> np.ndarray:
    """(D+1)x(D+1) matrix sending the augmented position (p, 1) to (p + tau, 1)."""
    D = len(tau)
    A = np.eye(D + 1)
    A[:D, D] = tau
    return A


def augmented_rotation(gg: np.ndarray) -> np.ndarray:
    """(D+1)x(D+1) matrix sending the augmented position (p, 1) to (gg @ p, 1)."""
    D = len(gg)
    A = np.eye(D + 1)
    A[:D, :D] = gg
    return A


def get_Ed_image_augmented_position_maps(D: int, R: int, first_n_maps: int) -> None:
    """
    scalar image on the infinite grid Z^D -> augmented position (p, 1) in R^{D+1}.

    On the torus the augmented matrices are not a rep (A(tau)^N = A(N tau) != I), so the grid is
    infinite and the group E(d) = Z^D ⋊ G is infinite. Group averaging does not apply (and A(tau)
    is not orthogonal), so instead solve the equivariance constraints directly. Writing m(p) for
    column p of M (the image of the one-hot pixel e_p), the constraint M rho_in(h) = rho_out(h) M
    becomes
        m(p + e_k) = A(e_k) m(p)    for the generators e_k of Z^D,
        m(gg p)    = R(gg) m(p)     for gg in G (rotations about the origin).
    The infinite grid is truncated to the window [-R, R]^D, which G maps to itself, keeping only
    translation constraints with both p and p + e_k inside the window. The window is connected by
    the e_k steps, so this gives the same solutions as the infinite grid restricted to the window.

    Expected answer: the translation constraints give m(p) = A(p) m(0), and the rotation
    constraints at p = 0 force m(0) = (0, ..., 0, c). So M x = c * (sum_p x_p p, sum_p x_p), the
    center of mass in augmented form, which has last coordinate 1 for images with total mass 1.
    """
    keys = np.array(list(it.product(range(-R, R + 1), repeat=D)))  # (n_pixels, D)
    n_pixels = len(keys)
    index = {tuple(key): i for i, key in enumerate(keys)}
    out_dim = D + 1

    def constraint(i_dst: int, i_src: int, A: np.ndarray) -> np.ndarray:
        """Rows of m(i_dst) - A @ m(i_src) = 0 acting on vec(M), M[a, i] at a * n_pixels + i."""
        C = np.zeros((out_dim, out_dim * n_pixels))
        C[np.arange(out_dim), np.arange(out_dim) * n_pixels + i_dst] += 1
        C[:, np.arange(out_dim) * n_pixels + i_src] -= A
        return C

    rows = []
    for tau in np.eye(D, dtype=int):
        for i, p in enumerate(keys):
            q = tuple(p + tau)
            if q in index:
                rows.append(constraint(index[q], i, augmented_translation(tau)))

    for gg in geom.make_all_operators(D):
        for i, p in enumerate(keys):
            rows.append(constraint(index[tuple(gg @ p)], i, augmented_rotation(gg)))

    C = np.concatenate(rows)
    _, S, Vh = np.linalg.svd(C)
    rank = int(np.sum(S > TINY))
    null_space = Vh[rank:]  # orthonormal rows spanning {vec(M) : C vec(M) = 0}

    maps = null_space / np.max(np.abs(null_space), axis=1, keepdims=True)
    maps = np.where(np.abs(maps) < TINY, 0.0, maps).reshape(-1, out_dim, n_pixels)
    print(f"scalar image -> augmented position: {len(maps)} equivariant maps")

    # check the expected center of mass map satisfies the constraints and lies in the null space
    center_of_mass = np.concatenate([keys.T, np.ones((1, n_pixels))]).ravel()
    projected = null_space.T @ (null_space @ center_of_mass)
    print(f"center of mass constraint error: {np.max(np.abs(C @ center_of_mass))}")
    print(f"center of mass distance from solutions: {np.max(np.abs(center_of_mass - projected))}")

    for equiv_map in maps[:first_n_maps]:
        # one (2R+1)^D image per output coordinate: the weight each pixel gets in that coordinate
        print(np.around(equiv_map.reshape((out_dim,) + (2 * R + 1,) * D), decimals=2))


N = 3
D = 2

get_Ed_image_maps(D, N, 5)
get_Ed_image_augmented_position_maps(D, 2, 5)
