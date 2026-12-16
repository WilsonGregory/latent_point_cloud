from collections.abc import Callable, Sequence
from typing import Self

import equinox as eqx
import ginjax.geometric as geom
import ginjax.layers
import jax
import jax.numpy as jnp
from jax import random
from jaxtyping import Array, Float, PRNGKeyArray

# Single Layers


class SelfAttention(eqx.Module):
    """
    Self attention with relative position bias.
    """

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
        self.rel_bias = eqx.nn.MLP(D + 1, num_heads, rel_bias_width, 1, activation_f, key=keys[2])
        self.ffn_norm = eqx.nn.LayerNorm(width)
        self.ffn = eqx.nn.MLP(width, width, ffn_width, 1, activation_f, key=keys[3])

    def __call__(
        self: Self,
        h: Float[Array, "n_points width"],
        rel_pos: Float[Array, "n_points n_points D+1"],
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


class TransformerNorm(eqx.Module):
    """
    A Transformer-style LayerNorm which only operates over the channels. Thus each pixel/particle
    is treated separately.
    """

    width: int
    axis: int
    layer_norm: eqx.nn.LayerNorm

    def __init__(self: Self, width: int, axis: int = -1) -> None:
        """
        Width is the width of the axis specified.
        """
        self.width = width
        self.axis = axis
        self.layer_norm = eqx.nn.LayerNorm(width)

    def __call__(self: Self, x: Float[Array, "... width"]) -> Float[Array, "... width"]:
        """
        Apply the LayerNorm on the appropriate axis. Note that the shape type hint is not a
        requirement, it is how it will look if self.axis == -1.
        """
        assert x.shape[self.axis] == self.width
        x_t = jnp.moveaxis(x, self.axis, -1)  # move axis to the end
        x_mapped = jax.vmap(self.layer_norm)(x_t.reshape(-1, self.width)).reshape(x_t.shape)
        return jnp.moveaxis(x_mapped, -1, self.axis)  # move channels back to axis


# Larger Models


class CNN(eqx.Module):
    """
    A simple CNN consisting of convolution blocks with nonlinearities and optionally transformer
    norms.
    """

    class Block(eqx.Module):
        conv: eqx.nn.Conv
        nonlinearity: Callable | eqx.nn.Identity
        norm: TransformerNorm | eqx.nn.Identity

        def __init__(
            self: Self,
            D: int,
            in_c: int,
            out_c: int,
            kernel_size: int | Sequence[int],
            activation_f: Callable | None = jax.nn.gelu,
            use_norm: bool = True,
            *,
            key: PRNGKeyArray,
        ) -> None:
            self.conv = eqx.nn.Conv(D, in_c, out_c, kernel_size, padding="SAME", key=key)
            self.nonlinearity = eqx.nn.Identity() if activation_f is None else activation_f
            self.norm = TransformerNorm(out_c, axis=0) if use_norm else eqx.nn.Identity()

        def __call__(self: Self, x: Float[Array, "in_c spatial"]) -> Float[Array, "out_c spatial"]:
            return self.norm(self.nonlinearity(self.conv(x)))

    D: int

    encoder: Block
    layers: list[Block]
    decoder: eqx.nn.Conv

    def __init__(
        self: Self,
        D: int,
        in_c: int,
        out_c: int,
        width: int,
        n_hidden: int,
        kernel_size: int | Sequence[int] = 3,
        activation_f: Callable = jax.nn.gelu,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.D = D

        key, subkey = random.split(key)
        self.encoder = self.Block(D, in_c, width, kernel_size, activation_f, key=subkey)

        self.layers = []
        for _ in range(n_hidden):
            key, subkey = random.split(key)
            self.layers.append(self.Block(D, width, width, kernel_size, activation_f, key=subkey))

        key, subkey = random.split(key)
        self.decoder = eqx.nn.Conv(D, width, out_c, kernel_size, padding="SAME", key=subkey)

    def __call__(self: Self, x: Float[Array, "in_c spatial"]) -> Float[Array, "out_c spatial"]:
        x = self.encoder(x)
        for layer in self.layers:
            x = layer(x)

        x = self.decoder(x)
        return x


class EquivCNN(eqx.Module):
    class Block(eqx.Module):
        conv: ginjax.layers.ConvContract
        nonlinearity: ginjax.layers.VectorNeuronNonlinear | eqx.nn.Identity
        norm: ginjax.layers.LayerWrapper | eqx.nn.Identity

        def __init__(
            self: Self,
            D: int,
            in_sig: geom.Signature,
            out_sig: geom.Signature,
            conv_filters: geom.MultiImage,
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
                    TransformerNorm(out_sig[0][1], axis=0), out_sig
                )
            else:
                self.norm = eqx.nn.Identity()

        def __call__(self: Self, x: geom.MultiImage) -> geom.MultiImage:
            return self.norm(self.nonlinearity(self.conv(x)))

    D: int

    encoder: Block
    layers: list[Block]
    decoder: ginjax.layers.ConvContract

    def __init__(
        self: Self,
        D: int,
        in_c: int,
        out_c: int,
        width: int,
        n_hidden: int,
        conv_filters: geom.MultiImage,
        activation_f: Callable = jax.nn.gelu,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.D = D

        in_sig = geom.Signature(((((), 0), in_c),))
        mid_sig = geom.Signature(((((), 0), width),))
        out_sig = geom.Signature(((((), 0), out_c),))

        key, subkey = random.split(key)
        self.encoder = self.Block(D, in_sig, mid_sig, conv_filters, activation_f, key=subkey)

        self.layers = []
        for _ in range(n_hidden):
            key, subkey = random.split(key)
            self.layers.append(
                self.Block(D, mid_sig, mid_sig, conv_filters, activation_f, key=subkey)
            )

        key, subkey = random.split(key)
        self.decoder = ginjax.layers.ConvContract(mid_sig, out_sig, conv_filters, key=subkey)

    def __call__(self: Self, x: Float[Array, "in_c spatial"]) -> Float[Array, "out_c spatial"]:
        x_multi_image = geom.MultiImage({((), 0): x}, self.D, is_torus=False)
        x_multi_image = self.encoder(x_multi_image)
        for layer in self.layers:
            x_multi_image = layer(x_multi_image)

        x_multi_image = self.decoder(x_multi_image)
        return x_multi_image[((), 0)]
