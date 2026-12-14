from collections.abc import Callable
from typing import Self

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import random
from jaxtyping import Array, Float, PRNGKeyArray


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
