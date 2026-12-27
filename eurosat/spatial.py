"""Perturbações determinísticas no RGB nativo, antes de redimensionar."""

import numpy as np

from .data import stable_seed

SIDES = (32, 16, 8, 4, 1)


def permute_blocks(image, side, order):
    height, width, channels = image.shape
    if side < 1 or height % side or width % side:
        raise ValueError("O lado do bloco deve dividir as duas dimensões da imagem.")
    rows, cols = height // side, width // side
    blocks = image.reshape(rows, side, cols, side, channels).transpose(0, 2, 1, 3, 4)
    shuffled = blocks.reshape(rows * cols, side, side, channels)[order]
    return shuffled.reshape(rows, cols, side, side, channels).transpose(0, 2, 1, 3, 4).reshape(image.shape)


def transform(image, image_id, condition, side, repetition, seed):
    if condition == "original":
        return image
    if side not in SIDES or repetition < 0:
        raise ValueError("Escala ou repetição inválida.")
    stride = 64 // side
    rng = np.random.Generator(np.random.PCG64(stable_seed(seed, image_id, condition, side, repetition)))
    if condition == "shuffle":
        order = rng.permutation(stride * stride)
        while np.array_equal(order, np.arange(order.size)):
            order = rng.permutation(order.size)
        return permute_blocks(image, side, order)
    if condition == "shift":
        offset = int(rng.integers(1, stride * stride))
        return np.roll(image, (side * (offset // stride), side * (offset % stride)), axis=(0, 1))
    raise ValueError(f"Condição desconhecida: {condition}")
