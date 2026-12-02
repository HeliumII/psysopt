"""Native graph primitives. Binary operands occupy consecutive input ports."""
from . import Operator, _native


def add(n):
    return Operator(_native.ops.add(n))


def subtract(n):
    return Operator(_native.ops.subtract(n))


def multiply(n):
    return Operator(_native.ops.multiply(n))


def scale(n, factor):
    return Operator(_native.ops.scale(n, factor))


def square(n):
    return Operator(_native.ops.square(n))


def sum(n):
    return Operator(_native.ops.sum(n))


def squared_l2(n):
    return Operator(_native.ops.squared_l2(n))


def squared_hinge(n):
    return Operator(_native.ops.squared_hinge(n))


def smoothness(n):
    return Operator(_native.ops.smoothness(n))


def slice(n, begin, count):
    return Operator(_native.ops.slice(n, begin, count))


def gather(n, indices):
    return Operator(_native.ops.gather(n, indices))


def concat(port_sizes):
    return Operator(_native.ops.concat(port_sizes))
