r"""Tests for the zuko.lazy module."""

import pytest
import torch
import torch.nn as nn
import warnings

from torch import Tensor, randn
from torch.distributions import Transform

from zuko.distributions import DiagNormal
from zuko.flows import ElementWiseTransform, MaskedAutoregressiveTransform
from zuko.lazy import (
    Flow,
    LazyComposedTransform,
    LazyTransform,
    Unconditional,
    UnconditionalDistribution,
)
from zuko.transforms import AdditiveTransform, DependentTransform, RotationTransform


def _base(features: int) -> UnconditionalDistribution:
    return UnconditionalDistribution(
        DiagNormal,
        torch.zeros(features),
        torch.ones(features),
        buffer=True,
    )


class _Centering(LazyTransform):
    def __init__(self, features: int) -> None:
        super().__init__()

        self.shift = nn.Parameter(torch.zeros(features))
        self.register_buffer("initialized", torch.tensor(False))
        self.direction: str | None = None
        self.grad_enabled: bool | None = None

    def forward(self, c: Tensor | None = None) -> Transform:
        return DependentTransform(AdditiveTransform(self.shift), 1)

    def initialize(self, x: Tensor, c: Tensor | None = None) -> Tensor:
        self.grad_enabled = torch.is_grad_enabled()
        self.direction = "forward"

        with torch.no_grad():
            self.shift.copy_(-x.reshape(-1, x.shape[-1]).mean(dim=0))
            self.initialized.fill_(True)

            return self(c)(x)

    def initialize_inverse(self, y: Tensor, c: Tensor | None = None) -> Tensor:
        self.grad_enabled = torch.is_grad_enabled()
        self.direction = "inverse"

        with torch.no_grad():
            self.shift.copy_(y.reshape(-1, y.shape[-1]).mean(dim=0))
            self.initialized.fill_(True)

            return self(c).inv(y)


class _Wrapper(LazyTransform):
    def __init__(self, inner: LazyTransform) -> None:
        super().__init__()

        self.inner = inner

    def forward(self, c: Tensor | None = None) -> Transform:
        return self.inner(c)


def test_default_initialize() -> None:
    for t in [ElementWiseTransform(5, 7), MaskedAutoregressiveTransform(5, 7)]:
        x, c = randn(1024, 5), randn(1024, 7)
        y = t(c)(x)

        state = {k: v.clone() for k, v in t.state_dict().items()}

        assert torch.allclose(t.initialize(x, c), t(c)(x))
        assert torch.allclose(t.initialize_inverse(y, c), t(c).inv(y))

        for k, v in t.state_dict().items():
            assert torch.equal(v, state[k]), k


def test_composed_walk() -> None:
    layers = [_Centering(5), ElementWiseTransform(5), _Centering(5)]
    x = 3 + randn(1024, 5)

    Flow(layers, _base(5)).initialize(x)

    with torch.no_grad():
        h0 = layers[0]()(x)
        h2 = layers[2]()(layers[1]()(h0))

    assert torch.allclose(h0.mean(dim=0), torch.zeros(5), atol=1e-4)
    assert torch.allclose(h2.mean(dim=0), torch.zeros(5), atol=1e-4)


def test_inverse_walk() -> None:
    inner = LazyComposedTransform(_Centering(5), ElementWiseTransform(5), _Centering(5))
    x = 3 + randn(1024, 5)

    Flow(inner.inv, _base(5)).initialize(x)

    assert inner.transforms[0].direction == "inverse"
    assert inner.transforms[2].direction == "inverse"

    with torch.no_grad():
        h2 = inner.transforms[2]().inv(x)
        h0 = inner.transforms[0]().inv(inner.transforms[1]().inv(h2))

    assert torch.allclose(h2.mean(dim=0), torch.zeros(5), atol=1e-4)
    assert torch.allclose(h0.mean(dim=0), torch.zeros(5), atol=1e-4)


def test_inverse_of_inverse() -> None:
    a, b = _Centering(5), _Centering(5)
    x = 3 + randn(1024, 5)

    Flow(LazyComposedTransform(a, b.inv).inv, _base(5)).initialize(x)

    assert b.direction == "forward"
    assert a.direction == "inverse"


def test_unreached_warning() -> None:
    x = 3 + randn(1024, 5)

    flow = Flow([_Centering(5), _Wrapper(_Centering(5))], _base(5))

    with pytest.warns(UserWarning, match="transform.transforms.1.inner"):
        flow.initialize(x)

    flow = Flow([_Centering(5), _Centering(5)], _base(5))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        flow.initialize(x)


def test_non_lazy_child() -> None:
    x = 3 + randn(1024, 5)

    with pytest.warns(DeprecationWarning):
        rotation = Unconditional(RotationTransform, torch.randn(5, 5))

    layers = [rotation, _Centering(5)]

    Flow(layers, _base(5)).initialize(x)

    with torch.no_grad():
        h = layers[1]()(layers[0]()(x))

    assert torch.allclose(h.mean(dim=0), torch.zeros(5), atol=1e-4)


def test_no_grad() -> None:
    layers = [_Centering(5), _Centering(5)]
    x = randn(64, 5).requires_grad_()

    Flow(layers, _base(5)).initialize(x)

    assert layers[0].grad_enabled is False
    assert layers[1].grad_enabled is False
    assert torch.is_grad_enabled()


def test_context_passed() -> None:
    layers = [_Centering(5), MaskedAutoregressiveTransform(5, 7), _Centering(5)]
    x, c = 3 + randn(1024, 5), randn(1024, 7)

    Flow(layers, _base(5)).initialize(x, c)

    with torch.no_grad():
        h1 = layers[0]()(x)
        h2 = layers[1](c)(h1)
        h3 = layers[2]()(h2)

    assert torch.allclose(h3.mean(dim=0), torch.zeros(5), atol=1e-4)


def test_reinitialize() -> None:
    layer = _Centering(5)
    flow = Flow([layer], _base(5))

    x1 = 3 + randn(1024, 5)
    x2 = -2 + randn(1024, 5)

    flow.initialize(x1)
    flow.initialize(x2)

    assert torch.allclose(layer.shift, -x2.mean(dim=0))


def test_shared_instance() -> None:
    a, e = _Centering(5), ElementWiseTransform(5)
    x = 3 + randn(1024, 5)

    Flow([a, e, a], _base(5)).initialize(x)

    with torch.no_grad():
        h2 = e()(x - x.mean(dim=0))

    assert torch.allclose(a.shift, -h2.mean(dim=0), atol=1e-4)
