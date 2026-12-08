r"""Tests for the zuko.flows module."""

import pytest
import torch

from functools import partial
from pathlib import Path
from torch import Tensor, randn

from zuko.distributions import DiagNormal
from zuko.flows import *
from zuko.lazy import LazyComposedTransform
from zuko.transforms import AdditiveTransform, DependentTransform


def _base(features: int) -> UnconditionalDistribution:
    return UnconditionalDistribution(
        DiagNormal,
        torch.zeros(features),
        torch.ones(features),
        buffer=True,
    )


def _assert_normalized(h: Tensor) -> None:
    mean = h.mean(dim=0)
    std = h.std(dim=0, unbiased=False)

    assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-4)
    assert torch.allclose(std, torch.ones_like(std), atol=1e-4)


def _actnorm_maf(features: int, context: int, initialize: bool = True) -> Flow:
    flow = Flow(
        [
            ActNormTransform(features),
            MaskedAutoregressiveTransform(features, context),
            ActNormTransform(features),
            MaskedAutoregressiveTransform(features, context),
        ],
        _base(features),
    )

    if initialize:
        flow.initialize(randn(256, features), randn(256, context))

    return flow


@pytest.mark.parametrize(
    "F",
    [
        NICE,
        MAF,
        NSF,
        SOSPF,
        NAF,
        UNAF,
        CNF,
        GF,
        BPF,
        PF,
        TSF,
        partial(TSF, randperm=True),
        OSF,
        partial(OSF, hidden=2),
        HSF,
        partial(HSF, hidden=2, reflections=4),
        _actnorm_maf,
    ],
)
def test_flows(tmp_path: Path, F: type) -> None:
    flow = F(3, 5)

    # Evaluation of log_prob
    x, c = randn(256, 3), randn(5)
    log_p = flow(c).log_prob(x)

    assert log_p.shape == (256,)
    assert log_p.requires_grad

    flow.zero_grad(set_to_none=True)
    loss = -log_p.mean()
    loss.backward()

    for name, p in flow.named_parameters():
        assert p.grad is not None, name

    ## eval
    flow.eval()

    with torch.no_grad():
        log_p_eval = flow(c).log_prob(x)
        assert torch.allclose(log_p, log_p_eval)

    flow.train()

    # Sampling
    x = flow(c).sample((32,))

    assert x.shape == (32, 3)

    # Reparameterization trick
    if flow(c).has_rsample:
        x = flow(c).rsample()

        flow.zero_grad(set_to_none=True)
        loss = x.square().sum().sqrt()
        loss.backward()

        for name, p in flow.named_parameters():
            assert p.grad is not None, name

    # Invertibility
    x, c = randn(256, 3), randn(256, 5)
    t = flow(c).transform
    z = t.inv(t(x))

    assert torch.allclose(x, z, atol=1e-4)

    # Jacobian
    x, c = randn(3), randn(5)
    t = flow(c).transform
    y = t(x)

    J = torch.autograd.functional.jacobian(t, x)
    J_inv = torch.autograd.functional.jacobian(t.inv, y)

    assert torch.allclose(J, torch.linalg.inv(J_inv), atol=1e-3)

    ladj = torch.linalg.slogdet(J).logabsdet

    assert torch.allclose(t.log_abs_det_jacobian(x, y), ladj, atol=1e-3)

    # Saving
    torch.save(flow, tmp_path / "flow.pth")

    # Loading
    flow_bis = torch.load(tmp_path / "flow.pth", weights_only=False)

    x, c = randn(3), randn(5)

    with torch.random.fork_rng():
        log_p = flow(c).log_prob(x)

    with torch.random.fork_rng():
        log_p_bis = flow_bis(c).log_prob(x)

    assert torch.allclose(log_p, log_p_bis)

    # Printing
    assert repr(flow)


@pytest.mark.parametrize("F", [PF, TSF, OSF, HSF])
def test_reversed_flows(F: type) -> None:
    flow = F(3, 5)
    flow = Flow(flow.transform.inv, flow.base)

    # Sampling and evaluation
    c = randn(5)
    x, log_p = flow(c).rsample_and_log_prob((32,))

    assert x.shape == (32, 3)
    assert torch.allclose(flow(c).log_prob(x), log_p, atol=1e-4)

    # Reparameterization trick
    flow.zero_grad(set_to_none=True)
    loss = (x.square().sum(dim=-1) + log_p).mean()
    loss.backward()

    for name, p in flow.named_parameters():
        assert p.grad is not None, name


def test_triangular_transforms() -> None:
    order = torch.randperm(5)

    adjacency = torch.rand((5, 5)) < 0.25
    adjacency = adjacency + torch.eye(5, dtype=bool)
    adjacency = torch.tril(adjacency)
    adjacency[1, 0] = True
    adjacency = adjacency[order, :][:, order]

    Ts = [
        ElementWiseTransform,
        GeneralCouplingTransform,
        partial(GeneralCouplingTransform, mask=order % 2),
        MaskedAutoregressiveTransform,
        partial(MaskedAutoregressiveTransform, passes=2),
        partial(MaskedAutoregressiveTransform, order=order),
        partial(MaskedAutoregressiveTransform, adjacency=adjacency),
    ]

    for T in Ts:
        # Without context
        t = T(5)
        x = randn(64, 5)
        y = t()(x)

        assert y.shape == x.shape, T
        assert y.requires_grad, T
        assert torch.allclose(t().inv(y), x, atol=1e-4), T

        # With context
        t = T(5, 7)
        x, c = randn(64, 5), randn(7)
        y = t(c)(x)

        assert y.shape == x.shape, T
        assert y.requires_grad, T
        assert torch.allclose(t(c).inv(y), x, atol=1e-4), T

        # Jacobian
        t = T(5)
        x = randn(5)
        y = t()(x)

        J = torch.autograd.functional.jacobian(t(), x)
        ladj = torch.linalg.slogdet(J).logabsdet

        assert torch.allclose(t().log_abs_det_jacobian(x, y), ladj, atol=1e-4), T
        assert torch.allclose(J.diag().abs().log().sum(), ladj, atol=1e-4), T


def test_householder_reflections() -> None:
    t = SylvesterLazyTransform(5, hidden=3, reflections=4)

    # Rows with zero and small norms
    V = randn(4, 5)
    V[1] = 0
    V[2] = 1e-10 * V[2]
    V.requires_grad_()

    Q = t.householder(V)
    I = torch.eye(3)

    assert torch.allclose(Q.mT @ Q, I, atol=1e-6)

    Q.sum().backward()

    assert torch.isfinite(V.grad).all()


def test_adjacency_matrix() -> None:
    T = MaskedAutoregressiveTransform

    # With a valid adjacency matrix
    order = torch.randperm(5)

    adjacency = torch.rand((5, 5)) < 0.25
    adjacency = adjacency + torch.eye(5, dtype=bool)
    adjacency = torch.tril(adjacency)
    adjacency[1, 0] = True
    adjacency = adjacency[order, :][:, order]

    t = T(5, adjacency=adjacency)
    x = randn(5)

    J = torch.autograd.functional.jacobian(t(), x)

    assert (J[~adjacency] == 0).all()

    # With False in the diagonal
    adjacency_invalid = adjacency.clone()
    adjacency_invalid[0, 0] = False

    with pytest.raises(AssertionError, match="'adjacency' should have ones on the diagonal."):
        t = T(5, adjacency=adjacency_invalid)

    # With cycles
    adjacency_invalid = adjacency.clone()
    adjacency_invalid[0, 1] = True
    adjacency_invalid[1, 0] = True

    with pytest.raises(AssertionError, match="The graph contains cycles."):
        t = T(5, adjacency=adjacency_invalid)


def test_context_adjacency_matrix() -> None:
    T = MaskedAutoregressiveTransform

    # With a valid adjacency matrix
    order = torch.randperm(5)
    adjacency = torch.rand((5, 5)) < 0.25
    adjacency = adjacency + torch.eye(5, dtype=bool)
    adjacency = torch.tril(adjacency)
    adjacency = adjacency[order, :][:, order]

    # context adjacency
    adjacency_context = torch.rand((5, 2)) < 0.25
    adjacency_valid = torch.cat((adjacency, adjacency_context), dim=1)

    t = T(features=5, context=2, adjacency=adjacency_valid)

    x, c = randn(5), randn(2)
    y = t(c)(x)

    assert y.shape == x.shape
    assert y.requires_grad
    assert torch.allclose(t(c).inv(y), x, atol=1e-4)

    J = torch.autograd.functional.jacobian(t(c), x)

    assert (J[~adjacency] == 0).all()

    ladj = torch.linalg.slogdet(J).logabsdet

    assert torch.allclose(t(c).log_abs_det_jacobian(x, y), ladj, atol=1e-4)
    assert torch.allclose(J.diag().abs().log().sum(), ladj, atol=1e-4)

    adjacency_invalid_context = torch.rand((5, 1)) < 0.25
    adjacency_invalid = torch.cat((adjacency, adjacency_invalid_context), dim=1)

    with pytest.raises(AssertionError, match="'adjacency' should have 5 or 7 columns."):
        t = T(features=5, context=2, adjacency=adjacency_invalid)


def test_actnorm_transform() -> None:
    scales = torch.tensor([0.01, 0.1, 1.0, 10.0, 100.0])
    shifts = torch.tensor([-0.3, 0.0, 1.0, 5.0, 50.0])
    x = randn(1024, 5) * scales + shifts

    # Before initialization
    t = ActNormTransform(5)

    assert torch.allclose(t()(x), x)
    assert not t.initialized

    # Forward initialization
    t = ActNormTransform(5)
    y = t.initialize(x)

    _assert_normalized(y)

    assert torch.allclose(t()(x), y)
    assert t.initialized
    assert not y.requires_grad

    t_init = t

    # Leading dimensions
    t = ActNormTransform(5)
    t.initialize(x.reshape(4, 256, 5))

    assert torch.allclose(t.shift, t_init.shift)
    assert torch.allclose(t.scale, t_init.scale)

    # Inverse initialization
    t = ActNormTransform(5)
    z = t.initialize_inverse(x)

    _assert_normalized(z)

    assert torch.allclose(t().inv(x), z)

    x_const = x.clone()
    x_const[:, 4] = 2.0

    t = ActNormTransform(5)

    with pytest.warns(UserWarning, match="1 of 5 features"):
        z = t.initialize_inverse(x_const)

    assert (z[:, 4] == 0).all()

    # Jacobian
    t = t_init
    x0 = x[0]
    y0 = t()(x0)

    J = torch.autograd.functional.jacobian(t(), x0)
    ladj = torch.linalg.slogdet(J).logabsdet

    assert torch.allclose(t().log_abs_det_jacobian(x0, y0), ladj, atol=1e-4)
    assert torch.allclose(t().inv(t()(x)), x, atol=1e-4)

    # Clamping
    x_clamp = x.clone()
    x_clamp[:, 3] = 1e4 * randn(1024)
    x_clamp[:, 4] = 2.0

    t = ActNormTransform(5)

    with pytest.warns(UserWarning, match="2 of 5 features"):
        y = t.initialize(x_clamp)

    assert torch.isfinite(t.shift).all()
    assert torch.isfinite(t.scale).all()

    mean, std = y.mean(dim=0), y.std(dim=0, unbiased=False)

    assert torch.allclose(mean[:4], torch.zeros(4), atol=1e-4)
    assert (y[:, 4] == 0).all()
    assert torch.allclose(std[:3], torch.ones(3), atol=1e-4)

    ## Non-default slope
    t = ActNormTransform(5, slope=1e-2)
    x_slope = randn(1024, 5) * torch.tensor([1.0, 1.0, 1.0, 50.0, 200.0])

    with pytest.warns(UserWarning, match="1 of 5 features"):
        y = t.initialize(x_slope)

    std = y.std(dim=0, unbiased=False)

    assert torch.allclose(std[3], torch.ones(()), atol=1e-4)
    assert std[4] > 1.5

    # Errors
    t = ActNormTransform(5)
    state = {k: v.clone() for k, v in t.state_dict().items()}

    x_nan = x.clone()
    x_nan[3, 2] = float("nan")

    x_inf = x.clone()
    x_inf[7, 1] = float("inf")

    invalid = [
        x[:1],
        x_nan,
        x_inf,
        randn(1024, 6),
        torch.tensor(1.0),
        torch.randint(0, 10, (16, 5)),
        torch.empty(16, 5, device="meta"),
    ]

    for x_bad in invalid:
        with pytest.raises(ValueError):
            t.initialize(x_bad)

        with pytest.raises(ValueError):
            t.initialize_inverse(x_bad)

        for k, v in t.state_dict().items():
            assert torch.equal(v, state[k]), k

    with pytest.raises(ValueError):
        ActNormTransform(5, slope=1.0)

    ## Multi-layer failure
    layers = [
        ActNormTransform(5),
        UnconditionalTransform(
            lambda b: DependentTransform(AdditiveTransform(b), 1),
            torch.full((5,), float("nan")),
            buffer=True,
        ),
        ActNormTransform(5),
    ]

    with pytest.raises(ValueError):
        Flow(layers, _base(5)).initialize(x)

    assert layers[0].initialized
    assert not layers[2].initialized
    assert (layers[2].shift == 0).all()
    assert (layers[2].scale == 0).all()

    # State dict
    flow = _actnorm_maf(5, 7)
    flow_bis = _actnorm_maf(5, 7, initialize=False)

    actnorms = [m for m in flow_bis.modules() if isinstance(m, ActNormTransform)]

    assert len(actnorms) == 2
    assert not any(m.initialized for m in actnorms)

    flow_bis.load_state_dict(flow.state_dict())

    assert all(m.initialized for m in actnorms)
    assert "transform.transforms.0.initialized" in flow.state_dict()

    x, c = randn(16, 5), randn(16, 7)

    assert torch.allclose(flow(c).log_prob(x), flow_bis(c).log_prob(x))


def test_actnorm_in_flow() -> None:
    scales = torch.tensor([0.01, 0.1, 1.0, 10.0, 100.0])
    shifts = torch.tensor([-0.3, 0.0, 1.0, 5.0, 50.0])
    x = randn(1024, 5) * scales + shifts

    # Forward
    layers = [ActNormTransform(5), ElementWiseTransform(5), ActNormTransform(5)]

    Flow(layers, _base(5)).initialize(x)

    with torch.no_grad():
        h1 = layers[0]()(x)
        h3 = layers[2]()(layers[1]()(h1))

    _assert_normalized(h1)
    _assert_normalized(h3)

    # Reversed
    inner = LazyComposedTransform(
        ActNormTransform(5), ElementWiseTransform(5), ActNormTransform(5)
    )

    Flow(inner.inv, _base(5)).initialize(x)

    with torch.no_grad():
        h1 = inner.transforms[2]().inv(x)
        h3 = inner.transforms[0]().inv(inner.transforms[1]().inv(h1))

    _assert_normalized(h1)
    _assert_normalized(h3)

    # Conditional
    layers = [ActNormTransform(5), MaskedAutoregressiveTransform(5, 7), ActNormTransform(5)]
    c = randn(1024, 7)

    Flow(layers, _base(5)).initialize(x, c)

    with torch.no_grad():
        h1 = layers[0]()(x)
        h3 = layers[2]()(layers[1](c)(h1))

    _assert_normalized(h1)
    _assert_normalized(h3)
