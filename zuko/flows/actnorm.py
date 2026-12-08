r"""Activation normalization (ActNorm)."""

__all__ = [
    "ActNormTransform",
]

import math
import torch
import torch.nn as nn
import warnings

from torch import Tensor
from torch.distributions import Transform

from ..lazy import LazyTransform
from ..transforms import DependentTransform, MonotonicAffineTransform, SoftclipTransform


class ActNormTransform(LazyTransform):
    r"""Creates a lazy activation normalization (ActNorm) transformation.

    An ActNorm transformation is a per-feature affine transformation

    .. math:: y = \exp(l) \odot x + b

    whose log-scale :math:`l` and shift :math:`b` are initialized from data, such that
    the outputs for an initialization batch have zero mean and unit standard
    deviation for each feature. After that, :math:`l` and :math:`b` are ordinary
    trainable parameters, and data statistics are never used again. Before
    initialization, the transformation is the identity.

    Initialization only happens on an explicit call to
    :meth:`zuko.lazy.Flow.initialize`, which initializes every ActNorm layer of a flow
    from the samples that arrive at its position, or to the layer's own
    :meth:`initialize` or :meth:`initialize_inverse`. The boolean :py:`initialized`
    buffer records whether the layer was initialized. :meth:`zuko.lazy.Flow.initialize`
    checks it, and the :py:`state_dict` stores it.

    The log-scale :math:`l` is soft-clipped, as in
    :class:`zuko.transforms.MonotonicAffineTransform`. Hence, only standard deviations
    within :math:`(\text{slope}^{0.99}, \text{slope}^{-0.99})` can be normalized.
    Features whose standard deviation lies outside this range, including constant
    features, have their scale clamped and a standard deviation different from 1 after
    the transformation.

    References:
        | Glow: Generative Flow with Invertible 1x1 Convolutions (Kingma et al., 2018)
        | https://arxiv.org/abs/1807.03039

    Arguments:
        features: The number of features.
        slope: The minimum slope of the transformation.

    Examples:
        >>> t = ActNormTransform(3)
        >>> t
        ActNormTransform(features=3, slope=0.001)
        >>> x = 5 * torch.randn(256, 3) + 2
        >>> y = t.initialize(x)
        >>> torch.allclose(y.mean(dim=0), torch.zeros(3), atol=1e-5)
        True
        >>> torch.allclose(y.std(dim=0, unbiased=False), torch.ones(3), atol=1e-5)
        True

        >>> flow = zuko.lazy.Flow(
        ...     transform=[
        ...         ActNormTransform(3),
        ...         zuko.lazy.UnconditionalTransform(zuko.transforms.LULinearTransform, torch.eye(3)),
        ...         zuko.flows.GeneralCouplingTransform(3),
        ...         ActNormTransform(3),
        ...     ],
        ...     base=zuko.lazy.UnconditionalDistribution(
        ...         zuko.distributions.DiagNormal, torch.zeros(3), torch.ones(3), buffer=True
        ...     ),
        ... )
        >>> flow.initialize(x)
        >>> flow().log_prob(x).shape
        torch.Size([256])
    """

    def __init__(self, features: int, slope: float = 1e-3) -> None:
        super().__init__()

        if not 0 < slope < 1:
            raise ValueError(f"ActNormTransform: slope must be in (0, 1), got {slope}.")

        self.features = features
        self.slope = slope

        self.shift = nn.Parameter(torch.zeros(features))
        self.scale = nn.Parameter(torch.zeros(features))
        self.register_buffer("initialized", torch.tensor(False))

    def extra_repr(self) -> str:
        return f"features={self.features}, slope={self.slope}"

    def forward(self, c: Tensor | None = None) -> Transform:
        r"""
        Arguments:
            c: A context :math:`c`. This argument is always ignored.

        Returns:
            A transformation :math:`y = \exp(l) \odot x + b`.
        """

        return DependentTransform(
            MonotonicAffineTransform(self.shift, self.scale, slope=self.slope), 1
        )

    def _moments(self, x: Tensor) -> tuple[Tensor, Tensor]:
        r"""Validates the samples and computes their per-feature mean and population
        standard deviation, in the parameters' data type.

        Arguments:
            x: The samples, with shape :math:`(*, D)`.

        Returns:
            The mean and standard deviation, each with shape :math:`(D,)`.
        """

        if x.dim() == 0 or not x.is_floating_point():
            raise ValueError(
                "ActNormTransform: expected a floating-point tensor with at least one "
                f"dimension, got shape {tuple(x.shape)} and dtype {x.dtype}."
            )

        if x.device != self.shift.device:
            raise ValueError(
                f"ActNormTransform: expected data on {self.shift.device}, got {x.device}."
            )

        if x.shape[-1] != self.features:
            raise ValueError(
                f"ActNormTransform: expected {self.features} features, got {x.shape[-1]}."
            )

        X = x.reshape(-1, self.features)
        n = X.shape[0]

        if n < 2:
            raise ValueError(f"ActNormTransform: needs at least 2 samples to initialize, got {n}.")

        if not torch.isfinite(X).all():
            raise ValueError("ActNormTransform: received non-finite values during initialization.")

        m = X.mean(dim=0)
        sd = (X - m).square().mean(dim=0).sqrt()

        return m.to(self.shift.dtype), sd.to(self.shift.dtype)

    def _assign(self, l: Tensor, m: Tensor, inverse: bool) -> None:
        r"""Writes the parameters from a target log-scale and the per-feature mean.

        Arguments:
            l: The target log-scale :math:`l`, with shape :math:`(D,)`.
            m: The per-feature mean, with shape :math:`(D,)`.
            inverse: Whether the samples arrive through the inverse transformation.
        """

        k = abs(math.log(self.slope))
        bound = 0.99 * k

        clamped = l.abs() > bound
        l = l.clamp(min=-bound, max=bound)

        if clamped.any():
            warnings.warn(
                (
                    f"ActNormTransform: {int(clamped.sum())} of {self.features} features "
                    "have a standard deviation outside the range allowed by "
                    f"slope={self.slope}; their scale was clamped and their standard "
                    "deviation after this layer is not 1."
                ),
                category=UserWarning,
                stacklevel=3,
            )

        # Inverse of the soft clip applied by MonotonicAffineTransform
        s = SoftclipTransform(bound=k).inv(l)

        if inverse:
            b = m
        else:
            # The scale actually applied, which can differ slightly from exp(l) in
            # low precision, due to the soft clip round trip
            e = MonotonicAffineTransform(torch.zeros_like(s), s, slope=self.slope).scale
            b = -m * e

        self.scale.copy_(s)
        self.shift.copy_(b)
        self.initialized.fill_(True)

    def initialize(self, x: Tensor, c: Tensor | None = None) -> Tensor:
        r"""Initializes the shift and scale such that the outputs for the samples
        :math:`x` have zero mean and unit standard deviation for each feature.

        Arguments:
            x: The samples :math:`x` arriving at the input, with shape :math:`(*, D)`.
            c: A context :math:`c`. This argument is always ignored.

        Returns:
            The output :math:`y = \exp(l) \odot x + b`, with shape :math:`(*, D)`.

        Raises:
            ValueError: If :math:`x` is not a floating-point tensor on the parameters'
                device with :math:`D` features, has fewer than 2 samples, or contains
                non-finite values.
        """

        with torch.no_grad():
            m, sd = self._moments(x)
            self._assign(-sd.log(), m, inverse=False)

            return self()(x)

    def initialize_inverse(self, y: Tensor, c: Tensor | None = None) -> Tensor:
        r"""Initializes the shift and scale such that the inverse outputs for the
        samples :math:`y` have zero mean and unit standard deviation for each feature.

        Arguments:
            y: The samples :math:`y` arriving at the output, with shape :math:`(*, D)`.
            c: A context :math:`c`. This argument is always ignored.

        Returns:
            The inverse output :math:`x = \exp(-l) \odot (y - b)`, with shape
            :math:`(*, D)`.

        Raises:
            ValueError: If :math:`y` is not a floating-point tensor on the parameters'
                device with :math:`D` features, has fewer than 2 samples, or contains
                non-finite values.
        """

        with torch.no_grad():
            m, sd = self._moments(y)
            self._assign(sd.log(), m, inverse=True)

            return self().inv(y)
