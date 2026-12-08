r"""Lazy distributions and transformations."""

from __future__ import annotations

__all__ = [
    "Flow",
    "LazyComposedTransform",
    "LazyDistribution",
    "LazyTransform",
    "Unconditional",
    "UnconditionalDistribution",
    "UnconditionalTransform",
]

import abc
import torch
import torch.nn as nn
import warnings

from collections.abc import Callable, Sequence
from torch import Tensor
from torch.distributions import Distribution, Transform
from typing import Any

from .distributions import NormalizingFlow
from .transforms import ComposedTransform
from .utils import Partial


class LazyDistribution(nn.Module, abc.ABC):
    r"""Abstract lazy distribution.

    A lazy distribution is a module that builds and returns a distribution
    :math:`p(X | c)` within its forward pass, given a context :math:`c`.

    See also:
        :class:`torch.distributions.distribution.Distribution`
    """

    @abc.abstractmethod
    def forward(self, c: Tensor | None = None) -> Distribution:
        r"""
        Arguments:
            c: A context :math:`c`.

        Returns:
            A distribution :math:`p(X | c)`.
        """

        pass


class LazyTransform(nn.Module, abc.ABC):
    r"""Abstract lazy transformation.

    A lazy transformation is a module that builds and returns a transformation
    :math:`y = f(x | c)` within its forward pass, given a context :math:`c`.

    See also:
        :class:`torch.distributions.transforms.Transform`
    """

    @abc.abstractmethod
    def forward(self, c: Tensor | None = None) -> Transform:
        r"""
        Arguments:
            c: A context :math:`c`.

        Returns:
            A transformation :math:`y = f(x | c)`.
        """

        pass

    @property
    def inv(self) -> LazyTransform:
        r"""A lazy inverse transformation :math:`x = f^{-1}(y | c)`."""

        return LazyInverse(self)

    def initialize(self, x: Tensor, c: Tensor | None = None) -> Tensor:
        r"""Initializes the data-dependent parameters of the transformation, if any,
        and returns its output.

        A transformation with data-dependent parameters overrides this method to set
        them from the samples :math:`x` that arrive at its input, then returns its
        output :math:`y = f(x | c)`, which the next transformation receives. The
        default implementation changes nothing and returns :math:`f(x | c)`.

        :meth:`Flow.initialize` calls this method with gradients disabled, but the
        default implementation and the containers' overrides do not disable them. An
        override that writes parameters must do so within :py:`torch.no_grad()`, as an
        in-place write to a parameter fails when gradients are enabled.

        A transformation that must be initialized from data registers a boolean scalar
        buffer :py:`initialized` and sets it to :py:`True` once initialized.
        :meth:`Flow.initialize` warns about any such transformation it did not reach.

        Arguments:
            x: The samples :math:`x` arriving at the input, with shape :math:`(*, D)`.
            c: A context :math:`c`, with shape :math:`(*, C)`.

        Returns:
            The output :math:`y = f(x | c)`, with shape :math:`(*, D)`.
        """

        return self(c)(x)

    def initialize_inverse(self, y: Tensor, c: Tensor | None = None) -> Tensor:
        r"""Initializes the data-dependent parameters of the transformation, if any,
        from samples that arrive through its inverse, and returns the inverse output.

        This is the counterpart of :meth:`initialize` for samples :math:`y` that pass
        through the inverse transformation :math:`x = f^{-1}(y | c)`, as in a reversed
        flow. The same contract applies. The default implementation changes nothing
        and returns :math:`f^{-1}(y | c)`.

        Arguments:
            y: The samples :math:`y` arriving at the output, with shape :math:`(*, D)`.
            c: A context :math:`c`, with shape :math:`(*, C)`.

        Returns:
            The inverse output :math:`x = f^{-1}(y | c)`, with shape :math:`(*, D)`.
        """

        return self(c).inv(y)


def _initialize(t: nn.Module, x: Tensor, c: Tensor | None, inverse: bool) -> Tensor:
    r"""Initializes a lazy transformation, or applies a module that is not one.

    Arguments:
        t: A lazy transformation, or a module that returns a transformation.
        x: The samples arriving at the input (or output, if :py:`inverse=True`).
        c: A context :math:`c`.
        inverse: Whether the samples pass through the inverse transformation.

    Returns:
        The output (or inverse output) for the samples.
    """

    if isinstance(t, LazyTransform):
        if inverse:
            return t.initialize_inverse(x, c)
        else:
            return t.initialize(x, c)
    elif inverse:
        return t(c).inv(x)
    else:
        return t(c)(x)


class LazyInverse(LazyTransform):
    r"""Creates a lazy inverse transformation.

    Arguments:
        transform: A lazy transformation :math:`y = f(x | c)`.
    """

    def __init__(self, transform: LazyTransform) -> None:
        super().__init__()

        self.transform = transform

    def forward(self, c: Tensor | None = None) -> Transform:
        return self.transform(c).inv

    @property
    def inv(self) -> LazyTransform:
        return self.transform

    def initialize(self, x: Tensor, c: Tensor | None = None) -> Tensor:
        r"""Initializes the wrapped transformation from samples that arrive through
        its inverse.

        Arguments:
            x: The samples :math:`x` arriving at the input, with shape :math:`(*, D)`.
            c: A context :math:`c`, with shape :math:`(*, C)`.

        Returns:
            The output :math:`y = f^{-1}(x | c)`, with shape :math:`(*, D)`.
        """

        return _initialize(self.transform, x, c, inverse=True)

    def initialize_inverse(self, y: Tensor, c: Tensor | None = None) -> Tensor:
        r"""Initializes the wrapped transformation from samples that arrive at its
        input.

        Arguments:
            y: The samples :math:`y` arriving at the output, with shape :math:`(*, D)`.
            c: A context :math:`c`, with shape :math:`(*, C)`.

        Returns:
            The inverse output :math:`x = f(y | c)`, with shape :math:`(*, D)`.
        """

        return _initialize(self.transform, y, c, inverse=False)


class LazyComposedTransform(LazyTransform):
    r"""Creates a lazy composed transformation.

    See also:
        :class:`zuko.transforms.ComposedTransform`

    Arguments:
        transforms: A sequence of lazy transformations :math:`f_i`.
    """

    def __init__(self, *transforms: LazyTransform) -> None:
        super().__init__()

        self.transforms = nn.ModuleList(transforms)

    def __repr__(self) -> str:
        return repr(self.transforms).replace("ModuleList", "LazyComposedTransform", 1)

    def forward(self, c: Tensor | None = None) -> Transform:
        r"""
        Arguments:
            c: A context :math:`c`.

        Returns:
            A transformation :math:`y = f_n \circ \dots \circ f_0(x | c)`.
        """

        return ComposedTransform(*(t(c) for t in self.transforms))

    def initialize(self, x: Tensor, c: Tensor | None = None) -> Tensor:
        r"""Initializes each transformation in order, feeding each the previous one's
        output.

        Arguments:
            x: The samples :math:`x` arriving at the input, with shape :math:`(*, D)`.
            c: A context :math:`c`, with shape :math:`(*, C)`.

        Returns:
            The output :math:`y = f_n \circ \dots \circ f_0(x | c)`, with shape
            :math:`(*, D)`.
        """

        for t in self.transforms:
            x = _initialize(t, x, c, inverse=False)

        return x

    def initialize_inverse(self, y: Tensor, c: Tensor | None = None) -> Tensor:
        r"""Initializes each transformation in reverse order, through its inverse,
        feeding each the previous one's inverse output.

        Arguments:
            y: The samples :math:`y` arriving at the output, with shape :math:`(*, D)`.
            c: A context :math:`c`, with shape :math:`(*, C)`.

        Returns:
            The inverse output :math:`x = f_0^{-1} \circ \dots \circ f_n^{-1}(y | c)`,
            with shape :math:`(*, D)`.
        """

        for t in reversed(self.transforms):
            y = _initialize(t, y, c, inverse=True)

        return y


class Flow(LazyDistribution):
    r"""Creates a lazy normalizing flow.

    See also:
        :class:`zuko.distributions.NormalizingFlow`

    Arguments:
        transform: A lazy transformation or sequence of lazy transformations.
        base: A lazy distribution.
    """

    def __init__(
        self,
        transform: LazyTransform | Sequence[LazyTransform],
        base: LazyDistribution,
    ) -> None:
        super().__init__()

        if isinstance(transform, LazyTransform):
            self.transform = transform
        else:
            self.transform = LazyComposedTransform(*transform)

        self.base = base

    def forward(self, c: Tensor | None = None) -> NormalizingFlow:
        r"""
        Arguments:
            c: A context :math:`c`.

        Returns:
            A normalizing flow :math:`p(X | c)`.
        """

        transform = self.transform(c)

        if c is None:
            base = self.base(c)
        else:
            base = self.base(c).expand(c.shape[:-1])

        return NormalizingFlow(transform, base)

    def initialize(self, x: Tensor, c: Tensor | None = None) -> None:
        r"""Initializes the data-dependent parameters of the transformation.

        The samples :math:`x` pass through the transformation layer by layer, with
        gradients disabled, and each layer sets its data-dependent parameters, if any,
        from the samples that arrive at its input. See :meth:`LazyTransform.initialize`.
        The base distribution is not changed.

        Call this method once, before training. Calling it again re-initializes the
        layers. A layer instance used at several positions is initialized at each
        visit, and keeps the statistics of the last visit. Call it before wrapping the
        model in :class:`torch.nn.parallel.DistributedDataParallel`, whose constructor
        broadcasts the parameters and buffers of rank 0, or in
        :class:`zuko.bayesian.BayesianModel`, which copies the parameters when it is
        built.

        A warning is emitted if any layer that needs data-dependent initialization,
        signaled by a boolean :py:`initialized` buffer, was not reached.

        Arguments:
            x: The feature samples, with shape :math:`(*, D)`.
            c: A context :math:`c`, with shape :math:`(*, C)`.
        """

        with torch.no_grad():
            _initialize(self.transform, x, c, inverse=False)

            missed = [
                name
                for name, m in self.named_modules()
                if isinstance(m, LazyTransform)
                and isinstance(getattr(m, "initialized", None), Tensor)
                and m.initialized.dtype == torch.bool
                and m.initialized.numel() == 1
                and not m.initialized.item()
            ]

            if missed:
                warnings.warn(
                    (
                        f"Flow.initialize did not reach {len(missed)} layer(s) that need "
                        f"data-dependent initialization: {', '.join(missed)}. A container "
                        "that holds them must forward 'initialize' and "
                        "'initialize_inverse' to its children."
                    ),
                    category=UserWarning,
                    stacklevel=2,
                )


class Unconditional(nn.Module):
    r"""Creates an unconditional lazy module from a constructor.

    Typically, the constructor returns a distribution or transformation. The positional
    arguments of the constructor are registered as buffers or parameters.

    Warning:
        :class:`Unconditional` is deprecated and will be removed in the future. Use
        :class:`UnconditionalDistribution` or  :class:`UnconditionalTransform` instead.

    Arguments:
        meta: An arbitrary constructor function.
        args: The positional tensor arguments passed to `meta`.
        buffer: Whether tensors are registered as buffers or parameters.
        kwargs: The keyword arguments passed to `meta`.
    """

    def __init__(
        self,
        meta: Callable[..., Any],
        *args: Tensor,
        buffer: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()

        warnings.warn(
            (
                "'Unconditional' is deprecated and will be removed in the future. "
                "Use 'UnconditionalDistribution' or 'UnconditionalTransform' instead."
            ),
            category=DeprecationWarning,
            stacklevel=2,
        )

        self.meta = meta

        for i, arg in enumerate(args):
            if buffer:
                self.register_buffer(f"_{i}", arg)
            else:
                self.register_parameter(f"_{i}", nn.Parameter(arg))

        self.kwargs = kwargs

    def extra_repr(self) -> str:
        if isinstance(self.meta, nn.Module):
            return ""
        else:
            return repr(self.forward())

    def forward(self, c: Tensor | None = None) -> Any:  # noqa: ANN401
        r"""
        Arguments:
            c: A context :math:`c`. This argument is always ignored.

        Returns:
            :py:`meta(*args, **kwargs)`
        """

        return self.meta(
            *self._parameters.values(),
            *self._buffers.values(),
            **self.kwargs,
        )


class UnconditionalDistribution(Partial, LazyDistribution):
    r"""Creates an unconditional lazy distribution from a constructor.

    The arguments of the constructor are registered as buffers or parameters.

    Arguments:
        f: A distribution constructor. If `f` is a module, it is registered as a submodule.
        args: The positional arguments passed to `f`.
        buffer: Whether tensor arguments are registered as buffers or parameters.
        kwargs: The keyword arguments passed to `f`.

    Examples:
        >>> f = zuko.distributions.DiagNormal
        >>> mu, sigma = torch.zeros(3), torch.ones(3)
        >>> base = UnconditionalDistribution(f, mu, sigma, buffer=True)
        >>> base()
        DiagNormal(loc: torch.Size([3]), scale: torch.Size([3]))
        >>> base().sample()
        tensor([ 1.5410, -0.2934, -2.1788])
    """

    def __init__(
        self,
        f: Callable[..., Distribution],
        *args,
        buffer: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(f, *args, buffer=buffer, **kwargs)

    def extra_repr(self) -> str:
        if isinstance(self.f, nn.Module):
            return ""
        else:
            return repr(self.forward())

    def forward(self, c: Tensor | None = None) -> Distribution:
        r"""
        Arguments:
            c: A context :math:`c`. This argument is always ignored.

        Returns:
            :py:`self.f(*self.args, **self.kwargs)`
        """

        return super().forward()


class UnconditionalTransform(Partial, LazyTransform):
    r"""Creates an unconditional lazy transformation from a constructor.

    The arguments of the constructor are registered as buffers or parameters.

    Arguments:
        f: A transformation constructor. If `f` is a module, it is registered as a submodule.
        args: The positional arguments passed to `f`.
        buffer: Whether tensor arguments are registered as buffers or parameters.
        kwargs: The keyword arguments passed to `f`.

    Examples:
        >>> f = zuko.transforms.ExpTransform
        >>> t = UnconditionalTransform(f)
        >>> t()
        ExpTransform()
        >>> x = torch.randn(3)
        >>> t()(x)
        tensor([4.6692, 0.7457, 0.1132])
    """

    def __init__(
        self,
        f: Callable[..., Transform],
        *args,
        buffer: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(f, *args, buffer=buffer, **kwargs)

    def extra_repr(self) -> str:
        if isinstance(self.f, nn.Module):
            return ""
        else:
            return repr(self.forward())

    def forward(self, c: Tensor | None = None) -> Transform:
        r"""
        Arguments:
            c: A context :math:`c`. This argument is always ignored.

        Returns:
            :py:`self.f(*self.args, **self.kwargs)`
        """

        return super().forward()
