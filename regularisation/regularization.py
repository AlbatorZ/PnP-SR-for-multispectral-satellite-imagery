import torch
from deepinv.loss.loss import Loss


class FNEJacobianSpectralNormAcc(Loss):

    def __init__(self, max_iter=10, tol=1e-3, eval_mode=False, verbose=False, reduction="max", reduced_batchsize=None):
        super().__init__()

        self.max_iter = max_iter
        self.tol = tol
        self.eval_mode = eval_mode
        self.verbose = verbose
        self.reduction = reduction
        self.reduced_batchsize = reduced_batchsize

    @staticmethod
    def _norm(x):
        return torch.linalg.vector_norm(x.flatten(1), dim=1)

    @staticmethod
    def _normalize(x):
        norm = FNEJacobianSpectralNormAcc._norm(x)
        norm = norm.clamp_min(torch.finfo(x.dtype).tiny)
        return x / norm.view(-1, *([1] * (x.ndim - 1)))

    def _reduce_batch(self, x, y):
        if self.reduced_batchsize is not None:
            x = x[:self.reduced_batchsize]
            y = y[:self.reduced_batchsize]
        return x, y

    @torch.enable_grad()
    def forward(self, y_in, x_in, model, *args_model, interpolation=False, **kwargs_model):

        batchsize = y_in.shape[0]
        y_in, x_in = self._reduce_batch(y_in, x_in)

        # Reduce batched model arguments (e.g. sigma)
        def reduce_arg(a):
            if self.reduced_batchsize is not None and torch.is_tensor(a) and a.ndim > 0 and a.shape[0] == batchsize:
                return a[:self.reduced_batchsize]
            return a

        args_model = tuple(reduce_arg(a) for a in args_model)
        kwargs_model = {k: reduce_arg(v) for k, v in kwargs_model.items()}

        # Interpolation
        if interpolation:
            eta = torch.rand((y_in.size(0),) + (1,) * (y_in.dim() - 1), device=y_in.device, dtype=y_in.dtype)
            x = eta * y_in.detach() + (1 - eta) * x_in.detach()
        else:
            x = y_in

        x = x.detach().requires_grad_(True)
        y = 2.0 * model(x, *args_model, **kwargs_model) - x

        # Initialize right singular vector
        u = self._normalize(torch.randn_like(x))

        # Build auxiliary JVP graph only once
        w = torch.zeros_like(y, requires_grad=True)
        JTw = torch.autograd.grad(y, x, w, create_graph=True)[0]

        zold = None

        # Power iteration without graph accumulation
        for it in range(self.max_iter):

            Ju = torch.autograd.grad(JTw, w, u, retain_graph=True, create_graph=False)[0]
            sn = self._norm(Ju)
            z = sn.square()

            if zold is not None:
                rel_var = torch.linalg.vector_norm(z - zold)

                if rel_var.item() < self.tol:
                    if self.verbose:
                        print(f"Power iteration converged at iteration {it}, val: {sn.tolist()}, relvar: {rel_var.item():.6f}")
                    break

            if it == self.max_iter - 1:
                break

            JTJu = torch.autograd.grad(y, x, Ju, retain_graph=True, create_graph=False)[0]
            u = self._normalize(JTJu)
            zold = z.detach()

        del JTw, w

        # Differentiable final evaluation only
        if not self.eval_mode:
            v = self._normalize(Ju).detach()
            u = u.detach()

            JTv = torch.autograd.grad(y, x, v, create_graph=True)[0]

            score = (JTv * u).flatten(1).sum(dim=1)

            # Preserve the forward spectral norm estimate
            sn = score + (sn - score).detach()
        else:
            sn = sn.detach()

        # Batch reduction
        reduction = self.reduction.lower() if isinstance(self.reduction, str) else self.reduction

        if reduction == "max":
            return sn.max()
        if reduction == "mean":
            return sn.mean()
        if reduction == "sum":
            return sn.sum()
        if reduction in (None, "none"):
            return sn

        raise ValueError("Invalid reduction.")