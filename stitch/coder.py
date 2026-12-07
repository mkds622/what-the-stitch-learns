"""The sparse coder.

A wide layer that takes an activation, represents it as a short list of active
features drawn from an overcomplete dictionary, and reconstructs a target from
those features.

    activation  ->  encoder  ->  many features, few active  ->  decoder  ->  target

The dictionary is larger than the activation is wide, by the expansion factor,
which is what lets individual features be meaningful rather than each neuron
carrying several overlapping things at once. Sparsity is what forces the
representation to commit: without it the encoder can spread an activation
thinly across every feature and reconstruct perfectly while describing nothing.

Input and output widths are separate settings, and in this study they are
equal: both backbones are ViT-B/16, so the activation the coder writes has the
same width as the one it reads. With equal widths the coder only has to
untangle the features its input already carries. A target of a different width
would be structurally different, and the coder would also have to synthesise or
discard information to reach it.

The coder is the same in every case; what differs is its target, A's own
activation, B's activation, B's output or the true labels, and the loss follows
from the target.

Centring
--------
Both the activation read and the activation reconstructed carry a constant
part, and something has to hold it. ``b_pre`` is subtracted before encoding and
``b_d`` is added after decoding, and both are given the centre of their layer
at initialisation rather than starting at zero.

Left at zero they never arrive there. Absorbing a constant is a race between
two biases and a dictionary of thousands of directions, the loss does not care
which wins, and the dictionary wins. The features that win it then fire on
nearly every token, which is a dense code wearing a sparse code's sparsity
count. Handing the constant to the bias at step zero means the dictionary never
has a gradient asking it to spend features on something every token shares.

The encoder carries no bias of its own. With one, the pre-activation would be
``W_e x + (b_e - W_e b_pre)`` and only that combination would be identifiable,
so ``b_pre`` could drift anywhere and the centring would say nothing.

The auxiliary loss on dead features
-----------------------------------
Under topk a feature that is never selected is absent from the reconstruction,
so no term in the loss is a function of it and its gradient is exactly zero. It
cannot recover on its own; whatever it was at initialisation is what it stays.

The remedy is a second, small reconstruction asked of the dead features alone:
fit the error the live features left behind, using only features the tracker
says have not fired. That makes the dead features a function of something
again, and it points them at structure the dictionary is currently missing
rather than at whatever the live features already cover.

Both the selection among dead features and the coefficients given to them come
from the pre-activation rather than the post-ReLU value. A feature is usually
dead because its pre-activation is negative on every token, so its post-ReLU
value is zero and would carry no gradient either.

This follows the auxiliary loss of Gao et al. (2024). Per token, the ``aux_k``
dead features with the largest pre-activations reconstruct the detached
residual, and the term is added to the loss weighted by ``aux_loss_coeff``;
``aux_k`` is the fraction ``aux_k_frac`` of the dictionary. When the loss is
taken at B's output there is no residual to fit, so ``task_auxiliary_loss``
fits the dead features to the descent direction of that loss at the
reconstruction, taken from the main backward pass, each token scaled to the
norm of an activation token.
"""

from __future__ import annotations

import logging
import math

import torch
from torch import Tensor, nn

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# the coder
# ----------------------------------------------------------------------

class SparseCoder(nn.Module):
    """An overcomplete dictionary with a sparsity constraint.

    Attributes:
        d_in: width of the activation read.
        d_out: width of the activation produced.
        d_latent: dictionary size, ``expansion`` times ``d_in``.
    """

    def __init__(self, d_in: int, d_out: int, expansion: int,
                 sparsity: str = "l1", k: int | None = None,
                 normalize_decoder: bool = True, tie_init: bool = True,
                 b_pre_init: Tensor | None = None,
                 b_d_init: Tensor | None = None):
        """
        Args:
            d_in: width of the activation read.
            d_out: width of the activation to reconstruct. Equal to ``d_in``
                when the coder reproduces its own input.
            expansion: dictionary size as a multiple of ``d_in``.
            sparsity: ``l1``, which penalises activity, or ``topk``, which keeps
                the k largest and zeroes the rest.
            k: active features per token. Required for ``topk``, ignored for
                ``l1``, where sparsity is a penalty rather than a constraint.
            normalize_decoder: hold every dictionary vector at unit length.
            tie_init: start the encoder at the dictionary's transpose. Applies
                only where the encoder reads the space the decoder writes into;
                see :meth:`reset_parameters`.
            b_pre_init: where the pre-encoder centring term starts, at the
                input width and in the units the coder will be trained in.
                The centre of the layer read; see the module docstring. None
                starts it at zero, which is what the tests and any caller
                without statistics to hand get.
            b_d_init: the same for the decoder bias, at the output width, from
                the layer reconstructed. The same vector as ``b_pre_init``
                where the coder reproduces its own input, and a different one
                where it does not.

        Raises:
            ValueError: on an unknown sparsity mode, a missing or out of range
                ``k``, a non-positive width or expansion, or a centring vector
                of the wrong shape.
        """
        super().__init__()

        if min(d_in, d_out, expansion) < 1:
            raise ValueError(
                f"widths and expansion must be positive, got "
                f"d_in={d_in}, d_out={d_out}, expansion={expansion}")

        if sparsity not in ("l1", "topk"):
            raise ValueError(f"unknown sparsity mode {sparsity!r}, expected 'l1' or 'topk'")

        self.d_in = d_in
        self.d_out = d_out
        self.d_latent = d_in * expansion
        self.sparsity = sparsity
        self.normalize_decoder = normalize_decoder
        self.tie_init = tie_init

        if sparsity == "topk":
            if k is None:
                raise ValueError("topk sparsity needs k, the number of active features")
            if not 1 <= k <= self.d_latent:
                raise ValueError(f"k must be between 1 and {self.d_latent}, got {k}")
        self.k = k

        for name, vector, width in (("b_pre_init", b_pre_init, d_in),
                                    ("b_d_init", b_d_init, d_out)):
            if vector is not None and tuple(vector.shape) != (width,):
                raise ValueError(
                    f"{name} must have shape ({width},), got {tuple(vector.shape)}")

        # Held rather than consumed, so a later reset_parameters puts the coder
        # back where it started instead of somewhere else.
        self.b_pre_init = None if b_pre_init is None else b_pre_init.detach().clone()
        self.b_d_init = None if b_d_init is None else b_d_init.detach().clone()

        # Subtracted before encoding. A standard autoencoder reuses the decoder
        # bias here, which only works when the input and the target are the same
        # thing. They are not in general, so the centring term is its own
        # parameter at the input width.
        self.b_pre = nn.Parameter(torch.zeros(d_in))

        # No encoder bias: it would be redundant with b_pre and would make the
        # centring unidentifiable. See the module docstring.
        self.encoder = nn.Linear(d_in, self.d_latent, bias=False)
        self.decoder = nn.Linear(self.d_latent, d_out, bias=True)

        self.reset_parameters()

    # ------------------------------------------------------------------

    def reset_parameters(self) -> None:
        """Initialise the dictionary, the encoder and the centring terms.

        Dictionary vectors start at unit length pointing in random directions,
        which is the state the normalisation maintains, so training does not
        begin by undoing the initialisation.

        The encoder is then started from the dictionary, so that early features
        respond to the directions they will later reconstruct rather than to
        noise. That only says something when the encoder reads the space the
        decoder writes into. Where it does not, the transpose carries no
        information about what a feature should detect, so ``tie_init`` turns
        it off and the encoder starts from its own random directions at the
        same scale. The two settings differ in where the rows point and in
        nothing else, so a comparison between them is not also a comparison
        between magnitudes.

        Widths that differ cannot use the transpose at all, since the shapes do
        not match, and fall through to the standard initialisation.

        Both centring terms start at the centre of their layer when one was
        given, and at zero when none was. Zero is the state that leaves the
        constant to the dictionary; see the module docstring.
        """
        with torch.no_grad():
            weight = torch.randn(self.d_out, self.d_latent)
            weight /= weight.norm(dim=0, keepdim=True)
            self.decoder.weight.copy_(weight)

            if self.d_in == self.d_out:
                if self.tie_init:
                    self.encoder.weight.copy_(weight.T)
                else:
                    # Unit-length rows, which is what weight.T already has, so
                    # the only thing that changes is where the rows point.
                    rows = torch.randn(self.d_latent, self.d_in)
                    rows /= rows.norm(dim=1, keepdim=True)
                    self.encoder.weight.copy_(rows)
            else:
                nn.init.kaiming_uniform_(self.encoder.weight, a=math.sqrt(5))

            if self.b_pre_init is None:
                self.b_pre.zero_()
            else:
                self.b_pre.copy_(self.b_pre_init)

            if self.b_d_init is None:
                self.decoder.bias.zero_()
            else:
                self.decoder.bias.copy_(self.b_d_init)

    # ------------------------------------------------------------------

    def pre_activations(self, x: Tensor) -> Tensor:
        """Encoder output, before the ReLU and before any selection.

        Every feature has a value here, including the ones about to be zeroed,
        and the value can be negative. That is what the auxiliary loss on dead
        features reads. A dead feature is usually one whose pre-activation is
        negative on every token, so its post-ReLU value is exactly zero and
        carries no gradient; ranking and weighting dead features by their
        post-ReLU value would make the auxiliary term a constant.
        """
        return self.encoder(x - self.b_pre)

    def activations(self, x: Tensor) -> Tensor:
        """Post-ReLU features, before any sparsity operator selects among them."""
        return torch.relu(self.pre_activations(x))

    def sparsify(self, latents: Tensor) -> Tensor:
        """Apply the sparsity operator to post-ReLU features."""
        if self.sparsity == "topk":
            # Keep the k largest per token and zero the rest, so sparsity is
            # exact rather than something a penalty has to be tuned towards.
            values, indices = latents.topk(self.k, dim=-1)
            latents = torch.zeros_like(latents).scatter_(-1, indices, values)

        return latents

    def encode(self, x: Tensor) -> Tensor:
        """Features for one batch of activations, most of them zero."""
        return self.sparsify(self.activations(x))

    def decode(self, latents: Tensor) -> Tensor:
        """Reconstruct from features."""
        return self.decoder(latents)

    def decode_centred(self, latents: Tensor) -> Tensor:
        """Reconstruct from features without the decoder bias.

        For a target that is already a difference between two quantities in the
        output space, where the constant part has cancelled and adding it back
        would be an error.
        """
        return torch.nn.functional.linear(latents, self.decoder.weight)

    def forward(self, x: Tensor,
                return_pre_activations: bool = False
                ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
        """
        Args:
            x: ``(tokens, d_in)``.
            return_pre_activations: also return the encoder output from before
                the ReLU and the sparsity operator. The auxiliary loss needs it
                and recomputing the encoder to get it would double its cost.

        Returns:
            ``(reconstruction, latents)``, or ``(reconstruction, latents,
            pre_activations)`` when asked. The latents are returned because
            every sparsity metric is computed from them.
        """
        pre = self.pre_activations(x)
        latents = self.sparsify(torch.relu(pre))
        reconstruction = self.decode(latents)

        if return_pre_activations:
            return reconstruction, latents, pre
        return reconstruction, latents

    # ------------------------------------------------------------------
    # dictionary normalisation
    #
    # Two halves of one mechanism, both called by the training loop around the
    # optimiser step. Without them an L1 penalty is trivially satisfiable: the
    # encoder shrinks the features and the decoder grows its vectors to
    # compensate, leaving the reconstruction unchanged and the penalty smaller.
    # Nothing has become sparser.
    # ------------------------------------------------------------------

    @torch.no_grad()
    def project_decoder_gradient(self) -> None:
        """Remove the part of the gradient that would change vector lengths.

        Called after ``backward`` and before the optimiser step. Without it the
        step moves the vectors off unit length and the renormalisation
        afterwards silently discards part of the update, which is not the same
        as having optimised on the sphere.
        """
        if not self.normalize_decoder or self.decoder.weight.grad is None:
            return

        weight = self.decoder.weight
        grad = weight.grad
        parallel = (grad * weight).sum(dim=0, keepdim=True) * weight
        grad.sub_(parallel)

    @torch.no_grad()
    def normalize_decoder_columns(self) -> None:
        """Return every dictionary vector to unit length.

        Called after the optimiser step.
        """
        if not self.normalize_decoder:
            return
        self.decoder.weight.div_(self.decoder.weight.norm(dim=0, keepdim=True) + 1e-8)

    @torch.no_grad()
    def decoder_norms(self) -> Tensor:
        """Length of each dictionary vector."""
        return self.decoder.weight.norm(dim=0)


# ----------------------------------------------------------------------
# dead features
# ----------------------------------------------------------------------

class DeadFeatureTracker(nn.Module):
    """Counts how long each feature has been silent.

    A feature that never fires is dictionary capacity that is not being used,
    and a coder reporting a good reconstruction at a good sparsity while half
    its features are dead is a smaller coder than it claims to be. The fraction
    is therefore a reported metric rather than a diagnostic.

    State is held in a buffer so that it is saved and restored with a
    checkpoint, and a resumed run does not start by calling every feature
    alive.

    The mask it keeps is what the auxiliary loss reads, which gives the dead
    features a gradient again: ``compute_loss`` asks them to fit the error the
    live features left, and ``task_auxiliary_loss``, used when the loss is
    taken at B's output, fits them to that loss's gradient at the
    reconstruction.
    """

    def __init__(self, d_latent: int, window: int):
        """
        Args:
            d_latent: dictionary size.
            window: steps of silence after which a feature counts as dead.
        """
        super().__init__()
        if window < 1:
            raise ValueError(f"window must be positive, got {window}")

        self.window = window
        self.register_buffer("steps_since_fired", torch.zeros(d_latent, dtype=torch.long))

    @torch.no_grad()
    def update(self, latents: Tensor) -> None:
        """Record one step's activity.

        Args:
            latents: ``(tokens, d_latent)``. A feature counts as having fired if
                it was non-zero for any token in the batch.
        """
        fired = (latents > 0).any(dim=0)
        self.steps_since_fired += 1
        self.steps_since_fired[fired] = 0

    @property
    def dead_mask(self) -> Tensor:
        """True for each feature silent for longer than the window."""
        return self.steps_since_fired > self.window

    @property
    def dead_fraction(self) -> float:
        """Share of the dictionary currently dead."""
        return float(self.dead_mask.float().mean())


# ----------------------------------------------------------------------
# loss and metrics
# ----------------------------------------------------------------------

def auxiliary_latents(pre_activations: Tensor, dead: Tensor,
                      aux_k: int) -> Tensor | None:
    """The dead features the auxiliary loss uses, as a sparse feature tensor.

    Per token, the ``aux_k`` largest pre-activations among the features the
    tracker calls dead, in a tensor shaped like the latents and zero everywhere
    else. Selected and weighted by the pre-activation rather than the
    post-ReLU value, which for a dead feature is almost always zero.

    Args:
        pre_activations: ``(tokens, d_latent)``, encoder output.
        dead: ``(d_latent,)`` boolean, from the tracker.
        aux_k: how many dead features to keep per token.

    Returns:
        ``(tokens, d_latent)``, or ``None`` when nothing is dead and there is
        nothing for the auxiliary loss to do.
    """
    count = min(aux_k, int(dead.sum()))
    if count < 1:
        return None

    with torch.no_grad():
        masked = pre_activations.detach().masked_fill(~dead, float("-inf"))
        indices = masked.topk(count, dim=-1).indices

    values = pre_activations.gather(-1, indices)
    return torch.zeros_like(pre_activations).scatter(-1, indices, values)


def descent_target(gradient: Tensor) -> Tensor:
    """The negative gradient, each token rescaled to the size of an activation token.

    Each token's vector keeps its direction and is scaled to norm
    ``sqrt(width)``, the mean token norm the activations are scaled to. A token
    whose gradient is zero stays zero. Computed in float32 and detached.

    Args:
        gradient: ``(tokens, width)``, the task loss's gradient with respect to
            the reconstruction.

    Returns:
        ``(tokens, width)``, float32.
    """
    descent = -gradient.detach().float()
    norms = descent.norm(dim=-1, keepdim=True)
    size = math.sqrt(descent.shape[-1])
    factors = torch.where(norms > 0, size / norms.clamp_min(torch.finfo(norms.dtype).tiny),
                          torch.zeros_like(norms))
    return descent * factors


def task_auxiliary_loss(coder: SparseCoder, pre_activations: Tensor, dead: Tensor,
                        aux_k: int, gradient: Tensor) -> Tensor:
    """The auxiliary loss on dead features when the loss is taken at a model's output.

    The dead features are selected as in :func:`compute_loss` and decoded
    without the decoder bias, and the result is fitted to
    :func:`descent_target` of the task loss's gradient by the mean squared error
    over all tokens and dimensions.

    Args:
        coder: the coder.
        pre_activations: ``(tokens, d_latent)``, encoder output for the step.
        dead: ``(d_latent,)`` boolean, from the tracker, read before its update.
        aux_k: dead features used per token.
        gradient: ``(tokens, d_out)``, the task loss's gradient with respect to
            the reconstruction, one row per token in the order of
            ``pre_activations``.

    Returns:
        A scalar, unweighted. Zero when nothing is dead.
    """
    selected = auxiliary_latents(pre_activations, dead, aux_k)
    if selected is None:
        return torch.zeros((), device=pre_activations.device)

    prediction = coder.decode_centred(selected).float()
    return torch.nn.functional.mse_loss(prediction, descent_target(gradient))


def compute_loss(coder: SparseCoder, x: Tensor, target: Tensor,
                 coeff: float, tracker: "DeadFeatureTracker | None" = None,
                 aux_coeff: float = 0.0, aux_k: int = 0,
                 ) -> tuple[Tensor, dict[str, float]]:
    """One step's loss, with everything worth logging alongside it.

    Args:
        coder: the coder.
        x: ``(tokens, d_in)``, what it reads.
        target: ``(tokens, d_out)``, what it should produce. The same tensor as
            ``x`` when the coder reproduces its own input.
        coeff: weight on the sparsity penalty. Unused under topk, where
            sparsity is enforced rather than encouraged.
        tracker: updated with this batch's features if given. Passed in rather
            than fed separately because the caller would otherwise have to run
            the encoder a second time to see them, which is about a sixth of
            the step's arithmetic.

            Also what the auxiliary loss reads to find the dead features, so
            without it there is no auxiliary loss however it is configured.
        aux_coeff: weight on the auxiliary loss. Zero, the default, skips it
            entirely rather than multiplying it out, so a run without it costs
            nothing and is the run it was before this existed.
        aux_k: dead features the auxiliary loss uses per token.

    Returns:
        ``(loss, metrics)``. The loss carries gradients; the metrics are plain
        floats, detached, ready to log.

    The auxiliary term, when on: the dead features are asked to reconstruct the
    error the live ones left behind. A dead feature otherwise receives no
    gradient at all, since it is not selected and so does not appear in the
    reconstruction, and nothing in the loss refers to it. Giving it the residual
    to explain is the one way to make it a function of something.

    It decodes without the decoder's bias. The residual is a difference between
    two quantities in the output space, so the constant part has already
    cancelled out of it, and adding the bias back would ask the dead features
    to undo it.

    The residual it is fitted to is detached. The term is there to move the dead
    features, not to give the live ones a second, differently weighted
    reconstruction objective.
    """
    use_aux = aux_coeff > 0.0 and aux_k > 0 and tracker is not None
    if use_aux:
        reconstruction, latents, pre_activations = coder(x, return_pre_activations=True)
    else:
        reconstruction, latents = coder(x)

    # Read before the update, so "dead" means dead going into this batch rather
    # than dead after it, and a feature is not asked to explain an error it has
    # just been given a chance at.
    dead = tracker.dead_mask.clone() if use_aux else None

    if tracker is not None:
        tracker.update(latents)

    mse = torch.nn.functional.mse_loss(reconstruction, target)

    if coder.sparsity == "l1":
        # Weighted by dictionary vector length, so the penalty measures the size
        # of the contribution a feature makes rather than a number the decoder
        # is free to rescale. With normalisation on the weights are one. Not
        # decoder_norms(), which is detached for reporting; the penalty has to
        # be able to push back on a vector growing.
        #
        # Averaged over the dictionary, not summed over it. The reconstruction
        # term is a mean over elements and does not grow with width, so a summed
        # penalty would grow with dictionary size and the coefficient between
        # them would mean a different amount of pressure at every width and
        # expansion factor. Both terms are per-unit quantities here, so one
        # coefficient means the same thing on either model pair.
        penalty = (latents * coder.decoder.weight.norm(dim=0)).mean(dim=-1).mean()
        loss = mse + coeff * penalty
    else:
        penalty = torch.zeros((), device=x.device)
        loss = mse

    aux = torch.zeros((), device=x.device)
    if use_aux:
        error = (target - reconstruction).detach()
        selected = auxiliary_latents(pre_activations, dead, aux_k)
        if selected is not None:
            aux = torch.nn.functional.mse_loss(coder.decode_centred(selected), error)
            loss = loss + aux_coeff * aux

    with torch.no_grad():
        residual = target - reconstruction
        variance = target.var(dim=0).sum()
        explained = 1.0 - (residual.var(dim=0).sum() / variance) if variance > 0 else 0.0

        metrics = {
            "loss": float(loss),
            "mse": float(mse),
            "sparsity_penalty": float(penalty),
            "aux_loss": float(aux),
            "l0": float((latents > 0).float().sum(dim=-1).mean()),
            "explained_variance": float(explained),
        }
    return loss, metrics


# ----------------------------------------------------------------------
# construction from configuration
# ----------------------------------------------------------------------

def build_coder(cfg, d_in: int, d_out: int,
                b_pre_init: Tensor | None = None,
                b_d_init: Tensor | None = None,
                ) -> tuple[SparseCoder, DeadFeatureTracker]:
    """A coder and its tracker, sized and centred from what the stream produces.

    Widths are arguments rather than settings. A coder built at a width the
    model does not produce would fail at the first batch, and a coder built at
    the wrong one of two widths would not fail at all.

    The centring terms are arguments for the same reason. They are properties
    of the activations at this depth in this model, measured by the stream, and
    nothing in the configuration could state them correctly.
    """
    sparsity = cfg.coder.sparsity
    k = sparsity.k
    if sparsity.mode == "topk" and k is None:
        k = max(1, round(sparsity.k_frac * d_in))
    coder = SparseCoder(
        d_in=d_in,
        d_out=d_out,
        expansion=cfg.coder.expansion,
        sparsity=cfg.coder.sparsity.mode,
        k=k,
        normalize_decoder=cfg.coder.sparsity.normalize_decoder,
        tie_init=cfg.coder.tie_decoder_init,
        b_pre_init=b_pre_init,
        b_d_init=b_d_init,
    )

    tracker = DeadFeatureTracker(coder.d_latent, cfg.coder.dead_features.track_window)

    log.info("coder %d -> %d latents -> %d, %s sparsity",
             d_in, coder.d_latent, d_out, coder.sparsity)
    return coder, tracker