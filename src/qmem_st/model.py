"""Variational query prediction and spatially guided reference-memory retrieval.

Internal state-dict attribute names preserve compatibility with the paper's
frozen checkpoints. Public model names use the query/reference vocabulary.
"""
from __future__ import annotations
import copy
import math
import torch
from torch import nn
import torch.nn.functional as F
from ._vae_layers import NetBlock, Translator, Single_Translator as SingleTranslator

def _acts(*, final_identity: bool = False):
    return [nn.LeakyReLU(0.2), nn.Identity() if final_identity else nn.LeakyReLU(0.2)]


class VariationalTranslator(nn.Module):
    """Dual-branch variational translation of continuous gene-expression panels."""

    def __init__(self, rna_dim: int, metabolite_dim: int, hidden_dim: int, latent_dim: int, dropout: float):
        super().__init__()
        self.rna_encoder = NetBlock(2, [rna_dim, hidden_dim, hidden_dim], _acts(), dropout, 0.0)
        self.met_encoder = NetBlock(2, [metabolite_dim, hidden_dim, hidden_dim], _acts(), dropout, 0.0)
        self.rna_decoder = NetBlock(2, [hidden_dim, hidden_dim, rna_dim], _acts(final_identity=True), dropout, 0.0)
        self.met_decoder = NetBlock(2, [hidden_dim, hidden_dim, metabolite_dim], _acts(final_identity=True), dropout, 0.0)
        translator_acts = [nn.LeakyReLU(0.2), nn.LeakyReLU(0.2), nn.LeakyReLU(0.2)]
        self.rna_pretranslator = SingleTranslator(hidden_dim, latent_dim, copy.deepcopy(translator_acts))
        self.met_pretranslator = SingleTranslator(hidden_dim, latent_dim, copy.deepcopy(translator_acts))
        self.translator = Translator(hidden_dim, hidden_dim, latent_dim, copy.deepcopy(translator_acts))
        self.rna_discriminator = NetBlock(1, [hidden_dim, 1], [nn.Sigmoid()], 0.0, 0.0)
        self.met_discriminator = NetBlock(1, [hidden_dim, 1], [nn.Sigmoid()], 0.0, 0.0)

    def pretrain_forward(self, rna: torch.Tensor, met: torch.Tensor, stochastic: bool):
        mode = "train" if stochastic else "test"
        rna_feature = self.rna_encoder(rna)
        met_feature = self.met_encoder(met)
        rna_recon_feature, rna_mu, rna_logvar = self.rna_pretranslator(rna_feature, mode)
        met_recon_feature, met_mu, met_logvar = self.met_pretranslator(met_feature, mode)
        return {
            "rna_recon": self.rna_decoder(rna_recon_feature),
            "met_recon": self.met_decoder(met_recon_feature),
            "rna_mu": rna_mu,
            "rna_logvar": rna_logvar,
            "met_mu": met_mu,
            "met_logvar": met_logvar,
        }

    def joint_forward(self, rna: torch.Tensor, met: torch.Tensor, stochastic: bool):
        mode = "train" if stochastic else "test"
        rna_feature = self.rna_encoder(rna)
        met_feature = self.met_encoder(met)
        if mode == "train":
            r2r, r2m, rna_mu, rna_logvar = self.translator.train_model(rna_feature, "RNA")
            m2r, m2m, met_mu, met_logvar = self.translator.train_model(met_feature, "ATAC")
        else:
            r2r, r2m, rna_mu, rna_logvar = self.translator.test_model(rna_feature, "RNA")
            m2r, m2m, met_mu, met_logvar = self.translator.test_model(met_feature, "ATAC")
        return {
            "rna_feature": rna_feature,
            "met_feature": met_feature,
            "r2r_feature": r2r,
            "r2m_feature": r2m,
            "m2r_feature": m2r,
            "m2m_feature": m2m,
            "r2r": self.rna_decoder(r2r),
            "r2m": self.met_decoder(r2m),
            "m2r": self.rna_decoder(m2r),
            "m2m": self.met_decoder(m2m),
            "rna_mu": rna_mu,
            "rna_logvar": rna_logvar,
            "met_mu": met_mu,
            "met_logvar": met_logvar,
        }

    @torch.no_grad()
    def translate_rna_to_met(self, rna: torch.Tensor):
        feature = self.rna_encoder(rna)
        _, translated, _, _ = self.translator.test_model(feature, "RNA")
        return self.met_decoder(translated)

    @torch.no_grad()
    def translate_met_to_rna(self, met: torch.Tensor):
        feature = self.met_encoder(met)
        translated, _, _, _ = self.translator.test_model(feature, "ATAC")
        return self.rna_decoder(translated)

    def translate_with_state(self, values: torch.Tensor, source_modality: str):
        """Return the deterministic cross-modal state and decoded prediction.

        This is the differentiable counterpart of the two ``translate_*``
        helpers.  It is useful for attaching a downstream conditional adapter
        to an already trained translator without changing its computation.
        ``source_modality`` follows the public panel convention (``A``/``B``).
        """
        if source_modality == "A":
            feature = self.rna_encoder(values)
            _, translated, _, _ = self.translator.test_model(feature, "RNA")
            return translated, self.met_decoder(translated)
        if source_modality == "B":
            feature = self.met_encoder(values)
            translated, _, _, _ = self.translator.test_model(feature, "ATAC")
            return translated, self.rna_decoder(translated)
        raise ValueError("source_modality must be 'A' or 'B'.")


def kl_loss(mu: torch.Tensor, logvar: torch.Tensor):
    return -0.5 * torch.mean(1.0 + logvar - mu.square() - logvar.exp())


class QuerySpatialGraph(nn.Module):
    """Frozen strong translator plus one mean-aggregation GraphSAGE layer."""

    def __init__(self, query_model: nn.Module, latent_dim: int, dropout: float = 0.1,
                 use_graph: bool = True):
        super().__init__()
        self.query_model = query_model
        self.query_model.requires_grad_(False)
        self.query_model.eval()
        self.query_tail_trainable = False
        self.use_graph = bool(use_graph)
        self.updates = nn.ModuleDict({
            panel: nn.Sequential(
                nn.LayerNorm(2 * latent_dim),
                nn.Linear(2 * latent_dim, latent_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(latent_dim, latent_dim),
            ) for panel in ("A", "B")
        })
        # Exact no-change initialisation: decoder(state + 0) == base query.
        for block in self.updates.values():
            nn.init.zeros_(block[-1].weight)
            nn.init.zeros_(block[-1].bias)
        if not self.use_graph:
            self.updates.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.query_model.eval()
        return self

    def unfreeze_tail(self) -> None:
        """Jointly tune spatial adapter, translator, and target decoders only."""
        self.updates.requires_grad_(True)
        self.query_model.translator.requires_grad_(True)
        self.query_model.rna_decoder.requires_grad_(True)
        self.query_model.met_decoder.requires_grad_(True)
        self.query_tail_trainable = True

    def unfreeze_full_query(self) -> None:
        """Tune every module used by cross-panel query translation.

        The modality-specific pre-translators are reconstruction-only modules
        and are not traversed by ``translate_with_state``.  Leaving them frozen
        avoids adding parameters that receive no gradient in this experiment.
        """
        self.updates.requires_grad_(True)
        self.query_model.rna_encoder.requires_grad_(True)
        self.query_model.met_encoder.requires_grad_(True)
        self.query_model.translator.requires_grad_(True)
        self.query_model.rna_decoder.requires_grad_(True)
        self.query_model.met_decoder.requires_grad_(True)
        self.query_tail_trainable = True

    def _decode(self, state: torch.Tensor, target_panel: str) -> torch.Tensor:
        return self.query_model.rna_decoder(state) if target_panel == "A" else self.query_model.met_decoder(state)

    def spatial_state(self, values: torch.Tensor, source_panel: str, neighbours: torch.Tensor,
                      query_gene_fraction: float = 1.0):
        """Return target-semantic query state after within-section aggregation."""
        target_panel = "B" if source_panel == "A" else "A"
        context = torch.enable_grad() if self.query_tail_trainable else torch.no_grad()
        with context:
            state, base = self.query_model.translate_with_state(values, source_panel)
        if not self.use_graph:
            return state, base, base, torch.zeros_like(state)
        neighbour_mean = state if neighbours.shape[1] == 0 else state[neighbours].mean(dim=1)
        delta = self.updates[target_panel](torch.cat([state, neighbour_mean], dim=1))
        spatial_state = state + delta
        prediction = self._decode(spatial_state, target_panel)
        return spatial_state, prediction, base, delta

    def forward(self, values: torch.Tensor, source_panel: str, neighbours: torch.Tensor):
        _, prediction, base, delta = self.spatial_state(values, source_panel, neighbours)
        return prediction, base, delta


class QueryBudgetAdapter(nn.Module):
    """Frozen spatial Query plus a missing-budget-only residual adapter."""

    def __init__(self, query_graph: QuerySpatialGraph, latent_dim: int,
                 panel_dims: dict[str, int], hidden_dim: int = 192,
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.query_graph = query_graph
        self.query_graph.requires_grad_(False)
        self.panel_dims = panel_dims
        self.budget_projection = nn.Sequential(nn.Linear(1, 16), nn.GELU())
        self.body = nn.ModuleDict({
            panel: nn.Sequential(
                nn.LayerNorm(latent_dim + 16),
                nn.Linear(latent_dim + 16, hidden_dim), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(hidden_dim, dim),
            ) for panel, dim in panel_dims.items()
        })
        for block in self.body.values():
            nn.init.zeros_(block[-1].weight); nn.init.zeros_(block[-1].bias)

    def train(self, mode: bool = True):
        super().train(mode); self.query_graph.eval(); return self

    def spatial_state(self, values, source_panel, neighbours, query_gene_fraction=1.0):
        with torch.no_grad():
            state, base, raw_base, graph_delta = self.query_graph.spatial_state(
                values, source_panel, neighbours
            )
        target = "B" if source_panel == "A" else "A"
        fraction = float(query_gene_fraction)
        budget = state.new_full((len(state), 1), fraction)
        correction = self.body[target](
            torch.cat([state, self.budget_projection(budget)], dim=1)
        ) * (1.0 - fraction)
        return state, base + correction, raw_base, correction

    def forward(self, values, source_panel, neighbours, query_gene_fraction=1.0):
        _, prediction, base, correction = self.spatial_state(
            values, source_panel, neighbours, query_gene_fraction
        )
        return prediction, base, correction


class QueryObservationAdapter(nn.Module):
    """Adapt both the retrieval state and expression prediction.

    At initialization both residual heads are zero, so state and prediction
    equal the frozen ``base_adapter``. A frozen decoder difference creates an
    immediate predictive gradient for the latent residual even though the
    direct expression head is initially zero.

    ``spatial_state`` and ``forward`` return
    ``(new_state, prediction, original_raw_base, new_correction)``. The final
    item is this module's ADDITION to the frozen adapter's prediction, not the
    already-fitted adapter's historical correction.
    """

    def __init__(self, base_adapter: nn.Module, panel_dims: Mapping[str, int],
                 latent_dim: int = 128, hidden_dim: int = 192,
                 mask_dim: int = 32, dropout: float = .1,
                 preserve_full_budget: bool = False) -> None:
        super().__init__()
        self.base_adapter = base_adapter
        self.base_adapter.requires_grad_(False)
        self.base_adapter.zero_grad(set_to_none=True)
        self.base_adapter.eval()
        self.panel_dims = {str(k): int(v) for k, v in panel_dims.items()}
        if set(self.panel_dims) != {'A', 'B'} or any(v <= 0 for v in self.panel_dims.values()):
            raise ValueError('panel_dims must contain positive A and B dimensions')
        if latent_dim <= 0 or hidden_dim <= 0 or mask_dim <= 0:
            raise ValueError('Adapter dimensions must be positive')
        if not 0. <= float(dropout) < 1.:
            raise ValueError('dropout must be in [0, 1)')
        if not callable(getattr(base_adapter, 'spatial_state', None)):
            raise TypeError('base_adapter must implement spatial_state')
        self.latent_dim = int(latent_dim)
        self.mask_dim = int(mask_dim)
        self.depth_dim = 16
        self.preserve_full_budget = bool(preserve_full_budget)
        self.mask_encoders = nn.ModuleDict({
            source: nn.Sequential(nn.Linear(n, mask_dim), nn.GELU())
            for source, n in self.panel_dims.items()
        })
        self.depth_encoder = nn.Sequential(nn.Linear(2, self.depth_dim), nn.GELU())
        width = self.latent_dim + self.mask_dim + self.depth_dim
        self.latent_adapters = nn.ModuleDict({
            target: nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden_dim),
                nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, self.latent_dim))
            for target in self.panel_dims
        })
        self.expression_heads = nn.ModuleDict({
            target: nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden_dim),
                nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, n))
            for target, n in self.panel_dims.items()
        })
        for module in list(self.latent_adapters.values()) + list(self.expression_heads.values()):
            nn.init.zeros_(module[-1].weight)
            nn.init.zeros_(module[-1].bias)
        # A plain attribute, not a buffer or parameter: never serialize the
        # currently active patient's mask/depth with model weights.
        self._observation_context = None
        self._decoder_owner()  # Fail early if the frozen prediction path is unavailable.

    def _decoder_owner(self):
        owner = self.base_adapter
        visited = set()
        for _ in range(8):
            if id(owner) in visited: break
            visited.add(id(owner))
            if callable(getattr(owner, '_decode', None)): return owner
            owner = getattr(owner, 'query_graph', None)
            if owner is None: break
        raise TypeError('The frozen adapter must expose a _decode(state, target) through query_graph')

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_adapter.requires_grad_(False)
        self.base_adapter.eval()
        return self

    def trainable_adapter_parameters(self):
        """Parameters of the new modules only, suitable for an optimizer."""
        return tuple(p for name, p in self.named_parameters()
                     if not name.startswith('base_adapter.') and p.requires_grad)

    def set_observation_context(self, source_panel, mask, log_visible_depth):
        """Set explicit measured/unmeasured slots and visible-depth covariate.

        ``mask`` has shape genes, 1-by-genes, or N-by-genes and must be binary.
        ``log_visible_depth`` has shape N or N-by-1. Only the mask can broadcast
        across spots; a spot-specific depth must be supplied for every row.
        Inputs are detached and cloned so later caller mutation cannot alter
        the active context. Construction of the visible-only depth is the
        caller's responsibility and must be audited in the data pipeline.
        """
        source = str(source_panel)
        if source not in self.panel_dims: raise ValueError('Unknown source panel: ' + source)
        mask = torch.as_tensor(mask).detach().clone()
        depth = torch.as_tensor(log_visible_depth).detach().clone()
        if mask.ndim == 1: mask = mask.unsqueeze(0)
        if mask.ndim != 2 or mask.shape[1] != self.panel_dims[source] or mask.shape[0] < 1:
            raise ValueError('Observation mask has an incompatible shape')
        if not torch.isfinite(mask).all() or not ((mask == 0) | (mask == 1)).all():
            raise ValueError('Observation mask must contain finite binary values')
        if depth.ndim == 1: depth = depth.unsqueeze(1)
        if depth.ndim != 2 or depth.shape[1] != 1 or depth.shape[0] < 1:
            raise ValueError('log_visible_depth must have shape N or N-by-1')
        if not torch.isfinite(depth).all(): raise ValueError('Visible depth must be finite')
        if mask.shape[0] not in (1, depth.shape[0]):
            raise ValueError('Mask and visible-depth rows do not match')
        self._observation_context = dict(source=source, mask=mask, log_visible_depth=depth)
        return self

    def clear_observation_context(self):
        self._observation_context = None

    def observation_features(self, values, source_panel, query_gene_fraction=1.):
        """Return learned explicit-mask/depth features for the active batch."""
        source = str(source_panel)
        if source not in self.panel_dims: raise ValueError('Unknown source panel: ' + source)
        if values.ndim != 2 or values.shape[1] != self.panel_dims[source] or len(values) < 1:
            raise ValueError('Query values have an incompatible shape')
        fraction = float(query_gene_fraction)
        if not math.isfinite(fraction) or not 0. < fraction <= 1.:
            raise ValueError('query_gene_fraction must be in (0, 1]')
        context = self._observation_context
        if context is None: raise RuntimeError('Explicit observation context has not been set')
        if context['source'] != source: raise ValueError('Observation context source panel mismatch')
        mask = context['mask']
        depth = context['log_visible_depth']
        if depth.shape[0] != len(values) or mask.shape[0] not in (1, len(values)):
            raise ValueError('Observation context rows do not match the query batch')
        mask = mask.to(device=values.device, dtype=values.dtype)
        depth = depth.to(device=values.device, dtype=values.dtype)
        if mask.shape[0] == 1: mask = mask.expand(len(values), -1)
        rho = depth.new_full((len(values), 1), fraction)
        return torch.cat([self.mask_encoders[source](mask), self.depth_encoder(torch.cat([depth, rho], 1))], 1)

    def spatial_state(self, values, source_panel, neighbours, query_gene_fraction=1.):
        # Validate context BEFORE invoking the frozen backbone. Neither values
        # nor their nonzero pattern is used to guess what was observed.
        context = self.observation_features(values, source_panel, query_gene_fraction)
        source = str(source_panel); target = 'B' if source == 'A' else 'A'
        with torch.no_grad():
            old_state, old_base, raw_base, _ = self.base_adapter.spatial_state(
                values, source, neighbours, query_gene_fraction=query_gene_fraction)
        if old_state.ndim != 2 or old_state.shape != (len(values), self.latent_dim):
            raise ValueError('Frozen query state has an incompatible latent dimension')
        if old_base.shape != (len(values), self.panel_dims[target]):
            raise ValueError('Frozen query prediction has an incompatible shape')
        factor = 1. - float(query_gene_fraction) if self.preserve_full_budget else 1.
        delta_state = self.latent_adapters[target](torch.cat([old_state, context], 1)) * factor
        new_state = old_state + delta_state
        decoder = self._decoder_owner()._decode
        # Frozen weights still differentiate with respect to new_state.
        # Avoid no_grad around this branch: it supplies the first-step latent
        # gradient while the zero-initialized direct head supplies none yet.
        decoded_new = decoder(new_state, target)
        with torch.no_grad(): decoded_old = decoder(old_state, target)
        direct = self.expression_heads[target](torch.cat([new_state, context], 1)) * factor
        correction = decoded_new - decoded_old + direct
        return new_state, old_base + correction, raw_base, correction

    def forward(self, values, source_panel, neighbours, query_gene_fraction=1.):
        return self.spatial_state(values, source_panel, neighbours, query_gene_fraction)


class ReferenceMemory(nn.Module):
    def __init__(self, query_graph: QuerySpatialGraph, panel_dims: dict[str, int], *,
                 latent_dim: int = 128, token_dim: int = 64, hidden_dim: int = 192,
                 heads: int = 4, dropout: float = 0.1,
                 use_cross_section_geometry: bool = False,
                 geometry_weight_init: float = 1.0,
                 geometry_bandwidth_k: int = 16,
                 use_content_attention: bool = True,
                 use_reference_graph: bool = True,
                 direction_specific_attention: bool = False,
                 geometry_candidate_top_k: int = 0,
                 local_centered_memory: bool = False,
                 query_budget_conditioning: bool = False,
                 disable_reference_memory: bool = False,
                 use_latent_readout: bool = True,
                 use_expression_readout: bool = True,
                 reference_self_only: bool = False):
        super().__init__()
        if latent_dim % heads:
            raise ValueError("latent_dim must be divisible by heads")
        self.query_graph = query_graph
        self.query_graph.requires_grad_(False)
        self.query_branch_trainable = False
        self.panel_dims = {k: int(v) for k, v in panel_dims.items()}
        self.latent_dim, self.heads, self.head_dim = latent_dim, heads, latent_dim // heads
        self.use_cross_section_geometry = bool(use_cross_section_geometry)
        self.geometry_bandwidth_k = int(geometry_bandwidth_k)
        self.use_content_attention = bool(use_content_attention)
        self.use_reference_graph = bool(use_reference_graph)
        self.direction_specific_attention = bool(direction_specific_attention)
        self.geometry_candidate_top_k = int(geometry_candidate_top_k)
        self.local_centered_memory = bool(local_centered_memory)
        self.query_budget_conditioning = bool(query_budget_conditioning)
        self.disable_reference_memory = bool(disable_reference_memory)
        self.use_latent_readout = bool(use_latent_readout)
        self.use_expression_readout = bool(use_expression_readout)
        self.reference_self_only = bool(reference_self_only)
        if not (self.use_latent_readout or self.use_expression_readout or self.disable_reference_memory):
            raise ValueError("At least one reference readout must be enabled.")
        self.geometry_log_weight = nn.Parameter(
            torch.tensor(float(geometry_weight_init)).clamp_min(1.0e-6).log(),
            requires_grad=self.use_cross_section_geometry,
        )
        self.reference_encoders = nn.ModuleDict({
            panel: nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden_dim, latent_dim), nn.LayerNorm(latent_dim))
            for panel, dim in self.panel_dims.items()
        })
        self.reference_graph_updates = nn.ModuleDict({
            panel: nn.Sequential(nn.LayerNorm(2 * latent_dim), nn.Linear(2 * latent_dim, latent_dim),
                                 nn.GELU(), nn.Dropout(dropout), nn.Linear(latent_dim, latent_dim))
            for panel in self.panel_dims
        })
        for block in self.reference_graph_updates.values():
            nn.init.zeros_(block[-1].weight); nn.init.zeros_(block[-1].bias)
        if self.local_centered_memory:
            self.reference_local_encoders = nn.ModuleDict({
                panel: nn.Linear(dim, latent_dim, bias=False)
                for panel, dim in self.panel_dims.items()
            })
            for layer in self.reference_local_encoders.values():
                nn.init.zeros_(layer.weight)
        if self.direction_specific_attention:
            self.query_projection = nn.ModuleDict({p: nn.Linear(latent_dim, latent_dim, bias=False) for p in self.panel_dims})
            self.key_projection = nn.ModuleDict({p: nn.Linear(latent_dim, latent_dim, bias=False) for p in self.panel_dims})
            self.value_projection = nn.ModuleDict({p: nn.Linear(latent_dim, latent_dim, bias=False) for p in self.panel_dims})
            self.log_temperature = nn.ParameterDict({p: nn.Parameter(torch.zeros(())) for p in self.panel_dims})
        else:
            self.query_projection = nn.Linear(latent_dim, latent_dim, bias=False)
            self.key_projection = nn.Linear(latent_dim, latent_dim, bias=False)
            self.value_projection = nn.Linear(latent_dim, latent_dim, bias=False)
            self.log_temperature = nn.Parameter(torch.zeros(()))
        self.gene_embeddings = nn.ModuleDict({panel: nn.Embedding(dim, token_dim) for panel, dim in self.panel_dims.items()})
        self.spot_projection = nn.Sequential(nn.LayerNorm(2 * latent_dim), nn.Linear(2 * latent_dim, token_dim), nn.GELU())
        if self.query_budget_conditioning:
            self.query_budget_projection = nn.Linear(1, token_dim, bias=False)
            nn.init.zeros_(self.query_budget_projection.weight)
        self.value_projection_gene = nn.Linear(3, token_dim)
        if self.local_centered_memory:
            self.local_deviation_projection = nn.ModuleDict({
                panel: nn.Linear(1, token_dim, bias=False)
                for panel in self.panel_dims
            })
            for layer in self.local_deviation_projection.values():
                nn.init.zeros_(layer.weight)
        self.decoder = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, hidden_dim), nn.GELU(),
                                     nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.heads_out = nn.ModuleDict({panel: nn.Linear(hidden_dim, 1) for panel in self.panel_dims})
        for head in self.heads_out.values():
            nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)
        if not self.use_reference_graph:
            self.reference_graph_updates.requires_grad_(False)
        if not self.use_latent_readout:
            self.value_projection.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode); self.query_graph.eval(); return self

    def unfreeze_query_tail(self) -> None:
        self.query_graph.unfreeze_tail()
        self.query_branch_trainable = True

    def unfreeze_full_query(self) -> None:
        self.query_graph.unfreeze_full_query()
        self.query_branch_trainable = True

    def _reference_state(self, expression, target_panel, neighbours):
        local_mean = expression if neighbours.shape[1] == 0 else expression[neighbours].mean(dim=1)
        local_deviation = expression - local_mean
        state = self.reference_encoders[target_panel](expression)
        if self.local_centered_memory:
            state = state + self.reference_local_encoders[target_panel](local_deviation)
        if not self.use_reference_graph:
            return state, local_deviation
        mean = state if self.reference_self_only or neighbours.shape[1] == 0 else state[neighbours].mean(dim=1)
        state = state + self.reference_graph_updates[target_panel](torch.cat([state, mean], dim=1))
        return state, local_deviation

    def forward(self, *, query_expression, source_panel, query_neighbours,
                reference_expression, reference_neighbours,
                query_positions=None, reference_positions=None,
                query_gene_fraction: float = 1.0):
        target_panel = "B" if source_panel == "A" else "A"
        context = torch.enable_grad() if self.query_branch_trainable else torch.no_grad()
        with context:
            query_state, base, _, _ = self.query_graph.spatial_state(
                query_expression, source_panel, query_neighbours,
                query_gene_fraction=query_gene_fraction,
            )
        if self.disable_reference_memory:
            # Strict matched Query-only ablation.  Keep the same caller,
            # sections and staged optimisation schedule while making the
            # prediction mathematically independent of the reference.
            nq, nr = query_state.shape[0], reference_expression.shape[0]
            correction = torch.zeros_like(base)
            transport_weights = base.new_full((nq, nr), 1.0 / max(1, nr))
            return base, base, correction, transport_weights
        memory, local_deviation = self._reference_state(
            reference_expression, target_panel, reference_neighbours
        )
        nq, nr = query_state.shape[0], memory.shape[0]
        q_projection = self.query_projection[target_panel] if self.direction_specific_attention else self.query_projection
        k_projection = self.key_projection[target_panel] if self.direction_specific_attention else self.key_projection
        v_projection = self.value_projection[target_panel] if self.direction_specific_attention else self.value_projection
        log_temperature = self.log_temperature[target_panel] if self.direction_specific_attention else self.log_temperature
        q = q_projection(query_state).view(nq, self.heads, self.head_dim)
        k = k_projection(memory).view(nr, self.heads, self.head_dim)
        v = v_projection(memory).view(nr, self.heads, self.head_dim) if self.use_latent_readout else None
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        if self.use_content_attention:
            score = torch.einsum("qhd,rhd->qhr", q, k) / (math.sqrt(self.head_dim) * temperature)
        else:
            score = query_state.new_zeros((nq, self.heads, nr))
        if self.use_cross_section_geometry:
            if query_positions is None or reference_positions is None:
                raise ValueError("Geometry-biased retrieval requires query/reference positions.")
            distance2 = torch.cdist(query_positions, reference_positions).square()
            bandwidth_k = min(max(1, self.geometry_bandwidth_k), distance2.shape[1])
            kth_distance2 = torch.topk(
                distance2, k=bandwidth_k, dim=1, largest=False
            ).values[:, -1]
            # A section-level robust bandwidth avoids allowing isolated query
            # spots to flatten the prior over the complete reference section.
            sigma2 = kth_distance2.median().clamp_min(1.0e-6)
            geometry_log_prior = -distance2 / (2.0 * sigma2)
            geometry_weight = self.geometry_log_weight.exp().clamp(0.0, 20.0)
            score = score + geometry_weight * geometry_log_prior.unsqueeze(1)
            if 0 < self.geometry_candidate_top_k < distance2.shape[1]:
                keep = torch.topk(
                    distance2, k=self.geometry_candidate_top_k,
                    dim=1, largest=False,
                ).indices
                visible = torch.zeros_like(distance2, dtype=torch.bool)
                visible.scatter_(1, keep, True)
                score = score.masked_fill(~visible.unsqueeze(1), -torch.inf)
        attention = torch.softmax(score, dim=-1)
        if self.use_latent_readout:
            retrieved = torch.einsum("qhr,rhd->qhd", attention, v).reshape(nq, self.latent_dim)
        else:
            retrieved = query_state.new_zeros((nq, self.latent_dim))
        # Average the learned heads to transport each measured target gene.
        transport_weights = attention.mean(dim=1)
        transported = (transport_weights @ reference_expression if self.use_expression_readout
                       else torch.zeros_like(base))
        transported_local_deviation = transport_weights @ local_deviation
        spot = self.spot_projection(torch.cat([query_state, retrieved], dim=1)).unsqueeze(1)
        dim = self.panel_dims[target_panel]
        gene = self.gene_embeddings[target_panel].weight.unsqueeze(0)
        evidence = torch.stack([base, transported, transported - base], dim=-1)
        token = spot + gene + self.value_projection_gene(evidence)
        if self.query_budget_conditioning:
            budget = token.new_full((token.shape[0], 1), float(query_gene_fraction))
            token = token + self.query_budget_projection(budget).unsqueeze(1)
        if self.local_centered_memory:
            token = token + self.local_deviation_projection[target_panel](
                transported_local_deviation.unsqueeze(-1)
            )
        correction = self.heads_out[target_panel](self.decoder(token)).squeeze(-1)
        return base + correction, base, correction, transport_weights


class QMemST(ReferenceMemory):
    def __init__(self, query_graph: QueryObservationAdapter, panel_dims, *,
                 train_adapter: bool = False, **memory_kwargs):
        if not isinstance(query_graph, QueryObservationAdapter):
            raise TypeError('query_graph must be a QueryObservationAdapter')
        super().__init__(query_graph, panel_dims, **memory_kwargs)
        self._adapter_trainable = False
        if train_adapter: self.unfreeze_adapter()
        else: self.freeze_adapter()

    def freeze_adapter(self):
        """Use a fixed Query predictor and fixed retrieval state in stage two."""
        self._adapter_trainable = False
        self.query_branch_trainable = False
        self.query_graph.requires_grad_(False)
        self.query_graph.zero_grad(set_to_none=True)
        self.query_graph.eval()
        return self

    def unfreeze_adapter(self):
        """Optional future joint training: unfreeze ONLY the new adapter."""
        self.query_graph.requires_grad_(False)
        for name, parameter in self.query_graph.named_parameters():
            if not name.startswith('base_adapter.'):
                parameter.requires_grad_(True)
        self.query_graph.base_adapter.requires_grad_(False)
        self._adapter_trainable = True
        self.query_branch_trainable = True
        self.query_graph.train(self.training)
        return self

    def unfreeze_query_tail(self):
        raise RuntimeError('Use unfreeze_adapter(); the original query backbone remains frozen')

    def unfreeze_full_query(self):
        raise RuntimeError('Use unfreeze_adapter(); the original query backbone remains frozen')

    def train(self, mode: bool = True):
        super().train(mode)
        # The parent enforces query_graph.eval(). Override that only for an
        # explicitly requested future joint stage, never for default refitting.
        if getattr(self, '_adapter_trainable', False):
            self.query_graph.train(mode)
        else:
            self.query_graph.eval()
        return self

    def forward(self, *, query_expression, source_panel, query_neighbours,
                reference_expression, reference_neighbours, query_mask,
                query_log_depth, query_positions=None, reference_positions=None,
                query_gene_fraction: float = 1.):
        # Clear old context before validating the new one. A failed call must
        # not allow a later spot/patient batch to reuse stale metadata.
        self.query_graph.clear_observation_context()
        try:
            self.query_graph.set_observation_context(source_panel, query_mask, query_log_depth)
            return super().forward(query_expression=query_expression, source_panel=source_panel,
                query_neighbours=query_neighbours, reference_expression=reference_expression,
                reference_neighbours=reference_neighbours, query_positions=query_positions,
                reference_positions=reference_positions, query_gene_fraction=query_gene_fraction)
        finally:
            self.query_graph.clear_observation_context()

def build_model(config):
    """Construct the architecture specified by a release JSON configuration."""
    dims = config['panel_dims']
    latent = config.get('latent_dim', 128)
    hidden = config.get('hidden_dim', 192)
    drop = config.get('dropout', 0.1)
    translator = VariationalTranslator(dims['A'], dims['B'],
        config.get('translator_hidden_dim', 128), latent, drop)
    graph = QuerySpatialGraph(translator, latent, drop)
    adapter = QueryBudgetAdapter(graph, latent, dims, hidden, drop)
    observed = config.get('observation_adapter', True)
    if observed:
        adapter = QueryObservationAdapter(adapter, dims, latent, hidden,
            config.get('mask_dim', 32), drop,
            config.get('preserve_full_budget', False))
    options = dict(latent_dim=latent, token_dim=config.get('token_dim',64),
        hidden_dim=hidden, heads=config.get('heads',4), dropout=drop,
        use_cross_section_geometry=True, geometry_weight_init=1.,
        geometry_bandwidth_k=config.get('geometry_bandwidth_k',16),
        use_content_attention=True, use_reference_graph=True,
        direction_specific_attention=True, query_budget_conditioning=True,
        use_latent_readout=True, use_expression_readout=True)
    options.update(config.get('memory_options', {}))
    if observed:
        return QMemST(adapter, dims, train_adapter=False, **options)
    return ReferenceMemory(adapter, dims, **options)
