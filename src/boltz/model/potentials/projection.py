"""Constraint construction and sweeps for the physical-validity projection.

Three constraint families, each built from the featurised query and applied to the
denoised coordinates during sampling:

- **van der Waals overlap** between atoms of different chains
  (``build_vdw_projection_context``, ``apply_vdw_projection_step``);
- **ligand distance geometry** -- bond, angle and internal non-bonded distances inside
  their RDKit bounds -- together with **planarity** of aromatic rings and planar double
  bonds (``build_ligand_distance_geometry_projection_args``, ``build_planar_groups``,
  ``apply_ligand_distance_geometry_projection_step``);
- **chirality**, part of the projection by default (``build_chirality_projection_args``,
  ``_chirality_single_sweep``).

Every sweep has the same shape: compute each constraint's violation, turn it into a
per-atom displacement, accumulate displacements on shared atoms with ``index_add_``, then
clamp each atom's **total** displacement. A constraint that is satisfied contributes
exactly zero, so a compliant structure comes back bitwise unchanged -- which is what makes
the feature reproducible.

Each family acts only on the tail of sampling, gated on
``steering_t <= projection_start_t`` with ``steering_t = 1 - step_idx / num_sampling_steps``
(so ``steering_t`` falls from 1 to 0 and small values are late). The settings live in
``sample_projection.ProjectionSchedules``; ``--physical_validity_config FILE``
overrides them. With very few sampling steps the
smallest ``steering_t`` can still exceed the configured start, in which case the projection
never runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Optional, Tuple

import torch

from boltz.data import const

if TYPE_CHECKING:
    from boltz.model.potentials.sample_projection import VdwProjectionSchedule

Tensor = torch.Tensor

_GEOMETRY_EPS = 1e-8


def build_vdw_overlap_projection_args(
    feats: Mapping[str, Any],
    buffer: float,
) -> Tuple[Tensor, Tuple[Tensor, Tensor, Optional[Tensor]]]:
    """Feat-derived VDW overlap pair list and flat-bottom distance arguments.

    Used by the small-system branch of ``build_vdw_projection_context``. Returns
    ``(pair_index, (k, lower_bounds, upper_bounds))``.
    """
    atom_chain_id = (
        torch.bmm(
            feats["atom_to_token"].float(), feats["asym_id"].unsqueeze(-1).float()
        )
        .squeeze(-1)
        .long()
    )[0]
    atom_pad_mask = feats["atom_pad_mask"][0].bool()
    chain_sizes = torch.bincount(atom_chain_id[atom_pad_mask])
    single_ion_mask = (chain_sizes > 1)[atom_chain_id]

    vdw_radii = torch.zeros(
        const.num_elements, dtype=torch.float32, device=atom_chain_id.device
    )
    vdw_radii[1:119] = torch.tensor(
        const.vdw_radii, dtype=torch.float32, device=atom_chain_id.device
    )
    atom_vdw_radii = (
        feats["ref_element"].float() @ vdw_radii.unsqueeze(-1)
    ).squeeze(-1)[0]

    pair_index = torch.triu_indices(
        atom_chain_id.shape[0],
        atom_chain_id.shape[0],
        1,
        device=atom_chain_id.device,
    )

    # `atom_pad_mask[pair_index]` would build a (2, P) bool temporary before
    # reducing it; indexing each row separately halves that peak, which matters
    # because P is N(N-1)/2 here.
    pair_pad_mask = atom_pad_mask[pair_index[0]] & atom_pad_mask[pair_index[1]]
    pair_ion_mask = single_ion_mask[pair_index[0]] & single_ion_mask[pair_index[1]]

    num_chains = atom_chain_id.max() + 1
    connected_chain_index = feats["connected_chain_index"][0]
    connected_chain_matrix = torch.eye(
        num_chains, device=atom_chain_id.device, dtype=torch.bool
    )
    connected_chain_matrix[connected_chain_index[0], connected_chain_index[1]] = True
    connected_chain_matrix[connected_chain_index[1], connected_chain_index[0]] = True
    connected_chain_mask = connected_chain_matrix[
        atom_chain_id[pair_index[0]], atom_chain_id[pair_index[1]]
    ]

    pair_index = pair_index[:, pair_pad_mask * pair_ion_mask * ~connected_chain_mask]

    lower_bounds = atom_vdw_radii[pair_index].sum(dim=0) * (1.0 - float(buffer))

    return pair_index, lower_bounds


# Largest cell-list grid we will build. The grid is (extent / cutoff)^3 cells; a
# very elongated or sparse system could otherwise ask for a huge lookup table.
# Growing the cell size past the cutoff keeps the neighbour search correct (each
# cell simply holds more atoms) while bounding the table.
_MAX_CELLS = 1 << 22

# Below this many candidate pairs, enumerate them densely once per sample and
# reuse that set. The cell list wins asymptotically but carries a fixed cost
# (sort, unique, slot table, chunk loop, final argsort) that dominates on small
# systems, where the dense set is cheap enough to build outright. Both paths
# feed the same downstream
# selection and both contain every violating pair, so which one runs cannot
# change the projected coordinates; it only changes how they are reached.
_DENSE_PAIR_LIMIT = 8_000_000


@dataclass(frozen=True)
class VdwProjectionContext:
    """Per-atom inputs for building the VDW pair set on demand.

    Enumerating the pair set densely means ``N(N-1)/2`` pairs before any masking,
    so the index tensor and its mask temporaries both grow as O(N^2). On a large
    complex that dominates the memory of the whole sampler, and the surviving
    inter-chain pairs would stay resident for the entire trajectory even though
    only the ``projection_max_pairs`` deepest penetrations are ever acted on.

    This context stores the O(N) per-atom quantities instead. The pair set is
    rebuilt from the current coordinates at each sweep by ``vdw_neighbor_pairs``.

    Doing so is *exact*, not an approximation: a pair contributes only when
    ``penetration = lower_bound_ij - d_ij > 0``, and
    ``lower_bound_ij = (r_i + r_j) * (1 - buffer) <= cutoff``, so every pair that
    could ever contribute has ``d_ij < cutoff`` and is in the neighbour list.
    Pairs beyond the cutoff are dropped only because they are provably inert.
    """

    atom_vdw_radii: Tensor
    atom_chain_id: Tensor
    valid_mask: Tensor
    connected_chain_matrix: Tensor
    buffer: float
    cutoff: float
    # Small systems: the fully masked pair set, built once per sample. None on
    # large systems, where pairs are found per sweep instead.
    static_pair_index: Optional[Tensor] = None
    static_lower_bounds: Optional[Tensor] = None


def build_vdw_projection_context(
    feats: Mapping[str, Any],
    buffer: float,
) -> VdwProjectionContext:
    """O(N) per-atom context; the same geometry as ``build_vdw_overlap_projection_args``.

    Derives exactly the quantities that helper derives (chain ids, pad and
    single-ion masks, per-atom vdW radii, the connected-chain matrix) and stops
    before enumerating pairs.
    """
    atom_chain_id = (
        torch.bmm(
            feats["atom_to_token"].float(), feats["asym_id"].unsqueeze(-1).float()
        )
        .squeeze(-1)
        .long()
    )[0]
    atom_pad_mask = feats["atom_pad_mask"][0].bool()
    chain_sizes = torch.bincount(atom_chain_id[atom_pad_mask])
    single_ion_mask = (chain_sizes > 1)[atom_chain_id]

    vdw_radii = torch.zeros(
        const.num_elements, dtype=torch.float32, device=atom_chain_id.device
    )
    vdw_radii[1:119] = torch.tensor(
        const.vdw_radii, dtype=torch.float32, device=atom_chain_id.device
    )
    atom_vdw_radii = (
        feats["ref_element"].float() @ vdw_radii.unsqueeze(-1)
    ).squeeze(-1)[0]

    num_chains = int(atom_chain_id.max().item()) + 1
    connected_chain_index = feats["connected_chain_index"][0]
    connected_chain_matrix = torch.eye(
        num_chains, device=atom_chain_id.device, dtype=torch.bool
    )
    connected_chain_matrix[connected_chain_index[0], connected_chain_index[1]] = True
    connected_chain_matrix[connected_chain_index[1], connected_chain_index[0]] = True

    valid_mask = atom_pad_mask & single_ion_mask
    if bool(valid_mask.any()):
        max_radius = float(atom_vdw_radii[valid_mask].max().item())
    else:
        max_radius = 0.0
    cutoff = 2.0 * max_radius * (1.0 - float(buffer))

    n_atoms = atom_chain_id.shape[0]
    static_pair_index = None
    static_lower_bounds = None
    if n_atoms * (n_atoms - 1) // 2 <= _DENSE_PAIR_LIMIT:
        static_pair_index, static_lower_bounds = build_vdw_overlap_projection_args(
            feats, buffer
        )

    return VdwProjectionContext(
        atom_vdw_radii=atom_vdw_radii,
        atom_chain_id=atom_chain_id,
        valid_mask=valid_mask,
        connected_chain_matrix=connected_chain_matrix,
        buffer=float(buffer),
        cutoff=cutoff,
        static_pair_index=static_pair_index,
        static_lower_bounds=static_lower_bounds,
    )


def vdw_neighbor_pairs(
    coords: Tensor,
    ctx: VdwProjectionContext,
) -> Tuple[Tensor, Tensor]:
    """Pairs within ``ctx.cutoff`` of one another, for a single ``(N, 3)`` frame.

    Returns ``(pair_index (2, M), lower_bounds (M,))`` with the same masking rules
    the dense builder applies: pad-valid, non-single-ion, and not within the same
    or a covalently connected chain.

    Pairs are emitted in ascending ``i * N + j`` order, i.e. the order
    ``torch.triu_indices`` would produce. Selection and accumulation downstream
    therefore see candidates in the same relative order as the dense path, so
    ``topk`` tie-breaking and ``index_add_`` summation match.

    Peak memory is O(chunk), never O(N^2).

    On small systems the context carries a pre-built dense pair set and that is
    returned instead; see ``_DENSE_PAIR_LIMIT``.
    """
    if ctx.static_pair_index is not None and ctx.static_lower_bounds is not None:
        return (
            ctx.static_pair_index.to(device=coords.device),
            ctx.static_lower_bounds.to(device=coords.device, dtype=coords.dtype),
        )

    device = coords.device
    n_atoms = coords.shape[0]
    empty = (
        torch.zeros((2, 0), dtype=torch.long, device=device),
        torch.zeros(0, dtype=coords.dtype, device=device),
    )
    if n_atoms < 2 or ctx.cutoff <= 0.0:
        return empty

    idx_valid = torch.nonzero(ctx.valid_mask, as_tuple=False).flatten()
    if idx_valid.numel() < 2:
        return empty

    xyz = coords[idx_valid].float()
    chains = ctx.atom_chain_id[idx_valid]

    # Cell size >= cutoff, grown if the grid would be too large to tabulate.
    lo = xyz.min(dim=0).values
    extent = (xyz.max(dim=0).values - lo).clamp_min(ctx.cutoff)
    cell_size = ctx.cutoff
    while True:
        dims = torch.floor(extent / cell_size).long() + 1
        if int(dims.prod().item()) <= _MAX_CELLS:
            break
        cell_size *= 2.0

    cell = torch.floor((xyz - lo) / cell_size).long()
    nx, ny, nz = (int(d) for d in dims)
    cell = cell.clamp_min(0)
    cell[:, 0] = cell[:, 0].clamp_max(nx - 1)
    cell[:, 1] = cell[:, 1].clamp_max(ny - 1)
    cell[:, 2] = cell[:, 2].clamp_max(nz - 1)
    flat = (cell[:, 0] * ny + cell[:, 1]) * nz + cell[:, 2]

    order = torch.argsort(flat)
    flat_sorted = flat[order]
    uniq, counts = torch.unique_consecutive(flat_sorted, return_counts=True)
    starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])

    n_cells = nx * ny * nz
    slot_of_cell = torch.full((n_cells + 1,), -1, dtype=torch.long, device=device)
    slot_of_cell[uniq] = torch.arange(uniq.numel(), device=device)

    offsets = torch.tensor(
        [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
        dtype=torch.long,
        device=device,
    )

    cut2 = ctx.cutoff * ctx.cutoff
    occupancy = int(counts.max().item())
    per_atom = max(1, 27 * occupancy)
    chunk = max(1, min(idx_valid.numel(), (1 << 22) // per_atom))

    out_i: list[Tensor] = []
    out_j: list[Tensor] = []
    for lo_a in range(0, idx_valid.numel(), chunk):
        hi_a = min(lo_a + chunk, idx_valid.numel())
        a = torch.arange(lo_a, hi_a, device=device)
        base = cell[a]
        neigh = base.unsqueeze(1) + offsets.unsqueeze(0)
        in_range = (
            (neigh >= 0).all(-1)
            & (neigh[..., 0] < nx)
            & (neigh[..., 1] < ny)
            & (neigh[..., 2] < nz)
        )
        nflat = (neigh[..., 0] * ny + neigh[..., 1]) * nz + neigh[..., 2]
        nflat = torch.where(in_range, nflat, torch.full_like(nflat, n_cells))
        slots = slot_of_cell[nflat]

        has = slots >= 0
        if not bool(has.any()):
            continue
        s_ok = slots[has]
        cnt = counts[s_ok]
        st = starts[s_ok]
        row = has.nonzero(as_tuple=False)[:, 0]

        total = int(cnt.sum().item())
        if total == 0:
            continue
        rep = torch.repeat_interleave(torch.arange(cnt.numel(), device=device), cnt)
        within = torch.arange(total, device=device) - torch.repeat_interleave(
            cnt.cumsum(0) - cnt, cnt
        )
        b = order[st[rep] + within]
        a_exp = a[row[rep]]

        keep = (
            (a_exp < b)
            & (chains[a_exp] != chains[b])
            & ~ctx.connected_chain_matrix[chains[a_exp], chains[b]]
        )
        if not bool(keep.any()):
            continue
        ai, bj = a_exp[keep], b[keep]
        d2 = (xyz[ai] - xyz[bj]).pow(2).sum(-1)
        near = d2 <= cut2
        if not bool(near.any()):
            continue
        out_i.append(ai[near])
        out_j.append(bj[near])

    if not out_i:
        return empty

    gi = idx_valid[torch.cat(out_i)]
    gj = idx_valid[torch.cat(out_j)]
    # Match torch.triu_indices ordering so downstream selection is order-identical.
    rank = gi * n_atoms + gj
    perm = torch.argsort(rank)
    gi, gj = gi[perm], gj[perm]

    pair_index = torch.stack([gi, gj])
    lower_bounds = (
        ctx.atom_vdw_radii[gi] + ctx.atom_vdw_radii[gj]
    ) * (1.0 - ctx.buffer)
    return pair_index, lower_bounds.to(coords.dtype)


def build_ligand_distance_geometry_projection_args(
    feats: Mapping[str, Any],
    bond_buffer: float,
    angle_buffer: float,
    clash_buffer: float,
) -> Tuple[Tensor, Tuple[Tensor, Tensor, Tensor], dict[str, Tensor]]:
    """Feat-derived ligand internal distance-geometry pair list and bounds.

    Bounds come from the RDKit distance-geometry bounds matrix, widened per pair type:

      - bond-only pairs (1-2):     ``[lower*(1-bond_buffer),  upper*(1+bond_buffer)]``
      - angle-only pairs (1-3):    ``[lower*(1-angle_buffer), upper*(1+angle_buffer)]``
      - bond AND angle (rare):     uses ``min(bond_buffer, angle_buffer)`` on both sides
      - internal-clash pairs (>=1-4): ``[lower*(1-clash_buffer), +inf)``  (lower-only)

    The featurizer flattens ``rdkit_bounds_constraints`` into top-level batched
    keys (see ``process_residue_constraint_features``), so we read those rather
    than the pre-featurization nested dict. Indices are already shape
    ``(B, 2, P)`` with the first dim being the batch we slice off.
    """
    pair_index = feats["rdkit_bounds_index"][0].long()
    bond_mask = feats["rdkit_bounds_bond_mask"][0].bool()
    angle_mask = feats["rdkit_bounds_angle_mask"][0].bool()

    lower = feats["rdkit_lower_bounds"][0].float()
    upper = feats["rdkit_upper_bounds"][0].float()

    lower_eff = lower.clone()
    upper_eff = upper.clone()

    bond_only = bond_mask & ~angle_mask
    angle_only = angle_mask & ~bond_mask
    bond_and_angle = bond_mask & angle_mask
    internal_clash_mask = ~(bond_mask | angle_mask)

    lower_eff[bond_only] = lower[bond_only] * (1.0 - float(bond_buffer))
    upper_eff[bond_only] = upper[bond_only] * (1.0 + float(bond_buffer))

    lower_eff[angle_only] = lower[angle_only] * (1.0 - float(angle_buffer))
    upper_eff[angle_only] = upper[angle_only] * (1.0 + float(angle_buffer))

    if bool(bond_and_angle.any().item()):
        shared_buffer = min(float(bond_buffer), float(angle_buffer))
        lower_eff[bond_and_angle] = lower[bond_and_angle] * (1.0 - shared_buffer)
        upper_eff[bond_and_angle] = upper[bond_and_angle] * (1.0 + shared_buffer)

    lower_eff[internal_clash_mask] = lower[internal_clash_mask] * (
        1.0 - float(clash_buffer)
    )
    upper_eff[internal_clash_mask] = torch.full_like(
        upper_eff[internal_clash_mask], float("inf")
    )

    k = torch.ones_like(lower_eff)

    masks = {
        "bond_mask": bond_mask,
        "angle_mask": angle_mask,
        "internal_clash_mask": internal_clash_mask,
    }

    return pair_index, (k, lower_eff, upper_eff), masks

def _vdw_single_sweep(
    coords: Tensor,
    ctx: VdwProjectionContext,
    projection_max_pairs: int,
    alpha: float,
    geometry_eps: float,
    projection_max_atom_disp: float,
) -> Tensor:
    """One sweep: top violated pairs by penetration, accumulated symmetric separation.

    Mutates ``coords`` in place; caller must pass a tensor that may be updated
    (``apply_vdw_projection_step`` uses a single clone before calling this).

    The candidate pairs are rebuilt from the current coordinates for each batch
    element on every sweep, rather than reusing one fixed set for the whole
    trajectory. That is required for exactness, not just economy: a sweep moves
    each atom by up to ``projection_max_atom_disp``, so a pair can enter contact
    between sweeps and must be reconsidered. See ``VdwProjectionContext``.
    """
    out = coords
    b_dim, n_atom, _ = out.shape

    for b in range(b_dim):
        c = out[b]
        pair_index, lower_bounds = vdw_neighbor_pairs(c, ctx)
        if pair_index.shape[1] == 0:
            continue
        i_all = pair_index[0]
        j_all = pair_index[1]
        pos_i = c[i_all]
        pos_j = c[j_all]
        d = torch.linalg.norm(pos_i - pos_j, dim=-1)
        penetration = torch.clamp(lower_bounds - d, min=0.0)
        viol = penetration > 0
        if not viol.any():
            continue
        idx_v = torch.nonzero(viol, as_tuple=False).flatten()
        pen_v = penetration[idx_v]
        cap = min(projection_max_pairs, idx_v.numel())
        top_local = torch.topk(pen_v, k=cap, largest=True).indices
        pair_slots = idx_v[top_local]

        sel_i = i_all[pair_slots]
        sel_j = j_all[pair_slots]
        r_ij = c[sel_i] - c[sel_j]
        dist = torch.linalg.norm(r_ij, dim=-1, keepdim=True).clamp_min(geometry_eps)
        dist_scalar = dist.squeeze(-1)
        r_hat = r_ij / dist
        delta = (lower_bounds[pair_slots] - dist_scalar).clamp(min=0.0)
        half_step = 0.5 * alpha * delta.unsqueeze(-1) * r_hat

        delta_coords = torch.zeros_like(c)
        delta_coords.index_add_(0, sel_i, half_step)
        delta_coords.index_add_(0, sel_j, -half_step)
        disp_norm = torch.linalg.norm(
            delta_coords, dim=-1, keepdim=True
        ).clamp_min(geometry_eps)
        scale = torch.clamp(
            float(projection_max_atom_disp) / disp_norm, max=1.0
        )
        delta_coords = delta_coords * scale
        out[b] = c + delta_coords

    return out


def _interval_single_sweep(
    coords: Tensor,
    pair_index: Tensor,
    lower_bounds: Tensor,
    upper_bounds: Tensor,
    alpha: float,
    geometry_eps: float,
    projection_max_atom_disp: float,
) -> Tensor:
    """One sweep over **all** violating lower/upper interval pairs.

    For each violating pair contributes a per-atom force
    ``0.5 * alpha * signed_delta * r_hat``; all forces on the same atom are
    summed, then the per-atom displacement magnitude is clamped to
    ``projection_max_atom_disp``. No top-K filter: keeping every violating
    pair is essential when bond/angle pairs share atoms with many clash pairs,
    because a top-K by ``|signed_delta|`` evicts the (small-magnitude)
    bond/angle forces and leaves bonds breaking under summed clash forces.
    The caller is expected to split pair-types into separate sweeps so the
    summed force on each atom doesn't mix conflicting families.

    If d < lower: push atoms apart.
    If d > upper: pull atoms together.

    Fully batched over the sample dimension, with each pair's separation computed
    once and reused for both the violation test and the force direction. This runs
    on the diffusion hot path -- ``num_sweeps`` x 3 sub-sweeps on every gated step
    -- so any per-sweep work is paid tens of times per sample.

    Non-violating pairs carry ``signed_delta == 0`` and therefore contribute an
    exactly-zero displacement, so dropping the ``viol.any()`` early-out and the
    nonzero() gather does not change the result: a sample with no violations
    still returns ``coords + 0.0``, which is bitwise identical to the input.
    ``lower_bounds``/``upper_bounds`` are expected pre-moved to ``coords``'
    device and dtype by the caller (see ``LigandDistanceGeometryProjectionSamplingState``).
    """
    if pair_index.shape[1] == 0:
        return coords

    i_all = pair_index[0]
    j_all = pair_index[1]

    # (B, P, 3) separations for every pair, computed once and reused for both
    # the violation test and the unit vector.
    r_ij = coords[:, i_all, :] - coords[:, j_all, :]
    d = torch.linalg.norm(r_ij, dim=-1).clamp_min(geometry_eps)          # (B, P)

    # Positive pushes apart, negative pulls together, exactly zero when inside
    # the interval. torch.where avoids the masked scatter the loop version used.
    zero = torch.zeros((), device=coords.device, dtype=coords.dtype)
    signed_delta = torch.where(d < lower_bounds, lower_bounds - d, zero)
    if bool(torch.isfinite(upper_bounds).any()):
        signed_delta = torch.where(d > upper_bounds, upper_bounds - d, signed_delta)

    r_hat = r_ij / d.unsqueeze(-1)
    half_step = (0.5 * float(alpha)) * signed_delta.unsqueeze(-1) * r_hat  # (B, P, 3)

    delta_coords = torch.zeros_like(coords)
    delta_coords.index_add_(1, i_all, half_step)
    delta_coords.index_add_(1, j_all, -half_step)

    disp_norm = torch.linalg.norm(delta_coords, dim=-1, keepdim=True).clamp_min(
        geometry_eps
    )
    scale = torch.clamp(
        float(projection_max_atom_disp) / disp_norm,
        max=1.0,
    )
    return coords + delta_coords * scale


def apply_vdw_projection_step(
    atom_coords_denoised: Tensor,
    feats: Mapping[str, Any],
    steering_t: float,
    geometry_eps: float = _GEOMETRY_EPS,
    schedule: Optional["VdwProjectionSchedule"] = None,
    vdw_context: Optional[VdwProjectionContext] = None,
    atom_pad_mask: Optional[Tensor] = None,  # noqa: ARG001 - API symmetry with the ligand step
) -> Tensor:
    """Push overlapping inter-chain atom pairs apart, on the denoised coordinates.

    Parameters
    ----------
    atom_coords_denoised :
        ``(B, N, 3)`` atom positions (batch * multiplicity).
    feats :
        Feature dict, used only when ``vdw_context`` is omitted.
    steering_t :
        Normalised time ``1 - step_idx / num_sampling_steps``. The caller applies the
        time gate; this function assumes the step is inside the window.
    schedule :
        Settings; defaults to :class:`VdwProjectionSchedule`.
    vdw_context :
        Per-atom context, built once per sample by ``build_vdw_projection_context``.
        The pair set itself is rebuilt per sweep from the live coordinates.
    geometry_eps :
        Minimum distance used for the unit direction.

    Returns the input reference unchanged when there is nothing to do; otherwise a
    single clone that the sweeps update in place.
    """
    from boltz.model.potentials.sample_projection import VdwProjectionSchedule

    sched = schedule if schedule is not None else VdwProjectionSchedule()
    if sched.num_sweeps <= 0:
        return atom_coords_denoised

    ctx = (
        vdw_context
        if vdw_context is not None
        else build_vdw_projection_context(feats, sched.vdw_projection_buffer)
    )
    if ctx.cutoff <= 0.0 or not bool(ctx.valid_mask.any()):
        return atom_coords_denoised

    work = atom_coords_denoised.clone()
    for _ in range(sched.num_sweeps):
        _vdw_single_sweep(
            work,
            ctx,
            sched.projection_max_pairs,
            sched.projection_alpha,
            geometry_eps,
            sched.projection_max_atom_disp,
        )
    return work


def build_planar_groups(feats: Mapping[str, Any]) -> tuple[Tensor, ...]:
    """``(K, G)`` atom-index tensors for each planar family present.

    Three families share one geometry -- 5-rings, 6-rings and planar double
    bonds -- but they are distinct chemical constraints, so all three are
    returned. Empty families are dropped so the sweep never sees a zero-width
    group.
    """
    groups: list[Tensor] = []
    for key in ("planar_ring_5_index", "planar_ring_6_index", "planar_bond_index"):
        t = feats.get(key)
        if t is None:
            continue
        t = t[0].long()
        if t.ndim == 2 and t.shape[0] > 0 and t.shape[1] > 0:
            groups.append(t)
    return tuple(groups)


def _planar_single_sweep(
    coords: Tensor,
    groups: tuple[Tensor, ...],
    alpha: float,
    buffer: float,
    geometry_eps: float,
    projection_max_atom_disp: float,
) -> Tensor:
    """Flatten each planar group back to within ``buffer`` of its own best-fit plane.

    The plane is the least-squares plane through the group: centre the group,
    take the least-varying principal axis of its 3x3 covariance as the normal,
    and measure each atom's signed offset along that normal. The normal's sign is
    arbitrary and cancels in ``offset * normal``.

    Flat-bottom, matching the interval sweep: only the excess beyond ``buffer``
    is corrected, so a ring already inside tolerance contributes an exactly-zero
    displacement and compliant structures come back bitwise unchanged.

    Atoms shared between fused rings accumulate through ``index_add_``, exactly
    as an atom shared between pair constraints does.
    """
    if not groups:
        return coords

    delta = torch.zeros_like(coords)
    for idx in groups:
        g = idx.t().contiguous()                       # (G, K)
        pts = coords[:, g, :]                          # (B, G, K, 3)
        centered = pts - pts.mean(dim=2, keepdim=True)
        cov = centered.transpose(-1, -2) @ centered     # (B, G, 3, 3)
        # eigh returns ascending eigenvalues; the first eigenvector spans the
        # least-varying direction, i.e. the plane normal.
        normal = torch.linalg.eigh(cov).eigenvectors[..., 0]         # (B, G, 3)
        offset = (centered * normal.unsqueeze(2)).sum(dim=-1)        # (B, G, K)
        excess = (offset.abs() - float(buffer)).clamp_min(0.0) * torch.sign(offset)
        step = -float(alpha) * excess.unsqueeze(-1) * normal.unsqueeze(2)
        # A perfectly planar group makes cov rank-2; guard the degenerate
        # eigenvector rather than letting a NaN into the trajectory.
        step = torch.nan_to_num(step)
        delta.index_add_(1, g.reshape(-1), step.reshape(step.shape[0], -1, 3))

    disp_norm = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(geometry_eps)
    scale = torch.clamp(
        float(projection_max_atom_disp) / disp_norm, max=1.0
    )
    return coords + delta * scale


# --------------------------------------------------------------------------
# Chirality. Optional (``ligand_distance_geometry.chirality``), off by default:
# with it off nothing below is built or called and the step is unchanged.
# --------------------------------------------------------------------------


def signed_volume(coords: Tensor, quads: Tensor) -> Tensor:
    """Signed volume of each ordered quadruple, ``(B, Q)``.

    ``V = (a - o) . ((b - o) x (c - o))`` over the quad's four columns
    ``(o, a, b, c)``. For ``chiral_atom_index`` those columns are
    ``(n1, n2, n3, centre)``: the three highest-CIP-rank neighbours, then the
    centre. Under that ordering ``sign(V)`` *is* the centre's handedness, and it
    carries the sign of the corresponding improper torsion, so the projection can
    act on ``V`` itself rather than on an angle derived from it. The two agree
    except arbitrarily close to planarity, where both are ill-conditioned and
    ``V -> 0``; those centres are dropped at build time.
    """
    o, a, b, c = (coords[..., quads[:, k], :] for k in range(4))
    return ((a - o) * torch.cross(b - o, c - o, dim=-1)).sum(-1)


def _signed_volume_grads(coords: Tensor, quads: Tensor) -> Tensor:
    """Analytic ``dV/dx`` for the four atoms of each quadruple, ``(B, Q, 4, 3)``.

    Columns match ``quads``'. Written out rather than taken from autograd
    because the sampler runs under ``torch.no_grad``.
    """
    o, a, b, c = (coords[..., quads[:, k], :] for k in range(4))
    ga = torch.cross(b - o, c - o, dim=-1)
    gb = torch.cross(c - o, a - o, dim=-1)
    gc = torch.cross(a - o, b - o, dim=-1)
    return torch.stack([-(ga + gb + gc), ga, gb, gc], dim=-2)


def build_chirality_projection_args(
    feats: Mapping[str, Any],
    chiral_margin: float,
    geometry_eps: float = _GEOMETRY_EPS,
) -> Optional[Tuple[Tensor, Tensor, Tensor]]:
    """``(quads (Q, 4), target_sign (Q,), v_min (Q,))``, or ``None`` if there is nothing to fix.

    The centres come from the run's own ``chiral_atom_constraints``: CIP-ordered
    quadruples with their ``is_r`` handedness labels, restricted to
    ``is_reference`` so each centre is represented once. Each centre also carries up
    to three redundant permutations, which are dropped: they encode the same
    handedness, and four constraints per centre accumulating through
    ``index_add_`` would give it four times the pull of every other family.

    ``target_sign`` is ``+1`` for an R centre and ``-1`` for an S one, which under
    the ordering above is the sign ``V`` must take. ``v_min = chiral_margin *
    |V_ref|`` is a flat-bottom floor taken from the reference conformer, so the
    margin is per-centre and scale-aware; only the magnitude of ``V_ref`` is
    read, which no augmentation of ``ref_pos`` can change. A centre whose
    reference volume is degenerate is planar, has no handedness to enforce, and
    is dropped.
    """
    idx = feats.get("chiral_atom_index")
    if idx is None:
        return None
    idx = idx[0].long()                                       # (4, Q_all)
    if idx.ndim != 2 or idx.shape[1] == 0:
        return None

    ref_mask = feats["chiral_reference_mask"][0].bool()
    quads = idx[:, ref_mask].t().contiguous()                 # (Q, 4)
    if quads.shape[0] == 0:
        return None
    is_r = feats["chiral_atom_orientations"][0].bool()[ref_mask]
    target_sign = torch.where(
        is_r,
        torch.ones((), dtype=torch.float32, device=quads.device),
        -torch.ones((), dtype=torch.float32, device=quads.device),
    )

    v_ref = signed_volume(feats["ref_pos"][0].float().unsqueeze(0), quads)[0].abs()
    keep = v_ref > geometry_eps
    # Printed, not logged, because the dangerous failure here is silence: a
    # featurisation that yielded no centre would leave the term switched on and
    # doing nothing, and the run would look like a chirality run. The CLI
    # configures no logging handler, so an info() record goes nowhere. One line
    # per prediction.
    print(
        f"chirality: {int(keep.sum())} centre(s) taken, "
        f"{int((~keep).sum())} dropped as degenerate"
    )
    if not bool(keep.any()):
        return None
    return quads[keep], target_sign[keep], float(chiral_margin) * v_ref[keep]


def _chirality_single_sweep(
    coords: Tensor,
    quads: Tensor,
    target_sign: Tensor,
    v_min: Tensor,
    alpha: float,
    geometry_eps: float,
    projection_max_atom_disp: float,
    latch: dict,
) -> Tensor:
    """One clamped Newton step per inverted centre, onto ``sign*V >= v_min``.

    A centre is touched only when its handedness is **wrong** (``sign*V < 0``).
    Handedness is a sign, so a correctly handed centre is left alone
    however compressed it is -- unlike the interval sweeps, this one has no
    opinion about how a compliant centre is shaped.

    Once a centre enters it stays latched until it reaches ``v_min``, so a
    just-flipped centre is carried clear of the sign boundary rather than
    dropped on it and pulled straight back by the next sampler blend. The latch
    is per sample and lives in ``latch``, one dict per ``sample()`` call, so it
    cannot leak between structures.

    Volumes and gradients are computed in float32 (a no-op when ``coords``
    already is): under autocast the coordinates can arrive in bf16, whose three
    significant digits are not enough to decide ``sign*V < v_min`` without
    chattering. Displacements accumulate with ``index_add_`` and the per-atom
    **total** is clamped afterwards, as in the interval and planar sweeps; an
    atom shared by several centres would otherwise move up to k times the cap.
    """
    x = coords.float()
    sv = target_sign * signed_volume(x, quads)                    # (B, Q)
    prev = latch.get("t")
    if (
        prev is None
        or tuple(prev.shape) != tuple(sv.shape)
        or prev.device != coords.device
    ):
        prev = torch.zeros(sv.shape, dtype=torch.bool, device=coords.device)
    active = prev | (sv < 0)
    violated = active & (sv < v_min)
    if not bool(violated.any()):
        latch["t"] = torch.zeros_like(active)
        return coords

    grads = _signed_volume_grads(x, quads)                        # (B, Q, 4, 3)
    gnorm2 = (grads * grads).sum(dim=(-1, -2)).clamp_min(1e-12)   # (B, Q)
    # ``sign`` is +-1, so the Newton residual ``sign*v_min - V`` is
    # ``sign * (v_min - sign*V)``. The select is what confines the step to
    # violated centres: everything else contributes an exactly-zero
    # displacement, the same contract the interval sweep relies on.
    residual = torch.where(violated, target_sign * (v_min - sv), torch.zeros_like(sv))
    step = (float(alpha) * residual / gnorm2)[..., None, None] * grads

    delta = torch.zeros_like(x)
    delta.index_add_(1, quads.reshape(-1), step.reshape(step.shape[0], -1, 3))
    disp_norm = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(geometry_eps)
    scale = torch.clamp(float(projection_max_atom_disp) / disp_norm, max=1.0)
    out = coords + (delta * scale).to(coords.dtype)

    latch["t"] = active & (target_sign * signed_volume(out.float(), quads) < v_min)
    return out

def split_pairs(
    pair_index: Tensor,
    lower_bounds: Tensor,
    upper_bounds: Tensor,
    bond_or_angle_mask: Tensor,
    *,
    device,
    dtype,
) -> tuple[tuple[Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]]:
    """Split the ligand pair set into (bond+angle) and (internal clash) halves.

    Static for a whole trajectory, so the sample bundle calls this once instead
    of repeating it on every gated diffusion step. Bounds come back already on
    ``device``/``dtype`` because ``_interval_single_sweep`` compares them
    directly against distances computed from the coordinates.
    """
    pair_index = pair_index.to(device=device)
    lower_bounds = lower_bounds.to(device=device, dtype=dtype)
    upper_bounds = upper_bounds.to(device=device, dtype=dtype)
    ba_mask = bond_or_angle_mask.to(device=device).bool()
    cl_mask = ~ba_mask
    return (
        (pair_index[:, ba_mask], lower_bounds[ba_mask], upper_bounds[ba_mask]),
        (pair_index[:, cl_mask], lower_bounds[cl_mask], upper_bounds[cl_mask]),
    )


def apply_ligand_distance_geometry_projection_step(
    atom_coords_denoised: Tensor,
    feats: Mapping[str, Any],  # noqa: ARG001 - API symmetry with the vdW step
    steering_t: float,  # noqa: ARG001 - the caller applies the time gate
    geometry_eps: float = _GEOMETRY_EPS,
    schedule: Optional[Any] = None,
    pair_index: Optional[Tensor] = None,
    lower_bounds: Optional[Tensor] = None,
    upper_bounds: Optional[Tensor] = None,
    pair_split: Optional[tuple] = None,
    planar_groups: Optional[tuple[Tensor, ...]] = None,
    chirality: Optional[Tuple[Tensor, Tensor, Tensor]] = None,
    chiral_latch: Optional[dict] = None,
    atom_pad_mask: Optional[Tensor] = None,  # noqa: ARG001 - API symmetry with the vdW step
) -> Tensor:
    """Project ligand atoms back inside their RDKit-derived bounds, and flatten
    planar groups.

    Fixes:
      - bond length errors  (``d`` outside ``[lower*(1-b), upper*(1+b)]`` for 1-2 pairs)
      - bond angle errors   (``d`` outside ``[lower*(1-a), upper*(1+a)]`` for 1-3 pairs)
      - ligand internal clashes (``d < lower*(1-c)`` for >=1-4 pairs)
      - out-of-plane deviation in aromatic rings and planar double bonds

    With ``schedule.chirality`` on -- the default -- one chirality step runs first,
    before the sweeps (``_chirality_single_sweep``); switched off it costs nothing
    and changes nothing. It goes first on purpose: flipping a centre
    distorts the bonds and angles around it, and the sweeps below then re-seat
    them. They cannot undo the flip, because they only move pairs that violate
    their bounds, and a centre left at ``chiral_margin * |V_ref|`` is clear of
    the sign boundary.

    Per outer iteration of ``schedule.num_sweeps``:

        1. bond+angle sub-sweep  (heals connectivity)
        2. clash sub-sweep       (resolves internal overlaps)
        3. bond+angle sub-sweep  (restores bonds the clash sub-sweep stretched)
        4. planarity sub-sweep

    The "bond/angle -> clash -> bond/angle" sandwich matters: a single mixed sweep sums
    the forces of many clash pairs and a few bond/angle pairs onto the same atom and then
    clamps the magnitude, so clash forces dominate the direction and bonds get stretched
    as a side effect, leaving a large fraction of bonds and clash pairs violated.
    Planarity comes last because the earlier sub-sweeps push atoms along pair directions,
    which can buckle an aromatic ring.

    ``pair_index``/``lower_bounds``/``upper_bounds``, ``pair_split`` and ``planar_groups``
    are built once per sample by ``build_sample_projection_bundle``.
    """
    if schedule is None:
        msg = "ligand distance geometry projection requires a schedule"
        raise ValueError(msg)

    out = atom_coords_denoised
    if chirality is not None:
        quads, target_sign, v_min = chirality
        device = atom_coords_denoised.device
        out = _chirality_single_sweep(
            out,
            quads=quads.to(device=device),
            target_sign=target_sign.to(device=device),
            v_min=v_min.to(device=device),
            alpha=float(schedule.projection_alpha),
            geometry_eps=geometry_eps,
            projection_max_atom_disp=float(schedule.projection_max_atom_disp),
            latch=chiral_latch if chiral_latch is not None else {},
        )

    num_sweeps = int(schedule.num_sweeps)
    if num_sweeps <= 0 or pair_index is None or pair_index.shape[1] == 0:
        return out

    # The bond/angle vs clash split is static for the whole trajectory, so the bundle
    # precomputes it once with ``split_pairs``; doing it here would repeat six boolean
    # mask gathers and three device copies on every gated step.
    if pair_split is None:
        msg = "pair_split is required; build it once with split_pairs()"
        raise ValueError(msg)
    (ba_pair_index, ba_lower, ba_upper), (cl_pair_index, cl_lower, cl_upper) = pair_split

    # The bundle builds the split before the run's dtype is known (coords may be
    # bf16 under autocast), so re-assert device/dtype here. These are no-ops
    # returning self when they already match, unlike the mask gathers above.
    device = atom_coords_denoised.device
    dtype = atom_coords_denoised.dtype
    ba_pair_index = ba_pair_index.to(device=device)
    cl_pair_index = cl_pair_index.to(device=device)
    ba_lower = ba_lower.to(device=device, dtype=dtype)
    ba_upper = ba_upper.to(device=device, dtype=dtype)
    cl_lower = cl_lower.to(device=device, dtype=dtype)
    cl_upper = cl_upper.to(device=device, dtype=dtype)

    alpha = float(schedule.projection_alpha)
    max_disp = float(schedule.projection_max_atom_disp)

    out = out.clone()
    for _ in range(num_sweeps):
        if ba_pair_index.shape[1] > 0:
            out = _interval_single_sweep(
                out,
                pair_index=ba_pair_index,
                lower_bounds=ba_lower,
                upper_bounds=ba_upper,
                alpha=alpha,
                geometry_eps=geometry_eps,
                projection_max_atom_disp=max_disp,
            )
        if cl_pair_index.shape[1] > 0:
            out = _interval_single_sweep(
                out,
                pair_index=cl_pair_index,
                lower_bounds=cl_lower,
                upper_bounds=cl_upper,
                alpha=alpha,
                geometry_eps=geometry_eps,
                projection_max_atom_disp=max_disp,
            )
        if ba_pair_index.shape[1] > 0:
            out = _interval_single_sweep(
                out,
                pair_index=ba_pair_index,
                lower_bounds=ba_lower,
                upper_bounds=ba_upper,
                alpha=alpha,
                geometry_eps=geometry_eps,
                projection_max_atom_disp=max_disp,
            )

        # PL last: the sandwich fixes bond/angle/clash by pushing atoms along
        # pair directions, which can buckle an aromatic ring. Distance-geometry
        # bounds constrain interatomic distances only and so do not by themselves
        # keep a ring planar, which is why the planarity pass runs after the
        # sandwich rather than before it.
        if planar_groups:
            out = _planar_single_sweep(
                out,
                planar_groups,
                alpha=alpha,
                buffer=float(schedule.planar_buffer),
                geometry_eps=geometry_eps,
                projection_max_atom_disp=max_disp,
            )

    return out