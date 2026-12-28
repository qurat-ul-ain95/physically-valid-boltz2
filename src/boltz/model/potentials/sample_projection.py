"""Physical-validity projection: settings, and the per-``sample()`` bundle.

Enabled with ``--physical_validity``. On every diffusion step the denoised structure
``x0`` is projected onto the feasible set before the sampler's Euler update, so the
trajectory stays inside the model's own distribution while the returned structure
satisfies the geometric constraints. Two families of constraints are implemented:

``vdw_overlap``
    Atoms of different chains (single-atom ions and covalently linked chains excluded)
    are pushed apart to ``(1 - vdw_projection_buffer) * (r_i + r_j)``.

``ligand_distance_geometry``
    Ligand bond lengths, bond angles and internal non-bonded distances are pushed into
    the RDKit distance-geometry bounds, and aromatic rings and planar double bonds are
    flattened. Inverted chiral centres are flipped back and wrong-isomer stereo double
    bonds are rotated onto their planar target; set ``chirality`` false to drop both.

Each family has a time gate: it acts on the steps where ``steering_t <= projection_start_t``,
with ``steering_t = 1 - step / num_steps`` running from 1 to 0, i.e. on the tail of
sampling. A family is off when ``projection_start_t <= 0`` or ``num_sweeps <= 0``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Mapping, Optional

import torch
from torch import Tensor

from boltz.model.potentials.projection import (
    _GEOMETRY_EPS,
    VdwProjectionContext,
    apply_ligand_distance_geometry_projection_step,
    apply_vdw_projection_step,
    build_chirality_projection_args,
    build_ligand_distance_geometry_projection_args,
    build_planar_groups,
    build_vdw_projection_context,
    split_pairs,
)


def _from_mapping(cls, raw: Mapping[str, Any]):
    """Build a schedule from a mapping, rejecting unknown keys."""
    allowed = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        msg = (
            f"unknown {cls.__name__} setting(s): {', '.join(unknown)}. "
            f"Valid settings: {', '.join(sorted(allowed))}"
        )
        raise ValueError(msg)
    return cls(**dict(raw))


@dataclass(frozen=True)
class VdwProjectionSchedule:
    """Settings for the van der Waals overlap projection."""

    projection_start_t: float = 0.2
    projection_max_pairs: int = 1_000_000
    projection_alpha: float = 1.0
    num_sweeps: int = 1
    vdw_projection_buffer: float = 0.10
    projection_max_atom_disp: float = 0.9

    @property
    def enabled(self) -> bool:
        return self.projection_start_t > 0.0 and self.num_sweeps > 0

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "VdwProjectionSchedule":
        return _from_mapping(cls, raw)


@dataclass(frozen=True)
class LigandDistanceGeometryProjectionSchedule:
    """Settings for the ligand distance-geometry and planarity projection.

    Each sweep is a "bond/angle -> clash -> bond/angle" sandwich followed by a planarity
    pass (see ``apply_ligand_distance_geometry_projection_step``); ``num_sweeps`` counts
    those sandwiches.

    Each buffer widens the distance-geometry bound it applies to and sits just
    inside the tolerance that bound has to meet (0.25 / 0.25 / 0.2 / 0.25). A
    flat-bottom constraint whose target is the tolerance itself converges onto
    that boundary from the infeasible side, so the target is placed ~1% inside
    it and the constraint ends up strictly satisfied.
    """

    projection_start_t: float = 0.2
    projection_alpha: float = 1.0
    num_sweeps: int = 3

    bond_buffer: float = 0.19
    angle_buffer: float = 0.20
    clash_buffer: float = 0.15
    planar_buffer: float = 0.19

    projection_max_atom_disp: float = 0.2

    # Chirality, part of the projection: one clamped Newton step per inverted centre
    # runs before the sweeps each time the family fires, and ``chiral_margin`` is the
    # flat-bottom floor as a fraction of the centre's reference volume (see
    # ``projection.build_chirality_projection_args``). For the ablation, set
    # ``{"ligand_distance_geometry": {"chirality": false}}`` in a
    # ``--physical_validity_config`` file; with it off the step is unchanged down to the bit.
    chirality: bool = True
    # An inverted centre stays latched until its signed volume is back to the full
    # reference magnitude, not released just past planar, so the denoiser cannot pull it
    # back to a flat (InChI-undefined) geometry.
    chiral_margin: float = 1.0
    # E/Z correction, in the loop: in every ligand-family call (t <= projection_start_t),
    # before the sweeps, a reference stereo double bond of x0 that is the wrong isomer, or
    # more than stereo_planar_tol_deg out of plane, has its smaller side rotated rigidly onto
    # the planar target; the vdW and DG sweeps that follow clear any contact this creates.
    # Runs only when chirality is on.
    stereo_bond_flip: bool = True
    stereo_planar_tol_deg: Optional[float] = 30.0

    @property
    def enabled(self) -> bool:
        return self.projection_start_t > 0.0 and self.num_sweeps > 0

    @classmethod
    def from_mapping(
        cls, raw: Mapping[str, Any]
    ) -> "LigandDistanceGeometryProjectionSchedule":
        return _from_mapping(cls, raw)


@dataclass(frozen=True)
class ProjectionSchedules:
    """One settings block per constraint family.

    JSON shape::

        {"vdw_overlap": {...}, "ligand_distance_geometry": {...}}

    Both blocks are optional; anything omitted keeps its default.
    """

    vdw_overlap: VdwProjectionSchedule = field(default_factory=VdwProjectionSchedule)
    ligand_distance_geometry: LigandDistanceGeometryProjectionSchedule = field(
        default_factory=LigandDistanceGeometryProjectionSchedule
    )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ProjectionSchedules":
        if not isinstance(payload, Mapping):
            msg = f"projection settings must be a mapping, got {type(payload).__name__}"
            raise ValueError(msg)
        unknown = sorted(set(payload) - {"vdw_overlap", "ligand_distance_geometry"})
        if unknown:
            msg = (
                f"unknown projection family/families: {', '.join(unknown)}. "
                "Valid families: ligand_distance_geometry, vdw_overlap"
            )
            raise ValueError(msg)
        return cls(
            vdw_overlap=VdwProjectionSchedule.from_mapping(
                payload.get("vdw_overlap", {})
            ),
            ligand_distance_geometry=LigandDistanceGeometryProjectionSchedule.from_mapping(
                payload.get("ligand_distance_geometry", {})
            ),
        )

    @classmethod
    def from_file(cls, path: Path) -> "ProjectionSchedules":
        """Load settings from JSON. Raises on a missing or malformed file."""
        with Path(path).open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        return cls.from_payload(payload)

    def to_payload(self) -> dict[str, Any]:
        return {
            "vdw_overlap": asdict(self.vdw_overlap),
            "ligand_distance_geometry": asdict(self.ligand_distance_geometry),
        }

    def active_families(self, steering_t: float) -> tuple[bool, bool]:
        """(vdW active, ligand distance geometry active) at this ``steering_t``."""
        return (
            self.vdw_overlap.enabled
            and steering_t <= self.vdw_overlap.projection_start_t,
            self.ligand_distance_geometry.enabled
            and steering_t <= self.ligand_distance_geometry.projection_start_t,
        )


def physical_validity_settings(
    enabled: bool,
    config_path: Optional[Path] = None,
    chirality: bool = False,
) -> Optional[dict[str, Any]]:
    """Settings to hand to the model, or ``None`` when the feature is off.

    Called once by the CLI so a bad config fails before the model is loaded.
    ``chirality`` turns the chirality term on; a config file can set
    ``ligand_distance_geometry.chirality`` instead, and the flag only ever adds
    it, never takes it away.
    """
    if not enabled:
        if config_path is not None:
            msg = "--physical_validity_config given without --physical_validity"
            raise ValueError(msg)
        if chirality:
            msg = "--physical_validity_chirality given without --physical_validity"
            raise ValueError(msg)
        return None
    schedules = (
        ProjectionSchedules()
        if config_path is None
        else ProjectionSchedules.from_file(config_path)
    )
    if chirality and not schedules.ligand_distance_geometry.chirality:
        schedules = replace(
            schedules,
            ligand_distance_geometry=replace(
                schedules.ligand_distance_geometry, chirality=True
            ),
        )
    return schedules.to_payload()


def projection_schedules_from_args(
    projection_args: Optional[Mapping[str, Any]],
) -> Optional[ProjectionSchedules]:
    """Sampler-side counterpart of ``physical_validity_settings``."""
    if not projection_args:
        return None
    return ProjectionSchedules.from_payload(projection_args)


@dataclass(frozen=True)
class VdwProjectionSamplingState:
    """Feature-derived vdW data, constant across steps.

    Holds the O(N) per-atom context rather than a materialised pair list: the candidate
    pairs are rebuilt from the live coordinates at each sweep, which is exact (see
    ``projection.VdwProjectionContext``).
    """

    schedule: VdwProjectionSchedule
    context: VdwProjectionContext


@dataclass(frozen=True)
class LigandDistanceGeometryProjectionSamplingState:
    """Precomputed ligand constraints, constant across steps.

    ``pair_split`` holds the (bond+angle) and (clash) halves already on the run's device
    and dtype, and ``planar_groups`` the atom indices of each planar group; both are
    static for the trajectory, so the per-step apply does no mask rebuilding.
    """

    schedule: LigandDistanceGeometryProjectionSchedule
    pair_index: Tensor
    lower_bounds: Tensor
    upper_bounds: Tensor
    pair_split: Optional[tuple] = None
    planar_groups: tuple[Tensor, ...] = ()
    # (quads, target_sign, v_min), or None when chirality is off or the structure
    # has no chiral centre. ``chiral_latch`` carries the per-sample latch across
    # the steps of one rollout; the dataclass is frozen, the dict is not.
    chiral: Optional[tuple] = None
    chiral_latch: dict = field(default_factory=dict)
    # Ligand 1-2 bonds (2, n), for the E/Z flip's side search.
    bond_pairs: Optional[Tensor] = None


@dataclass(frozen=True)
class SampleProjectionBundle:
    """Everything the projection needs for one ``sample()`` call."""

    schedules: ProjectionSchedules
    vdw: Optional[VdwProjectionSamplingState] = None
    ligand_distance_geometry: Optional[
        LigandDistanceGeometryProjectionSamplingState
    ] = None


def build_sample_projection_bundle(
    feats: Mapping[str, Any], schedules: ProjectionSchedules
) -> SampleProjectionBundle:
    """One call per ``sample()``: gather the constraint data for this structure.

    Only families that can fire are built; a disabled family costs nothing.
    """
    vdw_state = None
    if schedules.vdw_overlap.enabled:
        vdw_state = VdwProjectionSamplingState(
            schedule=schedules.vdw_overlap,
            context=build_vdw_projection_context(
                feats, schedules.vdw_overlap.vdw_projection_buffer
            ),
        )

    lig_state = None
    if schedules.ligand_distance_geometry.enabled:
        lig_schedule = schedules.ligand_distance_geometry
        pair_index, lig_args, lig_masks = build_ligand_distance_geometry_projection_args(
            feats,
            bond_buffer=lig_schedule.bond_buffer,
            angle_buffer=lig_schedule.angle_buffer,
            clash_buffer=lig_schedule.clash_buffer,
        )
        _, lower_bounds, upper_bounds = lig_args
        bond_or_angle_mask = lig_masks["bond_mask"] | lig_masks["angle_mask"]
        lig_state = LigandDistanceGeometryProjectionSamplingState(
            schedule=lig_schedule,
            pair_index=pair_index,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            pair_split=(
                split_pairs(
                    pair_index,
                    lower_bounds,
                    upper_bounds,
                    bond_or_angle_mask,
                    device=pair_index.device,
                    dtype=lower_bounds.dtype,
                )
                if pair_index.shape[1] > 0
                else None
            ),
            planar_groups=build_planar_groups(feats),
            bond_pairs=(pair_index[:, lig_masks["bond_mask"]] if pair_index.shape[1] > 0 else None),
            chiral=(
                build_chirality_projection_args(feats, lig_schedule.chiral_margin)
                if lig_schedule.chirality
                else None
            ),
        )

    return SampleProjectionBundle(
        schedules=schedules, vdw=vdw_state, ligand_distance_geometry=lig_state
    )


def apply_sample_projection_bundle(
    atom_coords_denoised: Tensor,
    feats: Mapping[str, Any],
    steering_t: float,
    bundle: SampleProjectionBundle,
    geometry_eps: float = _GEOMETRY_EPS,
    atom_pad_mask: Optional[Tensor] = None,
) -> Tensor:
    """Project the denoised structure for this diffusion step."""
    vdw_active, lig_active = bundle.schedules.active_families(steering_t)
    out = atom_coords_denoised

    if vdw_active and bundle.vdw is not None:
        out = apply_vdw_projection_step(
            out,
            feats,
            steering_t,
            geometry_eps=geometry_eps,
            schedule=bundle.vdw.schedule,
            vdw_context=bundle.vdw.context,
            atom_pad_mask=atom_pad_mask,
        )

    if lig_active and bundle.ligand_distance_geometry is not None:
        lig = bundle.ligand_distance_geometry
        if lig.schedule.chirality and getattr(lig.schedule, "stereo_bond_flip", False):
            # E/Z correction on x0, before the DG sweeps (returns ``out`` itself when nothing fires).
            out = flip_wrong_stereo_bonds(
                out, feats, lig.bond_pairs,
                planar_tol_deg=getattr(lig.schedule, "stereo_planar_tol_deg", None),
            )
        out = apply_ligand_distance_geometry_projection_step(
            out,
            feats,
            steering_t,
            geometry_eps=geometry_eps,
            schedule=lig.schedule,
            pair_index=lig.pair_index,
            lower_bounds=lig.lower_bounds,
            upper_bounds=lig.upper_bounds,
            pair_split=lig.pair_split,
            planar_groups=lig.planar_groups,
            chirality=lig.chiral,
            chiral_latch=lig.chiral_latch,
            atom_pad_mask=atom_pad_mask,
        )

    return out


def _ez_wrong(x: Tensor, q: Tensor, is_e: bool) -> Tensor:
    """(B,) bool: the quad's E/Z state (|phi| > pi/2, i.e. n_ijk . n_jkl < 0) disagrees with is_e."""
    p0, p1, p2, p3 = (x[:, int(i)] for i in q)
    r_ij, r_kj, r_kl = p0 - p1, p2 - p1, p2 - p3
    n1, n2 = torch.cross(r_ij, r_kj, dim=-1), torch.cross(r_kj, r_kl, dim=-1)
    return ((n1 * n2).sum(-1) < 0) != bool(is_e)


def flip_wrong_stereo_bonds(
    atom_coords: Tensor, feats: Mapping[str, Any], bond_pairs: Optional[Tensor],
    planar_tol_deg: Optional[float] = None,
) -> Tensor:
    """Rigidly rotate the smaller side of an acyclic double bond about the bond axis so that its reference
    stereo-bond quad (stereo_bond_index / stereo_reference_mask / stereo_bond_orientations, Boltz's own
    features) is exactly planar on the side the constraint asks for (dihedral 180 for E, 0 for
    Z). Fires in the samples where the constraint is violated or, with ``planar_tol_deg``, where
    the quad is more than ``planar_tol_deg`` degrees out of that plane. Ring bonds skipped; a quad with an arm
    along the bond axis gets the plain 180-degree flip when violated. Everything else untouched (bitwise)."""
    sb = feats.get("stereo_bond_index")
    if sb is None or bond_pairs is None or sb[0].numel() == 0 or bond_pairs.shape[1] == 0:
        return atom_coords
    dev = atom_coords.device
    idx = sb[0].long().to(dev); refm = feats["stereo_reference_mask"][0].bool().to(dev)
    ise = feats["stereo_bond_orientations"][0].bool().to(dev)
    tol = 180.0 if planar_tol_deg is None else float(planar_tol_deg)
    adj: dict = {}
    for a, b in bond_pairs.t().tolist():
        adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)

    def side(start, cut):
        seen, stack = {start}, [start]
        while stack:
            u = stack.pop()
            for v in adj.get(u, ()):
                if (u, v) in (cut, cut[::-1]) or v in seen:
                    continue
                seen.add(v); stack.append(v)
        return seen

    def perp(v, e):
        v = v - (v * e).sum(-1, keepdim=True) * e
        return v, torch.linalg.norm(v, dim=-1)

    out, n_wrong, n_twist = None, 0, 0
    for qi in torch.nonzero(refm).flatten().tolist():
        q = idx[:, qi]
        is_e = bool(ise[qi])
        x = (out if out is not None else atom_coords).float()
        i0, b, c, l0 = (int(t) for t in q)
        wrong = _ez_wrong(x, q, is_e)
        e = x[:, c] - x[:, b]; e = e / torch.linalg.norm(e, dim=-1, keepdim=True).clamp_min(1e-8)
        vi, ni = perp(x[:, i0] - x[:, b], e)
        vl, nl = perp(x[:, l0] - x[:, c], e)
        okv = (ni > 1e-3) & (nl > 1e-3)
        cosd = ((vi * vl).sum(-1) / (ni * nl).clamp_min(1e-8)).clamp(-1.0, 1.0)   # cos(dihedral)
        off = torch.rad2deg(torch.acos(-cosd if is_e else cosd))                   # degrees from target plane
        act = wrong | (okv & (off > tol))
        if not bool(act.any()):
            continue
        sc, sb_ = side(c, (b, c)), side(b, (b, c))
        if b in sc:                      # double bond in a ring: not rotatable rigidly
            continue
        move_c = len(sc) <= len(sb_)
        mov, piv = (sc - {c}, c) if move_c else (sb_ - {b}, b)
        mov = torch.tensor(sorted(mov), device=dev, dtype=torch.long)
        if out is None:
            out = atom_coords.clone()
        for s_ in torch.nonzero(act).flatten().tolist():
            u = e[s_].to(out.dtype)
            if bool(okv[s_]):
                v, t = (vl[s_], vi[s_]) if move_c else (vi[s_], vl[s_])   # rotate v onto +-t about u
                t = -t if is_e else t
                th = torch.atan2((torch.cross(v, t, dim=-1) * e[s_]).sum(), (v * t).sum())
                K = torch.tensor([[0.0, -float(u[2]), float(u[1])], [float(u[2]), 0.0, -float(u[0])],
                                  [-float(u[1]), float(u[0]), 0.0]], device=dev, dtype=out.dtype)
                rot = torch.eye(3, device=dev, dtype=out.dtype) + torch.sin(th).to(out.dtype) * K \
                    + (1.0 - torch.cos(th)).to(out.dtype) * (K @ K)
            else:
                rot = 2.0 * torch.outer(u, u) - torch.eye(3, device=dev, dtype=out.dtype)
            p = out[s_, piv]
            out[s_, mov] = p + (out[s_, mov] - p) @ rot.T
            n_wrong += int(bool(wrong[s_])); n_twist += int(not bool(wrong[s_]))
    if out is None:
        return atom_coords
    print(f"stereo-bond flip: {n_wrong + n_twist} bond-sample(s) rotated to planar "  # noqa: T201
          f"({n_wrong} wrong E/Z, {n_twist} > {tol:g} deg out of plane)")
    return out
