# Inference-Time Projection for Physically Valid Biomolecular Diffusion Models

This repository runs **Boltz-2 with physical-validity corrections**. During sampling, each denoised
structure is projected onto the feasible set, so the structures that come out satisfy inter-chain
van der Waals separation, ligand bond and angle bounds, ligand internal clashes, ring and conjugated
planarity, and correct chiral centres.

It is the code for the paper
[**Inference-Time Projection for Physically Valid Biomolecular Diffusion Models**](https://arxiv.org/abs/2610.07037)
(arXiv:2610.07037).

This is a derivative work of [Boltz](https://github.com/jwohlwend/boltz) v2.2.1. The first commit of
this repository is the unmodified upstream tree, tagged `v2.2.1-upstream`, so every change made here
is visible as `git diff v2.2.1-upstream..main`. See [NOTICE](https://github.com/qurat-ul-ain95/physically-valid-boltz2/blob/main/NOTICE) for the full attribution.

Upstream Boltz offers FK steering and guidance through `--use_potentials`. **That option does not
exist in this build**: `potentials.py` and `schedules.py` were removed, and the projection replaces
upstream steering inside the diffusion module. If you want potentials, use
[upstream Boltz](https://github.com/jwohlwend/boltz) instead; the two are not meant to be combined.

Training, data processing and the upstream evaluation pipeline are unchanged by this work and are not
documented here. Refer to the [upstream Boltz repository](https://github.com/jwohlwend/boltz) for
those instructions.

## Installation

> We recommend installing into a fresh Python environment (3.10–3.12).

```
pip install 'boltz-physical-validity[cuda]'
```

Or from source:

```
git clone https://github.com/qurat-ul-ain95/physically-valid-boltz2.git
cd physically-valid-boltz2
pip install -e '.[cuda]'
```

On CPU-only or non-CUDA hardware, drop `[cuda]`. The CPU version is much slower.

## Inference

Stock Boltz-2 sampling, unchanged from upstream:

```
boltz predict input_path --use_msa_server
```

To run **with the physical-validity projection**, add one flag:

```
boltz predict input_path --use_msa_server --physical_validity
```

`input_path` is a YAML file, or a directory of YAML files for batched processing. For the input
format, affinity prediction, MSA server authentication and all other prediction options, see the
[prediction instructions](https://github.com/qurat-ul-ain95/physically-valid-boltz2/blob/main/docs/prediction.md) and `boltz predict --help`.

`--physical_validity` turns on every constraint family at once — inter-chain van der Waals, ligand
distance geometry (bonds, angles, internal clashes, planarity) and chirality, including the E/Z
stereo-bond correction. The projection acts only on the last portion of the sampling trajectory.
On a target with
no ligand, the ligand-geometry and chirality terms have nothing to act on and only the inter-chain
van der Waals term applies; on a single-chain target with no ligand, nothing applies and the output is
unchanged.

## Results

Five diffusion samples per target, 200 sampling steps, 10 recycling steps, seed 1. Percentages are
over all samples, not a top-1 or oracle selection. **Boltz-2** is stock upstream; **Boltz-2x** is
upstream with `--use_potentials`; **GSP** is a Gauss–Seidel projection applied once after sampling;
**Ours** is the in-loop projection in this repository.

**Physical validity (%), Boltz evaluator**

Computed with Boltz's own evaluation script, `scripts/eval/physcialsim_metrics.py`: a structure
counts as valid when it has no inter-chain clash and no ligand-geometry violation (bond lengths,
bond angles, internal clashes, planarity, chirality and stereo bonds). Run it via
`scripts/eval/run_evals.py`.

| Method | CASP15 | CASP16 | PB Complex | PB Monomer | Test |
|---|---|---|---|---|---|
| Boltz-2 | 61.5 | 53.5 | 28.3 | 84.0 | 48.6 |
| Boltz-2x | 99.7 | 100.0 | 99.3 | 98.5 | 99.6 |
| GSP | 100.0 | 98.5 | 99.0 | 98.4 | 99.6 |
| **Ours** | 100.0 | 100.0 | 99.4 | 98.4 | 100.0 |

**Physical validity (%), PoseBusters**

Computed with [PoseBusters](https://github.com/maabuu/posebusters) **0.6.5** (RDKit 2026.03.6) at
its default thresholds, over organic-ligand poses only. PoseBusters is an independent
re-implementation of the physical checks, so it is not expected to agree cell-for-cell with the
Boltz evaluator above.

| Method | CASP15 | CASP16 | PB Complex | PB Monomer | Test |
|---|---|---|---|---|---|
| Boltz-2 | 35.0 | 31.1 | 67.2 | 90.7 | 42.9 |
| Boltz-2x | 93.3 | 71.1 | 98.3 | 99.6 | 90.6 |
| GSP | 88.3 | 77.8 | 98.1 | 99.0 | 90.0 |
| **Ours** | 100.0 | 100.0 | 98.6 | 99.7 | 95.3 |

The projection improves physical validity without affecting structural quality:

**LDDT**

| Method | CASP15 | CASP16 | PB Complex | PB Monomer | Test |
|---|---|---|---|---|---|
| Boltz-2 | 0.449 | 0.437 | 0.900 | 0.954 | 0.824 |
| Boltz-2x | 0.450 | 0.438 | 0.900 | 0.955 | 0.826 |
| GSP | 0.447 | 0.432 | 0.898 | 0.954 | 0.820 |
| **Ours** | 0.448 | 0.434 | 0.899 | 0.954 | 0.823 |

**LDDT-PLI**

| Method | CASP15 | CASP16 | PB Complex | PB Monomer | Test |
|---|---|---|---|---|---|
| Boltz-2 | 0.519 | 0.309 | 0.807 | 0.898 | 0.582 |
| Boltz-2x | 0.530 | 0.314 | 0.815 | 0.900 | 0.579 |
| GSP | 0.520 | 0.309 | 0.805 | 0.896 | 0.581 |
| **Ours** | 0.523 | 0.310 | 0.808 | 0.898 | 0.582 |

## License

MIT, as upstream. See [LICENSE](https://github.com/qurat-ul-ain95/physically-valid-boltz2/blob/main/LICENSE) and [NOTICE](https://github.com/qurat-ul-ain95/physically-valid-boltz2/blob/main/NOTICE).

## Cite

If you use this code, please cite this work and the upstream Boltz papers:

```bibtex
@article{quratulain2026projection,
  title   = {Inference-Time Projection for Physically Valid Biomolecular Diffusion Models},
  author  = {{Qurat-ul-ain} and Teh, Yee Whye and Deane, Charlotte M. and Cagiada, Matteo},
  journal = {arXiv preprint arXiv:2610.07037},
  year    = {2026},
  doi     = {10.48550/arXiv.2610.07037}
}

@article{passaro2025boltz2,
  author  = {Passaro, Saro and Corso, Gabriele and Wohlwend, Jeremy and Reveiz, Mateo and Thaler, Stephan and Somnath, Vignesh Ram and Getz, Noah and Portnoi, Tally and Roy, Julien and Stark, Hannes and Kwabi-Addo, David and Beaini, Dominique and Jaakkola, Tommi and Barzilay, Regina},
  title   = {Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction},
  year    = {2025},
  doi     = {10.1101/2025.06.14.659707},
  journal = {bioRxiv}
}

@article{wohlwend2024boltz1,
  author  = {Wohlwend, Jeremy and Corso, Gabriele and Passaro, Saro and Getz, Noah and Reveiz, Mateo and Leidal, Ken and Swiderski, Wojtek and Atkinson, Liam and Portnoi, Tally and Chinn, Itamar and Silterra, Jacob and Jaakkola, Tommi and Barzilay, Regina},
  title   = {Boltz-1: Democratizing Biomolecular Interaction Modeling},
  year    = {2024},
  doi     = {10.1101/2024.11.19.624167},
  journal = {bioRxiv}
}
```

If you use the automatic MSA generation, please also cite ColabFold:

```bibtex
@article{mirdita2022colabfold,
  title   = {ColabFold: making protein folding accessible to all},
  author  = {Mirdita, Milot and Sch{\"u}tze, Konstantin and Moriwaki, Yoshitaka and Heo, Lim and Ovchinnikov, Sergey and Steinegger, Martin},
  journal = {Nature Methods},
  year    = {2022}
}
```
