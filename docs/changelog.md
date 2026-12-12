# Changelog

## Unreleased

### Breaking changes

- Each sampling stage now writes into a per-dataset subdirectory: `test_data/test_dataset_<k>/`, `training_iteration_<n>/train_dataset_<k>/`, and the scatter data in `initial_statistics/test_dataset_<k>/` and `training_iteration_<n>/test_dataset_<k>/`. Output directories from earlier versions cannot be read by `presto analyse` or cleaned by `presto clean`.
- `metrics.txt` now starts with a header row and has extra per-dataset loss columns after the combined ones.
- `training_sampling_settings` and `testing_sampling_settings` are lists in `WorkflowSettings` (a single protocol is still accepted and wrapped in a list). Overwrites with `deep_update` must address list items by index, e.g. `{"training_sampling_settings": {0: {"mlp_settings": {...}}}}`.
- `memory: true` with a `pre_computed` training protocol now raises an error, as it would concatenate the same data every iteration.
- Remove `WorkflowPathManager.get_all_output_paths_by_output_type` and `get_all_output_paths_by_output_type_by_molecule`.
- Replace the effective-sample-size normalisation of the loss with a mean over each molecule's entries of weighted means, so the loss is linear in every weight and no level is weighted by its number of conformers. Fits with default weights are unchanged, apart from small differences when outlier filtering leaves a molecule's entries with different numbers of conformers. Fits with non-default `loss_*_weight_*_torsion_min` change, as do pre-computed datasets with rows of different sizes. A per-conformer absolute weight of 0 no longer excludes that conformer; use a conformer weight of 0 instead. See [The loss function](concepts/loss-function.md).
- Datasets without `energy_weights` or `forces_weights` columns, such as most pre-computed datasets, now default to the same weights as sampled data (1000 for energies and 0.1 for forces, from `loss_energy_weight` and `loss_force_weight`) instead of 1 and 1, so fits to them change.
- The regularisation loss is divided by the number of regularised parameters with a non-zero weight instead of the effective sample size of the weights. The two agree when the non-zero weights are equal, so only a `regularize` config with unequal non-zero weights gives a different loss.
- `compute_overall_loss_and_grad`, `compute_overall_loss_hessian`, `get_loss_closure_fn`, `compute_dataset_loss_and_grad` and the training functions take new optional `molecule_weights` arguments.
- `predict_with_weights` returns a `Prediction` named tuple, which also holds the relative conformer weights and entry sizes, instead of a 6-tuple.
- Bespoke types now give each heavy atom an exact degree and a minimum hydrogen count that includes the tagged hydrogens. Together these fix the exact number of hydrogens on every atom whose neighbours are all in the pattern. Every heavy atom also carries its formal charge, `+0` for neutral atoms. Before, neutral atoms could match charged ones, and charged atoms with hydrogens, such as `[NH3+]`, lost their charge in the type. Types are stricter overall, so typing and fits change, including runs with the default settings. Bespoke force fields made with earlier versions have looser types than new ones. See [How atoms are described](concepts/type-generation.md#how-atoms-are-described).
- `param_settings.molecule_input_type` and `param_settings.molecules` move into a nested `param_settings.molecule_input` block, as `input_type` and `molecules` (in Python, `ParamSettings(molecule_input=MoleculeInputSettings(...))`). Settings files and code with the old keys must be updated. The `presto train` flags `--param-settings.molecules` and `--param-settings.molecule-input-type` still work.
- Molecule lists in which two molecules could be the same stereoisomer are now rejected. This covers two inputs that load to the same molecule (e.g. `CCO` and `OCC`), and a molecule with undefined stereochemistry together with one which defines it (e.g. `CC(O)CC` and `C[C@H](O)CC`). Stereoisomers which each define their stereochemistry (e.g. `C[C@H](O)CC` and `C[C@@H](O)CC`) are still allowed.
- SMILES parsing, stereochemistry perception and conformer generation always use RDKit, even if OpenEye is installed. This keeps SMILES and SDF inputs consistent. With OpenEye installed, conformer generation therefore changes from Omega to RDKit's ETKDG. Charge assignment still uses OpenEye where available.
- `compute_overall_loss_and_grad`, `compute_overall_loss_hessian`, `get_loss_closure_fn`, `compute_dataset_loss_and_grad`, `predict_with_weights`, `report` and the training functions take `topologies` as a mapping from each molecule's mapped SMILES to its topology (`TopologiesBySmiles`) instead of a list, and find each dataset's topology from the SMILES its entries store. A dataset therefore need not hold every molecule, in any particular order. `sample_ligands` takes a new optional molecule index argument, and `sample_datasets` and `write_test_scatter` take the molecule indices of each dataset.
- Pre-computed datasets are checked against the molecule they are used for when they are loaded. Every entry must store the molecule's mapped SMILES as presto writes it, so a pre-computed dataset for another molecule, with its atoms in a different order, or with a mapped SMILES written by another tool is now rejected.
- Proper torsion types now grow from the central bond atoms, one bond further than `max_extend_distance`, instead of from all four torsion atoms. Every torsion about a bond then has the same environment, so in a new molecule either all of them get bespoke types or none do. Fits with a finite `max_extend_distance` change, and `max_extend_distance: 0` now gives much more specific torsion types. See [Proper torsions](concepts/type-generation.md#proper-torsions).

### Features

- Add the `expand_torsions_max_periodicity` setting (default 4, up to 6), the highest periodicity that `expand_torsions` makes present on every proper torsion.
- Restrain the equilibrium value of each linearised angle to its initial value with the restraint from AMBER ff15ipq, weighted by the new `linear_angle_equilibrium_regularisation` training setting (default 1000, 0 to turn off). Without it, the angles around planar centres such as carbonyl and aromatic carbons drifted to sums far from 360°, so the parameters transferred badly. This changes fits that use the default settings. See [Angle equilibrium restraint](concepts/loss-function.md#angle-equilibrium-restraint).
- Add the `mm_md_torsion_restrained_torsion_minimisation` sampling protocol. It runs the same pipeline as `mm_md_metadynamics_torsion_minimisation`, but restrains each rotatable torsion to its value in the starting conformer instead of applying a metadynamics bias, so sampling stays near the conformers you supply with `starting_conformers`. The restraint strength is set by `md_torsion_restraint_force_constant`, and the protocol warns when used without `starting_conformers`. See [the protocol's documentation](concepts/sampling-protocols.md#mm_md_torsion_restrained_torsion_minimisation).
- Allow lists of training and testing sampling protocols. Datasets are generated one protocol after another and fitted jointly, with each dataset's loss weighted by the new `dataset_weight` setting (normalised over all datasets). Combined and per-dataset losses are written to `metrics.txt` and TensorBoard, and `presto analyse` writes combined plots plus per-dataset plots under `plots/train_dataset_<k>/` and `plots/test_dataset_<k>/`. See [Multiple datasets](concepts/sampling-protocols.md#multiple-datasets). The `presto train` CLI still takes one training and one testing protocol; use `presto train-from-yaml` or the Python API for more.
- Check that each `pre_computed` protocol supplies one dataset path per molecule when the settings are validated, rather than during sampling.
- Allow each training and testing dataset to sample only some of the molecules, with a new `molecule_input` setting on every sampling protocol. Together, the training datasets must include every molecule with a positive weight; a testing dataset may include any of them. Output files keep each molecule's index in `param_settings`. See [Use different molecules in different datasets](how-to/use-different-molecules-per-dataset.md).
- Add `molecule_weights` to every sampling protocol, to weight the molecules of a dataset, and `conformer_weights_fn`, to weight the conformers of each molecule with your own function (e.g. by Ramachandran region). Conformer weights are stored in a new `conformer_weights` dataset column. See [Weight conformers and molecules](how-to/weight-conformers-and-molecules.md).
- Add an `implicit_solvent` option (`obc2` or `gbn2`, default `null` for vacuum) to the MM sampling protocols to sample with the MM force field in generalised Born implicit solvent. This only affects which structures are sampled: the fitted energies and forces are still from the gas-phase MLP. See [Sampling protocols](concepts/sampling-protocols.md#implicit-solvent-sampling).
- Warn, when the settings are validated, about molecules which no testing dataset includes, as they get no test statistics or error plots.
- `add_library_charges_to_forcefield` warns when stereoisomers passed together have different charges for the same atom, as they share library charges and so those charges are averaged.

### Fixes

- Bespoke types could match terms of other symmetry classes, because hydrogen counts were lower bounds and every tagged hydrogen made its heavy atom's count one weaker. For example, with `max_extend_distance: 1` the type for the terminal H-C-C-H torsions of butane also matched the central ones, so butane got 4 torsion types for 5 classes. Whole-molecule types could also match larger molecules (propane types matched butane).
- Atom maps in SMILES inputs (e.g. `[CH3:1]CCC`) are ignored with a warning. Before, they were written into the mapped SMILES stored in each dataset, so a partly mapped input stopped torsion minimisation with an error, and a fully mapped input whose map order differed from the order the atoms are written in could restrain the wrong torsions.
- Expanding the torsions of the initial force field (`expand_torsions`, on by default) no longer changes their energies. It discarded `idivf` without dividing `k` by it, so in Sage 2.3.0 the t93 (C-O-H) and t95 (ether) barriers were 3x too high, and it dropped terms with periodicities above 4 (t155, t156) or repeated periodicities (t25, t26). Every existing term is now kept, with `k` divided by `idivf`, and only the missing periodicities are added. This mainly affects use of the non-trained Sage types in the resulting force field, but also has a small effect on fits of molecules with these torsions through the starting values and regularisation targets of the bespoke terms.
- Conformers with NaN reference energies or forces are masked out of the loss, so they no longer make the loss or its gradient NaN.
- Outlier filtering and merging work on `pre_computed` datasets without weight columns.
- Fix the Levenberg-Marquardt optimiser (`optimiser: lm`), whose Hessian had been identically zero since 0.4.0 because it was computed from detached losses, so each step was a scaled gradient-descent step. The Hessian is now accumulated one molecule at a time, as the gradient is.
- `presto analyse` now labels plots by the real training iteration, so a stage without trajectory or scatter output no longer shifts the labels of later iterations.
- The Adam optimiser now clamps the parameters to their `limits` after each step.

## 0.9.0

### Breaking changes

- Refuse to start a fit when the output directory already holds generated output from an earlier fit; run `presto clean` or choose a new `output_dir` first. This stops an interrupted run from silently reusing an old trajectory or metadynamics bias. In [#84](https://github.com/cole-group/presto/pull/84).

### Features

- Dockerfile, associated docs, and GHA workflow added in [#86](https://github.com/cole-group/presto/pull/86).
- Warn without rejecting or changing settings when input molecules contain phosphorus or sulfonamide environments known to cause MLP-minimisation or modified Seminario initialisation failures. The warnings identify every matching molecule and recommend safer sampling/MSM settings. Addresses [#63](https://github.com/cole-group/presto/issues/63).
- Add an optional `starting_conformers` setting to each sampling stage (`training_sampling_settings`, `testing_sampling_settings`) and to `msm_settings`. When set to an SDF path, that stage starts from the supplied conformers (matched to each molecule by graph isomorphism and realigned automatically) instead of generating them with ETKDG; `n_conformers` is ignored for that stage. The default remains ETKDG.In [#78](https://github.com/cole-group/presto/pull/78).
- Add `n_sampling_processes` to `WorkflowSettings` (`--n-sampling-processes` on `presto train`) to sample independent ligands in parallel worker processes on one node, assigned round-robin across the visible CUDA devices. The default of `1` keeps the previous serial behaviour. Addresses [#77](https://github.com/cole-group/presto/issues/77) in [#84](https://github.com/cole-group/presto/pull/84).
- Add `presto.create_types.add_library_charges_to_forcefield` to write custom partial charges from OpenFF `Molecule` objects into a force field as library charges, addressing [#64](https://github.com/cole-group/presto/issues/64).

### Fixes

- Correct linear and near-linear MSM angle force constants that were half their intended SMIRNOFF / OpenMM values due to an uncancelled intermediate QUBEKit convention factor. This only affects ~ linear function groups e.g. nitrile and even then is expected to have only minimal impact on fits (as previously very little difference between the final performance of FFs initialised with MSM or Sage vales was observed). Fixed in [#85](https://github.com/cole-group/presto/pull/85).
- Attempt parameterisation for every molecule instead of aborting on the first failure, then raise a single `MoleculeParameterisationError` listing every molecule which could not be parameterised (whether the modified Seminario step could not generate a conformer for it, or OpenFF could not assign its charges/parameters). Addresses [#80](https://github.com/cole-group/presto/issues/80).
- Fix a latent `IndexError` in the MSM step when fewer conformers were available than `n_conformers`; the conformer loop now iterates the conformers actually present.

### Documentation

- Document the aggregated parameterisation error in [Troubleshooting](reference/troubleshooting.md).
- Add [Use custom charges](how-to/use-custom-charges.md) how-to guide.
- Add [Speed up fitting with parallelism](how-to/speed-up-with-parallelism.md) how-to guide, and update [Wipe output and rerun](how-to/clean-rerun.md) for the new cleaning behaviour. In [#84](https://github.com/cole-group/presto/pull/84).
- Add [Use your own starting conformers](how-to/use-starting-conformers.md) how-to guide.
- Add a `CITATION.cff` file and cite the presto preprint in the README and docs, and point users to the OpenFF publications to cite, in [#76](https://github.com/cole-group/presto/pull/76).
- Document installing `presto` from `conda-forge` as `presto-fit` (note this comes without the MLP dependencies, which must be installed separately) in [#70](https://github.com/cole-group/presto/pull/70).

## 0.8.1

### Maintenance

- Bundle full Egret license in [#66](https://github.com/cole-group/presto/pull/66).

## 0.8.0

### Breaking changes

- Rename `ParameterisationSettings` to `ParamSettings` and the `parameterisation_settings` field to `param_settings` throughout. This avoids confusion between British/American spellings. YAML configs must update the key from `parameterisation_settings:` to `param_settings:`. In [#62](https://github.com/cole-group/presto/pull/62).

- Replace flat ML potential settings with nested `mlp_settings` in sampling and MSM settings in [#58](https://github.com/cole-group/presto/issues/58). Legacy flat fields such as `ml_potential` and `ml_potential_kwargs` are no longer accepted.
- Remove `AvailableModels` and `validate_model_charge_compatibility`. `presto` now accepts any OpenMM-ML model identifier supported by the local OpenMM-ML install and trusts the user to pick a model compatible with their system. Also in [#58](https://github.com/cole-group/presto/issues/58).
- Add runtime-object placeholder handling for `mlp_settings.ml_system_kwargs`: non-serializable values (e.g ASE Calculator objects) are written as placeholders and loading fails with `InvalidSettingsError` until placeholders are replaced (for example with `from_yaml(..., overwrite=...)`) before validation. Again, in [#58](https://github.com/cole-group/presto/issues/58).

### Documentation

- Rewrite documentation with Diátaxis structure: Get started, How-to, Concepts, and Reference sections.
- Add new pages: installation guide, quickstart, bespoke SMIRNOFF primer, sampling protocols, type generation, MLP guide, output layout, troubleshooting, and glossary. Add Python API walk-through notebook.  - Polish Pydantic Field descriptions in settings to improve auto-generated API reference. Add example invocations to CLI subcommand docstrings. Add Python API examples for running fitting via `get_bespoke_force_field(...)`, including optional OpenMM-ML ASE calculator usage through `ml_system_kwargs`. In [#61](https://github.com/cole-group/presto/pull/61).
- Clarify charge behavior: automatic molecular charge propagation applies to non-ASE MLPs; for `ml_potential="ase"` charge must be passed explicitly in `ml_system_kwargs`.

### Maintenance

- Switch to installing `smee-base` and `descent` from `conda-forge`, which unblocks the conda package. See [#65](https://github.com/cole-group/presto/pull/65).
- Update the default env to use Python 3.12 to avoid dm-tree (an Orb dep) build issues. In [#60](https://github.com/cole-group/presto/pull/60).

## 0.7.0

### Fixes

- Guard against lack of any constaints in the input force field in [#56](https://github.com/cole-group/presto/pull/56). This allows use of the unconstrained version of Parsely.
- Set default model to AIMNet2 in light of current AceFF 2.0 OpenMM-ML issues in [#49](https://github.com/cole-group/presto/pull/49). Also add README warning about AceFF 2.0.

### Improvements

- Make molecule loading more modular and accept SDFs in [#55](https://github.com/cole-group/presto/pull/55). Note this is a breaking change -- the old param_settings.smiles field must now be replaced by param_settings.molecules.
- Add CLI sub-command which shows version in [#54](https://github.com/cole-group/presto/pull/54).
- Add Orb-v3 OMOL model in [#49](https://github.com/cole-group/presto/pull/49).

## 0.6.0

### Fixes

- Raise an error if too few conformers survive filtering in [#38](https://github.com/cole-group/presto/pull/38). Fixes [#30](https://github.com/cole-group/presto/issues/30).
- Remove stereochemical information from generated types in [#36](https://github.com/cole-group/presto/pull/37). This avoids a niche issue where mixing the RDKit and OpenEye toolkits would result in failed type generation for e.g. chiral sulfoxides.

### Maintenance

- Update dependabot options in [#40](https://github.com/cole-group/presto/pull/40)
- Update Egret-1 model to the lastest version in [#35](https://github.com/cole-group/presto/pull/35)

### Improvements

- Make linting more strict and improve docstrings in [#39](https://github.com/cole-group/presto/pull/39)
- Update aromaticity model used for selecting rotatable torsions for metadynamics to give more intuitive results (ditch MDL and go for RDKit default) in [#33](https://github.com/cole-group/presto/pull/33).
- Improve consistency of how the device arguments are passed around (literal or torch device). [#36](https://github.com/cole-group/presto/pull/36)
- Refactor simulation creation logic to reduce duplication and always set the platform to CPU for ML systems (required so that MACE models work with PythonForce). See [this commit](https://github.com/cole-group/presto/commit/c0f9dfc7fd3055c20ca87975ec9703c129e2a070).
- Update environments to OpenMM 8.5 (with PythonForce) and OpenMM-ML. This simplifies the environments required (as we can drop NNPOPs) and means we have have all MLPs in one env. The only issue is that we can now only support CUDA 12.9. [#34](https://github.com/cole-group/presto/pull/34).

## 0.5.1

### Fixes

- Fixes typo in default settings which meant that linear torsions matching ``[*:1]~[*:2]=[#6,#7,#16,#15;X2:3]=[*:4]`` were not excluded from training ([#32](https://github.com/cole-group/presto/pull/32))

## 0.5.0

### Improvements

- Use MDTraj to calculate torsions rather than doing this manually
- Make metadynamics more aggressive, allow user to specify torsions targeted by metadynamics, and include in-ring aliphatic torsions by default in [#26](https://github.com/cole-group/presto/pull/26)

### Fixes

- Remove unused settings fields in [#25](https://github.com/cole-group/presto/pull/25#issuecomment-3861009692)

## 0.4.0

### Improvements

- Improve cleanliness/prettiness of CLI output
- Reduce memory use during congeneric series fitting in [#17](https://github.com/cole-group/presto/pull/17)
- Improve test quality, speed, and coverage in [#19](https://github.com/cole-group/presto/pull/19)
- Update environments with explicit python and cuda versions and document installation with different cuda versions
- Plot sampling of rotatable torsions in [#23](https://github.com/cole-group/presto/pull/23)

### Fixes

- Update ParameterConfig defaults so that linear torsions are not trained in [#18](https://github.com/cole-group/presto/pull/18)

## 0.3.0

- Renamed `bespokefit_smee` -> `presto` (Parameter Refinement Engine for Smirnoff Training / Optimisation)
- Added more documentation on the method, recommended settings, and outputs.

## 0.2.0

### New Features

- Implement new default protocol with MLP-minimised configurations
- Add support for loading multiple pre-computed datasets for training
- Implement flexible bespoke SMARTS type generation with `MergeQueryHs`
- Add support for multi-molecule simultaneous fits
- Add dataset filtering function for preprocessing
- Add function for calculating Hessian matrices

### Improvements

- **GPU Memory Management**: Significantly improved GPU memory handling
  - Add GPU memory cleanup utility function
  - Clear GPU memory after sampling operations
  - Reduce GPU memory usage throughout training pipeline
  - Fix GPU memory leaks with LM optimizer
  - Make CUDA operations conditional on availability for CPU-only environments
- **Modified Seminario Method (MSM)**
  - Complete reimplementation of MSM for better performance
- **ML Potential Updates**
  - Add aceff-2.0 and make it the default MLP
  - Update default sampling settings (consistent with higher speed of aceff-2.0)
- **Force Field Updates**
  - Update default MM-FF to 2.3.0
  - Ensure we train FF with bespoke types added
  - Ensure parameter names are not overwritten
- **Regularization Improvements**
  - Overhaul regularization and calculation of loss
  - Normalize regularization per-parameter
  - Decouple type generation from regularization
- **Optimizer Fixes**
  - Fix LM optimizer implementation
  - Clear cache between iterations with Adam
  - Avoid GPU memory leaks with LM optimizer
- **Path Management**
  - Fix path management for multiple molecules
  - Improve handling of output paths for per-molecule outputs

### Maintenance

- Remove bespoke toolkit wrapper

## 0.1.1

### Documentation

- Added example notebook

## 0.1.0

- Initial implementation.
