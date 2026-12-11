# Use different molecules in different datasets

By default every training and testing dataset samples every molecule in `param_settings.molecule_input`. A dataset can instead sample only some of them, for example to run an expensive protocol on one ligand, or to test on a subset. Give that dataset its own `molecule_input`.

## YAML form

```yaml
param_settings:
    molecule_input:
        input_type: smiles
        molecules: [CCO, CCN, CCC]
training_sampling_settings:
-   sampling_protocol: mm_md_metadynamics_torsion_minimisation
    molecule_input:
        molecules: [CCO, CCN]
-   sampling_protocol: mm_md
    molecule_input:
        molecules: [CCC]
    molecule_weights: [1.0]
testing_sampling_settings:
-   sampling_protocol: ml_md
    molecule_input:
        molecules: [CCO]
```

A dataset without `molecule_input` samples every molecule, as before.

## Rules

- **Every dataset molecule must be a param molecule.** `param_settings.molecule_input` lists every molecule in the fit, and a dataset's `molecule_input` only selects from it. Each dataset molecule must match one param molecule exactly (see [Stereochemistry](#stereochemistry)). Any SMILES spelling of the same molecule works, for example `OCC` for `CCO`. A dataset can use a different `input_type` from `param_settings`.
- **The training datasets must cover every molecule.** Each param molecule must be in at least one training dataset with a positive weight. A molecule that is only ever given `molecule_weights` of 0 is not covered. Otherwise `presto` raises an error and lists the missing molecules.
- **A testing dataset can include any of the molecules.** A molecule which no testing dataset includes is still in the training loss and is fitted as usual, but it gets no test statistics or error plots (its parameter plots are still made). `presto` warns about such molecules when the fit starts.
- **`molecule_weights` and `dataset_paths` follow the dataset's own list.** Give one entry per molecule in the dataset, in the order the dataset loads them. An SDF file adds each of its molecules, in file order.
- **File names keep the param index.** `*_mol<n>` always means molecule `n` of `param_settings.molecule_input`, in every dataset and plot. A dataset only writes files for its own molecules. In the example above, `training_iteration_1/train_dataset_1/` holds only `*_mol2` files.

## CLI form

`presto train` takes one training and one testing protocol, so on the command line a per-dataset list is only useful for the testing dataset:

```bash
presto train \
    --param-settings.molecules "CCO" \
    --param-settings.molecules "CCN" \
    --testing-sampling-settings.sampling-protocol ml_md \
    --testing-sampling-settings.molecule-input.molecules "CCO"
```

Setting any testing option replaces the default testing protocol, so give the `sampling-protocol` too. Use `presto train-from-yaml` or the Python API for more datasets.

## Python form

```python
from presto.settings import (
    MLMDSamplingSettings,
    MoleculeInputSettings,
    ParamSettings,
    WorkflowSettings,
)

settings = WorkflowSettings(
    param_settings=ParamSettings(
        molecule_input=MoleculeInputSettings(molecules=["CCO", "CCN"])
    ),
    testing_sampling_settings=MLMDSamplingSettings(
        molecule_input=MoleculeInputSettings(molecules=["CCO"])
    ),
)
```

## Stereochemistry

- **Matches are exact, stereochemistry included.** A dataset molecule must have the same stereochemistry as its param molecule. Undefined stereochemistry counts as its own state: `CC(O)CC` only matches `CC(O)CC`, not `C[C@H](O)CC`. The error message shows the param molecule's SMILES, so you can copy it.
- **SDF files always define stereochemistry.** RDKit assigns stereochemistry from the 3D coordinates. A 3D SDF in a dataset therefore does not match a param SMILES without stereochemistry. To sample from your own coordinates, use `starting_conformers` (see **[Use your own starting conformers](use-starting-conformers.md)**) rather than the dataset's `molecule_input`.
- **Stereochemistry only affects which conformers are sampled.** Bespoke types are made from copies of the molecules with stereochemistry removed, so stereoisomers in a fit share parameters. The fit assigns each molecule its own charges. If you write your own library charges for several stereoisomers with [`add_library_charges_to_forcefield`](use-custom-charges.md), they also share types, so each charge is averaged over the stereoisomers; every molecule keeps its net charge.
- **A param molecule without stereochemistry is sampled as a mix of stereoisomers.** Conformer generation picks the stereochemistry at random for each conformer. To sample one stereoisomer, give its stereochemistry in `param_settings`. To sample several on purpose, list each of them with its stereochemistry defined.
- **No two molecules may be the same stereoisomer.** A list of molecules is rejected if two of them could be the same stereoisomer: the same molecule twice, or a molecule with undefined stereochemistry together with one which defines it (`CC(O)CC` with `C[C@H](O)CC`). The first would be sampled as a mix which includes the second. `C[C@H](O)CC` with `C[C@@H](O)CC` is allowed, as each defines its stereochemistry. Stereochemistry which OpenFF cannot represent, such as cis and trans across a ring, counts as undefined.
- **RDKit is always used for stereochemistry.** If OpenEye is installed, `presto` still uses RDKit to read SMILES, assign stereochemistry and generate conformers. OpenEye is still used for charges where the force field asks for it, for example ELF10 AM1-BCC.
