"""Helpers for loading molecules from parameterisation inputs."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from openff.toolkit import Molecule, RDKitToolkitWrapper, ToolkitRegistry
from openff.units import Quantity
from rdkit import Chem

from .utils.typing import PathLike

MoleculeInputType = Literal["smiles", "sdf"]

MoleculeLoader = Callable[[str], list[Molecule]]

RDKIT_REGISTRY = ToolkitRegistry(toolkit_precedence=[RDKitToolkitWrapper])
"""Toolkit registry for every call that perceives stereo or writes SMILES.

Using RDKit whatever else is installed keeps stereo perception, canonical SMILES and
conformer generation consistent between SMILES and SDF inputs. Charge assignment is
deliberately left on OpenFF's global registry."""

PROBLEMATIC_FUNCTIONAL_GROUP_WARNINGS: dict[str, str] = {
    "[#15]": (
        "Phosphorus-containing molecules may undergo connectivity changes or proton "
        "hopping during MLP minimisations. Avoid using the `mm_md_metadynamics_torsion`"
        "sampling protocol for these molecules (instead use e.g. `mm_md_metadynamics`), to "
        "avoid minimisation-enabled training sampling, and disable MSM by setting "
        "`param_settings.msm_settings` to `null` (YAML) or `None` (Python), because "
        "MSM also performs MLP minimisation."
    ),
    "[SX4](=[OX1])(=[OX1])[NX3]": (
        "Sulfonamides with this environment may have problematic S-N bond "
        "initialisation during MSM. Disable MSM by setting "
        "`param_settings.msm_settings` to `null` (YAML) or `None` (Python)."
    ),
    "[SX4](=[OX1])(=[OX1])[NX2]": (
        "Sulfonamides with this environment may have problematic S-N bond "
        "initialisation during MSM. Disable MSM by setting "
        "`param_settings.msm_settings` to `null` (YAML) or `None` (Python)."
    ),
}


def _molecule_identity(molecule: Chem.Mol) -> str:
    return Chem.MolToSmiles(molecule, isomericSmiles=True, canonical=True)


def load_smiles_molecules(input_value: str) -> list[Molecule]:
    """Load a single OpenFF Molecule from a SMILES string."""
    try:
        molecule = Molecule.from_smiles(
            input_value, allow_undefined_stereo=True, toolkit_registry=RDKIT_REGISTRY
        )
    except Exception as exc:
        raise ValueError(f"Invalid SMILES string: {input_value}") from exc

    return [molecule]


def load_sdf_molecules(input_value: str) -> list[Molecule]:
    """Load one or more unique OpenFF Molecules from an SDF file."""
    path = Path(input_value)

    if not path.exists():
        raise ValueError(f"SDF file does not exist: {path}")

    if path.suffix.lower() != ".sdf":
        raise ValueError(f"Expected an SDF file path ending in .sdf: {path}")

    try:
        supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    except Exception as exc:
        raise ValueError(f"Failed to read SDF file: {path}") from exc

    rdkit_molecules = [molecule for molecule in supplier if molecule is not None]
    if not rdkit_molecules:
        raise ValueError(f"No molecules found in SDF file: {path}")

    seen_identities: set[str] = set()
    molecules: list[Molecule] = []

    for rdkit_molecule in rdkit_molecules:
        identity = _molecule_identity(rdkit_molecule)
        if identity in seen_identities:
            raise ValueError(
                f"SDF file contains duplicate molecule entries: {path} ({identity})"
            )
        seen_identities.add(identity)

        try:
            molecule = Molecule.from_rdkit(rdkit_molecule, allow_undefined_stereo=True)
        except Exception as exc:
            raise ValueError(
                f"Failed to convert SDF to OpenFF Molecule: {path}"
            ) from exc

        molecules.append(molecule)

    return molecules


MOLECULE_LOADERS: dict[MoleculeInputType, MoleculeLoader] = {
    "smiles": load_smiles_molecules,
    "sdf": load_sdf_molecules,
}


def load_conformers_for_molecule(
    molecule: Molecule, sdf_path: PathLike
) -> list[Quantity]:
    """Load the conformers of ``molecule`` from an SDF, aligned to its atom ordering.

    Every record in the SDF that is graph-isomorphic to ``molecule`` is treated as a
    conformer of it. Because the atom ordering in the SDF need not match ``molecule``,
    each matching record is remapped onto ``molecule``'s atom ordering before its
    coordinates are extracted, guaranteeing the returned conformers are valid starting
    positions for a topology built from ``molecule``. Records that do not match are
    ignored (they may belong to another molecule in a multi-molecule SDF).

    Parameters
    ----------
    molecule : openff.toolkit.Molecule
        The molecule whose conformers should be loaded. Defines the canonical atom
        ordering the returned conformers are aligned to.
    sdf_path : PathLike
        Path to an SDF file containing one or more conformers of ``molecule`` (and,
        optionally, of other molecules).

    Returns:
    -------
    list[openff.units.Quantity]
        The matching conformers, each aligned to ``molecule``'s atom ordering.

    Raises:
    ------
    ValueError
        If the path does not exist, does not end in ``.sdf``, or contains no record
        matching ``molecule``.
    """
    path = Path(sdf_path)

    if not path.exists():
        raise ValueError(f"SDF file does not exist: {path}")

    if path.suffix.lower() != ".sdf":
        raise ValueError(f"Expected an SDF file path ending in .sdf: {path}")

    try:
        supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    except Exception as exc:
        raise ValueError(f"Failed to read SDF file: {path}") from exc

    conformers: list[Quantity] = []

    for rdkit_molecule in supplier:
        if rdkit_molecule is None:
            continue

        try:
            record = Molecule.from_rdkit(rdkit_molecule, allow_undefined_stereo=True)
        except Exception:
            # Records that cannot be interpreted as molecules cannot be a conformer of
            # ``molecule``, so skip them rather than failing the whole load.
            continue

        matched, atom_map = Molecule.are_isomorphic(
            record, molecule, return_atom_map=True
        )
        if not matched or atom_map is None:
            continue

        # ``atom_map`` maps record atom indices -> ``molecule`` atom indices, so remapping
        # the record with ``current_to_new`` yields a molecule in ``molecule``'s ordering.
        aligned = record.remap(atom_map, current_to_new=True)
        conformers.extend(aligned.conformers)

    if not conformers:
        raise ValueError(
            f"SDF file {path} contains no conformers matching the molecule "
            f"{_molecule_identity(molecule.to_rdkit())}."
        )

    return conformers


def _molecule_description(molecule: Molecule, index: int) -> str:
    """Describe a molecule for user-facing error messages."""
    smiles = molecule_smiles(molecule)
    name = molecule.name
    if name:
        return f"molecule {index} ({name}, {smiles})"
    return f"molecule {index} ({smiles})"


def find_problematic_functional_groups(
    molecules: Sequence[Molecule],
) -> dict[str, list[str]]:
    """Collect molecule descriptions for each known problematic SMARTS."""
    matches: dict[str, list[str]] = {}
    for smarts in PROBLEMATIC_FUNCTIONAL_GROUP_WARNINGS:
        descriptions = [
            _molecule_description(molecule, index)
            for index, molecule in enumerate(molecules)
            if molecule.chemical_environment_matches(smarts)
        ]
        if descriptions:
            matches[smarts] = descriptions
    return matches


def molecule_smiles(molecule: Molecule) -> str:
    """Return a molecule's canonical isomeric SMILES.

    Molecules are identical, stereo included, exactly when their SMILES are equal, so
    this is also used as a molecule's identity. Undefined stereo is its own state.
    """
    smiles: str = molecule.to_smiles(
        isomeric=True,  # Default
        explicit_hydrogens=False,  # Keep close to what the user wrote in their input
        mapped=False,  # Default
        toolkit_registry=RDKIT_REGISTRY,
    )
    return smiles


def molecule_graph_smiles(molecule: Molecule) -> str:
    """Return a molecule's canonical SMILES without stereo.

    Molecules which differ only in stereo give the same SMILES.
    """
    smiles: str = molecule.to_smiles(
        isomeric=False,
        explicit_hydrogens=False,
        mapped=False,  # Default
        toolkit_registry=RDKIT_REGISTRY,
    )
    return smiles


def mapped_smiles(molecule: Molecule) -> str:
    """Return the mapped SMILES which identifies a molecule and its atom order in data.

    Every dataset entry stores this for its molecule, so data can be paired with the
    topology of the molecule it was made from.
    """
    smiles: str = molecule.to_smiles(
        isomeric=True,  # Default
        explicit_hydrogens=True,  # Default
        mapped=True,
        toolkit_registry=RDKIT_REGISTRY,
    )
    return smiles


class MoleculeIndex:
    """Find molecules in a fixed list by exact identity, stereo included.

    Undefined stereo counts as its own state: a molecule without defined stereo only
    matches a molecule without defined stereo.
    """

    def __init__(self, molecules: Sequence[Molecule]) -> None:
        """Index ``molecules`` by their SMILES, with and without stereo."""
        self.molecules = list(molecules)
        self._by_smiles: dict[str, int] = {}
        self._by_graph: dict[str, list[int]] = {}
        for index, molecule in enumerate(self.molecules):
            self._by_smiles.setdefault(molecule_smiles(molecule), index)
            self._by_graph.setdefault(molecule_graph_smiles(molecule), []).append(index)

    def match(self, molecule: Molecule) -> int:
        """Return the index of the molecule identical to ``molecule``.

        Raises:
        ------
        ValueError
            If no molecule matches. The message says whether only the stereo differs.
        """
        smiles = molecule_smiles(molecule)
        if smiles in self._by_smiles:
            return self._by_smiles[smiles]
        candidates = self._by_graph.get(molecule_graph_smiles(molecule), [])
        if not candidates:
            raise ValueError(f"{smiles} matches no molecule.")
        candidate_lines = "\n".join(
            f"  - {index}: {molecule_smiles(self.molecules[index])}"
            for index in candidates
        )
        raise ValueError(
            f"The stereochemistry of {smiles} differs from that of the molecule(s) "
            f"with the same graph:\n{candidate_lines}\n"
            "Molecules must match exactly, including stereochemistry (undefined "
            "stereochemistry only matches undefined stereochemistry). Sampling uses "
            "the stereochemistry of the molecule(s) listed above."
        )


def find_duplicate_molecules(molecules: Sequence[Molecule]) -> list[list[int]]:
    """Return each group of identical molecules, stereo included, in input order."""
    groups: dict[str, list[int]] = {}
    for index, molecule in enumerate(molecules):
        groups.setdefault(molecule_smiles(molecule), []).append(index)
    return [group for group in groups.values() if len(group) > 1]
