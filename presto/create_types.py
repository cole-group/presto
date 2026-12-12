"""Create new tagged SMARTS parameter types for molecules of interest."""

from __future__ import annotations

import copy
import warnings
from collections import defaultdict
from collections.abc import Mapping

import openff.toolkit
from loguru import logger
from openff.units import Quantity, unit
from rdkit import Chem
from rdkit.Chem import rdqueries

from .load_molecules import molecule_smiles
from .settings import TypeGenerationSettings
from .utils.typing import NonLinearValenceType

# Offset for the temporary atom map numbers used to trace heavy atoms through
# _create_smarts. It must be larger than the number of mapped atoms.
_TEMPORARY_MAP_OFFSET = 1000


def _add_parameter_with_overwrite(
    handler: openff.toolkit.typing.engines.smirnoff.parameters.ParameterHandler,
    parameter_dict: Mapping[str, str | Quantity],
) -> None:
    """Add a parameter to a handler, overwriting any existing parameter with the same smirks."""
    old_parameter = handler.get_parameter({"smirks": parameter_dict["smirks"]})
    new_parameter = handler._INFOTYPE(**parameter_dict)
    if old_parameter:
        assert len(old_parameter) == 1
        old_parameter = old_parameter[0]
        # Keep the old ID if overwriting
        new_parameter.id = old_parameter.id
        logger.debug(
            f"Overwriting existing parameter with id {new_parameter.id} with smirks {parameter_dict['smirks']}."
        )
        idx = handler._index_of_parameter(old_parameter)
        handler._parameters[idx] = new_parameter
    else:
        handler._parameters.append(new_parameter)


def _create_smarts(
    mol: openff.toolkit.Molecule,
    idxs: tuple[int, ...],
    max_extend_distance: int = -1,
    extend_from: tuple[int, ...] | None = None,
) -> str:
    """Create a mapped SMARTS representation of a molecule.

    Crucially, this uses MergeQueryHs to merge non-mapped
    hydrogens into their heavy atom. This dramatically increases
    the speed of SMARTS matching in RDKit for complex SMARTS patterns
    (thanks to Niels Maeder for suggesting this!).

    MergeQueryHs writes a lower bound on the number of hydrogens from the merged
    hydrogens only, but RDKit counts mapped hydrogens as well, so on its own the
    pattern can match other symmetry classes or larger molecules. Each heavy atom's
    lower bound is therefore raised to count the mapped hydrogens too, and each
    heavy atom is given an exact degree. For an atom whose neighbours are all in the
    pattern, the two together fix its exact number of hydrogens. At the edge of a
    finite pattern, they say nothing about the identity of atoms outside it.
    Every heavy atom also carries its formal charge, +0 included, or neutral atoms
    would match charged ones. MergeQueryHs drops the charge of atoms whose
    hydrogens it merges, so the charges are cleared before merging and then added
    back to every heavy atom in the same way. The charge cannot be left to the
    rest of the graph: a cation and an anion of the same element can have the same
    bonds, such as a carbocation and a carbanion.

    Parameters
    ----------
    mol: openff.toolkit.Molecule
        The molecule to create SMARTS for.
    idxs: tuple[int, ...]
        Indices of the atoms to map (and, by default, from which to extend).
    max_extend_distance: int, default -1
        Maximum number of bonds to extend from the starting atoms.
        If -1, include the entire molecule.
    extend_from: tuple[int, ...] | None, default None
        Indices of the atoms from which to extend. If None, extend from ``idxs``.
        The mapped atoms are always included. Has no effect if
        ``max_extend_distance`` is -1.

    Returns:
    -------
    str
        The SMARTS pattern with atom maps.
    """
    mol_rdkit = mol.to_rdkit()

    # Determine which atoms to include in the SMARTS
    if max_extend_distance == -1:
        # Include all atoms
        atoms_to_include = set(range(mol_rdkit.GetNumAtoms()))
    else:
        # Include atoms within max_extend_distance bonds from the starting atoms,
        # and always the mapped atoms
        atoms_to_include = set(idxs if extend_from is None else extend_from)
        for _ in range(max_extend_distance):
            new_atoms = set()
            for atom_idx in atoms_to_include:
                atom = mol_rdkit.GetAtomWithIdx(atom_idx)
                for neighbor in atom.GetNeighbors():
                    new_atoms.add(neighbor.GetIdx())
            atoms_to_include.update(new_atoms)
        atoms_to_include.update(idxs)

    # Map the key atoms, and give every other heavy atom a temporary map number so
    # that it can be traced back to the original molecule after atoms are removed
    # and the hydrogens are merged. Clear the formal charges, which MergeQueryHs
    # keeps for some atoms but not others, so that they can all be added back below
    edit_mol = Chem.RWMol(mol_rdkit)
    for atom in edit_mol.GetAtoms():  # type: ignore[no-untyped-call]
        atom.SetFormalCharge(0)
        if atom.GetAtomicNum() != 1:
            atom.SetAtomMapNum(_TEMPORARY_MAP_OFFSET + atom.GetIdx())
    for i, idx in enumerate(idxs):
        edit_mol.GetAtomWithIdx(idx).SetAtomMapNum(i + 1)

    # Remove atoms not in atoms_to_include (reverse order for indices)
    for atom_idx in sorted(
        set(range(mol_rdkit.GetNumAtoms())) - atoms_to_include, reverse=True
    ):
        edit_mol.RemoveAtom(atom_idx)

    # Merge non-mapped hydrogens into their heavy atoms to speed up SMARTS
    # matching, then round-trip through SMARTS so that every atom is a query atom
    # which can be expanded
    query_mol = Chem.MolFromSmarts(Chem.MolToSmarts(Chem.MergeQueryHs(edit_mol, True)))

    for atom in query_mol.GetAtoms():  # type: ignore[no-untyped-call]
        map_num = atom.GetAtomMapNum()
        if map_num == 0:  # an unmapped hydrogen that could not be merged
            continue
        if map_num >= _TEMPORARY_MAP_OFFSET:
            original_atom = mol_rdkit.GetAtomWithIdx(map_num - _TEMPORARY_MAP_OFFSET)
            atom.SetAtomMapNum(0)
        else:
            original_atom = mol_rdkit.GetAtomWithIdx(idxs[map_num - 1])

        if original_atom.GetAtomicNum() == 1:
            continue

        # MergeQueryHs wrote !H0 ... !H(n-1) for the n merged hydrogens. Extend this
        # lower bound to also count the mapped hydrogens in the pattern
        hydrogens_in_pattern = [
            n.GetIdx()
            for n in original_atom.GetNeighbors()
            if n.GetAtomicNum() == 1 and n.GetIdx() in atoms_to_include
        ]
        n_mapped = sum(idx in idxs for idx in hydrogens_in_pattern)
        n_merged = len(hydrogens_in_pattern) - n_mapped
        for count in range(n_merged, len(hydrogens_in_pattern)):
            atom.ExpandQuery(rdqueries.HCountEqualsQueryAtom(count, negate=True))
        atom.ExpandQuery(
            rdqueries.TotalDegreeEqualsQueryAtom(original_atom.GetTotalDegree())
        )
        atom.ExpandQuery(
            rdqueries.FormalChargeEqualsQueryAtom(original_atom.GetFormalCharge())
        )

    return Chem.MolToSmarts(query_mol)


def _create_smarts_for_handler(
    mol: openff.toolkit.Molecule,
    atom_indices: tuple[int, ...],
    handler_name: str,
    max_extend_distance: int,
) -> str:
    """Create the bespoke SMARTS for one valence term at a user setting.

    Parameters
    ----------
    mol : openff.toolkit.Molecule
        The molecule that contains the term.
    atom_indices : tuple[int, ...]
        The indices of the atoms in the term, in the order of the SMIRKS tags.
    handler_name : str
        The name of the parameter handler, for example ``"ProperTorsions"``.
    max_extend_distance : int
        The ``max_extend_distance`` setting for this handler. -1 means the whole
        molecule.

    Returns:
    -------
    str
        The SMARTS pattern for the term.
    """
    if handler_name != "ProperTorsions":
        return _create_smarts(mol, atom_indices, max_extend_distance)

    # Extend from the central bond, one bond further than the distance, so that
    # every torsion about a bond shares one environment. Otherwise torsions about
    # the same bond with different end atoms can be typed inconsistently in new
    # molecules.
    return _create_smarts(
        mol,
        atom_indices,
        max_extend_distance + 1 if max_extend_distance != -1 else -1,
        extend_from=atom_indices[1:3],
    )


def _remove_redundant_smarts(
    mols: openff.toolkit.Molecule | list[openff.toolkit.Molecule],
    force_field: openff.toolkit.ForceField,
    id_substring: str | None = None,
) -> openff.toolkit.ForceField:
    """Remove redundant SMARTS parameters that are not used by any molecule.

    This function labels all molecules with the force field and identifies which
    parameters are actually applied. Parameters that are not used by any molecule
    and have an ID containing the specified substring are removed. This works because
    the a given substructure should always be matched by the last equivalent mapped-SMARTS
    in the force field.

    Parameters
    ----------
    mols : openff.toolkit.Molecule | list[openff.toolkit.Molecule]
        Molecule or list of molecules to check parameter usage against
    force_field : openff.toolkit.ForceField
        Force field to remove redundant parameters from
    id_substring : str | None, default None
        Only remove parameters whose ID contains this substring.
        If None, no parameters are removed.

    Returns:
    -------
    openff.toolkit.ForceField
        Force field with redundant parameters removed
    """
    if id_substring is None:
        return force_field

    # Convert single molecule to list
    if isinstance(mols, openff.toolkit.Molecule):
        mols = [mols]

    # Create a copy to avoid modifying the original
    ff_copy = copy.deepcopy(force_field)

    # Label all molecules and collect used parameter IDs for each handler
    used_param_ids: dict[str, set[str]] = defaultdict(set)

    for mol in mols:
        labels = ff_copy.label_molecules(mol.to_topology())[0]
        for handler_name, param_dict in labels.items():
            for param in param_dict.values():
                used_param_ids[handler_name].add(param.id)

    # If no molecules, we need to check all handlers for bespoke parameters
    if not mols:
        # Get all handler names from the force field
        for handler_name in ff_copy.registered_parameter_handlers:
            used_param_ids[handler_name] = set()

    # Remove unused parameters that contain the id_substring
    for handler_name, used_ids in used_param_ids.items():
        handler = ff_copy.get_parameter_handler(handler_name)
        params_to_remove = []

        for param in handler.parameters:
            # Check if parameter has id_substring and is not used
            if id_substring in param.id and param.id not in used_ids:
                params_to_remove.append(param)

        # Remove the parameters
        for param in params_to_remove:
            handler._parameters.remove(param)
            logger.debug(
                f"Removed unused parameter {param.id} with SMIRKS {param.smirks} from {handler_name}"
            )

    return ff_copy


def _remove_stereochemical_information(
    mol: openff.toolkit.Molecule,
) -> openff.toolkit.Molecule:
    """Return a copy of ``mol`` with atom and bond stereochemistry removed."""
    mol_copy = copy.deepcopy(mol)

    had_atom_stereo = any(atom.stereochemistry is not None for atom in mol_copy.atoms)
    had_bond_stereo = any(
        getattr(bond, "_stereochemistry", None) is not None for bond in mol_copy.bonds
    )

    if had_atom_stereo or had_bond_stereo:
        warnings.warn(
            (
                "Input molecule contains stereochemical information that will be "
                "removed before bespoke type generation. This avoids toolkit "
                "disagreements between OpenEye and RDKit (see "
                "https://github.com/openforcefield/openff-toolkit/issues/146) that "
                "can otherwise cause type generation failures. The resulting types "
                "will match alternative stereoisomers, which should not be an issue "
                "for enantiomers unless torsion phase shifts are being trained. This "
                "may introduce some errors for diastereomers."
            ),
            UserWarning,
            stacklevel=2,
        )

    for atom in mol_copy.atoms:
        atom.stereochemistry = None

    for bond in mol_copy.bonds:
        bond._stereochemistry = None

    return mol_copy


def add_types_to_forcefield(
    mols: openff.toolkit.Molecule | list[openff.toolkit.Molecule],
    force_field: openff.toolkit.ForceField,
    type_generation_settings: dict[NonLinearValenceType, TypeGenerationSettings],
) -> openff.toolkit.ForceField:
    """Add bespoke types to a force field based on multiple molecules and type generation settings.

    Parameters
    ----------
    mols : openff.toolkit.Molecule | list[openff.toolkit.Molecule]
        Molecule or list of molecules to parameterize
    force_field : openff.toolkit.ForceField
        The base force field to add bespoke parameters to
    type_generation_settings : dict[NonLinearValenceType, TypeGenerationSettings]
        Settings for generating tagged SMARTS types for each valence type

    Returns:
    -------
    openff.toolkit.ForceField
        Force field with bespoke parameters added, deduplicated across all molecules
    """
    # Convert single molecule to list
    if isinstance(mols, openff.toolkit.Molecule):
        mols = [mols]

    mols_for_typing = [_remove_stereochemical_information(mol) for mol in mols]

    # Create a copy of the force field to avoid modifying the original
    ff_copy = copy.deepcopy(force_field)

    for handler_name, settings in type_generation_settings.items():
        parameter_handler = ff_copy.get_parameter_handler(handler_name)

        # Collect all SMARTS patterns from all molecules
        all_bespoke_smarts: list[str] = []
        smarts_to_param: dict[
            str, openff.toolkit.typing.engines.smirnoff.parameters.ParameterType
        ] = {}

        for mol in mols_for_typing:
            # Find all matches for this handler on the molecule
            matches = parameter_handler.find_matches(mol.to_topology())

            for match_key, match in matches.items():
                param = match.parameter_type
                atom_indices = match_key

                # Get the original parameter's SMIRKS
                original_smirks = param.smirks

                # Check if this parameter should be excluded
                if settings.exclude and original_smirks in settings.exclude:
                    continue

                # Check if this parameter should be included (if include list exists)
                if settings.include and original_smirks not in settings.include:
                    continue

                bespoke_smarts = _create_smarts_for_handler(
                    mol, atom_indices, handler_name, settings.max_extend_distance
                )

                if bespoke_smarts not in smarts_to_param:
                    all_bespoke_smarts.append(bespoke_smarts)
                    smarts_to_param[bespoke_smarts] = param

        logger.info(
            f"Generated {len(all_bespoke_smarts)} bespoke SMARTS patterns for handler {handler_name} across {len(mols_for_typing)} molecules."
        )

        # Add the SMARTS patterns to the handler
        handler_copy = copy.deepcopy(parameter_handler)

        for bespoke_smarts in all_bespoke_smarts:
            param = smarts_to_param[bespoke_smarts]

            # Create a new parameter dict based on the original parameter
            new_param_dict = {"smirks": bespoke_smarts}

            # Copy over all parameter attributes from the original
            for attr_name in param.to_dict().keys():
                if attr_name not in ["smirks", "id"]:
                    attr_value = getattr(param, attr_name)
                    new_param_dict[attr_name] = attr_value

            # Generate a unique ID for the new parameter
            counter = len(handler_copy.parameters) + 1
            new_param_dict["id"] = f"{handler_name[0].lower()}-bespoke-{counter}"

            # Add the new parameter to the handler
            _add_parameter_with_overwrite(handler_copy, new_param_dict)

        # Update the force field with the modified parameter handler
        ff_copy.deregister_parameter_handler(handler_name)
        ff_copy.register_parameter_handler(handler_copy)

    # Remove redundant parameters that are not used by any molecule
    ff_copy = _remove_redundant_smarts(mols_for_typing, ff_copy, id_substring="bespoke")

    return ff_copy


CHARGE_AVERAGING_TOLERANCE = 1e-3
"""Largest difference, in e, between molecules' charges for an atom which is averaged
without a warning."""


def _warn_about_charges_averaged_across_molecules(
    mols: list[openff.toolkit.Molecule],
    charges_by_smarts_and_mol: Mapping[str, Mapping[int, list[float]]],
) -> None:
    """Warn if molecules sharing a library charge SMARTS have different charges for it.

    Only molecules with the same graph (e.g. stereoisomers) share a SMARTS, as it spans
    the whole molecule. Each molecule's charges for a SMARTS are averaged first, so the
    usual averaging over symmetry-equivalent atoms of one molecule gives no warning.
    """
    largest_differences: dict[tuple[int, ...], float] = {}
    for charges_by_mol in charges_by_smarts_and_mol.values():
        if len(charges_by_mol) < 2:
            continue
        means = [sum(c) / len(c) for c in charges_by_mol.values()]
        difference = max(means) - min(means)
        if difference <= CHARGE_AVERAGING_TOLERANCE:
            continue
        key = tuple(sorted(charges_by_mol))
        largest_differences[key] = max(largest_differences.get(key, 0.0), difference)

    if not largest_differences:
        return
    lines = "\n".join(
        f"  - {', '.join(molecule_smiles(mols[i]) for i in indices)} "
        f"(largest difference {difference:.4f} e)"
        for indices, difference in largest_differences.items()
    )
    warnings.warn(
        "Library charges ignore stereochemistry, so these molecules share library "
        "charges. They have different partial charges for the same atoms, so the "
        f"charges were averaged over the molecules:\n{lines}",
        UserWarning,
        stacklevel=3,
    )


def add_library_charges_to_forcefield(
    mols: openff.toolkit.Molecule | list[openff.toolkit.Molecule],
    force_field: openff.toolkit.ForceField,
) -> openff.toolkit.ForceField:
    """Write per-atom ``LibraryCharges`` from molecules' partial charges into a force field.

    For each atom of each molecule a bespoke single-tagged-atom SMARTS spanning the
    whole molecule is generated using the same machinery as the valence types (see
    :func:`add_types_to_forcefield`). The charge assigned to each SMARTS is the mean
    of the partial charges of all atoms that produce it (i.e. symmetry-equivalent
    atoms), which both symmetrises equivalent atoms and preserves the total molecular
    charge exactly.

    Stereo is ignored, so stereoisomers share their library charges. If they were given
    different charges for the same atom, those charges are averaged too, and a warning
    names the molecules affected.

    Because the SMARTS spans the whole molecule, each one only matches its own
    symmetry class, so every atom is covered by exactly one library charge and the net
    charge of the molecule is reproduced. This is required because OpenFF interchange
    does not renormalise charges: it only applies a ``LibraryCharges`` handler if it
    covers every atom of the molecule, and otherwise raises if the assigned charges do
    not sum to the formal charge. The non-tagged hydrogens are merged onto their heavy
    atoms by ``MergeQueryHs`` for fast SMARTS matching.

    Parameters
    ----------
    mols : openff.toolkit.Molecule | list[openff.toolkit.Molecule]
        Molecule or molecules with ``partial_charges`` set.
    force_field : openff.toolkit.ForceField
        The base force field to add the library charges to.

    Returns:
    -------
    openff.toolkit.ForceField
        A copy of the force field with bespoke library charges added, deduplicated
        across all molecules.
    """
    # Convert single molecule to list
    if isinstance(mols, openff.toolkit.Molecule):
        mols = [mols]

    # Validate partial charges before doing any work
    charges_per_mol: list[list[Quantity]] = []
    for mol in mols:
        if mol.partial_charges is None:
            raise ValueError(
                f"Molecule {molecule_smiles(mol)} is missing "
                "partial charges. Set Molecule.partial_charges before generating "
                "library charges."
            )

        charges = list(mol.partial_charges)
        charge_sum = sum(c.m_as(unit.elementary_charge) for c in charges)
        formal_sum = mol.total_charge.m_as(unit.elementary_charge)
        if abs(charge_sum - formal_sum) > 0.01:
            raise ValueError(
                f"Partial charges of molecule {molecule_smiles(mol)} "
                f"sum to {charge_sum:.4f} e, which differs from its formal charge of "
                f"{formal_sum:.4f} e by more than 0.01 e. Library charges would not "
                "produce an integral net charge. Please ensure that the partial charges "
                "are consistent with the formal charge of the molecule."
            )
        charges_per_mol.append(charges)

    # Strip stereochemistry so generated SMARTS match either stereoisomer (atom index
    # order is preserved by the copy, so the captured charges stay aligned).
    mols_for_typing = [_remove_stereochemical_information(mol) for mol in mols]

    ff_copy = copy.deepcopy(force_field)
    parameter_handler = ff_copy.get_parameter_handler("LibraryCharges")

    # Collect, for each unique whole-molecule SMARTS, the charges of every atom that
    # produces it (across all molecules) so they can be averaged. The dict preserves
    # insertion order, giving deterministic parameter ordering.
    charges_by_smarts: dict[str, list[float]] = defaultdict(list)
    # The same charges, split by the molecule they come from
    charges_by_smarts_and_mol: dict[str, dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for mol_index, (mol, charges) in enumerate(
        zip(mols_for_typing, charges_per_mol, strict=True)
    ):
        for atom_index in range(mol.n_atoms):
            smarts = _create_smarts(mol, (atom_index,), max_extend_distance=-1)
            charge = float(charges[atom_index].m_as(unit.elementary_charge))
            charges_by_smarts[smarts].append(charge)
            charges_by_smarts_and_mol[smarts][mol_index].append(charge)

    _warn_about_charges_averaged_across_molecules(mols, charges_by_smarts_and_mol)

    logger.info(
        f"Generated {len(charges_by_smarts)} bespoke library charge SMARTS patterns "
        f"across {len(mols_for_typing)} molecules."
    )

    handler_copy = copy.deepcopy(parameter_handler)

    for smarts, atom_charges in charges_by_smarts.items():
        mean_charge = sum(atom_charges) / len(atom_charges)

        counter = len(handler_copy.parameters) + 1
        new_param_dict = {
            "smirks": smarts,
            "charge1": mean_charge * unit.elementary_charge,
            "id": f"l-bespoke-{counter}",  # l for library charge
        }

        _add_parameter_with_overwrite(handler_copy, new_param_dict)

    ff_copy.deregister_parameter_handler("LibraryCharges")
    ff_copy.register_parameter_handler(handler_copy)

    # Remove any redundant parameters that are not used by any molecule
    ff_copy = _remove_redundant_smarts(mols_for_typing, ff_copy, id_substring="bespoke")

    return ff_copy
