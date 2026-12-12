"""Tests for the create_types module."""

import warnings

import numpy as np
import openff.interchange
import openff.toolkit
import pytest
from openff.toolkit import ForceField
from openff.units import unit
from rdkit import Chem

from presto.create_types import (
    _add_parameter_with_overwrite,
    _create_smarts,
    _create_smarts_for_handler,
    _remove_redundant_smarts,
    _remove_stereochemical_information,
    add_library_charges_to_forcefield,
    add_types_to_forcefield,
)
from presto.load_molecules import molecule_smiles
from presto.settings import TypeGenerationSettings
from presto.tests.conftest import SAGE


class TestAddParameterWithOverwrite:
    """Tests for the _add_parameter_with_overwrite function."""

    def test_add_new_parameter(self):
        """Test adding a new bond parameter to a handler."""
        ff = ForceField(SAGE)
        bond_handler = ff.get_parameter_handler("Bonds")

        original_count = len(bond_handler.parameters)

        # Use a SMIRKS that doesn't exist in the force field
        param_dict = {
            "smirks": "[#99:1]-[#99:2]",
            "id": "b-new-test",
            "length": 1.5 * openff.toolkit.unit.angstrom,
            "k": 500.0
            * openff.toolkit.unit.kilocalorie_per_mole
            / openff.toolkit.unit.angstrom**2,
        }

        _add_parameter_with_overwrite(bond_handler, param_dict)

        assert len(bond_handler.parameters) == original_count + 1
        added_param = bond_handler.parameters[-1]
        assert added_param.smirks == "[#99:1]-[#99:2]"
        assert added_param.id == "b-new-test"
        assert added_param.length.m_as("angstrom") == pytest.approx(1.5)
        assert added_param.k.m_as(
            "kilocalorie_per_mole / angstrom**2"
        ) == pytest.approx(500.0)

    def test_overwrite_existing_parameter(self):
        """Test overwriting an existing parameter with the same SMIRKS."""
        ff = ForceField(SAGE)
        bond_handler = ff.get_parameter_handler("Bonds")

        # Find an existing parameter to overwrite
        original_param = bond_handler.parameters[0]
        original_smirks = original_param.smirks
        original_count = len(bond_handler.parameters)
        original_id = original_param.id

        # Create a new parameter with the same SMIRKS but different values
        param_dict = {
            "smirks": original_smirks,
            "id": "b-overwrite",
            "length": 9.99 * openff.toolkit.unit.angstrom,
            "k": 999.0
            * openff.toolkit.unit.kilocalorie_per_mole
            / openff.toolkit.unit.angstrom**2,
        }

        _add_parameter_with_overwrite(bond_handler, param_dict)

        # Check that the parameter count hasn't changed
        assert len(bond_handler.parameters) == original_count

        # Check that the parameter was overwritten
        overwritten_param = bond_handler.get_parameter({"smirks": original_smirks})[0]
        assert overwritten_param.smirks == original_smirks
        assert overwritten_param.id == original_id  # ID should remain unchanged
        assert overwritten_param.length.m_as("angstrom") == pytest.approx(9.99)
        assert overwritten_param.k.m_as(
            "kilocalorie_per_mole / angstrom**2"
        ) == pytest.approx(999.0)

    def test_parameter_preserves_position_on_overwrite(self):
        """Test that overwriting a parameter preserves its position in the handler."""
        ff = ForceField(SAGE)
        bond_handler = ff.get_parameter_handler("Bonds")

        # Get the 5th parameter (arbitrary choice)
        target_index = 4
        original_param = bond_handler.parameters[target_index]
        original_smirks = original_param.smirks
        original_id = original_param.id

        # Save the parameters before and after for comparison
        param_before = bond_handler.parameters[target_index - 1]
        param_after = bond_handler.parameters[target_index + 1]

        param_dict = {
            "smirks": original_smirks,
            "id": "b-test-position",
            "length": 8.88 * openff.toolkit.unit.angstrom,
            "k": 888.0
            * openff.toolkit.unit.kilocalorie_per_mole
            / openff.toolkit.unit.angstrom**2,
        }

        _add_parameter_with_overwrite(bond_handler, param_dict)

        # Check that the parameter at the same index has been updated
        updated_param = bond_handler.parameters[target_index]
        assert updated_param.id == original_id  # ID should remain unchanged
        assert updated_param.smirks == original_smirks

        # Check that surrounding parameters are unchanged
        assert bond_handler.parameters[target_index - 1] is param_before
        assert bond_handler.parameters[target_index + 1] is param_after

    def test_add_multiple_new_parameters(self):
        """Test adding multiple new parameters sequentially."""
        ff = ForceField(SAGE)
        bond_handler = ff.get_parameter_handler("Bonds")

        original_count = len(bond_handler.parameters)

        param_dicts = [
            {
                "smirks": "[#97:1]-[#97:2]",
                "id": "b1",
                "length": 1.5 * openff.toolkit.unit.angstrom,
                "k": 500.0
                * openff.toolkit.unit.kilocalorie_per_mole
                / openff.toolkit.unit.angstrom**2,
            },
            {
                "smirks": "[#98:1]-[#98:2]",
                "id": "b2",
                "length": 1.4 * openff.toolkit.unit.angstrom,
                "k": 600.0
                * openff.toolkit.unit.kilocalorie_per_mole
                / openff.toolkit.unit.angstrom**2,
            },
            {
                "smirks": "[#99:1]-[#99:2]",
                "id": "b3",
                "length": 1.2 * openff.toolkit.unit.angstrom,
                "k": 800.0
                * openff.toolkit.unit.kilocalorie_per_mole
                / openff.toolkit.unit.angstrom**2,
            },
        ]

        for param_dict in param_dicts:
            _add_parameter_with_overwrite(bond_handler, param_dict)

        assert len(bond_handler.parameters) == original_count + 3
        for i, param_dict in enumerate(param_dicts):
            param = bond_handler.parameters[original_count + i]
            assert param.smirks == param_dict["smirks"]
            assert param.id == param_dict["id"]

    def test_mixed_add_and_overwrite(self):
        """Test a mix of adding new parameters and overwriting existing ones."""
        ff = ForceField(SAGE)
        bond_handler = ff.get_parameter_handler("Bonds")

        original_count = len(bond_handler.parameters)
        original_first_smirks = bond_handler.parameters[0].smirks
        original_first_id = bond_handler.parameters[0].id

        # Overwrite the first parameter
        overwrite_dict = {
            "smirks": original_first_smirks,
            "id": "b-overwrite",
            "length": 7.77 * openff.toolkit.unit.angstrom,
            "k": 777.0
            * openff.toolkit.unit.kilocalorie_per_mole
            / openff.toolkit.unit.angstrom**2,
        }
        _add_parameter_with_overwrite(bond_handler, overwrite_dict)

        # Add a new parameter
        new_dict = {
            "smirks": "[#97:1]-[#97:2]",
            "id": "b-new",
            "length": 3.33 * openff.toolkit.unit.angstrom,
            "k": 333.0
            * openff.toolkit.unit.kilocalorie_per_mole
            / openff.toolkit.unit.angstrom**2,
        }
        _add_parameter_with_overwrite(bond_handler, new_dict)

        # Check counts
        assert len(bond_handler.parameters) == original_count + 1

        # Check overwritten parameter
        overwritten_param = bond_handler.parameters[0]
        assert overwritten_param.id == original_first_id  # ID should remain unchanged

        # Check new parameter is at the end
        new_param = bond_handler.parameters[-1]
        assert new_param.id == "b-new"
        assert new_param.smirks == "[#97:1]-[#97:2]"


@pytest.mark.parametrize(
    "mol_mapped_smiles, idxs, max_extend_distance, expected_num_atoms, expected_smarts",
    [
        # Ethane, full extension
        (
            "[C:1]([C:2]([H:6])([H:7])[H:8])([H:3])([H:4])[H:5]",
            (0, 1),
            -1,
            2,
            "[#6&!H0&!H1&!H2&X4&+0:1]-[#6&!H0&!H1&!H2&X4&+0:2]",
        ),
        # Ethane, no extension
        (
            "[C:1]([C:2]([H:6])([H:7])[H:8])([H:3])([H:4])[H:5]",
            (0, 1),
            0,
            2,
            "[#6&X4&+0:1]-[#6&X4&+0:2]",
        ),
        # Ethane, extend 1 bond
        (
            "[C:1]([C:2]([H:6])([H:7])[H:8])([H:3])([H:4])[H:5]",
            (0, 1),
            1,
            2,
            "[#6&!H0&!H1&!H2&X4&+0:1]-[#6&!H0&!H1&!H2&X4&+0:2]",
        ),
        # Propane, angle, full extension
        (
            "[C:1]([C:2]([C:3]([H:9])([H:10])[H:11])([H:7])[H:8])([H:4])([H:5])[H:6]",
            (0, 1, 2),
            -1,
            3,
            "[#6&!H0&!H1&!H2&X4&+0:1]-[#6&!H0&!H1&X4&+0:2]-[#6&!H0&!H1&!H2&X4&+0:3]",
        ),
        # Butane, proper torsion, full extension
        (
            "[C:1]([C:2]([C:3]([C:4]([H:12])([H:13])[H:14])([H:10])[H:11])([H:8])[H:9])([H:5])([H:6])[H:7]",
            (0, 1, 2, 3),
            -1,
            4,
            "[#6&!H0&!H1&!H2&X4&+0:1]-[#6&!H0&!H1&X4&+0:2]-[#6&!H0&!H1&X4&+0:3]-[#6&!H0&!H1&!H2&X4&+0:4]",
        ),
        # Pyridine, full extension
        (
            "[c:1]1([H:7])[c:2]([H:8])[c:3]([H:9])[n:4][c:5]([H:10])[c:6]1[H:11]",
            (0, 1),
            -1,
            6,
            "[#6&!H0&X3&+0:1]1:[#6&!H0&X3&+0:2]:[#6&!H0&X3&+0]:[#7&X2&+0]:[#6&!H0&X3&+0]:[#6&!H0&X3&+0]:1",
        ),
        # Propane, bond, extend 1 bond: the boundary carbon has Hs outside the
        # pattern, so it gets no H count or degree
        (
            "[C:1]([C:2]([C:3]([H:9])([H:10])[H:11])([H:7])[H:8])([H:4])([H:5])[H:6]",
            (0, 1),
            1,
            3,
            "[#6&!H0&!H1&!H2&X4&+0:1]-[#6&!H0&!H1&X4&+0:2]-[#6&X4&+0]",
        ),
        # Pyridine, improper torsion, extend 2 bonds
        (
            "[c:1]1([H:7])[c:2]([H:8])[c:3]([H:9])[n:4][c:5]([H:10])[c:6]1[H:11]",
            (3, 4, 9, 5),
            2,
            7,  # Should include 1 hydrogen explicitly
            "[#6&!H0&X3&+0]1:[#6&X3&+0]:[#6&!H0&X3&+0]:[#7&X2&+0:1]:[#6&!H0&X3&+0:2](:[#6&!H0&X3&+0:4]:1)-[#1:3]",
        ),
    ],
)
def test_create_smarts(
    mol_mapped_smiles, idxs, max_extend_distance, expected_num_atoms, expected_smarts
):
    """Test the _create_smarts function with various molecules and parameters."""
    mol = openff.toolkit.Molecule.from_mapped_smiles(mol_mapped_smiles)

    smarts = _create_smarts(mol, idxs, max_extend_distance=max_extend_distance)

    # Parse the SMARTS to verify it's valid
    rdkit_mol = Chem.MolFromSmarts(smarts)
    assert rdkit_mol is not None

    # Check that the SMARTS includes the expected number of atoms
    assert rdkit_mol.GetNumAtoms() == expected_num_atoms

    # Check we have the expected atom maps
    atom_map_strings = [f":{i + 1}]" for i in range(len(idxs))]
    for atom_map in atom_map_strings:
        assert atom_map in smarts

    if expected_smarts is not None:
        assert smarts == expected_smarts


def _symmetry_class(rdkit_mol: Chem.Mol, atom_indices: tuple[int, ...]) -> tuple:
    """Return a key shared by symmetry-equivalent valence terms (either direction)."""
    ranks = list(Chem.CanonicalRankAtoms(rdkit_mol, breakTies=False))
    forward = tuple(ranks[i] for i in atom_indices)
    return min(forward, forward[::-1])


class TestExactAtomQueries:
    """Tests that bespoke SMARTS fix H counts and degrees where they can."""

    @pytest.mark.parametrize(
        "small_smiles, large_smiles",
        [
            ("CCC", "CCCC"),  # extra carbon on a CH3
            ("CSC", "CS(=O)C"),  # S can take an extra neighbour with the same H count
        ],
    )
    def test_whole_molecule_types_do_not_match_larger_molecules(
        self, small_smiles, large_smiles
    ):
        """Whole-molecule types only match the molecule they were made for."""
        small = openff.toolkit.Molecule.from_smiles(small_smiles)
        large = openff.toolkit.Molecule.from_smiles(large_smiles)

        # An H-C-X angle: the mapped H used to weaken the H count on its carbon
        smarts = _create_smarts(small, (3, 0, 1), max_extend_distance=-1)

        assert small.chemical_environment_matches(smarts)
        assert not large.chemical_environment_matches(smarts)

    def test_neutral_atoms_do_not_match_charged_atoms(self):
        """Neutral atoms get an explicit charge of +0.

        RDKit's ``MolToSmarts`` writes no charge for neutral atoms, and an atom
        with no charge in SMARTS matches any charge. Without the +0, the C-N type of trimethylamine matched the C-N bond of
        nitromethane, whose nitrogen is also bonded to three atoms but is charged.
        """
        amine = openff.toolkit.Molecule.from_smiles("CN(C)C")
        nitromethane = openff.toolkit.Molecule.from_smiles("C[N+](=O)[O-]")

        smarts = _create_smarts(amine, (0, 1), max_extend_distance=0)

        assert amine.chemical_environment_matches(smarts)
        assert not nitromethane.chemical_environment_matches(smarts)

    def test_cation_and_anion_with_the_same_graph_get_different_types(self):
        """A carbocation and a carbanion have the same bonds, but not the same type."""
        cation = openff.toolkit.Molecule.from_smiles("C[CH2+]")
        anion = openff.toolkit.Molecule.from_smiles("C[CH2-]")

        for mol, other in [(cation, anion), (anion, cation)]:
            smarts = _create_smarts(mol, (0, 1), max_extend_distance=-1)

            assert mol.chemical_environment_matches(smarts)
            assert not other.chemical_environment_matches(smarts)

    @pytest.mark.parametrize(
        "neutral_smiles, charged_smiles",
        [
            ("CCCCN", "CCCC[NH3+]"),  # amine and protonated amine
            ("CCCC(=O)O", "CCCC(=O)[O-]"),  # acid and carboxylate
            ("Cc1ccncc1", "Cc1cc[nH+]cc1"),  # pyridine and pyridinium
            ("NCCCCCC(=O)O", "[NH3+]CCCCCC(=O)[O-]"),  # amino acid and its zwitterion
        ],
    )
    @pytest.mark.parametrize("max_extend_distance", [0, 1, 2, -1])
    def test_charge_states_only_share_types_away_from_charged_atoms(
        self, neutral_smiles, charged_smiles, max_extend_distance
    ):
        """Charge states share types only for terms away from the charged atoms.

        A neutral form's types never match a term of the charged form whose pattern
        contains a charged atom, and never match at all at -1.
        """
        neutral = openff.toolkit.Molecule.from_smiles(neutral_smiles)
        charged = openff.toolkit.Molecule.from_smiles(charged_smiles)
        charged_rdkit = charged.to_rdkit()
        charged_atoms = {
            atom.GetIdx()
            for atom in charged_rdkit.GetAtoms()
            if atom.GetFormalCharge() != 0
        }

        n_shared = 0
        for bond in neutral.bonds:
            smarts = _create_smarts(
                neutral, (bond.atom1_index, bond.atom2_index), max_extend_distance
            )
            for match in charged_rdkit.GetSubstructMatches(
                Chem.MolFromSmarts(smarts), uniquify=False
            ):
                n_shared += 1
                assert not charged_atoms.intersection(match), smarts

        if max_extend_distance == -1:
            assert n_shared == 0
        else:
            assert n_shared > 0

    def test_edge_atoms_say_nothing_about_atoms_outside_the_pattern(self):
        """An edge atom's H count only counts the hydrogens in the pattern.

        The carbon of a benzene C-H bond has no hydrogens besides the tagged one, but
        its other neighbours are outside the pattern at distance 0. The type must not
        say whether they are hydrogens, so it also matches the C-H bonds of ethene.
        """
        benzene = openff.toolkit.Molecule.from_smiles("c1ccccc1")
        ethene = openff.toolkit.Molecule.from_smiles("C=C")
        c_h_bond = next(
            (bond.atom1_index, bond.atom2_index)
            for bond in benzene.bonds
            if bond.atom2.atomic_number == 1
        )

        smarts = _create_smarts(benzene, c_h_bond, max_extend_distance=0)

        assert len(ethene.chemical_environment_matches(smarts)) == 4

    @pytest.mark.parametrize(
        "smiles, max_extend_distance",
        [("CCCC", 1), ("CCCCC", 2)],
    )
    def test_one_torsion_type_per_symmetry_class(self, smiles, max_extend_distance):
        """Each symmetry class of torsions gets its own type.

        With H counts that ignored the tagged hydrogens, butane at n = 1 had 4 types
        for its 5 classes, because the type for the terminal H-C-C-H torsions also
        matched the central ones.
        """
        mol = openff.toolkit.Molecule.from_smiles(smiles)
        ff = ForceField(SAGE)
        settings = {
            "ProperTorsions": TypeGenerationSettings(
                max_extend_distance=max_extend_distance, exclude=[]
            )
        }

        ff_with_types = add_types_to_forcefield(mol, ff, settings)
        labels = ff_with_types.label_molecules(mol.to_topology())[0]["ProperTorsions"]

        rdkit_mol = mol.to_rdkit()
        ids_by_class: dict[tuple, set[str]] = {}
        for atom_indices, param in labels.items():
            ids_by_class.setdefault(
                _symmetry_class(rdkit_mol, atom_indices), set()
            ).add(param.id)

        assert all(len(ids) == 1 for ids in ids_by_class.values())
        all_ids = set.union(*ids_by_class.values())
        assert len(all_ids) == len(ids_by_class)

    @pytest.mark.parametrize(
        "smiles",
        [
            "CCC[NH3+]",  # protonated amine
            "c1cc[nH+]cc1",  # pyridinium
            "C[N+](=O)[O-]",  # nitro
            "CS(=O)c1ccccc1",  # sulfoxide and aromatic ring
            "CC(=O)[O-]",  # carboxylate
        ],
    )
    @pytest.mark.parametrize("max_extend_distance", [0, 1, 2, -1])
    def test_types_match_their_own_terms(self, smiles, max_extend_distance):
        """The type made for each valence term matches that term."""
        mol = openff.toolkit.Molecule.from_smiles(smiles, allow_undefined_stereo=True)
        ff = ForceField(SAGE)

        for handler_name in ["Bonds", "Angles", "ProperTorsions", "ImproperTorsions"]:
            handler = ff.get_parameter_handler(handler_name)
            for atom_indices in handler.find_matches(mol.to_topology()):
                smarts = _create_smarts(mol, atom_indices, max_extend_distance)
                assert tuple(atom_indices) in mol.chemical_environment_matches(
                    smarts
                ), (handler_name, atom_indices, smarts)


class TestProperTorsionsFromCentralBond:
    """Tests that proper torsion types are grown from the central bond."""

    def test_extend_from_has_no_effect_for_whole_molecule(self):
        """With -1 the whole molecule is used, wherever extension starts."""
        mol = openff.toolkit.Molecule.from_smiles("CC(C)CO")
        torsion = (0, 1, 3, 4)

        assert _create_smarts(mol, torsion, -1) == _create_smarts(
            mol, torsion, -1, extend_from=torsion[1:3]
        )

    def test_extend_from_central_atoms_at_zero(self):
        """A distance of 0 adds only the mapped atoms to the central atoms.

        This is the distance passed to ``_create_smarts``. No setting gives it for
        proper torsions, because ``_create_smarts_for_handler`` adds one to the
        setting.
        """
        # Propane H-C-C-C torsion: the central atoms are carbons 0 and 1
        mol = openff.toolkit.Molecule.from_mapped_smiles(
            "[C:1]([C:2]([C:3]([H:9])([H:10])[H:11])([H:7])[H:8])([H:4])([H:5])[H:6]"
        )

        smarts = _create_smarts(mol, (3, 0, 1, 2), 0, extend_from=(0, 1))

        assert Chem.MolFromSmarts(smarts).GetNumAtoms() == 4
        assert smarts == "[#6&!H0&X4&+0:2](-[#6&X4&+0:3]-[#6&X4&+0:4])-[#1:1]"

    def test_extend_from_central_atoms_at_one(self):
        """A distance of 1 includes and describes all neighbours of the central atoms.

        ``_create_smarts_for_handler`` passes this distance for a proper torsion
        setting of 0.
        """
        mol = openff.toolkit.Molecule.from_mapped_smiles(
            "[C:1]([C:2]([C:3]([H:9])([H:10])[H:11])([H:7])[H:8])([H:4])([H:5])[H:6]"
        )

        smarts = _create_smarts(mol, (3, 0, 1, 2), 1, extend_from=(0, 1))

        assert smarts == (
            "[#6&!H0&!H1&!H2&X4&+0:2](-[#6&!H0&!H1&X4&+0:3]-[#6&X4&+0:4])-[#1:1]"
        )

    def test_setting_of_zero_includes_all_neighbours_of_the_central_atoms(self):
        """A proper torsion setting of 0 extends one bond from the central atoms."""
        mol = openff.toolkit.Molecule.from_smiles("CCCC")
        settings = {
            "ProperTorsions": TypeGenerationSettings(max_extend_distance=0, exclude=[])
        }

        ff_with_types = add_types_to_forcefield(mol, ForceField(SAGE), settings)
        labels = ff_with_types.label_molecules(mol.to_topology())[0]["ProperTorsions"]

        n_atoms = []
        for torsion, param in labels.items():
            # Untagged hydrogens are merged, so the pattern holds the tagged atoms
            # and the heavy neighbours of the central atoms.
            heavy_neighbours = {
                neighbour.molecule_atom_index
                for central in torsion[1:3]
                for neighbour in mol.atom(central).bonded_atoms
                if neighbour.atomic_number != 1
            }
            expected = len(set(torsion) | heavy_neighbours)
            assert "bespoke" in param.id
            assert Chem.MolFromSmarts(param.smirks).GetNumAtoms() == expected
            n_atoms.append(expected)

        # The H-C-C-H torsions about the central bond bring in both end carbons.
        assert max(n_atoms) == 6

    @pytest.mark.parametrize("handler_name", ["Bonds", "Angles", "ImproperTorsions"])
    @pytest.mark.parametrize("max_extend_distance", [0, 1, -1])
    def test_other_handlers_use_the_setting_as_it_is(
        self, handler_name, max_extend_distance
    ):
        """Only proper torsions extend from the central atoms, one bond further."""
        mol = openff.toolkit.Molecule.from_smiles("CC(C)CO")
        atom_indices = (1, 0, 2, 3) if handler_name == "ImproperTorsions" else (0, 1, 2)
        atom_indices = atom_indices[:2] if handler_name == "Bonds" else atom_indices

        assert _create_smarts_for_handler(
            mol, atom_indices, handler_name, max_extend_distance
        ) == _create_smarts(mol, atom_indices, max_extend_distance)

    def test_torsions_about_a_bond_match_together(self):
        """Propane C-C-C-H and H-C-C-H types agree on whether they match isobutane."""
        propane = openff.toolkit.Molecule.from_mapped_smiles(
            "[C:1]([C:2]([C:3]([H:9])([H:10])[H:11])([H:7])[H:8])([H:4])([H:5])[H:6]"
        )
        isobutane = openff.toolkit.Molecule.from_smiles("CC(C)C")

        for torsion in [(2, 1, 0, 3), (6, 1, 0, 3)]:  # C-C-C-H and H-C-C-H
            smarts = _create_smarts_for_handler(propane, torsion, "ProperTorsions", 0)
            assert not isobutane.chemical_environment_matches(smarts), smarts

    @pytest.mark.parametrize(
        "training_smiles, new_smiles, max_extend_distance",
        [
            # Growing from all four torsion atoms mixed types on some bonds of
            # each of these
            ("CCCCC", "CCCCCC", 1),
            ("CCCCCC", "CCC(C)CCC", 1),
            ("c1ccccc1CC(=O)NC", "CCNC(=O)Cc1cccnc1", 0),
            ("c1ccccc1CC(=O)NC", "CCNC(=O)Cc1cccnc1", 1),
            ("c1ccccc1CC(=O)NC", "c1ccccc1CC(=O)NCC", 0),
            ("c1ccccc1CC(=O)NC", "c1ccccc1CC(=O)NCC", 1),
            ("CCOCC", "CCOC(C)C", 0),
            ("CC(=O)NCC", "CC(=O)NC(C)C", 0),
            ("CC(=O)NCC", "CC(=O)NC(C)C", 1),
        ],
    )
    def test_bonds_in_new_molecules_are_typed_consistently(
        self, training_smiles, new_smiles, max_extend_distance
    ):
        """Every torsion about a bond in a new molecule is bespoke, or none is.

        Bonds whose base types are excluded from type generation would be skipped
        as a whole. The default linear torsion exclusions cover whole bonds, and
        these molecules have none.
        """
        training_mol = openff.toolkit.Molecule.from_smiles(training_smiles)
        new_mol = openff.toolkit.Molecule.from_smiles(
            new_smiles, allow_undefined_stereo=True
        )
        ff = ForceField(SAGE)
        settings = {
            "ProperTorsions": TypeGenerationSettings(
                max_extend_distance=max_extend_distance, exclude=[]
            )
        }

        ff_with_types = add_types_to_forcefield(training_mol, ff, settings)
        labels = ff_with_types.label_molecules(new_mol.to_topology())[0][
            "ProperTorsions"
        ]

        bespoke_by_bond: dict[tuple[int, int], set[bool]] = {}
        for atom_indices, param in labels.items():
            bond = tuple(sorted(atom_indices[1:3]))
            bespoke_by_bond.setdefault(bond, set()).add("bespoke" in param.id)

        assert any(True in bespoke for bespoke in bespoke_by_bond.values())
        mixed = [bond for bond, bespoke in bespoke_by_bond.items() if len(bespoke) > 1]
        assert not mixed


class TestRemoveStereochemicalInformation:
    """Tests for the _remove_stereochemical_information helper."""

    @pytest.mark.parametrize("smiles", ["C[C@H](O)N", "F/C=C/F"])
    def test_returns_copy_with_stereo_removed(self, smiles):
        """Returns copy with stereo removed."""
        mol = openff.toolkit.Molecule.from_smiles(smiles)

        original_atom_stereo = [atom.stereochemistry for atom in mol.atoms]
        original_bond_stereo = [
            getattr(bond, "_stereochemistry", None) for bond in mol.bonds
        ]

        with pytest.warns(UserWarning, match="stereochemical information.*removed"):
            mol_stripped = _remove_stereochemical_information(mol)

        # Ensure a distinct molecule object is returned.
        assert mol_stripped is not mol

        # Original molecule should remain unchanged.
        assert [atom.stereochemistry for atom in mol.atoms] == original_atom_stereo
        assert [getattr(bond, "_stereochemistry", None) for bond in mol.bonds] == (
            original_bond_stereo
        )

        # Returned copy should have no atom or bond stereochemistry.
        assert all(atom.stereochemistry is None for atom in mol_stripped.atoms)
        assert all(
            getattr(bond, "_stereochemistry", None) is None
            for bond in mol_stripped.bonds
        )

    def test_no_warning_for_non_stereochemical_molecule(self):
        """No warning for non stereochemical molecule."""
        mol = openff.toolkit.Molecule.from_smiles("CCO")

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            mol_stripped = _remove_stereochemical_information(mol)

        assert len(record) == 0
        assert mol_stripped is not mol


class TestRemoveRedundantSmarts:
    """Tests for the _remove_redundant_smarts function."""

    def test_removes_unused_bespoke_parameters(self):
        """Test that unused parameters with id_substring are removed."""
        mol = openff.toolkit.Molecule.from_smiles("CCO")  # Ethanol
        ff = openff.toolkit.ForceField(SAGE)

        # Add a bespoke parameter that will be used
        bond_handler = ff.get_parameter_handler("Bonds")
        labels = bond_handler.find_matches(mol.to_topology())
        first_bond_indices = next(iter(labels.keys()))

        # Create a SMARTS that matches ethanol
        used_smarts = _create_smarts(mol, first_bond_indices, max_extend_distance=-1)
        used_param = {
            "smirks": used_smarts,
            "id": "b-bespoke-used",
            "length": 1.5 * openff.toolkit.unit.angstrom,
            "k": 500.0
            * openff.toolkit.unit.kilocalorie_per_mole
            / openff.toolkit.unit.angstrom**2,
        }
        _add_parameter_with_overwrite(bond_handler, used_param)

        # Add a bespoke parameter that won't be used (element 99 doesn't exist in ethanol)
        unused_param = {
            "smirks": "[#99:1]-[#99:2]",
            "id": "b-bespoke-unused",
            "length": 1.2 * openff.toolkit.unit.angstrom,
            "k": 600.0
            * openff.toolkit.unit.kilocalorie_per_mole
            / openff.toolkit.unit.angstrom**2,
        }
        _add_parameter_with_overwrite(bond_handler, unused_param)

        original_count = len(bond_handler.parameters)

        # Remove redundant parameters
        ff_cleaned = _remove_redundant_smarts(mol, ff, id_substring="bespoke")

        # Check that the unused parameter was removed
        cleaned_handler = ff_cleaned.get_parameter_handler("Bonds")
        new_count = len(cleaned_handler.parameters)

        assert new_count == original_count - 1

        # Check that the used parameter is still there
        param_ids = [p.id for p in cleaned_handler.parameters]
        assert "b-bespoke-used" in param_ids
        assert "b-bespoke-unused" not in param_ids

    def test_does_not_remove_non_bespoke_parameters(self):
        """Test that parameters without id_substring are never removed."""
        mol = openff.toolkit.Molecule.from_smiles("C")  # Methane (very simple)
        ff = openff.toolkit.ForceField(SAGE)

        original_bond_count = len(ff.get_parameter_handler("Bonds").parameters)

        # This should not remove any original parameters even if some are unused
        ff_cleaned = _remove_redundant_smarts(mol, ff, id_substring="bespoke")

        # Original parameters should be unchanged (they don't have "bespoke" in their id)
        new_bond_count = len(ff_cleaned.get_parameter_handler("Bonds").parameters)
        assert new_bond_count == original_bond_count

    def test_multiple_molecules_keeps_if_used_by_any(self):
        """Test that parameter is kept if used by any molecule."""
        mol1 = openff.toolkit.Molecule.from_smiles("CC")  # Ethane
        mol2 = openff.toolkit.Molecule.from_smiles("CCO")  # Ethanol

        ff = openff.toolkit.ForceField(SAGE)
        bond_handler = ff.get_parameter_handler("Bonds")

        # Create a SMARTS that matches ethanol but not ethane
        labels = bond_handler.find_matches(mol2.to_topology())
        # Find the C-O bond
        co_bond = None
        for bond_indices, _match in labels.items():
            atoms = [mol2.atoms[i] for i in bond_indices]
            if (atoms[0].atomic_number == 6 and atoms[1].atomic_number == 8) or (
                atoms[0].atomic_number == 8 and atoms[1].atomic_number == 6
            ):
                co_bond = bond_indices
                break

        assert co_bond is not None, "Could not find C-O bond in ethanol"

        ethanol_specific_smarts = _create_smarts(mol2, co_bond, max_extend_distance=-1)
        ethanol_param = {
            "smirks": ethanol_specific_smarts,
            "id": "b-bespoke-ethanol",
            "length": 1.4 * openff.toolkit.unit.angstrom,
            "k": 550.0
            * openff.toolkit.unit.kilocalorie_per_mole
            / openff.toolkit.unit.angstrom**2,
        }
        _add_parameter_with_overwrite(bond_handler, ethanol_param)

        # Remove redundant - should keep ethanol param since mol2 uses it
        ff_cleaned = _remove_redundant_smarts([mol1, mol2], ff, id_substring="bespoke")

        param_ids = [p.id for p in ff_cleaned.get_parameter_handler("Bonds").parameters]
        assert "b-bespoke-ethanol" in param_ids

    def test_none_id_substring_does_nothing(self):
        """Test that passing None for id_substring doesn't remove anything."""
        mol = openff.toolkit.Molecule.from_smiles("CCO")
        ff = openff.toolkit.ForceField(SAGE)

        bond_handler = ff.get_parameter_handler("Bonds")

        # Add an unused bespoke parameter
        unused_param = {
            "smirks": "[#99:1]-[#99:2]",
            "id": "b-bespoke-unused",
            "length": 1.2 * openff.toolkit.unit.angstrom,
            "k": 600.0
            * openff.toolkit.unit.kilocalorie_per_mole
            / openff.toolkit.unit.angstrom**2,
        }
        _add_parameter_with_overwrite(bond_handler, unused_param)

        original_count = len(bond_handler.parameters)

        # Call with id_substring=None
        ff_result = _remove_redundant_smarts(mol, ff, id_substring=None)

        # Nothing should be removed
        assert (
            len(ff_result.get_parameter_handler("Bonds").parameters) == original_count
        )

    def test_empty_molecule_list(self):
        """Test with empty molecule list."""
        ff = openff.toolkit.ForceField(SAGE)

        bond_handler = ff.get_parameter_handler("Bonds")

        # Add a bespoke parameter
        bespoke_param = {
            "smirks": "[#99:1]-[#99:2]",
            "id": "b-bespoke-test",
            "length": 1.2 * openff.toolkit.unit.angstrom,
            "k": 600.0
            * openff.toolkit.unit.kilocalorie_per_mole
            / openff.toolkit.unit.angstrom**2,
        }
        _add_parameter_with_overwrite(bond_handler, bespoke_param)

        original_count = len(bond_handler.parameters)

        # Call with empty list - should remove the bespoke parameter since nothing uses it
        ff_cleaned = _remove_redundant_smarts([], ff, id_substring="bespoke")

        new_count = len(ff_cleaned.get_parameter_handler("Bonds").parameters)
        assert new_count == original_count - 1

    def test_single_molecule_as_object(self):
        """Test that single molecule (not in list) works correctly."""
        mol = openff.toolkit.Molecule.from_smiles("CCO")
        ff = openff.toolkit.ForceField(SAGE)

        bond_handler = ff.get_parameter_handler("Bonds")

        # Add unused parameter
        unused_param = {
            "smirks": "[#99:1]-[#99:2]",
            "id": "b-bespoke-unused",
            "length": 1.2 * openff.toolkit.unit.angstrom,
            "k": 600.0
            * openff.toolkit.unit.kilocalorie_per_mole
            / openff.toolkit.unit.angstrom**2,
        }
        _add_parameter_with_overwrite(bond_handler, unused_param)

        original_count = len(bond_handler.parameters)

        # Pass single molecule, not list
        ff_cleaned = _remove_redundant_smarts(mol, ff, id_substring="bespoke")

        new_count = len(ff_cleaned.get_parameter_handler("Bonds").parameters)
        assert new_count == original_count - 1

    def test_multiple_handlers(self):
        """Test that redundancy removal works across multiple handlers."""
        mol = openff.toolkit.Molecule.from_smiles("CC")
        ff = openff.toolkit.ForceField(SAGE)

        # Add unused parameters to multiple handlers
        bond_handler = ff.get_parameter_handler("Bonds")
        angle_handler = ff.get_parameter_handler("Angles")

        unused_bond = {
            "smirks": "[#99:1]-[#99:2]",
            "id": "b-bespoke-unused",
            "length": 1.2 * openff.toolkit.unit.angstrom,
            "k": 600.0
            * openff.toolkit.unit.kilocalorie_per_mole
            / openff.toolkit.unit.angstrom**2,
        }
        _add_parameter_with_overwrite(bond_handler, unused_bond)

        unused_angle = {
            "smirks": "[#99:1]-[#99:2]-[#99:3]",
            "id": "a-bespoke-unused",
            "angle": 120.0 * openff.toolkit.unit.degree,
            "k": 100.0
            * openff.toolkit.unit.kilocalorie_per_mole
            / openff.toolkit.unit.radian**2,
        }
        _add_parameter_with_overwrite(angle_handler, unused_angle)

        original_bond_count = len(bond_handler.parameters)
        original_angle_count = len(angle_handler.parameters)

        # Remove redundant from both handlers
        ff_cleaned = _remove_redundant_smarts(mol, ff, id_substring="bespoke")

        # Both should have removed the unused parameter
        assert (
            len(ff_cleaned.get_parameter_handler("Bonds").parameters)
            == original_bond_count - 1
        )
        assert (
            len(ff_cleaned.get_parameter_handler("Angles").parameters)
            == original_angle_count - 1
        )


class TestAddTypesToForcefield:
    """Tests for the add_types_to_forcefield function."""

    def test_basic_usage(self):
        """Test basic usage with benzene."""
        mol = openff.toolkit.Molecule.from_smiles("c1ccccc1")
        ff = openff.toolkit.ForceField(SAGE)

        # Get original counts
        original_bond_count = len(ff.get_parameter_handler("Bonds").parameters)
        original_angle_count = len(ff.get_parameter_handler("Angles").parameters)

        # Define type generation settings
        type_gen_settings = {
            "Bonds": TypeGenerationSettings(max_extend_distance=-1, exclude=[]),
            "Angles": TypeGenerationSettings(max_extend_distance=-1, exclude=[]),
        }

        # Add types
        ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)

        # Check that new parameters were added
        new_bond_count = len(ff_with_types.get_parameter_handler("Bonds").parameters)
        new_angle_count = len(ff_with_types.get_parameter_handler("Angles").parameters)

        assert new_bond_count > original_bond_count
        assert new_angle_count > original_angle_count

        # Verify original force field is unchanged
        assert len(ff.get_parameter_handler("Bonds").parameters) == original_bond_count

    def test_with_exclusions(self):
        """Test with excluded SMIRKS patterns."""
        mol = openff.toolkit.Molecule.from_smiles("CCO")
        ff = openff.toolkit.ForceField(SAGE)

        # Get a parameter to exclude
        bond_handler = ff.get_parameter_handler("Bonds")
        original_count = len(bond_handler.parameters)

        # Find what SMIRKS patterns match our molecule
        matches = bond_handler.find_matches(mol.to_topology())
        if matches:
            # Get one SMIRKS to exclude
            first_match = next(iter(matches.values()))
            excluded_smirks = first_match.parameter_type.smirks

            # Define settings with exclusion
            type_gen_settings = {
                "Bonds": TypeGenerationSettings(
                    max_extend_distance=-1, exclude=[excluded_smirks]
                ),
            }

            # Add types
            ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)

            new_count = len(ff_with_types.get_parameter_handler("Bonds").parameters)

            # Should add some parameters, but fewer than without exclusions
            assert new_count > original_count

    def test_multiple_handlers(self):
        """Test adding types to multiple handlers."""
        mol = openff.toolkit.Molecule.from_smiles("CC")
        ff = openff.toolkit.ForceField(SAGE)

        # Get original counts for multiple handlers
        original_counts = {
            "Bonds": len(ff.get_parameter_handler("Bonds").parameters),
            "Angles": len(ff.get_parameter_handler("Angles").parameters),
            "ProperTorsions": len(
                ff.get_parameter_handler("ProperTorsions").parameters
            ),
        }

        # Define settings for all three handlers
        type_gen_settings = {
            "Bonds": TypeGenerationSettings(max_extend_distance=1, exclude=[]),
            "Angles": TypeGenerationSettings(max_extend_distance=1, exclude=[]),
            "ProperTorsions": TypeGenerationSettings(max_extend_distance=1, exclude=[]),
        }

        # Add types
        ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)

        # Check that all handlers got new parameters
        for handler_name in ["Bonds", "Angles", "ProperTorsions"]:
            new_count = len(
                ff_with_types.get_parameter_handler(handler_name).parameters
            )
            assert new_count >= original_counts[handler_name]

    def test_force_field_not_modified(self):
        """Test that original force field is not modified."""
        mol = openff.toolkit.Molecule.from_smiles("CC")
        ff = openff.toolkit.ForceField(SAGE)

        original_bond_count = len(ff.get_parameter_handler("Bonds").parameters)

        type_gen_settings = {
            "Bonds": TypeGenerationSettings(max_extend_distance=-1, exclude=[]),
        }

        # Add types
        ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)

        # Original should be unchanged
        assert len(ff.get_parameter_handler("Bonds").parameters) == original_bond_count
        # New should have more parameters
        assert (
            len(ff_with_types.get_parameter_handler("Bonds").parameters)
            > original_bond_count
        )

    def test_empty_settings(self):
        """Test with empty type generation settings."""
        mol = openff.toolkit.Molecule.from_smiles("CC")
        ff = openff.toolkit.ForceField(SAGE)

        original_bond_count = len(ff.get_parameter_handler("Bonds").parameters)

        # Empty settings - should not add any parameters
        type_gen_settings = {}

        ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)

        # Should be unchanged
        new_bond_count = len(ff_with_types.get_parameter_handler("Bonds").parameters)
        assert new_bond_count == original_bond_count

    def test_different_extension_distances(self):
        """Test with different max_extend_distance values."""
        mol = openff.toolkit.Molecule.from_smiles("CCCC")
        ff = openff.toolkit.ForceField(SAGE)

        original_count = len(ff.get_parameter_handler("Bonds").parameters)

        # Test with no extension. With max_extend_distance=1 every heavy atom of
        # butane is fully described, so it gives the same types as -1
        type_gen_settings_limited = {
            "Bonds": TypeGenerationSettings(max_extend_distance=0, exclude=[]),
        }
        ff_limited = add_types_to_forcefield(mol, ff, type_gen_settings_limited)
        count_limited = len(ff_limited.get_parameter_handler("Bonds").parameters)

        # Test with full extension
        type_gen_settings_full = {
            "Bonds": TypeGenerationSettings(max_extend_distance=-1, exclude=[]),
        }
        ff_full = add_types_to_forcefield(mol, ff, type_gen_settings_full)
        count_full = len(ff_full.get_parameter_handler("Bonds").parameters)

        # Both should add parameters
        assert count_limited > original_count
        assert count_full > original_count

        # Full extension should add more parameters
        assert count_full > count_limited

    @pytest.mark.parametrize("smiles", ["C[C@H](O)N", "F/C=C/F", "O=[S@@](C)c1ccccc1"])
    def test_stereochemistry_removed_on_copy_with_warning(self, smiles):
        """Stereo should be stripped on copied molecules and emit a warning."""
        mol = openff.toolkit.Molecule.from_smiles(smiles)
        ff = openff.toolkit.ForceField(SAGE)

        original_atom_stereo = [atom.stereochemistry for atom in mol.atoms]
        original_bond_stereo = [
            getattr(bond, "_stereochemistry", None) for bond in mol.bonds
        ]

        type_gen_settings = {
            "Bonds": TypeGenerationSettings(max_extend_distance=-1, exclude=[]),
        }

        with pytest.warns(UserWarning, match="stereochemical information.*removed"):
            ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)

        # Ensure original molecule stereochemistry was not modified in place.
        assert [atom.stereochemistry for atom in mol.atoms] == original_atom_stereo
        assert [
            getattr(bond, "_stereochemistry", None) for bond in mol.bonds
        ] == original_bond_stereo

        # Sanity check that type generation still succeeded.
        assert isinstance(ff_with_types, openff.toolkit.ForceField)


class TestAddTypesToForcefieldExtended:
    """Extended tests for add_types_to_forcefield function."""

    def test_with_include_restrictions(self):
        """Test add_types_to_forcefield with include restrictions."""
        mol = openff.toolkit.Molecule.from_smiles("CCO")
        ff = openff.toolkit.ForceField(SAGE)

        # Get a specific SMIRKS to include
        bond_handler = ff.get_parameter_handler("Bonds")
        matches = bond_handler.find_matches(mol.to_topology())
        if matches:
            first_match = next(iter(matches.values()))
            included_smirks = first_match.parameter_type.smirks

            type_gen_settings = {
                "Bonds": TypeGenerationSettings(
                    max_extend_distance=-1, include=[included_smirks]
                ),
            }

            ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)

            # Should have added some parameters
            new_handler = ff_with_types.get_parameter_handler("Bonds")
            bespoke_params = [p for p in new_handler.parameters if "bespoke" in p.id]
            assert len(bespoke_params) > 0

    def test_multiple_molecules_deduplication(self):
        """Test that identical substructures across molecules are deduplicated."""
        mol1 = openff.toolkit.Molecule.from_smiles("CC")
        mol2 = openff.toolkit.Molecule.from_smiles("CCC")
        ff = openff.toolkit.ForceField(SAGE)

        type_gen_settings = {
            "Bonds": TypeGenerationSettings(max_extend_distance=-1, exclude=[]),
        }

        # Add types for both molecules
        ff_with_types = add_types_to_forcefield([mol1, mol2], ff, type_gen_settings)

        bond_handler = ff_with_types.get_parameter_handler("Bonds")

        # Check for duplicate SMIRKS patterns
        smirks_seen = set()
        for param in bond_handler.parameters:
            if "bespoke" in param.id:
                assert param.smirks not in smirks_seen, (
                    f"Duplicate SMIRKS: {param.smirks}"
                )
                smirks_seen.add(param.smirks)

    def test_single_molecule_as_object_vs_list(self):
        """Test that single molecule works both as object and as list."""
        mol = openff.toolkit.Molecule.from_smiles("CC")
        ff = openff.toolkit.ForceField(SAGE)

        type_gen_settings = {
            "Bonds": TypeGenerationSettings(max_extend_distance=-1, exclude=[]),
        }

        # As single object
        ff_single = add_types_to_forcefield(mol, ff, type_gen_settings)

        # As list
        ff_list = add_types_to_forcefield([mol], ff, type_gen_settings)

        # Should have same number of parameters
        single_count = len(ff_single.get_parameter_handler("Bonds").parameters)
        list_count = len(ff_list.get_parameter_handler("Bonds").parameters)

        assert single_count == list_count

    def test_complex_molecule_types(self):
        """Test with a more complex molecule."""
        mol = openff.toolkit.Molecule.from_smiles("c1ccccc1CCO")
        ff = openff.toolkit.ForceField(SAGE)

        type_gen_settings = {
            "Bonds": TypeGenerationSettings(max_extend_distance=1, exclude=[]),
            "Angles": TypeGenerationSettings(max_extend_distance=1, exclude=[]),
        }

        ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)

        # Should have added parameters
        bond_bespoke = [
            p
            for p in ff_with_types.get_parameter_handler("Bonds").parameters
            if "bespoke" in p.id
        ]
        angle_bespoke = [
            p
            for p in ff_with_types.get_parameter_handler("Angles").parameters
            if "bespoke" in p.id
        ]

        assert len(bond_bespoke) > 0
        assert len(angle_bespoke) > 0

    def test_varied_max_extend_distances(self):
        """Test different max_extend_distance for different handlers."""
        mol = openff.toolkit.Molecule.from_smiles("CCCC")
        ff = openff.toolkit.ForceField(SAGE)

        # Different extension distances
        type_gen_settings = {
            "Bonds": TypeGenerationSettings(max_extend_distance=0, exclude=[]),
            "Angles": TypeGenerationSettings(max_extend_distance=-1, exclude=[]),
        }

        ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)

        # Both should have added something
        bond_handler = ff_with_types.get_parameter_handler("Bonds")
        angle_handler = ff_with_types.get_parameter_handler("Angles")

        bond_bespoke = [p for p in bond_handler.parameters if "bespoke" in p.id]
        angle_bespoke = [p for p in angle_handler.parameters if "bespoke" in p.id]

        assert len(bond_bespoke) > 0
        assert len(angle_bespoke) > 0

    def test_multiple_molecules_different_sizes(self):
        """Test with molecules of very different sizes."""
        mols = [
            openff.toolkit.Molecule.from_smiles("C"),  # Methane
            openff.toolkit.Molecule.from_smiles("CCCCCCCC"),  # Octane
            openff.toolkit.Molecule.from_smiles("c1ccccc1"),  # Benzene
        ]
        ff = openff.toolkit.ForceField(SAGE)

        type_gen_settings = {
            "Bonds": TypeGenerationSettings(max_extend_distance=-1, exclude=[]),
        }

        ff_with_types = add_types_to_forcefield(mols, ff, type_gen_settings)

        bond_handler = ff_with_types.get_parameter_handler("Bonds")
        bespoke_params = [p for p in bond_handler.parameters if "bespoke" in p.id]

        # Should have generated parameters for all molecules
        assert len(bespoke_params) > 0

    @pytest.mark.parametrize(
        "smiles",
        [
            "CCO",
            "c1ccccc1",
            "C[C@H](O)N",
            "O=[S@@](C)c1ccccc1",
        ],
    )
    def test_molecule_assigned_only_bespoke_valence_types(self, smiles):
        """Generated FF should assign only bespoke valence parameters."""
        mol = openff.toolkit.Molecule.from_smiles(smiles)
        ff = openff.toolkit.ForceField(SAGE)

        valence_handlers = (
            "Bonds",
            "Angles",
            "ProperTorsions",
            "ImproperTorsions",
        )
        type_gen_settings = {
            handler: TypeGenerationSettings(max_extend_distance=-1, exclude=[])
            for handler in valence_handlers
        }

        ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)
        labels_by_handler = ff_with_types.label_molecules(mol.to_topology())[0]

        for handler_name in valence_handlers:
            labels = labels_by_handler[handler_name]
            if len(labels) == 0:
                continue
            assert all("bespoke" in param.id for param in labels.values()), (
                f"Found non-bespoke assignment in {handler_name} for {smiles}"
            )

    @pytest.mark.parametrize(
        "smiles",
        [
            "CC",
            "c1ccccc1",
            "O=[S@@](C)c1ccccc1",
        ],
    )
    def test_add_types_increases_parameter_count(self, smiles):
        """add_types_to_forcefield should increase counts for matching valence handlers."""
        mol = openff.toolkit.Molecule.from_smiles(smiles)
        ff = openff.toolkit.ForceField(SAGE)

        valence_handlers = (
            "Bonds",
            "Angles",
            "ProperTorsions",
            "ImproperTorsions",
        )

        type_gen_settings = {
            handler: TypeGenerationSettings(max_extend_distance=-1, exclude=[])
            for handler in valence_handlers
        }

        original_counts = {
            handler: len(ff.get_parameter_handler(handler).parameters)
            for handler in valence_handlers
        }
        match_counts = {
            handler: len(
                ff.get_parameter_handler(handler).find_matches(mol.to_topology())
            )
            for handler in valence_handlers
        }

        ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)

        for handler in valence_handlers:
            new_count = len(ff_with_types.get_parameter_handler(handler).parameters)
            if match_counts[handler] > 0:
                assert new_count > original_counts[handler], (
                    f"No bespoke {handler} parameters added for {smiles}"
                )
            else:
                assert new_count == original_counts[handler]


class TestEdgeCases:
    """Test edge cases and corner cases."""

    def test_empty_force_field_handlers(self):
        """Test behavior with minimal force field."""
        mol = openff.toolkit.Molecule.from_smiles("C")
        ff = openff.toolkit.ForceField(SAGE)

        # Try with handler that has few matches
        type_gen_settings = {
            "ImproperTorsions": TypeGenerationSettings(
                max_extend_distance=-1, exclude=[]
            ),
        }

        ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)

        # Should not crash
        assert isinstance(ff_with_types, openff.toolkit.ForceField)

    def test_molecule_with_no_matching_parameters(self):
        """Test with parameter handlers that don't match the molecule."""
        mol = openff.toolkit.Molecule.from_smiles("C")  # No proper torsions
        ff = openff.toolkit.ForceField(SAGE)

        type_gen_settings = {
            "ProperTorsions": TypeGenerationSettings(
                max_extend_distance=-1, exclude=[]
            ),
        }

        ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)

        # Should complete without error
        torsion_handler = ff_with_types.get_parameter_handler("ProperTorsions")
        bespoke_torsions = [p for p in torsion_handler.parameters if "bespoke" in p.id]

        # Methane has no proper torsions, so no bespoke parameters
        assert len(bespoke_torsions) == 0

    def test_very_small_max_extend_distance(self):
        """Test with max_extend_distance=0."""
        mol = openff.toolkit.Molecule.from_smiles("CCCCCC")
        ff = openff.toolkit.ForceField(SAGE)

        type_gen_settings = {
            "Bonds": TypeGenerationSettings(max_extend_distance=0, exclude=[]),
        }

        ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)

        # Should create very specific SMARTS patterns
        bond_handler = ff_with_types.get_parameter_handler("Bonds")
        bespoke_params = [p for p in bond_handler.parameters if "bespoke" in p.id]

        assert len(bespoke_params) > 0

    def test_charged_molecule(self):
        """Test with a charged molecule."""
        mol = openff.toolkit.Molecule.from_smiles("[NH4+]")
        ff = openff.toolkit.ForceField(SAGE)

        type_gen_settings = {
            "Bonds": TypeGenerationSettings(max_extend_distance=-1, exclude=[]),
        }

        ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)

        # Should handle charged molecules
        bond_handler = ff_with_types.get_parameter_handler("Bonds")
        assert len(bond_handler.parameters) > 0

    def test_aromatic_molecule(self):
        """Test with aromatic molecule."""
        mol = openff.toolkit.Molecule.from_smiles("c1ccccc1")
        ff = openff.toolkit.ForceField(SAGE)

        type_gen_settings = {
            "Bonds": TypeGenerationSettings(max_extend_distance=-1, exclude=[]),
        }

        ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)

        bond_handler = ff_with_types.get_parameter_handler("Bonds")
        bespoke_params = [p for p in bond_handler.parameters if "bespoke" in p.id]

        # Should create aromatic SMARTS
        assert len(bespoke_params) > 0

        # Check that at least one parameter contains aromatic notation
        aromatic_found = any(":" in p.smirks for p in bespoke_params)
        assert aromatic_found

    def test_molecule_with_stereochemistry(self):
        """Test with stereochemistry."""
        mol = openff.toolkit.Molecule.from_smiles("C[C@H](O)N")
        ff = openff.toolkit.ForceField(SAGE)

        type_gen_settings = {
            "Bonds": TypeGenerationSettings(max_extend_distance=-1, exclude=[]),
        }

        ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)

        # Should handle stereochemistry without error
        bond_handler = ff_with_types.get_parameter_handler("Bonds")
        assert len(bond_handler.parameters) > 0

    def test_chiral_sulfoxide(self):
        """Test with chiral sulfoxide O=[S@@](C)c1ccccc1.

        This test checks that bespoke parameters are correctly generated for
        the sulfoxide functional group with stereochemistry. This is tricky with
        OpenEye in the env because RDKit and OpenEye handle sulfoxide stereochemistry
        differently, so it's important to check we get usable types.
        """
        mol = openff.toolkit.Molecule.from_smiles("O=[S@@](C)c1ccccc1")
        ff = openff.toolkit.ForceField(SAGE)

        type_gen_settings = {
            "Bonds": TypeGenerationSettings(max_extend_distance=-1, exclude=[]),
            "Angles": TypeGenerationSettings(max_extend_distance=-1, exclude=[]),
        }

        ff_with_types = add_types_to_forcefield(mol, ff, type_gen_settings)

        # Check that bespoke parameters were generated
        bond_handler = ff_with_types.get_parameter_handler("Bonds")
        angle_handler = ff_with_types.get_parameter_handler("Angles")

        bond_bespoke = [p for p in bond_handler.parameters if "bespoke" in p.id]
        angle_bespoke = [p for p in angle_handler.parameters if "bespoke" in p.id]

        # Should have generated parameters for sulfoxide bonds/angles
        assert len(bond_bespoke) > 0, (
            "No bespoke bond parameters generated for chiral sulfoxide"
        )
        assert len(angle_bespoke) > 0, (
            "No bespoke angle parameters generated for chiral sulfoxide"
        )

        # Verify that the molecule can be parameterized with the new force field
        labelled_bonds = bond_handler.find_matches(mol.to_topology())
        labelled_angles = angle_handler.find_matches(mol.to_topology())

        assert len(labelled_bonds) > 0, "Sulfoxide bonds could not be matched"
        assert len(labelled_angles) > 0, "Sulfoxide angles could not be matched"


def _assigned_charges(ff, mol):
    """Return the per-atom charges interchange assigns to ``mol`` using ``ff``."""
    inter = openff.interchange.Interchange.from_smirnoff(ff, mol.to_topology())
    charges = inter.collections["Electrostatics"].charges
    return np.array(
        [
            charges[key].m_as(unit.elementary_charge)
            for key in sorted(charges, key=lambda k: k.atom_indices[0])
        ]
    )


class TestAddLibraryChargesToForcefield:
    """Tests for the add_library_charges_to_forcefield function."""

    def test_charges_written_and_ff_not_modified(self):
        """New l-bespoke library charges are added and the original FF is untouched."""
        mol = openff.toolkit.Molecule.from_smiles("CCO")
        mol.assign_partial_charges("mmff94")
        ff = openff.toolkit.ForceField(SAGE)

        original_count = len(ff.get_parameter_handler("LibraryCharges").parameters)

        ff_with_charges = add_library_charges_to_forcefield(mol, ff)

        new_params = ff_with_charges.get_parameter_handler("LibraryCharges").parameters
        bespoke = [p for p in new_params if "bespoke" in p.id]
        assert len(bespoke) > 0
        assert all(p.id.startswith("l-bespoke-") for p in bespoke)

        # Original force field is unchanged
        assert (
            len(ff.get_parameter_handler("LibraryCharges").parameters) == original_count
        )

    def test_charges_reproduced_end_to_end(self):
        """Interchange assigns exactly the input partial charges to every atom."""
        mol = openff.toolkit.Molecule.from_smiles("CO")
        mol.assign_partial_charges("mmff94")
        ff = openff.toolkit.ForceField(SAGE)

        ff_with_charges = add_library_charges_to_forcefield(mol, ff)

        assigned = _assigned_charges(ff_with_charges, mol)
        expected = mol.partial_charges.m_as(unit.elementary_charge)
        assert np.allclose(assigned, expected, atol=1e-6)

    def test_total_charge_conserved_with_averaging(self):
        """Symmetry-equivalent atoms are averaged while the net charge is preserved."""
        mol = openff.toolkit.Molecule.from_smiles("CO")
        # Deliberately break symmetry of the three methyl hydrogens (indices 2, 3, 4)
        # while keeping the molecule net-neutral.
        charges = [0.28, -0.68, 0.05, -0.05, 0.0, 0.40]
        assert abs(sum(charges)) < 1e-9
        mol.partial_charges = np.array(charges) * unit.elementary_charge
        ff = openff.toolkit.ForceField(SAGE)

        ff_with_charges = add_library_charges_to_forcefield(mol, ff)

        assigned = _assigned_charges(ff_with_charges, mol)
        # Net charge preserved exactly
        assert (
            abs(assigned.sum() - mol.total_charge.m_as(unit.elementary_charge)) < 1e-6
        )
        # The three symmetry-equivalent methyl hydrogens collapse to their mean (0.0)
        assert np.allclose(assigned[2:5], 0.0, atol=1e-6)

    def test_missing_partial_charges_raises(self):
        """A molecule without partial charges raises a clear error."""
        mol = openff.toolkit.Molecule.from_smiles("CCO")
        ff = openff.toolkit.ForceField(SAGE)

        with pytest.raises(ValueError, match="missing partial charges"):
            add_library_charges_to_forcefield(mol, ff)

    def test_non_integral_charges_raises(self):
        """Partial charges that don't sum to the formal charge raise up front."""
        mol = openff.toolkit.Molecule.from_smiles("CO")
        charges = [0.5, -0.68, 0.0, 0.0, 0.0, 0.40]  # sums to 0.22, not 0
        mol.partial_charges = np.array(charges) * unit.elementary_charge
        ff = openff.toolkit.ForceField(SAGE)

        with pytest.raises(ValueError, match="formal charge"):
            add_library_charges_to_forcefield(mol, ff)

    def test_multiple_molecules_reproduce_independently(self):
        """A single FF built from several molecules reproduces each one's charges.

        The library charges for the different molecules must coexist in the same
        handler without interfering with one another.
        """
        mol_a = openff.toolkit.Molecule.from_smiles("CO")
        mol_b = openff.toolkit.Molecule.from_smiles("CCO")
        for mol in (mol_a, mol_b):
            mol.assign_partial_charges("mmff94")
        ff = openff.toolkit.ForceField(SAGE)

        ff_with_charges = add_library_charges_to_forcefield([mol_a, mol_b], ff)

        for mol in (mol_a, mol_b):
            assigned = _assigned_charges(ff_with_charges, mol)
            expected = mol.partial_charges.m_as(unit.elementary_charge)
            assert np.allclose(assigned, expected, atol=1e-6)

    def test_symmetry_equivalent_atoms_dedup(self):
        """Symmetry-equivalent atoms collapse onto a single library charge."""
        mol = openff.toolkit.Molecule.from_smiles("CCO")  # ethanol, 9 atoms
        mol.assign_partial_charges("mmff94")
        ff = openff.toolkit.ForceField(SAGE)

        ff_with_charges = add_library_charges_to_forcefield(mol, ff)
        bespoke = [
            p
            for p in ff_with_charges.get_parameter_handler("LibraryCharges").parameters
            if "bespoke" in p.id
        ]

        # Ethanol has 9 atoms but only 6 distinct environments: the three methyl
        # hydrogens are equivalent (3 -> 1) and the two methylene hydrogens are
        # equivalent (2 -> 1), so 9 - 2 - 1 = 6 library charges are generated.
        assert mol.n_atoms == 9
        assert len(bespoke) == 6

    @pytest.mark.parametrize(
        "smiles",
        [
            pytest.param(("C[C@H](N)CO", "C[C@@H](N)CO"), id="neutral"),
            pytest.param(("C[C@H](N)C(=O)[O-]", "C[C@@H](N)C(=O)[O-]"), id="anion"),
        ],
    )
    def test_stereoisomer_charges_averaged_keeping_net_charge(self, smiles):
        """Stereoisomers share library charges, averaged, and keep their net charge.

        Types ignore stereo, so each charge is averaged over the same atom of both
        stereoisomers. Each stereoisomer's charges sum to its formal charge, so their
        average does too.
        """
        mols = [openff.toolkit.Molecule.from_smiles(s) for s in smiles]
        for mol in mols:
            mol.assign_partial_charges("mmff94")
        # Give the second stereoisomer different charges with the same sum
        shift = np.zeros(mols[1].n_atoms)
        shift[0], shift[1] = 0.05, -0.05
        charges = mols[1].partial_charges.m_as(unit.elementary_charge) + shift
        mols[1].partial_charges = charges * unit.elementary_charge
        ff = openff.toolkit.ForceField(SAGE)

        with pytest.warns(UserWarning, match="charges were averaged") as record:
            ff_with_charges = add_library_charges_to_forcefield(mols, ff)

        # The warning names both stereoisomers and the largest difference
        (message,) = [
            str(w.message) for w in record if "charges were averaged" in str(w.message)
        ]
        assert all(molecule_smiles(mol) in message for mol in mols)
        assert "largest difference 0.0500 e" in message

        assigned = [_assigned_charges(ff_with_charges, mol) for mol in mols]
        for mol, mol_charges in zip(mols, assigned, strict=True):
            formal = mol.total_charge.m_as(unit.elementary_charge)
            assert abs(mol_charges.sum() - formal) < 1e-6
        # Both get the same, averaged, charges
        assert np.allclose(assigned[0], assigned[1], atol=1e-6)
        assert not np.allclose(
            assigned[1], mols[1].partial_charges.m_as(unit.elementary_charge)
        )

    @pytest.mark.parametrize(
        "smiles",
        [
            pytest.param(("CCO",), id="symmetric-atoms"),
            pytest.param(("C[C@H](N)CO", "C[C@@H](N)CO"), id="same-charges"),
            pytest.param(("CO", "CCO"), id="different-molecules"),
        ],
    )
    def test_no_warning_without_averaging_across_molecules(self, smiles):
        """Averaging within one molecule, or over equal charges, gives no warning."""
        mols = [openff.toolkit.Molecule.from_smiles(s) for s in smiles]
        for mol in mols:
            mol.assign_partial_charges("mmff94")
        if len(mols) == 1:
            # Give two symmetry-equivalent methyl hydrogens different charges
            charges = mols[0].partial_charges.m_as(unit.elementary_charge)
            hydrogens = [a.molecule_atom_index for a in mols[0].atoms[0].bonded_atoms]
            hydrogens = [i for i in hydrogens if mols[0].atoms[i].atomic_number == 1]
            charges[hydrogens[0]] += 0.05
            charges[hydrogens[1]] -= 0.05
            mols[0].partial_charges = charges * unit.elementary_charge
        ff = openff.toolkit.ForceField(SAGE)

        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*charges were averaged")
            add_library_charges_to_forcefield(mols, ff)

    def test_charged_molecule_round_trips(self):
        """An ion reproduces its non-zero net charge."""
        mol = openff.toolkit.Molecule.from_smiles("[NH4+]")
        mol.assign_partial_charges("mmff94")
        ff = openff.toolkit.ForceField(SAGE)

        ff_with_charges = add_library_charges_to_forcefield(mol, ff)

        assigned = _assigned_charges(ff_with_charges, mol)
        assert abs(assigned.sum() - 1.0) < 1e-6
        expected = mol.partial_charges.m_as(unit.elementary_charge)
        assert np.allclose(assigned, expected, atol=1e-6)
