"""Unit tests for load_molecules.py, focusing on starting-conformer loading."""

import random

import numpy as np
import pytest
from openff.toolkit import Molecule
from loguru import logger
from openff.units import unit
from rdkit import Chem
from scipy.spatial.distance import pdist

from presto.load_molecules import (
    MoleculeIndex,
    find_conflicting_molecules,
    find_problematic_functional_groups,
    load_conformers_for_molecule,
    load_sdf_molecules,
    load_smiles_molecules,
    mapped_smiles,
    molecule_graph_smiles,
    molecule_smiles,
)


def _sorted_pairwise_distances(conformer: unit.Quantity) -> np.ndarray:
    """Atom-relabelling-invariant fingerprint of a conformer's geometry."""
    return np.sort(pdist(conformer.m_as(unit.angstrom)))


def _structures_match(loaded, originals, tol: float = 1e-2) -> bool:
    """Check each loaded conformer matches some original geometry up to atom relabelling."""
    original_fps = [_sorted_pairwise_distances(c) for c in originals]
    for conformer in loaded:
        fp = _sorted_pairwise_distances(conformer)
        if not any(np.max(np.abs(fp - o)) < tol for o in original_fps):
            return False
    return True


class TestFindProblematicFunctionalGroups:
    """Tests for evidence-backed problematic functional-group matching."""

    @pytest.mark.parametrize(
        ("smiles", "pattern"),
        [
            ("COP(=O)(O)O", "[#15]"),
            ("CS(=O)(=O)N", "[SX4](=[OX1])(=[OX1])[NX3]"),
            ("CS(=O)(=O)[NH-]", "[SX4](=[OX1])(=[OX1])[NX2]"),
        ],
    )
    def test_matches_supported_patterns(self, smiles, pattern):
        """Each supported chemical environment matches its intended SMARTS."""
        molecule = Molecule.from_smiles(smiles, allow_undefined_stereo=True)
        assert pattern in find_problematic_functional_groups([molecule])

    @pytest.mark.parametrize("smiles", ["CCO", "[O-]c1ccccc1"])
    def test_does_not_match_unrelated_or_long_range_examples(self, smiles):
        """Unrelated and geometry-dependent examples do not cause warnings."""
        molecule = Molecule.from_smiles(smiles, allow_undefined_stereo=True)
        assert find_problematic_functional_groups([molecule]) == {}

    def test_aggregates_indices_names_and_smiles(self):
        """Descriptions identify all matches by index, name, and SMILES."""
        molecules = [
            Molecule.from_smiles("COP(=O)(O)O"),
            Molecule.from_smiles("CP(=O)(O)O"),
        ]
        molecules[1].name = "phosphonate-2"

        matches = find_problematic_functional_groups(molecules)["[#15]"]

        assert len(matches) == 2
        assert "molecule 0" in matches[0]
        assert "COP(=O)(O)O" in matches[0]
        assert "molecule 1" in matches[1]
        assert "phosphonate-2" in matches[1]


@pytest.fixture
def pentanol_with_conformers():
    """Pentanol with several distinct conformers (rms pruning disabled)."""
    molecule = Molecule.from_smiles("CCCCCO")
    molecule.generate_conformers(n_conformers=4, rms_cutoff=0.0 * unit.angstrom)
    return molecule


def test_loads_all_matching_conformers(
    pentanol_with_conformers, tmp_path, write_multiconformer_sdf
):
    """All records for the molecule are returned as conformers."""
    sdf = tmp_path / "confs.sdf"
    write_multiconformer_sdf(pentanol_with_conformers, sdf)

    target = Molecule.from_smiles("CCCCCO")
    conformers = load_conformers_for_molecule(target, sdf)

    assert len(conformers) == pentanol_with_conformers.n_conformers
    assert all(c.shape == (target.n_atoms, 3) for c in conformers)
    assert _structures_match(conformers, pentanol_with_conformers.conformers)


def test_atom_order_is_aligned_to_target(
    pentanol_with_conformers, tmp_path, write_multiconformer_sdf
):
    """Records with a permuted atom order are realigned to the target's ordering."""
    n_atoms = pentanol_with_conformers.n_atoms
    permutation = list(range(n_atoms))
    np.random.default_rng(1).shuffle(permutation)
    mapping = {i: permutation[i] for i in range(n_atoms)}
    remapped = pentanol_with_conformers.remap(mapping, current_to_new=True)

    sdf = tmp_path / "permuted.sdf"
    write_multiconformer_sdf(remapped, sdf)

    target = Molecule.from_smiles("CCCCCO")
    conformers = load_conformers_for_molecule(target, sdf)

    # Returned conformers use the target's atom count/order, and the physical geometry is
    # preserved despite the permuted input ordering.
    assert len(conformers) == pentanol_with_conformers.n_conformers
    assert all(c.shape == (target.n_atoms, 3) for c in conformers)
    assert _structures_match(conformers, pentanol_with_conformers.conformers)


def test_multi_molecule_sdf_returns_only_matching(tmp_path, write_multiconformer_sdf):
    """An SDF holding conformers of two molecules yields only the matching ones."""
    pentanol = Molecule.from_smiles("CCCCCO")
    pentanol.generate_conformers(n_conformers=3, rms_cutoff=0.0 * unit.angstrom)
    butane = Molecule.from_smiles("CCCC")
    butane.generate_conformers(n_conformers=2, rms_cutoff=0.0 * unit.angstrom)

    sdf = tmp_path / "mixed.sdf"
    write_multiconformer_sdf([pentanol, butane], sdf)

    pentanol_target = Molecule.from_smiles("CCCCCO")
    butane_target = Molecule.from_smiles("CCCC")

    assert (
        len(load_conformers_for_molecule(pentanol_target, sdf)) == pentanol.n_conformers
    )
    assert len(load_conformers_for_molecule(butane_target, sdf)) == butane.n_conformers


def test_no_matching_molecule_raises(
    pentanol_with_conformers, tmp_path, write_multiconformer_sdf
):
    """A molecule absent from the SDF raises a clear error."""
    sdf = tmp_path / "confs.sdf"
    write_multiconformer_sdf(pentanol_with_conformers, sdf)

    benzene = Molecule.from_smiles("c1ccccc1")
    with pytest.raises(ValueError, match="no conformers matching"):
        load_conformers_for_molecule(benzene, sdf)


def test_missing_file_raises(tmp_path):
    """A missing SDF path raises."""
    target = Molecule.from_smiles("CCO")
    with pytest.raises(ValueError, match="does not exist"):
        load_conformers_for_molecule(target, tmp_path / "missing.sdf")


def test_non_sdf_suffix_raises(tmp_path):
    """A non-.sdf path raises."""
    target = Molecule.from_smiles("CCO")
    other = tmp_path / "confs.mol2"
    other.write_text("")
    with pytest.raises(ValueError, match=r"ending in \.sdf"):
        load_conformers_for_molecule(target, other)


def _smiles_mol(smiles: str) -> Molecule:
    return load_smiles_molecules(smiles)[0]


def _sdf_mol(tmp_path, smiles: str) -> Molecule:
    """Write a 3D SDF of ``smiles`` and read it back, as SDF inputs are."""
    molecule = Molecule.from_smiles(smiles, allow_undefined_stereo=True)
    molecule.generate_conformers(n_conformers=1)
    path = tmp_path / "molecule.sdf"
    molecule.to_file(str(path), file_format="sdf")
    return load_sdf_molecules(str(path))[0]


class TestMoleculeIndex:
    """Exact matching of molecules, stereo included."""

    @pytest.mark.parametrize(
        ("params", "query", "expected"),
        [
            pytest.param(["CC(O)CC"], "CCC(C)O", 0, id="none-none-other-spelling"),
            pytest.param(["C[C@H](O)CC"], "C[C@H](O)CC", 0, id="R-R"),
            pytest.param(["C[C@H](O)CC", "C[C@@H](O)CC"], "C[C@@H](O)CC", 1, id="RS-S"),
            pytest.param(
                ["C[C@H](O)C(N)CC", "C[C@@H](O)C(N)CC"],
                "C[C@@H](O)C(N)CC",
                1,
                id="partly-defined",
            ),
            pytest.param(["CCO", "CCN"], "NCC", 1, id="different-molecules"),
        ],
    )
    def test_match(self, params, query, expected):
        """A molecule matches the listed molecule with the same graph and stereo."""
        index = MoleculeIndex([_smiles_mol(s) for s in params])
        assert index.match(_smiles_mol(query)) == expected

    @pytest.mark.parametrize(
        ("params", "query"),
        [
            pytest.param(["CC(O)CC"], "C[C@H](O)CC", id="none-R"),
            pytest.param(["C[C@H](O)CC"], "C[C@@H](O)CC", id="R-S"),
            pytest.param(["C[C@H](O)CC"], "CC(O)CC", id="R-none"),
            pytest.param(["C[C@H](O)C(N)CC"], "C[C@H](O)[C@H](N)CC", id="partly-fully"),
            pytest.param(["C/C=C/C"], "C/C=C\\C", id="E-Z"),
        ],
    )
    def test_stereo_mismatch_raises(self, params, query):
        """A molecule with different stereo matches nothing, and the error says why."""
        index = MoleculeIndex([_smiles_mol(s) for s in params])
        with pytest.raises(ValueError, match="stereochemistry") as exc_info:
            index.match(_smiles_mol(query))
        # The message shows the listed molecule, so it can be copied
        assert molecule_smiles(index.molecules[0]) in str(exc_info.value)

    def test_unrelated_molecule_raises(self):
        """A molecule with a different graph matches nothing."""
        index = MoleculeIndex([_smiles_mol("CCO")])
        with pytest.raises(ValueError, match="matches no molecule"):
            index.match(_smiles_mol("CCN"))

    def test_sdf_matches_smiles_with_the_same_stereo(self, tmp_path):
        """A 3D SDF matches the SMILES with the stereo from its coordinates."""
        sdf_molecule = _sdf_mol(tmp_path, "C[C@H](O)CC")
        index = MoleculeIndex([_smiles_mol("C[C@@H](O)CC"), _smiles_mol("C[C@H](O)CC")])
        assert index.match(sdf_molecule) == 1

    def test_sdf_does_not_match_smiles_without_stereo(self, tmp_path):
        """A 3D SDF always has stereo, so it does not match undefined stereo."""
        sdf_molecule = _sdf_mol(tmp_path, "C[C@H](O)CC")
        index = MoleculeIndex([_smiles_mol("CC(O)CC")])
        with pytest.raises(ValueError, match="stereochemistry"):
            index.match(sdf_molecule)


class TestFindConflictingMolecules:
    """Tests for finding molecules which could be the same stereoisomer."""

    @staticmethod
    def _conflicts(*smiles: str) -> list[list[int]]:
        return find_conflicting_molecules([_smiles_mol(s) for s in smiles])

    def test_same_molecule_different_spelling(self):
        """Two spellings of one molecule conflict."""
        assert self._conflicts("CCO", "CCN", "OCC") == [[0, 2]]

    def test_defined_stereoisomers_do_not_conflict(self):
        """Stereoisomers which each define their stereo are different molecules."""
        assert (
            self._conflicts(
                "C[C@H](O)CC",
                "C[C@@H](O)CC",
                "C/C=C/C",
                "C/C=C\\C",
                "C[C@H](O)[C@H](N)CC",
                "C[C@H](O)[C@@H](N)CC",
            )
            == []
        )

    def test_partly_defined_stereoisomers_which_differ_do_not_conflict(self):
        """Molecules which differ at a stereocentre both define do not conflict."""
        assert self._conflicts("C[C@H](O)C(N)CC", "C[C@@H](O)C(N)CC") == []

    @pytest.mark.parametrize(
        "smiles",
        [
            pytest.param(["CC(O)CC", "C[C@H](O)CC"], id="undefined-defined"),
            pytest.param(["CC=CC", "C/C=C\\C"], id="undefined-double-bond"),
            pytest.param(
                ["C[C@H](O)C(N)CC", "C[C@H](O)[C@H](N)CC"], id="partly-defined-overlap"
            ),
        ],
    )
    def test_overlapping_stereo_conflicts(self, smiles):
        """A molecule conflicts with one which defines stereo it leaves undefined."""
        assert self._conflicts(*smiles) == [[0, 1]]

    def test_conflicts_are_grouped(self):
        """Molecules connected by conflicts form one group, though R and S agree."""
        assert self._conflicts(
            "C[C@H](O)CC", "CCO", "C[C@@H](O)CC", "CC(O)CC", "OCC"
        ) == [[0, 2, 3], [1, 4]]

    def test_too_many_stereoisomers_conflicts_with_same_graph(self, mocker):
        """A molecule with too many stereoisomers to check conflicts with its graph."""
        mocker.patch("presto.load_molecules.MAX_STEREOISOMERS", 1)
        assert self._conflicts("CC(O)CC", "C[C@H](O)CC", "CCO") == [[0, 1]]


_ATOM_ORDER_SMILES = [
    "C[C@H](O)CC",  # Defined tetrahedral stereo
    "C/C=C/CO",  # Defined double bond stereo
    "C[C@H]1CC[C@@H](N)CC1",  # Ring stereo
    "[O-]C(=O)Cc1ccccc1",  # Charged and aromatic
]
"""Molecules to write in several atom orders."""


def _random_smiles(smiles: str, n: int = 5) -> list[str]:
    """Return up to ``n`` different SMILES for a molecule, each in another atom order.

    RDKit keeps the order atoms are written in, so each gives a different atom order.
    """
    rdkit_molecule = Chem.MolFromSmiles(smiles)
    random.seed(0)
    Chem.rdBase.SeedRandomNumberGenerator(0)
    return sorted(
        {Chem.MolToSmiles(rdkit_molecule, doRandom=True) for _ in range(20 * n)}
    )[:n]


def _indexed_bonds(molecule: Molecule) -> set[tuple[int, int, int]]:
    """Return each bond as its atom indices (lower first) and bond order."""
    return {
        (*sorted((bond.atom1_index, bond.atom2_index)), bond.bond_order)
        for bond in molecule.bonds
    }


@pytest.mark.parametrize("smiles", _ATOM_ORDER_SMILES)
def test_mapped_smiles_keeps_atom_order(smiles):
    """The mapped SMILES rebuilds the molecule with its atoms in the same order."""
    molecules = [_smiles_mol(s) for s in _random_smiles(smiles)]
    # The test needs molecules with their atoms in different orders
    assert len({tuple(a.atomic_number for a in m.atoms) for m in molecules}) > 1

    for molecule in molecules:
        rebuilt = Molecule.from_mapped_smiles(mapped_smiles(molecule))
        assert [a.atomic_number for a in rebuilt.atoms] == [
            a.atomic_number for a in molecule.atoms
        ]
        # The same bonds between the same atom indices, and the same molecule
        assert _indexed_bonds(rebuilt) == _indexed_bonds(molecule)
        assert molecule_smiles(rebuilt) == molecule_smiles(molecule)


def _atom_map_numbers(smiles: str) -> list[int]:
    """Return the atom map number of each atom in a SMILES, 0 for unmapped atoms."""
    rdmol = Chem.MolFromSmiles(smiles, sanitize=False)
    return [atom.GetAtomMapNum() for atom in rdmol.GetAtoms()]


@pytest.mark.parametrize("smiles", ["[CH3:1]CCC", "[CH3:2][OH:1]"])
def test_mapped_smiles_ignores_user_atom_map(smiles):
    """A user atom map does not leak into the mapped SMILES or reorder the atoms."""
    molecule = Molecule.from_smiles(smiles)
    assert "atom_map" in molecule.properties

    result = mapped_smiles(molecule)

    assert sorted(_atom_map_numbers(result)) == list(range(1, molecule.n_atoms + 1))
    rebuilt = Molecule.from_mapped_smiles(result)
    assert [a.atomic_number for a in rebuilt.atoms] == [
        a.atomic_number for a in molecule.atoms
    ]
    assert _indexed_bonds(rebuilt) == _indexed_bonds(molecule)
    # The caller's molecule is not changed
    assert "atom_map" in molecule.properties


def test_load_smiles_molecules_warns_about_and_drops_atom_map():
    """A mapped input SMILES loads with a warning, and without its atom map."""
    messages: list[str] = []
    sink_id = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        [molecule] = load_smiles_molecules("[CH3:2][OH:1]")
    finally:
        logger.remove(sink_id)

    assert "atom_map" not in molecule.properties
    assert [a.atomic_number for a in molecule.atoms][:2] == [6, 8]
    assert any("Ignoring the atom map" in message for message in messages)


def test_load_smiles_molecules_does_not_warn_without_atom_map():
    """An unmapped input SMILES loads without an atom map warning."""
    messages: list[str] = []
    sink_id = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        load_smiles_molecules("CCO")
    finally:
        logger.remove(sink_id)

    assert not any("atom map" in message for message in messages)


@pytest.mark.parametrize("smiles", _ATOM_ORDER_SMILES)
def test_atom_order_does_not_change_identity(smiles):
    """Every way of writing a molecule gives the same SMILES keys, so they conflict."""
    random_smiles = _random_smiles(smiles)
    molecules = [_smiles_mol(s) for s in random_smiles]

    assert {molecule_smiles(m) for m in molecules} == {molecule_smiles(molecules[0])}
    assert {molecule_graph_smiles(m) for m in molecules} == {
        molecule_graph_smiles(molecules[0])
    }
    assert find_conflicting_molecules(molecules) == [list(range(len(molecules)))]


@pytest.mark.parametrize(
    "smiles",
    [
        pytest.param(("C1=CC=CC=C1", "c1ccccc1"), id="kekule-benzene"),
        pytest.param(("CC(=O)[O-]", "CC([O-])=O"), id="carboxylate"),
        pytest.param(("C[N+](=O)[O-]", "C[N+]([O-])=O"), id="nitro"),
    ],
)
def test_equivalent_resonance_forms_are_the_same_molecule(smiles):
    """Forms which only swap equivalent bonds or atoms are the same molecule."""
    first, second = (_smiles_mol(s) for s in smiles)
    assert molecule_smiles(first) == molecule_smiles(second)
    assert find_conflicting_molecules([first, second]) == [[0, 1]]


def test_resonance_forms_charged_on_different_atoms_are_different_molecules():
    """Resonance forms with the charge on non-equivalent atoms are different molecules.

    Identity is by canonical SMILES, which does not normalise resonance, so an
    amidinium drawn with its charge on either nitrogen gives two molecules. They do not
    conflict, as they have different graphs.
    """
    first, second = (_smiles_mol(s) for s in ("C[N+](C)=C(N)C", "CN(C)C(C)=[NH2+]"))
    assert molecule_smiles(first) != molecule_smiles(second)
    assert molecule_graph_smiles(first) != molecule_graph_smiles(second)
    assert find_conflicting_molecules([first, second]) == []
