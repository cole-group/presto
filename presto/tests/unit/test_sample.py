"""Unit tests for sample module."""

from typing import get_args
from unittest.mock import MagicMock, patch

import datasets
import mdtraj
import numpy as np
import openff.interchange
import openmm
import pytest
import torch
from openff.toolkit import ForceField, Molecule, Topology
from openff.units import unit as off_unit
from openmm import unit as omm_unit
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

from presto.data_utils import create_dataset_with_uniform_weights, has_weights
from presto.find_torsions import (
    DEFAULT_TORSIONS_TO_EXCLUDE_SMARTS,
    DEFAULT_TORSIONS_TO_INCLUDE_SMARTS,
    get_rot_torsions_by_rot_bond,
)
from presto.load_molecules import mapped_smiles
from presto.outputs import OutputType
from presto.sample import (
    _GB_FORCES,
    _SAMPLING_FNS_REGISTRY,
    _add_implicit_solvent,
    _add_torsion_restraint_forces,
    _build_ml_simulation,
    _build_mm_simulation,
    _build_mm_system,
    _create_simulation,
    _find_available_force_group,
    _force_groups_excluding,
    _get_integrator,
    _get_molecule_from_dataset,
    _get_torsion_bias_forces,
    _remove_torsion_restraint_forces,
    _run_md,
    _update_torsion_restraints,
    generate_torsion_minimised_dataset,
    load_precomputed_dataset,
    recalculate_energies_and_forces,
    sample_mlmd,
    sample_mmmd,
    sample_mmmd_metadynamics,
    sample_mmmd_metadynamics_with_torsion_minimisation,
    sample_mmmd_torsion_restrained_with_torsion_minimisation,
)
from presto.settings import (
    MetadynamicsSettings,
    MLMDSamplingSettings,
    MLPSettings,
    MMMDMetadynamicsSamplingSettings,
    MMMDMetadynamicsTorsionMinimisationSamplingSettings,
    MMMDSamplingSettings,
    MMMDTorsionRestrainedTorsionMinimisationSamplingSettings,
    PreComputedDatasetSettings,
    TorsionMinimisationSettings,
    TorsionSelectionSettings,
)
from presto.tests.conftest import SAGE
from presto.utils.typing import ImplicitSolventModel


class TestLoadPrecomputedDataset:
    """Tests for load_precomputed_dataset function."""

    @pytest.fixture
    def sample_dataset(self, tmp_path):
        """Create a sample dataset saved to disk."""
        mol = Molecule.from_smiles("CCO")
        smiles = mapped_smiles(mol)
        n_confs = 3
        n_atoms = mol.n_atoms

        dataset = create_dataset_with_uniform_weights(
            smiles=smiles,
            coords=torch.rand(n_confs, n_atoms, 3, dtype=torch.float64),
            energy=torch.rand(n_confs, dtype=torch.float64),
            forces=torch.rand(n_confs, n_atoms, 3, dtype=torch.float64),
            energy_weight=1000.0,
            forces_weight=0.1,
        )

        dataset_path = tmp_path / "test_dataset"
        dataset.save_to_disk(str(dataset_path))
        return dataset_path

    def test_load_dataset(self, sample_dataset):
        """Test loading a precomputed dataset."""
        settings = PreComputedDatasetSettings(dataset_paths=sample_dataset)
        mol = Molecule.from_smiles("CCO")
        ff = ForceField(SAGE)
        device = torch.device("cpu")

        result = load_precomputed_dataset(
            mols=[mol],
            off_ff=ff,
            device=device,
            settings=settings,
            output_paths={},
        )

        assert len(result) == 1
        assert isinstance(result[0], datasets.Dataset)
        # Verify dataset entry structure
        entry = result[0][0]
        assert "smiles" in entry
        assert "coords" in entry
        assert "energy" in entry
        assert "forces" in entry
        assert "energy_weights" in entry
        assert "forces_weights" in entry

    def test_raises_file_not_found(self, tmp_path):
        """Test FileNotFoundError for non-existent path."""
        settings = PreComputedDatasetSettings(dataset_paths=tmp_path / "nonexistent")
        mol = Molecule.from_smiles("CCO")
        ff = ForceField(SAGE)
        device = torch.device("cpu")

        with pytest.raises(FileNotFoundError, match="Dataset not found"):
            load_precomputed_dataset(
                mols=[mol],
                off_ff=ff,
                device=device,
                settings=settings,
                output_paths={},
            )

    def test_raises_for_invalid_output_paths(self, sample_dataset):
        """Test ValueError for invalid output paths."""
        from presto.outputs import OutputType

        settings = PreComputedDatasetSettings(dataset_paths=sample_dataset)
        mol = Molecule.from_smiles("CCO")
        ff = ForceField(SAGE)
        device = torch.device("cpu")

        with pytest.raises(ValueError, match="Output paths must contain exactly"):
            load_precomputed_dataset(
                mols=[mol],
                off_ff=ff,
                device=device,
                settings=settings,
                output_paths={OutputType.PDB_TRAJECTORY: sample_dataset},
            )

    def test_function_registered(self):
        """Test that the function is registered in the registry."""
        assert PreComputedDatasetSettings in _SAMPLING_FNS_REGISTRY
        assert (
            _SAMPLING_FNS_REGISTRY[PreComputedDatasetSettings]
            == load_precomputed_dataset
        )

    def test_load_multiple_datasets(self, tmp_path):
        """Test loading multiple precomputed datasets for multi-molecule fits."""
        # Create two datasets for two different molecules
        mol1 = Molecule.from_smiles("CCO")
        smiles1 = mapped_smiles(mol1)
        dataset1 = create_dataset_with_uniform_weights(
            smiles=smiles1,
            coords=torch.rand(3, mol1.n_atoms, 3, dtype=torch.float64),
            energy=torch.rand(3, dtype=torch.float64),
            forces=torch.rand(3, mol1.n_atoms, 3, dtype=torch.float64),
            energy_weight=1000.0,
            forces_weight=0.1,
        )

        mol2 = Molecule.from_smiles("CC")
        smiles2 = mapped_smiles(mol2)
        dataset2 = create_dataset_with_uniform_weights(
            smiles=smiles2,
            coords=torch.rand(2, mol2.n_atoms, 3, dtype=torch.float64),
            energy=torch.rand(2, dtype=torch.float64),
            forces=torch.rand(2, mol2.n_atoms, 3, dtype=torch.float64),
            energy_weight=1000.0,
            forces_weight=0.1,
        )

        dataset_path1 = tmp_path / "dataset_mol0"
        dataset_path2 = tmp_path / "dataset_mol1"
        dataset1.save_to_disk(str(dataset_path1))
        dataset2.save_to_disk(str(dataset_path2))

        settings = PreComputedDatasetSettings(
            dataset_paths=[dataset_path1, dataset_path2]
        )
        ff = ForceField(SAGE)
        device = torch.device("cpu")

        result = load_precomputed_dataset(
            mols=[mol1, mol2],
            off_ff=ff,
            device=device,
            settings=settings,
            output_paths={},
        )

        assert len(result) == 2
        assert isinstance(result[0], datasets.Dataset)
        assert isinstance(result[1], datasets.Dataset)
        assert len(result[0]) == 1  # One entry in the dataset
        assert len(result[1]) == 1

    def test_raises_when_path_count_mismatch(self, sample_dataset):
        """Test ValueError when number of paths doesn't match number of molecules."""
        settings = PreComputedDatasetSettings(dataset_paths=sample_dataset)
        mol1 = Molecule.from_smiles("CCO")
        mol2 = Molecule.from_smiles("CC")
        ff = ForceField(SAGE)
        device = torch.device("cpu")

        with pytest.raises(
            ValueError,
            match=r"Number of dataset paths .* must match number of molecules",
        ):
            load_precomputed_dataset(
                mols=[mol1, mol2],  # 2 molecules
                off_ff=ff,
                device=device,
                settings=settings,  # 1 path
                output_paths={},
            )

    def test_multi_molecule_missing_file(self, tmp_path):
        """Test FileNotFoundError when one of multiple datasets is missing."""
        mol = Molecule.from_smiles("CCO")
        smiles = mapped_smiles(mol)
        dataset = create_dataset_with_uniform_weights(
            smiles=smiles,
            coords=torch.rand(3, mol.n_atoms, 3, dtype=torch.float64),
            energy=torch.rand(3, dtype=torch.float64),
            forces=torch.rand(3, mol.n_atoms, 3, dtype=torch.float64),
            energy_weight=1000.0,
            forces_weight=0.1,
        )

        dataset_path1 = tmp_path / "dataset_mol0"
        dataset_path2 = tmp_path / "dataset_mol1"  # This won't exist
        dataset.save_to_disk(str(dataset_path1))

        settings = PreComputedDatasetSettings(
            dataset_paths=[dataset_path1, dataset_path2]
        )
        mol1 = Molecule.from_smiles("CCO")
        mol2 = Molecule.from_smiles("CC")
        ff = ForceField(SAGE)
        device = torch.device("cpu")

        with pytest.raises(FileNotFoundError, match=r"Dataset not found.*molecule 1"):
            load_precomputed_dataset(
                mols=[mol1, mol2],
                off_ff=ff,
                device=device,
                settings=settings,
                output_paths={},
            )


@pytest.fixture
def mock_molecule():
    """Ethanol molecule for testing."""
    mol = Molecule.from_smiles("CCO")
    mol.generate_conformers(n_conformers=1)
    return mol


@pytest.fixture
def mock_simulation():
    """Mock OpenMM simulation for testing."""
    sim = MagicMock(spec=openmm.app.Simulation)

    # Mock context
    context = MagicMock()
    sim.context = context

    # Mock state
    state = MagicMock()
    state.getPositions.return_value = omm_unit.Quantity(
        np.random.default_rng().random((9, 3)), omm_unit.angstrom
    )
    state.getPotentialEnergy.return_value = omm_unit.Quantity(
        10.0, omm_unit.kilocalorie_per_mole
    )
    state.getForces.return_value = omm_unit.Quantity(
        np.random.default_rng().random((9, 3)),
        omm_unit.kilocalorie_per_mole / omm_unit.angstrom,
    )
    context.getState.return_value = state

    # Mock reporters list
    sim.reporters = []

    return sim


def test_get_integrator():
    """Test that the integrator is created correctly."""
    temp = 300 * omm_unit.kelvin
    dt = 2.0 * omm_unit.femtosecond
    integrator = _get_integrator(temp, dt)
    assert isinstance(integrator, openmm.LangevinMiddleIntegrator)
    assert integrator.getTemperature() == temp
    assert integrator.getStepSize() == dt


def test_create_simulation_uses_standard_integrator():
    """Test that create_simulation uses the standard integrator."""
    topology = openmm.app.Topology()
    chain = topology.addChain()
    residue = topology.addResidue("MOL", chain)
    topology.addAtom("H", openmm.app.element.hydrogen, residue)

    system = openmm.System()
    system.addParticle(1.0)

    temp = 300 * omm_unit.kelvin
    dt = 2.0 * omm_unit.femtosecond
    device = torch.device("cpu")

    simulation, integrator = _create_simulation(
        topology,
        system,
        temp,
        dt,
        device,
    )

    assert isinstance(integrator, openmm.LangevinMiddleIntegrator)
    assert isinstance(simulation, openmm.app.Simulation)
    assert simulation.context.getPlatform().getName() == "CPU"


def test_build_ml_simulation_creates_system_and_simulation(mock_molecule):
    """Build ml simulation creates system and simulation."""
    topology = mock_molecule.to_topology().to_openmm()
    temp = 300 * omm_unit.kelvin
    dt = 1.0 * omm_unit.femtosecond
    device = torch.device("cpu")

    fake_system = openmm.System()
    for _ in range(mock_molecule.n_atoms):
        fake_system.addParticle(12.0)

    with patch("presto.sample.mlp.get_ml_omm_system", return_value=fake_system):
        simulation, integrator = _build_ml_simulation(
            mock_molecule,
            topology,
            MLPSettings(ml_potential="aceff-2.0"),
            temp,
            dt,
            device,
        )

    assert isinstance(integrator, openmm.LangevinMiddleIntegrator)
    assert isinstance(simulation, openmm.app.Simulation)
    assert simulation.system.getNumParticles() == mock_molecule.n_atoms
    assert simulation.context.getPlatform().getName() == "CPU"


def test_build_mm_simulation_creates_system_and_simulation():
    """Build mm simulation creates system and simulation."""
    mol = Molecule.from_smiles("C")
    mol.generate_conformers(n_conformers=1)
    ff = ForceField(SAGE)
    interchange = openff.interchange.Interchange.from_smirnoff(
        ff, Topology.from_molecules(mol)
    )

    temp = 300 * omm_unit.kelvin
    dt = 1.0 * omm_unit.femtosecond
    device = torch.device("cpu")

    simulation, integrator = _build_mm_simulation(interchange, temp, dt, device)

    assert isinstance(integrator, openmm.LangevinMiddleIntegrator)
    assert isinstance(simulation, openmm.app.Simulation)
    assert simulation.system.getNumParticles() == mol.n_atoms
    assert simulation.context.getPlatform().getName() == "CPU"

    @staticmethod
    def _save_dataset(mol, path):
        """Save a dataset for ``mol``, with its atoms in its own order, to ``path``."""
        create_dataset_with_uniform_weights(
            smiles=mapped_smiles(mol),
            coords=torch.rand(2, mol.n_atoms, 3, dtype=torch.float64),
            energy=torch.rand(2, dtype=torch.float64),
            forces=torch.rand(2, mol.n_atoms, 3, dtype=torch.float64),
            energy_weight=1.0,
            forces_weight=1.0,
        ).save_to_disk(str(path))
        return path

    def test_raises_when_paths_in_wrong_order(self, tmp_path):
        """Datasets given in the wrong order are rejected, naming the path."""
        ethanol, ethane = Molecule.from_smiles("CCO"), Molecule.from_smiles("CC")
        paths = [
            self._save_dataset(ethane, tmp_path / "ethane"),
            self._save_dataset(ethanol, tmp_path / "ethanol"),
        ]

        with pytest.raises(
            ValueError,
            match=r"dataset at .*ethane \(molecule 0 .*should hold data for CCO",
        ):
            load_precomputed_dataset(
                mols=[ethanol, ethane],
                off_ff=ForceField(SAGE),
                device=torch.device("cpu"),
                settings=PreComputedDatasetSettings(dataset_paths=paths),
                output_paths={},
            )

    def test_raises_when_atoms_in_different_order(self, tmp_path):
        """A dataset for the molecule, with its atoms in another order, is rejected."""
        mol = Molecule.from_smiles("CCO")
        reordered = mol.remap({i: mol.n_atoms - 1 - i for i in range(mol.n_atoms)})
        path = self._save_dataset(reordered, tmp_path / "reordered")

        with pytest.raises(ValueError, match=r"reordered.*different order"):
            load_precomputed_dataset(
                mols=[mol],
                off_ff=ForceField(SAGE),
                device=torch.device("cpu"),
                settings=PreComputedDatasetSettings(dataset_paths=path),
                output_paths={},
            )


class TestTorsionRestraints:
    """Tests for TestTorsionRestraints."""

    def test_find_available_force_group(self):
        """Find available force group."""
        system = openmm.System()
        # Add some forces
        for i in range(5):
            f = openmm.CustomBondForce("0")
            f.setForceGroup(i)
            system.addForce(f)

        group = _find_available_force_group(MagicMock(system=system))
        assert group == 5

    def test_add_torsion_restraint_forces(self, mock_simulation):
        """Add torsion restraint forces."""
        mock_simulation.system = openmm.System()
        torsion_indices = [(0, 1, 2, 3), (4, 5, 6, 7)]
        k = 100.0  # kJ/mol/rad^2

        indices, group = _add_torsion_restraint_forces(
            mock_simulation, torsion_indices, k
        )

        # Should add one force per torsion
        forces = [
            mock_simulation.system.getForce(i)
            for i in range(mock_simulation.system.getNumForces())
        ]
        torsion_forces = [f for f in forces if isinstance(f, openmm.CustomTorsionForce)]
        assert len(torsion_forces) == 2
        assert len(indices) == 2
        assert group == 0

    def test_remove_torsion_restraint_forces(self, mock_simulation):
        """Remove torsion restraint forces."""
        mock_simulation.system = openmm.System()
        f1 = openmm.CustomBondForce("0")
        f2 = openmm.CustomTorsionForce("0")
        mock_simulation.system.addForce(f1)
        mock_simulation.system.addForce(f2)

        _remove_torsion_restraint_forces(mock_simulation, [1])
        assert mock_simulation.system.getNumForces() == 1
        assert mock_simulation.context.reinitialize.called

    def test_update_torsion_restraints(self, mock_simulation):
        """Update torsion restraints."""
        mock_simulation.system = MagicMock()
        mock_force = MagicMock()
        mock_simulation.system.getForce.return_value = mock_force
        mock_force.getTorsionParameters.return_value = [0, 1, 2, 3, [0.0, 0.0]]

        _update_torsion_restraints(mock_simulation, [0], [1.5], 100.0)  # radians, k

        mock_force.setTorsionParameters.assert_called_with(0, 0, 1, 2, 3, [100.0, 1.5])
        mock_force.updateParametersInContext.assert_called_with(mock_simulation.context)


def test_sample_mmmd_metadynamics_no_rotatable_bonds(tmp_path):
    """Test sampling with metadynamics for molecule with no rotatable bonds."""
    mol = Molecule.from_smiles("C")  # Methane
    mol.generate_conformers(n_conformers=1)

    settings = MMMDMetadynamicsSamplingSettings(
        sampling_protocol="mm_md_metadynamics",
        timestep=2.0 * omm_unit.femtoseconds,
        temperature=300.0 * omm_unit.kelvin,
        n_conformers=1,
        metadynamics_settings=MetadynamicsSettings(
            bias_frequency=0.1 * omm_unit.picoseconds,
            bias_save_frequency=0.1 * omm_unit.picoseconds,
            bias_height=2.0 * omm_unit.kilojoules_per_mole,
        ),
        equilibration_sampling_time_per_conformer=0.1 * omm_unit.picoseconds,
        production_sampling_time_per_conformer=0.1 * omm_unit.picoseconds,
        snapshot_interval=0.1 * omm_unit.picoseconds,
    )

    output_paths = {
        OutputType.PDB_TRAJECTORY: tmp_path,
        OutputType.METADYNAMICS_BIAS: tmp_path / "bias",
    }

    # This test verifies that molecules with no rotatable bonds are handled gracefully
    # We mock the heavy operations but use real datasets to avoid PyArrow errors
    with (
        patch("presto.sample.openff.interchange.Interchange.from_smirnoff"),
        patch("presto.sample._run_md") as mock_run,
        patch("presto.sample.mlp.get_ml_omm_system"),
        patch("presto.sample.Simulation"),
        patch("presto.sample.recalculate_energies_and_forces") as mock_recalc,
        patch("presto.sample.cleanup_simulation"),
    ):
        # Create a real dataset to avoid PyArrow issues
        real_dataset = create_dataset_with_uniform_weights(
            smiles="C",
            coords=torch.zeros(1, mol.n_atoms, 3, dtype=torch.float64),
            energy=torch.zeros(1, dtype=torch.float64),
            forces=torch.zeros(1, mol.n_atoms, 3, dtype=torch.float64),
            energy_weight=1000.0,
            forces_weight=0.1,
        )
        mock_run.return_value = real_dataset
        mock_recalc.return_value = real_dataset

        out = sample_mmmd_metadynamics(
            [mol], MagicMock(), torch.device("cpu"), settings, output_paths
        )
        assert len(out) == 1


def test_dataset_weights_integration():
    """Test that weighted datasets are created correctly."""
    n_confs = 5
    n_atoms = 9

    coords = torch.rand(n_confs, n_atoms, 3, dtype=torch.float64)
    energy = torch.rand(n_confs, dtype=torch.float64)
    forces = torch.rand(n_confs, n_atoms, 3, dtype=torch.float64)

    dataset = create_dataset_with_uniform_weights(
        smiles="CCO",
        coords=coords,
        energy=energy,
        forces=forces,
        energy_weight=1000.0,
        forces_weight=0.1,
    )

    assert len(dataset) == 1
    assert has_weights(dataset)
    entry = dataset[0]
    assert len(entry["energy"]) == n_confs
    assert torch.all(entry["energy_weights"] == 1000.0)
    assert torch.all(entry["forces_weights"] == 0.1)


class TestCopyMolAndAddConformers:
    """Tests for _copy_mol_and_add_conformers helper function."""

    def test_generates_requested_conformers(self):
        """Test that function generates the requested number of conformers."""
        from presto.sample import _copy_mol_and_add_conformers

        mol = Molecule.from_smiles("CCCC")
        mol.generate_conformers(n_conformers=1)

        result = _copy_mol_and_add_conformers(mol, n_conformers=3)

        # Should have generated conformers (may be less if RMS cutoff limits them)
        assert len(result.conformers) >= 1
        # Original molecule should be unchanged
        assert len(mol.conformers) == 1

    def test_returns_deep_copy(self):
        """Test that function returns a deep copy of the molecule."""
        from presto.sample import _copy_mol_and_add_conformers

        mol = Molecule.from_smiles("CC")
        mol.generate_conformers(n_conformers=1)

        result = _copy_mol_and_add_conformers(mol, n_conformers=2)

        # Should be a different object
        assert result is not mol

    def test_returns_fewer_conformers_than_requested_for_simple_molecule(self):
        """Test that function handles molecules that can't generate many conformers."""
        from presto.sample import _copy_mol_and_add_conformers

        # Ethene has very limited conformational flexibility
        mol = Molecule.from_smiles("C=C")
        mol.generate_conformers(n_conformers=1)

        # Request a very large number - more than possible for this molecule
        result = _copy_mol_and_add_conformers(mol, n_conformers=100)

        # Should return a molecule with conformers (may be fewer than requested)
        assert len(result.conformers) >= 1

    def test_uses_supplied_conformers_and_ignores_n_conformers(
        self, tmp_path, write_multiconformer_sdf
    ):
        """When a starting-conformers SDF is given, use it and ignore n_conformers."""
        from openff.units import unit as off_unit

        from presto.sample import _copy_mol_and_add_conformers

        source = Molecule.from_smiles("CCCCCO")
        source.generate_conformers(n_conformers=4, rms_cutoff=0.0 * off_unit.angstrom)
        n_supplied = source.n_conformers
        sdf = tmp_path / "confs.sdf"
        write_multiconformer_sdf(source, sdf)

        target = Molecule.from_smiles("CCCCCO")
        # Request a different count to prove n_conformers is ignored.
        result = _copy_mol_and_add_conformers(
            target, n_conformers=n_supplied + 7, starting_conformers=sdf
        )

        assert len(result.conformers) == n_supplied

    def test_supplied_path_does_not_call_etkdg(
        self, tmp_path, write_multiconformer_sdf
    ):
        """The ETKDG generator is not invoked when conformers are supplied."""
        from unittest.mock import patch

        from presto.sample import _copy_mol_and_add_conformers

        source = Molecule.from_smiles("CCCCCO")
        source.generate_conformers(n_conformers=2)
        sdf = tmp_path / "confs.sdf"
        write_multiconformer_sdf(source, sdf)

        target = Molecule.from_smiles("CCCCCO")
        with patch.object(
            Molecule, "generate_conformers", autospec=True
        ) as mock_generate:
            result = _copy_mol_and_add_conformers(
                target, n_conformers=10, starting_conformers=sdf
            )

        mock_generate.assert_not_called()
        assert len(result.conformers) == source.n_conformers

    def test_default_path_still_uses_etkdg(self):
        """With no supplied conformers, ETKDG is still used."""
        from unittest.mock import patch

        from presto.sample import _copy_mol_and_add_conformers

        mol = Molecule.from_smiles("CCCC")
        mol.generate_conformers(n_conformers=1)

        with patch.object(
            Molecule, "generate_conformers", autospec=True
        ) as mock_generate:
            _copy_mol_and_add_conformers(mol, n_conformers=3)

        mock_generate.assert_called_once()


class TestGetMoleculeFromDataset:
    """Tests for _get_molecule_from_dataset function."""

    def test_extracts_molecule_from_dataset(self):
        """Test extracting molecule from dataset."""
        mol = Molecule.from_smiles("CCO")
        smiles = mol.to_smiles(isomeric=True, explicit_hydrogens=True, mapped=True)

        dataset = create_dataset_with_uniform_weights(
            smiles=smiles,
            coords=torch.zeros(1, mol.n_atoms, 3, dtype=torch.float64),
            energy=torch.zeros(1, dtype=torch.float64),
            forces=torch.zeros(1, mol.n_atoms, 3, dtype=torch.float64),
            energy_weight=1.0,
            forces_weight=1.0,
        )

        result = _get_molecule_from_dataset(dataset)

        assert isinstance(result, Molecule)
        assert result.n_atoms == mol.n_atoms

    def test_keeps_atom_order(self):
        """The molecule's atoms, and so its torsions, follow the dataset's order."""
        mol = Molecule.from_smiles("CC(O)CC", allow_undefined_stereo=True)
        dataset = create_dataset_with_uniform_weights(
            smiles=mapped_smiles(mol),
            coords=torch.zeros(1, mol.n_atoms, 3, dtype=torch.float64),
            energy=torch.zeros(1, dtype=torch.float64),
            forces=torch.zeros(1, mol.n_atoms, 3, dtype=torch.float64),
            energy_weight=1.0,
            forces_weight=1.0,
        )

        result = _get_molecule_from_dataset(dataset)

        assert [a.atomic_number for a in result.atoms] == [
            a.atomic_number for a in mol.atoms
        ]
        assert get_rot_torsions_by_rot_bond(result) == get_rot_torsions_by_rot_bond(mol)


class TestTorsionMinimisationRestrainsTheRightAtoms:
    """Torsion-restrained minimisation restrains the dataset's own torsions."""

    @staticmethod
    def _reordered_butane(dihedral: float) -> tuple[Molecule, tuple[int, ...]]:
        """Return butane with its atoms in reverse order, and its C-C-C-C torsion.

        Reversing the atoms puts the hydrogens first, so this order is not the one
        ``Molecule.from_smiles`` gives. The C-C-C-C torsion is set to ``dihedral``
        degrees, near an eclipsed maximum, so it relaxes away unless restrained.
        """
        template = Molecule.from_smiles("CCCC")
        template.generate_conformers(n_conformers=1)
        conformer = template.to_rdkit().GetConformer()
        rdMolTransforms.SetDihedralDeg(conformer, 0, 1, 2, 3, dihedral)
        mol = Molecule.from_smiles("CCCC")
        mol.add_conformer(conformer.GetPositions() * off_unit.angstrom)

        n_atoms = mol.n_atoms
        reordered = mol.remap({i: n_atoms - 1 - i for i in range(n_atoms)})
        torsion = tuple(n_atoms - 1 - i for i in (0, 1, 2, 3))
        assert all(reordered.atoms[i].atomic_number == 6 for i in torsion)
        return reordered, torsion

    @staticmethod
    def _dihedral(mol: Molecule, coords: np.ndarray, torsion) -> float:
        """Return the dihedral of ``torsion`` in each frame of ``coords`` (Å), in degrees."""
        trajectory = mdtraj.Trajectory(
            xyz=coords.reshape(-1, mol.n_atoms, 3) / 10.0,
            topology=mdtraj.Topology.from_openmm(mol.to_topology().to_openmm()),
        )
        return np.rad2deg(mdtraj.compute_dihedrals(trajectory, [torsion])[:, 0])

    @pytest.mark.parametrize(
        ("force_constant", "restrained"),
        [
            pytest.param(1.0e5, True, id="restrained"),
            # A control: without the restraint the torsion relaxes, so the restrained
            # case can only pass if the restraint acts on the right atoms
            pytest.param(0.0, False, id="unrestrained"),
        ],
    )
    def test_restrains_dataset_torsions(self, force_constant, restrained):
        """Restraints follow the dataset's atom order, not the canonical one."""
        start = 120.0
        mol, torsion = self._reordered_butane(start)
        coords = torch.tensor(
            mol.conformers[0].m_as(off_unit.angstrom), dtype=torch.float64
        ).unsqueeze(0)
        dataset = create_dataset_with_uniform_weights(
            smiles=mapped_smiles(mol),
            coords=coords,
            energy=torch.zeros(1, dtype=torch.float64),
            forces=torch.zeros_like(coords),
            energy_weight=1.0,
            forces_weight=1.0,
        )
        dataset.set_format("torch")

        interchange = openff.interchange.Interchange.from_smirnoff(
            ForceField(SAGE), Topology.from_molecules(mol)
        )
        # The MM force field stands in for the MLP, so no model is needed
        ml_simulation, mm_simulation = (
            _build_mm_simulation(
                interchange,
                300.0 * omm_unit.kelvin,
                1.0 * omm_unit.femtoseconds,
                torch.device("cpu"),
            )[0]
            for _ in range(2)
        )

        with patch(
            "presto.sample._add_torsion_restraint_forces",
            wraps=_add_torsion_restraint_forces,
        ) as add_restraints:
            mm_min, ml_min = generate_torsion_minimised_dataset(
                dataset,
                ml_simulation,
                mm_simulation,
                torsion_restraint_force_constant=force_constant,
                ml_minimisation_steps=200,
                mm_minimisation_steps=200,
            )

        # Both simulations restrain the torsions of the molecule in the dataset's order
        expected = list(get_rot_torsions_by_rot_bond(mol).values())
        assert [call.args[1] for call in add_restraints.call_args_list] == [
            expected,
            expected,
        ]
        assert any(set(t[1:3]) == set(torsion[1:3]) for t in expected)

        for minimised in (ml_min, mm_min):
            final = self._dihedral(mol, minimised[0]["coords"].numpy(), torsion)
            moved = np.abs((final - start + 180.0) % 360.0 - 180.0)
            if restrained:
                assert np.all(moved < 5.0)
            else:
                assert np.all(moved > 10.0)


class TestGetTorsionBiasForces:
    """Tests for _get_torsion_bias_forces function."""

    def test_returns_bias_variables_for_rotatable_bonds(self):
        """Test that bias variables are created for rotatable bonds."""
        mol = Molecule.from_smiles("CCCC")  # Butane has rotatable bonds
        mol.generate_conformers(n_conformers=1)

        bias_vars = _get_torsion_bias_forces(
            mol,
            torsions_to_include=DEFAULT_TORSIONS_TO_INCLUDE_SMARTS,
            torsions_to_exclude=DEFAULT_TORSIONS_TO_EXCLUDE_SMARTS,
        )

        assert len(bias_vars) > 0
        assert all(
            isinstance(v, openmm.app.metadynamics.BiasVariable) for v in bias_vars
        )

    def test_returns_empty_for_no_rotatable_bonds(self):
        """Test returns empty list for molecule with no rotatable bonds."""
        mol = Molecule.from_smiles("C")  # Methane
        mol.generate_conformers(n_conformers=1)

        bias_vars = _get_torsion_bias_forces(
            mol,
            torsions_to_include=DEFAULT_TORSIONS_TO_INCLUDE_SMARTS,
            torsions_to_exclude=DEFAULT_TORSIONS_TO_EXCLUDE_SMARTS,
        )

        assert len(bias_vars) == 0

    def test_custom_bias_width(self):
        """Test that custom bias width is applied."""
        from presto.sample import _get_torsion_bias_forces

        mol = Molecule.from_smiles("CCCC")
        mol.generate_conformers(n_conformers=1)

        custom_width = 0.5
        bias_vars = _get_torsion_bias_forces(
            mol,
            torsions_to_include=DEFAULT_TORSIONS_TO_INCLUDE_SMARTS,
            torsions_to_exclude=DEFAULT_TORSIONS_TO_EXCLUDE_SMARTS,
            bias_width=custom_width,
        )

        assert len(bias_vars) > 0
        # Verify bias width was set (BiasVariable stores it internally)
        for bv in bias_vars:
            assert bv.biasWidth == custom_width


class TestFindAvailableForceGroupEdgeCases:
    """Edge case tests for _find_available_force_group."""

    def test_all_groups_exhausted_raises(self):
        """Test that exhausting all force groups raises RuntimeError."""
        system = openmm.System()
        for i in range(32):
            f = openmm.CustomBondForce("0")
            f.setForceGroup(i)
            system.addForce(f)

        sim = MagicMock()
        sim.system = system

        with pytest.raises(RuntimeError, match="All force groups"):
            _find_available_force_group(sim)

    def test_finds_gap_in_used_groups(self):
        """Test that function finds gaps in used force groups."""
        system = openmm.System()
        # Use groups 0, 1, 3 (skip 2)
        for i in [0, 1, 3]:
            f = openmm.CustomBondForce("0")
            f.setForceGroup(i)
            system.addForce(f)

        sim = MagicMock()
        sim.system = system

        result = _find_available_force_group(sim)

        assert result == 2  # Should find the gap


class TestSamplingFunctionsValidation:
    """Tests for validation in sampling functions."""

    def test_sample_mmmd_validates_output_paths(self, mock_molecule):
        """Test that sample_mmmd validates output paths."""
        settings_obj = MMMDSamplingSettings(
            sampling_protocol="mm_md",
            timestep=2.0 * omm_unit.femtoseconds,
            temperature=300.0 * omm_unit.kelvin,
            n_conformers=1,
        )

        with pytest.raises(ValueError, match="Output paths must contain exactly"):
            sample_mmmd(
                [mock_molecule],
                MagicMock(),
                torch.device("cpu"),
                settings_obj,
                {},  # Missing required output paths
            )

    def test_sample_mlmd_validates_output_paths(self, mock_molecule):
        """Test that sample_mlmd validates output paths."""
        settings_obj = MLMDSamplingSettings(
            sampling_protocol="ml_md",
            timestep=2.0 * omm_unit.femtoseconds,
            temperature=300.0 * omm_unit.kelvin,
            n_conformers=1,
        )

        with pytest.raises(ValueError, match="Output paths must contain exactly"):
            sample_mlmd(
                [mock_molecule],
                MagicMock(),
                torch.device("cpu"),
                settings_obj,
                {},
            )

    def test_sample_mmmd_metadynamics_validates_output_paths(self, mock_molecule):
        """Test that sample_mmmd_metadynamics validates output paths."""
        settings_obj = MMMDMetadynamicsSamplingSettings(
            sampling_protocol="mm_md_metadynamics",
            timestep=2.0 * omm_unit.femtoseconds,
            temperature=300.0 * omm_unit.kelvin,
            n_conformers=1,
            metadynamics_settings=MetadynamicsSettings(
                bias_frequency=0.1 * omm_unit.picoseconds,
                bias_save_frequency=0.1 * omm_unit.picoseconds,
                bias_height=2.0 * omm_unit.kilojoules_per_mole,
            ),
        )

        with pytest.raises(ValueError, match="Output paths must contain exactly"):
            sample_mmmd_metadynamics(
                [mock_molecule],
                MagicMock(),
                torch.device("cpu"),
                settings_obj,
                {},
            )

    def test_sample_mmmd_metadynamics_with_torsion_min_validates_output_paths(
        self, mock_molecule
    ):
        """Test that sample_mmmd_metadynamics_with_torsion_minimisation validates output paths."""
        settings_obj = MMMDMetadynamicsTorsionMinimisationSamplingSettings(
            sampling_protocol="mm_md_metadynamics_torsion_minimisation",
            timestep=2.0 * omm_unit.femtoseconds,
            temperature=300.0 * omm_unit.kelvin,
            n_conformers=1,
            metadynamics_settings=MetadynamicsSettings(
                bias_frequency=0.1 * omm_unit.picoseconds,
                bias_save_frequency=0.1 * omm_unit.picoseconds,
                bias_height=2.0 * omm_unit.kilojoules_per_mole,
            ),
        )

        with pytest.raises(ValueError, match="Output paths must contain exactly"):
            sample_mmmd_metadynamics_with_torsion_minimisation(
                [mock_molecule],
                MagicMock(),
                torch.device("cpu"),
                settings_obj,
                {},
            )


class TestGenerateTorsionMinimisedDatasetEdgeCases:
    """Edge case tests for generate_torsion_minimised_dataset."""

    def test_empty_torsions_returns_empty_dataset(self):
        """Test that molecule with no torsions returns empty dataset."""
        mol = Molecule.from_smiles("C")  # Methane - no rotatable bonds
        smiles = mol.to_smiles(isomeric=True, explicit_hydrogens=True, mapped=True)

        dataset = create_dataset_with_uniform_weights(
            smiles=smiles,
            coords=torch.zeros(1, mol.n_atoms, 3, dtype=torch.float64),
            energy=torch.zeros(1, dtype=torch.float64),
            forces=torch.zeros(1, mol.n_atoms, 3, dtype=torch.float64),
            energy_weight=1.0,
            forces_weight=1.0,
        )

        with patch("presto.sample.get_rot_torsions_by_rot_bond", return_value={}):
            mm_result, _ml_result = generate_torsion_minimised_dataset(
                mm_dataset=dataset,
                ml_simulation=MagicMock(),
                mm_simulation=MagicMock(),
            )

        # Should return datasets with 0 conformations
        assert len(mm_result) == 1
        assert mm_result[0]["energy"].shape[0] == 0


class TestGenerateTorsionMinimisedDatasetIntegration:
    """Integration tests for generate_torsion_minimised_dataset."""

    def test_full_torsion_minimisation_workflow(self):
        """Test the full torsion minimisation workflow with mocked minimisation."""
        # Use butane which has a rotatable torsion
        mol = Molecule.from_smiles("CCCC")
        mol.generate_conformers(n_conformers=1)
        smiles = mol.to_smiles(isomeric=True, explicit_hydrogens=True, mapped=True)
        n_atoms = mol.n_atoms

        # Create dataset with random coords
        coords = torch.rand(2, n_atoms, 3, dtype=torch.float64)
        dataset = create_dataset_with_uniform_weights(
            smiles=smiles,
            coords=coords,
            energy=torch.rand(2, dtype=torch.float64),
            forces=torch.rand(2, n_atoms, 3, dtype=torch.float64),
            energy_weight=1.0,
            forces_weight=1.0,
        )

        # Create mock simulations
        def create_mock_sim():
            sim = MagicMock()
            sim.system = openmm.System()
            for _ in range(n_atoms):
                sim.system.addParticle(12.0)
            sim.context = MagicMock()
            state = MagicMock()
            state.getPositions.return_value = omm_unit.Quantity(
                np.random.default_rng().random((n_atoms, 3)), omm_unit.angstrom
            )
            state.getPotentialEnergy.return_value = omm_unit.Quantity(
                10.0, omm_unit.kilocalorie_per_mole
            )
            state.getForces.return_value = omm_unit.Quantity(
                np.random.default_rng().random((n_atoms, 3)),
                omm_unit.kilocalorie_per_mole / omm_unit.angstrom,
            )
            sim.context.getState.return_value = state
            return sim

        ml_sim = create_mock_sim()
        mm_sim = create_mock_sim()

        # Mock _minimize_with_frozen_torsions to avoid the slow operation
        with patch("presto.sample._minimize_with_frozen_torsions") as mock_min:
            mock_min.return_value = (
                np.random.default_rng().random((n_atoms, 3)),
                10.0,
                np.random.default_rng().random((n_atoms, 3)),
            )

            mm_result, ml_result = generate_torsion_minimised_dataset(
                mm_dataset=dataset,
                ml_simulation=ml_sim,
                mm_simulation=mm_sim,
                torsion_restraint_force_constant=1000.0,
                ml_minimisation_steps=1,
                mm_minimisation_steps=1,
            )

        # Should return datasets with same number of conformations as input
        assert len(mm_result) == 1
        assert len(ml_result) == 1
        assert mm_result[0]["energy"].shape[0] == 2
        assert ml_result[0]["energy"].shape[0] == 2

    def test_saves_pdb_when_path_provided(self, tmp_path):
        """Test that PDB files are saved when paths are provided."""
        # Use butane - has rotatable bonds
        mol = Molecule.from_smiles("CCCC")
        mol.generate_conformers(n_conformers=1)
        smiles = mol.to_smiles(isomeric=True, explicit_hydrogens=True, mapped=True)
        n_atoms = mol.n_atoms

        coords = torch.rand(1, n_atoms, 3, dtype=torch.float64)
        dataset = create_dataset_with_uniform_weights(
            smiles=smiles,
            coords=coords,
            energy=torch.rand(1, dtype=torch.float64),
            forces=torch.rand(1, n_atoms, 3, dtype=torch.float64),
            energy_weight=1.0,
            forces_weight=1.0,
        )

        # Create mock simulations
        def create_mock_sim():
            sim = MagicMock()
            sim.system = openmm.System()
            for _ in range(n_atoms):
                sim.system.addParticle(12.0)
            sim.context = MagicMock()
            state = MagicMock()
            state.getPositions.return_value = omm_unit.Quantity(
                np.random.default_rng().random((n_atoms, 3)), omm_unit.angstrom
            )
            state.getPotentialEnergy.return_value = omm_unit.Quantity(
                10.0, omm_unit.kilocalorie_per_mole
            )
            state.getForces.return_value = omm_unit.Quantity(
                np.random.default_rng().random((n_atoms, 3)),
                omm_unit.kilocalorie_per_mole / omm_unit.angstrom,
            )
            sim.context.getState.return_value = state
            # Need a real topology for PDB writing
            sim.topology = mol.to_topology().to_openmm()
            return sim

        ml_sim = create_mock_sim()
        mm_sim = create_mock_sim()

        ml_pdb = tmp_path / "ml_min.pdb"
        mm_pdb = tmp_path / "mm_min.pdb"

        # Mock _minimize_with_frozen_torsions to avoid slow operation
        with patch("presto.sample._minimize_with_frozen_torsions") as mock_min:
            mock_min.return_value = (
                np.random.default_rng().random((n_atoms, 3)),
                10.0,
                np.random.default_rng().random((n_atoms, 3)),
            )

            generate_torsion_minimised_dataset(
                mm_dataset=dataset,
                ml_simulation=ml_sim,
                mm_simulation=mm_sim,
                ml_pdb_path=ml_pdb,
                mm_pdb_path=mm_pdb,
            )

        # Check PDB files were created
        assert ml_pdb.exists()
        assert mm_pdb.exists()


class TestRecalculateEnergiesAndForces:
    """Tests for recalculate_energies_and_forces function."""

    def test_recalculates_with_simulation(self, mock_simulation):
        """Test that function recalculates energies and forces using simulation."""
        # Create a simple dataset
        mol = Molecule.from_smiles("C")  # Methane
        smiles = mol.to_smiles(isomeric=True, explicit_hydrogens=True, mapped=True)
        n_conf = 2
        n_atoms = mol.n_atoms

        # descent.targets.energy.create_dataset expects a different format
        import descent.targets.energy

        original_dataset = descent.targets.energy.create_dataset(
            [
                {
                    "smiles": smiles,
                    "coords": torch.rand(n_conf, n_atoms, 3),
                    "energy": torch.rand(n_conf),
                    "forces": torch.rand(n_conf, n_atoms, 3),
                }
            ]
        )

        result = recalculate_energies_and_forces(original_dataset, mock_simulation)

        assert len(result) == 1
        # Verify dataset entry has expected structure
        entry = result[0]
        assert "smiles" in entry
        assert "coords" in entry
        assert "energy" in entry
        assert "forces" in entry
        # Verify shapes match input
        assert len(entry["energy"]) == n_conf
        # Verify simulation was called for each conformation
        assert mock_simulation.context.setPositions.call_count == n_conf
        assert mock_simulation.context.getState.call_count == n_conf


class TestRunMdFunction:
    """Tests for _run_md helper function."""

    def test_run_md_basic_structure(self, mock_molecule, mock_simulation):
        """Test that _run_md returns correctly structured dataset."""
        step_fn = MagicMock()

        dataset = _run_md(
            mol=mock_molecule,
            simulation=mock_simulation,
            step_fn=step_fn,
            equilibration_n_steps_per_conformer=10,
            production_n_snapshots_per_conformer=2,
            production_n_steps_per_snapshot_per_conformer=5,
            pdb_reporter_path=None,
        )

        # Verify dataset structure
        assert len(dataset) == 1
        entry = dataset[0]
        assert "smiles" in entry
        assert "coords" in entry
        assert "energy" in entry
        assert "forces" in entry

        # Verify minimizeEnergy was called
        assert mock_simulation.minimizeEnergy.called
        # Verify step function was called
        assert step_fn.call_count >= 1

    def test_run_md_with_pdb_reporter(self, mock_molecule, mock_simulation, tmp_path):
        """Test that _run_md handles PDB reporter path."""
        step_fn = MagicMock()
        pdb_path = str(tmp_path / "trajectory.pdb")

        # Mock PDBReporter to avoid file writing issues
        with patch("presto.sample.PDBReporter") as mock_reporter:
            dataset = _run_md(
                mol=mock_molecule,
                simulation=mock_simulation,
                step_fn=step_fn,
                equilibration_n_steps_per_conformer=10,
                production_n_snapshots_per_conformer=1,
                production_n_steps_per_snapshot_per_conformer=5,
                pdb_reporter_path=pdb_path,
            )

        # Verify PDBReporter was created
        assert mock_reporter.called
        assert len(dataset) == 1


class TestForceGroupsExcluding:
    """Tests for the _force_groups_excluding bitmask helper."""

    @pytest.mark.parametrize("excluded", [0, 5, 31])
    def test_excluded_group_is_clear_and_others_set(self, excluded):
        """Test that only the excluded group's bit is clear."""
        mask = _force_groups_excluding(excluded)

        for group in range(32):
            expected = group != excluded
            assert bool(mask & (1 << group)) is expected

    def test_all_groups_when_excluding_out_of_range(self):
        """Test that excluding a group outside 0-31 selects everything."""
        assert _force_groups_excluding(32) == (1 << 32) - 1


class TestRunMdRestraintHooks:
    """Tests for the torsion restraint hooks added to _run_md."""

    def test_on_conformer_start_called_per_conformer(self, mock_simulation):
        """Test that the hook is called once per conformer with that conformer's coords."""
        mol = Molecule.from_smiles("CCCC")
        mol.generate_conformers(n_conformers=3, rms_cutoff=0.0 * off_unit.angstrom)
        assert len(mol.conformers) > 1

        hook = MagicMock()

        _run_md(
            mol=mol,
            simulation=mock_simulation,
            step_fn=MagicMock(),
            equilibration_n_steps_per_conformer=1,
            production_n_snapshots_per_conformer=1,
            production_n_steps_per_snapshot_per_conformer=1,
            pdb_reporter_path=None,
            on_conformer_start=hook,
        )

        assert hook.call_count == len(mol.conformers)

        # Each call must receive its own conformer's coordinates, in Angstroms
        for conformer, call in zip(mol.conformers, hook.call_args_list, strict=True):
            passed_coords = call.args[0]
            np.testing.assert_allclose(
                passed_coords, conformer.m_as(off_unit.angstrom), rtol=1e-6
            )

    def test_hook_runs_before_minimisation(self, mock_molecule, mock_simulation):
        """Test that restraints are retargeted before the pre-production minimisation."""
        call_order = []

        mock_simulation.minimizeEnergy.side_effect = lambda **_: call_order.append(
            "minimise"
        )

        _run_md(
            mol=mock_molecule,
            simulation=mock_simulation,
            step_fn=MagicMock(),
            equilibration_n_steps_per_conformer=1,
            production_n_snapshots_per_conformer=1,
            production_n_steps_per_snapshot_per_conformer=1,
            pdb_reporter_path=None,
            on_conformer_start=lambda _coords: call_order.append("restrain"),
        )

        assert call_order == ["restrain", "minimise"]

    def test_defaults_record_all_force_groups(self, mock_molecule, mock_simulation):
        """Test that existing callers keep recording every force group."""
        _run_md(
            mol=mock_molecule,
            simulation=mock_simulation,
            step_fn=MagicMock(),
            equilibration_n_steps_per_conformer=1,
            production_n_snapshots_per_conformer=1,
            production_n_steps_per_snapshot_per_conformer=1,
            pdb_reporter_path=None,
        )

        recording_calls = [
            call
            for call in mock_simulation.context.getState.call_args_list
            if call.kwargs.get("getEnergy")
        ]
        assert recording_calls
        for call in recording_calls:
            assert call.kwargs["groups"] == -1


class TestSamplingFunctionsRegistry:
    """Tests for sampling function registry."""

    def test_all_sampling_functions_registered(self):
        """Test that all sampling settings have registered functions."""
        from presto import settings
        from presto.sample import _SAMPLING_FNS_REGISTRY

        expected_settings = [
            settings.MMMDSamplingSettings,
            settings.MLMDSamplingSettings,
            settings.MMMDMetadynamicsSamplingSettings,
            settings.MMMDMetadynamicsTorsionMinimisationSamplingSettings,
            settings.MMMDTorsionRestrainedTorsionMinimisationSamplingSettings,
            settings.PreComputedDatasetSettings,
        ]

        for settings_cls in expected_settings:
            assert settings_cls in _SAMPLING_FNS_REGISTRY
            assert callable(_SAMPLING_FNS_REGISTRY[settings_cls])

    def test_registry_functions_have_correct_signature(self):
        """Test that registered functions have the expected signature."""
        import inspect

        from presto.sample import _SAMPLING_FNS_REGISTRY

        expected_params = {"mols", "off_ff", "device", "settings", "output_paths"}

        for _settings_cls, fn in _SAMPLING_FNS_REGISTRY.items():
            sig = inspect.signature(fn)
            actual_params = set(sig.parameters.keys())
            assert actual_params == expected_params, f"{fn.__name__} has wrong params"


class TestAddTorsionRestraintForcesWithParticles:
    """Tests for _add_torsion_restraint_forces with real particles."""

    def test_adds_forces_with_initial_angles(self):
        """Test adding torsion restraints with initial angles."""
        system = openmm.System()
        for _ in range(8):
            system.addParticle(12.0)

        sim = MagicMock()
        sim.system = system
        sim.context = MagicMock()

        torsion_indices = [(0, 1, 2, 3), (4, 5, 6, 7)]
        initial_angles = [0.5, 1.0]
        k = 100.0

        indices, _group = _add_torsion_restraint_forces(
            sim, torsion_indices, k, initial_angles
        )

        assert len(indices) == 2
        assert sim.context.reinitialize.called


class TestMinimizeWithFrozenTorsions:
    """Tests for _minimize_with_frozen_torsions function."""

    def test_minimize_basic(self, mock_simulation):
        """Test basic minimization with frozen torsions."""
        from presto.sample import _minimize_with_frozen_torsions

        # Setup mock
        mock_simulation.system = MagicMock()
        mock_force = MagicMock()
        mock_simulation.system.getForce.return_value = mock_force
        mock_force.getTorsionParameters.return_value = [0, 1, 2, 3, [0.0, 0.0]]

        # Mock the topology for mdtraj
        mock_simulation.topology = MagicMock()

        torsion_atoms_list = [(0, 1, 2, 3)]
        coords = np.zeros((9, 3))
        force_indices = [0]

        with (
            patch("presto.sample.mdtraj.Topology.from_openmm") as mock_from_openmm,
            patch("presto.sample.mdtraj.Trajectory") as mock_traj_class,
            patch("presto.sample.mdtraj.compute_dihedrals") as mock_compute,
            patch("presto.sample._update_torsion_restraints") as mock_update,
        ):
            # Set up mock return values
            mock_from_openmm.return_value = MagicMock()
            mock_traj = MagicMock()
            mock_traj_class.return_value = mock_traj
            mock_compute.return_value = np.array([[0.0]])

            _result_coords, _result_energy, _result_forces = (
                _minimize_with_frozen_torsions(
                    mock_simulation,
                    coords,
                    torsion_atoms_list,
                    force_indices,
                    100.0,  # force constant
                    0,  # restraint force group
                    5,  # max iterations
                )
            )

        assert mock_simulation.minimizeEnergy.called
        assert mock_update.called


class TestSampleMmmdIntegration:
    """Integration tests for sample_mmmd function."""

    def test_sample_mmmd_single_molecule_minimal(self, tmp_path):
        """Test sample_mmmd with minimal settings to exercise full code path."""
        mol = Molecule.from_smiles("CC")  # Ethane - simple molecule
        mol.generate_conformers(n_conformers=1)

        ff = ForceField(SAGE)

        settings_obj = MMMDSamplingSettings(
            sampling_protocol="mm_md",
            timestep=1.0 * omm_unit.femtoseconds,
            temperature=300.0 * omm_unit.kelvin,
            n_conformers=1,
            equilibration_sampling_time_per_conformer=0.002
            * omm_unit.picoseconds,  # 2 steps
            production_sampling_time_per_conformer=0.002
            * omm_unit.picoseconds,  # 2 steps
            snapshot_interval=0.001 * omm_unit.picoseconds,  # Every step
        )

        # PDB output is required by settings
        pdb_dir = tmp_path / "pdb"
        pdb_dir.mkdir()
        output_paths = {OutputType.PDB_TRAJECTORY: pdb_dir}

        # Mock ML potential creation to avoid needing actual ML models
        with patch("presto.sample.mlp.get_ml_omm_system") as mock_ml_sys:
            # Create a mock system that returns a real OpenMM system
            mock_system = openmm.System()
            for _ in range(mol.n_atoms):
                mock_system.addParticle(12.0)
            # Add a simple force so it doesn't blow up
            force = openmm.CustomExternalForce("0")
            mock_system.addForce(force)
            mock_ml_sys.return_value = mock_system

            result = sample_mmmd(
                [mol], ff, torch.device("cpu"), settings_obj, output_paths
            )

        assert len(result) == 1
        assert isinstance(result[0], datasets.Dataset)
        # Verify weighted dataset structure
        entry = result[0][0]
        assert "smiles" in entry
        assert "coords" in entry
        assert "energy" in entry
        assert "forces" in entry
        assert "energy_weights" in entry
        assert "forces_weights" in entry
        # Verify weights are set
        assert len(entry["energy_weights"]) == len(entry["energy"])
        assert len(entry["forces_weights"]) == len(entry["energy"])

    def test_sample_mmmd_uses_starting_conformers(
        self, tmp_path, write_multiconformer_sdf
    ):
        """sample_mmmd starts from a supplied SDF's conformers, ignoring n_conformers."""
        from openff.units import unit as off_unit

        # Build a 3-conformer SDF for the molecule being sampled.
        source = Molecule.from_smiles("CCCCCO")
        source.generate_conformers(n_conformers=3, rms_cutoff=0.0 * off_unit.angstrom)
        n_supplied = source.n_conformers
        assert n_supplied > 1
        sdf = tmp_path / "confs.sdf"
        write_multiconformer_sdf(source, sdf)

        mol = Molecule.from_smiles("CCCCCO")
        ff = ForceField(SAGE)

        settings_obj = MMMDSamplingSettings(
            sampling_protocol="mm_md",
            timestep=1.0 * omm_unit.femtoseconds,
            temperature=300.0 * omm_unit.kelvin,
            n_conformers=1,  # deliberately != number supplied; must be ignored
            starting_conformers=sdf,
            equilibration_sampling_time_per_conformer=0.0 * omm_unit.picoseconds,
            production_sampling_time_per_conformer=0.002 * omm_unit.picoseconds,
            snapshot_interval=0.001 * omm_unit.picoseconds,  # 2 snapshots/conformer
        )

        pdb_dir = tmp_path / "pdb"
        pdb_dir.mkdir()
        output_paths = {OutputType.PDB_TRAJECTORY: pdb_dir}

        with patch("presto.sample.mlp.get_ml_omm_system") as mock_ml_sys:
            mock_system = openmm.System()
            for _ in range(mol.n_atoms):
                mock_system.addParticle(12.0)
            mock_system.addForce(openmm.CustomExternalForce("0"))
            mock_ml_sys.return_value = mock_system

            result = sample_mmmd(
                [mol], ff, torch.device("cpu"), settings_obj, output_paths
            )

        # 2 snapshots per conformer * the number of supplied conformers (not n_conformers).
        expected_snapshots = 2 * n_supplied
        assert len(result[0][0]["energy"]) == expected_snapshots

    def test_sample_mmmd_with_pdb_output(self, tmp_path):
        """Test sample_mmmd with PDB trajectory output."""
        mol = Molecule.from_smiles("C")  # Methane
        mol.generate_conformers(n_conformers=1)

        ff = ForceField(SAGE)

        settings_obj = MMMDSamplingSettings(
            sampling_protocol="mm_md",
            timestep=1.0 * omm_unit.femtoseconds,
            temperature=300.0 * omm_unit.kelvin,
            n_conformers=1,
            equilibration_sampling_time_per_conformer=0.001 * omm_unit.picoseconds,
            production_sampling_time_per_conformer=0.001 * omm_unit.picoseconds,
            snapshot_interval=0.001 * omm_unit.picoseconds,
        )

        # Use a file path with .pdb extension so get_mol_path creates pdb_mol0.pdb
        pdb_base = tmp_path / "trajectory.pdb"
        output_paths = {OutputType.PDB_TRAJECTORY: pdb_base}

        with patch("presto.sample.mlp.get_ml_omm_system") as mock_ml_sys:
            mock_system = openmm.System()
            for _ in range(mol.n_atoms):
                mock_system.addParticle(12.0)
            force = openmm.CustomExternalForce("0")
            mock_system.addForce(force)
            mock_ml_sys.return_value = mock_system

            result = sample_mmmd(
                [mol], ff, torch.device("cpu"), settings_obj, output_paths
            )

        assert len(result) == 1
        assert isinstance(result[0], datasets.Dataset)
        # Verify dataset has weighted structure
        entry = result[0][0]
        assert "energy_weights" in entry
        assert "forces_weights" in entry
        # Verify PDB file was created for mol_0 (get_mol_path creates trajectory_mol0.pdb)
        pdb_file = tmp_path / "trajectory_mol0.pdb"
        assert pdb_file.exists()


class TestSampleMlmdIntegration:
    """Integration tests for sample_mlmd function."""

    def test_sample_mlmd_single_molecule_minimal(self, tmp_path):
        """Test sample_mlmd with minimal settings."""
        mol = Molecule.from_smiles("C")  # Methane
        mol.generate_conformers(n_conformers=1)

        ff = ForceField(SAGE)

        settings_obj = MLMDSamplingSettings(
            sampling_protocol="ml_md",
            timestep=1.0 * omm_unit.femtoseconds,
            temperature=300.0 * omm_unit.kelvin,
            n_conformers=1,
            equilibration_sampling_time_per_conformer=0.001 * omm_unit.picoseconds,
            production_sampling_time_per_conformer=0.001 * omm_unit.picoseconds,
            snapshot_interval=0.001 * omm_unit.picoseconds,
        )

        # PDB output is required by settings
        pdb_dir = tmp_path / "pdb"
        pdb_dir.mkdir()
        output_paths = {OutputType.PDB_TRAJECTORY: pdb_dir}

        with patch("presto.sample.mlp.get_ml_omm_system") as mock_ml_sys:
            mock_system = openmm.System()
            for _ in range(mol.n_atoms):
                mock_system.addParticle(12.0)
            force = openmm.CustomExternalForce("0")
            mock_system.addForce(force)
            mock_ml_sys.return_value = mock_system

            result = sample_mlmd(
                [mol], ff, torch.device("cpu"), settings_obj, output_paths
            )

        assert len(result) == 1
        assert isinstance(result[0], datasets.Dataset)
        # Verify weighted dataset structure
        entry = result[0][0]
        assert "smiles" in entry
        assert "coords" in entry
        assert "energy" in entry
        assert "forces" in entry
        assert "energy_weights" in entry
        assert "forces_weights" in entry

    def test_sample_mlmd_with_pdb_output(self, tmp_path):
        """Test sample_mlmd with PDB trajectory output."""
        mol = Molecule.from_smiles("C")
        mol.generate_conformers(n_conformers=1)

        ff = ForceField(SAGE)

        settings_obj = MLMDSamplingSettings(
            sampling_protocol="ml_md",
            timestep=1.0 * omm_unit.femtoseconds,
            temperature=300.0 * omm_unit.kelvin,
            n_conformers=1,
            equilibration_sampling_time_per_conformer=0.001 * omm_unit.picoseconds,
            production_sampling_time_per_conformer=0.001 * omm_unit.picoseconds,
            snapshot_interval=0.001 * omm_unit.picoseconds,
        )

        # Use a file path with .pdb extension so get_mol_path creates trajectory_mol0.pdb
        pdb_base = tmp_path / "trajectory.pdb"
        output_paths = {OutputType.PDB_TRAJECTORY: pdb_base}

        with patch("presto.sample.mlp.get_ml_omm_system") as mock_ml_sys:
            mock_system = openmm.System()
            for _ in range(mol.n_atoms):
                mock_system.addParticle(12.0)
            force = openmm.CustomExternalForce("0")
            mock_system.addForce(force)
            mock_ml_sys.return_value = mock_system

            result = sample_mlmd(
                [mol], ff, torch.device("cpu"), settings_obj, output_paths
            )

        assert len(result) == 1
        assert isinstance(result[0], datasets.Dataset)
        # Verify dataset has weighted structure
        entry = result[0][0]
        assert "energy_weights" in entry
        assert "forces_weights" in entry
        # Verify PDB file was created (get_mol_path creates trajectory_mol0.pdb)
        pdb_file = tmp_path / "trajectory_mol0.pdb"
        assert pdb_file.exists()


class TestSampleMmmdMetadynamicsIntegration:
    """Integration tests for sample_mmmd_metadynamics function."""

    def test_sample_metadynamics_with_rotatable_bonds(self, tmp_path):
        """Test metadynamics sampling for molecule with rotatable bonds."""
        mol = Molecule.from_smiles("CCCC")  # Butane - has rotatable bonds
        mol.generate_conformers(n_conformers=1)

        ff = ForceField(SAGE)

        settings_obj = MMMDMetadynamicsSamplingSettings(
            sampling_protocol="mm_md_metadynamics",
            timestep=1.0 * omm_unit.femtoseconds,
            temperature=300.0 * omm_unit.kelvin,
            n_conformers=1,
            metadynamics_settings=MetadynamicsSettings(
                bias_frequency=0.001 * omm_unit.picoseconds,
                bias_save_frequency=0.001 * omm_unit.picoseconds,
                bias_height=0.5 * omm_unit.kilojoules_per_mole,
            ),
            equilibration_sampling_time_per_conformer=0.001 * omm_unit.picoseconds,
            production_sampling_time_per_conformer=0.001 * omm_unit.picoseconds,
            snapshot_interval=0.001 * omm_unit.picoseconds,
        )

        bias_dir = tmp_path / "bias"
        bias_dir.mkdir()
        output_paths = {
            OutputType.PDB_TRAJECTORY: tmp_path,
            OutputType.METADYNAMICS_BIAS: bias_dir,
        }

        with patch("presto.sample.mlp.get_ml_omm_system") as mock_ml_sys:
            mock_system = openmm.System()
            for _ in range(mol.n_atoms):
                mock_system.addParticle(12.0)
            force = openmm.CustomExternalForce("0")
            mock_system.addForce(force)
            mock_ml_sys.return_value = mock_system

            result = sample_mmmd_metadynamics(
                [mol], ff, torch.device("cpu"), settings_obj, output_paths
            )

        assert len(result) == 1
        assert isinstance(result[0], datasets.Dataset)
        # Verify weighted dataset structure with all required fields
        entry = result[0][0]
        assert "smiles" in entry
        assert "coords" in entry
        assert "energy" in entry
        assert "forces" in entry
        assert "energy_weights" in entry
        assert "forces_weights" in entry
        # Verify bias directory was used (files created by metadynamics)
        assert bias_dir.exists()

    def test_sample_metadynamics_fallback_no_rotatable_bonds(self, tmp_path):
        """Test metadynamics falls back to regular MD for molecule without rotatable bonds."""
        mol = Molecule.from_smiles("C")  # Methane - no rotatable bonds
        mol.generate_conformers(n_conformers=1)

        ff = ForceField(SAGE)

        settings_obj = MMMDMetadynamicsSamplingSettings(
            sampling_protocol="mm_md_metadynamics",
            timestep=1.0 * omm_unit.femtoseconds,
            temperature=300.0 * omm_unit.kelvin,
            n_conformers=1,
            metadynamics_settings=MetadynamicsSettings(
                bias_frequency=0.001 * omm_unit.picoseconds,
                bias_save_frequency=0.001 * omm_unit.picoseconds,
                bias_height=0.5 * omm_unit.kilojoules_per_mole,
            ),
            equilibration_sampling_time_per_conformer=0.001 * omm_unit.picoseconds,
            production_sampling_time_per_conformer=0.001 * omm_unit.picoseconds,
            snapshot_interval=0.001 * omm_unit.picoseconds,
        )

        bias_dir = tmp_path / "bias"
        bias_dir.mkdir()
        output_paths = {
            OutputType.PDB_TRAJECTORY: tmp_path,
            OutputType.METADYNAMICS_BIAS: bias_dir,
        }

        with patch("presto.sample.mlp.get_ml_omm_system") as mock_ml_sys:
            mock_system = openmm.System()
            for _ in range(mol.n_atoms):
                mock_system.addParticle(12.0)
            force = openmm.CustomExternalForce("0")
            mock_system.addForce(force)
            mock_ml_sys.return_value = mock_system

            result = sample_mmmd_metadynamics(
                [mol], ff, torch.device("cpu"), settings_obj, output_paths
            )

        assert len(result) == 1
        assert isinstance(result[0], datasets.Dataset)
        # Verify weighted dataset structure (should still work even with fallback to regular MD)
        entry = result[0][0]
        assert "smiles" in entry
        assert "energy" in entry
        assert "forces" in entry
        assert "energy_weights" in entry
        assert "forces_weights" in entry


class TestSampleMmmdMetadynamicsTorsionMinIntegration:
    """Integration tests for sample_mmmd_metadynamics_with_torsion_minimisation."""

    def test_with_rotatable_bonds(self, tmp_path):
        """Test torsion minimisation workflow with rotatable bonds."""
        mol = Molecule.from_smiles("CCCC")  # Butane
        mol.generate_conformers(n_conformers=1)

        ff = ForceField(SAGE)

        settings_obj = MMMDMetadynamicsTorsionMinimisationSamplingSettings(
            sampling_protocol="mm_md_metadynamics_torsion_minimisation",
            timestep=1.0 * omm_unit.femtoseconds,
            temperature=300.0 * omm_unit.kelvin,
            n_conformers=1,
            metadynamics_settings=MetadynamicsSettings(
                bias_frequency=0.001 * omm_unit.picoseconds,
                bias_save_frequency=0.001 * omm_unit.picoseconds,
                bias_height=0.5 * omm_unit.kilojoules_per_mole,
            ),
            equilibration_sampling_time_per_conformer=0.001 * omm_unit.picoseconds,
            production_sampling_time_per_conformer=0.001 * omm_unit.picoseconds,
            snapshot_interval=0.001 * omm_unit.picoseconds,
            torsion_minimisation_settings=TorsionMinimisationSettings(
                ml_minimisation_steps=1, mm_minimisation_steps=1
            ),
        )

        bias_dir = tmp_path / "bias"
        bias_dir.mkdir()
        output_paths = {
            OutputType.PDB_TRAJECTORY: tmp_path,
            OutputType.METADYNAMICS_BIAS: bias_dir,
            OutputType.ML_MINIMISED_PDB: tmp_path / "ml_min",
            OutputType.MM_MINIMISED_PDB: tmp_path / "mm_min",
        }
        (tmp_path / "ml_min").mkdir()
        (tmp_path / "mm_min").mkdir()

        with patch("presto.sample.mlp.get_ml_omm_system") as mock_ml_sys:

            def create_mock_system(*args, **kwargs):
                mock_system = openmm.System()
                for _ in range(mol.n_atoms):
                    mock_system.addParticle(12.0)
                force = openmm.CustomExternalForce("0")
                mock_system.addForce(force)
                return mock_system

            mock_ml_sys.side_effect = create_mock_system

            result = sample_mmmd_metadynamics_with_torsion_minimisation(
                [mol], ff, torch.device("cpu"), settings_obj, output_paths
            )

        assert len(result) == 1
        assert isinstance(result[0], datasets.Dataset)

        # Verify weighted dataset structure
        entry = result[0][0]
        assert "smiles" in entry
        assert "coords" in entry
        assert "energy" in entry
        assert "forces" in entry
        assert "energy_weights" in entry
        assert "forces_weights" in entry

    def test_fallback_no_rotatable_bonds(self, tmp_path):
        """Test fallback to regular MD when molecule has no rotatable bonds."""
        mol = Molecule.from_smiles("C")  # Methane - no rotatable bonds
        mol.generate_conformers(n_conformers=1)

        ff = ForceField(SAGE)

        settings_obj = MMMDMetadynamicsTorsionMinimisationSamplingSettings(
            sampling_protocol="mm_md_metadynamics_torsion_minimisation",
            timestep=1.0 * omm_unit.femtoseconds,
            temperature=300.0 * omm_unit.kelvin,
            n_conformers=1,
            metadynamics_settings=MetadynamicsSettings(
                bias_frequency=0.001 * omm_unit.picoseconds,
                bias_save_frequency=0.001 * omm_unit.picoseconds,
                bias_height=0.5 * omm_unit.kilojoules_per_mole,
            ),
            equilibration_sampling_time_per_conformer=0.001 * omm_unit.picoseconds,
            production_sampling_time_per_conformer=0.001 * omm_unit.picoseconds,
            snapshot_interval=0.001 * omm_unit.picoseconds,
        )

        bias_dir = tmp_path / "bias"
        bias_dir.mkdir()
        output_paths = {
            OutputType.PDB_TRAJECTORY: tmp_path,
            OutputType.METADYNAMICS_BIAS: bias_dir,
            OutputType.ML_MINIMISED_PDB: tmp_path / "ml_min",
            OutputType.MM_MINIMISED_PDB: tmp_path / "mm_min",
        }
        (tmp_path / "ml_min").mkdir()
        (tmp_path / "mm_min").mkdir()

        with patch("presto.sample.mlp.get_ml_omm_system") as mock_ml_sys:
            mock_system = openmm.System()
            for _ in range(mol.n_atoms):
                mock_system.addParticle(12.0)
            force = openmm.CustomExternalForce("0")
            mock_system.addForce(force)
            mock_ml_sys.return_value = mock_system

            result = sample_mmmd_metadynamics_with_torsion_minimisation(
                [mol], ff, torch.device("cpu"), settings_obj, output_paths
            )

        assert len(result) == 1
        assert isinstance(result[0], datasets.Dataset)
        # Verify weighted dataset structure (should still work even with fallback)
        entry = result[0][0]
        assert "smiles" in entry
        assert "energy" in entry
        assert "forces" in entry
        assert "energy_weights" in entry
        assert "forces_weights" in entry


def _mock_ml_system_factory(mol):
    """Return a factory standing in for the MLP with the MM system for `mol`."""
    mm_system = ForceField(SAGE).create_openmm_system(mol.to_topology())

    def create_mock_system(*args, **kwargs):
        return openmm.XmlSerializer.clone(mm_system)

    return create_mock_system


def _torsion_restrained_settings(**overrides):
    """Build minimal torsion-restrained sampling settings for integration tests."""
    kwargs = {
        "timestep": 1.0 * omm_unit.femtoseconds,
        "temperature": 300.0 * omm_unit.kelvin,
        "n_conformers": 1,
        "equilibration_sampling_time_per_conformer": 0.001 * omm_unit.picoseconds,
        "production_sampling_time_per_conformer": 0.001 * omm_unit.picoseconds,
        "snapshot_interval": 0.001 * omm_unit.picoseconds,
        "torsion_minimisation_settings": TorsionMinimisationSettings(
            ml_minimisation_steps=1, mm_minimisation_steps=1
        ),
    }
    kwargs.update(overrides)
    return MMMDTorsionRestrainedTorsionMinimisationSamplingSettings(**kwargs)


def _torsion_restrained_output_paths(tmp_path):
    """Build the output paths the torsion-restrained protocol expects."""
    (tmp_path / "ml_min").mkdir()
    (tmp_path / "mm_min").mkdir()
    return {
        OutputType.PDB_TRAJECTORY: tmp_path,
        OutputType.ML_MINIMISED_PDB: tmp_path / "ml_min",
        OutputType.MM_MINIMISED_PDB: tmp_path / "mm_min",
    }


class TestSampleMmmdTorsionRestrainedTorsionMinIntegration:
    """Integration tests for sample_mmmd_torsion_restrained_with_torsion_minimisation."""

    def test_with_rotatable_bonds(self, tmp_path):
        """Test the torsion-restrained workflow on a molecule with rotatable bonds."""
        mol = Molecule.from_smiles("CCCC")  # Butane
        mol.generate_conformers(n_conformers=1)

        ff = ForceField(SAGE)
        settings_obj = _torsion_restrained_settings()
        output_paths = _torsion_restrained_output_paths(tmp_path)

        with patch("presto.sample.mlp.get_ml_omm_system") as mock_ml_sys:
            mock_ml_sys.side_effect = _mock_ml_system_factory(mol)

            result = sample_mmmd_torsion_restrained_with_torsion_minimisation(
                [mol], ff, torch.device("cpu"), settings_obj, output_paths
            )

        assert len(result) == 1
        assert isinstance(result[0], datasets.Dataset)

        entry = result[0][0]
        for key in (
            "smiles",
            "coords",
            "energy",
            "forces",
            "energy_weights",
            "forces_weights",
        ):
            assert key in entry

        # No metadynamics, so no bias directory should have been created
        assert not (tmp_path / "metadynamics_bias").exists()

    def test_validates_output_paths(self, tmp_path):
        """Test that a metadynamics bias path is rejected, as no bias is run."""
        mol = Molecule.from_smiles("CCCC")
        mol.generate_conformers(n_conformers=1)

        ff = ForceField(SAGE)
        settings_obj = _torsion_restrained_settings()
        output_paths = _torsion_restrained_output_paths(tmp_path)
        output_paths[OutputType.METADYNAMICS_BIAS] = tmp_path / "bias"

        with pytest.raises(ValueError, match="Output paths must contain exactly"):
            sample_mmmd_torsion_restrained_with_torsion_minimisation(
                [mol], ff, torch.device("cpu"), settings_obj, output_paths
            )

    def test_fallback_no_rotatable_bonds(self, tmp_path):
        """Test fallback to regular MD when the molecule has no rotatable bonds."""
        mol = Molecule.from_smiles("C")  # Methane
        mol.generate_conformers(n_conformers=1)

        ff = ForceField(SAGE)
        settings_obj = _torsion_restrained_settings()
        output_paths = _torsion_restrained_output_paths(tmp_path)

        with patch("presto.sample.mlp.get_ml_omm_system") as mock_ml_sys:
            mock_ml_sys.side_effect = _mock_ml_system_factory(mol)

            result = sample_mmmd_torsion_restrained_with_torsion_minimisation(
                [mol], ff, torch.device("cpu"), settings_obj, output_paths
            )

        assert len(result) == 1
        entry = result[0][0]
        assert "energy_weights" in entry
        assert "forces_weights" in entry

    def test_restraints_target_each_conformer_separately(
        self, tmp_path, write_multiconformer_sdf
    ):
        """Test that each conformer's MD stays near its own starting torsion."""
        template = Molecule.from_smiles("CCCC")
        template.generate_conformers(n_conformers=1)
        rdmol = template.to_rdkit()

        # Two conformers with clearly different central torsions, one off-minimum so
        # that it would relax away without a restraint
        mol = Molecule.from_smiles("CCCC")
        starting_angles = [180.0, 120.0]
        for angle in starting_angles:
            conformer = Chem.Conformer(rdmol.GetConformer())
            rdMolTransforms.SetDihedralDeg(conformer, 0, 1, 2, 3, angle)
            mol.add_conformer(conformer.GetPositions() * off_unit.angstrom)

        sdf_path = tmp_path / "conformers.sdf"
        write_multiconformer_sdf(mol, sdf_path)

        ff = ForceField(SAGE)
        settings_obj = _torsion_restrained_settings(
            starting_conformers=sdf_path,
            md_torsion_restraint_force_constant=10000.0
            * omm_unit.kilojoules_per_mole
            / omm_unit.radian**2,
        )
        output_paths = _torsion_restrained_output_paths(tmp_path)

        with patch("presto.sample.mlp.get_ml_omm_system") as mock_ml_sys:
            mock_ml_sys.side_effect = _mock_ml_system_factory(mol)

            result = sample_mmmd_torsion_restrained_with_torsion_minimisation(
                [mol], ff, torch.device("cpu"), settings_obj, output_paths
            )

        # The first entry holds the MD snapshots, one per conformer, in order
        md_entry = result[0][0]
        n_snapshots = len(md_entry["energy"])
        assert n_snapshots == len(starting_angles)
        coords = md_entry["coords"].reshape(n_snapshots, -1, 3).numpy()
        sampled = mdtraj.compute_dihedrals(
            mdtraj.Trajectory(
                xyz=coords / 10.0,
                topology=mdtraj.Topology.from_openmm(mol.to_topology().to_openmm()),
            ),
            [(0, 1, 2, 3)],
        )[:, 0]

        difference = np.angle(np.exp(1j * (sampled - np.deg2rad(starting_angles))))
        assert np.all(np.abs(difference) < np.deg2rad(10.0))


_SELECT_NO_TORSIONS = TorsionSelectionSettings(
    torsions_to_exclude_smarts=["[*:1]~[*:2]"]
)
"""A torsion selection which excludes every bond, so matches no torsions."""


def _metadynamics_torsion_min_settings(**overrides):
    """Build minimal metadynamics torsion-minimisation settings for integration tests."""
    kwargs = {
        "timestep": 1.0 * omm_unit.femtoseconds,
        "temperature": 300.0 * omm_unit.kelvin,
        "n_conformers": 1,
        "metadynamics_settings": MetadynamicsSettings(
            bias_frequency=0.001 * omm_unit.picoseconds,
            bias_save_frequency=0.001 * omm_unit.picoseconds,
        ),
        "equilibration_sampling_time_per_conformer": 0.001 * omm_unit.picoseconds,
        "production_sampling_time_per_conformer": 0.001 * omm_unit.picoseconds,
        "snapshot_interval": 0.001 * omm_unit.picoseconds,
    }
    kwargs.update(overrides)
    return MMMDMetadynamicsTorsionMinimisationSamplingSettings(**kwargs)


_PROTOCOLS = [
    pytest.param(
        _metadynamics_torsion_min_settings,
        sample_mmmd_metadynamics_with_torsion_minimisation,
        {OutputType.METADYNAMICS_BIAS},
        {
            "metadynamics_settings": MetadynamicsSettings(
                bias_frequency=0.001 * omm_unit.picoseconds,
                bias_save_frequency=0.001 * omm_unit.picoseconds,
                torsion_selection_settings=_SELECT_NO_TORSIONS,
            )
        },
        id="metadynamics",
    ),
    pytest.param(
        _torsion_restrained_settings,
        sample_mmmd_torsion_restrained_with_torsion_minimisation,
        set(),
        {"torsion_selection_settings": _SELECT_NO_TORSIONS},
        id="torsion_restrained",
    ),
]


class TestIndependentTorsionSelections:
    """The MD and minimisation stages fall back based on their own torsion selections."""

    @staticmethod
    def _run(tmp_path, make_settings, sample_fn, extra_outputs, **overrides):
        mol = Molecule.from_smiles("CCCC")
        mol.generate_conformers(n_conformers=1)

        (tmp_path / "ml_min").mkdir()
        (tmp_path / "mm_min").mkdir()
        output_paths = {
            OutputType.PDB_TRAJECTORY: tmp_path,
            OutputType.ML_MINIMISED_PDB: tmp_path / "ml_min",
            OutputType.MM_MINIMISED_PDB: tmp_path / "mm_min",
        }
        for output_type in extra_outputs:
            output_paths[output_type] = tmp_path / "bias"

        settings_obj = make_settings(
            torsion_minimisation_settings=TorsionMinimisationSettings(
                ml_minimisation_steps=1,
                mm_minimisation_steps=1,
                **overrides.pop("minimisation", {}),
            ),
            **overrides,
        )

        with patch("presto.sample.mlp.get_ml_omm_system") as mock_ml_sys:
            mock_ml_sys.side_effect = _mock_ml_system_factory(mol)
            return sample_fn(
                [mol],
                ForceField(SAGE),
                torch.device("cpu"),
                settings_obj,
                output_paths,
            )

    @pytest.mark.parametrize(
        (
            "make_settings",
            "sample_fn",
            "extra_outputs",
            "no_sampling_torsions_overrides",
        ),
        _PROTOCOLS,
    )
    def test_minimisation_runs_when_sampling_selects_no_torsions(
        self,
        tmp_path,
        make_settings,
        sample_fn,
        extra_outputs,
        no_sampling_torsions_overrides,
    ):
        """Test that an empty sampling-stage selection does not skip the minimisation."""
        result = self._run(
            tmp_path,
            make_settings,
            sample_fn,
            extra_outputs,
            **no_sampling_torsions_overrides,
        )

        # MD, ML-minimised and MM-minimised entries
        assert len(result[0]) == 3
        # No bias was run, so no bias directory was made
        assert not (tmp_path / "bias").exists()

    @pytest.mark.parametrize(
        (
            "make_settings",
            "sample_fn",
            "extra_outputs",
            "no_sampling_torsions_overrides",
        ),
        _PROTOCOLS,
    )
    def test_minimisation_skipped_when_it_selects_no_torsions(
        self,
        tmp_path,
        make_settings,
        sample_fn,
        extra_outputs,
        no_sampling_torsions_overrides,
    ):
        """Test that an empty minimisation selection skips only the minimisation."""
        result = self._run(
            tmp_path,
            make_settings,
            sample_fn,
            extra_outputs,
            minimisation={"torsion_selection_settings": _SELECT_NO_TORSIONS},
        )

        # Only the MD entry
        assert len(result[0]) == 1


class TestRunMdExcludesRestraintsFromRecord:
    """Numerical check that a masked _run_md records restraint-free energies and forces."""

    def test_recorded_values_match_an_unrestrained_system(self):
        """Test that a large restraint contributes nothing to the recorded values."""
        mol = Molecule.from_smiles("CCCC")
        mol.generate_conformers(n_conformers=1)

        interchange = openff.interchange.Interchange.from_smirnoff(
            ff := ForceField(SAGE),
            Topology.from_molecules(mol),
        )
        assert ff is not None

        temperature = 300.0 * omm_unit.kelvin
        timestep = 1.0 * omm_unit.femtoseconds
        simulation, _ = _build_mm_simulation(
            interchange, temperature, timestep, torch.device("cpu")
        )

        # Restrain the central torsion to a target 90 degrees away from where it
        # actually is, so the restraint carries a large energy and real forces.
        torsion = (0, 1, 2, 3)
        current_angle = mdtraj.compute_dihedrals(
            mdtraj.Trajectory(
                xyz=mol.conformers[0].m_as(off_unit.nanometer).reshape(1, -1, 3),
                topology=mdtraj.Topology.from_openmm(simulation.topology),
            ),
            [torsion],
        )[0][0]

        force_constant = 5000.0
        _, restraint_group = _add_torsion_restraint_forces(
            simulation,
            [torsion],
            force_constant,
            initial_angles=[float(current_angle) + np.pi / 2],
        )

        dataset = _run_md(
            mol=mol,
            simulation=simulation,
            step_fn=simulation.step,
            equilibration_n_steps_per_conformer=0,
            production_n_snapshots_per_conformer=3,
            production_n_steps_per_snapshot_per_conformer=5,
            pdb_reporter_path=None,
            record_force_groups=_force_groups_excluding(restraint_group),
        )

        entry = dataset[0]
        n_snapshots = len(entry["energy"])
        coords = entry["coords"].reshape(n_snapshots, -1, 3).numpy()
        recorded_forces = entry["forces"].reshape(n_snapshots, -1, 3).numpy()

        # Recompute on a clean system that has never seen a restraint
        clean_simulation, _ = _build_mm_simulation(
            interchange, temperature, timestep, torch.device("cpu")
        )

        clean_energies = []
        for i in range(n_snapshots):
            clean_simulation.context.setPositions(
                omm_unit.Quantity(np.array(coords[i]), omm_unit.angstrom)
            )
            state = clean_simulation.context.getState(getEnergy=True, getForces=True)
            clean_energies.append(
                state.getPotentialEnergy().value_in_unit(omm_unit.kilocalorie_per_mole)
            )
            # Forces are recorded absolutely, so they are the sharpest check: any
            # restraint contribution would show up here immediately. The tolerance
            # only has to absorb the float32 round-trip through the dataset; a leaked
            # restraint would be orders of magnitude larger than this.
            np.testing.assert_allclose(
                recorded_forces[i],
                state.getForces(asNumpy=True).value_in_unit(
                    omm_unit.kilocalorie_per_mole / omm_unit.angstrom
                ),
                atol=0.05,
            )

        # Energies in the dataset are relative to the first snapshot
        clean_relative = np.array(clean_energies) - clean_energies[0]
        np.testing.assert_allclose(np.array(entry["energy"]), clean_relative, atol=0.05)


def _ethylene_glycol_interchange():
    """Return a polar molecule with a rotatable torsion and its Interchange."""
    mol = Molecule.from_smiles("OCCO")
    mol.generate_conformers(n_conformers=1)
    interchange = openff.interchange.Interchange.from_smirnoff(
        ForceField("openff_unconstrained-2.3.0.offxml"), Topology.from_molecules(mol)
    )
    return mol, interchange


def _energy_and_forces(system, coords):
    """Return the energy (kcal/mol) and forces (kcal/mol/Å) of a system at coords (Å)."""
    context = openmm.Context(
        system,
        openmm.VerletIntegrator(1.0 * omm_unit.femtoseconds),
        openmm.Platform.getPlatformByName("CPU"),
    )
    context.setPositions(omm_unit.Quantity(np.asarray(coords), omm_unit.angstrom))
    state = context.getState(getEnergy=True, getForces=True)
    return (
        state.getPotentialEnergy().value_in_unit(omm_unit.kilocalorie_per_mole),
        state.getForces(asNumpy=True).value_in_unit(
            omm_unit.kilocalorie_per_mole / omm_unit.angstrom
        ),
    )


class TestImplicitSolvent:
    """Tests for sampling with an implicit solvent MM system."""

    @pytest.mark.parametrize("model", ["obc2", "gbn2"])
    def test_adds_gb_force_with_system_charges(self, model):
        """A single GB force is added with one particle per atom and the MM charges."""
        mol, interchange = _ethylene_glycol_interchange()

        system = _build_mm_system(interchange, model)

        gb_forces = [
            f for f in system.getForces() if isinstance(f, openmm.CustomGBForce)
        ]
        assert len(gb_forces) == 1
        assert gb_forces[0].getNumParticles() == mol.n_atoms

        (nonbonded,) = [
            f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)
        ]
        for i in range(mol.n_atoms):
            charge = nonbonded.getParticleParameters(i)[0]
            assert gb_forces[0].getParticleParameters(i)[0] == pytest.approx(
                charge.value_in_unit(omm_unit.elementary_charge)
            )

        # Solvating a polar molecule lowers its energy
        coords = mol.conformers[0].m_as(off_unit.angstrom)
        vacuum_energy, _ = _energy_and_forces(interchange.to_openmm_system(), coords)
        solvated_energy, _ = _energy_and_forces(system, coords)
        assert solvated_energy < vacuum_energy - 1.0

    def test_every_model_has_a_gb_force(self):
        """Every model allowed by the settings maps to a GB force."""
        assert set(_GB_FORCES) == set(get_args(ImplicitSolventModel))

    def test_rejects_virtual_sites(self):
        """Virtual sites have no GB radii, so they are rejected."""
        _, interchange = _ethylene_glycol_interchange()
        system = interchange.to_openmm_system()
        vsite_index = system.addParticle(0.0)
        system.setVirtualSite(
            vsite_index, openmm.TwoParticleAverageSite(0, 1, 0.5, 0.5)
        )

        with pytest.raises(ValueError, match="virtual sites"):
            _add_implicit_solvent(system, interchange.topology.to_openmm(), "obc2")

    def test_none_gives_vacuum_system(self):
        """No implicit solvent gives the same forces as the Interchange system."""
        _, interchange = _ethylene_glycol_interchange()

        def force_types(system):
            return sorted(type(f).__name__ for f in system.getForces())

        assert force_types(_build_mm_system(interchange)) == force_types(
            interchange.to_openmm_system()
        )

    @pytest.mark.parametrize("implicit_solvent", [None, "obc2"])
    @pytest.mark.parametrize(
        "protocol",
        ["mm_md", "torsion_restrained"],
    )
    def test_stored_energies_exclude_implicit_solvent(
        self, tmp_path, implicit_solvent, protocol
    ):
        """The stored energies and forces are the reference (vacuum) values.

        The MLP is replaced by the vacuum MM system, so every stored energy and force
        should match that system at the stored coordinates, and never include the
        implicit solvent used for sampling.
        """
        mol, interchange = _ethylene_glycol_interchange()

        if protocol == "mm_md":
            sample_fn = sample_mmmd
            settings_obj = MMMDSamplingSettings(
                timestep=1.0 * omm_unit.femtoseconds,
                temperature=300.0 * omm_unit.kelvin,
                n_conformers=1,
                production_sampling_time_per_conformer=0.003 * omm_unit.picoseconds,
                snapshot_interval=0.001 * omm_unit.picoseconds,
                implicit_solvent=implicit_solvent,
            )
            output_paths = {OutputType.PDB_TRAJECTORY: tmp_path}
        else:
            sample_fn = sample_mmmd_torsion_restrained_with_torsion_minimisation
            settings_obj = _torsion_restrained_settings(
                production_sampling_time_per_conformer=0.003 * omm_unit.picoseconds,
                implicit_solvent=implicit_solvent,
            )
            output_paths = _torsion_restrained_output_paths(tmp_path)

        with patch("presto.sample.mlp.get_ml_omm_system") as mock_ml_sys:
            mock_ml_sys.side_effect = _mock_ml_system_factory(mol)
            [dataset] = sample_fn(
                [mol],
                ForceField("openff_unconstrained-2.3.0.offxml"),
                torch.device("cpu"),
                settings_obj,
                output_paths,
            )

        vacuum_system = interchange.to_openmm_system()
        solvated_system = _build_mm_system(interchange, "obc2")

        for entry in dataset:
            n_confs = len(entry["energy"])
            coords = np.asarray(entry["coords"]).reshape(n_confs, -1, 3)
            energies = np.asarray(entry["energy"])
            forces = np.asarray(entry["forces"]).reshape(n_confs, -1, 3)

            vacuum = [_energy_and_forces(vacuum_system, c) for c in coords]
            solvated = [_energy_and_forces(solvated_system, c) for c in coords]

            np.testing.assert_allclose(
                forces, np.array([f for _, f in vacuum]), atol=0.05
            )
            assert not np.allclose(
                forces, np.array([f for _, f in solvated]), atol=0.05
            )

            # Stored energies are shifted by a constant within each entry
            offset = energies - np.array([e for e, _ in vacuum])
            np.testing.assert_allclose(offset, offset[0], atol=0.05)
