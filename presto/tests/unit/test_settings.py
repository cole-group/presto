"""Unit tests for settings module."""

import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st
from loguru import logger as loguru_logger
from openff.toolkit import Molecule
from openmm import unit as omm_unit
from pydantic import ValidationError
from rdkit import Chem

from presto import __version__
from presto._exceptions import InvalidSettingsError
from presto.find_torsions import (
    DEFAULT_TORSIONS_TO_EXCLUDE_SMARTS,
    DEFAULT_TORSIONS_TO_INCLUDE_SMARTS,
)
from presto.outputs import DatasetSplit
from presto.settings import (
    _DEFAULT_INPUT_PLACEHOLDER,
    _RUNTIME_OBJECT_PLACEHOLDER,
    MetadynamicsSettings,
    MLMDSamplingSettings,
    MLPSettings,
    MMMDMetadynamicsSamplingSettings,
    MMMDMetadynamicsTorsionMinimisationSamplingSettings,
    MMMDSamplingSettings,
    MMMDTorsionRestrainedTorsionMinimisationSamplingSettings,
    MoleculeInputSettings,
    MSMSettings,
    OutlierFilterSettings,
    ParamSettings,
    PreComputedDatasetSettings,
    TorsionMinimisationSettings,
    TorsionSelectionSettings,
    TrainingSettings,
    TypeGenerationSettings,
    WorkflowSettings,
)


class TestSamplingSettingsBase:
    """Tests for sampling settings base class."""

    @pytest.fixture
    def valid_mm_md_settings(self):
        """Test that default values are set correctly."""
        return MMMDSamplingSettings()

    def test_default_values(self, valid_mm_md_settings):
        """Test that default values are set correctly."""
        assert valid_mm_md_settings.mlp_settings.ml_potential == "aimnet2"
        assert valid_mm_md_settings.timestep.value_in_unit(omm_unit.femtoseconds) == 1.0
        assert valid_mm_md_settings.temperature.value_in_unit(omm_unit.kelvin) == 500.0
        assert valid_mm_md_settings.n_conformers == 10

    def test_equilibration_n_steps_per_conformer(self, valid_mm_md_settings):
        """Test calculation of equilibration steps."""
        expected = int(
            valid_mm_md_settings.equilibration_sampling_time_per_conformer
            / valid_mm_md_settings.timestep
        )
        assert valid_mm_md_settings.equilibration_n_steps_per_conformer == expected

    def test_production_n_snapshots_per_conformer(self, valid_mm_md_settings):
        """Test calculation of production snapshots."""
        expected = int(
            valid_mm_md_settings.production_sampling_time_per_conformer
            / valid_mm_md_settings.snapshot_interval
        )
        assert valid_mm_md_settings.production_n_snapshots_per_conformer == expected

    def test_production_n_steps_per_snapshot_per_conformer(self, valid_mm_md_settings):
        """Test calculation of production steps per snapshot."""
        expected = int(
            valid_mm_md_settings.snapshot_interval / valid_mm_md_settings.timestep
        )
        assert (
            valid_mm_md_settings.production_n_steps_per_snapshot_per_conformer
            == expected
        )

    def test_invalid_equilibration_time_not_divisible_by_timestep(self):
        """Test that invalid equilibration time raises error."""
        with pytest.raises(ValidationError, match="must be divisible by the timestep"):
            MMMDSamplingSettings(
                timestep=1.5 * omm_unit.femtoseconds,
                equilibration_sampling_time_per_conformer=1.0 * omm_unit.picoseconds,
            )

    def test_invalid_production_time_not_divisible_by_timestep(self):
        """Test that invalid production time raises error."""
        with pytest.raises(ValidationError, match="must be divisible by the timestep"):
            MMMDSamplingSettings(
                timestep=1.5 * omm_unit.femtoseconds,
                production_sampling_time_per_conformer=1.0 * omm_unit.picoseconds,
            )

    def test_output_types(self, valid_mm_md_settings):
        """Test that output types are defined."""
        from presto.outputs import OutputType

        assert OutputType.PDB_TRAJECTORY in valid_mm_md_settings.output_types

    def test_ase_does_not_require_special_fields(self):
        """Test ASE settings can be configured only through ml_system_kwargs."""
        settings = MLMDSamplingSettings(mlp_settings=MLPSettings(ml_potential="ase"))
        assert settings.mlp_settings.ml_potential == "ase"

    def test_runtime_object_yaml_placeholder_round_trip(self, tmp_path):
        """Test runtime objects are written as placeholders and must be overridden on load."""
        yaml_path = tmp_path / "ase_settings.yaml"
        settings = MLMDSamplingSettings(
            mlp_settings=MLPSettings(
                ml_potential="ase",
                ml_system_kwargs={"calculator": object()},
            )
        )
        settings.to_yaml(yaml_path)

        assert _RUNTIME_OBJECT_PLACEHOLDER in yaml_path.read_text()

        with pytest.raises(ValidationError, match="runtime-only placeholder values"):
            MLMDSamplingSettings.from_yaml(yaml_path)

        loaded = MLMDSamplingSettings.from_yaml(
            yaml_path,
            overwrite={"mlp_settings": {"ml_system_kwargs": {"calculator": object()}}},
        )
        assert loaded.mlp_settings.ml_potential == "ase"

    def test_runtime_placeholder_supports_nested_ml_system_kwargs(self, tmp_path):
        """Test nested ml_system_kwargs values are preserved unless runtime-only."""
        yaml_path = tmp_path / "runtime_placeholder_nested.yaml"
        settings = MLMDSamplingSettings(
            mlp_settings=MLPSettings(
                ml_potential="ase",
                ml_system_kwargs={"info": {"charge": 1, "calculator_obj": object()}},
            )
        )
        settings.to_yaml(yaml_path)

        text = yaml_path.read_text()
        assert _RUNTIME_OBJECT_PLACEHOLDER in text

        with pytest.raises(ValidationError, match=r"\[info\]\[calculator_obj\]"):
            MLMDSamplingSettings.from_yaml(yaml_path)

        loaded = MLMDSamplingSettings.from_yaml(
            yaml_path,
            overwrite={
                "mlp_settings": {
                    "ml_system_kwargs": {
                        "info": {"charge": 1, "calculator_obj": object()}
                    },
                }
            },
        )
        assert loaded.mlp_settings.ml_system_kwargs["info"]["charge"] == 1

    def test_yaml_round_trip_keeps_serializable_nested_ml_system_kwargs(self, tmp_path):
        """Test serializable nested ml_system_kwargs values survive YAML round-trip."""
        yaml_path = tmp_path / "runtime_placeholder_serializable.yaml"
        settings = MLMDSamplingSettings(
            mlp_settings=MLPSettings(
                ml_potential="ase",
                ml_system_kwargs={"info": {"charge": 1, "foo": "bar"}},
            )
        )
        settings.to_yaml(yaml_path)

        assert _RUNTIME_OBJECT_PLACEHOLDER not in yaml_path.read_text()
        loaded = MLMDSamplingSettings.from_yaml(yaml_path)
        assert loaded.mlp_settings.ml_system_kwargs["info"] == {
            "charge": 1,
            "foo": "bar",
        }


class TestMMMDSamplingSettings:
    """Tests for MM MD sampling settings."""

    def test_sampling_protocol_is_mm_md(self):
        """Test that sampling protocol is set correctly."""
        settings = MMMDSamplingSettings()
        assert settings.sampling_protocol == "mm_md"

    def test_to_yaml_and_from_yaml(self, tmp_path):
        """Test YAML serialization round-trip."""
        settings = MMMDSamplingSettings(
            n_conformers=5, temperature=600 * omm_unit.kelvin
        )
        yaml_path = tmp_path / "settings.yaml"
        settings.to_yaml(yaml_path)

        loaded = MMMDSamplingSettings.from_yaml(yaml_path)
        assert loaded.n_conformers == 5
        assert loaded.temperature.value_in_unit(omm_unit.kelvin) == 600.0


class TestMLMDSamplingSettings:
    """Tests for ML MD sampling settings."""

    def test_sampling_protocol_is_ml_md(self):
        """Test that sampling protocol is set correctly."""
        settings = MLMDSamplingSettings()
        assert settings.sampling_protocol == "ml_md"


class TestMMMDMetadynamicsSamplingSettings:
    """Tests for MM MD metadynamics sampling settings."""

    def test_sampling_protocol_is_mm_md_metadynamics(self):
        """Test that sampling protocol is set correctly."""
        settings = MMMDMetadynamicsSamplingSettings()
        assert settings.sampling_protocol == "mm_md_metadynamics"

    def test_default_metadynamics_parameters(self):
        """Test that default metadynamics parameters are set."""
        metad_settings = MMMDMetadynamicsSamplingSettings().metadynamics_settings
        assert metad_settings.bias_factor == 20.0
        assert metad_settings.bias_width == np.pi / 10
        assert (
            metad_settings.bias_height.value_in_unit(omm_unit.kilojoules_per_mole)
            == 1.0
        )

    def test_n_steps_per_bias(self):
        """Test calculation of steps per bias."""
        settings = MetadynamicsSettings(bias_frequency=0.5 * omm_unit.picoseconds)
        assert settings.n_steps_per_bias(1.0 * omm_unit.femtoseconds) == 500

    def test_n_steps_per_bias_save(self):
        """Test calculation of steps per bias save."""
        settings = MetadynamicsSettings(bias_save_frequency=1.0 * omm_unit.picoseconds)
        assert settings.n_steps_per_bias_save(1.0 * omm_unit.femtoseconds) == 1000

    def test_invalid_bias_frequency_not_divisible_by_timestep(self):
        """Test that invalid bias frequency raises error."""
        with pytest.raises(ValidationError, match="must be divisible by the timestep"):
            MMMDMetadynamicsSamplingSettings(
                timestep=1.5 * omm_unit.femtoseconds,
                metadynamics_settings=MetadynamicsSettings(
                    bias_frequency=1.0 * omm_unit.picoseconds
                ),
            )

    def test_invalid_bias_save_frequency_not_divisible_by_timestep(self):
        """Test that invalid bias save frequency raises error."""
        with pytest.raises(ValidationError, match="must be divisible by the timestep"):
            MMMDMetadynamicsSamplingSettings(
                timestep=1.5 * omm_unit.femtoseconds,
                metadynamics_settings=MetadynamicsSettings(
                    bias_save_frequency=1.0 * omm_unit.picoseconds
                ),
            )

    def test_production_time_not_divisible_by_bias_frequency(self):
        """Test that production time must be divisible by bias frequency."""
        with pytest.raises(ValidationError, match="must be divisible by"):
            MMMDMetadynamicsSamplingSettings(
                production_sampling_time_per_conformer=10.3 * omm_unit.picoseconds,
                metadynamics_settings=MetadynamicsSettings(
                    bias_frequency=0.5 * omm_unit.picoseconds
                ),
            )

    def test_metadynamics_settings_are_read_only(self):
        """Test that nested fields cannot be set, as that would skip validation."""
        settings = MMMDMetadynamicsSamplingSettings(
            timestep=1.0 * omm_unit.femtoseconds
        )
        with pytest.raises(InvalidSettingsError, match="model_copy"):
            settings.metadynamics_settings.bias_frequency = (
                0.1005 * omm_unit.picoseconds
            )

    def test_replacing_metadynamics_settings_is_validated(self):
        """Test that replacing the whole object revalidates the bias frequencies."""
        settings = MMMDMetadynamicsSamplingSettings(
            timestep=1.0 * omm_unit.femtoseconds
        )
        with pytest.raises(ValidationError, match="must be divisible by the timestep"):
            settings.metadynamics_settings = settings.metadynamics_settings.model_copy(
                update={"bias_frequency": 0.1005 * omm_unit.picoseconds}
            )

    def test_replacing_metadynamics_settings_via_model_copy(self):
        """Test the documented way of changing a metadynamics setting."""
        settings = MMMDMetadynamicsSamplingSettings()
        settings.metadynamics_settings = settings.metadynamics_settings.model_copy(
            update={"bias_factor": 15.0}
        )
        assert settings.metadynamics_settings.bias_factor == 15.0

    def test_output_types_includes_metadynamics_bias(self):
        """Test that output types include metadynamics bias."""
        from presto.outputs import OutputType

        settings = MMMDMetadynamicsSamplingSettings()
        assert OutputType.METADYNAMICS_BIAS in settings.output_types
        assert OutputType.PDB_TRAJECTORY in settings.output_types


class TestMMMDMetadynamicsTorsionMinimisationSamplingSettings:
    """Tests for MM MD metadynamics with torsion minimisation sampling settings."""

    def test_sampling_protocol(self):
        """Test that sampling protocol is set correctly."""
        settings = MMMDMetadynamicsTorsionMinimisationSamplingSettings()
        assert settings.sampling_protocol == "mm_md_metadynamics_torsion_minimisation"

    def test_default_minimisation_steps(self):
        """Test default minimisation steps."""
        settings = MMMDMetadynamicsTorsionMinimisationSamplingSettings()
        assert settings.torsion_minimisation_settings.ml_minimisation_steps == 10
        assert settings.torsion_minimisation_settings.mm_minimisation_steps == 10

    def test_default_torsion_restraint_force_constant(self):
        """Test default torsion restraint force constant."""
        settings = MMMDMetadynamicsTorsionMinimisationSamplingSettings()
        assert (
            settings.torsion_minimisation_settings.torsion_restraint_force_constant.value_in_unit(
                omm_unit.kilojoules_per_mole / omm_unit.radian**2
            )
            == 0.0
        )

    def test_default_mmmd_loss_weights(self):
        """Test default loss weights for MMMD samples."""
        settings = MMMDMetadynamicsTorsionMinimisationSamplingSettings()
        assert settings.loss_energy_weight == 1000.0
        assert settings.loss_force_weight == 0.1

    def test_default_torsion_min_loss_weights(self):
        """Test default loss weights for torsion-minimised samples."""
        settings = MMMDMetadynamicsTorsionMinimisationSamplingSettings()
        assert (
            settings.torsion_minimisation_settings.loss_energy_weight_mm_torsion_min
            == 1000.0
        )
        assert (
            settings.torsion_minimisation_settings.loss_force_weight_mm_torsion_min
            == 0.1
        )
        assert (
            settings.torsion_minimisation_settings.loss_energy_weight_ml_torsion_min
            == 1000.0
        )
        assert (
            settings.torsion_minimisation_settings.loss_force_weight_ml_torsion_min
            == 0.1
        )

    def test_yaml_round_trip(self, tmp_path):
        """Test YAML serialization round-trip."""
        settings = MMMDMetadynamicsTorsionMinimisationSamplingSettings(
            loss_energy_weight=800.0,
            metadynamics_settings=MetadynamicsSettings(bias_factor=15.0),
            torsion_minimisation_settings=TorsionMinimisationSettings(
                ml_minimisation_steps=25,
                mm_minimisation_steps=30,
                torsion_restraint_force_constant=750.0
                * omm_unit.kilojoules_per_mole
                / omm_unit.radian**2,
                loss_force_weight_mm_torsion_min=0.05,
            ),
        )
        yaml_path = tmp_path / "settings.yaml"
        settings.to_yaml(yaml_path)

        loaded = MMMDMetadynamicsTorsionMinimisationSamplingSettings.from_yaml(
            yaml_path
        )
        assert loaded == settings

    def test_invalid_bias_frequency_not_divisible_by_timestep(self):
        """Test that the bias frequencies are validated against the timestep."""
        with pytest.raises(ValidationError, match="must be divisible by the timestep"):
            MMMDMetadynamicsTorsionMinimisationSamplingSettings(
                timestep=1.5 * omm_unit.femtoseconds,
                metadynamics_settings=MetadynamicsSettings(
                    bias_frequency=1.0 * omm_unit.picoseconds
                ),
            )

    def test_output_types_includes_metadynamics_bias(self):
        """Test that output types include metadynamics bias."""
        from presto.outputs import OutputType

        settings = MMMDMetadynamicsTorsionMinimisationSamplingSettings()
        assert OutputType.METADYNAMICS_BIAS in settings.output_types
        assert OutputType.PDB_TRAJECTORY in settings.output_types


class TestMMMDTorsionRestrainedTorsionMinimisationSamplingSettings:
    """Tests for torsion-restrained MM MD with torsion minimisation sampling settings."""

    def test_sampling_protocol(self):
        """Test that sampling protocol is set correctly."""
        settings = MMMDTorsionRestrainedTorsionMinimisationSamplingSettings()
        assert (
            settings.sampling_protocol
            == "mm_md_torsion_restrained_torsion_minimisation"
        )

    def test_default_md_torsion_restraint_force_constant(self):
        """Test the default force constant for the restraints applied during MD."""
        settings = MMMDTorsionRestrainedTorsionMinimisationSamplingSettings()
        assert (
            settings.md_torsion_restraint_force_constant.value_in_unit(
                omm_unit.kilojoules_per_mole / omm_unit.radian**2
            )
            == 100.0
        )

    def test_md_and_minimisation_force_constants_are_independent(self):
        """Test that the MD and minimisation restraint force constants are separate."""
        settings = MMMDTorsionRestrainedTorsionMinimisationSamplingSettings(
            md_torsion_restraint_force_constant=500.0
            * omm_unit.kilojoules_per_mole
            / omm_unit.radian**2,
        )
        assert (
            settings.md_torsion_restraint_force_constant.value_in_unit(
                omm_unit.kilojoules_per_mole / omm_unit.radian**2
            )
            == 500.0
        )
        # The minimisation restraint keeps its own default of 0.0
        assert (
            settings.torsion_minimisation_settings.torsion_restraint_force_constant.value_in_unit(
                omm_unit.kilojoules_per_mole / omm_unit.radian**2
            )
            == 0.0
        )

    def test_torsion_minimisation_defaults(self):
        """Test the defaults of the nested minimisation stage settings."""
        settings = MMMDTorsionRestrainedTorsionMinimisationSamplingSettings()
        assert settings.torsion_minimisation_settings.ml_minimisation_steps == 10
        assert settings.torsion_minimisation_settings.mm_minimisation_steps == 10
        assert (
            settings.torsion_minimisation_settings.loss_energy_weight_mm_torsion_min
            == 1000.0
        )
        assert (
            settings.torsion_minimisation_settings.loss_force_weight_mm_torsion_min
            == 0.1
        )
        assert (
            settings.torsion_minimisation_settings.loss_energy_weight_ml_torsion_min
            == 1000.0
        )
        assert (
            settings.torsion_minimisation_settings.loss_force_weight_ml_torsion_min
            == 0.1
        )

    def test_torsion_selection_defaults(self):
        """Test the default torsion selection SMARTS."""
        settings = MMMDTorsionRestrainedTorsionMinimisationSamplingSettings()
        assert settings.torsion_selection_settings.torsions_to_include_smarts == (
            DEFAULT_TORSIONS_TO_INCLUDE_SMARTS
        )
        assert settings.torsion_selection_settings.torsions_to_exclude_smarts == (
            DEFAULT_TORSIONS_TO_EXCLUDE_SMARTS
        )

    def test_md_and_minimisation_torsion_selections_are_independent(self):
        """Test that MD and minimisation can restrain different torsions."""
        settings = MMMDTorsionRestrainedTorsionMinimisationSamplingSettings(
            torsion_selection_settings=TorsionSelectionSettings(
                torsions_to_include_smarts=["[*:1]-[#6:2]-[#8:3]-[*:4]"]
            ),
        )
        assert settings.torsion_selection_settings.torsions_to_include_smarts == [
            "[*:1]-[#6:2]-[#8:3]-[*:4]"
        ]
        assert (
            settings.torsion_minimisation_settings.torsion_selection_settings.torsions_to_include_smarts
            == DEFAULT_TORSIONS_TO_INCLUDE_SMARTS
        )

    def test_has_no_metadynamics_settings(self):
        """Test that metadynamics settings are rejected, as there is no bias."""
        assert "bias_height" not in (
            MMMDTorsionRestrainedTorsionMinimisationSamplingSettings.model_fields
        )
        with pytest.raises(ValidationError):
            MMMDTorsionRestrainedTorsionMinimisationSamplingSettings(
                bias_height=1.0 * omm_unit.kilojoules_per_mole,
            )

    def test_output_types_exclude_metadynamics_bias(self):
        """Test that no metadynamics bias output is expected."""
        from presto.outputs import OutputType

        settings = MMMDTorsionRestrainedTorsionMinimisationSamplingSettings()
        assert settings.output_types == {
            OutputType.PDB_TRAJECTORY,
            OutputType.ML_MINIMISED_PDB,
            OutputType.MM_MINIMISED_PDB,
        }

    @staticmethod
    def _capture_logs(build_settings) -> list[str]:
        """Return the log messages emitted while building a settings object."""
        messages: list[str] = []
        sink_id = loguru_logger.add(messages.append)
        try:
            build_settings()
        finally:
            loguru_logger.remove(sink_id)
        return messages

    def test_warns_when_no_starting_conformers(self):
        """Test that omitting starting_conformers warns, as it is the intended input."""
        messages = self._capture_logs(
            MMMDTorsionRestrainedTorsionMinimisationSamplingSettings
        )
        assert any("starting_conformers" in message for message in messages)

    def test_no_warning_with_starting_conformers(
        self, tmp_path, ethanol_with_conformers, write_multiconformer_sdf
    ):
        """Test that supplying starting_conformers does not warn."""
        sdf_path = tmp_path / "conformers.sdf"
        write_multiconformer_sdf(ethanol_with_conformers, sdf_path)

        messages = self._capture_logs(
            lambda: MMMDTorsionRestrainedTorsionMinimisationSamplingSettings(
                starting_conformers=sdf_path
            )
        )
        assert not any("starting_conformers" in message for message in messages)

    def test_yaml_round_trip(self, tmp_path):
        """Test YAML serialization round-trip."""
        settings = MMMDTorsionRestrainedTorsionMinimisationSamplingSettings(
            md_torsion_restraint_force_constant=250.0
            * omm_unit.kilojoules_per_mole
            / omm_unit.radian**2,
            torsion_minimisation_settings=TorsionMinimisationSettings(
                ml_minimisation_steps=25
            ),
            loss_energy_weight=800.0,
        )
        yaml_path = tmp_path / "settings.yaml"
        settings.to_yaml(yaml_path)

        loaded = MMMDTorsionRestrainedTorsionMinimisationSamplingSettings.from_yaml(
            yaml_path
        )
        assert loaded == settings


_MM_SAMPLING_SETTINGS = [
    MMMDSamplingSettings,
    MMMDMetadynamicsSamplingSettings,
    MMMDMetadynamicsTorsionMinimisationSamplingSettings,
    MMMDTorsionRestrainedTorsionMinimisationSamplingSettings,
]


class TestImplicitSolventSetting:
    """Tests for the MM sampling implicit_solvent field."""

    @pytest.mark.parametrize("settings_cls", _MM_SAMPLING_SETTINGS)
    def test_defaults_to_vacuum(self, settings_cls):
        """Sampling is in vacuum unless implicit solvent is requested."""
        assert settings_cls().implicit_solvent is None

    @pytest.mark.parametrize("settings_cls", _MM_SAMPLING_SETTINGS)
    @pytest.mark.parametrize("model", ["obc2", "gbn2"])
    def test_accepts_supported_models_and_round_trips(
        self, settings_cls, model, tmp_path
    ):
        """Supported models are accepted and kept through a YAML round trip."""
        settings = settings_cls(implicit_solvent=model)
        yaml_path = tmp_path / "settings.yaml"
        settings.to_yaml(yaml_path)
        assert settings_cls.from_yaml(yaml_path).implicit_solvent == model

    def test_rejects_unknown_model(self):
        """Only the supported models can be selected."""
        with pytest.raises(ValidationError):
            MMMDSamplingSettings(implicit_solvent="gbn")

    def test_not_available_for_ml_sampling(self):
        """Implicit solvent only applies to MM sampling."""
        with pytest.raises(ValidationError):
            MLMDSamplingSettings(implicit_solvent="obc2")


class TestMSMSettings:
    """Tests for MSMSettings class."""

    def test_default_settings(self):
        """Test default MSM settings."""
        settings = MSMSettings()
        assert settings.vib_scaling == 1.0
        assert settings.mlp_settings.ml_potential == "aimnet2"

    def test_custom_vib_scaling(self):
        """Test custom vibrational scaling."""
        settings = MSMSettings(vib_scaling=1.0)
        assert settings.vib_scaling == 1.0

    def test_custom_ml_potential(self):
        """Test custom ML potential."""
        settings = MSMSettings(
            mlp_settings=MLPSettings(ml_potential="mace-off23-medium")
        )
        assert settings.mlp_settings.ml_potential == "mace-off23-medium"


class TestTrainingSettings:
    """Tests for training settings."""

    def test_default_values(self):
        """Test default values."""
        settings = TrainingSettings()
        assert settings.optimiser == "adam"
        assert settings.n_epochs == 1000
        assert settings.learning_rate == 0.01
        assert settings.learning_rate_decay == 1.0
        # loss_energy_weight and loss_force_weight are now in sampling settings

    def test_linear_angle_equilibrium_regularisation(self, tmp_path):
        """The weight defaults to 1000, must not be negative and survives YAML."""
        assert TrainingSettings().linear_angle_equilibrium_regularisation == 1000.0
        with pytest.raises(ValidationError):
            TrainingSettings(linear_angle_equilibrium_regularisation=-1.0)

        yaml_path = tmp_path / "training.yaml"
        TrainingSettings(linear_angle_equilibrium_regularisation=10.0).to_yaml(
            yaml_path
        )
        loaded = TrainingSettings.from_yaml(yaml_path)
        assert loaded.linear_angle_equilibrium_regularisation == 10.0

    def test_optimiser_validation(self):
        """Test that only valid optimisers are accepted."""
        TrainingSettings(optimiser="adam")
        TrainingSettings(optimiser="lm")

        with pytest.raises(ValidationError):
            TrainingSettings(optimiser="invalid")

    def test_output_types(self):
        """Test that output types are defined."""
        from presto.outputs import OutputType

        settings = TrainingSettings()
        assert OutputType.TENSORBOARD in settings.output_types
        assert OutputType.TRAINING_METRICS in settings.output_types

    @given(
        n_epochs=st.integers(min_value=1, max_value=10000),
        learning_rate=st.floats(
            min_value=1e-6, max_value=1.0, allow_nan=False, allow_infinity=False
        ),
    )
    @hypothesis_settings(max_examples=10)
    def test_training_parameters_property(self, n_epochs, learning_rate):
        """Test that training parameters can be set."""
        settings = TrainingSettings(n_epochs=n_epochs, learning_rate=learning_rate)
        assert settings.n_epochs == n_epochs
        assert settings.learning_rate == learning_rate


class TestOutlierFilterSettings:
    """Tests for outlier filter settings."""

    def test_default_values(self):
        """Test default values."""
        settings = OutlierFilterSettings()
        assert settings.energy_outlier_threshold == 2.0
        assert settings.force_outlier_threshold == 500.0
        assert settings.min_conformations == 1

    def test_custom_thresholds(self):
        """Test custom threshold values."""
        settings = OutlierFilterSettings(
            energy_outlier_threshold=5.0,
            force_outlier_threshold=25.0,
            min_conformations=5,
        )
        assert settings.energy_outlier_threshold == 5.0
        assert settings.force_outlier_threshold == 25.0
        assert settings.min_conformations == 5

    def test_disable_energy_filtering(self):
        """Test that energy filtering can be disabled."""
        settings = OutlierFilterSettings(energy_outlier_threshold=None)
        assert settings.energy_outlier_threshold is None
        assert settings.force_outlier_threshold == 500.0

    def test_disable_forces_filtering(self):
        """Test that forces filtering can be disabled."""
        settings = OutlierFilterSettings(force_outlier_threshold=None)
        assert settings.energy_outlier_threshold == 2.0
        assert settings.force_outlier_threshold is None

    def test_disable_all_filtering(self):
        """Test that all filtering can be disabled."""
        settings = OutlierFilterSettings(
            energy_outlier_threshold=None,
            force_outlier_threshold=None,
        )
        assert settings.energy_outlier_threshold is None
        assert settings.force_outlier_threshold is None

    def test_min_conformations_must_be_at_least_one(self):
        """Test that min_conformations cannot be less than 1."""
        with pytest.raises(ValidationError, match="greater than or equal to 1"):
            OutlierFilterSettings(min_conformations=0)

    def test_yaml_round_trip(self, tmp_path):
        """Test YAML serialization round-trip."""
        settings = OutlierFilterSettings(
            energy_outlier_threshold=7.5,
            force_outlier_threshold=40.0,
            min_conformations=3,
        )
        yaml_path = tmp_path / "outlier_settings.yaml"
        settings.to_yaml(yaml_path)

        loaded = OutlierFilterSettings.from_yaml(yaml_path)
        assert loaded.energy_outlier_threshold == 7.5
        assert loaded.force_outlier_threshold == 40.0
        assert loaded.min_conformations == 3


class TestTypeGenerationSettings:
    """Tests for type generation settings."""

    def test_default_values(self):
        """Test default values."""
        settings = TypeGenerationSettings()
        assert settings.max_extend_distance == -1
        assert settings.exclude == []

    def test_custom_max_extend_distance(self):
        """Test custom max_extend_distance."""
        settings = TypeGenerationSettings(max_extend_distance=3)
        assert settings.max_extend_distance == 3

    def test_custom_exclude_list(self):
        """Test custom exclude list."""
        exclude_list = ["[*:1]-[*:2]", "[*:1]~[*:2]"]
        settings = TypeGenerationSettings(exclude=exclude_list)
        assert settings.exclude == exclude_list

    def test_max_extend_distance_unlimited(self):
        """Test that -1 means unlimited extension."""
        settings = TypeGenerationSettings(max_extend_distance=-1)
        assert settings.max_extend_distance == -1

    def test_max_extend_distance_zero(self):
        """Test that 0 means no extension."""
        settings = TypeGenerationSettings(max_extend_distance=0)
        assert settings.max_extend_distance == 0

    def test_yaml_round_trip(self, tmp_path):
        """Test YAML serialization round-trip."""
        settings = TypeGenerationSettings(
            max_extend_distance=2, exclude=["[*:1]-[*:2]#[*:3]-[*:4]"]
        )
        yaml_path = tmp_path / "type_gen_settings.yaml"
        settings.to_yaml(yaml_path)

        loaded = TypeGenerationSettings.from_yaml(yaml_path)
        assert loaded.max_extend_distance == 2
        assert loaded.exclude == ["[*:1]-[*:2]#[*:3]-[*:4]"]


class TestParamSettings:
    """Tests for parameterisation settings."""

    def test_valid_smiles_input(self):
        """Test that valid SMILES input is accepted and converted to list."""
        settings = ParamSettings(
            molecule_input=MoleculeInputSettings(input_type="smiles", molecules="CCO")
        )
        assert settings.molecule_input.molecules == ["CCO"]
        # Inputs are read as SMILES by default
        assert MoleculeInputSettings(molecules="CCO").input_type == "smiles"
        assert len(settings.openff_molecules) == 1
        assert settings.openff_molecules[0].n_atoms == 9

    def test_invalid_smiles_raises_error(self):
        """Test that invalid SMILES raise error."""
        with pytest.raises(ValidationError, match="Invalid SMILES"):
            ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules="invalid_smiles_123"
                )
            )

    def test_placeholder_input_raises_error(self):
        """Test that placeholder input raises error for smiles mode."""
        with pytest.raises(ValidationError, match="Invalid SMILES"):
            ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules=_DEFAULT_INPUT_PLACEHOLDER
                )
            )

    def test_phosphorus_warning_is_actionable_and_non_fatal(self):
        """Phosphorus warns about both minimisation-enabled code paths."""
        with pytest.warns(UserWarning) as caught:
            settings = ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules="COP(=O)(O)O"
                )
            )

        assert settings.openff_molecules
        message = str(caught[0].message)
        assert "molecule 0" in message
        assert "mm_md_metadynamics" in message
        assert "param_settings.msm_settings" in message
        assert "null" in message and "None" in message

    def test_every_matching_smiles_is_aggregated_in_one_warning(self):
        """A warning for one SMARTS lists all matching input molecules."""
        with pytest.warns(UserWarning) as caught:
            ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules=["COP(=O)(O)O", "CP(=O)(O)O"]
                ),
            )

        assert len(caught) == 1
        message = str(caught[0].message)
        assert "molecule 0" in message and "COP(=O)(O)O" in message
        assert "molecule 1" in message and "CP(=O)(O)O" in message

    def test_different_warning_classes_are_distinct(self):
        """A molecule can independently trigger phosphorus and sulfonamide advice."""
        with pytest.warns(UserWarning) as caught:
            ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules="OP(=O)(O)CS(=O)(=O)N"
                )
            )

        assert len(caught) == 2
        assert any("[#15]" in str(item.message) for item in caught)
        assert any("[SX4]" in str(item.message) for item in caught)

    def test_sdf_warning_includes_record_name(self, tmp_path):
        """SDF inputs use their record name in a non-fatal warning."""
        sdf = tmp_path / "phosphorus.sdf"
        molecule = Chem.AddHs(Chem.MolFromSmiles("COP(=O)(O)O"))
        molecule.SetProp("_Name", "phosphorus-ligand")
        with Chem.SDWriter(str(sdf)) as writer:
            writer.write(molecule)

        with pytest.warns(UserWarning, match="phosphorus-ligand"):
            settings = ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="sdf", molecules=str(sdf)
                )
            )

        assert settings.openff_molecules[0].name == "phosphorus-ligand"

    def test_valid_single_molecule_sdf(self, tmp_path):
        """Test that valid SDF paths are accepted."""
        sdf = tmp_path / "ethanol.sdf"
        Molecule.from_smiles("CCO").to_file(str(sdf), "SDF")

        settings = ParamSettings(
            molecule_input=MoleculeInputSettings(input_type="sdf", molecules=str(sdf))
        )

        assert settings.molecule_input.molecules == [str(sdf)]
        assert len(settings.openff_molecules) == 1
        assert settings.openff_molecules[0].n_atoms == 9

    def test_missing_sdf_raises_error(self, tmp_path):
        """Test that missing SDF file raises error."""
        missing_path = tmp_path / "missing.sdf"
        with pytest.raises(ValidationError, match="SDF file does not exist"):
            ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="sdf", molecules=str(missing_path)
                )
            )

    def test_multi_molecule_sdf_accepts_unique_molecules(self, tmp_path):
        """Test that SDF with multiple distinct molecules is accepted."""
        sdf = tmp_path / "multi.sdf"
        with Chem.SDWriter(str(sdf)) as writer:
            writer.write(Chem.MolFromSmiles("CC"))
            writer.write(Chem.MolFromSmiles("CCC"))

        settings = ParamSettings(
            molecule_input=MoleculeInputSettings(input_type="sdf", molecules=str(sdf))
        )

        assert len(settings.openff_molecules) == 2
        assert (
            settings.openff_molecules[0].n_atoms != settings.openff_molecules[1].n_atoms
        )

    def test_append_to_molecules_changes_openff_molecules(self, tmp_path):
        """Test that appending to molecules updates openff_molecules."""
        settings = ParamSettings(
            molecule_input=MoleculeInputSettings(
                input_type="smiles", molecules=["CC", "CCC"]
            )
        )
        assert len(settings.openff_molecules) == 2

        # Append another molecule
        settings.molecule_input.molecules.append("CCCO")

        assert len(settings.openff_molecules) == 3  # Now should have 4 molecules

    def test_duplicate_molecules_in_sdf_raises_error(self, tmp_path):
        """Test that duplicate molecules in a single SDF file are rejected."""
        sdf = tmp_path / "duplicate.sdf"
        with Chem.SDWriter(str(sdf)) as writer:
            writer.write(Chem.MolFromSmiles("CC"))
            writer.write(Chem.MolFromSmiles("CC"))

        with pytest.raises(ValidationError, match="duplicate molecule entries"):
            ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="sdf", molecules=str(sdf)
                )
            )

    def test_unsupported_input_type_raises_error(self):
        """Test that unsupported input_type is rejected."""
        with pytest.raises(ValidationError):
            ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="unsupported", molecules="CCO"
                )
            )

    def test_empty_input_list_raises_error(self):
        """Test that empty input list raises error."""
        with pytest.raises(ValidationError, match="input list cannot be empty"):
            ParamSettings(
                molecule_input=MoleculeInputSettings(input_type="smiles", molecules=[])
            )

    def test_duplicate_inputs_raise_error(self):
        """Test that duplicate inputs are rejected."""
        with pytest.raises(ValidationError, match="Duplicate inputs found"):
            ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules=["CC", "CC"]
                )
            )

    def test_default_initial_force_field(self):
        """Test default initial force field."""
        settings = ParamSettings(
            molecule_input=MoleculeInputSettings(input_type="smiles", molecules="CCO")
        )
        assert settings.initial_force_field == "openff_unconstrained-2.3.0.offxml"

    def test_default_type_generation_settings(self):
        """Test that default type generation settings are set."""
        settings = ParamSettings(
            molecule_input=MoleculeInputSettings(input_type="smiles", molecules="CCO")
        )
        assert "ProperTorsions" in settings.type_generation_settings
        assert len(settings.type_generation_settings["ProperTorsions"].exclude) == 3
        assert (
            "[*:1]-[*:2]#[*:3]-[*:4]"
            in settings.type_generation_settings["ProperTorsions"].exclude
        )

    def test_linearise_harmonics(self):
        """Test linear harmonics setting."""
        settings = ParamSettings(
            molecule_input=MoleculeInputSettings(input_type="smiles", molecules="CCO")
        )
        assert settings.linearise_harmonics is True

    def test_expand_torsions_default(self):
        """Test that expand torsions is True by default."""
        settings = ParamSettings(
            molecule_input=MoleculeInputSettings(input_type="smiles", molecules="CCO")
        )
        assert settings.expand_torsions is True
        assert settings.expand_torsions_max_periodicity == 4

    @pytest.mark.parametrize(
        ("max_periodicity", "valid"),
        [(0, False), (1, True), (6, True), (7, False)],
    )
    def test_expand_torsions_max_periodicity_bounds(self, max_periodicity, valid):
        """Test that maximum torsion periodicities from 1 to 6 are accepted."""
        kwargs = {
            "molecule_input": {"input_type": "smiles", "molecules": "CCO"},
            "expand_torsions_max_periodicity": max_periodicity,
        }
        if valid:
            settings = ParamSettings(**kwargs)
            assert settings.expand_torsions_max_periodicity == max_periodicity
        else:
            with pytest.raises(ValidationError):
                ParamSettings(**kwargs)

    @given(smiles=st.sampled_from(["CCO", "CC", "C", "CCCC", "c1ccccc1"]))
    @hypothesis_settings(max_examples=5)
    def test_valid_simple_smiles(self, smiles):
        """Test that simple valid SMILES are accepted and converted to list."""
        settings = ParamSettings(
            molecule_input=MoleculeInputSettings(input_type="smiles", molecules=smiles)
        )
        assert settings.molecule_input.molecules == [smiles]


class TestWorkflowSettings:
    """Tests for workflow settings."""

    @pytest.fixture
    def valid_workflow_settings(self):
        """Test that default values are set correctly."""
        return WorkflowSettings(
            param_settings=ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules="CCO"
                )
            ),
            device_type="cpu",
        )

    def test_default_values(self, valid_workflow_settings):
        """Test default values."""
        assert valid_workflow_settings.version == __version__
        assert valid_workflow_settings.output_dir == Path(".")
        assert valid_workflow_settings.n_iterations == 2
        assert valid_workflow_settings.memory is False

    def test_version_validation_compatible(self):
        """Test that compatible versions pass validation."""
        # Should accept same major.minor version
        settings = WorkflowSettings(
            version=__version__,
            param_settings=ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules="CCO"
                )
            ),
        )
        assert settings.version == __version__

    def test_device_type_cpu(self):
        """Test that CPU device type is accepted."""
        settings = WorkflowSettings(
            param_settings=ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules="CCO"
                )
            ),
            device_type="cpu",
        )
        assert settings.device_type == "cpu"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_device_type_cuda(self):
        """Test that CUDA device type is accepted when available."""
        settings = WorkflowSettings(
            param_settings=ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules="CCO"
                )
            ),
            device_type="cuda",
        )
        assert settings.device_type == "cuda"

    def test_device_type_cuda_unavailable(self, monkeypatch):
        """Test that CUDA device type raises error when unavailable."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

        with pytest.raises(ValueError, match="CUDA is not available"):
            WorkflowSettings(
                param_settings=ParamSettings(
                    molecule_input=MoleculeInputSettings(
                        input_type="smiles", molecules="CCO"
                    )
                ),
                device_type="cuda",
            )

    def test_angle_restraint_requires_linearised_harmonics(self):
        """A positive angle restraint weight without linearised harmonics is rejected."""
        param_settings = ParamSettings(
            molecule_input=MoleculeInputSettings(input_type="smiles", molecules="CCO"),
            linearise_harmonics=False,
        )
        # Only train torsions, which are valid with and without linearised harmonics
        parameter_configs = {
            "ProperTorsions": TrainingSettings().parameter_configs["ProperTorsions"]
        }

        with pytest.raises(
            ValidationError, match="linear_angle_equilibrium_regularisation"
        ):
            WorkflowSettings(
                param_settings=param_settings,
                training_settings=TrainingSettings(parameter_configs=parameter_configs),
            )

        settings = WorkflowSettings(
            param_settings=param_settings,
            training_settings=TrainingSettings(
                parameter_configs=parameter_configs,
                linear_angle_equilibrium_regularisation=0.0,
            ),
        )
        assert settings.training_settings.linear_angle_equilibrium_regularisation == 0.0

    def test_device_property(self, valid_workflow_settings):
        """Test that device property returns torch.device."""
        device = valid_workflow_settings.device
        assert isinstance(device, torch.device)
        assert device.type == "cpu"

    def test_get_path_manager(self, valid_workflow_settings):
        """Test that path manager is created correctly."""
        path_manager = valid_workflow_settings.get_path_manager()
        assert path_manager.output_dir == valid_workflow_settings.output_dir
        assert path_manager.n_iterations == valid_workflow_settings.n_iterations

    def test_yaml_round_trip(self, tmp_path, valid_workflow_settings):
        """Test YAML serialization round-trip."""
        yaml_path = tmp_path / "workflow_settings.yaml"
        valid_workflow_settings.to_yaml(yaml_path)

        loaded = WorkflowSettings.from_yaml(yaml_path)
        assert loaded.n_iterations == valid_workflow_settings.n_iterations
        assert loaded.memory == valid_workflow_settings.memory
        assert (
            loaded.param_settings.molecule_input.molecules
            == valid_workflow_settings.param_settings.molecule_input.molecules
        )

    def test_workflow_yaml_with_runtime_object_requires_override(self, tmp_path):
        """Test workflow YAML with runtime placeholders requires overwrite before load."""
        settings = WorkflowSettings(
            param_settings=ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules="CCO"
                )
            ),
            device_type="cpu",
            training_sampling_settings=MLMDSamplingSettings(
                mlp_settings=MLPSettings(
                    ml_potential="ase",
                    ml_system_kwargs={"calculator": object()},
                ),
            ),
        )
        yaml_path = tmp_path / "workflow_settings_ase.yaml"
        settings.to_yaml(yaml_path)

        with pytest.raises(ValidationError, match="runtime-only placeholder values"):
            WorkflowSettings.from_yaml(yaml_path)

        loaded = WorkflowSettings.from_yaml(
            yaml_path,
            overwrite={
                "training_sampling_settings": {
                    0: {"mlp_settings": {"ml_system_kwargs": {"calculator": object()}}}
                }
            },
        )
        assert loaded.training_sampling_settings[0].mlp_settings.ml_potential == "ase"

    def test_discriminated_union_for_sampling_settings(self):
        """Test that discriminated union works for sampling settings."""
        # MM MD
        settings_mm = WorkflowSettings(
            param_settings=ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules="CCO"
                )
            ),
            training_sampling_settings=MMMDSamplingSettings(),
        )
        assert settings_mm.training_sampling_settings[0].sampling_protocol == "mm_md"

        # ML MD
        settings_ml = WorkflowSettings(
            param_settings=ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules="CCO"
                )
            ),
            training_sampling_settings=MLMDSamplingSettings(),
        )
        assert settings_ml.training_sampling_settings[0].sampling_protocol == "ml_md"

        # Metadynamics
        settings_metad = WorkflowSettings(
            param_settings=ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules="CCO"
                )
            ),
            training_sampling_settings=MMMDMetadynamicsSamplingSettings(),
        )
        assert (
            settings_metad.training_sampling_settings[0].sampling_protocol
            == "mm_md_metadynamics"
        )

        # Metadynamics with torsion minimisation
        settings_metad_torsion = WorkflowSettings(
            param_settings=ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules="CCO"
                )
            ),
            training_sampling_settings=MMMDMetadynamicsTorsionMinimisationSamplingSettings(),
        )
        assert (
            settings_metad_torsion.training_sampling_settings[0].sampling_protocol
            == "mm_md_metadynamics_torsion_minimisation"
        )

    def test_extra_fields_forbidden(self):
        """Test that extra fields are not allowed."""
        with pytest.raises(ValidationError):
            WorkflowSettings(
                param_settings=ParamSettings(
                    molecule_input=MoleculeInputSettings(
                        input_type="smiles", molecules="CCO"
                    )
                ),
                invalid_field="should_fail",
            )

    @given(
        n_iterations=st.integers(min_value=1, max_value=10),
        memory=st.booleans(),
    )
    @hypothesis_settings(max_examples=10)
    def test_workflow_configuration_property(self, n_iterations, memory):
        """Test that workflow configuration can be set."""
        settings = WorkflowSettings(
            param_settings=ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules="CCO"
                )
            ),
            n_iterations=n_iterations,
            memory=memory,
        )
        assert settings.n_iterations == n_iterations
        assert settings.memory == memory

    def test_workflow_requires_at_least_one_iteration(self):
        """A workflow must have a final training iteration."""
        with pytest.raises(ValidationError, match="n_iterations"):
            WorkflowSettings(
                param_settings=ParamSettings(
                    molecule_input=MoleculeInputSettings(
                        input_type="smiles", molecules="CCO"
                    )
                ),
                n_iterations=0,
            )

    def test_outlier_filter_settings_has_default(self, valid_workflow_settings):
        """Test that outlier_filter_settings has default values."""
        assert valid_workflow_settings.outlier_filter_settings is not None
        assert (
            valid_workflow_settings.outlier_filter_settings.energy_outlier_threshold
            == 2.0
        )
        assert (
            valid_workflow_settings.outlier_filter_settings.force_outlier_threshold
            == 500.0
        )

    def test_outlier_filter_settings_can_be_set(self):
        """Test that outlier_filter_settings can be configured."""
        settings = WorkflowSettings(
            param_settings=ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules="CCO"
                )
            ),
            device_type="cpu",
            outlier_filter_settings=OutlierFilterSettings(
                energy_outlier_threshold=5.0,  # kcal/mol/atom
                force_outlier_threshold=25.0,
            ),
        )
        assert settings.outlier_filter_settings is not None
        assert settings.outlier_filter_settings.energy_outlier_threshold == 5.0
        assert settings.outlier_filter_settings.force_outlier_threshold == 25.0

    def test_outlier_filter_settings_yaml_round_trip(self, tmp_path):
        """Test that outlier_filter_settings survives YAML round-trip."""
        settings = WorkflowSettings(
            param_settings=ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules="CCO"
                )
            ),
            device_type="cpu",
            outlier_filter_settings=OutlierFilterSettings(
                energy_outlier_threshold=7.5,  # kcal/mol/atom
                force_outlier_threshold=30.0,
                min_conformations=2,
            ),
        )
        yaml_path = tmp_path / "workflow_with_outlier.yaml"
        settings.to_yaml(yaml_path)

        loaded = WorkflowSettings.from_yaml(yaml_path)
        assert loaded.outlier_filter_settings is not None
        assert loaded.outlier_filter_settings.energy_outlier_threshold == 7.5
        assert loaded.outlier_filter_settings.force_outlier_threshold == 30.0
        assert loaded.outlier_filter_settings.min_conformations == 2


class TestMultipleDatasets:
    """Tests for lists of training and testing sampling protocols."""

    @staticmethod
    def _settings(**kwargs):
        return WorkflowSettings(
            param_settings=ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules="CCO"
                )
            ),
            device_type="cpu",
            **kwargs,
        )

    def test_defaults_are_single_item_lists(self):
        """The defaults are one training and one testing protocol."""
        settings = self._settings()
        assert len(settings.training_sampling_settings) == 1
        assert len(settings.testing_sampling_settings) == 1
        assert isinstance(
            settings.training_sampling_settings[0],
            MMMDMetadynamicsTorsionMinimisationSamplingSettings,
        )
        assert isinstance(settings.testing_sampling_settings[0], MLMDSamplingSettings)
        assert (
            settings.testing_sampling_settings[0].temperature == 298 * omm_unit.kelvin
        )

    @pytest.mark.parametrize(
        "value",
        [MMMDSamplingSettings(), {"sampling_protocol": "mm_md"}],
        ids=["model", "dict"],
    )
    def test_single_protocol_is_wrapped(self, value):
        """A single protocol, as a model or dict, becomes a one-item list."""
        settings = self._settings(
            training_sampling_settings=value, testing_sampling_settings=value
        )
        for protocols in (
            settings.training_sampling_settings,
            settings.testing_sampling_settings,
        ):
            assert len(protocols) == 1
            assert isinstance(protocols[0], MMMDSamplingSettings)

    def test_single_protocol_assignment_is_wrapped(self):
        """Assigning a single protocol also gives a one-item list."""
        settings = self._settings()
        settings.training_sampling_settings = MLMDSamplingSettings()
        assert isinstance(settings.training_sampling_settings, list)
        assert isinstance(settings.training_sampling_settings[0], MLMDSamplingSettings)

    def test_multiple_protocols_yaml_round_trip(self, tmp_path):
        """Several protocols with their weights survive writing and reading YAML."""
        settings = self._settings(
            training_sampling_settings=[
                MMMDSamplingSettings(dataset_weight=0.5),
                MMMDMetadynamicsSamplingSettings(
                    dataset_weight=2.0,
                    metadynamics_settings=MetadynamicsSettings(bias_factor=7.0),
                ),
                MMMDSamplingSettings(temperature=300 * omm_unit.kelvin),
            ],
            testing_sampling_settings=[
                MLMDSamplingSettings(),
                MMMDSamplingSettings(dataset_weight=3.0),
            ],
        )
        yaml_path = tmp_path / "settings.yaml"
        settings.to_yaml(yaml_path)
        loaded = WorkflowSettings.from_yaml(yaml_path)

        assert loaded.training_sampling_settings == settings.training_sampling_settings
        assert loaded.testing_sampling_settings == settings.testing_sampling_settings
        assert [p.dataset_weight for p in loaded.training_sampling_settings] == [
            0.5,
            2.0,
            1.0,
        ]
        assert (
            loaded.training_sampling_settings[1].metadynamics_settings.bias_factor
            == 7.0
        )

    @pytest.mark.parametrize("field", ["training", "testing"])
    def test_empty_list_rejected(self, field):
        """At least one protocol is required."""
        with pytest.raises(ValidationError, match="at least 1 item"):
            self._settings(**{f"{field}_sampling_settings": []})

    def test_unknown_protocol_in_list_rejected(self):
        """Each item is validated against the discriminated union."""
        with pytest.raises(ValidationError):
            self._settings(
                training_sampling_settings=[
                    {"sampling_protocol": "mm_md"},
                    {"sampling_protocol": "not_a_protocol"},
                ]
            )

    @pytest.mark.parametrize(
        "settings_cls", [MMMDSamplingSettings, MLMDSamplingSettings]
    )
    @pytest.mark.parametrize("weight", [0.0, -1.0])
    def test_dataset_weight_must_be_positive(self, settings_cls, weight):
        """A dataset weight must be greater than zero."""
        with pytest.raises(ValidationError, match="greater than 0"):
            settings_cls(dataset_weight=weight)

    def test_pre_computed_dataset_weight(self, tmp_path):
        """Pre-computed datasets have a weight too."""
        assert PreComputedDatasetSettings(dataset_paths=tmp_path).dataset_weight == 1.0
        with pytest.raises(ValidationError, match="greater than 0"):
            PreComputedDatasetSettings(dataset_paths=tmp_path, dataset_weight=0.0)

    def test_pre_computed_dataset_count_checked_per_protocol(self, tmp_path):
        """A pre-computed protocol must have one dataset path per molecule."""
        with pytest.raises(ValidationError, match=r"testing_sampling_settings\[1\]"):
            self._settings(
                testing_sampling_settings=[
                    PreComputedDatasetSettings(dataset_paths=[tmp_path / "a"]),
                    PreComputedDatasetSettings(
                        dataset_paths=[tmp_path / "a", tmp_path / "b"]
                    ),
                ]
            )
        settings = self._settings(
            training_sampling_settings=[
                MMMDSamplingSettings(),
                PreComputedDatasetSettings(dataset_paths=[tmp_path / "a"]),
            ]
        )
        assert len(settings.training_sampling_settings) == 2

    @pytest.mark.parametrize("weights", [[-1.0, 1.0], [0.0, 0.0]])
    def test_negative_or_all_zero_molecule_weights_rejected(self, weights):
        """Molecule weights must be non-negative, with at least one positive."""
        with pytest.raises(ValidationError, match="molecule_weights"):
            MMMDSamplingSettings(molecule_weights=weights)

    def test_zero_molecule_weight_allowed(self):
        """A molecule weight of 0 leaves that molecule out of the loss."""
        protocol = MMMDSamplingSettings(molecule_weights=[0.0, 2.0])
        assert protocol.molecule_weights == [0.0, 2.0]

    def test_molecule_weight_count_checked_per_protocol(self):
        """A protocol must have one molecule weight per molecule."""
        # self._settings fits one molecule, so the second protocol has one too many
        with pytest.raises(ValidationError, match=r"testing_sampling_settings\[1\]"):
            self._settings(
                testing_sampling_settings=[
                    MLMDSamplingSettings(molecule_weights=[2.0]),
                    MLMDSamplingSettings(molecule_weights=[1.0, 1.0]),
                ]
            )
        settings = self._settings(
            training_sampling_settings=MMMDSamplingSettings(molecule_weights=[3.0])
        )
        assert settings.training_sampling_settings[0].molecule_weights == [3.0]

    @pytest.mark.parametrize(
        "spec", ["my_weights", "my_weights:", ":fn", "my-weights:fn", "a.b:fn.c"]
    )
    def test_malformed_conformer_weights_fn_rejected(self, spec):
        """The conformer weights function must be given as 'package.module:func'."""
        with pytest.raises(ValidationError, match=r"package\.module:func"):
            MMMDSamplingSettings(conformer_weights_fn=spec)

    def test_conformer_weights_fn_not_imported_on_load(self, tmp_path):
        """Settings naming a missing module still load and round-trip through YAML."""
        settings = self._settings(
            training_sampling_settings=MMMDSamplingSettings(
                conformer_weights_fn="not_a_real_module.sub:weights"
            )
        )
        path = tmp_path / "settings.yaml"
        settings.to_yaml(path)
        loaded = WorkflowSettings.from_yaml(path)
        assert (
            loaded.training_sampling_settings[0].conformer_weights_fn
            == "not_a_real_module.sub:weights"
        )

    def test_memory_with_pre_computed_training_rejected(self, tmp_path):
        """Memory would append the same pre-computed data every iteration."""
        pre_computed = PreComputedDatasetSettings(dataset_paths=[tmp_path / "a"])
        with pytest.raises(ValidationError, match="memory cannot be used"):
            self._settings(
                memory=True,
                training_sampling_settings=[MMMDSamplingSettings(), pre_computed],
            )

    def test_memory_allowed_without_pre_computed_training(self, tmp_path):
        """Memory is fine with generated training data, and pre-computed test data."""
        pre_computed = PreComputedDatasetSettings(dataset_paths=[tmp_path / "a"])
        assert self._settings(
            memory=True,
            training_sampling_settings=[MMMDSamplingSettings(), MLMDSamplingSettings()],
            testing_sampling_settings=pre_computed,
        ).memory
        assert not self._settings(
            memory=False, training_sampling_settings=pre_computed
        ).memory

    def test_starting_conformers_checked_for_every_protocol(self, tmp_path):
        """A mismatched SDF on any protocol is reported with its index."""
        good = tmp_path / "good.sdf"
        bad = tmp_path / "bad.sdf"
        _write_single_conformer_sdf("CCO", good)
        _write_single_conformer_sdf("c1ccccc1", bad)

        with pytest.raises(
            ValidationError,
            match=r"training_sampling_settings\[1\]\.starting_conformers",
        ):
            self._settings(
                training_sampling_settings=[
                    MMMDSamplingSettings(starting_conformers=good),
                    MMMDSamplingSettings(starting_conformers=bad),
                ]
            )

    def test_runtime_object_overwrite_by_index(self, tmp_path):
        """Runtime objects are supplied per protocol, by list index."""
        ase_mlp = MLPSettings(
            ml_potential="ase", ml_system_kwargs={"calculator": object()}
        )
        settings = self._settings(
            training_sampling_settings=[
                MMMDSamplingSettings(),
                MLMDSamplingSettings(mlp_settings=ase_mlp),
            ],
        )
        yaml_path = tmp_path / "settings.yaml"
        settings.to_yaml(yaml_path)

        with pytest.raises(ValidationError, match="runtime-only placeholder values"):
            WorkflowSettings.from_yaml(yaml_path)
        with pytest.raises(ValueError, match="keyed by list index"):
            WorkflowSettings.from_yaml(
                yaml_path,
                overwrite={"training_sampling_settings": {"mlp_settings": {}}},
            )

        calculator = object()
        loaded = WorkflowSettings.from_yaml(
            yaml_path,
            overwrite={
                "training_sampling_settings": {
                    1: {
                        "mlp_settings": {"ml_system_kwargs": {"calculator": calculator}}
                    }
                }
            },
        )
        assert (
            loaded.training_sampling_settings[1].mlp_settings.ml_system_kwargs[
                "calculator"
            ]
            is calculator
        )
        assert isinstance(loaded.training_sampling_settings[0], MMMDSamplingSettings)

    def test_path_manager_gets_every_protocol(self):
        """The path manager predicts a subdirectory per dataset."""
        settings = self._settings(
            training_sampling_settings=[MMMDSamplingSettings()] * 2,
            testing_sampling_settings=[MMMDSamplingSettings()] * 3,
        )
        path_manager = settings.get_path_manager()
        assert len(path_manager.training_sampling_settings) == 2
        assert len(path_manager.testing_sampling_settings) == 3


def _write_single_conformer_sdf(smiles: str, path: Path) -> None:
    """Write a molecule with one conformer to an SDF file."""
    molecule = Molecule.from_smiles(smiles)
    molecule.generate_conformers(n_conformers=1)
    molecule.to_file(str(path), "SDF")


class TestStartingConformersField:
    """Tests for the optional starting_conformers field on sampling and MSM settings."""

    def test_default_is_none(self):
        """starting_conformers defaults to None (ETKDG) on every stage."""
        assert MMMDSamplingSettings().starting_conformers is None
        assert MLMDSamplingSettings().starting_conformers is None
        assert MSMSettings().starting_conformers is None

    def test_accepts_existing_sdf(self, tmp_path):
        """A valid SDF path is accepted."""
        sdf = tmp_path / "confs.sdf"
        _write_single_conformer_sdf("CCO", sdf)

        settings = MMMDSamplingSettings(starting_conformers=sdf)
        assert settings.starting_conformers == sdf

        msm = MSMSettings(starting_conformers=sdf)
        assert msm.starting_conformers == sdf

    def test_missing_file_rejected(self, tmp_path):
        """A missing SDF path is rejected at construction."""
        with pytest.raises(ValidationError, match="does not exist"):
            MMMDSamplingSettings(starting_conformers=tmp_path / "missing.sdf")

    def test_non_sdf_suffix_rejected(self, tmp_path):
        """A non-.sdf path is rejected at construction."""
        other = tmp_path / "confs.mol2"
        other.write_text("")
        with pytest.raises(ValidationError, match="must be an SDF file"):
            MMMDSamplingSettings(starting_conformers=other)

    def test_workflow_accepts_matching_conformers(self, tmp_path):
        """WorkflowSettings validates when the SDF contains the fitted molecule."""
        sdf = tmp_path / "confs.sdf"
        _write_single_conformer_sdf("CCO", sdf)

        settings = WorkflowSettings(
            param_settings=ParamSettings(
                molecule_input=MoleculeInputSettings(
                    input_type="smiles", molecules="CCO"
                )
            ),
            device_type="cpu",
            training_sampling_settings=MMMDSamplingSettings(starting_conformers=sdf),
        )
        assert settings.training_sampling_settings[0].starting_conformers == sdf

    def test_workflow_rejects_missing_molecule(self, tmp_path):
        """WorkflowSettings fails fast when a fitted molecule is absent from the SDF."""
        sdf = tmp_path / "confs.sdf"
        _write_single_conformer_sdf("CCO", sdf)

        with pytest.raises(ValidationError, match="starting_conformers"):
            WorkflowSettings(
                param_settings=ParamSettings(
                    molecule_input=MoleculeInputSettings(
                        input_type="smiles", molecules="c1ccccc1"
                    )
                ),
                device_type="cpu",
                training_sampling_settings=MMMDSamplingSettings(
                    starting_conformers=sdf
                ),
            )

    def test_workflow_validates_msm_conformers(self, tmp_path):
        """The MSM starting_conformers path is also cross-checked against molecules."""
        sdf = tmp_path / "confs.sdf"
        _write_single_conformer_sdf("CCO", sdf)

        with pytest.raises(ValidationError, match=r"msm_settings\.starting_conformers"):
            WorkflowSettings(
                param_settings=ParamSettings(
                    molecule_input=MoleculeInputSettings(
                        input_type="smiles", molecules="c1ccccc1"
                    ),
                    msm_settings=MSMSettings(starting_conformers=sdf),
                ),
                device_type="cpu",
            )


def _molecule_input(
    *molecules: str, input_type: str = "smiles"
) -> MoleculeInputSettings:
    return MoleculeInputSettings(input_type=input_type, molecules=list(molecules))


class TestMoleculeInputSettings:
    """Tests for the shared molecule input model."""

    def test_molecules_required(self):
        """The molecules must be given."""
        with pytest.raises(ValidationError, match="molecules"):
            MoleculeInputSettings()

    def test_same_molecule_different_spelling_rejected(self):
        """Two spellings of one molecule are rejected."""
        with pytest.raises(ValidationError, match="same stereoisomer"):
            _molecule_input("CCO", "OCC")

    def test_stereoisomers_allowed_together(self):
        """Stereoisomers which each define their stereo may be listed together."""
        molecule_input = _molecule_input(
            "C[C@H](O)CC",
            "C[C@@H](O)CC",
            "C[C@H](O)C(N)CC",
            "C[C@@H](O)C(N)CC",
        )
        assert len(molecule_input.load()) == 4

    @pytest.mark.parametrize(
        "smiles",
        [
            pytest.param(["CC(O)CC", "C[C@H](O)CC"], id="undefined-defined"),
            pytest.param(
                ["C[C@H](O)C(N)CC", "C[C@H](O)[C@H](N)CC"], id="partly-defined-overlap"
            ),
        ],
    )
    def test_overlapping_stereo_rejected(self, smiles):
        """Molecules which could be the same stereoisomer are rejected."""
        with pytest.raises(ValidationError, match="same stereoisomer"):
            _molecule_input(*smiles)

    def test_conflict_appended_in_place_rejected_on_load(self):
        """A conflicting molecule appended in place is rejected when loaded."""
        molecule_input = _molecule_input("C[C@H](O)CC", "CCN")
        molecule_input.molecules.append("CC(O)CC")
        with pytest.raises(InvalidSettingsError, match="same stereoisomer"):
            molecule_input.load()

    def test_invalid_smiles_rejected(self):
        """An invalid SMILES fails when the settings are made."""
        with pytest.raises(ValidationError, match="Invalid SMILES"):
            _molecule_input("not_a_smiles")


class TestDatasetMolecules:
    """Tests for datasets which include only some of the param molecules."""

    @staticmethod
    def _settings(*param_molecules: str, **kwargs):
        return WorkflowSettings(
            param_settings=ParamSettings(
                molecule_input=_molecule_input(*param_molecules)
            ),
            device_type="cpu",
            **kwargs,
        )

    def test_default_includes_every_molecule(self):
        """A dataset without its own molecules includes every molecule."""
        settings = self._settings("CCO", "CCN", "CCC")
        assert settings.dataset_molecule_indices(DatasetSplit.TRAIN) == [[0, 1, 2]]
        assert settings.dataset_molecule_indices(DatasetSplit.TEST) == [[0, 1, 2]]

    def test_training_subsets_covering_every_molecule(self):
        """Training subsets which together cover every molecule are accepted."""
        settings = self._settings(
            "CCO",
            "CCN",
            "CCC",
            training_sampling_settings=[
                MMMDSamplingSettings(molecule_input=_molecule_input("CCC", "OCC")),
                MLMDSamplingSettings(molecule_input=_molecule_input("NCC")),
            ],
            testing_sampling_settings=MLMDSamplingSettings(
                molecule_input=_molecule_input("CCN")
            ),
        )
        assert settings.dataset_molecule_indices(DatasetSplit.TRAIN) == [[2, 0], [1]]
        assert settings.dataset_molecule_indices(DatasetSplit.TEST) == [[1]]

    def test_indices_refer_to_given_param_molecules(self):
        """Indices are resolved against the param molecules passed in, if any."""
        settings = self._settings(
            "CCO",
            "CCN",
            "CCC",
            training_sampling_settings=MMMDSamplingSettings(
                molecule_input=_molecule_input("CCC", "OCC", "NCC")
            ),
        )
        reordered = [Molecule.from_smiles(s) for s in ("CCN", "CCC", "CCO")]
        assert settings.dataset_molecule_indices(DatasetSplit.TRAIN) == [[2, 0, 1]]
        assert settings.dataset_molecule_indices(DatasetSplit.TRAIN, reordered) == [
            [1, 2, 0]
        ]

    def test_missing_training_molecule_rejected(self):
        """A molecule in no training dataset is rejected and named."""
        with pytest.raises(ValidationError, match=r"(?s)training dataset.*1: CCN"):
            self._settings(
                "CCO",
                "CCN",
                training_sampling_settings=MMMDSamplingSettings(
                    molecule_input=_molecule_input("CCO")
                ),
            )

    def test_training_molecule_with_only_zero_weight_rejected(self):
        """A molecule only given weight 0 in training is not covered."""
        with pytest.raises(ValidationError, match="only with weight 0"):
            self._settings(
                "CCO",
                "CCN",
                training_sampling_settings=MMMDSamplingSettings(
                    molecule_weights=[1, 0]
                ),
            )

    def test_zero_weight_allowed_when_covered_elsewhere(self):
        """Weight 0 is fine if another training dataset covers the molecule."""
        settings = self._settings(
            "CCO",
            "CCN",
            training_sampling_settings=[
                MMMDSamplingSettings(molecule_weights=[1.0, 0.0]),
                MMMDSamplingSettings(molecule_input=_molecule_input("CCN")),
            ],
        )
        assert settings.dataset_molecule_indices(DatasetSplit.TRAIN) == [[0, 1], [1]]

    @pytest.mark.parametrize(
        ("test_molecules", "untested"),
        [
            pytest.param(None, [], id="all-tested"),
            pytest.param(("CCN",), ["0: CCO"], id="ethanol-untested"),
        ],
    )
    def test_warns_about_molecules_no_testing_dataset_includes(
        self, test_molecules, untested
    ):
        """Molecules which no testing dataset includes are named in one warning."""
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            self._settings(
                "CCO",
                "CCN",
                testing_sampling_settings=MLMDSamplingSettings(
                    molecule_input=None
                    if test_molecules is None
                    else _molecule_input(*test_molecules)
                ),
            )

        messages = [
            str(w.message)
            for w in record
            if "No testing dataset includes" in str(w.message)
        ]
        if untested:
            # Validation may run more than once, but always gives the same warning
            assert len(set(messages)) == 1
            assert all(line in messages[0] for line in untested)
            assert "1: CCN" not in messages[0]
        else:
            assert messages == []

    def test_molecule_not_in_params_rejected(self):
        """A dataset molecule must be one of the param molecules."""
        with pytest.raises(
            ValidationError, match=r"testing_sampling_settings\[0\].*matches no"
        ):
            self._settings(
                "CCO",
                testing_sampling_settings=MLMDSamplingSettings(
                    molecule_input=_molecule_input("CCN")
                ),
            )

    def test_stereo_mismatch_rejected(self):
        """A dataset molecule must have the param molecule's stereo."""
        with pytest.raises(ValidationError, match="stereochemistry"):
            self._settings(
                "CC(O)CC",
                testing_sampling_settings=MLMDSamplingSettings(
                    molecule_input=_molecule_input("C[C@H](O)CC")
                ),
            )

    def test_smiles_param_matches_sdf_dataset_of_the_same_stereoisomer(self, tmp_path):
        """A dataset SDF matches the param SMILES of the same stereoisomer."""
        sdf = tmp_path / "molecule.sdf"
        _write_single_conformer_sdf("C[C@H](O)CC", sdf)
        settings = self._settings(
            "C[C@@H](O)CC",
            "C[C@H](O)CC",
            testing_sampling_settings=MLMDSamplingSettings(
                molecule_input=_molecule_input(str(sdf), input_type="sdf")
            ),
        )
        assert settings.dataset_molecule_indices(DatasetSplit.TEST) == [[1]]

    def test_counts_checked_against_the_dataset(self, tmp_path):
        """Molecule weights and pre-computed paths have one entry per dataset molecule."""
        subset = _molecule_input("CCN")
        settings = self._settings(
            "CCO",
            "CCN",
            testing_sampling_settings=[
                MLMDSamplingSettings(molecule_input=subset, molecule_weights=[2.0]),
                PreComputedDatasetSettings(
                    molecule_input=subset, dataset_paths=[tmp_path / "a"]
                ),
            ],
        )
        assert settings.dataset_molecule_indices(DatasetSplit.TEST) == [[1], [1]]
        with pytest.raises(ValidationError, match="2 molecule weights, but 1"):
            self._settings(
                "CCO",
                "CCN",
                testing_sampling_settings=MLMDSamplingSettings(
                    molecule_input=subset, molecule_weights=[1.0, 1.0]
                ),
            )
        with pytest.raises(ValidationError, match="2 dataset paths, but 1"):
            self._settings(
                "CCO",
                "CCN",
                testing_sampling_settings=PreComputedDatasetSettings(
                    molecule_input=subset,
                    dataset_paths=[tmp_path / "a", tmp_path / "b"],
                ),
            )

    def test_counts_use_every_molecule_of_a_multi_molecule_sdf(self, tmp_path):
        """Each molecule of a multi-molecule SDF counts towards the weights."""
        sdf = tmp_path / "molecules.sdf"
        with Chem.SDWriter(str(sdf)) as writer:
            for smiles in ("CCO", "CCN"):
                writer.write(Chem.AddHs(Chem.MolFromSmiles(smiles)))
        settings = self._settings(
            "CCO",
            "CCN",
            "CCC",
            testing_sampling_settings=MLMDSamplingSettings(
                molecule_input=_molecule_input(str(sdf), input_type="sdf"),
                molecule_weights=[1.0, 2.0],
            ),
        )
        assert settings.dataset_molecule_indices(DatasetSplit.TEST) == [[0, 1]]

    def test_starting_conformers_only_need_the_dataset_molecules(self, tmp_path):
        """Starting conformers only need the molecules of their dataset."""
        sdf = tmp_path / "confs.sdf"
        _write_single_conformer_sdf("CCO", sdf)
        settings = self._settings(
            "CCO",
            "CCN",
            testing_sampling_settings=MLMDSamplingSettings(
                molecule_input=_molecule_input("CCO"), starting_conformers=sdf
            ),
        )
        assert settings.testing_sampling_settings[0].starting_conformers == sdf
        with pytest.raises(ValidationError, match="starting_conformers"):
            self._settings(
                "CCO",
                "CCN",
                testing_sampling_settings=MLMDSamplingSettings(starting_conformers=sdf),
            )

    @pytest.mark.parametrize("override", [False, True])
    def test_yaml_round_trip(self, tmp_path, override):
        """Settings with and without dataset molecules survive a YAML round trip."""
        kwargs = (
            {
                "testing_sampling_settings": MLMDSamplingSettings(
                    molecule_input=_molecule_input("CCN")
                )
            }
            if override
            else {}
        )
        settings = self._settings("CCO", "CCN", **kwargs)
        path = tmp_path / "settings.yaml"
        settings.to_yaml(path)
        loaded = WorkflowSettings.from_yaml(path)
        assert loaded == settings
