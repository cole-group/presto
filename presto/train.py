"""Apply OpenFF parameters to molecule, cluster conformers by RMSD and train."""

import functools
from pathlib import Path
from typing import NotRequired, Protocol, TypedDict, Unpack

import datasets
import datasets.combine
import descent
import descent.optim
import loguru
import smee
import tensorboardX
import torch
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
)

# from .sample import get_data_MLMD, get_data_MMMD
from .loss import (
    build_angle_equilibrium_restraint,
    compute_overall_loss_and_grad,
    get_loss_closure_fn,
)
from .outputs import OutputType
from .settings import (
    TrainingSettings,
)
from .utils.gpu import free_gpu_memory
from .utils.register import get_registry_decorator
from .utils.typing import OptimiserName, PathLike
from .writers import (
    open_writer,
    report,
    write_metrics,
    write_metrics_header,
)

logger = loguru.logger


class TrainingFnArgs(TypedDict):
    """Arguments for training functions."""

    trainable_parameters: torch.Tensor
    initial_parameters: torch.Tensor
    trainable: descent.train.Trainable
    topologies: list[smee.TensorTopology]
    datasets: list[list[datasets.Dataset]]
    datasets_test: list[list[datasets.Dataset]]
    dataset_weights: list[float]
    dataset_weights_test: list[float]
    settings: TrainingSettings
    output_paths: dict[OutputType, Path]
    device: torch.device
    molecule_weights: NotRequired[list[list[float] | None] | None]
    molecule_weights_test: NotRequired[list[list[float] | None] | None]
    molecule_indices: NotRequired[list[list[int]] | None]
    molecule_indices_test: NotRequired[list[list[int]] | None]


class TrainFn(Protocol):
    """A protocol for training functions."""

    def __call__(
        self, **kwargs: Unpack[TrainingFnArgs]
    ) -> tuple[torch.Tensor, descent.train.Trainable]:
        """Execute training function."""


_TRAINING_FNS_REGISTRY: dict[OptimiserName, TrainFn] = {}
"""Registry of training functions for different optimiser names."""

_register_training_fn = get_registry_decorator(_TRAINING_FNS_REGISTRY)


@_register_training_fn("lm")
def train_levenberg_marquardt(
    trainable_parameters: torch.Tensor,
    initial_parameters: torch.Tensor,
    trainable: descent.train.Trainable,
    topologies: list[smee.TensorTopology],
    datasets: list[list[datasets.Dataset]],
    datasets_test: list[list[datasets.Dataset]],
    dataset_weights: list[float],
    dataset_weights_test: list[float],
    settings: TrainingSettings,
    output_paths: dict[OutputType, PathLike],
    device: torch.device,
    molecule_weights: list[list[float] | None] | None = None,
    molecule_weights_test: list[list[float] | None] | None = None,
    molecule_indices: list[list[int]] | None = None,
    molecule_indices_test: list[list[int]] | None = None,
) -> tuple[torch.Tensor, descent.train.Trainable]:
    """Iterate the training process using the Levenberg-Marquardt algorithm.

    Parameters
    ----------
    trainable_parameters : torch.Tensor
        The parameters to be optimized.
    initial_parameters : torch.Tensor
        The initial parameters before training.
    trainable : descent.train.Trainable
        The trainable object containing the parameters.
    topologies : list[smee.TensorTopology]
        The topologies of the systems.
    datasets : list[list[datasets.Dataset]]
        For each training dataset, the dataset for each molecule.
    datasets_test : list[list[datasets.Dataset]]
        For each test dataset, the dataset for each molecule.
    dataset_weights : list[float]
        The weight of each training dataset in the loss.
    dataset_weights_test : list[float]
        The weight of each test dataset in the test loss.
    settings : TrainingSettings
        The settings object containing training parameters.
    output_paths : dict[OutputType, PathLike]
        A mapping of output types to filesystem paths. The following keys are
        expected: ``OutputType.TENSORBOARD`` and ``OutputType.TRAINING_METRICS``.
    device : torch.device
        The device to perform training on.
    molecule_weights : list[list[float] | None] | None, optional
        For each training dataset, the weight of each molecule. By default None,
        which weights the molecules equally, as does None for one dataset.
    molecule_weights_test : list[list[float] | None] | None, optional
        For each test dataset, the weight of each molecule. By default None,
        which weights the molecules equally, as does None for one dataset.
    molecule_indices : list[list[int]] | None, optional
        For each training dataset, the index in ``topologies`` of each of its
        molecules. By default None, meaning every dataset holds every molecule.
    molecule_indices_test : list[list[int]] | None, optional
        As ``molecule_indices``, for each test dataset.

    Returns:
    -------
    tuple[torch.Tensor, descent.train.Trainable]
        The updated parameters and the trainable object.
    """
    # Warn the user that LM needs more testing
    logger.warning(
        "Levenberg-Marquardt optimisation is an experimental feature and may not "
        "work as expected."
    )

    # Make sure we have all the required output paths and no others
    if set(output_paths.keys()) != settings.output_types:
        raise ValueError(
            f"Output paths must contain exactly the keys {settings.output_types}"
        )

    # Run the training with the LM optimiser
    lm_config = descent.optim.LevenbergMarquardtConfig(
        mode="adaptive", n_convergence_criteria=2, max_steps=settings.n_epochs
    )

    angle_equilibrium_restraint = build_angle_equilibrium_restraint(
        trainable,
        initial_parameters,
        settings.parameter_configs,
        settings.linear_angle_equilibrium_regularisation,
    )

    closure_fn = get_loss_closure_fn(
        datasets,
        dataset_weights,
        trainable,
        trainable_parameters,
        initial_parameters,
        topologies,
        settings.regularisation_target,
        molecule_weights=molecule_weights,
        angle_equilibrium_restraint=angle_equilibrium_restraint,
        molecule_indices=molecule_indices,
    )

    correct_fn = trainable.clamp

    # Create report function that computes metrics consistently with train_adam
    report_fn = functools.partial(
        report,
        trainable=trainable,
        topologies=topologies,
        datasets_train=datasets,
        datasets_test=datasets_test,
        dataset_weights=dataset_weights,
        dataset_weights_test=dataset_weights_test,
        molecule_weights=molecule_weights,
        molecule_weights_test=molecule_weights_test,
        molecule_indices=molecule_indices,
        molecule_indices_test=molecule_indices_test,
        initial_parameters=initial_parameters,
        regularisation_target=settings.regularisation_target,
        angle_equilibrium_restraint=angle_equilibrium_restraint,
        metrics_file=output_paths[OutputType.TRAINING_METRICS],
        experiment_dir=Path(output_paths[OutputType.TENSORBOARD]),
    )

    # report appends a row each step, so start the file with its header
    with open(output_paths[OutputType.TRAINING_METRICS], "w") as metrics_file:
        write_metrics_header(metrics_file, len(datasets), len(datasets_test))

    trainable_parameters = descent.optim.levenberg_marquardt(
        trainable_parameters, lm_config, closure_fn, correct_fn, report_fn
    )
    trainable_parameters.requires_grad_(True)

    return trainable_parameters, trainable


@_register_training_fn("adam")
def train_adam(
    trainable_parameters: torch.Tensor,
    initial_parameters: torch.Tensor,
    trainable: descent.train.Trainable,
    topologies: list[smee.TensorTopology],
    datasets: list[list[datasets.Dataset]],
    datasets_test: list[list[datasets.Dataset]],
    dataset_weights: list[float],
    dataset_weights_test: list[float],
    settings: TrainingSettings,
    output_paths: dict[OutputType, PathLike],
    device: torch.device,
    molecule_weights: list[list[float] | None] | None = None,
    molecule_weights_test: list[list[float] | None] | None = None,
    molecule_indices: list[list[int]] | None = None,
    molecule_indices_test: list[list[int]] | None = None,
) -> tuple[torch.Tensor, descent.train.Trainable]:
    """Iterate the training process using the Adam optimizer.

    Parameters
    ----------
    trainable_parameters : torch.Tensor
        The parameters to be optimized.
    initial_parameters : torch.Tensor
        The initial parameters before training.
    trainable : descent.train.Trainable
        The trainable object containing the parameters.
    topologies : list[smee.TensorTopology]
        The topologies of the systems.
    datasets : list[list[datasets.Dataset]]
        For each training dataset, the dataset for each molecule.
    datasets_test : list[list[datasets.Dataset]]
        For each test dataset, the dataset for each molecule.
    dataset_weights : list[float]
        The weight of each training dataset in the loss.
    dataset_weights_test : list[float]
        The weight of each test dataset in the test loss.
    settings : TrainingSettings
        The settings object containing training parameters.
    output_paths : dict[OutputType, PathLike]
        A mapping of output types to filesystem paths. The following keys are
        expected: ``OutputType.TENSORBOARD`` and ``OutputType.TRAINING_METRICS``.
    device : torch.device
        The device to perform training on.
    molecule_weights : list[list[float] | None] | None, optional
        For each training dataset, the weight of each molecule. By default None,
        which weights the molecules equally, as does None for one dataset.
    molecule_weights_test : list[list[float] | None] | None, optional
        For each test dataset, the weight of each molecule. By default None,
        which weights the molecules equally, as does None for one dataset.
    molecule_indices : list[list[int]] | None, optional
        For each training dataset, the index in ``topologies`` of each of its
        molecules. By default None, meaning every dataset holds every molecule.
    molecule_indices_test : list[list[int]] | None, optional
        As ``molecule_indices``, for each test dataset.

    Returns:
    -------
    tuple[torch.Tensor, descent.train.Trainable]
        The updated parameters and the trainable object.
    """
    # Make sure we have all the required output paths and no others
    if set(output_paths.keys()) != settings.output_types:
        raise ValueError(
            f"Output paths must contain exactly the keys {settings.output_types}"
        )

    angle_equilibrium_restraint = build_angle_equilibrium_restraint(
        trainable,
        initial_parameters,
        settings.parameter_configs,
        settings.linear_angle_equilibrium_regularisation,
    )

    # run the ML training

    with open(output_paths[OutputType.TRAINING_METRICS], "w") as metrics_file:
        write_metrics_header(metrics_file, len(datasets), len(datasets_test))
        with open_writer(Path(output_paths[OutputType.TENSORBOARD])) as writer:
            optimizer = torch.optim.Adam(
                [trainable_parameters], lr=settings.learning_rate, amsgrad=True
            )
            scheduler = torch.optim.lr_scheduler.ExponentialLR(
                optimizer, gamma=settings.learning_rate_decay
            )
            for v in tensorboardX.writer.hparams(
                {"optimizer": "Adam", "lr": settings.learning_rate}, {}
            ):
                writer.file_writer.add_summary(v)
            progress = Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeRemainingColumn(),
            )
            with progress:
                for i in progress.track(
                    range(settings.n_epochs),
                    description="Optimising MM parameters",
                ):
                    # Memory optimisation: Use manual gradient computation which
                    # computes gradients per-molecule and detaches immediately
                    losses_train, dataset_losses_train, gradient = (
                        compute_overall_loss_and_grad(
                            datasets,
                            dataset_weights,
                            trainable,
                            trainable_parameters,
                            initial_parameters,
                            topologies,
                            settings.regularisation_target,
                            device,
                            molecule_weights=molecule_weights,
                            angle_equilibrium_restraint=angle_equilibrium_restraint,
                            molecule_indices=molecule_indices,
                        )
                    )

                    logger.debug(
                        f"Epoch {i}: Training Weighted Loss: "
                        f"Energy={losses_train.energy.item():.4f} "
                        f"Forces={losses_train.forces.item():.4f} "
                        f"Reg={losses_train.regularisation.item():.4f}"
                    )
                    if i % 10 == 0:
                        losses_test, dataset_losses_test, _ = (
                            compute_overall_loss_and_grad(
                                datasets_test,
                                dataset_weights_test,
                                trainable,
                                trainable_parameters,
                                initial_parameters,
                                topologies,
                                settings.regularisation_target,
                                device,
                                compute_grad=False,
                                molecule_weights=molecule_weights_test,
                                angle_equilibrium_restraint=angle_equilibrium_restraint,
                                molecule_indices=molecule_indices_test,
                            )
                        )

                        write_metrics(
                            i,
                            losses_train,
                            losses_test,
                            dataset_losses_train,
                            dataset_losses_test,
                            writer,
                            metrics_file,
                        )

                    trainable_parameters.grad = gradient
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    # trainable.clamp returns a new, clamped tensor rather than
                    # clamping in place, so calling it alone does nothing. Copy
                    # the result back in place rather than reassigning, as the
                    # optimiser holds (and keeps its state for) this tensor
                    with torch.no_grad():
                        trainable_parameters.copy_(
                            trainable.clamp(trainable_parameters)
                        )

                    if i % settings.learning_rate_decay_step == 0:
                        scheduler.step()

        # Required to avoid filling up the GPU memory between iterations
        # TODO: Find a better way to do this.
        free_gpu_memory()

        # some book-keeping and outputting
        losses_train, dataset_losses_train, _ = compute_overall_loss_and_grad(
            datasets,
            dataset_weights,
            trainable,
            trainable_parameters,
            initial_parameters,
            topologies,
            settings.regularisation_target,
            device,
            compute_grad=False,
            molecule_weights=molecule_weights,
            angle_equilibrium_restraint=angle_equilibrium_restraint,
            molecule_indices=molecule_indices,
        )
        losses_test, dataset_losses_test, _ = compute_overall_loss_and_grad(
            datasets_test,
            dataset_weights_test,
            trainable,
            trainable_parameters,
            initial_parameters,
            topologies,
            settings.regularisation_target,
            device,
            compute_grad=False,
            molecule_weights=molecule_weights_test,
            angle_equilibrium_restraint=angle_equilibrium_restraint,
            molecule_indices=molecule_indices_test,
        )

        write_metrics(
            settings.n_epochs,
            losses_train,
            losses_test,
            dataset_losses_train,
            dataset_losses_test,
            writer,
            metrics_file,
        )

        return trainable_parameters, trainable
