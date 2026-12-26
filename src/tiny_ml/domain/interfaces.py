from __future__ import annotations

from abc import ABC, abstractmethod

from tiny_ml.domain.ndp import (
    Action,
    DevelopmentalState,
    GraphSnapshot,
    Observation,
    Outputs,
    Phenotype,
    PhenotypeRuntime,
    SeedSpec,
    StepResult,
    TaskSpec,
)


class INdpEngine(ABC):
    @abstractmethod
    def seed(self, seed_spec: SeedSpec) -> DevelopmentalState:
        raise NotImplementedError

    @abstractmethod
    def grow_step(self, state: DevelopmentalState) -> DevelopmentalState:
        raise NotImplementedError

    @abstractmethod
    def snapshot(self, state: DevelopmentalState) -> GraphSnapshot:
        raise NotImplementedError

    @abstractmethod
    def compile(self, state: DevelopmentalState, task_spec: TaskSpec) -> Phenotype:
        raise NotImplementedError

    @abstractmethod
    def reset(self, phenotype: Phenotype) -> PhenotypeRuntime:
        raise NotImplementedError

    @abstractmethod
    def act(
        self,
        runtime: PhenotypeRuntime,
        observation: Observation,
    ) -> tuple[PhenotypeRuntime, Outputs]:
        raise NotImplementedError


class ITask(ABC):
    @abstractmethod
    def spec(self) -> TaskSpec:
        raise NotImplementedError

    @abstractmethod
    def reset(self, seed: int | None) -> Observation:
        raise NotImplementedError

    @abstractmethod
    def step(self, action: Action) -> StepResult:
        raise NotImplementedError

    @abstractmethod
    def decode(self, outputs: Outputs) -> Action:
        raise NotImplementedError

    def close(self) -> None:
        return None
