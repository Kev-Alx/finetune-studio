from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80, pattern=r"^[^\x00-\x1f]+$")]
Identifier = Annotated[str, StringConstraints(min_length=1, max_length=100, pattern=r"^[a-zA-Z0-9_-]+$")]
Column = Annotated[str, StringConstraints(min_length=1, max_length=100, pattern=r"^[^\x00]+$")]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
InferenceDevice = Literal["cpu", "gpu"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class NewProject(Contract):
    name: Name
    task: Identifier


class NewDataset(Contract):
    name: Name


class Mapping(Contract):
    mapping: dict[Column, Column] = Field(default_factory=dict, max_length=12)
    features: dict[Column, Literal["numeric", "categorical"]] = Field(default_factory=dict, max_length=32)


class NewJob(Contract):
    dataset_version_id: Identifier
    preset_id: Literal["quick", "standard", "balanced", "light", "performance"]


    distributed: bool = False
    use_devices: bool = False


class NewEndpoint(Contract):
    name: Name
    model_version_id: Identifier
    inference_device: InferenceDevice = "cpu"


class SwitchVersion(Contract):
    model_version_id: Identifier
    expected_revision: int = Field(ge=1)


class SwitchCompute(Contract):
    inference_device: InferenceDevice
    expected_revision: int = Field(ge=1)


class NewKey(Contract):
    name: Name
    expires_in_days: int = Field(default=30, ge=1, le=90)


class Heartbeat(Contract):
    progress: float = Field(ge=0, le=1)


class Artifact(Contract):
    name: Annotated[str, StringConstraints(min_length=1, max_length=180)]
    digest: Digest
    size: int = Field(gt=0)


class Finalization(Contract):
    manifest: list[Artifact] = Field(max_length=202)
    result: dict = Field(max_length=20)
    stats: dict[str, float] = Field(default_factory=dict, max_length=8)


class Failure(Contract):
    code: Literal["invalid_data", "resource_limit", "missing_base", "transient"]
    detail: str = Field(default="", max_length=1800)


class GpuReport(Contract):
    state: Literal["ready", "draining", "blocked", "offline", "serving"]
    reason: Literal["available", "reconciling", "busy", "runtime_error", "driver_error", "stopped", "prediction"]
    container_id: Annotated[str, StringConstraints(pattern=r"^tune-gpu-req_[a-f0-9]{32}-1$")] | None = None
