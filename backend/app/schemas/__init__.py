from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing_extensions import Annotated


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


Term = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class ImportModel(Request):
    model_id: str = Field(
        default="distilbert/distilgpt2",
        pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}(?:/[A-Za-z0-9_][A-Za-z0-9_.-]{0,95})?$",
    )


class TextInput(Request):
    text: str = Field(max_length=4000)
    staged: list[Term] = Field(default_factory=list, max_length=64)


class VocabInput(Request):
    terms: list[Term] = Field(min_length=1, max_length=64)
    initialization: Literal["mean", "random"] = "mean"


class VectorEdit(Request):
    index: int = Field(ge=0)
    value: float = Field(ge=-10, le=10)


class AnalysisRequest(Request):
    use_gemini: bool = True


class TrainingRequest(Request):
    learning_rate: float = Field(default=0.003, gt=0, le=0.1)
    batch_size: int = Field(default=2, ge=1, le=8)
    steps: int = Field(default=12, ge=1, le=200)
    sequence_length: int = Field(default=48, ge=8, le=128)
    device: Literal["cpu", "cuda"] = "cpu"


class BenchmarkRequest(Request):
    generation_tokens: int = Field(default=12, ge=4, le=32)
    repetitions: int = Field(default=3, ge=1, le=8)
