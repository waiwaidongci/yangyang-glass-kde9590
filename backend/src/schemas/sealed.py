from pydantic import BaseModel, ConfigDict, Field


class SealedCreate(BaseModel):
    """登记一个封账场次的抽检结果。

    可直接给出 ``n`` 与 ``outside``，也可给出 ``diameters``（实测内口径），
    后者按已签运行的公差自动折算超差数，等于边界的测件计为公差内。
    """

    model_config = ConfigDict(extra='forbid')
    session_no: int = Field(ge=1)
    n: int | None = Field(default=None, ge=1, le=100_000)
    outside: int | None = Field(default=None, ge=0)
    diameters: list[float] | None = Field(default=None, min_length=1, max_length=100_000)


class SealedInfo(BaseModel):
    run_id: int
    session_no: int
    n: int
    outside: int
    created_at: str
    created: bool


class MonitoringInfo(BaseModel):
    run_id: int
    tolerance_lower_mm: float
    tolerance_upper_mm: float
    baseline_pct: float
    alpha: float
    prior_strength: float
    status: str
    contiguous_end: int
    missing: list[int]
    held_sessions: list[int]
    first_crossing: int | None
    cumulative_n: int
    cumulative_outside: int
    cumulative_pct: float
    e_value: float
    crossing_e: float
    released: bool
    handover: dict
    sessions: list[dict]
