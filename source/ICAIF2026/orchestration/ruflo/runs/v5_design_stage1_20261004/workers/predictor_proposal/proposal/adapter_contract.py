"""검토용 인터페이스만 정의한다. 모델 구현·로드·실행 진입점은 없다."""
from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class Endpoint:
    timestamp: str  # timezone-aware ISO8601; 거래 캘린더에서 확정
    field: Literal["open", "close"]
    forecast_offset: int  # 0-based; 호출 prediction_length 안에 있어야 함


@dataclass(frozen=True)
class OriginRequest:
    origin_id: str
    cutoff: str  # clock가 제공한 timezone-aware 시각; adapter가 변경 금지
    ticker_order: tuple[str, ...]  # 정확히 30개, 중복 없음
    context_times: tuple[tuple[str, ...], ...]  # [ticker,140]
    completed_at: tuple[tuple[str, ...], ...]
    available_at: tuple[tuple[str, ...], ...]
    prices: tuple[tuple[tuple[float, float], ...], ...]  # [ticker,140,open/close]
    input_digest: str  # 위 입력·결측/조정/가용성 metadata의 canonical hash
    calendar_digest: str
    adjustment_digest: str
    first_forecast_time: str
    prediction_length: int
    start: Endpoint  # 현재 R1 실제 실행 open의 예측 위치
    end: Endpoint  # 다음 실제 거래일 R1 open 또는 평가 최종일 close
    endpoint_kind: Literal["next_session_r1", "block_final_close"]


@dataclass(frozen=True)
class AdapterIdentity:
    family: str
    checkpoint_revision: str  # mutable alias 금지; 미확인 시 실행 불가
    checkpoint_files_digest: str
    package_versions_digest: str
    adapter_code_digest: str
    config_digest: str
    seed: int
    device_dtype: str
    cross_learning: bool
    ordered_group_digest: str  # 전체 30종목/채널/task 순서
    batch_policy_digest: str  # chunking 포함


@dataclass(frozen=True)
class CalibratedMean:
    values: tuple[float, ...]  # [ticker], 단위: simple return
    calibration_artifact_digest: str
    calibration_fold: Literal["2023H1"]
    label_contract_digest: str
    method: str  # 추정 기대수익; 보장된 참 기대값이라는 뜻이 아님


@dataclass(frozen=True)
class JointReturns:
    values: tuple[tuple[float, ...], ...]  # [sample,ticker], 동일 행 공동 draw
    provenance: Literal["paired_joint_prices", "direct_joint_returns"]
    dependence_contract_digest: str


@dataclass(frozen=True)
class ForecastResult:
    request_digest: str
    cache_key: str
    ticker_order: tuple[str, ...]
    center_score: tuple[float, ...] | None
    center_definition: str | None
    calibrated_expected_return: CalibratedMean | None
    joint_return_samples: JointReturns | None
    raw_output_digest: str
    endpoint_audit_digest: str
    capability_manifest_digest: str


class ProposedAdapter(Protocol):
    identity: AdapterIdentity

    def describe_capabilities(self) -> dict[str, object]:
        """가격 중심값/보정 평균/공동수익 표본 지원 여부와 미확인 항목."""
        ...

    def forecast_one_origin(self, request: OriginRequest) -> ForecastResult:
        """향후 승인된 구현의 계약. 여러 origin을 받는 API는 제공하지 않는다."""
        ...
