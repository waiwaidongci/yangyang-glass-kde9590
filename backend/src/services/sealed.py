import math

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from src.constants.workflow import Decision, RunStatus
from src.domain.measurements import DIAMETER_MAX, DIAMETER_MIN
from src.domain.monitoring import DEFAULT_ALPHA, DEFAULT_PRIOR_STRENGTH, SealedSession
from src.domain.monitoring import evaluate, sealed_from_diameters
from src.models.review import Review
from src.models.run import Run
from src.models.sealed import SealedRecord
from src.utils.time import utc_stamp


def _signed_run(session, run_id):
    """沿用已签模型的公差与估计超差率，均取自一次复核通过的计算运行。"""
    run = session.get(Run, run_id)
    review = session.get(Review, run_id)
    if run is None or run.status != RunStatus.COMPLETED or run.result is None:
        raise LookupError('找不到可用的已签运行')
    if review is None or review.decision != Decision.APPROVED:
        raise HTTPException(409, '只有复核通过的运行才可登记封账抽检')
    lower = run.settings['tolerance_lower_mm']
    upper = run.settings['tolerance_upper_mm']
    tolerance = next(table for table in run.result['tables'] if table['key'] == 'tolerance')
    baseline = tolerance['rows'][0]['outside_pct'] / 100
    return run, lower, upper, baseline


def _records(session, run_id):
    statement = select(SealedRecord).where(SealedRecord.run_id == run_id).order_by(SealedRecord.session_no)
    return list(session.scalars(statement))


def state_for(session, run_id):
    run, lower, upper, baseline = _signed_run(session, run_id)
    records = _records(session, run_id)
    state = evaluate(
        [SealedSession(record.session_no, record.n, record.outside) for record in records],
        baseline, alpha=DEFAULT_ALPHA, prior_strength=DEFAULT_PRIOR_STRENGTH,
    )
    return run, lower, upper, baseline, state


def monitoring(session, run_id):
    _, lower, upper, baseline, state = state_for(session, run_id)
    payload = state.as_dict()
    payload.update({'run_id': run_id, 'tolerance_lower_mm': lower, 'tolerance_upper_mm': upper})
    return payload


def register(session, run_id, payload, actor):
    """登记封账记录。并发补报同一场次只确认一次，其余返回既有记录。"""
    _, lower, upper, _ = _signed_run(session, run_id)
    n, outside = _sealed_totals(payload, lower, upper)
    existing = session.scalar(
        select(SealedRecord).where(SealedRecord.run_id == run_id, SealedRecord.session_no == payload.session_no)
    )
    if existing is not None:
        return existing, False
    record = SealedRecord(
        run_id=run_id, session_no=payload.session_no, n=n, outside=outside,
        created_by=actor.id, created_at=utc_stamp(),
    )
    session.add(record)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        existing = session.scalar(
            select(SealedRecord).where(SealedRecord.run_id == run_id, SealedRecord.session_no == payload.session_no)
        )
        if existing is None:
            raise
        return existing, False
    return record, True


def _sealed_totals(payload, lower, upper):
    if payload.diameters is not None:
        if payload.n is not None or payload.outside is not None:
            raise ValueError('请二选一：给出 diameters，或给出 n 与 outside')
        for value in payload.diameters:
            if not math.isfinite(value) or not DIAMETER_MIN <= value <= DIAMETER_MAX:
                raise ValueError(f'实测内口径须为 {DIAMETER_MIN:g} 至 {DIAMETER_MAX:g} mm 的有限数值')
        sealed = sealed_from_diameters(payload.session_no, payload.diameters, lower, upper)
        return sealed.n, sealed.outside
    if payload.n is None or payload.outside is None:
        raise ValueError('须同时给出 n 与 outside，或给出 diameters')
    if payload.outside > payload.n:
        raise ValueError('超差数不能超过封账测件数')
    return payload.n, payload.outside


def record_info(record):
    return {
        'run_id': record.run_id, 'session_no': record.session_no, 'n': record.n,
        'outside': record.outside, 'created_at': record.created_at,
    }
