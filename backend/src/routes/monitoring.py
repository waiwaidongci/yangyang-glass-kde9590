from fastapi import APIRouter
from fastapi.responses import Response

from src.controllers.dependencies import Actor, Db, Writer
from src.schemas.sealed import MonitoringInfo, SealedCreate, SealedInfo
from src.services import sealed
from src.services.runs import get_run
from src.utils.csv_files import write_rows

router = APIRouter(prefix='/runs')


MONITORING_COLUMNS = {
    'session_no': '场次号', 'n': '封账测件数', 'outside': '超差数', 'outside_pct': '本场超差（%）',
    'over_majority': '超差过半', 'included': '计入累计', 'cumulative_n': '累计测件数',
    'cumulative_outside': '累计超差数', 'cumulative_pct': '累计超差（%）', 'predicted_pct': '按此前场次预计本场（%）',
    'log_e': '累计对数 e 值', 'crossed': '已越线',
}


def _monitoring_csv(payload):
    rows = [
        {
            MONITORING_COLUMNS.get(key, key): ('是' if value is True else '否' if value is False else '' if value is None else value)
            for key, value in item.items()
        }
        for item in payload['sessions']
    ]
    return Response(
        write_rows(list(MONITORING_COLUMNS.values()), rows), media_type='text/csv',
        headers={'Content-Disposition': f'attachment; filename="run-{payload["run_id"]}-monitoring.csv"'},
    )


@router.get('/{run_id}/monitoring', response_model=MonitoringInfo)
def monitoring(run_id: int, session: Db, actor: Actor):
    get_run(session, run_id, actor)
    return sealed.monitoring(session, run_id)


@router.get('/{run_id}/monitoring/export')
def monitoring_export(run_id: int, session: Db, actor: Actor):
    get_run(session, run_id, actor)
    return _monitoring_csv(sealed.monitoring(session, run_id))


@router.post('/{run_id}/sealed', response_model=SealedInfo)
def register_sealed(run_id: int, payload: SealedCreate, session: Db, actor: Writer):
    record, created = sealed.register(session, run_id, payload, actor)
    return {**sealed.record_info(record), 'created': created}
