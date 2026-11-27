from sqlalchemy import ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class SealedRecord(Base):
    """一个场次的封账抽检结果；同一运单场次只确认一次。"""

    __tablename__ = 'sealed_records'
    __table_args__ = (UniqueConstraint('run_id', 'session_no', name='uq_sealed_run_session'),)

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey('analysis_runs.id'), index=True)
    session_no: Mapped[int] = mapped_column(Integer)
    n: Mapped[int] = mapped_column(Integer)
    outside: Mapped[int] = mapped_column(Integer)
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))
