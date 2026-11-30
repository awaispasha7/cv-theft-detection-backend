from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import JSON, BigInteger, Column, Integer, MetaData, String, Table, create_engine


@dataclass(frozen=True)
class Db:
    engine: Any
    metadata: MetaData
    events: Table
    ledger: Table


def create_db(postgres_dsn: str) -> Db:
    engine = create_engine(
        postgres_dsn,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 1} if postgres_dsn.startswith("postgres") else {},
    )
    metadata = MetaData()

    events = Table(
        "events",
        metadata,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("ts_ms", BigInteger, nullable=False, index=True),  # epoch ms overflows 32-bit Integer
        Column("camera_id", String(128), nullable=False, index=True),
        Column("type", String(128), nullable=False, index=True),
        Column("subject_id", String(128), nullable=True, index=True),
        Column("payload", JSON, nullable=False),
    )

    ledger = Table(
        "ledger",
        metadata,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("ts_ms", BigInteger, nullable=False, index=True),  # epoch ms overflows 32-bit Integer
        Column("person_id", String(128), nullable=False, index=True),
        Column("action", String(64), nullable=False),  # add/remove/update
        Column("item", String(128), nullable=False),
        Column("qty", Integer, nullable=False, default=1),
        Column("meta", JSON, nullable=False),
    )

    metadata.create_all(engine)
    return Db(engine=engine, metadata=metadata, events=events, ledger=ledger)


