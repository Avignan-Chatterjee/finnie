from __future__ import annotations
from typing import List, Dict, Any, Optional
from contextlib import asynccontextmanager

from sqlalchemy import String, Float, Integer, select, ForeignKey, UniqueConstraint
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from .config import settings


class Base(DeclarativeBase):
    pass


class PortfolioPosition(Base):
    __tablename__ = "portfolio_positions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    symbol: Mapped[str] = mapped_column(String(16), index=True)
    qty: Mapped[float] = mapped_column(Float)
    cost_basis: Mapped[float] = mapped_column(Float)
    notes: Mapped[Optional[str]] = mapped_column(String(1024), default=None)

    __table_args__ = (
        UniqueConstraint("user_id", "symbol", name="uq_user_symbol"),
    )


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))


_engine = create_async_engine(settings.database_url, echo=settings.database_echo, future=True)
_Session = async_sessionmaker(_engine, expire_on_commit=False)


async def init_db() -> None:
    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        # Lightweight migration for existing deployments: add user_id to portfolio_positions if missing
        try:
            await conn.exec_driver_sql("ALTER TABLE portfolio_positions ADD COLUMN IF NOT EXISTS user_id INTEGER")
        except Exception:
            pass
        try:
            await conn.exec_driver_sql("CREATE INDEX IF NOT EXISTS ix_portfolio_positions_user_id ON portfolio_positions (user_id)")
        except Exception:
            pass
        # Drop legacy unique constraint/index on symbol-only to allow per-user duplicates
        for stmt in [
            "ALTER TABLE portfolio_positions DROP CONSTRAINT IF EXISTS ix_portfolio_positions_symbol",
            "DROP INDEX IF EXISTS ix_portfolio_positions_symbol",
            "DROP INDEX IF EXISTS portfolio_positions_symbol_key",
        ]:
            try:
                await conn.exec_driver_sql(stmt)
            except Exception:
                pass
        # Ensure a unique constraint on (user_id, symbol)
        try:
            await conn.exec_driver_sql("CREATE UNIQUE INDEX IF NOT EXISTS uq_user_symbol ON portfolio_positions (user_id, symbol)")
        except Exception:
            pass


@asynccontextmanager
async def session_scope():
    async with _Session() as s:  # type: AsyncSession
        try:
            yield s
            await s.commit()
        except Exception:
            await s.rollback()
            raise


async def upsert_positions(user_id: int, positions: List[Dict[str, Any]]) -> int:
    """Insert or update positions by symbol. Returns count affected."""
    count = 0
    async with session_scope() as s:
        for p in positions:
            sym = (p.get("symbol") or "").upper()
            if not sym:
                continue
            qty = float(p.get("qty", 0) or 0)
            cost = float(p.get("cost_basis", 0) or 0)
            notes = p.get("notes")
            existing = (
                await s.execute(
                    select(PortfolioPosition).where(
                        PortfolioPosition.user_id == user_id,
                        PortfolioPosition.symbol == sym,
                    )
                )
            ).scalar_one_or_none()
            if existing is None:
                # Try migrating a legacy row (NULL user_id) for this symbol
                legacy = (
                    await s.execute(
                        select(PortfolioPosition).where(
                            PortfolioPosition.user_id.is_(None),
                            PortfolioPosition.symbol == sym,
                        )
                    )
                ).scalar_one_or_none()
                if legacy is not None:
                    legacy.user_id = user_id
                    legacy.qty = qty
                    legacy.cost_basis = cost
                    legacy.notes = notes
                else:
                    obj = PortfolioPosition(user_id=user_id, symbol=sym, qty=qty, cost_basis=cost, notes=notes)
                    s.add(obj)
            else:
                existing.qty = qty
                existing.cost_basis = cost
                existing.notes = notes
            count += 1
    return count


async def list_positions(user_id: int) -> List[Dict[str, Any]]:
    async with session_scope() as s:
        res = await s.execute(select(PortfolioPosition).where(PortfolioPosition.user_id == user_id))
        out: List[Dict[str, Any]] = []
        for row in res.scalars():
            out.append({
                "user_id": row.user_id,
                "symbol": row.symbol,
                "qty": row.qty,
                "cost_basis": row.cost_basis,
                "notes": row.notes,
            })
        return out


async def delete_position(user_id: int, symbol: str) -> bool:
    symbol = symbol.upper()
    async with session_scope() as s:
        res = await s.execute(select(PortfolioPosition).where(PortfolioPosition.user_id == user_id, PortfolioPosition.symbol == symbol))
        obj = res.scalar_one_or_none()
        if obj is None:
            return False
        await s.delete(obj)
        return True


async def create_user(email: str, password_hash: str) -> Dict[str, Any]:
    async with session_scope() as s:
        # Check existing
        existing = (await s.execute(select(User).where(User.email == email))).scalar_one_or_none()
        if existing is not None:
            raise ValueError("email already registered")
        u = User(email=email, password_hash=password_hash)
        s.add(u)
        await s.flush()
        return {"id": u.id, "email": u.email}


async def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    async with session_scope() as s:
        res = await s.execute(select(User).where(User.email == email))
        u = res.scalar_one_or_none()
        if not u:
            return None
        return {"id": u.id, "email": u.email, "password_hash": u.password_hash}


async def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    async with session_scope() as s:
        res = await s.execute(select(User).where(User.id == user_id))
        u = res.scalar_one_or_none()
        if not u:
            return None
        return {"id": u.id, "email": u.email}
