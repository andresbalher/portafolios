"""Optimización de portafolios: media-varianza (Markowitz) con covarianza Ledoit-Wolf.

Problema (long-only, completamente invertido):

    max_w   mu' w
    s.a.    sqrt(w' Sigma w) <= risk_level / sqrt(252)     (volatilidad diaria máxima)
            sum(w) = 1
            0 <= w_i <= max_weight
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd

TRADING_DAYS = 252
MIN_OBSERVATIONS = 30
MAX_MISSING_RATIO = 0.10
MIN_REPORTED_WEIGHT = 1e-4


class InputError(ValueError):
    """Entrada inválida o problema sin solución. Se traduce a HTTP 422."""


@dataclass
class Result:
    weights: dict[str, float]
    annual_return: float
    annual_volatility: float


def parse_returns(content: bytes) -> pd.DataFrame:
    """Lee el CSV: header = tickers, una fila por fecha, retornos diarios en decimales.

    Si la primera columna es una fecha (o se llama date/fecha) se usa como índice
    y se ignora; si no, todas las columnas se tratan como tickers.
    """
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:  # noqa: BLE001
        raise InputError(f"No se pudo leer el CSV: {exc}") from exc

    if df.empty or df.shape[1] < 1:
        raise InputError("El CSV está vacío.")

    first = df.columns[0]
    looks_like_date = str(first).strip().lower() in {"date", "fecha", "dia", "día", "index", ""} or str(
        first
    ).startswith("Unnamed")
    if not looks_like_date and df[first].dtype == object:
        parsed = pd.to_datetime(df[first], errors="coerce")
        looks_like_date = parsed.notna().mean() > 0.9
    if looks_like_date:
        df = df.drop(columns=[first])

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(axis=1, how="all")
    if df.shape[1] == 0:
        raise InputError("El CSV no contiene columnas numéricas de retornos.")

    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise InputError("El CSV tiene tickers duplicados en el header.")

    # Quita activos con demasiados datos faltantes y luego filas incompletas.
    keep = df.columns[df.isna().mean() <= MAX_MISSING_RATIO]
    df = df[keep].dropna(axis=0, how="any")
    if df.shape[1] == 0:
        raise InputError("Todos los activos tienen más de 10% de datos faltantes.")
    if len(df) < MIN_OBSERVATIONS:
        raise InputError(f"Se necesitan al menos {MIN_OBSERVATIONS} observaciones; hay {len(df)}.")
    if not np.isfinite(df.to_numpy()).all():
        raise InputError("El CSV contiene valores infinitos.")
    return df


def ledoit_wolf(returns: np.ndarray) -> np.ndarray:
    """Covarianza con shrinkage hacia mu*I (Ledoit & Wolf, 2004)."""
    t, n = returns.shape
    x = returns - returns.mean(axis=0)
    sample = x.T @ x / t
    mu = np.trace(sample) / n
    d2 = np.sum((sample - mu * np.eye(n)) ** 2) / n
    b2 = sum(np.sum((np.outer(r, r) - sample) ** 2) for r in x) / (t**2 * n)
    b2 = min(b2, d2)
    shrink = b2 / d2 if d2 > 0 else 0.0
    return shrink * mu * np.eye(n) + (1 - shrink) * sample


def _psd_factor(cov: np.ndarray) -> np.ndarray:
    """Factor L con cov = L L' (tolerante a pequeños autovalores negativos)."""
    vals, vecs = np.linalg.eigh((cov + cov.T) / 2)
    vals = np.clip(vals, 0.0, None)
    return vecs * np.sqrt(vals)


def optimize(df: pd.DataFrame, risk_level: float, max_weight: float) -> Result:
    if not np.isfinite(risk_level) or risk_level <= 0:
        raise InputError("risk_level debe ser > 0 (volatilidad anualizada máxima, ej. 0.15 = 15%).")
    if not np.isfinite(max_weight) or not 0 < max_weight <= 1:
        raise InputError("max_weight debe estar en (0, 1].")

    tickers = list(df.columns)
    n = len(tickers)
    if max_weight * n < 1 - 1e-9:
        raise InputError(
            f"max_weight={max_weight} es infactible con {n} activos: se necesita max_weight >= {1 / n:.4f}."
        )

    r = df.to_numpy(dtype=float)
    mu = r.mean(axis=0)
    cov = ledoit_wolf(r)
    factor = _psd_factor(cov)
    daily_cap = risk_level / np.sqrt(TRADING_DAYS)

    w = cp.Variable(n)
    bounds = [cp.sum(w) == 1, w >= 0, w <= max_weight]

    # Volatilidad mínima alcanzable: sirve para validar factibilidad y reportar el error.
    min_vol_problem = cp.Problem(cp.Minimize(cp.sum_squares(factor.T @ w)), bounds)
    min_vol_problem.solve(solver=cp.CLARABEL)
    if min_vol_problem.status not in ("optimal", "optimal_inaccurate"):
        raise InputError("No se encontró un portafolio factible con max_weight.")
    min_daily_vol = float(np.sqrt(max(min_vol_problem.value, 0.0)))
    if min_daily_vol > daily_cap * (1 + 1e-9):
        raise InputError(
            "risk_level es infactible: la volatilidad anual mínima alcanzable con estos datos y "
            f"max_weight es {min_daily_vol * np.sqrt(TRADING_DAYS):.4f}."
        )

    problem = cp.Problem(
        cp.Maximize(mu @ w),
        bounds + [cp.norm(factor.T @ w, 2) <= daily_cap],
    )
    problem.solve(solver=cp.CLARABEL)
    if problem.status not in ("optimal", "optimal_inaccurate") or w.value is None:
        raise InputError("El optimizador no encontró solución.")

    weights = np.clip(w.value, 0.0, max_weight)
    weights[weights < MIN_REPORTED_WEIGHT] = 0.0
    weights = weights / weights.sum()  # se descartaron pesos < 0.01%: la desviación del tope es despreciable

    port_daily_vol = float(np.sqrt(weights @ cov @ weights))
    return Result(
        weights={t: round(float(x), 6) for t, x in zip(tickers, weights) if x > 0},
        annual_return=float(mu @ weights * TRADING_DAYS),
        annual_volatility=port_daily_vol * float(np.sqrt(TRADING_DAYS)),
    )
