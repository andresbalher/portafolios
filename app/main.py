from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app.optimizer import InputError, optimize, parse_returns

MAX_FILE_BYTES = 20 * 1024 * 1024

app = FastAPI(
    title="Portfolio Optimization Service",
    description="Estima el portafolio de máximo retorno esperado dado un tope de volatilidad y de peso por activo.",
    version="1.0.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/optimize-portfolio")
async def optimize_portfolio(
    file: UploadFile = File(..., description="CSV de retornos diarios (header = tickers)"),
    risk_level: float = Form(..., description="Volatilidad anualizada máxima, ej. 0.15 = 15%"),
    max_weight: float = Form(..., description="Peso máximo por activo, en (0, 1]"),
) -> dict:
    content = await file.read(MAX_FILE_BYTES + 1)
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="El archivo excede 20 MB.")
    try:
        returns = parse_returns(content)
        result = optimize(returns, risk_level, max_weight)
    except InputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "optimal_portfolio": result.weights,
        "metrics": {
            "expected_annual_return": round(result.annual_return, 6),
            "annual_volatility": round(result.annual_volatility, 6),
            "assets_in_universe": len(returns.columns),
            "observations": len(returns),
        },
    }
