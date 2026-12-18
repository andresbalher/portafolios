# Servicio de optimización de portafolios

API REST en Python (FastAPI) que, a partir de retornos diarios de un universo de activos, estima el portafolio de **máximo retorno esperado** sujeto a un tope de volatilidad y a un peso máximo por activo.

## Uso

```bash
curl -X POST http://<YOUR_SERVICE_URL>/optimize-portfolio \
  -H "Content-Type: multipart/form-data" \
  -F "file=@examples/returns.csv" \
  -F "risk_level=0.15" \
  -F "max_weight=0.15"
```

| Parámetro | Tipo | Descripción |
|---|---|---|
| `file` | CSV | Retornos diarios simples en decimales (0.01 = 1%). El header son los tickers y cada fila una fecha. Si la primera columna es una fecha (`date`, `fecha` o valores de fecha), se usa como índice. |
| `risk_level` | float | **Volatilidad anualizada máxima** permitida, en decimales (0.15 = 15%). |
| `max_weight` | float | Peso máximo por activo, en (0, 1]. |

Respuesta:

```json
{
  "optimal_portfolio": {"EFA": 0.15, "LQD": 0.15, "GLD": 0.15, "XLK": 0.10},
  "metrics": {
    "expected_annual_return": 0.068,
    "annual_volatility": 0.125,
    "assets_in_universe": 15,
    "observations": 750
  }
}
```

`optimal_portfolio` solo incluye activos con peso mayor a 0.01% (los pesos suman 1). `metrics` es informativo.

Errores (HTTP 422 con `detail` explicativo): CSV inválido, menos de 30 observaciones, parámetros fuera de rango, `max_weight` infactible (necesita ser ≥ 1/N) y `risk_level` infactible. En este último caso el mensaje indica la volatilidad mínima alcanzable con esos datos.

Documentación interactiva en `/docs` y chequeo de salud en `GET /health`.

## Método y por qué lo elegí

**Markowitz de media-varianza, formulado como problema convexo (SOCP):**

```
max   μᵀw
s.a.  √(wᵀΣw) ≤ risk_level / √252
      Σw = 1,  0 ≤ w ≤ max_weight
```

- **Riesgo: volatilidad.** Es la métrica más fácil de interpretar para quien llama a la API y de comunicar al cliente final ("hasta 15% de volatilidad anual"). Con `risk_level` como tope, el parámetro tiene un significado directo.
- **Criterio: maximizar el retorno esperado dado un tope de riesgo.** Es la forma natural de usar `risk_level` como entrada. El resultado es un punto de la frontera eficiente.
- **Long-only y totalmente invertido.** Es lo que se puede ofrecer a un cliente minorista y evita pesos negativos poco realistas.
- **Covarianza con shrinkage de Ledoit-Wolf** (hacia una matriz escalar). La covarianza muestral es ruidosa cuando hay muchos activos respecto de las observaciones, y el optimizador tiende a explotar ese ruido. El shrinkage estabiliza la solución sin hiperparámetros.
- **Solver convexo (CVXPY + Clarabel).** El problema es convexo, así que la solución es global y determinista, y resuelve 300 activos × 1.500 días en ~1 s.

Por qué no otros modelos: CVaR (Uryasev) captura mejor las colas pero necesita muchos más escenarios y variables; Black-Litterman requiere views y pesos de mercado que no vienen en el input. Ambos se pueden agregar como `method` opcional sin cambiar el contrato.

### Limitaciones conocidas

- El retorno esperado es el **promedio histórico**, que es un estimador muy ruidoso. Por eso el tope `max_weight` es importante: limita la concentración en los activos que "ganaron" por azar.
- Supone retornos simples diarios y 252 días de trading al año.
- Activos con más de 10% de datos faltantes se descartan; luego se eliminan las filas incompletas.
- No hay costos de transacción ni restricciones de rebalanceo.

## Correr localmente

```bash
pip install -r requirements-dev.txt
pytest                                  # 11 tests
uvicorn app.main:app --reload           # http://localhost:8000/docs
```

Con Docker:

```bash
docker build -t portfolio-optimizer .
docker run -p 8000:8000 portfolio-optimizer
```

## Despliegue (Railway)

1. Subir el repositorio a GitHub.
2. En Railway: *New Project → Deploy from GitHub repo*. Detecta el `Dockerfile` automáticamente y expone `$PORT`.
3. En *Settings → Networking* generar un dominio público.
4. Verificar con `GET /health` y el `curl` de arriba.

## Estructura

```
app/main.py         endpoint y validación HTTP
app/optimizer.py    parseo del CSV, covarianza y optimización
tests/test_api.py   tests de contrato, restricciones y errores
examples/           returns.csv de ejemplo (datos sintéticos)
docs/ARQUITECTURA.md  arquitectura propuesta para producción
```
