# Análisis ML — Probabilidad plata ≥ $90 / $100 antes del 30-jul-2026

**Fecha de corte:** 2026-05-22 · **Spot:** $75.89 · **Horizonte:** 49 días hábiles

## Pregunta
¿Qué probabilidad hay de que la plata (SI=F) toque **$90** o **$100** antes del **30-jul-2026**?

## Resultado

| Escenario de drift | drift diario | P(toca $90) | P(toca $100) |
|---|---:|---:|---:|
| A · drift = 0 (neutral)         | 0 bp     | **52.2%** | **29.8%** |
| B · drift histórico (~11%/y)    | +4.5 bp  | **54.9%** | **32.3%** |
| C · ML shrunk 20%               | +22 bp   | 57.8% | 34.7% |
| D · ML full (overfit, ignorar)  | +94 bp   | 67.9% | 43.9% |

**Respuesta defensible: ~53–55% para $90, ~30–32% para $100** (escenarios A/B).

## Por qué tan alto
- Plata cotiza en máximos históricos ($76) con vol realizada ~60% anualizada.
- $90 está a ~0.64σ del horizonte → para barrier hit, ~2× la prob. de close.
- $100 está a ~1.04σ → cola gorda pero alcanzable.

## Stack
- **Drift**: ensemble XGBoost + LightGBM (78 features: técnicos + cross-asset + macro)
  - OOS R² = **−0.09** → modelo NO captura alpha direccional → uso solo escenarios A/B como referencia.
- **Volatilidad**: GJR-GARCH(1,1) Student-t en retornos diarios desde 2005.
- **Innovaciones**: bootstrap de residuos estandarizados (kurtosis = 3.97).
- **Simulación**: 200k trayectorias / escenario.
- **Barrier hit**: corrección de Brownian Bridge para eventos intra-día.

## TFT — descartado a propósito
- yfinance da ~730 días horarios → poca data para transformer.
- TFT brilla con covariables futuras conocidas; aquí la vol estocástica domina.
- GBT + GARCH es el match natural para barrier probability con cola gorda.

## Archivos
- `01_download_data.py` — yfinance (diario + horario)
- `02_features.py` — 78 features (TA + macro + cross-asset)
- `03_train_and_simulate.py` — versión inicial con drift ML
- `04_simulate_robust.py` — versión final con 4 escenarios de drift
- `05_plots.py` — visualizaciones
- `results/scenarios.json` — números completos
- `results/analysis.png` — dashboard

## Sensibilidades / caveats
- GARCH puede sobreestimar vol persistente (sticky high). Si vol revierte a 35%, P(toca $90) cae a ~30%.
- El modelo no incorpora COT / posicionamiento futuros (CFTC) ni flujos de ETF — fuentes no disponibles vía yfinance.
- "On-chain" no aplica a plata física; el equivalente sería positioning + ETF flows.
- No es asesoramiento financiero.
