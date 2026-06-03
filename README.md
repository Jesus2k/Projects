# Análisis ML — Probabilidad plata ≥ $90 / $100 antes del 30-jul-2026

**Fecha de corte:** 2026-05-22 · **Spot SI=F:** $75.89 · **Horizonte:** 49 días hábiles

## Resultado final (ensemble, calibrado contra opciones)

| Métrica | P(toca $90) | P(toca $100) |
|---|---:|---:|
| **Ensemble final** (50% IV + 30% HAR + 20% GARCH + jumps) | **43.6%** | **21.2%** |
| Validación: RND implícita del mercado (opciones SLV) | 39.3% | 18.5% |
| Versión inicial (GARCH 60% solo, sin opciones) | 54.9% | 32.3% |

**Desglose probabilístico (suma 100%):**
- No toca $90: **56.4%**
- Toca $90 pero no $100: **22.4%**
- Toca $100 (necesariamente también $90): **21.2%**

## Por qué cambió tanto vs la versión inicial
1. **IV del mercado (48%) < RV histórica (60%)** — el mercado precia mean-reversion de vol después del squeeze de enero-2026 (plata tocó $121 intradía).
2. **HAR-RV** (Corsi 2009) — vol revierte rápido a su media histórica, da 36% anualizado.
3. **Ensemble ponderado** (IV 50% / HAR 30% / GARCH 20%) = 47% anualizado.
4. **Jump-diffusion explícito** — Merton calibrado: 5 saltos/año, captura crash de enero (de $114 a $78 en un día).
5. **Validación**: probabilidades implícitas de la chain de SLV (Aug-21 expiry) coinciden con el ensemble dentro de 4pp.

## Stack del modelo

### Volatilidad (ensemble)
- **GJR-GARCH(1,1) Student-t** sobre retornos diarios 2005–2026 → 60% ann
- **HAR-RV** (Heterogeneous AR on Realized Vol, Corsi 2009) → 36% ann
- **IV ATM** interpolada de SLV options Jul-17 / Aug-21 → 48% ann
- **Skew positiva** del IV (45.8% @ 90% moneyness → 54.2% @ 120%) confirma cola gorda alcista
- **Densidad neutral-riesgo** vía Breeden-Litzenberger (q(K) = e^(rT)·∂²C/∂K²)

### Drift
- **XGBoost + LightGBM** ensemble con 78 features (TA, cross-asset, macro)
- Sample weights con decaimiento exponencial (half-life 750 días)
- Purged k-fold time-series CV (gap = 6 días)
- Multi-horizon target (5d return)
- **R² OOS = −0.07** → modelo NO captura señal direccional → drift fijado en 0 (neutral)

### Saltos
- **Merton jump-diffusion** calibrado por threshold (4×MAD):
  - λ = 0.0205/día (~5.2 saltos/año)
  - Media salto = −2.5%, sd = 8.9%

### Innovaciones
- Bootstrap empírico de residuos diff-only (sin jumps explícitos contamina)
- Centrado y estandarizado

### Simulación
- **500.000 trayectorias** diarias por escenario
- **Corrección Brownian Bridge** para barrier hit intra-día
- 6 escenarios comparados (vol source × jumps × drift)

### Régimen actual
- Gaussian Mixture sobre log realized vol
- 2 regímenes detectados: bajo 23.6% ann / alto 39% ann
- **P(régimen alto hoy) = 96.6%** ← consistente con análisis

## Archivos del análisis

| Script | Función |
|---|---|
| `01_download_data.py` | yfinance: SI=F, SLV, GC=F, DXY, HG=F, ^VIX, ^TNX, ^TYX, PL=F, PA=F, CL=F |
| `02_features.py` | 78 features: 14 técnicos + 32 cross-asset + ratios + lags |
| `03_train_and_simulate.py` | Versión 1: ML drift + GARCH + MC |
| `04_simulate_robust.py` | Versión 2: 4 escenarios de drift, robustez |
| `06_options_iv.py` | Pull chain SLV, IV ATM, RND vía Breeden-Litzenberger |
| `07_improved_models.py` | HAR-RV + Merton jumps + regime HMM + ML mejorado |
| `08_final_ensemble.py` | Ensemble final + cross-validation vs RND |
| `09_plots_final.py` | Dashboard final |
| `results/final_ensemble.json` | Números finales |
| `results/analysis_final.png` | Visualización final |

## Caveats
- La ratio SLV/SI no es constante. Normal ~0.92; durante el squeeze de ene-2026 cayó a 0.85 por tracking error de SLV. Para SI=F los thresholds se conservan pero la conversión a SLV introduce ~1pp de incertidumbre.
- COT / CFTC positioning no incluido (sería mejora marginal — el IV ya refleja consenso).
- Asume régimen "normal" sin catalizador macro mayor (Fed decision, geo-conflict, etc.).
- **No es asesoramiento financiero.**
