# Pruebas Atómicas de Feature Engineering, Poda, Tuning Multi-Familia y Stacking OOF (ML-02-atomic-ablation-fe-ensemble)

## Resumen Ejecutivo y Arquitectura

Plan de experimentación controlada y ensembling para la competencia **Home Credit Default Risk (GCI Global 2026)**, partiendo del baseline oficial validado en `ML-01`:
- **Benchmark Fijo a Superar**: `oof_roc_auc = 0.758333` (`mean_fold_roc_auc = 0.758346`, `std_fold_roc_auc = 0.003298`) sobre `data/processed/train_fe.parquet` (`171,202 × 171`) en `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, equivalente a `0.76263` en Public Leaderboard.
- **Stack Obligatorio**: 100% **Polars** (`import polars as pl`) + **NumPy** (cero `pandas`), persistencia en **Parquet** (`data/processed/`), tracking completo en **MLflow** (`sqlite:///mlflow.db`, SHA-256 + ruta + shape de cada dataset) y `0` archivos `.png` sueltos en el repositorio.
- **Estrategia de Rama Git**: Todo el plan se desarrolla sobre la rama experimental `exp/ablation-fe-ensemble` (creada desde `main`) y se consolida/mergea a `main` únicamente tras superar `0.758333` OOF ROC-AUC con todos los criterios de aceptación en verde.

### Regla de Promoción de Pruebas Atómicas
Cada bloque de Feature Engineering se evalúa de forma aislada sobre el mismo 5-Fold CV (`seed=42`) y los mismos hiperparámetros del baseline LightGBM usando `src/experiments/ablation_harness.py`:
- **Criterio `PROMOTED`**: `delta_oof_auc >= +0.0002` (+2 bps respecto a `0.758333`), **o** mejora en `std_fold_roc_auc` sin caída de OOF AUC (`delta_oof_auc >= 0.0`).
- **Criterio `REJECTED`**: Cualquier experimento que no cumpla la regla anterior se documenta en `reports/ablations/*.json` y en MLflow, pero **no** entra al dataset consolidado `v2`.

### Arquitectura de Modelamiento y Stacking (Fases 4 y 5)
- **Ensemble Oficial Base (3 Familias GBDT)**: `LightGBM` + `CatBoost` + `XGBoost`, optimizados con **25 trials de Optuna** cada uno sobre `data/processed/train_fe_v2.parquet` bajo los mismos 5 folds (`seed=42`), combinados mediante optimización OOF (Rank Averaging / Logistic Stacking / Nelder-Mead).
- **Experimento Adicional Opcional (4to Modelo Lineal)**: `LogisticRegression` / `Ridge` sobre features numéricas imputadas y escaladas (`SimpleImputer(strategy='median')` + `QuantileTransformer(output_distribution='normal')`). Se evalúa aparte contra el ensemble oficial de 3 GBDTs: si aporta lift positivo en OOF ROC-AUC, se promueve al stacking; si no mejora, se documenta como experimento descartado y `output/submission.csv` utiliza únicamente el ensemble oficial de 3 GBDTs.

## Checklist de Seguimiento
- [x] **1.1**: Creación de Rama `exp/ablation-fe-ensemble` y Harness de Ablation Atómico en Polars
- [x] **2.1**: Prueba Atómica A1 — Agregaciones por `ORGANIZATION_TYPE` y `NAME_CONTRACT_TYPE × NAME_INCOME_TYPE`
- [x] **2.2**: Prueba Atómica A2 — Divergencias `EXT_SOURCE`, `PAYMENT_RATE`, Redondeos y Poder Adquisitivo Regional
- [x] **2.3**: Prueba Atómica B1 — Imputación Predictiva OOF de `EXT_SOURCE_1/3` y Residuales
- [x] **2.4**: Prueba Atómica B2 — Features Vecinales k-NN Out-Of-Fold (`k=30, 100, 500`)
- [x] **3.1**: Consolidación `v2` (Solo Bloques Promovidos) + Prueba Atómica C1 (Poda por Gain / Null-Importance)
- [x] **4.1**: Tuning Optuna (25 trials) y Entrenamiento 5-Fold de `LightGBM` sobre `train_fe_v2.parquet`
- [x] **4.2**: Tuning Optuna (25 trials) y Entrenamiento 5-Fold de `CatBoost` sobre `train_fe_v2.parquet`
- [x] **4.3**: Tuning Optuna (25 trials) y Entrenamiento 5-Fold de `XGBoost` sobre `train_fe_v2.parquet`
- [x] **5.1**: Blending/Stacking Oficial (3 GBDTs), Experimento Adicional Modelo Lineal y `submission.csv` Final

---

## Esquema Estructurado del Plan (DAG)
```json
{
  "plan_id": "ML-02-atomic-ablation-fe-ensemble",
  "orchestrator_prompt": "Actúas como Lead ML Engineer y Orquestador DAG para el plan ML-02-atomic-ablation-fe-ensemble sobre la rama experimental `exp/ablation-fe-ensemble`. Tu misión es: (1) al iniciar la Fase 1, crear la rama `exp/ablation-fe-ensemble` desde `main` si no existe, (2) despachar cada tarea extrayendo su prompt exacto con `plan-orchestrator get-task-prompt .agents/planning/ml-02-atomic-ablation-fe-ensemble.md --task-id <ID>`, (3) ejecutar secuencialmente las Fases 1, 3 y 5, y en paralelo las Fases 2 y 4, (4) verificar en cada barrera de fase que todos los `acceptance_criteria` pasen en verde, cero uso de `pandas`, cero `.png` sueltos y trazabilidad SHA-256 en MLflow (`sqlite:///mlflow.db`), (5) actualizar estado con `plan-orchestrator update-status` y commitear por fase (`exp`, `features`, `modeling`, `eval`), y (6) al cerrar la Fase 5 con OOF ROC-AUC > 0.758333, consolidar/mergear `exp/ablation-fe-ensemble` en `main`.",
  "phases": [
    {
      "phase_id": 1,
      "execution_mode": "sequential",
      "tasks": [
        {
          "task_id": "1.1",
          "title": "Harness de Ablation Atómico en Polars y Benchmark Fijo (0.758333)",
          "goal": "Implementar en src/experiments/ablation_harness.py el evaluador determinista 5-fold LightGBM sobre Polars que compara cualquier conjunto de features candidato contra reports/baseline_metrics.json, aplicando la regla de promoción (delta_oof_auc >= +0.0002 o menor std sin caer en AUC) y registrando el resultado en MLflow y JSON.",
          "target_files": [
            "src/experiments/__init__.py",
            "src/experiments/ablation_harness.py",
            "tests/test_ablation_harness.py"
          ],
          "dependencies": [],
          "acceptance_criteria": [
            ".venv/bin/pytest tests/test_ablation_harness.py -q",
            ".venv/bin/ruff check src/experiments/ablation_harness.py tests/test_ablation_harness.py"
          ],
          "execution_prompt": "Contexto Operativo: Fase 1 (Atomic Ablation Harness) - Tarea 1.1 del plan ML-02-atomic-ablation-fe-ensemble para Home Credit Default Risk.\n\nLímite estricto de archivos (`target_files`): Solo puedes crear o modificar `src/experiments/__init__.py`, `src/experiments/ablation_harness.py` y `tests/test_ablation_harness.py`. PROHIBIDO modificar otros archivos y PROHIBIDO ejecutar `git commit`.\n\nREGLA DE STACK OBLIGATORIA: Usa **Polars** (`import polars as pl`) y **NumPy** (`import numpy as np`). NO importes ni uses `pandas`.\n\nRequerimientos de implementación en `src/experiments/ablation_harness.py`:\n1. Carga dinámica del benchmark de referencia desde `reports/baseline_metrics.json` (fallback: `oof_roc_auc=0.758333`, `std_fold_roc_auc=0.003298`).\n2. Implementa `evaluate_ablation_candidate(experiment_id: str, train_candidate: pl.DataFrame, added_features: list[str], run_name: str, baseline_metrics_path: str | Path = 'reports/baseline_metrics.json', output_json_path: str | Path | None = None, seed: int = 42, n_splits: int = 5) -> dict[str, Any]`:\n   - Valida que `train_candidate` tenga las mismas filas (`height`) y `SK_ID_CURR` / `TARGET` que `data/processed/train_fe.parquet`.\n   - Usa exactamente los mismos folds de `get_cv_splits(train_candidate, target_col='TARGET', config=CVConfig(strategy='stratified_kfold', n_splits=n_splits, random_state=seed))` y `encode_polars_for_lgbm` de `src.validation`.\n   - Entrena `lightgbm.LGBMClassifier` con exactamente los mismos hiperparámetros del baseline (`n_estimators=3000, learning_rate=0.03, num_leaves=31, max_depth=-1, subsample_for_bin=50000, colsample_bytree=0.75, subsample=0.8, subsample_freq=1, reg_alpha=1.0, reg_lambda=2.0, min_child_samples=50, n_jobs=4, importance_type='gain', verbose=-1` y `early_stopping(100, verbose=False)`).\n   - Calcula `oof_roc_auc`, `mean_fold_roc_auc`, `std_fold_roc_auc`, `fold_roc_aucs`, `delta_oof_auc = oof_roc_auc - baseline_oof_auc`, `delta_std = std_fold_roc_auc - baseline_std`, y el ranking de ganancia media (`gain`) de las `added_features` (incluyendo porcentaje del gain total capturado por las nuevas features).\n   - Aplica la regla determinista de decisión:\n     * `promoted = (delta_oof_auc >= 0.0002) or (delta_oof_auc >= 0.0 and delta_std < 0.0)`\n     * `verdict = 'PROMOTED' if promoted else 'REJECTED'`\n   - Registra parámetros, métricas (`oof_roc_auc`, `delta_oof_auc`, `delta_std`, `added_feature_count`, `added_features_gain_share`) y tag `verdict` en `init_mlflow_run(run_name=run_name)` de `src.utils.mlflow_tracking` (junto con `log_dataset_version` del parquet base si aplica).\n   - Si `output_json_path` está definido, escribe el JSON con `write_and_log_artifact`.\n3. Implementa `evaluate_slice_lift(train_df: pl.DataFrame, oof_preds: np.ndarray, slice_col: str) -> list[dict[str, Any]]` reutilizando `evaluate_predictions_by_slice` de `src.validation`.\n4. En `tests/test_ablation_harness.py`: Crea pruebas unitarias con datos sintéticos en Polars (sin depender de los 171k registros completos) que verifiquen:\n   - Cálculo exacto de `delta_oof_auc`, `delta_std` y lógica `PROMOTED` vs `REJECTED` (casos borde: `+0.0002` -> PROMOTED, `+0.0001` con peor std -> REJECTED, `+0.0000` con mejor std -> PROMOTED).\n   - Que `evaluate_ablation_candidate` ejecuta end-to-end sobre un `pl.DataFrame` sintético y genera el JSON de reporte válido.\n\nCriterios de aceptación obligatorios:\n- `.venv/bin/pytest tests/test_ablation_harness.py -q`\n- `.venv/bin/ruff check src/experiments/ablation_harness.py tests/test_ablation_harness.py`\n\nFormato de reporte final:\n1. Archivos modificados o generados.\n2. Resultado exacto de `acceptance_criteria`.\n3. Insights clave del diseño del harness de ablations.",
          "status": "completed"
        }
      ]
    },
    {
      "phase_id": 2,
      "execution_mode": "parallel",
      "tasks": [
        {
          "task_id": "2.1",
          "title": "Prueba Atómica A1: Agregaciones por ORGANIZATION_TYPE y NAME_CONTRACT_TYPE x NAME_INCOME_TYPE",
          "goal": "Construir y evaluar aisladamente las agregaciones contextuales (mean, std, diff, z-score fit exclusivamente en train) agrupadas por ORGANIZATION_TYPE y (NAME_CONTRACT_TYPE, NAME_INCOME_TYPE) usando Polars y ablation_harness.",
          "target_files": [
            "src/experiments/exp_a1_org_aggs.py",
            "reports/ablations/a1_org_aggs.json",
            "tests/test_exp_a1.py"
          ],
          "dependencies": [
            "1.1"
          ],
          "acceptance_criteria": [
            ".venv/bin/python -m src.experiments.exp_a1_org_aggs --run-name exp_a1_org_aggs",
            ".venv/bin/pytest tests/test_exp_a1.py -q",
            ".venv/bin/ruff check src/experiments/exp_a1_org_aggs.py tests/test_exp_a1.py",
            "test -s reports/ablations/a1_org_aggs.json"
          ],
          "execution_prompt": "Contexto Operativo: Fase 2 (Atomic Ablation A1) - Tarea 2.1 del plan ML-02-atomic-ablation-fe-ensemble.\n\nLímite estricto de archivos (`target_files`): Solo puedes crear o modificar `src/experiments/exp_a1_org_aggs.py`, `reports/ablations/a1_org_aggs.json` y `tests/test_exp_a1.py`. PROHIBIDO modificar otros archivos y PROHIBIDO ejecutar `git commit`.\n\nREGLA DE STACK OBLIGATORIA: Usa **Polars** (`import polars as pl`) y **NumPy**. NO importes ni uses `pandas`.\n\nRequerimientos de implementación en `src/experiments/exp_a1_org_aggs.py`:\n1. Implementa `compute_a1_features(train_df: pl.DataFrame, test_df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]`:\n   - Calcula exclusivamente sobre `train_df.group_by(...)` la media y std de `['EXT_SOURCE_MEAN', 'EXT_SOURCE_2', 'CREDIT_TO_ANNUITY_RATIO', 'AMT_INCOME_TOTAL']` para dos grupos ausentes en `src/features.py`:\n     * `ORG`: `['ORGANIZATION_TYPE']`\n     * `CONT_INC`: `['NAME_CONTRACT_TYPE', 'NAME_INCOME_TYPE']`\n   - Haz `.join(..., how='left')` sobre `train_df` y `test_df` y genera exclusivamente las nuevas columnas de diferencia y z-score: `{col}_DIFF_{grp}` (`x - group_mean`) y `{col}_ZSCORE_{grp}` (`(x - group_mean) / (group_std + 1e-6)`), además de la frecuencia normalizada del par `FREQ_CONT_INC` y `FREQ_GEN_EDU` (fit en `train_df`).\n   - Sanitiza infinitos (`is_infinite() -> None`). Retorna `(train_out, test_out, added_cols)` con exactamente las mismas columnas nuevas en train y test.\n2. En `main()` (con `--run-name` default `'exp_a1_org_aggs'`):\n   - Lee `data/processed/train_fe.parquet` y `data/processed/test_fe.parquet` con `pl.read_parquet`.\n   - Aplica `compute_a1_features`.\n   - Llama a `evaluate_ablation_candidate('A1_org_aggs', train_out, added_cols, run_name=args.run_name, output_json_path='reports/ablations/a1_org_aggs.json')`.\n3. En `tests/test_exp_a1.py`: Verifica con datos sintéticos en Polars que los estadísticos de grupo se ajustan solo en `train_df` (cero leakage de `test_df`), que `added_cols` es idéntico en train y test, y que `reports/ablations/a1_org_aggs.json` contiene `verdict` (`PROMOTED` o `REJECTED`) y `delta_oof_auc`.\n\nCriterios de aceptación obligatorios:\n- `.venv/bin/python -m src.experiments.exp_a1_org_aggs --run-name exp_a1_org_aggs`\n- `.venv/bin/pytest tests/test_exp_a1.py -q`\n- `.venv/bin/ruff check src/experiments/exp_a1_org_aggs.py tests/test_exp_a1.py`\n- `test -s reports/ablations/a1_org_aggs.json`\n\nFormato de reporte final:\n1. Archivos modificados o generados.\n2. Resultado exacto de `acceptance_criteria`.\n3. Insights clave (`oof_roc_auc`, `delta_oof_auc`, `verdict`, top nuevas features por gain).",
          "status": "completed"
        },
        {
          "task_id": "2.2",
          "title": "Prueba Atómica A2: Divergencias EXT_SOURCE, PAYMENT_RATE, Redondeos y Poder Adquisitivo Regional",
          "goal": "Construir y evaluar aisladamente las divergencias entre burós externos (EXT_SOURCE_2 - EXT_SOURCE_3, EXT_SOURCE_1 - EXT_SOURCE_2), cruces con carga financiera, PAYMENT_RATE, flags de redondeo de montos y poder adquisitivo regional en Polars.",
          "target_files": [
            "src/experiments/exp_a2_ext_div_signals.py",
            "reports/ablations/a2_ext_div_signals.json",
            "tests/test_exp_a2.py"
          ],
          "dependencies": [
            "1.1"
          ],
          "acceptance_criteria": [
            ".venv/bin/python -m src.experiments.exp_a2_ext_div_signals --run-name exp_a2_ext_div_signals",
            ".venv/bin/pytest tests/test_exp_a2.py -q",
            ".venv/bin/ruff check src/experiments/exp_a2_ext_div_signals.py tests/test_exp_a2.py",
            "test -s reports/ablations/a2_ext_div_signals.json"
          ],
          "execution_prompt": "Contexto Operativo: Fase 2 (Atomic Ablation A2) - Tarea 2.2 del plan ML-02-atomic-ablation-fe-ensemble.\n\nLímite estricto de archivos (`target_files`): Solo puedes crear o modificar `src/experiments/exp_a2_ext_div_signals.py`, `reports/ablations/a2_ext_div_signals.json` y `tests/test_exp_a2.py`. PROHIBIDO modificar otros archivos y PROHIBIDO ejecutar `git commit`.\n\nREGLA DE STACK OBLIGATORIA: Usa **Polars** (`import polars as pl`) y **NumPy**. NO importes ni uses `pandas`.\n\nRequerimientos de implementación en `src/experiments/exp_a2_ext_div_signals.py`:\n1. Implementa `compute_a2_features(train_df: pl.DataFrame, test_df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]` añadiendo estas expresiones deterministas en Polars:\n   - Divergencias entre burós externos: `EXT_DIFF_2_3 = EXT_SOURCE_2 - EXT_SOURCE_3`, `EXT_DIFF_1_2 = EXT_SOURCE_1 - EXT_SOURCE_2`, `EXT_DIFF_1_3 = EXT_SOURCE_1 - EXT_SOURCE_3`, `EXT_ABS_DIFF_2_3 = (EXT_SOURCE_2 - EXT_SOURCE_3).abs()`.\n   - Cruces con carga financiera: `EXT_MEAN_div_CREDIT_INCOME = EXT_SOURCE_MEAN / (CREDIT_TO_INCOME_RATIO + 1e-3)`, `EXT_MEAN_div_ANNUITY_INCOME = EXT_SOURCE_MEAN / (ANNUITY_TO_INCOME_RATIO + 1e-3)`.\n   - Señales de pago y redondeo: `PAYMENT_RATE = AMT_ANNUITY / AMT_CREDIT`, `CREDIT_MOD_1000_FLAG = ((AMT_CREDIT % 1000.0) == 0.0).cast(pl.Int8)`, `GOODS_MOD_1000_FLAG = ((AMT_GOODS_PRICE % 1000.0) == 0.0).cast(pl.Int8)`, `ANNUITY_MOD_100_FLAG = ((AMT_ANNUITY % 100.0) == 0.0).cast(pl.Int8)`.\n   - Poder adquisitivo regional: `REGIONAL_PURCHASING_POWER = AMT_INCOME_TOTAL * REGION_POPULATION_RELATIVE`, `CREDIT_TO_REG_POP = AMT_CREDIT * REGION_POPULATION_RELATIVE`.\n   - Sanitiza infinitos (`is_infinite() -> None`).\n2. En `main()` (con `--run-name` default `'exp_a2_ext_div_signals'`):\n   - Lee `data/processed/train_fe.parquet` y `data/processed/test_fe.parquet` con `pl.read_parquet`.\n   - Aplica `compute_a2_features` y ejecuta `evaluate_ablation_candidate('A2_ext_div_signals', train_out, added_cols, run_name=args.run_name, output_json_path='reports/ablations/a2_ext_div_signals.json')`.\n3. En `tests/test_exp_a2.py`: Verifica cálculos exactos en Polars, ausencia de infinitos y existencia/validez de `reports/ablations/a2_ext_div_signals.json`.\n\nCriterios de aceptación obligatorios:\n- `.venv/bin/python -m src.experiments.exp_a2_ext_div_signals --run-name exp_a2_ext_div_signals`\n- `.venv/bin/pytest tests/test_exp_a2.py -q`\n- `.venv/bin/ruff check src/experiments/exp_a2_ext_div_signals.py tests/test_exp_a2.py`\n- `test -s reports/ablations/a2_ext_div_signals.json`\n\nFormato de reporte final:\n1. Archivos modificados o generados.\n2. Resultado exacto de `acceptance_criteria`.\n3. Insights clave (`oof_roc_auc`, `delta_oof_auc`, `verdict`, top nuevas features por gain).",
          "status": "completed"
        },
        {
          "task_id": "2.3",
          "title": "Prueba Atómica B1: Imputación Predictiva OOF de EXT_SOURCE_1/3 y Residuales",
          "goal": "Entrenar regresores LightGBM Out-Of-Fold para predecir EXT_SOURCE_1 (69.5% nulo) y EXT_SOURCE_3 (31.9% nulo) usando exclusivamente features no-EXT_SOURCE, generar valores imputados + residuales y evaluar su lift global y en el slice EXT_SOURCE_MISSING_COUNT >= 2.",
          "target_files": [
            "src/experiments/exp_b1_ext_imputation.py",
            "reports/ablations/b1_ext_imputation.json",
            "tests/test_exp_b1.py"
          ],
          "dependencies": [
            "1.1"
          ],
          "acceptance_criteria": [
            ".venv/bin/python -m src.experiments.exp_b1_ext_imputation --run-name exp_b1_ext_imputation",
            ".venv/bin/pytest tests/test_exp_b1.py -q",
            ".venv/bin/ruff check src/experiments/exp_b1_ext_imputation.py tests/test_exp_b1.py",
            "test -s reports/ablations/b1_ext_imputation.json"
          ],
          "execution_prompt": "Contexto Operativo: Fase 2 (Atomic Ablation B1) - Tarea 2.3 del plan ML-02-atomic-ablation-fe-ensemble.\n\nLímite estricto de archivos (`target_files`): Solo puedes crear o modificar `src/experiments/exp_b1_ext_imputation.py`, `reports/ablations/b1_ext_imputation.json` y `tests/test_exp_b1.py`. PROHIBIDO modificar otros archivos y PROHIBIDO ejecutar `git commit`.\n\nREGLA DE STACK OBLIGATORIA: Usa **Polars** (`import polars as pl`) y **NumPy**. NO importes ni uses `pandas`.\n\nRequerimientos de implementación en `src/experiments/exp_b1_ext_imputation.py`:\n1. Implementa `compute_b1_features(train_df: pl.DataFrame, test_df: pl.DataFrame, n_splits: int = 5, random_state: int = 42) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]` estrictamente libre de *target leakage* y *ext-source leakage*:\n   - Selecciona como predictores únicamente columnas que NO contengan `'EXT_SOURCE'`, `'EXT_MEAN'`, `'TARGET'`, `'SK_ID_CURR'` ni columnas `'OOF_TE_'` (para evitar leakage de target en la regresión).\n   - Para cada objetivo `ext_col` en `['EXT_SOURCE_1', 'EXT_SOURCE_3']`:\n     * Usa `get_cv_splits(train_df, target_col='TARGET', config=CVConfig(strategy='stratified_kfold', n_splits=n_splits, random_state=random_state))`.\n     * En cada fold, entrena `lightgbm.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, colsample_bytree=0.8, subsample=0.8, random_state=random_state + fold, n_jobs=4, verbose=-1)` únicamente sobre las filas de `train_idx` donde `ext_col` NO es nulo.\n     * Predice Out-Of-Fold sobre `val_idx` y acumula las predicciones sobre `test_df` promediadas entre los 5 folds.\n     * Crea: `{ext_col}_OOF_HAT` (predicción continua en `[0, 1]`), `{ext_col}_IMPUTED` (valor real si no es nulo, si no `{ext_col}_OOF_HAT`), y `{ext_col}_RESIDUAL` (`ext_col - {ext_col}_OOF_HAT`, `null` si `ext_col` falta).\n   - Añade `EXT_SOURCE_IMPUTED_MEAN = pl.mean_horizontal('EXT_SOURCE_1_IMPUTED', 'EXT_SOURCE_2', 'EXT_SOURCE_3_IMPUTED')`.\n2. En `main()` (con `--run-name` default `'exp_b1_ext_imputation'`):\n   - Lee `data/processed/train_fe.parquet` y `data/processed/test_fe.parquet`, ejecuta `compute_b1_features`, evalúa con `evaluate_ablation_candidate('B1_ext_imputation', train_out, added_cols, run_name=args.run_name, output_json_path='reports/ablations/b1_ext_imputation.json')`.\n   - Adicionalmente, reporta el lift en el slice `EXT_SOURCE_MISSING_COUNT == 2` usando `evaluate_slice_lift`.\n3. En `tests/test_exp_b1.py`: Verifica sobre un dataset sintético en Polars que los predictores excluyen `EXT_SOURCE_*` y `OOF_TE_*`, que `{ext_col}_IMPUTED` no tiene nulos, y que `reports/ablations/b1_ext_imputation.json` es válido.\n\nCriterios de aceptación obligatorios:\n- `.venv/bin/python -m src.experiments.exp_b1_ext_imputation --run-name exp_b1_ext_imputation`\n- `.venv/bin/pytest tests/test_exp_b1.py -q`\n- `.venv/bin/ruff check src/experiments/exp_b1_ext_imputation.py tests/test_exp_b1.py`\n- `test -s reports/ablations/b1_ext_imputation.json`\n\nFormato de reporte final:\n1. Archivos modificados o generados.\n2. Resultado exacto de `acceptance_criteria`.\n3. Insights clave (`oof_roc_auc`, `delta_oof_auc`, `verdict`, lift en `EXT_SOURCE_MISSING_COUNT == 2`).",
          "status": "completed"
        },
        {
          "task_id": "2.4",
          "title": "Prueba Atómica B2: Features Vecinales k-NN Out-Of-Fold (k=30, 100, 500)",
          "goal": "Calcular Out-Of-Fold en Polars/Scikit-learn la tasa media de TARGET y distancia media a los k vecinos más cercanos (k=30, 100, 500) en el espacio normalizado de burós y capacidad financiera, y evaluar su lift aislado en el 5-Fold CV.",
          "target_files": [
            "src/experiments/exp_b2_knn_oof.py",
            "reports/ablations/b2_knn_oof.json",
            "tests/test_exp_b2.py"
          ],
          "dependencies": [
            "1.1"
          ],
          "acceptance_criteria": [
            ".venv/bin/python -m src.experiments.exp_b2_knn_oof --run-name exp_b2_knn_oof",
            ".venv/bin/pytest tests/test_exp_b2.py -q",
            ".venv/bin/ruff check src/experiments/exp_b2_knn_oof.py tests/test_exp_b2.py",
            "test -s reports/ablations/b2_knn_oof.json"
          ],
          "execution_prompt": "Contexto Operativo: Fase 2 (Atomic Ablation B2) - Tarea 2.4 del plan ML-02-atomic-ablation-fe-ensemble.\n\nLímite estricto de archivos (`target_files`): Solo puedes crear o modificar `src/experiments/exp_b2_knn_oof.py`, `reports/ablations/b2_knn_oof.json` y `tests/test_exp_b2.py`. PROHIBIDO modificar otros archivos y PROHIBIDO ejecutar `git commit`.\n\nREGLA DE STACK OBLIGATORIA: Usa **Polars** (`import polars as pl`) y **NumPy** / `sklearn.neighbors.NearestNeighbors`. NO importes ni uses `pandas`.\n\nRequerimientos de implementación en `src/experiments/exp_b2_knn_oof.py`:\n1. Implementa `compute_b2_features(train_df: pl.DataFrame, test_df: pl.DataFrame, ks: tuple[int, ...] = (30, 100, 500), n_splits: int = 5, random_state: int = 42) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]` estrictamente libre de *data leakage*:\n   - Espacio métrico de 7 dimensiones clave: `['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3', 'EXT_SOURCE_MEAN', 'AGE_YEARS', 'CREDIT_TO_ANNUITY_RATIO', 'CREDIT_TO_GOODS_RATIO']`.\n   - Dentro de cada fold de `get_cv_splits(train_df, target_col='TARGET', ...)`:\n     * Imputa nulos con la mediana de `train_idx` y estandariza (`StandardScaler` ajustado exclusivamente en `train_idx`).\n     * Ajusta `NearestNeighbors(n_neighbors=max(ks), metric='euclidean', n_jobs=4)` sobre `train_idx`.\n     * Consulta los vecinos de `val_idx` y calcula para cada `k` en `ks`: `KNN_TARGET_MEAN_K{k}` (promedio del `TARGET` de los `k` vecinos más cercanos en `train_idx`) y `KNN_DIST_MEAN_K{k}` (distancia euclidiana media a los `k` vecinos).\n   - Para `test_df`: ajusta mediana, `StandardScaler` y `NearestNeighbors` sobre el `train_df` completo y consulta los `k` vecinos.\n2. En `main()` (con `--run-name` default `'exp_b2_knn_oof'`):\n   - Lee `data/processed/train_fe.parquet` y `data/processed/test_fe.parquet`, ejecuta `compute_b2_features` y evalúa con `evaluate_ablation_candidate('B2_knn_oof', train_out, added_cols, run_name=args.run_name, output_json_path='reports/ablations/b2_knn_oof.json')`.\n3. En `tests/test_exp_b2.py`: Verifica en Polars con un dataset sintético (`ks=(3, 5)`) que no hay self-leakage (el vecino más cercano en OOF nunca proviene de `val_idx`), que los valores están en rango `[0, 1]` para `KNN_TARGET_MEAN_K*` y que `reports/ablations/b2_knn_oof.json` es válido.\n\nCriterios de aceptación obligatorios:\n- `.venv/bin/python -m src.experiments.exp_b2_knn_oof --run-name exp_b2_knn_oof`\n- `.venv/bin/pytest tests/test_exp_b2.py -q`\n- `.venv/bin/ruff check src/experiments/exp_b2_knn_oof.py tests/test_exp_b2.py`\n- `test -s reports/ablations/b2_knn_oof.json`\n\nFormato de reporte final:\n1. Archivos modificados o generados.\n2. Resultado exacto de `acceptance_criteria`.\n3. Insights clave (`oof_roc_auc`, `delta_oof_auc`, `verdict`, tiempo de cómputo y contribución de `KNN_TARGET_MEAN_K*`).",
          "status": "completed"
        }
      ]
    },
    {
      "phase_id": 3,
      "execution_mode": "sequential",
      "tasks": [
        {
          "task_id": "3.1",
          "title": "Consolidación de Features v2 (Solo Bloques Promovidos) + Prueba Atómica C1 (Poda por Gain OOF)",
          "goal": "Integrar exclusivamente los bloques de Fase 2 con verdict PROMOTED en reports/ablations/*.json, ejecutar la prueba atómica C1 de poda de ruido/baja importancia, persistir data/processed/train_fe_v2.parquet y data/processed/test_fe_v2.parquet con hashes SHA-256 en MLflow y generar reports/fe_v2_summary.md.",
          "target_files": [
            "src/features_v2.py",
            "reports/fe_v2_summary.md",
            "tests/test_features_v2.py"
          ],
          "dependencies": [
            "2.1",
            "2.2",
            "2.3",
            "2.4"
          ],
          "acceptance_criteria": [
            ".venv/bin/python -m src.features_v2 --run-name fe_v2_consolidated",
            ".venv/bin/pytest tests/test_features_v2.py -q",
            ".venv/bin/ruff check src/features_v2.py tests/test_features_v2.py",
            "test -s data/processed/train_fe_v2.parquet",
            "test -s data/processed/test_fe_v2.parquet",
            "test -s reports/fe_v2_summary.md",
            "test -z \"$(find . -maxdepth 2 -name '*.png')\""
          ],
          "execution_prompt": "Contexto Operativo: Fase 3 (Consolidation & Feature Pruning C1) - Tarea 3.1 del plan ML-02-atomic-ablation-fe-ensemble.\n\nLímite estricto de archivos (`target_files`): Solo puedes crear o modificar `src/features_v2.py`, `reports/fe_v2_summary.md` y `tests/test_features_v2.py` (además de generar `data/processed/train_fe_v2.parquet` y `data/processed/test_fe_v2.parquet`). PROHIBIDO modificar otros archivos de código y PROHIBIDO ejecutar `git commit`.\n\nREGLA DE STACK OBLIGATORIA: Usa **Polars** (`import polars as pl`) y **NumPy**. NO importes ni uses `pandas`.\n\nRequerimientos de implementación en `src/features_v2.py`:\n1. Lee los resultados `reports/ablations/a1_org_aggs.json`, `a2_ext_div_signals.json`, `b1_ext_imputation.json` y `b2_knn_oof.json`.\n2. Partiendo de `data/processed/train_fe.parquet` y `data/processed/test_fe.parquet`, ejecuta **únicamente** los generadores `compute_*_features` cuyo reporte JSON tenga `verdict == 'PROMOTED'`.\n3. Evalúa el dataset consolidado sin podar (`train_v2_unpruned`) con `evaluate_ablation_candidate` (registrando su `unpruned_oof_auc`).\n4. **Prueba Atómica C1 (Poda de Features)**:\n   - Calcula la importancia media (`gain`) OOF en los 5 folds y elimina columnas con ganancia nula o en la cola inferior de ruido (prueba umbrales de poda conservadores, ej. `gain == 0` o bottom `10%` de features no originales).\n   - Evalúa `train_v2_pruned` con `evaluate_ablation_candidate`: si la poda mejora o iguala `unpruned_oof_auc` con menor `std_fold_roc_auc`, adopta `train_v2_pruned` / `test_v2_pruned`; de lo contrario conserva `train_v2_unpruned` / `test_v2_unpruned` y documenta el resultado de C1.\n5. Dentro de `init_mlflow_run(run_name=args.run_name)`:\n   - Persiste `data/processed/train_fe_v2.parquet` y `data/processed/test_fe_v2.parquet` y registra sus hashes SHA-256, rutas y shapes con `log_dataset_version`.\n   - Genera 1 gráfico comparativo de los ablations (`01_ablation_waterfall_oof_auc.png`) vía `log_figures_as_artifacts` (`0` `.png` sueltos).\n   - Escribe `reports/fe_v2_summary.md` con `write_and_log_artifact` incluyendo la tabla completa de las 5 pruebas atómicas (`A1`, `A2`, `B1`, `B2`, `C1`), hashes SHA-256 de `*_v2.parquet` y el ROC-AUC consolidado.\n6. En `tests/test_features_v2.py`: Verifica que `data/processed/train_fe_v2.parquet` (`171,202` filas) y `data/processed/test_fe_v2.parquet` (`61,500` filas) tienen columnas alineadas salvo `TARGET`, cero infinitos y cero `.png` sueltos.\n\nCriterios de aceptación obligatorios:\n- `.venv/bin/python -m src.features_v2 --run-name fe_v2_consolidated`\n- `.venv/bin/pytest tests/test_features_v2.py -q`\n- `.venv/bin/ruff check src/features_v2.py tests/test_features_v2.py`\n- `test -s data/processed/train_fe_v2.parquet`\n- `test -s data/processed/test_fe_v2.parquet`\n- `test -s reports/fe_v2_summary.md`\n- `test -z \"$(find . -maxdepth 2 -name '*.png')\"`\n\nFormato de reporte final:\n1. Archivos modificados o generados.\n2. Resultado exacto de `acceptance_criteria`.\n3. Insights clave (qué ablations fueron PROMOTED vs REJECTED, efecto de la poda C1, shape y SHA-256 de `train_fe_v2.parquet`, y nuevo OOF ROC-AUC consolidado).",
          "status": "completed"
        }
      ]
    },
    {
      "phase_id": 4,
      "execution_mode": "parallel",
      "tasks": [
        {
          "task_id": "4.1",
          "title": "Tuning Optuna (25 trials) y Entrenamiento 5-Fold de LightGBM sobre train_fe_v2.parquet",
          "goal": "Optimizar LightGBM mediante 25 trials de Optuna sobre el 5-Fold CV de train_fe_v2.parquet, entrenar los 5 folds finales con el mejor set de hiperparámetros, guardar output/oof_lgbm_optuna.parquet y output/test_lgbm_optuna.parquet y registrar métricas en MLflow.",
          "target_files": [
            "src/models/__init__.py",
            "src/models/train_lgbm_optuna.py",
            "reports/models/lgbm_optuna.json",
            "tests/test_models_lgbm.py"
          ],
          "dependencies": [
            "3.1"
          ],
          "acceptance_criteria": [
            ".venv/bin/python -m src.models.train_lgbm_optuna --run-name lgbm_optuna_v2 --n-trials 25",
            ".venv/bin/pytest tests/test_models_lgbm.py -q",
            ".venv/bin/ruff check src/models/train_lgbm_optuna.py tests/test_models_lgbm.py",
            "test -s output/oof_lgbm_optuna.parquet",
            "test -s output/test_lgbm_optuna.parquet",
            "test -s reports/models/lgbm_optuna.json"
          ],
          "execution_prompt": "Contexto Operativo: Fase 4 (Multi-Family Model Tuning - LightGBM) - Tarea 4.1 del plan ML-02-atomic-ablation-fe-ensemble.\n\nLímite estricto de archivos (`target_files`): Solo puedes crear o modificar `src/models/__init__.py`, `src/models/train_lgbm_optuna.py`, `reports/models/lgbm_optuna.json` y `tests/test_models_lgbm.py` (además de generar `output/oof_lgbm_optuna.parquet` y `output/test_lgbm_optuna.parquet`). PROHIBIDO modificar otros archivos y PROHIBIDO ejecutar `git commit`.\n\nREGLA DE STACK OBLIGATORIA: Usa **Polars** (`import polars as pl`) y **NumPy**. NO importes ni uses `pandas`.\n\nRequerimientos de implementación:\n1. Carga `data/processed/train_fe_v2.parquet` y `data/processed/test_fe_v2.parquet` con `pl.read_parquet` y usa `get_cv_splits` (`StratifiedKFold`, `n_splits=5`, `random_state=42`) + `encode_polars_for_lgbm`.\n2. Ejecuta `optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))` con `--n-trials` (default `25`) optimizando `num_leaves`, `min_child_samples`, `colsample_bytree`, `subsample`, `reg_alpha`, `reg_lambda`, `max_bin` y `learning_rate` (fijo o entre `0.02` y `0.04` con `early_stopping(100)` en CV). Para mantener un tiempo de cómputo ágil en tuning, puedes evaluar los 5 folds con `learning_rate=0.05` durante Optuna y re-entrenar el modelo ganador con `learning_rate=0.02` (`n_estimators=4000`, `early_stopping=150`).\n3. Dentro de `init_mlflow_run`: registra SHA-256 de `train_fe_v2.parquet`/`test_fe_v2.parquet`, mejores hiperparámetros, `oof_roc_auc`, `fold_roc_aucs`, guarda `output/oof_lgbm_optuna.parquet` (`SK_ID_CURR, TARGET, pred_lgbm`) y `output/test_lgbm_optuna.parquet` (`SK_ID_CURR, pred_lgbm`), y escribe `reports/models/lgbm_optuna.json`.\n4. En `tests/test_models_lgbm.py`: Valida que los parquets OOF (`171,202` filas) y Test (`61,500` filas) existen, no tienen nulos y sus probabilidades están en `(0, 1)`.\n\nCriterios de aceptación obligatorios:\n- `.venv/bin/python -m src.models.train_lgbm_optuna --run-name lgbm_optuna_v2 --n-trials 25`\n- `.venv/bin/pytest tests/test_models_lgbm.py -q`\n- `.venv/bin/ruff check src/models/train_lgbm_optuna.py tests/test_models_lgbm.py`\n- `test -s output/oof_lgbm_optuna.parquet`\n- `test -s output/test_lgbm_optuna.parquet`\n- `test -s reports/models/lgbm_optuna.json`\n\nFormato de reporte final:\n1. Archivos modificados o generados.\n2. Resultado exacto de `acceptance_criteria`.\n3. Insights clave (`oof_roc_auc` vs baseline `0.758333`, mejores hiperparámetros hallados).",
          "status": "completed"
        },
        {
          "task_id": "4.2",
          "title": "Tuning Optuna (25 trials) y Entrenamiento 5-Fold de CatBoost sobre train_fe_v2.parquet",
          "goal": "Optimizar CatBoostClassifier mediante 25 trials de Optuna sobre el 5-Fold CV de train_fe_v2.parquet aprovechando sus árboles simétricos y manejo nativo de categóricas, guardar output/oof_catboost_optuna.parquet y output/test_catboost_optuna.parquet y registrar en MLflow.",
          "target_files": [
            "src/models/train_catboost_optuna.py",
            "reports/models/catboost_optuna.json",
            "tests/test_models_catboost.py"
          ],
          "dependencies": [
            "3.1"
          ],
          "acceptance_criteria": [
            ".venv/bin/python -m src.models.train_catboost_optuna --run-name catboost_optuna_v2 --n-trials 25",
            ".venv/bin/pytest tests/test_models_catboost.py -q",
            ".venv/bin/ruff check src/models/train_catboost_optuna.py tests/test_models_catboost.py",
            "test -s output/oof_catboost_optuna.parquet",
            "test -s output/test_catboost_optuna.parquet",
            "test -s reports/models/catboost_optuna.json"
          ],
          "execution_prompt": "Contexto Operativo: Fase 4 (Multi-Family Model Tuning - CatBoost) - Tarea 4.2 del plan ML-02-atomic-ablation-fe-ensemble.\n\nLímite estricto de archivos (`target_files`): Solo puedes crear o modificar `src/models/train_catboost_optuna.py`, `reports/models/catboost_optuna.json` y `tests/test_models_catboost.py` (además de generar `output/oof_catboost_optuna.parquet` y `output/test_catboost_optuna.parquet`). PROHIBIDO modificar `src/models/__init__.py` u otros archivos y PROHIBIDO ejecutar `git commit`.\n\nREGLA DE STACK OBLIGATORIA: Usa **Polars** (`import polars as pl`) y **NumPy**. NO importes ni uses `pandas`.\n\nRequerimientos de implementación:\n1. Carga `data/processed/train_fe_v2.parquet` y `data/processed/test_fe_v2.parquet` con `pl.read_parquet` y usa exactamente los mismos 5 folds (`get_cv_splits` con `seed=42`).\n2. Prepara las matrices NumPy + columnas categóricas (`pl.String`/`pl.Utf8`/`pl.Categorical` convertidas a `str` con `'__MISSING__'` para nulos, o índices enteros usando `Pool(X, y, cat_features=...)` de `catboost`).\n3. Ejecuta `optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))` con `--n-trials` (default `25`) optimizando `depth` (`4..8`), `l2_leaf_reg` (`1.0..15.0`), `random_strength` (`0.1..5.0`), `bagging_temperature` (`0.0..2.0`) y `rsm` (`0.6..1.0`). Durante Optuna puedes evaluar con `iterations=1200, learning_rate=0.06, early_stopping_rounds=80` (y/o 3 folds representativos o 5 folds según presupuesto de tiempo) y luego entrenar el modelo final sobre los **5 folds completos** con `iterations=3500, learning_rate=0.03, early_stopping_rounds=120, eval_metric='AUC', thread_count=4`.\n4. Dentro de `init_mlflow_run`: registra SHA-256 de `train_fe_v2.parquet`/`test_fe_v2.parquet`, mejores hiperparámetros, `oof_roc_auc`, `fold_roc_aucs`, guarda `output/oof_catboost_optuna.parquet` (`SK_ID_CURR, TARGET, pred_catboost`) y `output/test_catboost_optuna.parquet` (`SK_ID_CURR, pred_catboost`), y escribe `reports/models/catboost_optuna.json`.\n5. En `tests/test_models_catboost.py`: Valida que los parquets OOF (`171,202` filas) y Test (`61,500` filas) existen, no tienen nulos y sus probabilidades están en `(0, 1)`.\n\nCriterios de aceptación obligatorios:\n- `.venv/bin/python -m src.models.train_catboost_optuna --run-name catboost_optuna_v2 --n-trials 25`\n- `.venv/bin/pytest tests/test_models_catboost.py -q`\n- `.venv/bin/ruff check src/models/train_catboost_optuna.py tests/test_models_catboost.py`\n- `test -s output/oof_catboost_optuna.parquet`\n- `test -s output/test_catboost_optuna.parquet`\n- `test -s reports/models/catboost_optuna.json`\n\nFormato de reporte final:\n1. Archivos modificados o generados.\n2. Resultado exacto de `acceptance_criteria`.\n3. Insights clave (`oof_roc_auc` de CatBoost, mejores hiperparámetros, complementariedad esperada con LightGBM).",
          "status": "completed"
        },
        {
          "task_id": "4.3",
          "title": "Tuning Optuna (25 trials) y Entrenamiento 5-Fold de XGBoost sobre train_fe_v2.parquet",
          "goal": "Optimizar XGBClassifier (tree_method='hist', enable_categorical=True o codificación determinista) mediante 25 trials de Optuna sobre el 5-Fold CV de train_fe_v2.parquet, guardar output/oof_xgb_optuna.parquet y output/test_xgb_optuna.parquet y registrar en MLflow.",
          "target_files": [
            "src/models/train_xgb_optuna.py",
            "reports/models/xgb_optuna.json",
            "tests/test_models_xgb.py"
          ],
          "dependencies": [
            "3.1"
          ],
          "acceptance_criteria": [
            ".venv/bin/python -m src.models.train_xgb_optuna --run-name xgb_optuna_v2 --n-trials 25",
            ".venv/bin/pytest tests/test_models_xgb.py -q",
            ".venv/bin/ruff check src/models/train_xgb_optuna.py tests/test_models_xgb.py",
            "test -s output/oof_xgb_optuna.parquet",
            "test -s output/test_xgb_optuna.parquet",
            "test -s reports/models/xgb_optuna.json"
          ],
          "execution_prompt": "Contexto Operativo: Fase 4 (Multi-Family Model Tuning - XGBoost) - Tarea 4.3 del plan ML-02-atomic-ablation-fe-ensemble.\n\nLímite estricto de archivos (`target_files`): Solo puedes crear o modificar `src/models/train_xgb_optuna.py`, `reports/models/xgb_optuna.json` y `tests/test_models_xgb.py` (además de generar `output/oof_xgb_optuna.parquet` y `output/test_xgb_optuna.parquet`). PROHIBIDO modificar `src/models/__init__.py` u otros archivos y PROHIBIDO ejecutar `git commit`.\n\nREGLA DE STACK OBLIGATORIA: Usa **Polars** (`import polars as pl`) y **NumPy**. NO importes ni uses `pandas`.\n\nRequerimientos de implementación:\n1. Carga `data/processed/train_fe_v2.parquet` y `data/processed/test_fe_v2.parquet` con `pl.read_parquet` y usa exactamente los mismos 5 folds (`get_cv_splits` con `seed=42`) + `encode_polars_for_lgbm`.\n2. Ejecuta `optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))` con `--n-trials` (default `25`) sobre `xgboost.XGBClassifier(tree_method='hist', eval_metric='auc', n_jobs=4, ...)` optimizando `max_depth` (`4..8`), `min_child_weight` (`10..120`), `subsample` (`0.6..0.95`), `colsample_bytree` (`0.5..0.9`), `reg_alpha` (`0.01..10.0`), `reg_lambda` (`0.1..20.0`) y `gamma` (`0.0..5.0`). Usa `learning_rate=0.05, n_estimators=1500, early_stopping_rounds=80` durante Optuna y re-entrena los 5 folds finales con `learning_rate=0.02, n_estimators=3500, early_stopping_rounds=120`.\n3. Dentro de `init_mlflow_run`: registra SHA-256 de `train_fe_v2.parquet`/`test_fe_v2.parquet`, mejores hiperparámetros, `oof_roc_auc`, `fold_roc_aucs`, guarda `output/oof_xgb_optuna.parquet` (`SK_ID_CURR, TARGET, pred_xgb`) y `output/test_xgb_optuna.parquet` (`SK_ID_CURR, pred_xgb`), y escribe `reports/models/xgb_optuna.json`.\n4. En `tests/test_models_xgb.py`: Valida que los parquets OOF (`171,202` filas) y Test (`61,500` filas) existen, no tienen nulos y sus probabilidades están en `(0, 1)`.\n\nCriterios de aceptación obligatorios:\n- `.venv/bin/python -m src.models.train_xgb_optuna --run-name xgb_optuna_v2 --n-trials 25`\n- `.venv/bin/pytest tests/test_models_xgb.py -q`\n- `.venv/bin/ruff check src/models/train_xgb_optuna.py tests/test_models_xgb.py`\n- `test -s output/oof_xgb_optuna.parquet`\n- `test -s output/test_xgb_optuna.parquet`\n- `test -s reports/models/xgb_optuna.json`\n\nFormato de reporte final:\n1. Archivos modificados o generados.\n2. Resultado exacto de `acceptance_criteria`.\n3. Insights clave (`oof_roc_auc` de XGBoost, mejores hiperparámetros, tiempo y diversidad vs LightGBM).",
          "status": "completed"
        }
      ]
    },
    {
      "phase_id": 5,
      "execution_mode": "sequential",
      "tasks": [
        {
          "task_id": "5.1",
          "title": "Blending/Stacking Oficial (3 GBDTs), Experimento Adicional Modelo Lineal y Submission Final",
          "goal": "Construir el ensemble oficial de LightGBM + CatBoost + XGBoost optimizando pesos/meta-learner OOF, ejecutar el experimento adicional opcional de Regresión Logística/Ridge (SimpleImputer + QuantileTransformer) documentando si aporta o no lift, generar output/submission.csv oficial, subir gráficos a MLflow y escribir reports/ensemble_summary.md.",
          "target_files": [
            "src/ensemble.py",
            "reports/ensemble_metrics.json",
            "reports/ensemble_summary.md",
            "tests/test_ensemble.py"
          ],
          "dependencies": [
            "4.1",
            "4.2",
            "4.3"
          ],
          "acceptance_criteria": [
            ".venv/bin/python -m src.ensemble --run-name ensemble_v2",
            ".venv/bin/pytest tests/ -q",
            ".venv/bin/ruff check src/ tests/",
            "test -s output/submission.csv",
            "test -s reports/ensemble_metrics.json",
            "test -s reports/ensemble_summary.md",
            "test -z \"$(find . -maxdepth 2 -name '*.png')\""
          ],
          "execution_prompt": "Contexto Operativo: Fase 5 (Multi-Family Ensembling, Linear Diversity Experiment & Official Submission) - Tarea 5.1 del plan ML-02-atomic-ablation-fe-ensemble.\n\nLímite estricto de archivos (`target_files`): Solo puedes crear o modificar `src/ensemble.py`, `reports/ensemble_metrics.json`, `reports/ensemble_summary.md` y `tests/test_ensemble.py` (además de generar `output/oof_linear.parquet`, `output/test_linear.parquet` y actualizar `output/submission.csv`). PROHIBIDO modificar otros archivos de código y PROHIBIDO ejecutar `git commit`.\n\nREGLA DE STACK OBLIGATORIA: Usa **Polars** (`import polars as pl`) y **NumPy** / `scipy.optimize` / `sklearn`. NO importes ni uses `pandas`.\n\nRequerimientos de implementación en `src/ensemble.py`:\n1. Carga en Polars las predicciones OOF y Test de los 3 modelos oficiales (`oof_lgbm_optuna.parquet`, `oof_catboost_optuna.parquet`, `oof_xgb_optuna.parquet` y sus contrapartes `test_*`), validando alineación exacta de `SK_ID_CURR`.\n2. **Ensemble Oficial Base (3 GBDTs)**:\n   - Calcula la matriz de correlación de rangos (Spearman) entre `pred_lgbm`, `pred_catboost` y `pred_xgb`.\n   - Evalúa sobre los mismos 5 folds (fit de pesos/meta-modelo exclusivamente Out-Of-Fold para evitar overfitting de blending) tres estrategias:\n     * Weighted Probability Blend (`scipy.optimize.minimize` sobre AUC OOF / LogLoss).\n     * Rank Averaging ponderado.\n     * Logistic Regression Stacking (`LogisticRegression` sobre logits `scipy.special.logit(np.clip(p, 1e-6, 1-1e-6))` entrenado OOF).\n   - Selecciona la mejor estrategia de los 3 GBDTs (`gbdt_ensemble_oof_auc`).\n3. **Experimento Adicional Opcional (4to Modelo Lineal: LogisticRegression / Ridge)**:\n   - Carga `data/processed/train_fe_v2.parquet` y `test_fe_v2.parquet`.\n   - En los mismos 5 folds (`get_cv_splits`, `seed=42`), ajusta un `Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', QuantileTransformer(output_distribution='normal', random_state=42)), ('clf', LogisticRegression(C=0.1, max_iter=1000, solver='lbfgs'))])` sobre las features numéricas (y one-hot o frequency/TE ya presentes).\n   - Registra `linear_oof_auc` y evalúa el stacking de los **4 modelos (3 GBDTs + Linear)**.\n   - **Regla estricta de decisión**: Si `ensemble_4m_oof_auc > gbdt_ensemble_oof_auc + 0.00005`, promueve el ensemble de 4 modelos como campeón; de lo contrario, **documenta el experimento lineal como no-oficial (descartado)** y genera `output/submission.csv` usando exclusivamente el **Ensemble Oficial de 3 GBDTs**.\n4. Dentro de `init_mlflow_run(run_name=args.run_name)`:\n   - Registra todas las métricas en MLflow (`lgbm_oof_auc`, `catboost_oof_auc`, `xgb_oof_auc`, `linear_oof_auc`, `gbdt_ensemble_oof_auc`, `ensemble_4m_oof_auc`, `final_oof_roc_auc`, `lift_vs_ml01_baseline`).\n   - Sube 3 gráficos diagnósticos a MLflow vía `log_figures_as_artifacts` (`01_model_correlation_heatmap.png`, `02_ensemble_oof_auc_comparison.png`, `03_final_roc_and_distribution.png`), manteniendo `0` `.png` sueltos.\n   - Valida `output/submission.csv` contra `data/raw/sample_submission.parquet` (`61,500 × 2`, IDs idénticos, `0` nulos, `(0, 1)`) y súbelo con `log_existing_file_artifact`.\n   - Guarda `reports/ensemble_metrics.json` y `reports/ensemble_summary.md` con `write_and_log_artifact`.\n5. En `tests/test_ensemble.py`: Verifica que `output/submission.csv` cumple el contrato de Kaggle/Omnicampus, que `reports/ensemble_metrics.json` supera el baseline `0.758333` y documenta explícitamente el resultado del experimento lineal, y que hay `0` `.png` sueltos.\n\nCriterios de aceptación obligatorios:\n- `.venv/bin/python -m src.ensemble --run-name ensemble_v2`\n- `.venv/bin/pytest tests/ -q`\n- `.venv/bin/ruff check src/ tests/`\n- `test -s output/submission.csv`\n- `test -s reports/ensemble_metrics.json`\n- `test -s reports/ensemble_summary.md`\n- `test -z \"$(find . -maxdepth 2 -name '*.png')\"`\n\nFormato de reporte final:\n1. Archivos modificados o generados.\n2. Resultado exacto de `acceptance_criteria`.\n3. Insights clave (OOF AUC individual de cada familia, correlación entre modelos, resultado del experimento lineal y lift final sobre `0.758333`).",
          "status": "completed"
        }
      ]
    }
  ]
}
```
