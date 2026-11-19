# Expertos por Régimen, Modelo Ciego a Burós, Finanzas/Perfiles en Polars y MLP Aislado (ML-03-domain-experts-signals)

## Resumen Ejecutivo y Arquitectura

Plan de mejoras quirúrgicas (alto impacto de dominio, bajo costo de cómputo y ejecución **100% secuencial** para evitar contención de CPU) para la competencia **Home Credit Default Risk (GCI Global 2026)**, partiendo del campeón actual de `ML-02`:
- **Benchmark Fijo a Superar**: `oof_roc_auc = 0.762740` (`Weighted Rank Averaging` de `XGBoost 0.761861` + `CatBoost 0.761339` + `LightGBM 0.760672` sobre `data/processed/train_fe_v2.parquet`), equivalente a **`0.76606`** en Public Leaderboard (Puesto `#1756`).
- **Stack Obligatorio**: 100% **Polars** (`import polars as pl`) + **NumPy** (cero `pandas`), persistencia en **Parquet**, tracking en **MLflow** (`sqlite:///mlflow.db`, SHA-256 + ruta + shape) y `0` `.png` sueltos en el repositorio.
- **Política de Ejecución y Rama Git**: Todas las fases se ejecutan en `execution_mode: "sequential"` sobre la rama `exp/domain-experts-signals` (creada desde `main`), y se hace merge a `main` únicamente si el ensemble final supera **`0.762740`** OOF ROC-AUC.

### Líneas de Ataque (Independientes, Bajo Cómputo, Alta Inteligencia)
1. **Finanzas de Crédito & Huellas de Perfil Recurrente (Polars)**:
   - Enganche implícito (`DOWN_PAYMENT_RATIO = (AMT_GOODS_PRICE - AMT_CREDIT) / AMT_GOODS_PRICE`), flag de sobre-financiamiento (`CREDIT_GT_GOODS_FLAG`), distancia al plazo estándar más cercano ($N \in \{6, 12, 18, 24, 36, 48, 60\}$) y tasa de sobrecosto implícito (`(AMT_ANNUITY * N - AMT_CREDIT) / AMT_CREDIT`).
   - Conteo sin `TARGET` sobre `train + test` de perfiles demográficos exactos compartidos (`(DAYS_BIRTH, CODE_GENDER, REGION_POPULATION_RELATIVE, AMT_INCOME_TOTAL)` y `(DAYS_BIRTH, DAYS_ID_PUBLISH, DAYS_REGISTRATION)`).
   - Evaluación atómica contra `train_fe_v2.parquet` (`0.759841`).
2. **Modelo Experto "Ciego a Burós" (`P_NO_EXT_SOURCE`)**:
   - `LGBMClassifier` entrenado OOF (`5` folds, `seed=42`) prohibiendo cualquier columna `EXT_SOURCE*` o `EXT_MEAN*`. Obliga al modelo a exprimir 100% de la señal demográfica, laboral y financiera, generando una meta-feature ortogonal para el stacker.
3. **Modelos Especializados por Régimen (*Mixture of Experts*)**:
   - Experto para **`DAYS_EMPLOYED_ANOM == 1`** (pensionados/no activos, `18%` de los datos, AUC actual `0.7304`) vs **`0`** (activos), y Experto para **`EXT_SOURCE_MISSING_COUNT >= 2`** (`22.6%` de los datos, AUC actual `0.7344`).
4. **Experimento Aislado `MLPClassifier` (`scikit-learn`)**:
   - Red neuronal tabular ligera (`SimpleImputer(median)` + `QuantileTransformer(normal)` + `MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True)`) sobre los mismos 5 folds. Evaluado aparte en el stacking: si aporta lift (`> +0.00005` sobre el ensemble base con expertos), se promueve; si no, se documenta como descartado y se mantienen los 3 GBDTs base + expertos.

## Checklist de Seguimiento
- [x] **1.1**: Rama `exp/domain-experts-signals` + Prueba Atómica Finanzas de Crédito & Perfiles Recurrentes (`v3`)
- [x] **2.1**: Modelo Experto OOF "Ciego a Burós" (`P_NO_EXT_SOURCE`)
- [x] **3.1**: Modelos Especializados por Régimen (`DAYS_EMPLOYED_ANOM` y `EXT_SOURCE_MISSING_COUNT >= 2`)
- [x] **4.1**: Experimento Aislado `MLPClassifier` Tabular OOF (`scikit-learn`)
- [/] **5.1**: Meta-Stacking OOF Oficial (3 GBDTs + Expertos), Evaluación Aislada MLP y `submission.csv` Final

---

## Esquema Estructurado del Plan (DAG)
```json
{
  "plan_id": "ML-03-domain-experts-signals",
  "orchestrator_prompt": "Actúas como Lead ML Engineer y Orquestador DAG para el plan ML-03-domain-experts-signals sobre la rama `exp/domain-experts-signals`. REGLA CRÍTICA DE CÓMPUTO: Todas las fases están en `execution_mode: sequential`; despacha UNA tarea a la vez para no saturar la CPU. Tu misión es: (1) crear la rama `exp/domain-experts-signals` desde `main`, (2) extraer cada prompt con `plan-orchestrator get-task-prompt .agents/planning/ml-03-domain-experts-signals.md --task-id <ID>`, (3) verificar en cada barrera que pasen `pytest`, `ruff`, cero uso de `pandas`, cero `.png` sueltos y registro en `sqlite:///mlflow.db`, (4) actualizar estado con `plan-orchestrator update-status` y commitear por fase, y (5) al cerrar la Fase 5 con `final_oof_roc_auc > 0.762740`, hacer merge a `main`.",
  "phases": [
    {
      "phase_id": 1,
      "execution_mode": "sequential",
      "tasks": [
        {
          "task_id": "1.1",
          "title": "Prueba Atómica Finanzas de Crédito & Huellas de Perfil Recurrente (Polars)",
          "goal": "Construir señales de física crediticia (down payment, tasa/sobrecosto implícito respecto a plazos estándar) y conteo de perfiles demográficos compartidos sin TARGET en Polars, evaluarlas atómicamente contra train_fe_v2.parquet (0.759841) y generar data/processed/train_fe_v3.parquet y test_fe_v3.parquet si son promovidas (o conservar v2 documentado).",
          "target_files": [
            "src/experiments/exp_c1_credit_profiles.py",
            "reports/ablations/c1_credit_profiles.json",
            "tests/test_exp_c1.py"
          ],
          "dependencies": [],
          "acceptance_criteria": [
            ".venv/bin/python -m src.experiments.exp_c1_credit_profiles --run-name exp_c1_credit_profiles",
            ".venv/bin/python -m pytest tests/test_exp_c1.py -q",
            ".venv/bin/ruff check src/experiments/exp_c1_credit_profiles.py tests/test_exp_c1.py",
            "test -s reports/ablations/c1_credit_profiles.json",
            "test -s data/processed/train_fe_v3.parquet",
            "test -s data/processed/test_fe_v3.parquet"
          ],
          "execution_prompt": "Contexto Operativo: Fase 1 (Credit Physics & Profile Fingerprints) - Tarea 1.1 del plan ML-03-domain-experts-signals.\n\nLímite estricto de archivos (`target_files`): Solo puedes crear o modificar `src/experiments/exp_c1_credit_profiles.py`, `reports/ablations/c1_credit_profiles.json` y `tests/test_exp_c1.py` (además de materializar `data/processed/train_fe_v3.parquet` y `data/processed/test_fe_v3.parquet`). PROHIBIDO modificar otros archivos de código y PROHIBIDO ejecutar `git commit`.\n\nREGLA DE STACK OBLIGATORIA: Usa **Polars** (`import polars as pl`) y **NumPy**. NO importes ni uses `pandas`.\n\nRequerimientos de implementación en `src/experiments/exp_c1_credit_profiles.py`:\n1. Lee `data/processed/train_fe_v2.parquet` y `data/processed/test_fe_v2.parquet`.\n2. Implementa `compute_credit_profile_features(train_df: pl.DataFrame, test_df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]`:\n   - **Física del Crédito**:\n     * `DOWN_PAYMENT_AMT = AMT_GOODS_PRICE - AMT_CREDIT`\n     * `DOWN_PAYMENT_RATIO = (AMT_GOODS_PRICE - AMT_CREDIT) / (AMT_GOODS_PRICE + 1e-6)`\n     * `CREDIT_GT_GOODS_FLAG = (AMT_CREDIT > AMT_GOODS_PRICE).cast(pl.Int8)`\n     * `IMPLIED_TERM_MONTHS = CREDIT_TO_ANNUITY_RATIO` (snap al plazo estándar más cercano de `{6, 12, 18, 24, 36, 48, 60}` $\\rightarrow$ `NEAREST_STD_TERM` y `DIST_TO_STD_TERM = (CREDIT_TO_ANNUITY_RATIO - NEAREST_STD_TERM).abs()`).\n     * `IMPLIED_TOTAL_INTEREST_RATE = (AMT_ANNUITY * CREDIT_TO_ANNUITY_RATIO - AMT_CREDIT) / (AMT_CREDIT + 1e-6)` y `IMPLIED_MONTHLY_SURCHARGE = (AMT_ANNUITY - (AMT_CREDIT / NEAREST_STD_TERM)) / (AMT_CREDIT + 1e-6)`.\n   - **Huellas de Perfil Recurrente (sin usar `TARGET`)**:\n     * Concatena las columnas clave de `train_df` y `test_df` (solo `DAYS_BIRTH`, `CODE_GENDER`, `REGION_POPULATION_RELATIVE`, `AMT_INCOME_TOTAL`, `DAYS_ID_PUBLISH`, `DAYS_REGISTRATION`) para calcular frecuencias de perfil exacto en el universo completo (`PROFILE_EXACT_COUNT` por `(DAYS_BIRTH, DAYS_ID_PUBLISH, DAYS_REGISTRATION)` y `DEMO_FIN_COUNT` por `(DAYS_BIRTH, CODE_GENDER, REGION_POPULATION_RELATIVE, AMT_INCOME_TOTAL)`), y haz `.join(..., how='left')` en `train_df` y `test_df`.\n   - Sanitiza infinitos (`is_infinite() -> None`).\n3. Evalúa el bloque con `evaluate_ablation_candidate` de `src.experiments.ablation_harness` usando `reference_train_path='data/processed/train_fe_v2.parquet'` y benchmark `oof_roc_auc=0.759841`, `std_fold_roc_auc=0.003595` (pasando parámetros explícitos si hace falta o comparando contra `0.759841`).\n   - Si `delta_oof_auc >= 0.0001` (o mejora `std` con `delta >= 0`), guarda `train_out` / `test_out` como `data/processed/train_fe_v3.parquet` y `data/processed/test_fe_v3.parquet` (`promoted: true`); de lo contrario persiste copia exacta de `v2` en `train_fe_v3.parquet` y `test_fe_v3.parquet` (`promoted: false`) y registra el SHA-256 en MLflow (`init_mlflow_run`).\n4. En `tests/test_exp_c1.py`: Verifica cálculos exactos en Polars, ausencia de infinitos, cero uso de `TARGET` en conteos de perfil y validez de `reports/ablations/c1_credit_profiles.json`.\n\nCriterios de aceptación obligatorios:\n- `.venv/bin/python -m src.experiments.exp_c1_credit_profiles --run-name exp_c1_credit_profiles`\n- `.venv/bin/python -m pytest tests/test_exp_c1.py -q`\n- `.venv/bin/ruff check src/experiments/exp_c1_credit_profiles.py tests/test_exp_c1.py`\n- `test -s reports/ablations/c1_credit_profiles.json`\n- `test -s data/processed/train_fe_v3.parquet`\n- `test -s data/processed/test_fe_v3.parquet`\n\nFormato de reporte final:\n1. Archivos modificados o generados.\n2. Resultado exacto de `acceptance_criteria`.\n3. Insights clave (`oof_roc_auc`, `delta_oof_auc` vs `0.759841`, `verdict`, top nuevas features por gain).",
          "status": "completed"
        }
      ]
    },
    {
      "phase_id": 2,
      "execution_mode": "sequential",
      "tasks": [
        {
          "task_id": "2.1",
          "title": "Modelo Experto OOF Ciego a Burós (P_NO_EXT_SOURCE)",
          "goal": "Entrenar en secuencia (5 folds, seed=42) un LGBMClassifier prohibiendo todas las columnas EXT_SOURCE* y EXT_MEAN* para extraer una meta-feature ortogonal de riesgo puro sin buró externo en output/oof_no_ext_expert.parquet y output/test_no_ext_expert.parquet.",
          "target_files": [
            "src/models/train_no_ext_expert.py",
            "reports/models/no_ext_expert.json",
            "tests/test_no_ext_expert.py"
          ],
          "dependencies": [
            "1.1"
          ],
          "acceptance_criteria": [
            ".venv/bin/python -m src.models.train_no_ext_expert --run-name no_ext_expert_v3",
            ".venv/bin/python -m pytest tests/test_no_ext_expert.py -q",
            ".venv/bin/ruff check src/models/train_no_ext_expert.py tests/test_no_ext_expert.py",
            "test -s output/oof_no_ext_expert.parquet",
            "test -s output/test_no_ext_expert.parquet",
            "test -s reports/models/no_ext_expert.json"
          ],
          "execution_prompt": "Contexto Operativo: Fase 2 (No-EXT_SOURCE Orthogonal Expert) - Tarea 2.1 del plan ML-03-domain-experts-signals.\n\nLímite estricto de archivos (`target_files`): Solo puedes crear o modificar `src/models/train_no_ext_expert.py`, `reports/models/no_ext_expert.json` y `tests/test_no_ext_expert.py` (además de generar `output/oof_no_ext_expert.parquet` y `output/test_no_ext_expert.parquet`). PROHIBIDO modificar otros archivos y PROHIBIDO ejecutar `git commit`.\n\nREGLA DE STACK OBLIGATORIA: Usa **Polars** (`import polars as pl`) y **NumPy**. NO importes ni uses `pandas`.\n\nRequerimientos de implementación en `src/models/train_no_ext_expert.py`:\n1. Carga `data/processed/train_fe_v3.parquet` y `data/processed/test_fe_v3.parquet`.\n2. Filtra `feature_cols` excluyendo `SK_ID_CURR`, `TARGET` y **toda columna que contenga `'EXT_SOURCE'` o `'EXT_MEAN'`** (verificando explícitamente con `assert` que 0 columnas de buró externo entran al entrenamiento).\n3. Entrena un `LGBMClassifier` en los mismos 5 folds (`get_cv_splits` con `seed=42`, `encode_polars_for_lgbm`) con hiperparámetros regulares (`n_estimators=3000, learning_rate=0.03, num_leaves=31, colsample_bytree=0.75, subsample=0.8, subsample_freq=1, reg_alpha=1.5, reg_lambda=3.0, min_child_samples=60, n_jobs=4, verbose=-1`, `early_stopping(100)`).\n4. Dentro de `init_mlflow_run`: registra SHA-256 de `train_fe_v3.parquet`, `no_ext_oof_roc_auc`, `slice_auc_missing_ge_2`, top 15 features sin buró, y guarda `output/oof_no_ext_expert.parquet` (`SK_ID_CURR, TARGET, pred_no_ext`) y `output/test_no_ext_expert.parquet` (`SK_ID_CURR, pred_no_ext`) + `reports/models/no_ext_expert.json`.\n5. En `tests/test_no_ext_expert.py`: Verifica que ninguna columna `EXT_SOURCE`/`EXT_MEAN` sea seleccionada y que los parquets OOF/Test cumplen dimensiones y ausencia de nulos.\n\nCriterios de aceptación obligatorios:\n- `.venv/bin/python -m src.models.train_no_ext_expert --run-name no_ext_expert_v3`\n- `.venv/bin/python -m pytest tests/test_no_ext_expert.py -q`\n- `.venv/bin/ruff check src/models/train_no_ext_expert.py tests/test_no_ext_expert.py`\n- `test -s output/oof_no_ext_expert.parquet`\n- `test -s output/test_no_ext_expert.parquet`\n- `test -s reports/models/no_ext_expert.json`\n\nFormato de reporte final:\n1. Archivos modificados o generados.\n2. Resultado exacto de `acceptance_criteria`.\n3. Insights clave (`no_ext_oof_roc_auc`, `slice_auc_missing_ge_2`, top 10 features sin buró).",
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
          "title": "Modelos Especializados por Régimen (Mixture of Experts)",
          "goal": "Entrenar en secuencia modelos expertos OOF dedicados a regímenes estructurales distintos (DAYS_EMPLOYED_ANOM == 1 vs 0, y EXT_SOURCE_MISSING_COUNT >= 2) para generar predicciones especializadas en output/oof_regime_experts.parquet y output/test_regime_experts.parquet.",
          "target_files": [
            "src/models/train_regime_experts.py",
            "reports/models/regime_experts.json",
            "tests/test_regime_experts.py"
          ],
          "dependencies": [
            "2.1"
          ],
          "acceptance_criteria": [
            ".venv/bin/python -m src.models.train_regime_experts --run-name regime_experts_v3",
            ".venv/bin/python -m pytest tests/test_regime_experts.py -q",
            ".venv/bin/ruff check src/models/train_regime_experts.py tests/test_regime_experts.py",
            "test -s output/oof_regime_experts.parquet",
            "test -s output/test_regime_experts.parquet",
            "test -s reports/models/regime_experts.json"
          ],
          "execution_prompt": "Contexto Operativo: Fase 3 (Regime-Specific Mixture of Experts) - Tarea 3.1 del plan ML-03-domain-experts-signals.\n\nLímite estricto de archivos (`target_files`): Solo puedes crear o modificar `src/models/train_regime_experts.py`, `reports/models/regime_experts.json` y `tests/test_regime_experts.py` (además de generar `output/oof_regime_experts.parquet` y `output/test_regime_experts.parquet`). PROHIBIDO modificar otros archivos y PROHIBIDO ejecutar `git commit`.\n\nREGLA DE STACK OBLIGATORIA: Usa **Polars** (`import polars as pl`) y **NumPy**. NO importes ni uses `pandas`.\n\nRequerimientos de implementación en `src/models/train_regime_experts.py`:\n1. Carga `data/processed/train_fe_v3.parquet` y `data/processed/test_fe_v3.parquet` y usa exactamente los mismos 5 folds (`get_cv_splits` con `seed=42`).\n2. Entrena **secuencialmente** dos expertos LightGBM especializados usando `encode_polars_for_lgbm`:\n   - **Experto de Empleo (`pred_regime_employed`)**: En cada fold `k`, entrena un modelo específico solo sobre las filas de `tr_idx` con `DAYS_EMPLOYED_ANOM == 1` (y otro sobre `DAYS_EMPLOYED_ANOM == 0` usando regularización mayor en el régimen pequeño: `num_leaves=15, min_child_samples=80, reg_alpha=2.0, reg_lambda=5.0, learning_rate=0.025`), y predice cada fila de `val_idx` y `test` usando el experto de su propio régimen (`DAYS_EMPLOYED_ANOM == 1` vs `0`).\n   - **Experto de Cobertura de Buró (`pred_regime_bureau`)**: En cada fold `k`, entrena un modelo específico sobre `tr_idx` con `EXT_SOURCE_MISSING_COUNT >= 2` (regularizado: `num_leaves=15, min_child_samples=80, reg_alpha=2.0, reg_lambda=5.0`) y otro sobre `EXT_SOURCE_MISSING_COUNT < 2`, prediciendo cada fila de `val_idx` y `test` con el experto de su régimen.\n3. Evalúa el ROC-AUC global y por slice (`DAYS_EMPLOYED_ANOM == 1` y `EXT_SOURCE_MISSING_COUNT >= 2`) frente a las predicciones globales de `output/oof_lgbm_optuna.parquet` y `output/oof_xgb_optuna.parquet`.\n4. Dentro de `init_mlflow_run`: guarda `output/oof_regime_experts.parquet` (`SK_ID_CURR, TARGET, pred_regime_employed, pred_regime_bureau`) y `output/test_regime_experts.parquet` (`SK_ID_CURR, pred_regime_employed, pred_regime_bureau`), y registra `reports/models/regime_experts.json`.\n5. En `tests/test_regime_experts.py`: Verifica en Polars con datos sintéticos que el ruteo por régimen nunca mezcla filas de `val_idx` en `tr_idx` y valida los parquets generados.\n\nCriterios de aceptación obligatorios:\n- `.venv/bin/python -m src.models.train_regime_experts --run-name regime_experts_v3`\n- `.venv/bin/python -m pytest tests/test_regime_experts.py -q`\n- `.venv/bin/ruff check src/models/train_regime_experts.py tests/test_regime_experts.py`\n- `test -s output/oof_regime_experts.parquet`\n- `test -s output/test_regime_experts.parquet`\n- `test -s reports/models/regime_experts.json`\n\nFormato de reporte final:\n1. Archivos modificados o generados.\n2. Resultado exacto de `acceptance_criteria`.\n3. Insights clave (AUC en `DAYS_EMPLOYED_ANOM == 1` y `EXT_SOURCE_MISSING_COUNT >= 2` vs modelos globales).",
          "status": "completed"
        }
      ]
    },
    {
      "phase_id": 4,
      "execution_mode": "sequential",
      "tasks": [
        {
          "task_id": "4.1",
          "title": "Experimento Aislado MLPClassifier Tabular OOF (scikit-learn)",
          "goal": "Entrenar secuencialmente un MLPClassifier ligero de scikit-learn (SimpleImputer + QuantileTransformer + MLPClassifier(128, 64)) sobre los mismos 5 folds para medir su diversidad frente a los GBDTs en output/oof_mlp.parquet y output/test_mlp.parquet.",
          "target_files": [
            "src/models/train_mlp_oof.py",
            "reports/models/mlp_oof.json",
            "tests/test_models_mlp.py"
          ],
          "dependencies": [
            "3.1"
          ],
          "acceptance_criteria": [
            ".venv/bin/python -m src.models.train_mlp_oof --run-name mlp_oof_v3",
            ".venv/bin/python -m pytest tests/test_models_mlp.py -q",
            ".venv/bin/ruff check src/models/train_mlp_oof.py tests/test_models_mlp.py",
            "test -s output/oof_mlp.parquet",
            "test -s output/test_mlp.parquet",
            "test -s reports/models/mlp_oof.json"
          ],
          "execution_prompt": "Contexto Operativo: Fase 4 (Isolated Tabular MLP Experiment) - Tarea 4.1 del plan ML-03-domain-experts-signals.\n\nLímite estricto de archivos (`target_files`): Solo puedes crear o modificar `src/models/train_mlp_oof.py`, `reports/models/mlp_oof.json` y `tests/test_models_mlp.py` (además de generar `output/oof_mlp.parquet` y `output/test_mlp.parquet`). PROHIBIDO modificar otros archivos y PROHIBIDO ejecutar `git commit`.\n\nREGLA DE STACK OBLIGATORIA: Usa **Polars** (`import polars as pl`) y **NumPy** / `scikit-learn`. NO importes ni uses `pandas`.\n\nRequerimientos de implementación en `src/models/train_mlp_oof.py`:\n1. Carga `data/processed/train_fe_v3.parquet` y `data/processed/test_fe_v3.parquet`.\n2. Selecciona las columnas numéricas (excluyendo `SK_ID_CURR`, `TARGET` y strings crudos, conservando las frecuencias y OOF target encodings numéricos).\n3. En los mismos 5 folds (`get_cv_splits` con `seed=42`), ajusta un `Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', QuantileTransformer(n_quantiles=1000, output_distribution='normal', random_state=42)), ('mlp', MLPClassifier(hidden_layer_sizes=(128, 64), activation='relu', alpha=1e-3, batch_size=512, learning_rate_init=1e-3, max_iter=50, early_stopping=True, validation_fraction=0.1, n_iter_no_change=6, random_state=42 + fold_idx))])`.\n4. Dentro de `init_mlflow_run`: registra SHA-256 de `train_fe_v3.parquet`, `mlp_oof_roc_auc`, `fold_roc_aucs`, guarda `output/oof_mlp.parquet` (`SK_ID_CURR, TARGET, pred_mlp`) y `output/test_mlp.parquet` (`SK_ID_CURR, pred_mlp`), y escribe `reports/models/mlp_oof.json`.\n5. En `tests/test_models_mlp.py`: Verifica el pipeline con datos sintéticos y los parquets generados.\n\nCriterios de aceptación obligatorios:\n- `.venv/bin/python -m src.models.train_mlp_oof --run-name mlp_oof_v3`\n- `.venv/bin/python -m pytest tests/test_models_mlp.py -q`\n- `.venv/bin/ruff check src/models/train_mlp_oof.py tests/test_models_mlp.py`\n- `test -s output/oof_mlp.parquet`\n- `test -s output/test_mlp.parquet`\n- `test -s reports/models/mlp_oof.json`\n\nFormato de reporte final:\n1. Archivos modificados o generados.\n2. Resultado exacto de `acceptance_criteria`.\n3. Insights clave (`mlp_oof_roc_auc`, correlación esperada frente a GBDTs).",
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
          "title": "Meta-Stacking OOF Oficial (3 GBDTs + Expertos), Evaluación Aislada MLP y Submission Final",
          "goal": "Evaluar en OOF si combinar los 3 GBDTs base (XGB, CatBoost, LGBM) con las señales expertas (P_NO_EXT_SOURCE, Regime Experts) y opcionalmente el MLPClassifier supera 0.762740; actualizar output/submission.csv solo si hay lift positivo y generar reports/ensemble_v3_summary.md.",
          "target_files": [
            "src/ensemble_v3.py",
            "reports/ensemble_v3_metrics.json",
            "reports/ensemble_v3_summary.md",
            "tests/test_ensemble_v3.py"
          ],
          "dependencies": [
            "4.1"
          ],
          "acceptance_criteria": [
            ".venv/bin/python -m src.ensemble_v3 --run-name ensemble_v3",
            ".venv/bin/python -m pytest tests/ -q",
            ".venv/bin/ruff check src/ tests/",
            "test -s output/submission.csv",
            "test -s reports/ensemble_v3_metrics.json",
            "test -s reports/ensemble_v3_summary.md",
            "test -z \"$(find . -maxdepth 2 -name '*.png')\""
          ],
          "execution_prompt": "Contexto Operativo: Fase 5 (Expert Meta-Stacking & Isolated MLP Gate) - Tarea 5.1 del plan ML-03-domain-experts-signals.\n\nLímite estricto de archivos (`target_files`): Solo puedes crear o modificar `src/ensemble_v3.py`, `reports/ensemble_v3_metrics.json`, `reports/ensemble_v3_summary.md` y `tests/test_ensemble_v3.py` (y actualizar `output/submission.csv` únicamente si `final_oof_roc_auc > 0.762740`). PROHIBIDO modificar otros archivos y PROHIBIDO ejecutar `git commit`.\n\nREGLA DE STACK OBLIGATORIA: Usa **Polars** (`import polars as pl`) y **NumPy** / `scipy` / `sklearn`. NO importes ni uses `pandas`.\n\nRequerimientos de implementación en `src/ensemble_v3.py`:\n1. Carga en Polars las predicciones OOF y Test de:\n   - 3 GBDTs base (`oof_lgbm_optuna.parquet`, `oof_catboost_optuna.parquet`, `oof_xgb_optuna.parquet`)\n   - Señales expertas (`oof_no_ext_expert.parquet`, `oof_regime_experts.parquet`)\n   - Experimento aislado (`oof_mlp.parquet`)\n   Valida alineación exacta de `SK_ID_CURR`.\n2. **Evaluación Progresiva en 5-Fold OOF (`seed=42`, sin leakage de meta-modelo)**:\n   - **M0 (Benchmark `ML-02`)**: `Weighted Rank Avg` de los 3 GBDTs (`0.762740`).\n   - **M1 (3 GBDTs + `P_NO_EXT_SOURCE` + `Regime Experts`)**: Evalúa Rank Averaging ponderado OOF, Logistic Regression Stacking sobre logits OOF, y blending condicional por régimen (`DAYS_EMPLOYED_ANOM == 1` y `EXT_SOURCE_MISSING_COUNT >= 2`). Selecciona la mejor estrategia base (`base_experts_oof_auc`).\n   - **M2 (Experimento Aislado `MLPClassifier`)**: Evalúa añadir `pred_mlp` sobre el ganador `M1`. Si `mlp_stack_oof_auc > base_experts_oof_auc + 0.00005`, promueve `M2`; de lo contrario, descarta `MLP` documentándolo como experimento no-oficial.\n3. **Regla de Actualización de `output/submission.csv`**:\n   - Si `final_oof_roc_auc > 0.762740`, actualiza `output/submission.csv` (validado contra `data/raw/sample_submission.parquet`) y registra `submission_updated: true`; de lo contrario, conserva el `output/submission.csv` actual de `ML-02` y registra `submission_updated: false`.\n4. Dentro de `init_mlflow_run`: registra todas las métricas, sube 2 gráficos (`01_v3_correlation_and_auc_lift.png`, `02_v3_regime_slice_comparison.png`) vía `log_figures_as_artifacts` (`0` `.png` sueltos), y guarda `reports/ensemble_v3_metrics.json` y `reports/ensemble_v3_summary.md`.\n5. En `tests/test_ensemble_v3.py`: Verifica contrato de `output/submission.csv`, existencia de comparación explícita M0 vs M1 vs M2 en `reports/ensemble_v3_metrics.json` y `0` `.png` sueltos.\n\nCriterios de aceptación obligatorios:\n- `.venv/bin/python -m src.ensemble_v3 --run-name ensemble_v3`\n- `.venv/bin/python -m pytest tests/ -q`\n- `.venv/bin/ruff check src/ tests/`\n- `test -s output/submission.csv`\n- `test -s reports/ensemble_v3_metrics.json`\n- `test -s reports/ensemble_v3_summary.md`\n- `test -z \"$(find . -maxdepth 2 -name '*.png')\"`\n\nFormato de reporte final:\n1. Archivos modificados o generados.\n2. Resultado exacto de `acceptance_criteria`.\n3. Insights clave (comparativa M0 vs M1 vs M2, aporte real de cada experto, veredicto de `MLPClassifier` y nuevo OOF ROC-AUC).",
          "status": "in_progress"
        }
      ]
    }
  ]
}
```
