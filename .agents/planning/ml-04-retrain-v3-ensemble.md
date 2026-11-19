# Re-entrenamiento Secuencial GBDTs (Best Params) sobre FE v3 y Meta-Ensemble Final (ML-04-retrain-v3-ensemble)

## Resumen Ejecutivo y Arquitectura

Plan de consolidación rápida sobre la rama `exp/retrain-v3-gbdt` (desde `main`) para capturar la ganancia directa de las 10 features de física crediticia y perfiles recurrentes (`data/processed/train_fe_v3.parquet`, `171,202 × 182`) en los 3 modelos principales (`LightGBM`, `XGBoost`, `CatBoost`) sin volver a correr Optuna, reutilizando sus `best_params` ya optimizados en `reports/models/*_optuna.json`.

- **Benchmark Fijo a Superar**: `oof_roc_auc = 0.763894` (`M1` de `ML-03`, LB `0.76693` Puesto `#1345`).
- **Stack Obligatorio**: 100% **Polars** (`import polars as pl`) + **NumPy**, ejecución **100% secuencial**, tracking en **MLflow** (`sqlite:///mlflow.db`, SHA-256 + ruta + shape) y `0` `.png` sueltos.

## Checklist de Seguimiento
- [x] **1.1**: Implementación de `src/models/retrain_v3_best.py` + Re-entrenamiento `LightGBM` sobre `train_fe_v3.parquet`
- [x] **2.1**: Re-entrenamiento Secuencial `XGBoost` sobre `train_fe_v3.parquet`
- [x] **3.1**: Re-entrenamiento Secuencial `CatBoost` sobre `train_fe_v3.parquet`
- [/] **4.1**: Actualización de Meta-Stacking OOF (`3-GBDT v3 + 3 Expertos`) y `submission.csv` Final

---

## Esquema Estructurado del Plan (DAG)
```json
{
  "plan_id": "ML-04-retrain-v3-ensemble",
  "orchestrator_prompt": "Actúas como Lead ML Engineer y Orquestador DAG para el plan ML-04-retrain-v3-ensemble sobre `exp/retrain-v3-gbdt`. Todas las fases son `sequential` para evitar saturación de CPU. Extrae cada prompt con `plan-orchestrator get-task-prompt .agents/planning/ml-04-retrain-v3-ensemble.md --task-id <ID>`, verifica `pytest`, `ruff`, cero `pandas` y cero `.png` sueltos en cada barrera, actualiza estado y commitea por fase. Al superar `0.763894` en la Fase 4, haz merge a `main`.",
  "phases": [
    {
      "phase_id": 1,
      "execution_mode": "sequential",
      "tasks": [
        {
          "task_id": "1.1",
          "title": "Implementación de retrain_v3_best.py y Re-entrenamiento LightGBM v3",
          "goal": "Implementar src/models/retrain_v3_best.py (100% Polars + NumPy) para re-entrenar en 5-Fold CV sobre train_fe_v3.parquet cualquier familia leyendo sus best_params desde reports/models/*_optuna.json, y ejecutar --family lightgbm.",
          "target_files": [
            "src/models/retrain_v3_best.py",
            "reports/models/lgbm_v3.json",
            "tests/test_retrain_v3_best.py"
          ],
          "dependencies": [],
          "acceptance_criteria": [
            ".venv/bin/python -m src.models.retrain_v3_best --family lightgbm --run-name lgbm_v3_best",
            ".venv/bin/python -m pytest tests/test_retrain_v3_best.py -q",
            ".venv/bin/ruff check src/models/retrain_v3_best.py tests/test_retrain_v3_best.py",
            "test -s output/oof_lgbm_v3.parquet",
            "test -s output/test_lgbm_v3.parquet",
            "test -s reports/models/lgbm_v3.json"
          ],
          "execution_prompt": "Contexto Operativo: Fase 1 (Retrain v3 Runner & LightGBM v3) - Tarea 1.1 del plan ML-04-retrain-v3-ensemble.\n\nLímite estricto de archivos (`target_files`): Solo puedes crear o modificar `src/models/retrain_v3_best.py`, `reports/models/lgbm_v3.json` y `tests/test_retrain_v3_best.py` (además de generar `output/oof_lgbm_v3.parquet` y `output/test_lgbm_v3.parquet`). PROHIBIDO modificar otros archivos y PROHIBIDO ejecutar `git commit`.\n\nREGLA DE STACK OBLIGATORIA: Usa **Polars** (`import polars as pl`) y **NumPy**. NO importes ni uses `pandas`.\n\nRequerimientos en `src/models/retrain_v3_best.py`:\n1. CLI con `argparse`: `--family` (`choices=['lightgbm', 'xgboost', 'catboost']`, required), `--run-name` (opcional, default `f'{family}_v3_best'`), `--seed` (`42`), `--n-splits` (`5`).\n2. Carga `data/processed/train_fe_v3.parquet` y `data/processed/test_fe_v3.parquet` con `pl.read_parquet` y usa `get_cv_splits` (`StratifiedKFold`, `n_splits=5`, `seed=42`).\n3. Lee `best_params` desde el JSON correspondiente:\n   - `lightgbm`: `reports/models/lgbm_optuna.json` -> entrena `LGBMClassifier(n_estimators=4000, learning_rate=0.02, random_state=seed+fold, n_jobs=4, verbose=-1, **best_params)` con `encode_polars_for_lgbm`, `early_stopping(150, verbose=False)` y `eval_metric='auc'`. Guarda `output/oof_lgbm_v3.parquet` (`SK_ID_CURR, TARGET, pred_lgbm`), `output/test_lgbm_v3.parquet` (`SK_ID_CURR, pred_lgbm`) y `reports/models/lgbm_v3.json`.\n   - `xgboost`: `reports/models/xgb_optuna.json` -> entrena `XGBClassifier(tree_method='hist', eval_metric='auc', n_jobs=4, learning_rate=0.02, n_estimators=3500, early_stopping_rounds=120, random_state=seed+fold, verbosity=0, **best_params)` con `encode_polars_for_lgbm`. Guarda `output/oof_xgb_v3.parquet` (`SK_ID_CURR, TARGET, pred_xgb`), `output/test_xgb_v3.parquet` (`SK_ID_CURR, pred_xgb`) y `reports/models/xgb_v3.json`.\n   - `catboost`: `reports/models/catboost_optuna.json` -> usa `prepare_catboost_matrices` de `src.models.train_catboost_optuna` y entrena `CatBoostClassifier(iterations=3500, learning_rate=0.03, early_stopping_rounds=120, eval_metric='AUC', thread_count=4, random_seed=seed+fold, verbose=500, **best_params)` usando `Pool(..., cat_features=cat_indices)`. Guarda `output/oof_catboost_v3.parquet` (`SK_ID_CURR, TARGET, pred_catboost`), `output/test_catboost_v3.parquet` (`SK_ID_CURR, pred_catboost`) y `reports/models/catboost_v3.json`.\n4. Registra en `init_mlflow_run`: `log_dataset_version` de `train_fe_v3.parquet` y `test_fe_v3.parquet`, `best_params`, `oof_roc_auc`, `fold_roc_aucs`, `std_fold_roc_auc`, `delta_vs_v2_optuna` y el reporte JSON.\n5. En `tests/test_retrain_v3_best.py`: Verifica que los parquets y JSON de `lightgbm` v3 cumplen dimensiones, 0 nulos, probabilidades en `(0, 1)` y que el módulo no usa `pandas`.\n\nCriterios de aceptación obligatorios:\n- `.venv/bin/python -m src.models.retrain_v3_best --family lightgbm --run-name lgbm_v3_best`\n- `.venv/bin/python -m pytest tests/test_retrain_v3_best.py -q`\n- `.venv/bin/ruff check src/models/retrain_v3_best.py tests/test_retrain_v3_best.py`\n- `test -s output/oof_lgbm_v3.parquet`\n- `test -s output/test_lgbm_v3.parquet`\n- `test -s reports/models/lgbm_v3.json`\n\nFormato de reporte final:\n1. Archivos modificados o generados.\n2. Resultado exacto de `acceptance_criteria`.\n3. Insights clave (`oof_roc_auc` de `lgbm_v3` vs `0.760672` de `lgbm_v2`).",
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
          "title": "Re-entrenamiento Secuencial XGBoost v3",
          "goal": "Ejecutar src.models.retrain_v3_best --family xgboost sobre train_fe_v3.parquet con los best_params de reports/models/xgb_optuna.json.",
          "target_files": [
            "reports/models/xgb_v3.json"
          ],
          "dependencies": [
            "1.1"
          ],
          "acceptance_criteria": [
            ".venv/bin/python -m src.models.retrain_v3_best --family xgboost --run-name xgb_v3_best",
            "test -s output/oof_xgb_v3.parquet",
            "test -s output/test_xgb_v3.parquet",
            "test -s reports/models/xgb_v3.json"
          ],
          "execution_prompt": "Contexto Operativo: Fase 2 (Sequential Retrain XGBoost v3) - Tarea 2.1 del plan ML-04-retrain-v3-ensemble.\n\nEjecuta `.venv/bin/python -m src.models.retrain_v3_best --family xgboost --run-name xgb_v3_best` y verifica que `output/oof_xgb_v3.parquet` (171,202 filas), `output/test_xgb_v3.parquet` (61,500 filas) y `reports/models/xgb_v3.json` se hayan generado correctamente. PROHIBIDO modificar código fuente o hacer `git commit`.\n\nReporta: (1) archivos generados, (2) resultado exacto de `acceptance_criteria`, (3) `oof_roc_auc` de `xgb_v3` vs `0.761861` (`xgb_v2`).",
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
          "title": "Re-entrenamiento Secuencial CatBoost v3",
          "goal": "Ejecutar src.models.retrain_v3_best --family catboost sobre train_fe_v3.parquet con los best_params de reports/models/catboost_optuna.json.",
          "target_files": [
            "reports/models/catboost_v3.json"
          ],
          "dependencies": [
            "2.1"
          ],
          "acceptance_criteria": [
            ".venv/bin/python -m src.models.retrain_v3_best --family catboost --run-name catboost_v3_best",
            "test -s output/oof_catboost_v3.parquet",
            "test -s output/test_catboost_v3.parquet",
            "test -s reports/models/catboost_v3.json"
          ],
          "execution_prompt": "Contexto Operativo: Fase 3 (Sequential Retrain CatBoost v3) - Tarea 3.1 del plan ML-04-retrain-v3-ensemble.\n\nEjecuta `.venv/bin/python -m src.models.retrain_v3_best --family catboost --run-name catboost_v3_best` y verifica que `output/oof_catboost_v3.parquet` (171,202 filas), `output/test_catboost_v3.parquet` (61,500 filas) y `reports/models/catboost_v3.json` se hayan generado correctamente. PROHIBIDO modificar código fuente o hacer `git commit`.\n\nReporta: (1) archivos generados, (2) resultado exacto de `acceptance_criteria`, (3) `oof_roc_auc` de `catboost_v3` vs `0.761339` (`catboost_v2`).",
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
          "title": "Meta-Stacking Final (3-GBDT v3 + 3 Expertos) y Actualización de submission.csv",
          "goal": "Actualizar src/ensemble_v3.py para aceptar rutas configurables (default o CLI) hacia los 3 GBDTs v3 (oof_*_v3.parquet), evaluar el meta-ensemble contra 0.763894, actualizar output/submission.csv si hay lift positivo y generar reports/ensemble_v3_final_*.",
          "target_files": [
            "src/ensemble_v3.py",
            "reports/ensemble_v3_metrics.json",
            "reports/ensemble_v3_summary.md",
            "tests/test_ensemble_v3.py"
          ],
          "dependencies": [
            "3.1"
          ],
          "acceptance_criteria": [
            ".venv/bin/python -m src.ensemble_v3 --run-name ensemble_v3_final --use-v3-gbdt",
            ".venv/bin/python -m pytest tests/ -q",
            ".venv/bin/ruff check src/ tests/",
            "test -s output/submission.csv",
            "test -z \"$(find . -maxdepth 2 -name '*.png')\""
          ],
          "execution_prompt": "Contexto Operativo: Fase 4 (Final Meta-Stacking with v3 GBDTs) - Tarea 4.1 del plan ML-04-retrain-v3-ensemble.\n\nLímite estricto de archivos (`target_files`): Solo puedes modificar `src/ensemble_v3.py`, `reports/ensemble_v3_metrics.json`, `reports/ensemble_v3_summary.md` y `tests/test_ensemble_v3.py` (además de actualizar `output/submission.csv` si `final_oof_roc_auc > 0.763894`). PROHIBIDO ejecutar `git commit`.\n\nREGLA DE STACK OBLIGATORIA: Usa **Polars** (`import polars as pl`) y **NumPy** / `scipy` / `sklearn`. NO importes ni uses `pandas`.\n\nRequerimientos:\n1. En `src/ensemble_v3.py`: Añade el flag `--use-v3-gbdt` (si se pasa, carga `output/oof_lgbm_v3.parquet`, `output/oof_catboost_v3.parquet`, `output/oof_xgb_v3.parquet` y sus respectivos `test_*_v3.parquet`; si no, mantiene el comportamiento actual con `*_optuna.parquet`), y compara contra el benchmark `0.763894` (además de `0.762740` de `ML-02`).\n2. Ejecuta `.venv/bin/python -m src.ensemble_v3 --run-name ensemble_v3_final --use-v3-gbdt`, evaluando Weighted Rank Avg, Conditional Regime Blending y Logit Stacking de los `3 GBDTs v3 + 3 Expertos`.\n3. Si `final_oof_roc_auc > 0.763894`, actualiza `output/submission.csv` validado contra `data/raw/sample_submission.parquet`.\n4. Ejecuta todos los tests (`.venv/bin/python -m pytest tests/ -q`) y `ruff check src/ tests/`.\n\nReporta: (1) archivos modificados/generados, (2) resultado de `acceptance_criteria`, (3) `final_oof_roc_auc` vs `0.763894` y pesos del stacker.",
          "status": "in_progress"
        }
      ]
    }
  ]
}
```
