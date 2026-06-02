"""
Report Generation Engine
Assembles everything the pipeline has learned into one readable report.

Produces:
  - A beautiful HTML report you can open in any browser
  - A JSON report for programmatic use

Plain-English: this file is like a journalist that takes all the
analysis results and writes a full story about your dataset.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from app.core.logging import logger
from app.core.models import PipelineRun


# ═══════════════════════════════════════════════════════════════════════════════
# HTML Report
# ═══════════════════════════════════════════════════════════════════════════════

def generate_html_report(run: PipelineRun, importance: dict[str, float]) -> str:
    """
    Build a self-contained HTML report string from a completed PipelineRun.
    """
    schema      = run.schema
    target      = run.target_detection
    cleaning    = run.cleaning_report
    features    = run.feature_report
    models      = run.model_result
    quality     = run.dataset_quality_score or 0.0

    # ── Section builders ────────────────────────────────────────────────────

    def _quality_color(score: float) -> str:
        if score >= 80: return "#22c55e"
        if score >= 60: return "#f59e0b"
        return "#ef4444"

    def _badge(text: str, color: str) -> str:
        return f'<span style="background:{color};color:#fff;padding:3px 10px;border-radius:12px;font-size:12px;font-weight:600">{text}</span>'

    def _section(title: str, content: str) -> str:
        return f"""
        <div class="card">
          <h2>{title}</h2>
          {content}
        </div>"""

    # ── Dataset Overview ────────────────────────────────────────────────────
    overview_html = f"""
        <div class="stats-grid">
          <div class="stat"><div class="stat-value">{schema.row_count:,}</div><div class="stat-label">Rows</div></div>
          <div class="stat"><div class="stat-value">{schema.column_count}</div><div class="stat-label">Columns</div></div>
          <div class="stat"><div class="stat-value">{schema.memory_usage_mb:.1f} MB</div><div class="stat-label">Memory</div></div>
          <div class="stat"><div class="stat-value" style="color:{_quality_color(quality)}">{quality:.0f}/100</div><div class="stat-label">Quality Score</div></div>
          <div class="stat"><div class="stat-value">{schema.duplicate_pct:.1f}%</div><div class="stat-label">Duplicates</div></div>
        </div>""" if schema else "<p>Schema not available.</p>"

    # ── Column Table ────────────────────────────────────────────────────────
    col_rows = ""
    if schema and schema.columns:
        for col, stats in schema.columns.items():
            null_color = "#ef4444" if stats.null_pct > 20 else "#22c55e"
            col_rows += f"""
            <tr>
              <td><code>{col}</code></td>
              <td>{stats.inferred_type.value}</td>
              <td style="color:{null_color}">{stats.null_pct:.1f}%</td>
              <td>{stats.unique_count:,}</td>
              <td>{'⚠️ Outliers' if stats.has_outliers else '✅ OK'}</td>
              <td>{'🔴 ID-like' if stats.is_id_like else '🟢 Informative'}</td>
            </tr>"""

    columns_html = f"""
        <table>
          <thead><tr>
            <th>Column</th><th>Type</th><th>Nulls</th>
            <th>Unique Values</th><th>Outliers</th><th>Predictive?</th>
          </tr></thead>
          <tbody>{col_rows}</tbody>
        </table>"""

    # ── Target Detection ────────────────────────────────────────────────────
    target_html = "<p>Not available.</p>"
    if target:
        conf_color = _quality_color(target.confidence * 100)
        target_html = f"""
          <div class="stats-grid">
            <div class="stat">
              <div class="stat-value" style="color:#6366f1">{target.predicted_target}</div>
              <div class="stat-label">Predicted Target Column</div>
            </div>
            <div class="stat">
              <div class="stat-value">{target.problem_type.value.replace('_',' ').title()}</div>
              <div class="stat-label">ML Task Type</div>
            </div>
            <div class="stat">
              <div class="stat-value" style="color:{conf_color}">{target.confidence*100:.0f}%</div>
              <div class="stat-label">Confidence</div>
            </div>
          </div>
          <p><strong>Reasoning:</strong> {target.reasoning}</p>
          <p><strong>Score breakdown:</strong>
            Heuristic={target.heuristic_score:.2f} |
            Statistical={target.statistical_score:.2f} |
            Semantic={target.semantic_score:.2f} |
            Positional={target.positional_score:.2f}
          </p>
          {'<p><strong>Alternative targets:</strong> ' + ', '.join(f'<code>{a}</code>' for a in target.alternative_targets) + '</p>' if target.alternative_targets else ''}
        """

    # ── Cleaning Summary ─────────────────────────────────────────────────────
    cleaning_html = "<p>Not available.</p>"
    if cleaning:
        cleaning_html = f"""
          <div class="stats-grid">
            <div class="stat"><div class="stat-value">{cleaning.duplicates_removed:,}</div><div class="stat-label">Duplicates Removed</div></div>
            <div class="stat"><div class="stat-value">{cleaning.nulls_imputed:,}</div><div class="stat-label">Nulls Imputed</div></div>
            <div class="stat"><div class="stat-value">{cleaning.outliers_handled:,}</div><div class="stat-label">Outliers Clipped</div></div>
            <div class="stat"><div class="stat-value">{cleaning.rows_before - cleaning.rows_after:,}</div><div class="stat-label">Rows Removed</div></div>
          </div>
          <h3>Operations Log</h3>
          <table>
            <thead><tr><th>Operation</th><th>Column</th><th>Details</th></tr></thead>
            <tbody>
              {''.join(f"<tr><td><code>{op.operation}</code></td><td>{op.column or '-'}</td><td>{op.details}</td></tr>" for op in cleaning.operations)}
            </tbody>
          </table>"""

    # ── Feature Engineering ──────────────────────────────────────────────────
    features_html = "<p>Not available.</p>"
    if features:
        features_html = f"""
          <div class="stats-grid">
            <div class="stat"><div class="stat-value">{features.original_feature_count}</div><div class="stat-label">Original Features</div></div>
            <div class="stat"><div class="stat-value">{features.engineered_feature_count}</div><div class="stat-label">After Engineering</div></div>
            <div class="stat"><div class="stat-value">{features.selected_feature_count}</div><div class="stat-label">Final Selected</div></div>
          </div>"""

    # ── Model Results ────────────────────────────────────────────────────────
    models_html = "<p>Not available.</p>"
    if models:
        model_rows = ""
        for m in models.models:
            is_best = "🏆 " if m.model_name == models.best_model else ""
            score_val = m.roc_auc or m.f1 or m.accuracy or m.r2 or 0.0
            score_metric = (
                "ROC-AUC" if m.roc_auc else
                "F1" if m.f1 else
                "Accuracy" if m.accuracy else
                "R²" if m.r2 else "—"
            )
            model_rows += f"""
            <tr {'style="background:#f0fdf4;font-weight:600"' if is_best else ''}>
              <td>{is_best}{m.model_name}</td>
              <td>{score_val:.4f} ({score_metric})</td>
              <td>{m.cv_score_mean:.4f} ± {m.cv_score_std:.4f}</td>
              <td>{m.training_time_seconds:.1f}s</td>
            </tr>"""

        models_html = f"""
          <p>Best model: {_badge(models.best_model, '#6366f1')} with score <strong>{models.best_score:.4f}</strong></p>
          <table>
            <thead><tr><th>Model</th><th>Test Score</th><th>CV Score (mean ± std)</th><th>Train Time</th></tr></thead>
            <tbody>{model_rows}</tbody>
          </table>"""

    # ── Feature Importance ───────────────────────────────────────────────────
    importance_html = "<p>Not available.</p>"
    if importance:
        total = sum(importance.values()) or 1.0
        importance_rows = ""
        for feat, score in list(importance.items())[:15]:
            pct = score / total * 100
            importance_rows += f"""
            <tr>
              <td><code>{feat}</code></td>
              <td>
                <div style="background:#e0e7ff;border-radius:4px;overflow:hidden">
                  <div style="background:#6366f1;height:16px;width:{min(pct*3,100):.0f}%"></div>
                </div>
              </td>
              <td>{pct:.1f}%</td>
            </tr>"""

        importance_html = f"""
          <table>
            <thead><tr><th>Feature</th><th>Importance</th><th>% Contribution</th></tr></thead>
            <tbody>{importance_rows}</tbody>
          </table>"""

    # ── Recommended Next Steps ───────────────────────────────────────────────
    next_steps = _generate_next_steps(run, quality)

    # ═══════════════════════════════════════════════════════════════════════
    # Assemble full HTML
    # ═══════════════════════════════════════════════════════════════════════
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AI Pipeline Report — {run.filename}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #f8fafc; color: #1e293b; line-height: 1.6; }}
  header {{ background: linear-gradient(135deg, #6366f1, #8b5cf6);
            color: white; padding: 40px; }}
  header h1 {{ font-size: 28px; margin-bottom: 8px; }}
  header p  {{ opacity: 0.85; font-size: 14px; }}
  main {{ max-width: 1100px; margin: 0 auto; padding: 32px 16px; }}
  .card {{ background: white; border-radius: 12px; padding: 28px;
           margin-bottom: 24px; box-shadow: 0 1px 4px rgba(0,0,0,.08); }}
  .card h2 {{ font-size: 18px; color: #6366f1; margin-bottom: 18px;
              padding-bottom: 10px; border-bottom: 2px solid #e0e7ff; }}
  .card h3 {{ font-size: 15px; margin: 18px 0 10px; color: #334155; }}
  .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px,1fr));
                 gap: 16px; margin-bottom: 20px; }}
  .stat {{ background: #f1f5f9; border-radius: 10px; padding: 16px; text-align: center; }}
  .stat-value {{ font-size: 24px; font-weight: 700; color: #1e293b; }}
  .stat-label {{ font-size: 12px; color: #64748b; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }}
  th {{ background: #f1f5f9; padding: 10px 12px; text-align: left;
        font-weight: 600; color: #475569; }}
  td {{ padding: 9px 12px; border-bottom: 1px solid #f1f5f9; }}
  tr:hover td {{ background: #f8fafc; }}
  code {{ background: #f1f5f9; padding: 2px 6px; border-radius: 4px;
          font-family: monospace; font-size: 12px; }}
  .next-steps li {{ margin: 8px 0 8px 20px; }}
  footer {{ text-align: center; padding: 24px; color: #94a3b8; font-size: 12px; }}
</style>
</head>
<body>
<header>
  <h1>🤖 AI Dataset Intelligence Report</h1>
  <p>File: <strong>{run.filename}</strong> &nbsp;|&nbsp;
     Run ID: <code style="background:rgba(255,255,255,.2);padding:2px 8px;border-radius:4px">{run.run_id[:8]}…</code> &nbsp;|&nbsp;
     Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}
  </p>
</header>
<main>
  {_section("📊 Dataset Overview", overview_html)}
  {_section("🔍 Column Analysis", columns_html)}
  {_section("🎯 Target Detection", target_html)}
  {_section("🧹 Data Cleaning", cleaning_html)}
  {_section("⚙️ Feature Engineering", features_html)}
  {_section("🏋️ Model Training Results", models_html)}
  {_section("🔬 Feature Importance (SHAP)", importance_html)}
  {_section("💡 Recommended Next Steps", next_steps)}
</main>
<footer>Generated by AI Dataset Intelligence Pipeline · {datetime.utcnow().year}</footer>
</body>
</html>"""

    return html


# ═══════════════════════════════════════════════════════════════════════════════
# JSON Report
# ═══════════════════════════════════════════════════════════════════════════════

def generate_json_report(run: PipelineRun, importance: dict[str, float]) -> dict:
    """Return a structured dict version of the report (serialisable to JSON)."""
    return {
        "run_id":         run.run_id,
        "filename":       run.filename,
        "generated_at":   datetime.utcnow().isoformat(),
        "quality_score":  run.dataset_quality_score,
        "dataset": {
            "rows":       run.schema.row_count    if run.schema else None,
            "columns":    run.schema.column_count if run.schema else None,
            "memory_mb":  run.schema.memory_usage_mb if run.schema else None,
            "duplicates_pct": run.schema.duplicate_pct if run.schema else None,
        },
        "target_detection": run.target_detection.model_dump() if run.target_detection else None,
        "cleaning":   run.cleaning_report.model_dump()   if run.cleaning_report else None,
        "features":   run.feature_report.model_dump()    if run.feature_report   else None,
        "models":     run.model_result.model_dump()      if run.model_result     else None,
        "feature_importance": importance,
    }


def save_reports(
    run: PipelineRun,
    importance: dict[str, float],
    output_dir: Path,
) -> dict[str, str]:
    """
    Save both HTML and JSON reports to disk.
    Returns dict of {format: file_path}.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"report_{run.run_id[:8]}"

    html_path = output_dir / f"{prefix}.html"
    json_path = output_dir / f"{prefix}.json"

    html_path.write_text(generate_html_report(run, importance), encoding="utf-8")
    json_path.write_text(
        json.dumps(generate_json_report(run, importance), indent=2, default=str),
        encoding="utf-8",
    )

    logger.info("Reports saved", html=str(html_path), json=str(json_path))
    return {"html": str(html_path), "json": str(json_path)}


# ═══════════════════════════════════════════════════════════════════════════════
# Next Steps Generator
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_next_steps(run: PipelineRun, quality: float) -> str:
    steps = []

    if quality < 70:
        steps.append("⚠️ Dataset quality is below 70 — consider collecting more data or reviewing data collection processes.")
    if run.schema and run.schema.duplicate_pct > 5:
        steps.append(f"🔁 {run.schema.duplicate_pct:.1f}% duplicate rows were found — investigate if this is expected.")
    if run.target_detection and run.target_detection.confidence < 0.7:
        steps.append("🎯 Target detection confidence is below 70% — manually confirm the target column before training.")
    if run.model_result:
        score = run.model_result.best_score
        if score < 0.7:
            steps.append("📈 Best model score is below 0.7 — try feature engineering, collecting more data, or hyperparameter tuning.")
        else:
            steps.append(f"✅ Best model ({run.model_result.best_model}) achieved a strong score of {score:.2f}. Ready for hyperparameter tuning.")
    if run.feature_report and run.feature_report.selected_feature_count < 5:
        steps.append("📉 Very few features selected — dataset may need more informative columns.")

    steps += [
        "🔧 Run hyperparameter tuning (Optuna or GridSearchCV) on the best model.",
        "📊 Collect more labelled data if model performance is insufficient.",
        "🚀 Deploy the exported pipeline using the provided Docker container.",
        "📋 Review the SHAP feature importance to understand which columns matter most.",
    ]

    items = "\n".join(f"<li>{s}</li>" for s in steps)
    return f'<ul class="next-steps">{items}</ul>'
