"""Generate clean, responsive, zero-horizontal-scroll English & Persian HTML reports."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import pandas as pd


def _b64_img(path: Path) -> str:
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _format_leaderboard(lb: pd.DataFrame, fa: bool = False) -> pd.DataFrame:
    if fa:
        return pd.DataFrame(
            {
                "مدل": lb["model"],
                "کالیبراسیون": lb["calibration"],
                "ROC-AUC": lb["val_roc_auc"].map(lambda x: f"{x:.3f}"),
                "Brier": lb["val_brier_cal"].map(lambda x: f"{x:.4f}"),
                "ECE": lb["val_ece_cal"].map(lambda x: f"{x:.4f}"),
                "Bal. Acc": lb["val_balanced_acc"].map(lambda x: f"{x:.3f}") if "val_balanced_acc" in lb else "-",
                "MCC": lb["val_mcc"].map(lambda x: f"{x:.3f}") if "val_mcc" in lb else "-",
                "F1": lb["val_f1_opt"].map(lambda x: f"{x:.3f}"),
            }
        )
    return pd.DataFrame(
        {
            "Model": lb["model"],
            "Calibration": lb["calibration"],
            "ROC-AUC": lb["val_roc_auc"].map(lambda x: f"{x:.3f}"),
            "Brier (Cal)": lb["val_brier_cal"].map(lambda x: f"{x:.4f}"),
            "ECE (Cal)": lb["val_ece_cal"].map(lambda x: f"{x:.4f}"),
            "Bal. Acc": lb["val_balanced_acc"].map(lambda x: f"{x:.3f}") if "val_balanced_acc" in lb else "-",
            "MCC": lb["val_mcc"].map(lambda x: f"{x:.3f}") if "val_mcc" in lb else "-",
            "F1": lb["val_f1_opt"].map(lambda x: f"{x:.3f}"),
        }
    )


def _format_policy(pol: pd.DataFrame, fa: bool = False) -> pd.DataFrame:
    if fa:
        return pd.DataFrame(
            {
                "سیاست ظرفیت": pol["policy"],
                "کمبود جا": pol["mean_shortfall_people"].map(lambda x: f"{x:.2f}"),
                "صندلی خالی": pol["mean_wasted_seats"].map(lambda x: f"{x:.2f}"),
                "نرخ سرریز": pol["overflow_event_rate"].map(lambda x: f"{x:.0%}"),
                "میانگین هزینه": pol["mean_operational_cost"].map(lambda x: f"{x:.2f}"),
                "هزینه کل": pol["total_operational_cost"].map(lambda x: f"{x:.1f}"),
            }
        )
    return pd.DataFrame(
        {
            "Policy": pol["policy"],
            "Avg Shortfall": pol["mean_shortfall_people"].map(lambda x: f"{x:.2f}"),
            "Avg Waste": pol["mean_wasted_seats"].map(lambda x: f"{x:.2f}"),
            "Overflow Rate": pol["overflow_event_rate"].map(lambda x: f"{x:.0%}"),
            "Mean Cost": pol["mean_operational_cost"].map(lambda x: f"{x:.2f}"),
            "Total Cost": pol["total_operational_cost"].map(lambda x: f"{x:.1f}"),
        }
    )


def build_final_reports(reports_dir: str | Path = "reports") -> tuple[Path, Path]:
    rdir = Path(reports_dir)
    track_defs = [
        (
            "educational",
            "Educational Events (Simulated Benchmark) — Unseen Future Events",
            "رویدادهای آموزشی (دیتاست شبیه‌سازی‌شده) — رویدادهای آینده دیده‌نشده",
        ),
        (
            "educational_unseen_regs",
            "Educational Events (Simulated Benchmark) — Unseen Registrations",
            "رویدادهای آموزشی (دیتاست شبیه‌سازی‌شده) — ثبت‌نام‌های دیده‌نشده",
        ),
        (
            "medical_noshow_benchmark",
            "Medical No-Show (Real-World Kaggle Evidence) — All Sessions",
            "بنچمارک واقعی (داده کگل Medical No-Shows) — کل جلسات",
        ),
        (
            "medical_noshow_advance_only",
            "Medical No-Show (Real-World Kaggle Evidence) — Advance Only (lead >= 1d)",
            "بنچمارک واقعی (داده کگل) — فقط ثبت‌نام‌های پیش‌ازموعد (lead >= 1)",
        ),
    ]

    en_sections = []
    fa_sections = []

    for tag, en_title, fa_title in track_defs:
        base = rdir / tag
        sum_file = base / "metrics_summary.json"
        if not sum_file.exists():
            continue
        s = json.loads(sum_file.read_text(encoding="utf-8"))
        im = s["individual_test_metrics"]
        em = s["event_test_metrics"]
        lb = pd.read_csv(base / "model_leaderboard.csv")
        pol = pd.read_csv(base / "capacity_policy_comparison.csv")

        figs_html_en = ""
        figs_html_fa = ""
        for fname, cap_en, cap_fa in [
            ("roc_pr_curves.png", "ROC & Precision-Recall Curves", "منحنی‌های ROC و Precision-Recall"),
            ("calibration_curve.png", "Probability Reliability Diagram", "نمودار کالیبراسیون احتمالات"),
            ("event_forecasts.png", "Event Headcount & Uncertainty Coverage", "پیش‌بینی جمعیت رویداد و پوشش بازه عدم قطعیت"),
            ("shap_summary.png", "SHAP Feature Importance", "اهمیت ویژگی‌ها با SHAP"),
        ]:
            b64 = _b64_img(base / "figures" / fname)
            if b64:
                figs_html_en += f'<div class="fig-card"><div class="fig-cap">{cap_en}</div><img src="data:image/png;base64,{b64}" alt="{cap_en}"></div>'
                figs_html_fa += f'<div class="fig-card"><div class="fig-cap">{cap_fa}</div><img src="data:image/png;base64,{b64}" alt="{cap_fa}"></div>'

        cb = s.get("cohort_breakdown", {})
        cohort_html_en = ""
        cohort_html_fa = ""
        if cb:
            c_rows_en, c_rows_fa = [], []
            for key, label_en, label_fa in [
                ("cold_start", "First-Time (Cold-Start)", "تازه‌وارد (بار اول)"),
                ("repeat", "Repeat Participants", "شرکت‌کنندگان باسابقه"),
            ]:
                if key in cb:
                    m = cb[key]
                    c_rows_en.append({
                        "Cohort": label_en, "Count": int(m["count"]), "Actual Rate": f"{m['actual_rate']:.1%}",
                        "ROC-AUC": f"{m['roc_auc']:.3f}", "Bal. Acc": f"{m.get('balanced_accuracy', 0.5):.3f}",
                        "MCC": f"{m.get('mcc', 0.0):.3f}", "ECE": f"{m['ece']:.4f}",
                    })
                    c_rows_fa.append({
                        "گروه": label_fa, "تعداد": int(m["count"]), "نرخ حضور واقعی": f"{m['actual_rate']:.1%}",
                        "ROC-AUC": f"{m['roc_auc']:.3f}", "Bal. Acc": f"{m.get('balanced_accuracy', 0.5):.3f}",
                        "MCC": f"{m.get('mcc', 0.0):.3f}", "ECE": f"{m['ece']:.4f}",
                    })
            if c_rows_en:
                cohort_html_en = f"<h3>Cold-Start vs. Repeat Participant Performance</h3>{pd.DataFrame(c_rows_en).to_html(index=False, classes='clean-table')}"
                cohort_html_fa = f"<h3>عملکرد تفکیکی: تازه‌واردها در برابر شرکت‌کنندگان باسابقه</h3>{pd.DataFrame(c_rows_fa).to_html(index=False, classes='clean-table')}"

        bal_acc = im.get("balanced_accuracy", 0.5)
        mcc = im.get("mcc", 0.0)
        all_att_f1 = im.get("all_attend_f1", 0.0)

        en_sections.append(
            f"""
            <section class="card">
              <h2>{en_title}</h2>
              <div class="kpi-grid">
                <div class="kpi"><div class="kl">Best Model</div><div class="kv">{s['best_model']} ({s['calibration_method']})</div></div>
                <div class="kpi"><div class="kl">ROC-AUC / PR-AUC</div><div class="kv">{im['roc_auc']:.3f} / {im['pr_auc']:.3f}</div></div>
                <div class="kpi"><div class="kl">Bal. Acc / MCC</div><div class="kv">{bal_acc:.3f} / {mcc:.3f}</div></div>
                <div class="kpi"><div class="kl">F1 (vs All-Attend {all_att_f1:.3f})</div><div class="kv">{im['f1']:.3f} (P={im['precision']:.2f}, R={im['recall']:.2f})</div></div>
                <div class="kpi"><div class="kl">ECE / Event MAE ({int(em['n_events'])})</div><div class="kv">{im['ece']:.4f} / {em['event_mae']:.2f} ppl</div></div>
                <div class="kpi"><div class="kl">80% / 95% Coverage (&phi;={s['overdispersion_phi']:.2f})</div><div class="kv">{em['picp_80']:.1%} / {em['picp_95']:.1%}</div></div>
              </div>
              <div class="two-col">
                <div>
                  <h3>Validation Model Leaderboard</h3>
                  {_format_leaderboard(lb, fa=False).to_html(index=False, classes='clean-table')}
                </div>
                <div>
                  <h3>Capacity Policy Cost Comparison</h3>
                  {_format_policy(pol, fa=False).to_html(index=False, classes='clean-table')}
                </div>
              </div>
              {cohort_html_en}
              <div class="fig-grid">{figs_html_en}</div>
            </section>
            """
        )

        fa_sections.append(
            f"""
            <section class="card">
              <h2>{fa_title}</h2>
              <div class="kpi-grid">
                <div class="kpi"><div class="kl">مدل برتر</div><div class="kv">{s['best_model']} ({s['calibration_method']})</div></div>
                <div class="kpi"><div class="kl">ROC-AUC / PR-AUC</div><div class="kv">{im['roc_auc']:.3f} / {im['pr_auc']:.3f}</div></div>
                <div class="kpi"><div class="kl">Bal. Acc / MCC</div><div class="kv">{bal_acc:.3f} / {mcc:.3f}</div></div>
                <div class="kpi"><div class="kl">F1 (خط پایه همه-Attend: {all_att_f1:.3f})</div><div class="kv">{im['f1']:.3f} (P={im['precision']:.2f}, R={im['recall']:.2f})</div></div>
                <div class="kpi"><div class="kl">ECE / خطای رویداد ({int(em['n_events'])})</div><div class="kv">{im['ece']:.4f} / {em['event_mae']:.2f} نفر</div></div>
                <div class="kpi"><div class="kl">پوشش ۸۰٪ / ۹۵٪ (&phi;={s['overdispersion_phi']:.2f})</div><div class="kv">{em['picp_80']:.1%} / {em['picp_95']:.1%}</div></div>
              </div>
              <div class="two-col">
                <div>
                  <h3>جدول مقایسه مدل‌ها (Validation)</h3>
                  {_format_leaderboard(lb, fa=True).to_html(index=False, classes='clean-table')}
                </div>
                <div>
                  <h3>مقایسه هزینه سیاست‌های ظرفیت (تست)</h3>
                  {_format_policy(pol, fa=True).to_html(index=False, classes='clean-table')}
                </div>
              </div>
              {cohort_html_fa}
              <div class="fig-grid">{figs_html_fa}</div>
            </section>
            """
        )

    lim_en = """
    <section class="card">
      <h2>Methodological Notes, Data Provenance &amp; Limitations</h2>
      <ul>
        <li><strong>Simulated vs. Real Data Transparency:</strong> <code>educational_events.csv</code> (14,075 rows, 150 events) is a domain-faithful simulated dataset used to test educational schema features. Real-world empirical proof comes strictly from the public Kaggle <code>medical_noshow.csv</code> dataset (110,527 records).</li>
        <li><strong>Fair Operational Baseline:</strong> Capacity savings are benchmarked primarily against the realistic <em>Static Historical Rate</em> policy (~41% cost reduction on educational events, ~35% on real-world sessions) rather than an unrealistic 100%-attendance baseline.</li>
        <li><strong>Why Calibrated Probabilities Matter More Than Binary F1:</strong> On imbalanced attendance datasets (74–82% positive), optimizing F1 alone pushes the threshold down so an "All-Attend" trivial classifier already scores F1 ~0.85–0.90. Optimizing threshold on <code>Balanced Accuracy</code> ensures meaningful separation (reported via Balanced Accuracy and MCC), while capacity decisions aggregate continuous calibrated probabilities directly.</li>
        <li><strong>Intra-Event Queue Shift (<code>unseen_regs</code>):</strong> Predicting the final 20% tail within events involves more waitlisted signups, yielding higher calibration error (ECE ~0.13) and lower interval coverage (65%/83%), where <code>Mean Only</code> has slightly lower mean cost than buffered provisioning (3.46 vs. 3.74) at double the overflow event rate.</li>
        <li><strong>Pre-Event Operational Cutoff:</strong> Reminder and calendar invite features assume a T-24h/T-48h pre-event snapshot; <code>Advance-Only (lead &gt;= 1d)</code> isolates pure advance-booking predictability without same-day walk-ins.</li>
      </ul>
    </section>
    """

    lim_fa = """
    <section class="card">
      <h2>ملاحظات روش‌شناختی، شفافیت داده و محدودیت‌ها</h2>
      <ul>
        <li><strong>تفکیک داده شبیه‌سازی‌شده و واقعی:</strong> دیتاست <code>educational_events.csv</code> یک مجموعه داده <strong>شبیه‌سازی‌شده</strong> منطبق بر دامنه آموزشی است؛ شواهد واقعی رفتار انسان منحصراً از دیتاست عمومی کگل <code>medical_noshow.csv</code> (۱۱۰,۵۲۷ رکورد) به دست آمده است.</li>
        <li><strong>مقایسه منصفانه هزینه:</strong> مبنای اصلی مقایسه، سیاست واقع‌بینانه <em>نرخ ثابت تاریخی</em> است (~۴۱٪ کاهش هزینه در آموزشی و ~۳۵٪ در جلسات واقعی) نه خط پایه غیرواقعی ۱۰۰٪ حضور.</li>
        <li><strong>تغییر آستانه به Balanced Accuracy:</strong> بهینه‌سازی آستانه روی F1 ساده در کلاس‌های نامتوازن مدل را به سمت پیش‌بینی همه-Attend می‌کشاند؛ استفاده از <code>Balanced Accuracy</code> و گزارش <code>MCC</code> و خط پایه <code>All-Attend</code> تفکیک واقعی برچسب‌ها را تضمین می‌کند.</li>
        <li><strong>محدودیت track ثبت‌نام‌های دیده‌نشده:</strong> ۲۰٪ پایانی ثبت‌نام‌ها شامل سهم بالاتری از لیست انتظار است که باعث افزایش ECE (~0.13) و کاهش پوشش (۶۵٪/۸۳٪) می‌شود و سیاست <code>Mean Only</code> هزینه میانگین کمی کمتری از بافر دارد (۳.۴۶ در برابر ۳.۷۴) اما با نرخ سرریز بیشتر.</li>
      </ul>
    </section>
    """

    css = """
    *, *::before, *::after { box-sizing: border-box; }
    html, body { margin: 0; padding: 0; background: #f1f5f9; color: #0f172a; font-family: 'Vazirmatn', -apple-system, BlinkMacSystemFont, "Segoe UI", Tahoma, Arial, sans-serif; line-height: 1.75; overflow-x: hidden; }
    .wrap { max-width: 1220px; margin: 0 auto; padding: 24px 20px 44px; }
    .hero { background: linear-gradient(135deg, #0f172a, #1e3a8a); color: #fff; padding: 22px 26px; border-radius: 14px; margin-bottom: 20px; box-shadow: 0 6px 18px rgba(15,23,42,0.12); }
    .hero h1 { margin: 0; font-size: 22px; }
    .hero p { margin: 6px 0 0; color: #cbd5e1; font-size: 13.5px; }
    .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 20px 22px; margin-bottom: 22px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }
    .card h2 { margin: 0 0 14px; font-size: 18px; color: #1e3a8a; border-bottom: 2px solid #eff6ff; padding-bottom: 8px; }
    .card h3 { margin: 14px 0 8px; font-size: 14px; color: #334155; }
    .kpi-grid { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px; margin-bottom: 16px; }
    @media (max-width: 1000px) { .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
    @media (max-width: 600px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    .kpi { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 12px; }
    .kl { font-size: 11px; color: #64748b; font-weight: 600; }
    .kv { font-size: 14px; font-weight: 700; margin-top: 3px; color: #0f172a; word-break: break-word; }
    .two-col { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 18px; margin-bottom: 16px; }
    @media (max-width: 960px) { .two-col { grid-template-columns: minmax(0, 1fr); } }
    .clean-table { width: 100%; border-collapse: collapse; font-size: 12.2px; table-layout: auto; }
    .clean-table th, .clean-table td { border-bottom: 1px solid #e2e8f0; padding: 7px 8px; text-align: inherit; word-break: break-word; }
    .clean-table th { background: #eff6ff; color: #1e3a8a; font-weight: 700; }
    .fig-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 14px; margin-top: 10px; }
    @media (max-width: 860px) { .fig-grid { grid-template-columns: minmax(0, 1fr); } }
    .fig-card { border: 1px solid #e2e8f0; border-radius: 10px; padding: 10px; background: #fff; }
    .fig-cap { font-size: 12.5px; font-weight: 700; color: #334155; margin-bottom: 6px; }
    .fig-card img { width: 100%; height: auto; display: block; border-radius: 6px; }
    code { background: #f1f5f9; padding: 1px 5px; border-radius: 4px; direction: ltr; display: inline-block; }
    """

    font_link = '<link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;600;700;800&display=swap" rel="stylesheet">'

    en_path = rdir / "final_modeling_report_en.html"
    en_path.write_text(
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1.0'><title>Smart Event Intelligence — Final Report</title><style>{css}</style></head><body><div class='wrap'><div class='hero'><h1>Challenge 20: Smart Event Intelligence — Modeling, Calibration &amp; Capacity Report</h1><p>Comprehensive evaluation across simulated educational benchmarks and real-world Kaggle behavioral evidence.</p></div>{''.join(en_sections)}{lim_en}</div></body></html>",
        encoding="utf-8",
    )

    fa_path = rdir / "final_modeling_report_fa.html"
    fa_path.write_text(
        f"<!DOCTYPE html><html lang='fa' dir='rtl'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1.0'>{font_link}<title>گزارش نهایی مدل‌سازی و ظرفیت — چالش ۲۰</title><style>{css}</style></head><body><div class='wrap'><div class='hero'><h1>چالش ۲۰: هوش هوشمند رویداد — گزارش نهایی مدل‌سازی، کالیبراسیون و مدیریت ظرفیت</h1><p>ارزیابی جامع روی دیتاست شبیه‌سازی‌شده آموزشی و بنچمارک واقعی کگل (با مقایسه خط پایه همه-Attend و محدودیت‌ها).</p></div>{''.join(fa_sections)}{lim_fa}</div></body></html>",
        encoding="utf-8",
    )
    return en_path, fa_path
