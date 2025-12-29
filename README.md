# Trustworthy AI Playbook for SMEs

A practical, hands-on repository that helps small and medium-sized enterprises (SMEs) understand and apply ethical AI practices. It uses a simple loan approval classifier to show how bias appears, how to measure fairness, how to mitigate it, and how to explain model decisions.

This project is designed to accompany a talk on **Making AI Responsible and Compliant**. You can run the notebooks end-to-end or reuse the scripts in your own internal prototypes.

## Why this matters for SMEs

Ethical AI is not only about values. It reduces real business risk:

- **Fairness**: avoids discriminatory outcomes and protects brand trust.
- **Transparency**: improves accountability and supports human oversight.
- **Explainability**: helps answer customer and regulator questions.
- **Data protection**: aligns with GDPR and other privacy obligations.

A smaller team can still build trustworthy AI by being deliberate about data, model behavior, and documentation.

## Use case A: Loan approval prediction

We use a synthetic dataset that includes:

- Applicant features: income, age, credit score, debt ratio, prior defaults
- Sensitive attributes: gender and ethnicity
- Target label: loan approval

The data includes *simulated historical bias* that makes approvals less likely for certain groups. This lets us demonstrate how unfairness can appear even when the model is technically accurate.

## Use case B: Job screening classifier

An optional notebook demonstrates CV-based shortlisting with features such as experience, education level, and name origin. This use case highlights how proxy signals can lead to unfair outcomes in hiring pipelines.

## Repository structure

- `notebooks/01_data_prep_and_modeling.ipynb`: build a baseline model and measure performance
- `notebooks/02_fairness_analysis.ipynb`: audit fairness across sensitive groups
- `notebooks/03_mitigation_strategies.ipynb`: apply mitigation methods and compare tradeoffs
- `notebooks/04_explainability.ipynb`: explain model predictions with SHAP
- `notebooks/05_job_screening_use_case.ipynb`: optional job screening scenario
- `scripts/data.py`: synthetic data generator and train/test split helper
- `scripts/modeling.py`: model training and evaluation helpers
- `scripts/fairness.py`: fairness metric calculations and plots
- `scripts/mitigation.py`: reweighing and threshold optimization
- `scripts/explainability.py`: SHAP helpers
- `MODEL_CARD.md`: template for documenting models in an audit-ready way

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Open the notebooks in order.

## CLI-only execution (run notebooks one by one)

```bash
source .venv/bin/activate
```

```bash
jupyter nbconvert --execute --to notebook --inplace notebooks/01_data_prep_and_modeling.ipynb
```

```bash
jupyter nbconvert --execute --to notebook --inplace notebooks/02_fairness_analysis.ipynb
```

```bash
jupyter nbconvert --execute --to notebook --inplace notebooks/03_mitigation_strategies.ipynb
```

```bash
jupyter nbconvert --execute --to notebook --inplace notebooks/04_explainability.ipynb
```

```bash
jupyter nbconvert --execute --to notebook --inplace notebooks/05_job_screening_use_case.ipynb
```

## What ethical AI means in practice

Ethical AI is not an abstract concept. In day-to-day work, it means:

- **Fairness**: similar people should receive similar outcomes regardless of protected attributes.
- **Transparency**: you can show how a model makes decisions and what data it used.
- **Explainability**: you can provide human-understandable reasons for an outcome.
- **Accountability**: a named owner can trace model changes, tests, and decisions.
- **Data protection**: personal and sensitive data are handled lawfully and securely.

## Fairness metrics explained

We use three common metrics. Each answers a different question:

### 1) Demographic Parity Difference
- **What it shows**: the gap in selection rates (approval rates) across groups.
- **When to use**: for policies where equal access is the goal.
- **How to interpret**: values near 0 are better. Large gaps indicate uneven access.

### 2) Demographic Parity Ratio
- **What it shows**: the ratio of selection rates between groups.
- **When to use**: for compliance rules like the 80% rule in hiring/credit contexts.
- **How to interpret**: values near 1 are better. Below 0.8 is often considered high risk.

### 3) Equalized Odds Difference
- **What it shows**: whether error rates (false positives and false negatives) are similar across groups.
- **When to use**: when you want consistent error patterns across groups.
- **How to interpret**: values near 0 are better. High gaps mean one group is more likely to be wrongly approved or rejected.

## How to interpret results

Use this as a plain-language guide during your talk or internal reviews:

- **Notebook 01 (baseline modeling)**: good accuracy or ROC AUC does not guarantee fairness. Treat it as a starting point, not a final verdict.
- **Notebook 02 (fairness analysis)**: look for large gaps in demographic parity or equalized odds. Those indicate uneven access or uneven error rates across groups.
- **Notebook 03 (mitigation)**: compare fairness metrics before and after mitigation. A small accuracy drop in exchange for large fairness gains is often a reasonable tradeoff.
- **Notebook 04 (explainability)**: SHAP summary shows the most influential features overall; the waterfall plot explains a single decision. If sensitive or proxy features dominate, this is a transparency and fairness risk.
- **Notebook 05 (job screening)**: pay special attention to `name_origin` as a proxy attribute. If it drives gaps, consider mitigation or feature removal.

## SME-friendly guidance

- **Start with transparency**: document the dataset, the target label, and the intended use.
- **Measure before you decide**: fairness metrics make bias visible.
- **Expect tradeoffs**: improving fairness can reduce accuracy. This is normal and must be documented.
- **Use explainability**: SHAP helps you explain why someone was approved or rejected.
- **Track accountability**: use a simple model card or internal note capturing data, tests, and decisions.

## Practical compliance considerations

This repository is not legal advice, but it maps to common regulatory themes:

- **GDPR**: emphasizes lawful data use, transparency, and the right to explanation.
- **EU AI Act (upcoming)**: focuses on risk management, data governance, and fairness testing for high-risk systems.
- **Sector rules**: finance and hiring often have extra fairness expectations.

## Tradeoffs to highlight in your talk

- Accuracy vs fairness: a highly accurate model can still be discriminatory.
- Ease vs rigor: simple tests are better than no tests, but deeper audits may be needed.
- Speed vs accountability: fast ML delivery can increase legal or reputational risk.

## License

MIT License. See `LICENSE`.
