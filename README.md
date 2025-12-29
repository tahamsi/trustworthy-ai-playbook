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

## Metrics by ethical consideration

This repo uses different metrics for each ethical consideration. The goal is not to "optimize one number", but to make tradeoffs explicit and auditable. The metrics below are the ones discussed in the notebooks and scripts, plus a minimal set of supporting measurements that help SMEs assess transparency, explainability, accountability, and data protection in practice.

### Fairness
We use three common group-fairness metrics, each answering a different question. These are standard in the fairness literature (Hardt et al., 2016; Feldman et al., 2015).

1) **Demographic parity difference**
- **What it shows**: the gap in selection rates (approval rates) across groups.
- **When to use**: for policies where equal access is the goal.
- **How to interpret**: values near 0 are better. Large gaps indicate uneven access.

2) **Demographic parity ratio**
- **What it shows**: the ratio of selection rates between groups.
- **When to use**: for compliance rules like the 80% rule in hiring/credit contexts.
- **How to interpret**: values near 1 are better. Below 0.8 is often considered high risk.

3) **Equalized odds difference**
- **What it shows**: whether error rates (false positives and false negatives) are similar across groups.
- **When to use**: when you want consistent error patterns across groups.
- **How to interpret**: values near 0 are better. High gaps mean one group is more likely to be wrongly approved or rejected.

Optional extensions if you need deeper audits:
- **Equal opportunity difference**: focuses on true positive rate parity for the favored class (Hardt et al., 2016).
- **Individual fairness (similarity consistency)**: similar inputs should receive similar outputs (Dwork et al., 2012).

### Transparency
Transparency is about making data and model behavior visible. The most practical metrics here are coverage and fidelity measures backed by documentation standards (Gebru et al., 2018; Mitchell et al., 2019).

- **Documentation coverage**: percentage of required fields completed in a dataset datasheet and model card. This measures how much of the required transparency information is present and reviewable.
- **Lineage completeness**: share of features with traceable data sources and preprocessing steps. Missing lineage reduces auditability and trust.
- **Global surrogate fidelity**: accuracy or R2 of a simple surrogate model that approximates the production model. Higher fidelity means decision logic is easier to summarize for stakeholders.

### Explainability
Explainability metrics evaluate how reliable and useful the explanations are, not just whether you can produce them. The two most important dimensions are fidelity and stability (Ribeiro et al., 2016; Lundberg and Lee, 2017; Alvarez-Melis and Jaakkola, 2018).

- **Local fidelity**: agreement between the explanation model (e.g., SHAP or LIME) and the original model around a prediction. Low fidelity means the explanation can be misleading.
- **Stability (robustness)**: how much the explanation changes under small input perturbations. Large swings indicate fragile explanations that are hard to trust.
- **Sparsity/complexity**: number of features used in the explanation. Shorter explanations are easier for humans to verify, but may hide interactions.

### Accountability
Accountability is about ownership, evidence, and traceability. It is typically measured as process completeness rather than pure ML performance (Mitchell et al., 2019; Arnold et al., 2019).

- **Audit trail coverage**: fraction of model changes linked to a documented ticket, dataset version, and evaluation report.
- **Test evidence completeness**: percentage of required evaluations completed (performance, fairness, robustness, privacy) before deployment.
- **Owner and reviewer assignment rate**: share of model releases with a named owner and reviewer sign-off.

### Data protection
Data protection metrics help quantify privacy risk and compliance posture. The most widely used are differential privacy and re-identification risk measures (Dwork et al., 2006; Sweeney, 2002; Machanavajjhala et al., 2007; Shokri et al., 2017).

- **Differential privacy epsilon (and delta)**: smaller epsilon means stronger privacy guarantees for training data.
- **Membership inference risk**: attack success rate or AUC for membership inference attacks; lower is safer.
- **k-anonymity and l-diversity**: minimum anonymity group size and diversity of sensitive values in released data.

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

## References

- Dwork, C., Hardt, M., Pitassi, T., Reingold, O., and Zemel, R. (2012). "Fairness Through Awareness." ITCS.
- Feldman, M., Friedler, S. A., Moeller, J., Scheidegger, C., and Venkatasubramanian, S. (2015). "Certifying and Removing Disparate Impact." KDD.
- Hardt, M., Price, E., and Srebro, N. (2016). "Equality of Opportunity in Supervised Learning." NeurIPS.
- Gebru, T., et al. (2018). "Datasheets for Datasets." arXiv:1803.09010.
- Mitchell, M., et al. (2019). "Model Cards for Model Reporting." FAT*.
- Arnold, M., et al. (2019). "FactSheets: Increasing Trust in AI Services through Supplier's Declarations of Conformity." IEEE.
- Ribeiro, M. T., Singh, S., and Guestrin, C. (2016). "Why Should I Trust You?" KDD.
- Lundberg, S. M., and Lee, S.-I. (2017). "A Unified Approach to Interpreting Model Predictions." NeurIPS.
- Alvarez-Melis, D., and Jaakkola, T. S. (2018). "On the Robustness of Interpretability Methods." NeurIPS.
- Dwork, C., McSherry, F., Nissim, K., and Smith, A. (2006). "Calibrating Noise to Sensitivity in Private Data Analysis." TCC.
- Sweeney, L. (2002). "k-Anonymity: A Model for Protecting Privacy." IJUFKS.
- Machanavajjhala, A., et al. (2007). "l-Diversity: Privacy Beyond k-Anonymity." TKDD.
- Shokri, R., et al. (2017). "Membership Inference Attacks Against Machine Learning Models." IEEE S&P.

## License

MIT License. See `LICENSE`.
