
# ExplaWenWeng Markets: Rule-Based LLM Agent

An LLM-based agent for explaining abnormal stock returns following quarterly earnings announcements.

This repository contains my implementation of **Strategy B**, developed and evaluated in the Explaining Markets competition.

The project focuses on extracting financial signals from earnings call facts and translating them into a predicted percentile of the market reaction.

**Note:** Strategy A results presented below come from the existing Explaining Markets benchmark. Strategy A was not implemented as part of this repository.

## What We built

We implemented a three-stage prediction pipeline using **Mistral Large**:

1. **Industry classification:** Map each company to one of the 12 Fama-French industry groups.
2. **Rule-based analysis:** Evaluate earnings call facts against a set of financial and textual signals, adjusting the baseline percentile accordingly.
3. **Consistency check:** Review the prediction against the supplied facts. Predictions flagged as insufficiently supported are reset to the neutral value of `0.50`.

The agent uses:
- Management guidance revisions.
- Gross margin relative to industry benchmarks.
- Revenue growth and contraction.
- Weak or cautious management language.
- Adjustments for non-recurring accounting items.

### Industry benchmarks

We constructed industry-level benchmarks using 2025 Compustat data accessed through WRDS.

The dataset includes median gross margins and ROE across 12 Fama-French industries. ROE was derived using the DuPont decomposition.

### Instruction development

The rule set was developed through an iterative instruction-generation and validation process combining ideas from:

- **GEPA (Genetic-Pareto):** Reflective instruction optimization and candidate selection.
- **ACE (Agentic Context Engineering):** Incremental development of a structured set of rules.

The development process used 6,134 historical events from Q4 2025 to Q2 2026, with chronological separation between training and validation data.

## Evaluation

The final evaluation was conducted in real time on **561 earnings announcement events from Q3 2026**.

The target variable is the quarterly cross-sectional percentile of a stock's one-day excess return relative to VTI:

- `0.00`: Most negative market reaction.
- `0.50`: Median market reaction.
- `1.00`: Most positive market reaction.

Model performance is measured by the increase in R-squared over a baseline regression using earnings surprise alone.

### Results

| Strategy | Model | Input | R² | ΔR² |
|---|---|---|---:|---:|
| Earnings surprise baseline | - | - | 0.098 | - |
| Strategy A (benchmark) | Gemini Flash | Full transcript | 0.235 | 0.138 |
| Strategy A (benchmark) | Gemini Flash | Extracted facts | 0.232 | 0.135 |
| Strategy A (benchmark) | GPT-5 nano | Full transcript | 0.189 | 0.091 |
| Strategy A (benchmark) | GPT-5 nano | Extracted facts | 0.201 | 0.103 |
| **Strategy B (this repository)** | **Mistral Large** | **Facts + industry benchmarks** | **0.154** | **0.056** |

Strategy A figures are reported by Explaining Markets and are included strictly as external benchmarks. Only Strategy B was implemented in this repository.

### Key findings

- **Positive explanatory contribution:** Strategy B increased R² from 0.098 to 0.154, an improvement of 0.056.
- **Statistical significance:** The improvement was statistically significant (F = 36.9).
- **External benchmark comparison:** Strategy A achieved higher R² values (0.189 to 0.235). However, the comparison is not controlled because the strategies use different models and instruction workflows.
- **Industry benchmarks:** Their independent contribution could not be established, as a separate experiment without industry benchmarks was not conducted.

Overall, the implemented agent demonstrated that a structured, rule-based LLM workflow can extract additional explanatory information from earnings call data beyond conventional earnings surprise.

## Tech Stack

- Python
- Mistral Large API
- Modal
- FastAPI
- Pandas / NumPy
- Statistical modeling and regression analysis
- WRDS / Compustat

## Project Structure

```text
predict.py                 Strategy B prediction logic
modal_app.py               FastAPI application and webhook handler
src/explaining_markets/    API client, signature verification and helpers
tests/                     Prediction and webhook verification tests
```

## Running

Install dependencies:

```bash
uv sync
```

Configure the required API credentials in `.env` using `.env.example` as a template.

Run the tests:

```bash
uv run pytest
```

Deploy to Modal:

```bash
uv run modal deploy modal_app.py
```

The deployed application receives signed competition webhooks, verifies incoming events, executes `predict(event)` and submits predictions to the Explaining Markets API.

---

*All reported R^2 values refer to the Q3 2026 evaluation. Strategy B results originate from this implementation, while Strategy A results are external platform benchmarks.*
