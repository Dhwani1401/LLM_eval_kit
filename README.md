# evalkit

Lightweight evals for LLM apps. Define test cases in YAML, run them across **models and prompts**, and compare **quality, cost and latency**. Calibrate LLM-as-judge scorers against human labels, and fail CI when quality regresses.

## Why
Prompt and model changes silently break LLM apps. evalkit turns "it seems fine" into a number you can gate a pull request on.

## Quickstart
```bash
pip install -e ".[dev]"            # add ,anthropic or ,openai for real providers
evalkit run examples/suite.yaml --out run.json
evalkit report run.json --html report.html
evalkit compare baselines/demo.json run.json --max-drop 0.02   # exit 1 on regression
evalkit calibrate examples/judge_labels.yaml --judge anthropic:<model-id>
```

## Suite format
```yaml
models: [anthropic:<model-id>, openai:<model-id>]
judge_model: anthropic:<model-id>
prompts:
  - { id: v1, template: "Classify the ticket: {{text}}" }
cases:
  - id: billing-1
    vars: { text: "I was charged twice" }
    asserts:
      - { type: contains, value: billing }
      - { type: llm_judge, rubric: "Gives exactly one category and no extra prose." }
pricing:   # USD per million tokens, from your provider's price page
  anthropic:<model-id>: { input_per_mtok: 0, output_per_mtok: 0 }
```
Assertions: `exact`, `contains`, `not_contains`, `regex`, `max_chars`, `json_valid`, `json_field`, `llm_judge`. A case passes only if every assertion passes.

## Architecture
```
suite.yaml -> config -> runner (threads) -> providers (Anthropic | OpenAI | mock)
                              |                    
                              +-> scorers (rule-based + llm_judge) -> run.json
run.json -> report (md/html) | compare (CI gate) ;  labeled.yaml -> calibrate (agreement, Cohen's kappa)
```

## Results
_Fill in as you build: judge-human agreement and kappa on N labeled examples; regressions caught in CI; cost/latency comparisons across models._

## What I'd do differently
_Fill in honestly after real runs._

## Roadmap
- [ ] Multi-sample runs with confidence intervals
- [ ] Dashboard (FastAPI + Postgres + React)
- [ ] Prompt caching and token accounting per provider
- [ ] Pairwise (A/B) judging with position-bias control
