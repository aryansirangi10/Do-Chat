# DocChat RAG & Citation Evaluation Report (`rag_5d6eac57`)

- **Dataset**: `synthetic_golden_v1.0` (SHA-256: `a98e7b9c9fea18b3...`, **12 QA items**, origin: **synthetic**)
- **LLM mode**: `deterministic_oracle` | **LLM judge mode**: `disabled`
- **Important note**: Deterministic oracle mode validates citation/metric wiring; it is **not** a live Gemini quality score.

| Metric Group | Metric | Score |
|---|---|---:|
| Deterministic | Faithfulness (lexical proxy) | 0.8667 |
| Deterministic | Answer relevancy (lexical proxy) | 0.4687 |
| Deterministic | Context relevancy (lexical proxy) | 0.4356 |
| Deterministic | Fact completeness | 0.9667 |
| Citations | Citation correctness (F1) | 1.0 |
| Citations | Citation precision | 1.0 |
| Citations | Citation recall | 1.0 |
| LLM Judge | Faithfulness | Not measured |
| Latency | Median / P95 (ms) | 0.42 / 62.59 |
