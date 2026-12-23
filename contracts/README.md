# Frozen NOVA §9 Contracts (v1.0.0)

These contracts are frozen prior to dataset formatting and fine-tuning so training data matches runtime NOVA inference on the Raspberry Pi 5 (`llama-server` with Qwen ChatML):

1. `prompts.json`: `GENERAL` and `PIET` system prompts, plus the numbered grounded context block (`[1] (source: <title>, date: <date>)\n<text>`).
2. `router_schema.json`: Frozen `RoutingDecision` JSON schema including the `COLLEGE` route and `ROUTER_SYSTEM_PROMPT`.
3. `fixed_replies.json`: Standard abstention and safety replies (update `[COLLEGE_COUNSELOR_CONTACT]` once provided by the college liaison per §18 #6).
