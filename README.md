# lab-core

Shared infrastructure for the Lab workspace packages.

## Owns

- `lab_core.models.LLMSettings`
- `lab_core.config.ProviderSettings`
- provider defaults and project-root discovery
- shared LLM settings merge/path helpers
- `lab_core.llm.client.build_chat_model`
- generic runtime invocation logging helpers

## Must Not Import

- `char_lab`
- `labrat_sk`
- `toy_math_domain`

## Focused Checks

```powershell
.venv\Scripts\python.exe -m pytest tests\lab_core tests\llm\test_client.py -q
.venv\Scripts\python.exe -m ruff check lab_core tests\lab_core tests\llm\test_client.py
```
