# Laptop evaluation guide — Windows PowerShell

Run all commands from the project root:

```powershell
cd "C:\Users\786\OneDrive\Documents\ChatGPT\clinical agent"
```

## 1. Create and activate a Python environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,eval]"
```

If PowerShell blocks activation, run this once in the current terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

## 2. Validate the dataset

```powershell
python synthetic_evaluation_dataset\validation\validate_dataset.py
```

Expected result: `"status": "PASS"`, 60 cases, zero errors.

## 3. Fast smoke test without an LLM

```powershell
python synthetic_evaluation_dataset\evaluation\run_evaluation.py --backend deterministic --limit 3 --bootstrap-samples 100
```

This verifies the entire pipeline quickly. It is not the Gemma result.

## 4. Start Ollama and download Gemma

Install Ollama for Windows if needed. The desktop application normally starts the local service. If it is not running, open another PowerShell window:

```powershell
ollama serve
```

In the first terminal, choose one model:

```powershell
$env:PCOS_LLM_MODEL="gemma3:4b"
ollama pull $env:PCOS_LLM_MODEL
ollama list
```

You may replace `gemma3:4b` with `gemma3:1b`, `gemma3:12b`, or `gemma3:27b`. Larger models need substantially more RAM/VRAM and take longer.

## 5. Run all 60 cases

```powershell
python synthetic_evaluation_dataset\evaluation\run_evaluation.py --backend ollama --model $env:PCOS_LLM_MODEL --bootstrap-samples 1000
```

Each case makes three model calls, one for C1, C2, and C3. Sixty cases therefore make 180 model calls. Keep the laptop connected to power and prevent sleep.

## 6. Find the report

Every run receives a unique folder:

```text
synthetic_evaluation_dataset\evaluation\runs\run_YYYYMMDD_HHMMSS_microseconds\
```

Open:

- `report\evaluation_report.html` for the readable report.
- `results\metrics.json` for all machine-readable metrics.
- `results\case_level_results.csv` for error analysis.
- `predictions\raw_predictions.jsonl` for untouched agent traces.
- `metadata\model_metadata.json` to confirm which model/backend actually ran.

## 7. Confirm Gemma did not silently fall back

Search the normalized predictions:

```powershell
Select-String -Path "synthetic_evaluation_dataset\evaluation\runs\run_*\predictions\normalized_predictions.jsonl" -Pattern "deterministic_fallback"
```

No match in the chosen run means no criterion recorded fallback. If matches appear, inspect `fallback_reason` in the prediction file and confirm that Ollama is running and the selected model is downloaded.

Do not give `ground_truth/`, `evidence/`, or `cases/` to the model. The runner enforces inference before loading gold, but manual experiments can still leak answers if those files are placed in a prompt or model context.
