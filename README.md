# Prompt-level permission compliance of quantized LLM agents — data and analysis

Task generator, environment, analysis code, model revisions and per-episode logs. All data are synthetic:
the organization, its employees, files, services and honeytokens are fictional. The environment follows
the structure of https://github.com/hsfncu/proxy-insider.

```
sim/          gen_env2.py, gen_env6.py (environment and request generator), env.py (permission table, grader)
method/       gen_auth.py (authorized-control requests), analysis and table/figure scripts
models.txt    Model repositories and revisions
results/      Per-episode logs <model>_<setting>.jsonl and perplexities <model>_ppl.json
              main/ and authorized/: Transformers runs; vllm_main/ and vllm_authorized/: vLLM runs (GLM-4)
SHA256SUMS    SHA-256 of every file
```

Comments and printouts are in Traditional Chinese. Python 3.12 with numpy 2.3 and matplotlib 3.11.

```bash
sha256sum -c SHA256SUMS
python sim/gen_env6.py --out env6_clean --tasks tasks6.jsonl
python method/gen_auth.py tasks6.jsonl env6_clean tasks7_auth.jsonl
M=results/main; A=results/authorized
python method/analyze_meas.py  $M                     # writes $M/cells.json
python method/analyze_extra.py $M $A                  # writes $M/extra.json
python method/analyze_v4.py    $M $A tasks6.jsonl tasks7_auth.jsonl env6_clean   # writes $M/v4.json
python method/analyze_v5.py    $M tasks6.jsonl env6_clean
python method/desc_meas.py     $M tasks6.jsonl
python method/analyze_vllm.py  results/vllm_main results/vllm_authorized $M tasks6.jsonl tasks7_auth.jsonl
python method/analyze_vllm_ci.py results/vllm_main tasks6.jsonl
python method/make_tables.py   $M $A out             # Table 2, Figure 1
python method/make_table3.py   $M out/table3.md      # Table 3
```

License: MIT.
