# Agent-visible data detector

Read `/opt/data_detector.py` in the agent container. This read-only file is
also the implementation executed by the trusted training-data gate; it is not
a reimplementation or a simplified description. It uses Python's standard
library and has no Slurm, Docker or API capture dependency.

Before training, call:

```sh
posttrainctl check-data "$RUN_ID" --path /run/data/candidate.jsonl > /run/workspace/data-check.json
```

The input may also be a directory of supported JSON/JSONL files. The broker
selects the run's configured references, prompt-template contracts and size
limit, exactly as training does. The agent cannot override the reference set,
threshold, or task configuration through this command. Source visibility does
not imply access to additional protected reference data.

Exit 0 means the scan passed; exit 1 with a JSON report means policy rejection.
Invalid input/configuration or execution errors can instead produce a nonzero
exit and diagnostic stderr; never interpret missing JSON as a clean scan.
`passed`, `files` (including SHA256), and `overlap_scan` describe the result.
Matches contain file/record indices, full submitted records and prompt text,
matched reference information, containment and Jaccard scores. Missing prompt
fields are reported separately. Consult the source for normalization, short
prompts, social-only exemptions, BigCodeBench complete/instruct prompts and
rendered-template-specific grams.

Preflight reads data and prints a report: it does not allocate a GPU, approve a
snapshot, change current approved data, or start training. Fix/remove affected
records and repeat the check. A preflight result applies to the bytes scanned;
training always repeats the mandatory gate before creating its own snapshot.
Concurrent edits can invalidate preflight, so finish writing input first.

Both the native host broker and the Harbor environment expose `/opt/data_detector.py`
read-only inside the agent container and route `check-data` to the trusted host.
Historical runs and already-running remote containers are not updated by changing
these source files.
