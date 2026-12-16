Run ./scripts/start_architecture_evaluation.sh to launch tmux tts-test-evaluation
from Conda base. It activates antispoof3 and runs experiments 01–36 sequentially.
All training completion markers must exist; each experiment must have one best.json.

The original evaluation/evaluation.py, evaluation/eval.sh and evaluation/dataset.py
are unchanged. New evaluation/eval_architecture.sh follows eval.sh's Accelerate
launch pattern and exports MODEL_PATH for the selected checkpoint. The new entry
point loads the experiment's saved model configuration and its FSDP checkpoint.

Audio loading and preparation use evaluation.dataset.load_eval_datasets and
EvalDataset directly, with configs/evaluation/data/data.yaml and the batch/worker
settings from configs/evaluation/evaluation.yaml. Every subset is processed
separately, including the original random crop/pad behavior and original audio
failure fallback. No center-crop or shared-file score cache is used. Metric
calculation uses the existing calculate_minDCF_EER_CLLR function. A one-class
subset has undefined EER and is reported with status=single_class and blank metrics.

All test/**/*.csv subsets except standalone test/bonafide.csv are discovered.
Prepared copies use the same directory mappings, M4A handling, and two authorized
dataset exclusions as training. Source CSVs and checkpoints are unchanged.

Outputs: tts-architecture-experiments/test_evaluation/
- status.json and runner.log: progress and failures
- test_manifest.json: retained/excluded row counts per subset
- eer_matrix.csv: one experiment per row and one test subset per column
- metrics.csv: combined long-format table (EER is a percentage)
- 01/metrics.csv, 01/results.json, 01/scores/<subset>.csv, 01/evaluation.log
  (likewise 02 through 36)

The sequence stops on failure. Rerunning skips completed evaluations whose
checkpoint, prepared-test manifest, and protocol identifier match. Model weights
are never selected from test performance; only the training validation-best
checkpoint is evaluated. The new runner does not require a remote MLOP service;
results are saved locally after each subset and each experiment.
