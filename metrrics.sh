#!/bin/bash

# Configuration
PY="python /data/home/borodin_sam/another_workspace/AASIST3.1/compute_csv_from_file.py"
# Arguments: Auto-assign labels from paths, assume score column is 'score'
ARGS="--label_col label --score_col score_spoof --file_path_col audio_path"
BASE_PATH="/data/home/borodin_sam/another_workspace/AASIST3.1/outputs/baseline_v3_incresed_aasist_hid_dim/run_2026-02-15_14-39-52/evaluation/step_490000.pt"

echo "========================================================"
echo "Starting Explicit EER Evaluation"
echo "========================================================"

$PY "$BASE_PATH/add2022_dev.csv" $ARGS
$PY "$BASE_PATH/add2023_12_dev.csv" $ARGS
$PY "$BASE_PATH/asvspoof2019_dev.csv" $ARGS
$PY "$BASE_PATH/asvspoof2021_df.csv" $ARGS
$PY "$BASE_PATH/asvspoof2021_la.csv" $ARGS
$PY "$BASE_PATH/asvspoof5_dev.csv" $ARGS
$PY "$BASE_PATH/cdadd_dev.csv" $ARGS
$PY "$BASE_PATH/emofake_dev.csv" $ARGS
$PY "$BASE_PATH/librivoc_dev.csv" $ARGS
$PY "$BASE_PATH/add2022_track3_r1.csv" $ARGS
$PY "$BASE_PATH/add2022_track3_r2.csv" $ARGS
$PY "$BASE_PATH/add2022_test.csv" $ARGS
$PY "$BASE_PATH/add23_track12_r1.csv" $ARGS
$PY "$BASE_PATH/add23_track12_r2.csv" $ARGS
$PY "$BASE_PATH/asvspoof2019_test.csv" $ARGS
$PY "$BASE_PATH/asvspoof5_test.csv" $ARGS
$PY "$BASE_PATH/cdadd_test.csv" $ARGS
$PY "$BASE_PATH/dfaad_test.csv" $ARGS
$PY "$BASE_PATH/emofake_test.csv" $ARGS
$PY "$BASE_PATH/openstt_plus_plus.csv" "$BASE_PATH/elevenlabs_ours_test.csv" $ARGS
$PY "$BASE_PATH/itw.csv" $ARGS
$PY "$BASE_PATH/hds.csv" "$BASE_PATH/syntetic_dysathria.csv" $ARGS
$PY "$BASE_PATH/librivoc_test.csv" $ARGS
$PY "$BASE_PATH/sonar.csv" $ARGS
$PY "$BASE_PATH/wukong.csv" $ARGS



# Pass all CSVs in the current folder to compute one global metric
$PY "$BASE_PATH"/*.csv $ARGS


