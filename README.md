# Bearing Fault Classification Using 1D Convolutional Neural Networks

This course project classifies drive-end vibration from the Case Western Reserve University (CWRU) Bearing Dataset. It evaluates a model trained at 0–1 HP on separate recordings acquired at 3 HP, with model selection at 2 HP.

## Run in VS Code

1. Open this project folder in VS Code. In **Python: Select Interpreter**, choose a 64-bit Python 3.13 interpreter. The pipeline was run with Python 3.13.9 and TensorFlow 2.20.0 on Windows CPU. A virtual environment is optional.
2. Open a new integrated terminal. Run these commands from the project folder.

```powershell
python --version
python -m pip install -r requirements.txt
python dataset.py
python train.py --output-dir results/repeat
python evaluate.py --output-dir results/repeat
```

If TensorFlow fails to import because of a missing Windows DLL, see the Windows prerequisites in the [TensorFlow installation guide](https://www.tensorflow.org/install/pip).

The scripts default to the project's `data/raw/` and `results/` directories. This workspace already contains the original run in `results/`. Training requires a new or empty output directory, so use the same custom output directory for training and evaluation. Add `--data-dir PATH` to both commands if your recordings are stored elsewhere.

```powershell
python train.py --epochs 25 --seed 42 --output-dir results/repeat
python evaluate.py --output-dir results/repeat
```

## Motor-load splits

The default split is 0–1 HP for training, 2 HP for validation, and 3 HP for testing. Pass the load lists to `dataset.py` and `train.py` to change the split. All three groups must be nonempty, and each of the four loads must appear exactly once. Evaluation reads the split from the saved run and verifies the full recording manifest before scoring. Older run metadata uses the original default split.

To reproduce the second experiment in a fresh directory:

```powershell
python dataset.py --train-loads 0 3 --validation-loads 1 --test-loads 2
python train.py --train-loads 0 3 --validation-loads 1 --test-loads 2 --output-dir results_03hp_repeat
python evaluate.py --output-dir results_03hp_repeat
```

## Dataset and preprocessing

Place the 16 numbered MATLAB files directly in `data/raw/`. Each table entry is a recording ID. The first two columns of recording IDs belong to training.

| Label | Class | Train 0 HP | Train 1 HP | Validation 2 HP | Test 3 HP |
| --- | --- | --- | --- | --- | --- |
| 0 | Normal | 97 | 98 | 99 | 100 |
| 1 | Inner Race Fault | 105 | 106 | 107 | 108 |
| 2 | Ball Fault | 118 | 119 | 120 | 121 |
| 3 | Outer Race Fault | 130 | 131 | 132 | 133 |

The loader reads the exact drive-end channel matching the recording ID, for example `X099_DE_time` in `99.mat`. That file also contains a channel for recording 98. The loader requires all expected files, checks the selected channels, verifies class/load coverage, and rejects repeated resolved paths and identical selected signals. The data sources are the [CWRU normal baseline recordings](https://engineering.case.edu/bearingdatacenter/normal-baseline-data) and [CWRU 12 kHz drive-end fault recordings](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data).

Every file is assigned to a split before windowing. Normal recordings are downsampled from 48 kHz to 12 kHz with a polyphase anti-alias filter. Fault recordings remain at 12 kHz. Within each file, consecutive non-overlapping 2,048-sample windows are extracted and the incomplete tail is discarded. Each window spans about 171 ms. A single mean and population standard deviation are computed across the samples in the full training windows. Validation and test use those saved statistics.

## Model and evaluation

The input shape is `(2048, 1)`. The model uses Conv1D with 32 filters and ReLU, max pooling, Conv1D with 64 filters and ReLU, max pooling, Flatten, a 128-unit ReLU dense layer, 50% dropout, and a four-unit softmax. Both convolutions use a kernel size of 3 and both pooling layers use a pool size of 2.

Training uses Adam at 0.001, sparse categorical cross-entropy, batch size 32, and up to 25 epochs by default. Early stopping monitors validation loss with patience 5 and restores the weights from the lowest validation-loss epoch. The seed defaults to 42 and TensorFlow deterministic operations are enabled. Hardware and library versions can affect reproducibility. Evaluation verifies the recording manifest against the training run, reloads the saved weights, and scores only the 3 HP windows.

| File in `results/` | Contents |
| --- | --- |
| `model.weights.h5` | Weights from the best validation-loss epoch |
| `run.json` | Seed, TensorFlow version, selected epoch, normalization statistics, and per-file split manifest with signal hashes |
| `history.json`, `accuracy.png`, `loss.png` | Epoch-by-epoch training and validation metrics and plots |
| `confusion_matrix.png` | Test counts with true classes on rows and predictions on columns |
| `classification_report.txt` | Test accuracy, precision, recall, F1, and support |
| `test_metrics.json` | Machine-readable metrics, confusion matrix, and accuracy by test recording |

## Verified experiment

The supplied files yielded 442 training windows from eight recordings, 236 validation windows from four recordings, and 237 test windows from four recordings. With seed 42, the lowest validation loss occurred at epoch 25. The saved model correctly classified **237 of 237 test windows**, yielding **100% window-level test accuracy** and **1.000 macro F1**. The confusion matrix diagonal was 59 Normal, 60 Inner Race Fault, 59 Ball Fault, and 59 Outer Race Fault, with zero off-diagonal counts.

### Comparison with training at 0 and 3 HP

| Run | Train / validation / test loads (HP) | Train / validation / test windows | Test accuracy | Macro F1 |
| --- | --- | --- | --- | --- |
| Original | 0, 1 / 2 / 3 | 442 / 236 / 237 | 100% (237/237) | 1.000 |
| Second | 0, 3 / 1 / 2 | 443 / 236 / 236 | 100% (236/236) | 1.000 |

Both confusion matrices have zero off-diagonal counts. In class order Normal, Inner Race Fault, Ball Fault, and Outer Race Fault, the diagonals are **59, 60, 59, 59** for the [original run](results/confusion_matrix.png) and **59, 59, 59, 59** for the [second run](results_03hp/confusion_matrix.png).

The [overlaid training curves](results_03hp/curve_comparison.png) show that the original run reached 100% validation accuracy at epoch 2 and the second run at epoch 4. Both completed 25 epochs and selected epoch 25. The minimum validation losses were about 0.0000110 and 0.0000133, respectively, on different validation recordings. The original and second runs used the same architecture, training settings, and seed (42). The second run's weights, history, and evaluation outputs are in [results_03hp/](results_03hp/).

The tests cover different held-out loads on the same rig. Each test has four recordings, one per class, so adjacent windows can be correlated. The equal scores establish neither a ranking on a common test set nor performance on different bearing specimens, fault severities, or equipment. The original acquisition rate also differs by class group, and downsampling can leave acquisition-specific frequency characteristics.

## Independent 0.014-inch evaluation

The 12 official 12 kHz drive-end files are stored in `data/external_014/`. The official table identifies the file IDs, loads and fault locations. The CWRU channel convention identifies `DE_time` as drive-end accelerometer data. The evaluator requires the exact `X<ID>_DE_time` vector in each file. The sampling rate is specified by the source collection. [CWRU 12 kHz drive-end table](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data) · [CWRU channel documentation](https://engineering.case.edu/bearingdatacenter/download-data-file)

| True class | 0 HP | 1 HP | 2 HP | 3 HP |
| --- | --- | --- | --- | --- |
| Inner Race Fault | 169 | 170 | 171 | 172 |
| Ball Fault | 185 | 186 | 187 | 188 |
| Outer Race Fault (6 o'clock, centered) | 197 | 198 | 199 | 200 |

The original checkpoint in `results/` was used for the external experiment. To reproduce it in a fresh folder from the VS Code terminal:

```powershell
python external_test.py --model-dir results --output-dir results_external_014_repeat
```

The evaluator checks every project `run.json` and accepts repeatable `--prior-manifest PATH` arguments for previous experiments stored outside the project. It rejects prior filenames, prior drive-end signal hashes, and duplicate inputs. It uses the saved training mean and standard deviation and the same non-overlapping 2,048-sample windows. These external recordings are already at 12 kHz.

[External results](results_external_014/) include [per-recording predictions](results_external_014/recordings.csv), [per-window predictions](results_external_014/windows.csv), [metrics and historical comparison](results_external_014/external_metrics.json), and [both confusion matrices](results_external_014/confusion_matrix.png). Recording predictions use the highest class score after averaging the four softmax outputs over that recording's windows. Confidence is the selected softmax score and has no calibration guarantee.

| Evaluation | Fault windows | Fault-window accuracy | Three-fault macro F1 |
| --- | ---: | ---: | ---: |
| Original 0.007-inch test, 3 HP | 178 | 100% | 1.0000 |
| Second 0.007-inch test, 2 HP | 177 | 100% | 1.0000 |
| External 0.014-inch test, 0–3 HP, original checkpoint | 708 | 20.48% | 0.1559 |

The historical fault-only scores were recomputed from the saved confusion matrices by restricting the true rows to the three faults. The external run scored 145/708 windows and 3/12 recordings correctly. Recording-level three-fault macro F1 was 0.1818. All 236 inner-race windows were predicted as Ball Fault, and 233 of 236 outer-race windows were predicted as Normal. The results show poor transfer of the original checkpoint to this new CWRU subset. The recording conditions and load mix also differ, so the score change cannot isolate the effect of defect size.

There are no unseen Normal examples in this evaluation. Normal remains among the four possible predictions and a Normal prediction on a fault counts as an error. Macro F1 averages the three classes with true examples. Normal recall and four-class macro F1 are unreported.

## Experiment 4. Mixed defect sizes and a held-out 0.021-inch test

Model 2 uses Normal recordings and the project's centered 0.007- and 0.014-inch drive-end fault groups. For each fault class and size, the 0, 1, and 3 HP recordings are in training and the 2 HP recording is in validation. Normal recordings follow the same load split. This gives 21 training recordings (1,210 windows) and seven validation recordings (413 windows), with all four classes represented in both. The original CNN and training settings are reused. Normal signals are resampled from 48 to 12 kHz. The 12 kHz fault signals are windowed at their original rate. The saved mean and standard deviation use training windows only.

The final set contains every 0.021-inch recording in the official **12 kHz drive-end** table, including all three outer-race positions. These files are stored separately under `data/final_021/`. They are accessed only by the evaluation command, which checks filenames and drive-end signal hashes against prior manifests and Model 2's development manifest. [Official fault table](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data) · [Normal baseline table](https://engineering.case.edu/bearingdatacenter/normal-baseline-data)

| Fault group | 0 HP | 1 HP | 2 HP | 3 HP |
| --- | --- | --- | --- | --- |
| Inner Race | 209 | 210 | 211 | 212 |
| Ball | 222 | 223 | 224 | 225 |
| Outer Race, 6 o'clock | 234 | 235 | 236 | 237 |
| Outer Race, 3 o'clock | 246 | 247 | 248 | 249 |
| Outer Race, 12 o'clock | 258 | 259 | 260 | 261 |

The saved Model 2 checkpoint was selected at epoch 10 by validation loss. Early stopping ended training after epoch 15. The [Model 2 artifacts](results_model2/) are separate from the [final comparison](results_final_021/). To reproduce in fresh folders:

```powershell
python experiment4.py train --output-dir results_model2_repeat
python experiment4.py evaluate --model2-dir results_model2_repeat --output-dir results_final_021_repeat
```

Both frozen models were scored on the same 1,180 windows from 20 recordings. Each used its own saved training normalization.

| Model | Window accuracy | Window macro F1 | Recording accuracy | Recording macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Model 1 | 29.83% (352/1,180) | 0.3013 | 35.00% (7/20) | 0.3275 |
| Model 2 | 36.10% (426/1,180) | 0.3974 | 30.00% (6/20) | 0.3434 |

Model 2 correctly classified all 236 inner-race windows, compared with zero for Model 1. It correctly classified fewer ball and outer-race windows. None of the 12 outer-race recordings received the correct Model 2 recording label. Recording labels use the mean of the four softmax outputs across each file's windows. Window-level performance improved overall, while recording-level accuracy fell by one correct recording. The final set includes outer-race positions beyond the centered recordings used for development, and outer-race recordings account for 12 of the 20 files.

No new healthy-bearing recordings are available. The final evaluation covers only the three fault classes. Normal remains a possible prediction and counts as an error on faults. Macro F1 averages the three true fault classes. See the [confusion matrices](results_final_021/confusion_matrices.png) and [metric and recording metadata](results_final_021/comparison.json).

## Development comparison. Normalization and class-balanced sampling

```powershell
python development_compare.py --output-dir results_development_comparison_repeat
```

All four candidates use the same approved CNN, seed 42, 25-epoch cap, validation-loss early stopping, and the same recording-level split as Model 2. The seven 2 HP recordings are held out during fitting. Training uses the other 21 recordings. The comparison uses only the 0.007- and 0.014-inch development recordings.

| Class | Training recordings / windows | Validation recordings / windows |
| --- | ---: | ---: |
| Normal | 3 / 147 | 1 / 59 |
| Inner Race Fault | 6 / 355 | 2 / 118 |
| Ball Fault | 6 / 354 | 2 / 118 |
| Outer Race Fault | 6 / 354 | 2 / 118 |

Global normalization uses the mean and standard deviation of the original training windows before sampling. Per-window normalization uses each window's own mean and standard deviation, with a standard-deviation floor of 1e-8. This removes absolute scale and offset as model inputs. Natural sampling retains all 1,210 windows. Balanced sampling uses a fixed seeded draw of 303 windows per class. It repeats minority windows, subsamples majority windows, and keeps the same number of batches per epoch (38). The validation windows and class distribution are identical across candidates. Recording predictions use the average softmax across each recording.

Candidate ranking uses validation recording macro F1, then window macro F1. An exact tie favors the first candidate, with global normalization and natural sampling listed first. The [audit and file manifest](results_development_comparison/audit.json) and [comparison metrics](results_development_comparison/comparison.json) include per-class recall and recording predictions. The selected weights, required preprocessing, and training curves are saved in the same directory.

### Confounding and validation scope

All local development outer-race recordings use the centered 6 o'clock position. CWRU lists other positions for 0.007 inch, but those files are outside the local development set, and the official 0.014-inch collection lists only the centered position. A position comparison using the local files is therefore unavailable. The 48 kHz source acquisition for Normal and 12 kHz source acquisition for faults also track class membership. Resampling aligns the input grid, while acquisition or filtering differences may remain. Per-window normalization changes amplitude and offset, but it cannot establish that acquisition effects have been removed. [CWRU 12 kHz drive-end table](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data) · [CWRU apparatus and procedures](https://engineering.case.edu/bearingdatacenter/apparatus-and-procedures)

The files provide load, fault type, nominal diameter and position. The available metadata does not establish distinct physical bearing identities across loads. Grouping by nominal defect condition would hold out an entire diameter for each class and leave only one Normal condition, changing the scope of this four-class comparison. The fixed split therefore supports validation across recordings at a held-out load. It shares the same rig and nominal defect conditions across development splits. The validation recordings were also used to select Model 2 and to rank these candidates. Independent confirmation would require new recordings or a separate condition-level study with its own held-out evaluation. The previously scored 0.021-inch set was excluded throughout.

### Development results

| Normalization | Sampling | Window accuracy | Window macro F1 | Recording accuracy | Recording macro F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Global | Natural | 100% (413/413) | 1.0000 | 100% (7/7) | 1.0000 |
| Global | Balanced | 99.27% (410/413) | 0.9936 | 100% (7/7) | 1.0000 |
| Per-window | Natural | 100% (413/413) | 1.0000 | 100% (7/7) | 1.0000 |
| Per-window | Balanced | 100% (413/413) | 1.0000 | 100% (7/7) | 1.0000 |

All measured per-class recalls were 100% except inner-race window recall under global normalization with balanced sampling, which was 97.46% (115/118). Global normalization with natural sampling was selected under the exact-tie rule and reproduced Model 2's training history. Reloading the separately saved checkpoint reproduced the selected validation scores. This experiment found no improvement over the baseline on the reused development split and provides no independent confirmation of improved generalization.

## Model 3 partition protocol

Model 3 uses the approved four-class CNN and 2,048-sample windows at 12 kHz. All 0.021-inch CWRU recordings are development data because earlier results were reviewed. The pool includes Normal and the 0.007-, 0.014- and 0.021-inch 12 kHz drive-end fault groups. Normal inputs are resampled from their original 48 kHz. Global normalization is fit only on training windows.

- Training uses whole recordings at 0 and 1 HP. Validation uses 2 HP for epoch selection. A separate internal test uses 3 HP. Each of these splits contains Normal and all three fault classes at all three diameters.
- Outer-race 6 and 3 o'clock conditions can enter these load-based splits where present. Every 12 o'clock condition is reserved in full for a separate position challenge, including all its loads. The position challenge contains only outer-race ground truth, so its macro F1 covers that class alone.
- The additional 0.007-inch outer-race files are 144, 145, 146 and 147 at 3 o'clock, and 156, 158, 159 and 160 at 12 o'clock, respectively in 0–3 HP order. They supplement existing position coverage. The existing files suffice for the protocol if the full supplemental set cannot be obtained.
- The nominal condition key is class, defect diameter and outer-race position. CWRU does not provide physical bearing serials for these records. Separating every nominal group while representing every diameter within each fault class in training and testing is infeasible with these files. Different loads from the same nominal group can therefore occur in the load-based splits. Positional grouping does not establish specimen independence.

The plan command validates the expected channels, class and diameter coverage, and recording separation before saving the exact partition and both file and selected signal SHA-256 hashes. The train command checks that plan again before fitting, and neither test partition is used to fit or select weights. [CWRU fault table](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data) · [CWRU experimental procedures](https://engineering.case.edu/bearingdatacenter/apparatus-and-procedures)

```powershell
python model3.py plan --plan model3_partition_repeat.json
python model3.py train --plan model3_partition_repeat.json --output-dir results_model3_repeat
python model3.py evaluate --plan model3_partition_repeat.json --output-dir results_model3_repeat
```

### Independent evaluation source

HUST bearing v3 is a candidate for an independent four-class, cross-rig evaluation. The authors report separately acquired vibration from healthy bearings and bearings with single inner-race, ball, and outer-race defects. A frozen protocol can use the documented constant-load single-fault and healthy files, exclude compound faults and run-up recordings, resample the documented vertical accelerometer stream from 51.2 kHz to 12 kHz with anti-aliasing (15/64), and apply Model 3's saved CWRU training statistics. HUST differs in rig, sensor placement, and fault geometry, so these scores would quantify cross-rig transfer. HUST is identified from its primary documentation. No HUST predictions are reported here. [HUST data paper](https://link.springer.com/article/10.1186/s13104-023-06400-4) · [HUST v3 release](https://data.mendeley.com/datasets/cbv7jyx4p9/3)

### Model 3 development results

The locked [partition manifest](model3_partition.json) contains 56 files with distinct file and signal hashes. The training, validation, load-test, and position-test splits contain 24, 12, 12, and eight recordings, respectively. Model 3 selected epoch 8 by validation loss and stopped after epoch 13. The [comparison](results_model3/comparison.json) contains all supported-class recalls, window and recording confusion matrices, exact file lists, and per-recording predictions.

| Model 3 split | Window accuracy | Window macro F1 | Recording accuracy | Recording macro F1 |
| --- | ---: | ---: | ---: | ---: |
| 2 HP validation | 98.16% (695/708) | 0.9816 | 100% (12/12) | 1.0000 |
| 3 HP internal load test | 89.28% (633/709) | 0.8978 | 91.67% (11/12) | 0.9143 |
| 12 o'clock position challenge | 56.78% (268/472) | 0.7243 | 50.00% (4/8) | 0.6667 |

On the full 3 HP test, Model 3 window recall was 100.00% Normal, 65.17% Inner Race, 99.44% Ball, and 95.59% Outer Race. Recording recall in the same class order was 100%, 66.67%, 100%, and 100%. The condition challenge contains only outer-race truth, so its accuracy is also outer-race recall and its F1 excludes unsupported classes.

The matched load comparison uses five 3 HP fault recordings (295 windows) outside the fitting and checkpoint-selection manifests of all three models. Model 1 had 49.83% window accuracy and 0.5070 macro F1, Model 2 had 28.47% and 0.2021, and Model 3 had 90.85% and 0.8977. Recording accuracy was 60%, 20%, and 100%, respectively, with macro F1 of 0.5556, 0.1111, and 1.0000. The matched subset is small and includes previously studied 0.021-inch data. On the separate position challenge, Model 3 matched Model 2's recording accuracy of 50% and improved window accuracy from 51.27% to 56.78%. These are development comparisons. Cross-rig generalization remains unevaluated. [Window confusion matrices](results_model3/confusion_matrices.png)
