# Models (`eim/`)

The trainer loads nine Edge Impulse YOLO-Pro object-detection models from this folder,
one per checked step. They are built for the **Qualcomm Dragonwing IQ 8275 EVK (AARCH64 with
Qualcomm QNN)** deployment target (float32, 480x480 input) and run on the board's NPU.

The `.eim` files are too large for git (`als1.eim` is 170 MB), so they are attached to the
repo's **v1.0 Release** instead.

## Download the trained models

With the GitHub CLI, from the `projection-app` folder:

```bash
gh release download v1.0 -R MukeshSankhla/Edge-AI-Powered-Projection-Assembly-Guidance-Inspection -p "*.eim" -D eim
```

Without it:

```bash
for i in 1 2 3 4 5 6 7 8 9; do curl -L -o eim/als$i.eim https://github.com/MukeshSankhla/Edge-AI-Powered-Projection-Assembly-Guidance-Inspection/releases/download/v1.0/als$i.eim; done
```

`deploy/install.sh` makes them executable on the board.

## What each model checks

| File | Step | Checks | Training images (capture-app/dataset) |
|---|---|---|---|
| `als1.eim` | 2 | cover placed the right way | COK, CON |
| `als2.eim` | 3, 4 | BMS placed on the cover | CA1O |
| `als3.eim` | 5 | battery connected to the BMS | CA2O |
| `als4.eim` | 6 | output JST connector connected | CA3O |
| `als5.eim` | 7 | housing the right way up | H, HN |
| `als6.eim` | 8 | buttons inserted | HBO, HBN |
| `als7.eim` | 9 | main board placed | HUO |
| `als8.eim` | 10, and the step 11 gate | battery cable connected to the board | HCUO (cover open) |
| `als9.eim` | 11 | cover closed | HCUO 043-070 (cover closed) |

Each model uses the labels `OK` and `NO` (`pass_label` / `fail_label` in `config.yaml`).

## Using your own models

Train them in Edge Impulse as described in the [main README](../../README.md), build them for the
IQ 8275 EVK target, and either save them here as `als1.eim` ... `als9.eim` or change the
paths under `models:` in `config.yaml`.
