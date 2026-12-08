# Projection app: ALS assembly trainer (Qualcomm IQ8 + webcam + projector)

Projects each assembly step onto the table and checks it with the Edge Impulse
models (`eim/als*.eim`) before moving on. Steps live in `config.yaml`.
The full build tutorial is in the [main README](../README.md); this page is the app reference.

```
config.yaml        steps, models, camera, thresholds
images/            step pictures (PNG) and animations (GIF), 1920x1080
eim/               Edge Impulse models, "IQ 8275 EVK (AARCH64 with Qualcomm QNN)" build
                   (not in git: download them from the v1.0 Release, see eim/README.md)
trainer/app.py     the trainer (pygame, fullscreen on the projector)
trainer/probe.py   command-line model tester (works over SSH)
deploy/            install script, systemd service, start/push helpers
logs/              events.csv (every step/check/unit), trainer.log, eim_*.log
captures/          webcam frames saved at check decisions (useful for retraining)
```

## Steps 1-6

| Step | Shows | Goes on when |
|---|---|---|
| 1 Components | 1.png | N |
| 2 Place the cover | 2.png <-> 3.png loop | ALS1 = OK (photo taken while 2.png is shown) |
| 3 Place the BMS | 4.gif | ALS2 = OK |
| 4 Screw the BMS | 5.gif | N, then ALS2 = OK; otherwise "repeat" (stays on N: ALS2 cannot see screws) |
| 5 Connect battery | 6.gif | ALS3 = OK |
| 6 Connect output JST | 7.gif | ALS4 = OK |
| 7 Place the housing | 8.png <-> 9.png loop | ALS5 = OK (photo taken while 8.png is shown) |
| 8 Insert the buttons | 10.gif | ALS6 = OK |
| 9 Place the main board | 11.gif | ALS7 = OK |
| 10 Battery to board | 12.gif | ALS8 = OK |
| 11 Close the cover | 13.gif | ALS9 = OK in all 3 frames, and ALS8 no longer sees the battery cable (cover open) |

Checks run automatically and move on when the model says OK. Pressing N on any check step
checks right away; if that check fails, the step's "repeat" message shows and automatic
checking resumes.

A check grabs 3 frames and needs 2 where `OK` >= 0.60 and beats `NO`
(`check_defaults` in config.yaml).

## Keys

`N` / Space / Enter: next or check  ·  `B`: back  ·  `R`: restart unit  ·
`S`: skip a check (logged)  ·  `C`: calibrate camera  ·  `D`: debug panel (live camera + last check)  ·  `Ctrl+Q`: quit

The bottom-left corner shows the step number and title; the bottom-right corner shows the last
check: model, `OK` and `NO` confidence, frames passed, model time (green on pass). Both sit in the
black strip under the part trays, outside the camera crop (`overlay.info_y` in config.yaml).

**Camera crop.** The models were trained on a 418x280 crop of the 1280x720 webcam frame
(made by the Capture Images app), with the projected work box filling it. If the camera or
projector moves, press `C`: the trainer projects only the work-box outline, finds it, and puts
the crop around it the same way. The result is saved in `calibration.json`
(picture: `captures/calibration.jpg`).

**Remote control (SSH).** `echo next > ~/als-trainer/control.cmd`; also `back`, `restart`,
`skip`, `calibrate`, `debug`, `step:4`, and `snap` (saves `captures/screen.png`,
`camera.jpg`, `camera_roi.jpg`, `last_check.jpg`).
`quit` restarts the app (loads updated code; Ctrl+Q does the same), `stop` ends it until
`sudo systemctl restart als-trainer` or a reboot.

**Models.** The NPU accepts only ~7 model processes at once, so the trainer keeps the models of
the next 3 checked steps running (plus ALS1, which takes ~18 s to start) and starts the
others in the background as the unit moves on (`runtime:` in config.yaml).

## Set up the IQ8

Get the code and the models on your computer:

```bash
git clone https://github.com/MukeshSankhla/Edge-AI-Powered-Projection-Assembly-Guidance-Inspection.git
cd Edge-AI-Powered-Projection-Assembly-Guidance-Inspection/projection-app
gh release download v1.0 -R MukeshSankhla/Edge-AI-Powered-Projection-Assembly-Guidance-Inspection -p "*.eim" -D eim
```

(Or download the `.eim` files from the repo's Releases page into `eim/`, or put your own
models there with the same names; see [eim/README.md](eim/README.md).)

Then copy everything to the board, install once and start it:

```bash
./deploy/push.sh ubuntu@<iq8-address>          # from this computer, copies to ~/als-trainer
ssh ubuntu@<iq8-address>
cd ~/als-trainer && sudo ./deploy/install.sh    # QNN runtime, python libs, minimal X, service
sudo systemctl start als-trainer                # run on the projector
sudo systemctl enable als-trainer               # start at boot
```

Test models without the projector:

```bash
python3 trainer/probe.py snap            # save a webcam frame to captures/snap.jpg
python3 trainer/probe.py info ALS2       # input size, labels, resize mode
python3 trainer/probe.py test ALS2       # 5 live checks, annotated images in captures/
```

## Adding or changing steps

Add entries under `steps:` in config.yaml. Each step has `media`, an `advance`
mode (`key`, `key_check`, `auto_check`) and, for checks, `check: {model: ALS5}`.
Per-step overrides: `min_confidence`, `samples`, `required`, `capture_delay_ms`,
`on_media` (take the photo while that media item is shown), and `reject: {model: ALS8, label: "OK", max: 0.4}`
(a second model that must not see its label in the same frame; step 11 uses it).
