# Edge AI-Powered Projection Assembly Guidance & Inspection

![Cover](images/Cover.png)

[![Project Video: click to play on YouTube](images/video-project.jpg)](https://youtu.be/cnOb917qHE8)

Created By: [Mukesh Sankhla](https://www.linkedin.com/in/mukeshsankhla)

**Public Project Links:**
- https://studio.edgeimpulse.com/public/735904/live
- https://studio.edgeimpulse.com/public/1038516/live
- https://studio.edgeimpulse.com/public/1181827/live
- https://studio.edgeimpulse.com/public/1181839/live
- https://studio.edgeimpulse.com/public/1183021/live
- https://studio.edgeimpulse.com/public/1185160/live
- https://studio.edgeimpulse.com/public/1185242/live
- https://studio.edgeimpulse.com/public/1185265/live
- https://studio.edgeimpulse.com/public/1185288/live

**GitHub Repo:** https://github.com/MukeshSankhla/Edge-AI-Powered-Projection-Assembly-Guidance-Inspection

---

Anyone who has worked on an assembly line knows how much effort goes into training a new joiner. A supervisor stands next to them for days. They show each step, watch it being done, and correct the same mistakes again and again until the new person can build the product alone. A few months later that person moves to another job, a new joiner arrives, and it all starts again.

We wanted a workstation that could take over most of that repetitive teaching. The result is a projection-based assembly guidance and training system. It projects the SOP onto the assembly table one step at a time, and it uses on-device vision to confirm each step was done correctly before moving to the next.

## How it works

![](images/1.png)
![](images/2.png)
![](images/3.png)
![](images/4.png)
![](images/5.png)

A projector mounted above the workbench shows the SOP directly on the table. For each step the operator sees a short animation of what to do, right where their hands are. The parts tray they need lights up, so they don't have to search for the right part. The product is built inside a box marked on the table by the projector.

A webcam watches that box. As the operator works, the station takes a few frames, runs the vision model for the current step, and decides:

* If the step is done correctly, the box flashes green and the next step appears.
* If it isn't done yet, the station keeps checking.
* The operator can press N to check right away. If that check fails, the station asks them to repeat the step.

Most steps are checked automatically, so the operator just keeps working and the station follows along. Some steps, like tightening tiny screws, can't be seen by the camera, so those wait for the operator to press N. For the final step, closing the cover, two models must agree. One confirms the cover is closed, and the other confirms the battery cable is no longer visible.

## Edge AI: hardware and models

Everything runs on a Qualcomm Dragonwing IQ-8275 EVK next to the station, with a standard USB webcam and a projector. It needs no cloud, no server and no network connection on the line, and camera images never leave the device.

We captured images of every assembly stage with the station's own camera. In Edge Impulse we trained one YOLO-Pro object detection model per checkpoint. The models run on the IQ-8275's Hexagon NPU. Each inference takes about 15 ms, and a full check of three frames finishes in under a second. That speed is what makes automatic checking practical: the station reacts almost as soon as the step is done.

## Cycle time monitoring and optimization

The station knows when each step starts and when it passes, so it measures cycle time without any extra work. Every step and every unit is logged with timestamps, the check results, and the image each step was passed on. From this data you get:

* Cycle time per unit. In our first runs a complete unit took about four minutes.
* Time per step, so slow steps stand out. A step that always takes longer may need a clearer instruction, a better tray position, or a change to the product design.
* How often each step is repeated, which shows where mistakes happen.
* Progress of new joiners. Comparing unit times over their first days shows how quickly they're getting up to speed.
* A photo record of every checked step for each unit, which helps with quality traceability.

## What it changes

The supervisor still sets up the station and keeps an eye on things, but no longer needs to stand beside every new joiner for days going through the SOP. New operators learn by doing, with the instructions in front of them and a check after every step. Mistakes are caught at the step where they happen, not at final inspection. When someone leaves, training their replacement takes far less time and effort.

The station isn't tied to one product. Each new product only needs its own SOP images, a set of trained models and a short configuration file that lists the steps. In this tutorial I'll show you how to build the whole setup for your own product.

## About the Qualcomm Dragonwing IQ-8275 EVK

![](images/6.JPG)

The Dragonwing IQ-8275 EVK is Qualcomm's evaluation kit for the IQ-8275 processor, built for edge AI and IoT: robotics, industrial automation, machine vision and gateways. In our station it does everything: it drives the projector, reads the camera, and runs all nine vision models on the board itself.

### Key specs

* AI: dedicated NPU, 40 dense TOPS.
* Memory and storage: 12 GB LPDDR5, 128 GB UFS, microSD slot
* Camera: 3× MIPI CSI, concurrent 4K streams
* Display: 2× Mini DisplayPort, 1× DSI
* Connectivity: 2.5 GbE, Qualcomm NFA765A wireless module
* Software: Ubuntu and Linux, with TensorFlow Lite, ONNX Runtime and PyTorch support

Our board runs Ubuntu 24.04 Server. The Edge Impulse YOLO-Pro models run on the NPU in about 15 ms per inference, leaving room for the camera, projector output and logging.

[![Qualcomm Dragonwing IQ-8275 EVK: click to play on YouTube](images/video-iq8275-evk.jpg)](https://youtu.be/5Eoqj-os6-o?si=hC16NtfnT5vQBUxa)

Specs are from Qualcomm's [IQ-8275 EVK page.](https://www.qualcomm.com/developer/hardware/qualcomm-iq-8275-evaluation-kit-evk) 

OS Installation Guide: [Qualcomm Dragonwing Documentation](https://dragonwingdocs.qualcomm.com/archives/2.0/qualcomm-linux-qli)

## About Edge Impulse and YOLO-Pro

![](images/7.avif)

Edge Impulse, now part of Qualcomm, is a browser-based platform for building machine learning models that run on edge devices. Collecting and labelling data, training, testing, and exporting a model for your hardware all happen in one place.

YOLO-Pro is Edge Impulse's own family of object detection models. It was designed for edge devices rather than cloud GPUs, and became generally available in April 2026.

* Four sizes: nano, small, medium and large, from 2.3 M to 32.6 M parameters.
* Keeps its accuracy after int8 quantization: recent YOLO versions (YOLOv8 onward) are known to lose accuracy when converted to int8 for edge hardware. YOLO-Pro was designed to avoid that.
* Benchmarked on real projects: across 95 real-world Edge Impulse projects, YOLO-Pro beat YOLOv11 in 74% of them and YOLOv5 in 94% at int8. At float32 it came close to YOLOv11.
* Licensing for commercial use: traditional YOLO models come with restrictive commercial licensing. YOLO-Pro is offered under permissive terms.

How we used it: we trained one YOLO-Pro model for each SOP checkpoint, nine in total, using images captured with the station's own camera. Each model takes a 480×480 input (fit shortest axis) and was exported as an unoptimized float32 Linux build (.eim) for the IQ8. On the board, each model runs on the NPU in about 15 ms per inference, so we didn't need to quantize.

Source: Edge Impulse, [YOLO-Pro Now Generally Available ](https://www.edgeimpulse.com/blog/yolo-pro-now-generally-available-confidence-through-benchmarking/)(Apr 28, 2026).

## Setup

![](images/8.JPG)
![](images/9.png)
![](images/10.png)
![](images/11.png)
![](images/12.JPG)

### What you need

![](images/13.JPG)

* A workbench
* 2040 aluminium extrusion
* A projector
* A USB webcam (I used a Logitech C270)
* A 3D-printed bracket to hold the projector on the extrusion
* A Qualcomm Dragonwing IQ-8275 EVK. The bundle includes the cables, the adapters and a 100 W power brick.

### Build the frame

I built a simple frame from 2040 aluminium extrusion over the workbench. The projector sits at the top on a 3D-printed bracket, pointing straight down at the bench. The webcam is mounted next to it, centred over the assembly area so it sees the whole work box from above.

Take your time getting the camera straight and centred. The models learn from what the camera sees, so once you start collecting images, neither the camera nor the projector should move. If one gets bumped later, the trainer can recalibrate the camera crop when you press C.

### Wiring

All the cables run inside the slots of the 2040 extrusion. This keeps the frame tidy and keeps loose cables out of the camera's view.

* Projector: HDMI to the IQ8 through the display adapter from the EVK bundle. The board's display outputs are Mini DisplayPort.
* Webcam: USB, through the USB hub to the IQ8.
* Power: the 100 W power brick that comes with the EVK.

## Design the SOP screens

![](images/14.gif)

With the hardware in place, I designed the projected screens in Canva at 1920×1080. I made 13 screens for the 11 SOP steps, because two of the steps alternate between two screens. Each screen has:

* the work box in the middle, where the product is assembled
* boxes around it that mark where each part tray goes, with the tray for the current step highlighted in green
* a picture or short clip above the work box showing what to do

I saved the still screens as PNG and the ones with a clip as GIF. Then I projected the layout onto the bench and lined up the part trays with their boxes.

Two rules that saved me trouble later:

* Keep the work box in exactly the same place on every screen. The camera crop is set around it.
* Anything projected inside the work box should already be there when you collect training images. The camera sees it, and a new overlay added later can confuse the models. Keep text and status messages outside the box.

## Collect images

![](images/15.png)

Each check in the SOP has its own YOLO-Pro model, and each model needs its own set of images. Every set shows that step done correctly and, where it makes sense, done wrong or not yet done, so the model learns the difference. The images are split 80:20 between training and testing. Edge Impulse trains on the 80% and uses the 20% the model never saw to measure how well it really works.

To make this quick, I vibe coded a small web app called Capture Images. It runs on the IQ8 and uses the same webcam as the station. I open it from my laptop's browser, and it gives me:

* A live camera preview with a crop box. I drag the box over the work area once. Every image is then cropped to just that region and saved at full resolution.
* A file name prefix for each stage, such as COK for "cover OK". Images are numbered automatically: COK_001, COK_002, and so on.
* One-click capture with the Capture button, or the Space or Enter key.
* 80:20 auto-split. The app saves four images to train and one to test, over and over, and a ratio bar shows the current split.
* A strip of recent shots, so I can delete a blurry one straight away, and a button to download the whole dataset as a .zip.

For each stage I typed the prefix, placed the parts in the work box and captured. Between shots I moved and rotated the parts a little and changed hand positions, so the model doesn't learn just one exact pose.

![](images/16.jpg)

Tips from doing this:

* Capture with the projector on, showing that step's screen. The projected light and outlines are part of what the camera sees, so the training images should match what the trainer projects later.
* Don't move the crop box after you start capturing. The trainer has to crop exactly the same region when it runs the models. If the camera gets bumped, the trainer's calibration (the C key) puts the crop back in the right place.
* Use clear prefixes. They make labelling in Edge Impulse much faster in the next step.

## Train the ML models

Now that the images are captured, it's time to train the models. Each check on the station has its own small YOLO-Pro model, so I made one Edge Impulse project per check, from ALS1 to ALS9.

![](images/17.png)
![](images/18.png)
![](images/19.png)

### Create a project

* Go to [edgeimpulse.com ](https://edgeimpulse.com/)and log in to your account.
* Create a new project. I named each one after its model, for example ALS1 for the cover check.
* On the Dashboard, find Project info and set Labeling method to Bounding boxes.

### Upload the images

![](images/20.png)
![](images/21.png)
![](images/22.png)

* Open Data acquisition and click the upload icon.
* Choose Select individual files and pick this check's images from dataset/train.
* Set the category to Training and click Upload data.
* Repeat with the images from dataset/test, this time choosing Testing.

The Capture Images app has already split the images 80:20, so upload the train and test folders separately. If you let Edge Impulse split them again, you lose that split.

### Label the images

![](images/23.gif)

Each uploaded image needs a bounding box around the part that the step is about.

* In Data acquisition, open the Labeling queue tab. It lists every image that doesn't have a box yet.
* Drag a box around the part and type the label: OK when the step is done right, NO when it's wrong.
* Click Save labels to move to the next image.
* Keep going until the queue is empty.

![](images/24.png)
![](images/25.png)

Draw the box the same way on every image: snug around the part, not the whole work area. Consistent boxes give a better model.

When the queue is empty for both the training and the test images, the data is ready for the next step.

### Create the impulse

![](images/26.png)

The impulse defines how an image goes from the camera to a prediction. In Edge Impulse it has three parts: the input, a processing block and a learning block.

* Click Create impulse in the left menu.
* In the Image data block, set Image width and Image height to 480 × 480 pixels. I left Resize mode on Fit shortest axis.
* Click Add a processing block and choose Image.
* Click Add a learning block and choose Object Detection (Images).
* Click Save Impulse.

Why 480 × 480 and not a smaller size? Some of the parts we check are small, like the JST connector and the battery cable. At a lower resolution they shrink to a handful of pixels. A bigger input costs more compute, but the NPU on the IQ-8275 handles it comfortably.

### Generate the image features

![](images/27.png)
![](images/28.png)

Before training, Edge Impulse needs to run every image through the processing block once. This resizes the images to 480 × 480 and turns them into the data the model learns from.

* Click Image in the left menu, under Impulse design.
* On the Parameters tab, leave Color depth on RGB, then click Save parameters. Colour matters here: the model has to tell a red cover from a yellow one, and spot coloured wires.
* Studio moves on to the Generate features tab. Click Generate features.
* Wait for the job to finish. It takes about a minute for a few hundred images, and you can follow it in the log on the right.

Do this once in each project. If you add or relabel images later, come back here and generate the features again before retraining.

### Train the model

![](images/29.png)

* Click Object detection in the left menu.
* A new project starts with a default model. Remove it, then click to add a model. In the pop-up, scroll to the bottom and choose YOLO-Pro.
* Click Auto configure. It suggests settings based on the target device chosen at the top of Studio, so set that to the IQ-8275 first.
* Set Model size to Medium.
* Untick Profile int8 model.
* Click Save & train.

Why Medium? YOLO-Pro comes in six sizes, from Pico (about 0.7 M parameters) to XLarge (about 35 M). Medium has about 17 M and is a good middle ground. It's accurate enough to tell apart small details like a plugged and unplugged connector, and still quick on the IQ-8275's NPU.

Why untick int8? The station runs the float32 model. The int8 option only adds a quantized copy for the performance estimates. Unticking it shortens training and doesn't change the float32 model.

Training takes a few minutes, depending on the number of images. When it finishes, the results panel shows how well the model does on the validation images. Repeat this in each project.

### Build the model for the IQ-8275

![](images/30.png)

With the model trained, the last step in Edge Impulse is to build it for the board.

* Click Deployment in the left menu.
* Under Deployment target, search for and select Qualcomm Dragonwing IQ 8275 EVK (AARCH64 with Qualcomm QNN). This builds an .eim file: a standalone Linux binary that runs the model on the board's Qualcomm NPU.
* Under Model optimizations, keep Unoptimized (float32) selected.
* Click Build.

When the build finishes, the .eim file downloads to your computer. The page also shows a performance estimate for the board. For ALS2 it estimates about 6 ms per frame: 1 ms for image processing and 5 ms for the model. Accuracy on the test images was 100%. So the check is effectively instant, and most of the time a check takes is the camera settling.

Do this for each project, then rename the files to match the trainer's config: als1.eim, als2.eim …

## Deploy on the IQ-8275

With all nine models built, the last part is the trainer app itself. It runs fullscreen on the projector, plays the SOP screens one step at a time, and runs each step's model on the webcam image before moving on.

### The project folder

```
config.yaml      the SOP: steps, screens, models, camera and check settings
images/          SOP screens from Canva (1920x1080 PNG or GIF)
eim/             the Edge Impulse models: als1.eim ... als9.eim
trainer/         the app (app.py) and a model tester (probe.py)
deploy/          copy, install and service scripts
```

Get the project files from [link to repo](https://github.com/MukeshSankhla/Edge-AI-Powered-Projection-Assembly-Guidance-Inspection) and work through the steps below.

### 1. Add your models and SOP screens

* Rename the downloaded models to als1.eim … als9.eim and put them in eim/.
* Export your Canva screens at 1920 × 1080 into images/. Use PNG for still screens and GIF for animated ones.

### 2. Describe your SOP in config.yaml

Each step of the SOP is one entry under steps:. Each entry lists the screen to show, how the step moves on, and which model checks it:

```yaml
- title: Place the BMS on the cover
    media: [images/4.gif]
    advance: auto_check
    check: {model: ALS2}
    hint: Place the BMS on the cover
    pass_message: BMS placed
```

advance can be one of three modes:

* key: the operator presses N to move on. I use this for the components screen.
* auto_check: the model checks continuously and moves on as soon as the step is right. Pressing N checks immediately.
* key_check: the operator presses N when done, and then the model checks.

To build the station for a different product, change the screens, the models and this list. The code stays the same.

Two other settings to look at:

* camera.roi: the crop taken from the webcam image before the models see it. It must match the crop you used in the Capture Images app, because that's what the models were trained on.
* display.rotate / flip_horizontal / flip_vertical: use these if your projector is mounted upside down or mirrored.

### 3. Copy the project to the board

From your computer:

```bash
./deploy/push.sh ubuntu@<board-ip>
```

This uses rsync to copy everything into ~/als-trainer on the board. On Windows, use scp -r on the folder instead.

### 4. Install (one time)

SSH into the board and run the install script:

```bash
ssh ubuntu@<board-ip>
cd ~/als-trainer && sudo ./deploy/install.sh
```

The script does five things:

* Installs Qualcomm's QNN runtime from the Qualcomm IoT PPA. The .eim models need it to run on the NPU.
* Installs Python with OpenCV, pygame and the other libraries the app uses.
* Sets up a minimal X server to drive the projector. The board runs Ubuntu Server, so there's no desktop, and the script doesn't install one.
* Installs a systemd service called als-trainer.
* Makes the models executable.

At the end it prints a QNN check. Make sure it doesn't say "not found".

### 5. Test a model before going fullscreen

Before running the full trainer, check that the camera and models work from SSH:

```bash
python3 trainer/probe.py snap
python3 trainer/probe.py info ALS2
python3 trainer/probe.py test ALS2
```

* snap saves a webcam frame to captures/snap.jpg.
* info shows the model's input size and labels.
* test runs five live checks and saves annotated images to captures/.

Place a part on the bench and see whether the model picks it up.

### 6. Start the trainer

```bash
sudo systemctl start als-trainer
sudo systemctl enable als-trainer
```

The first command starts the trainer on the projector. The second makes it start automatically every time the board powers on, so the station is ready without a laptop.

The first start takes about 20 seconds while the models load onto the NPU, and the screen shows "Loading model…" in the meantime. If the camera or projector has moved since you captured the images, press C once. The trainer projects the work-box outline, finds it in the camera image, and re-aligns the crop.

### 7. Logs and cycle times

Everything the station does goes into logs/events.csv: every step, every check (model, confidence, how long it took) and every completed unit. Open it in a spreadsheet to see the cycle time per unit, which steps take longest, and where operators fail checks most often.

The webcam frames from check decisions are saved in captures/. They're useful as extra training images when you retrain a model later.

## Conclusion

We started with a simple question: can a new person on the line build a product correctly on day one, without a supervisor standing next to them? With this station, mostly yes.

The projector shows the operator what to do, right on the bench where the parts go. The camera and the YOLO-Pro models check each step before the next one appears. If a cover goes on the wrong way or a connector isn't plugged in, the station catches it on the spot, not at final inspection or after the product has shipped. In my last test run, a complete unit took just under five minutes, with every check done automatically. The models run in a few milliseconds per frame on the IQ-8275's NPU, so the operator never waits on the AI. They only wait on their own hands.

The part I like most is how ordinary the workflow is. There's no special hardware beyond a webcam, a projector, a few lengths of extrusion and the EVK. The SOP screens are drawn in Canva. The images come from a simple capture script, and the models are trained in Edge Impulse in an afternoon. To set up the station for a different product, you redraw the screens, capture new images, train new models and edit one config file. The code stays the same.

Because every step and every check is logged, the station also tracks cycle time without anyone holding a stopwatch. You can see which steps slow people down, where checks fail most often, and how a new joinee's times improve over their first week. That's useful for training, and also for spotting steps in the SOP itself that could be simpler.

Big thanks to Qualcomm and Edge Impulse. The IQ-8275 EVK made it practical to run nine object detection models on the edge without a GPU box or a cloud connection, and YOLO-Pro made training them straightforward.

If you build one for your own products, I'd love to see it :)
