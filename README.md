# Self-Driving Car Simulation Using CNN

CVI620 Final Project – Seneca Polytechnic

## About the project

We trained a convolutional neural network (CNN) to drive a car in the Udacity self-driving car simulator.
The model looks at the image from the car's front camera and predicts the **steering angle**, so the car stays on the road.

This is a **supervised regression** problem: each training image is labeled with the steering angle we used while driving,
and the model predicts a continuous number (not a class).

**Result:** the car drives the first track by itself in Autonomous Mode, including the curves and the bridge.
Screen recording: https://www.youtube.com/watch?v=zbaqAw_zYLE 

## Team and contributions

- **Maryam-Ya Touré:** repository setup, data collection, data loading, balancing and train/validation split, testing setup (TestSimulation), training fixes and tuning experiments, README
- **Duong Truong Phuc Nguyen:** data augmentation, image preprocessing, batch generator
- **Sean lI:** model architecture and evaluation, Windows setup

## Project structure

```
self-driving-car/
├── images/                   # graphs and examples used in this README
├── src/
│   ├── data/                 # driving_log.csv + IMG/ (not on GitHub, shared separately)
│   ├── data_loading.py       # reads the CSV, balances and splits the data
│   ├── data_balancing.py     # steering histogram and balancing
│   ├── augmentation.py       # random flip, brightness, zoom, pan, rotation
│   ├── preprocessing.py      # crop, YUV, blur, resize to 200x66, normalize
│   ├── batch_generator.py    # loads, augments and preprocesses images in batches
│   ├── model.py              # NVIDIA CNN: build, compile, train, save
│   ├── evaluation.py         # training and validation loss graph
│   ├── main.py               # runs the whole training pipeline
│   ├── TestSimulation.py     # runs the trained model in the simulator
│   └── model.h5              # our final trained model
├── README.md
├── package_list.txt          # Windows conda environment (from the professor)
└── pip-requirements.txt      # Windows pip packages
```

## Our approach

### 1. Data collection
We drove the car in **Training Mode** on the left track: **5 laps forward and 5 laps in the opposite direction**,
so the data has both left and right turns. This gave about **10,000 samples**.
We only use the **center camera** image and the **steering** value.

### 2. Balancing the data
**Problem:** around 80% of the samples had a steering angle of 0 (driving straight).
A model trained on this would learn to almost always go straight and fail in the curves.

**Solution:** we plotted a histogram of the steering angles (31 bins) and kept at most **700 samples per bin**,
removing random extra samples (mostly from the 0° bin). The line on the graphs shows this limit.

| Before balancing | After balancing |
| --- | --- |
| ![Before](images/histogram_before.png) | ![After](images/histogram_after.png) |

### 3. Train / validation split
We split the balanced data into **75% training and 25% validation** (`train_test_split`).
The validation set is never used for training, so it shows how well the model
handles images it has never seen.

### 4. Data augmentation (training data only)
To help the model generalize, each training image randomly gets (50% chance each):
**pan, zoom, rotation, brightness change, and horizontal flip**.
When an image is flipped, the steering angle is multiplied by **-1** (a left turn becomes a right turn).
Augmentation is applied **only to the training data**, never to validation data.

![Augmentation example](images/augmentation.png)

*Left: original image. Middle: random augmentation, here flipped, rotated and zoomed;
because of the flip, the sign of the steering angle changes. Right: preprocessed image (cropped, YUV, 200x66).
The colours look unusual because the YUV image is displayed as RGB.
(Generated with `show_augmentation()` from `batch_generator.py`.)*

### 5. Preprocessing
Every image (training and testing) goes through the same steps, as used by the NVIDIA model:
1. **Crop** the image to keep only the road (removes the sky and the car hood)
2. Convert **RGB to YUV**
3. **Gaussian blur** to reduce noise
4. **Resize to 200x66**
5. **Normalize** by dividing by 255

These steps are the same as the `preProcessing()` function in `TestSimulation.py`.
This is important: the model must receive images prepared exactly like the training images.

### 6. Batch generator
Images are loaded **in small batches during training** instead of all at once, to save memory.
For each batch, the generator loads the images, augments them (training only), preprocesses them,
and gives them to the model. Because the augmentation is random, the model sees new variations of the
images every epoch.

### 7. Model: NVIDIA CNN

| Layer | Details |
| --- | --- |
| Input | 66 x 200 x 3 (YUV image) |
| Conv2D | 24 filters, 5x5, stride 2, ReLU |
| Conv2D | 36 filters, 5x5, stride 2, ReLU |
| Conv2D | 48 filters, 5x5, stride 2, ReLU |
| Conv2D | 64 filters, 3x3, ReLU |
| Conv2D | 64 filters, 3x3, ReLU |
| Flatten | |
| Dense | 100, 50, 10 neurons, ReLU |
| Dense | **1 neuron, no activation** (steering angle) |

- **Last layer: 1 neuron with no activation**, because this is regression and the steering angle can be any value.
- **Loss: MSE** (mean squared error), the standard loss for regression. We also track **MAE** to read the error more easily.
- **ReLU activation:** it adds non-linearity (without it, the network would act like a linear function),
  and it learns faster than sigmoid in a deep network, because sigmoid is flat at both ends.
- **Optimizer: Adam with a small learning rate (0.0001).** The learning rate controls the size of each weight update.
  Our data is noisy (random augmentation and sharp keyboard steering), so we used small steps for stable training.

### 8. Training and evaluation
Final settings: **700 samples per bin, 10 epochs, batch size 32, 300 training steps and 100 validation steps per epoch**.

Because the batch generator runs forever, we set `steps_per_epoch` (how many batches make one epoch).
We use more steps than the dataset size divided by the batch size, because the random augmentation creates
new variations of the images each time.

![Loss graph](images/loss.png)

Both the training and validation losses go down, and the validation loss does not go back up,
so the model is learning without clear overfitting.
The validation loss is lower than the training loss because the training images are augmented (harder to predict),
while the validation images are the original ones.

### 9. Our experiments

We changed **one setting at a time** and tested every model in the simulator.

| Change | Result in the simulator |
| --- | --- |
| 1000 samples per bin | Good on the bridge, but sometimes too close to the edges in curves |
| **700 samples per bin** | **Drives the track correctly (curves and bridge)** |
| Learning rate 0.001 (instead of 0.0001) | Did not learn: the loss stayed flat and high |

**What we learned:**
- **Samples per bin is a trade-off.** Keeping more 0° samples helps on the bridge (a mostly straight section),
  but makes the model turn too little in curves. Fewer 0° samples make it turn more. 700 balanced both.
- **A low loss does not always mean good driving.** Training the final settings a second time gave a model
  with a similar loss that crashed. The train/validation split, the initial weights, the sampling and the
  augmentation are all random, so we tested every model in the simulator and kept the best one (`model.h5`).
- **The learning rate matters.** With 0.001 the steps were too big and overshot the minimum, so the model did not learn.

## Challenges and solutions

| Challenge | Solution |
| --- | --- |
| Most of the samples had a 0° steering angle | Balancing with a maximum of 700 samples per bin |
| `driving_log.csv` saves full paths from the computer that recorded the data | We keep only the file name and rebuild the path from `src/data/IMG/`, so it works on any computer |
| OpenCV reads images in BGR, but the simulator sends RGB | Images are converted to RGB when loaded, so training and testing match |
| Steering with the keyboard gave sudden, sharp angles | Balancing and tuning the samples per bin helped the model learn correct turns |
| The car touched the edges in curves | Tested different samples per bin; 700 worked best |
| The image paths cannot be used directly by `model.fit` | A batch generator loads, augments and preprocesses the images during training |
| The 2017 simulator only works with old versions of python-socketio and python-engineio | We installed older versions of both libraries (see Setup) |
| `float(model.predict(...))` fails with newer NumPy | We take the value with `[0][0]` in `TestSimulation.py` |
| The Mac simulator is an Intel app and was blocked by macOS | Installed Rosetta and removed the quarantine flag (`xattr -cr`) |
| Long training time | The validation loss stopped improving early, so we use 10 epochs |
| A flipped image turns a left curve into a right curve, so the label becomes wrong | When an image is flipped, the steering angle is multiplied by -1 |
| Applying every augmentation to every image would make the data unrealistic | Each augmentation has a 50% chance, so only part of the images change, each in a different way |
| Augmented validation images would give a wrong idea of the model's real performance | The batch generator augments only when `is_training=True`; validation images are only preprocessed |
| The `imgaug` library is not compatible with newer NumPy versions | We wrote the augmentations with OpenCV and NumPy only (`warpAffine`, `flip`), which work on every setup |
| All the data code was in one long `data_preprocessing.py` file, which was hard to share between team members | We split it into separate files (loading, balancing, augmentation, preprocessing, batch generator) so each member could work on their own part |
| `package_list.txt` does not include matplotlib and OpenCV, so the code failed with `ModuleNotFoundError` | We installed them with pip in the conda environment (`pip-requirements.txt`) |
| `conda` was not recognized in the VS Code terminal after installing Miniconda | Ran `conda init powershell` and restarted VS Code |
| Git refused to pull because of uncommitted local changes, and commits failed with "Author identity unknown" | Set the name and email with `git config --global`, and committed or reset local changes before pulling teammates' work |

## Setup

The training data is shared separately (too big for GitHub).
Unzip it into `src/data/` so you have `src/data/driving_log.csv` and `src/data/IMG/`.
The trained model (`src/model.h5`) is included, so you can test without training.

### Mac (Apple Silicon)

```bash
python3 -m venv sdcenv
source sdcenv/bin/activate
pip install tensorflow numpy pandas matplotlib scikit-learn "opencv-python<5" pillow flask eventlet "python-socketio==4.6.1" "python-engineio==3.13.2"
```

On Mac, the simulator may need Rosetta, and if macOS blocks it:
`xattr -cr /path/to/beta_simulator_mac.app`

### Windows (Conda)

```powershell
conda create --name environment --file package_list.txt -c conda-forge
conda activate environment
python -m pip install -r pip-requirements.txt
```

## How to run

### Train the model
```bash
cd src
python main.py
```
This shows the steering histograms (close each window to continue), trains the model,
saves `model.h5` and shows the loss graph.

### Test in the simulator
1. Make sure `model.h5` is in `src/`
2. Run:
   ```bash
   cd src
   python TestSimulation.py
   ```
3. Open the simulator, choose the left track and **Autonomous Mode**.
   The car drives by itself; the terminal shows the throttle, steering angle and speed for each frame.
