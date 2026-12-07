# Self-Driving Car Simulation Using CNN

CVI620 Final Project – Seneca Polytechnic

## About the project

We train a convolutional neural network (CNN) to drive a car in the Udacity
self-driving car simulator. The model looks at the image from the car's front
camera and predicts the steering angle, so the car stays on the road.

## Team

- Maryam-Ya Touré
- Duong Truong Phuc Nguyen
- Sean Li

## Project structure

```
self-driving-car/
├── src/
│ ├── data/ # driving_log.csv + IMG/ (not on GitHub)
│ ├── data_preprocessing.py # load, balance, augment and preprocess the data
│ ├── model.py # the NVIDIA CNN model
│ ├── main.py # trains the model and saves model.h5
│ ├── evaluation.py # training graphs
│ └── TestSimulation.py # runs the trained model in the simulator
├── README.md
├── package_list.txt
└── .gitignore
```

## Data

The training data is recorded with the simulator in Training Mode
(5 laps forward and 5 laps in reverse on the left track).
The data is too big for GitHub, so it is shared separately.
Put the `driving_log.csv` file and the `IMG/` folder inside `src/data/`.

## Setup

Create the Conda environment from the Conda packages, then install the packages
that were originally installed with pip:

```powershell
conda create --name environment --file package_list.txt -c conda-forge
conda activate environment
python -m pip install -r pip-requirements.txt
```

## How to run

To be added.
