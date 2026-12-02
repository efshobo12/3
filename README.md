# 3[README.md](https://github.com/user-attachments/files/35716605/README.md)
# WVU Data Science Club - Machine Learning Assignment

Python code for the WVU Data Science Club assignment: handwritten digits, audio classification and clustering, and neurophysiological (MEG/EEG) data.

**Author:** YOUR NAME HERE  
**Course / Club:** WVU Data Science Club

---

## What is in this repository

| File | Assignment part | What it does |
|---|---|---|
| `part1_1_mnist_mlp_replication.py` | 1.1 Replicability | Neural network (`MLPClassifier`) on the scikit-learn digits dataset, run 30 times to get an average accuracy |
| `part1_2_dimensionality_reduction.py` | 1.2 Adjust and develop | Reduces the 64-dimensional digit images to 2-D with five unsupervised methods (PCA, Kernel PCA, Isomap, LLE, t-SNE) and plots each one, one colour per digit |
| `part2_1_audio_gradient_boosting.py` | 2.1 Replicability | Barbie-vs-Puppy audio classification: mel-spectrograms + `GradientBoostingClassifier`, reports accuracy and F1 |
| `part2_2_audio_clustering.py` | 2.2 Adjust and adapt | Hides the labels and clusters the audio with K-Means, DBSCAN and Agglomerative clustering, then compares the clusters with the true labels |
| `part3_1_task1_mne_overview.py` | 3.1 Task 1 | MNE-Python overview of MEG/EEG analysis (sample dataset) |
| `part3_1_task2_mne_strf.py` | 3.1 Task 2 | Spectro-temporal receptive field (STRF) estimation with ridge and Laplacian regularisation |
| `requirements.txt` | - | Python packages needed |
| `images/part1_2_all_methods.png` | 1.2 | Example output: all five 2-D projections side by side |

`part2_2_audio_clustering.py` imports from `part2_1_audio_gradient_boosting.py`, so keep both files in the same folder.

---

## Setup (do this once)

You need **Python 3.10, 3.11 or 3.12**. Very new versions (3.13 and above) can break `librosa`.

1. Install Python 3.12 from <https://www.python.org/downloads/>. On Windows, tick **"Add Python to PATH"** in the installer.
2. Install [Visual Studio Code](https://code.visualstudio.com/) and its **Python** and **Jupyter** extensions.
3. Download this repository (green **Code** button > **Download ZIP**, then unzip it) or clone it:
   ```
   git clone <this repository's URL>
   ```
4. In VS Code, choose **File > Open Folder** and open the repository folder.
5. Open a terminal with **Terminal > New Terminal** and create a virtual environment:

   Windows:
   ```
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   ```
   Mac / Linux:
   ```
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```
   `(.venv)` should now appear at the start of the terminal line.
6. Install the packages:
   ```
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
7. Press `Ctrl+Shift+P` (`Cmd+Shift+P` on Mac), choose **Python: Select Interpreter**, and pick the one with `.venv` in its name.

---

## How to run each part

Every file can be run in two ways:
- **Whole file:** open it and click the play button at the top right (or run `python filename.py` in the terminal). Plot windows pop up; close each to continue.
- **Cell by cell:** the files are split into `# %%` cells. Click **Run Cell** above a cell, or press `Shift+Enter`, and plots appear inside VS Code.

### Part 1.1 - Digits neural network
```
python part1_1_mnist_mlp_replication.py
```
Prints the training and test accuracy of one run, then the accuracy of 30 runs and their **average**. Saves plots to `outputs/`.
No download needed; the dataset ships with scikit-learn. Takes about a minute.

### Part 1.2 - Dimensionality reduction (64-D to 2-D)
```
python part1_2_dimensionality_reduction.py
```
Draws one 2-D plot per method (each digit has its own colour) plus a combined figure, and prints a silhouette score for each method so the visual differences can be compared with a number. t-SNE is the slowest step (seconds to a minute). Plots are saved in `outputs/`; an example is in `images/`.

### Part 2.1 - Audio classification (Barbie vs Puppy)
1. Download the dataset from the link in the [GeeksforGeeks tutorial](https://www.geeksforgeeks.org/nlp/audio-classification-using-spectrograms/) (Google Drive: <https://drive.google.com/file/d/1lNUGw8VMXvY2Yu6aITYlOCNaj8y-KbNB/view?usp=sharing>).
2. Put `archive.zip` in the repository folder, next to the scripts.
3. Check the two settings near the top of `part2_1_audio_gradient_boosting.py`:
   ```python
   ZIP_PATH = "archive.zip"
   DATA_DIR = "barbie_vs_puppy/barbie_vs_puppy"   # folder that directly contains barbie/ and puppy/
   ```
   The zip is extracted automatically on the first run. If you unzipped it yourself, set `ZIP_PATH = None` and point `DATA_DIR` at the folder that holds the `barbie` and `puppy` folders.
4. Run:
   ```
   python part2_1_audio_gradient_boosting.py
   ```
It prints the **accuracy** and **F1 score** and a classification report. Training can take a few minutes because each audio clip becomes a very long feature vector.

### Part 2.2 - Audio clustering
Uses the same dataset and settings as Part 2.1.
```
python part2_2_audio_clustering.py
```
It runs K-Means, DBSCAN and Agglomerative clustering without using the labels, then compares each result with the true "barbie" / "puppy" labels. It prints a table of scores (accuracy after best matching, adjusted Rand index, NMI, homogeneity, completeness, V-measure, silhouette) and saves `outputs/part2_2_clustering_comparison.png`.

To test the code without any audio, set `DEMO = True` near the top of the file. This uses made-up data and its scores mean nothing; set it back to `False` for the real run.

### Part 3 - MNE-Python (neurophysiological data)
```
python part3_1_task1_mne_overview.py
python part3_1_task2_mne_strf.py
```
- Task 1 downloads the MNE **sample** dataset (about 1.5 GB) to `~/mne_data` on the first run, so you need internet and free disk space. It is easiest to run cell by cell. The 3-D brain plots at the end need `pyvista` and `pyvistaqt` (`pip install pyvista pyvistaqt PyQt6`); if they are missing that cell prints a message and the rest still works.
- Task 2 downloads the small **mtrf** dataset on the first run. It simulates a neural response from a real speech spectrogram, then recovers the receptive field with ridge and Laplacian regularisation.

Both scripts follow the official MNE tutorials ([overview](https://mne.tools/stable/auto_tutorials/intro/10_overview.html), [STRF](https://mne.tools/stable/auto_tutorials/machine-learning/30_strf.html)) and use a recent MNE version (`pip install -U mne`).

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `pip install librosa` fails | Check `python --version`. Use Python 3.10-3.12 in a fresh virtual environment. |
| `FileNotFoundError` for the audio data | Fix `ZIP_PATH` / `DATA_DIR` in `part2_1_audio_gradient_boosting.py`. Paths are relative to the folder you opened in VS Code. |
| `ModuleNotFoundError: part2_1_audio_gradient_boosting` | Keep `part2_1...py` and `part2_2...py` in the same folder, and open that folder in VS Code. |
| `ModuleNotFoundError` for any package | The virtual environment is not active or not selected. Repeat setup steps 5-7. |
| MNE function not found or deprecation error | Update MNE: `pip install -U mne`. |
| Plots do not appear | Run in VS Code (play button or `Shift+Enter`), not over a remote terminal without a display. |

---

## Notes on the methods

- **1.1:** `MLPClassifier` is a feed-forward neural network trained with backpropagation. Pixel values are scaled from 0-16 to 0-1 first; without scaling, stochastic gradient descent at this learning rate fails to learn (about 10% accuracy).
- **1.2:** All five reduction methods are unsupervised. The digit labels are used only to colour the points, never to fit the methods.
- **2.1:** Each clip's first 3 seconds become a mel-spectrogram (in decibels), zero-padded to the longest clip and flattened to one vector. Gradient Boosting builds shallow decision trees one after another, each correcting the previous ones' errors.
- **2.2:** Features are standardised, then reduced to 50 principal components (flattened spectrograms have about 16,000 dimensions, where distances become unreliable). The true labels are used only afterwards, for scoring.
- **3.1:** Task 2 is a linear encoding model: a time-delayed copy of the stimulus predicts the response, with ridge or Laplacian regularisation, and the regularisation strength is chosen by held-out R squared.

## Credits

Code follows the tutorials linked above (GeeksforGeeks audio classification; the python-course.eu digits network; the MNE-Python overview and STRF tutorials) and was adapted for this assignment.
