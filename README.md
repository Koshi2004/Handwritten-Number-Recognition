# Handwritten Multi-Digit Number Recognition

Turn a photo of a handwritten number (for example `5827`) into the text `5827`, using a small neural network and classical image processing.

> **Status:** Phase 1 (single-digit model) ✅ · Phase 2 (multi-digit pipeline) ✅ · Phase 3 (testing on real handwriting and improvements) 🚧

This is a learning project. The goal is to understand every part of the system, so each notebook explains the theory, the reasoning behind each step, and what to check in the output.

---

## Results so far

| Stage | What was measured | Result |
|---|---|---|
| Phase 1 | Single digit, MNIST test set (10,000 images) | **≈ 97.3 %** accuracy |
| Phase 2 | Whole number, 13 **synthetic** sample photos | **11 / 13** numbers correct (84.6 %) |
| Phase 2 | Single digits inside those 13 photos | 49 / 52 correct (94.2 %) |
| Phase 2 | Wrong number of digits found (segmentation errors) | 0 |

> ⚠️ **Honest note on the Phase 2 numbers.** The 13 images in `sample_images/` are **synthetic**: generated "handwritten-like" photos with lighting gradients, noise and slight rotation. They are **not** real handwriting. They are useful for testing the pipeline, but they say little about real-world accuracy. Real handwriting photos are evaluated in Phase 3, and that result will replace this table.

**What went wrong in Phase 2:** both failures were on coloured paper, and both were *recognition* errors (the digits were found correctly, but the model read a 7 as a 2, and a 1 as an 8). The model was confident while wrong, so a simple "low confidence → warning" rule would not catch these. This is the starting point for Phase 3.

---

## How it works

The model from Phase 1 reads **one clean, centred digit** in a 28 × 28 image. A photo is different, so most of the work is preparing the image so that the model sees what it was trained on.

```
photo → gray → blur → threshold → contours → sort → 28×28 digits → model → "5827"
```

| Step | What happens | Why |
|---|---|---|
| 1. Load | `cv2.imread` (BGR colour array) | Get pixels into memory |
| 2. Gray | $\text{Gray} = 0.299R + 0.587G + 0.114B$ | One brightness value per pixel |
| 3. Blur | Gaussian blur, 5 × 5 | Remove small noise before thresholding |
| 4. Threshold | Otsu's method, inverted | Ink becomes white on black, like MNIST |
| 5. Contours | `findContours` (outer contours), area filter | Find each digit and ignore specks |
| 6. Sort | Order boxes by left edge $x$ | `7285` and `5827` use the same digits |
| 7. MNIST-style | Crop, scale longer side to 20 px, centre in 28 × 28 | Match the training data format |
| 8. Predict | Divide by 255, model, softmax, argmax | One digit per box |
| 9. Join | Concatenate the digits | The final number |

**The model** (`models/digit_model.keras`): `Flatten → Dense(128, ReLU) → Dense(10)` with 101,770 parameters, trained with Adam and sparse categorical cross-entropy (`from_logits=True`) for 5 epochs.

$$p_k = \frac{e^{z_k}}{\sum_{j=0}^{9} e^{z_j}} \qquad \hat d = \arg\max_k\, p_k$$

---

## Project structure

```
handwritten-number-recognition/
├── notebooks/
│   ├── 01_mnist_exploration.ipynb       # data, shapes, normalisation
│   ├── 02_single_digit_model.ipynb      # model, training, evaluation, error analysis
│   └── 03_multi_digit_recognition.ipynb # photo → number pipeline
├── models/
│   └── digit_model.keras                # trained single-digit model
├── sample_images/                       # 13 synthetic test photos (ground truth in the file name)
├── requirements.txt
├── .gitignore
└── README.md
```

Planned: `app/digit_pipeline.py` (reusable pipeline code), `04_testing_and_improvements.ipynb`, and a small UI.

---

## Setup (Windows, PowerShell)

```powershell
git clone https://github.com/Koshi2004/Handwritten-Number-Recognition.git
cd Handwritten-Number-Recognition

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Open the folder in VS Code, select the `.venv` interpreter as the notebook kernel, and run the notebooks **in order** (01 → 02 → 03). Notebook 03 needs the model saved by notebook 02 (already included in `models/`).

---

## Known limitations

- **Simple model.** A fully connected network is sensitive to where and how a digit is drawn. A convolutional network would be more robust.
- **Single line only.** Digits are ordered left to right, so multi-line numbers are not supported.
- **Dark ink on lighter paper.** If ink and paper have similar brightness in grayscale, the digits can vanish after thresholding.
- **Separate digits.** Touching or broken digits can be merged or split by the contour step.
- **Confidence is not correctness.** The model can be confidently wrong.

---

## Roadmap

- [x] Phase 1: MNIST exploration and single-digit model
- [x] Phase 2: Multi-digit recognition with OpenCV
- [ ] Phase 3: Real handwriting test set, error analysis, improvements (centring by centre of mass, robustness to shadows and coloured paper, CNN with augmentation)
- [ ] Phase 4: Simple UI (upload a photo, see the recognised number)
- [ ] Phase 5: Final README results and write-up

---

## What I learned

- Why data must be preprocessed the same way at training and prediction time (**domain shift**)
- OpenCV basics: BGR vs RGB, thresholding, contours, bounding boxes
- Reading learning curves, confusion matrices and individual errors instead of a single accuracy number
- Why a sequence is harder than a digit: an $n$-digit number is right with probability about $p^{\,n}$