# Face Recognition with CNN and Transfer Learning (MobileNetV2)

## 📌 Project Overview

Face recognition is one of the most important tasks in the field of computer vision with wide applications in **security, biometrics, and human-computer interaction**.
The goal of this project is to **compare the performance of two different approaches** for face recognition on the **Yale Face Dataset**:

1. A **Convolutional Neural Network (CNN)** built from scratch.
2. A **Transfer Learning approach** using **MobileNetV2** pre-trained on ImageNet.

---

## 📂 Dataset: Yale Face Database

The Yale dataset contains images of different individuals under various conditions such as **different facial expressions, illumination variations, and the presence of glasses**.

* Images were preprocessed using **MTCNN** to detect and crop faces from backgrounds.
* Cropped faces were resized to **160×160 pixels**.
* For the CNN approach, images were converted to **grayscale**.
* For Transfer Learning, images were kept in **RGB** format to match MobileNetV2 input requirements.

---

## ⚙️ Methodology

### 1. CNN from Scratch

The CNN model was implemented with the following pipeline:

* **Preprocessing**: Grayscale conversion, normalization (pixel values scaled to \[0,1]).
* **Architecture**:

  * Three convolutional layers with filter sizes (32, 64, 128) and kernel size **3×3**.
  * **Activation functions**:

    * Linear activation in the first layer (to preserve initial details).
    * ReLU for subsequent layers (to introduce non-linearity).
  * **MaxPooling (2×2)** after each convolutional block for spatial downsampling.
  * **L2 regularization** applied to prevent overfitting.
  * **Flatten → Dense(128, ReLU) → Dropout(0.5)**.
  * **Output Layer**: Dense(NUM\_CLASSES, Softmax).
* **Training Setup**:

  * Optimizer: **Adam (lr=0.0003)**.
  * Loss: **Categorical Crossentropy**.
  * Callbacks: **EarlyStopping** and **ReduceLROnPlateau**.

📊 **CNN Results**:

* Accuracy: **77%**
* Macro F1-score: **0.72**
* Observation: Some classes with fewer samples or high similarity were misclassified.

---

### 2. Transfer Learning with MobileNetV2

The second approach leveraged **MobileNetV2**, a lightweight CNN pre-trained on ImageNet:

* **Base Model**: MobileNetV2 loaded without its top (fully connected) layers.
* **Freezing Strategy**: Base layers frozen initially, then partially unfrozen for fine-tuning.
* **Added Layers**:

  * **GlobalAveragePooling2D** to reduce dimensions.
  * **Dropout(0.5)** for regularization.
  * **Dense(NUM\_CLASSES, Softmax)** for classification.
* **Training Setup**:

  * Optimizer: **Adam (lr=0.001)**.
  * Loss: **Categorical Crossentropy with label smoothing**.
  * Callbacks: **EarlyStopping** and **ReduceLROnPlateau**.

📊 **MobileNetV2 Results**:

* Accuracy: **87%**
* Macro F1-score: **0.87**
* Observation: More stable and consistent across all classes compared to CNN.

---

## 📈 Performance Comparison

| Model          | Accuracy | Macro F1-score | Notes                                                          |
| -------------- | -------- | -------------- | -------------------------------------------------------------- |
| CNN (Scratch)  | 77%      | 0.72           | Misclassifications in some classes, prone to overfitting.      |
| MobileNetV2 TL | 87%      | 0.87           | More robust, stable across all classes, better generalization. |

✅ **Conclusion**: Transfer Learning with MobileNetV2 outperformed the CNN built from scratch, especially given the **limited dataset size**. While custom CNNs can be effective with large-scale data, pre-trained models provide significant advantages when data is scarce.

---

## 🚀 How to Run the Project

1. Clone the repository:

   ```bash
   git clone https://github.com/your-username/face-recognition-yale.git
   cd face-recognition-yale
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Prepare the Yale dataset (place images in `data/` folder).

4. Run the training scripts:

   * For CNN:

     ```bash
     python train_cnn.py
     ```
   * For Transfer Learning:

     ```bash
     python train_mobilenet.py
     ```

5. Evaluate models and check performance metrics in `results/`.

---

## 📌 Future Work

* Experiment with other pre-trained models (ResNet50, EfficientNet).
* Apply data augmentation to improve CNN performance.
* Extend the system for real-time face recognition.

---

## ✨ Acknowledgements

* **Yale Face Database** for providing the dataset.
* **TensorFlow/Keras** for deep learning frameworks.
* **MTCNN** for face detection and preprocessing.

---

Would you like me to also add **visuals (like confusion matrices, accuracy/F1 comparison plots, and sample predictions)** into the README to make it more professional for GitHub?
