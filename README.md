# 🌴 Saudi Date Fruit Classification Using Deep Learning

Final project for the **Computer Vision for Developers** course.

> **نبذة:** مشروع رؤية حاسوبية يصنّف صورة حبة التمر إلى واحد من 9 أنواع باستخدام التعلّم العميق، ويقارن بين شبكة CNN مبنية من الصفر ونماذج جاهزة، ثم يصدّر أفضل نموذج إلى صيغة ONNX. حقق أفضل نموذج (ResNet18 بعد الضبط الدقيق) دقة **98.4%** على مجموعة الاختبار.

## 📌 Project Overview

This project trains a model to look at a photo of a date fruit and identify its variety. It covers the full pipeline: data exploration, augmentation, a custom CNN, transfer learning, fine-tuning, evaluation, model comparison and deployment.

The best model, a fine-tuned **ResNet18**, reached **98.4% accuracy** and **0.986 Macro F1** on the test set.

## ❓ Problem Description

Telling date varieties apart by eye takes experience, and some varieties look alike in color, shape and texture. This system automates that step, which could support sorting, quality control and consumer apps.

- **Task:** image classification (9 classes)
- **Input:** a photo of a date fruit
- **Output:** the predicted variety and a confidence score

## 🗂️ Dataset & Model Used

### Dataset

[Date Fruit Image Dataset in Controlled Environment](https://www.kaggle.com/datasets/wadhasnalhamdan/date-fruit-image-dataset-in-controlled-environment) (Kaggle), 1,658 images.

| Variety | Images | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Ajwa | 175 | 122 | 27 | 26 |
| Galaxy | 190 | 133 | 29 | 28 |
| Medjool | 135 | 94 | 20 | 21 |
| Meneifi | 232 | 162 | 35 | 35 |
| Nabtat Ali | 177 | 124 | 26 | 27 |
| Rutab | 146 | 102 | 22 | 22 |
| Shaishe | 171 | 120 | 25 | 26 |
| Sokari | 264 | 185 | 40 | 39 |
| Sugaey | 168 | 118 | 25 | 25 |
| **Total** | **1,658** | **1,160** | **249** | **249** |

The split is stratified (70 / 15 / 15) with a fixed random seed (42).

### Preprocessing and augmentation

- **All images:** resize to 256×256, crop to 224×224, normalize with ImageNet mean and standard deviation
- **Training only:** random crop, horizontal flip, rotation (±15°), brightness jitter (0.3)
- **Validation and test:** center crop, no random changes
- **Class imbalance** (largest to smallest class = 1.96): class-weighted loss during fine-tuning

### Models

| Model | Strategy |
|---|---|
| Custom CNN | Trained from scratch: 3 convolution blocks (32, 64, 128 filters), global average pooling, dropout 0.3 |
| ResNet18 | ImageNet pretrained, frozen, new last layer |
| MobileNetV3-Small | ImageNet pretrained, frozen, new last layer |
| EfficientNet-B0 | ImageNet pretrained, frozen, new last layer |
| **ResNet18 (fine-tuned)** | `layer4` and the last layer unfrozen, class-weighted loss |

**Training settings:** Adam optimizer, cross-entropy loss, batch size 32, 5 epochs. Learning rate 0.001, or 0.0001 for fine-tuning. The epoch with the highest validation accuracy is kept.

## 🔄 Workflow / Architecture

The project works in seven stages:

1. **Data collection:** the dataset is downloaded from Kaggle, and each folder name is used as the variety label.
2. **Exploration:** the images per variety are counted and sample photos are reviewed.
3. **Splitting:** the data is divided into training, validation and test sets.
4. **Preparation:** all photos are resized and normalized, and training photos are also augmented.
5. **Training:** a custom CNN is trained first, then three frozen pretrained models, then a fine-tuned ResNet18.
6. **Evaluation:** all models are compared on the test set, and the one with the highest Macro F1 is selected.
7. **Deployment:** the selected model is exported to ONNX and can be used with a webcam.

### Deployment

The best model is exported to **ONNX** so it can run with ONNX Runtime without PyTorch. On a test image, PyTorch and ONNX gave the same result (Sokari, 97.8%).

The notebook also includes a **live webcam demo** (Step 18). It does not work in Colab: download `best_model.pt`, run the webcam cells on your computer and press **Q** to stop.

## 📊 Results & Evaluation

Test set results (249 images). Precision, recall and F1 are macro-averaged.

| Model | Accuracy | Precision | Recall | Macro F1 | Time per image (ms) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|
| **ResNet18 (fine-tuned)** | **0.984** | **0.989** | **0.983** | **0.986** | 2.55 | 42.65 |
| EfficientNet-B0 (frozen) | 0.916 | 0.921 | 0.914 | 0.914 | 8.12 | 15.33 |
| ResNet18 (frozen) | 0.867 | 0.898 | 0.864 | 0.867 | 3.42 | 42.65 |
| MobileNetV3-Small (frozen) | 0.843 | 0.898 | 0.839 | 0.853 | 5.85 | 5.83 |
| Custom CNN | 0.430 | 0.300 | 0.406 | 0.301 | 0.75 | 0.36 |

*Inference time was measured on a Google Colab T4 GPU. Times on a phone or CPU will differ. Size counts model weights only.*

### Key observations

- Transfer learning performed far better than training from scratch in 5 epochs.
- Fine-tuning raised ResNet18 Macro F1 from 0.867 to 0.986.
- EfficientNet-B0 and MobileNetV3-Small are smaller alternatives when storage matters, with lower accuracy.

### Successful prediction

A Medjool test image was classified as **Medjool** with 98% confidence.

### Failure cases

The best model misclassified only 4 of 249 test images:

| True variety | Predicted as | Count |
|---|---|---:|
| Galaxy | Meneifi | 1 |
| Galaxy | Sokari | 1 |
| Shaishe | Sokari | 1 |
| Sugaey | Meneifi | 1 |

Similar color, shape or size is a likely reason for these mix-ups.

### Photos from outside the dataset

Three other photos, showing many dates together, got low confidence (45% to 56%). The training images show a single date on a plain background, so the model is less reliable on groups of dates and other scenes.

## 🛠️ Technologies Used

- Python
- PyTorch and Torchvision
- scikit-learn
- NumPy and pandas
- Matplotlib and Seaborn
- Pillow and tqdm
- KaggleHub
- OpenCV
- ONNX and ONNX Runtime
- Google Colab (T4 GPU)

## ▶️ How to Run the Project

### Option 1: Google Colab (recommended)

1. Upload `Date_Fruit_Final_Project.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run the cells from top to bottom. The dataset downloads automatically. If Kaggle asks you to sign in, do so and run the download step again.

### Option 2: Local machine

Download the project, install the libraries listed under Technologies Used along with Jupyter Notebook, and run the notebook from top to bottom. Before running it, change the dataset folder in the download step from the Colab location to a folder on your computer.

### Outputs

| File | Description |
|---|---|
| `best_model.pt` | Best PyTorch model with class names and preprocessing settings |
| `date_classifier.onnx` | Exported ONNX model (42.6 MB) |

## 🔮 Future Improvements

- Collect photos with varied backgrounds, lighting and phone cameras.
- Add object detection (for example YOLO) to locate and classify several dates in one photo.
- Check the dataset for near-duplicate photos across the train and test splits.
- Choose the best model using the validation set, keeping the test set only for the final score.
- Apply quantization to reduce model size.
- Add an "unknown" option for low-confidence or non-date images.
- Build a mobile or web app around the ONNX model.

## 🎓 SDAIA Academy GitHub Repository Link

[https://github.com/SDAIAAcademy](https://github.com/SDAIAAcademy)
