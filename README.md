# Aerial Object Classification & Detection

Deep learning solution to classify aerial images into **Bird** or **Drone** using a Custom CNN and Transfer Learning (ResNet50, MobileNetV2, EfficientNetB0), with optional **YOLOv8** object detection and an interactive **Streamlit** web application.

## Project Structure

```text
Aerial Object Classification & Detection/
├── app.py                          # Streamlit web application (Classification + YOLOv8 Detection + Reports)
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── .gitignore
├── data/                           # Place datasets here (or use --data-dir)
│   ├── classification_dataset/     # train/, valid/, test/ with bird/ & drone/
│   └── object_detection_Dataset/   # train/, valid/, test/ with images/ & labels/
├── models/                         # Saved model checkpoints & best_model.json
├── reports/                        # EDA plots, confusion matrices, training curves, comparison report
├── notebooks/
│   └── aerial_object_classification_and_detection.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py                   # Paths, hyperparameters, and constants
│   ├── data_utils.py               # Dataset inspection, preprocessing, augmentation, demo generator
│   ├── eda.py                      # Step 1: Dataset exploration & visualization script
│   ├── models.py                   # CustomCNN & Transfer Learning architectures
│   ├── train_classifier.py         # Training loop with EarlyStopping & ModelCheckpoint
│   ├── evaluate.py                 # Confusion matrix, classification report, model comparison
│   └── yolo_pipeline.py            # YOLOv8 data.yaml generation, training, validation, inference
└── tests/
    └── test_pipeline.py            # End-to-end smoke tests
```

## Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare datasets**:
   Place your datasets inside `data/` (or pass `--data-dir` to the scripts):
   - `data/classification_dataset/{train,valid,test}/{bird,drone}/*.jpg`
   - `data/object_detection_Dataset/{train,valid,test}/{images,labels}/*`

## Usage

### 1. Exploratory Data Analysis (EDA)
```bash
python -m src.eda --data-dir data/classification_dataset
```

### 2. Train Classification Models
Train the Custom CNN and Transfer Learning models (`resnet50`, `mobilenet_v2`, `efficientnet_b0`):
```bash
python -m src.train_classifier --model custom_cnn --epochs 25
python -m src.train_classifier --model resnet50 --epochs 20 --fine-tune
python -m src.train_classifier --model mobilenet_v2 --epochs 20 --fine-tune
python -m src.train_classifier --model efficientnet_b0 --epochs 20 --fine-tune
```

### 3. Evaluate & Compare Models
Evaluate all trained checkpoints on the test set and generate `reports/model_comparison_report.md`:
```bash
python -m src.evaluate --data-dir data/classification_dataset
```

### 4. Object Detection with YOLOv8 (Optional)
Create `data.yaml`, train YOLOv8, validate, and run inference:
```bash
python -m src.yolo_pipeline --mode train --data-dir data/object_detection_Dataset --epochs 30
python -m src.yolo_pipeline --mode val --data-dir data/object_detection_Dataset
python -m src.yolo_pipeline --mode predict --source path/to/image.jpg
```

### 5. Launch Streamlit App
```bash
streamlit run app.py
```

## Running Tests
```bash
pytest tests/test_pipeline.py -v
```
