import json
from sklearn.metrics import f1_score, confusion_matrix, classification_report
import numpy as np

# Load the JSON file
input_file = '/mnt/data/kumar/code/testing_llama/test_asr_decodings_with_preds_gemma_3_4b.json'

with open(input_file, 'r') as f:
    data = json.load(f)

# Extract labels and predictions
labels = []
predictions = []

for item in data:
    labels.append(item['label'])
    # Convert prediction to binary: 'Correct' -> 1, 'Incorrect' -> 0
    pred = 1 if item['prediction'].strip().lower() == 'correct' else 0
    predictions.append(pred)

# Convert to numpy arrays
labels = np.array(labels)
predictions = np.array(predictions)

print("="*60)
print("Classification Metrics")
print("="*60)
print()

# Get unique classes
unique_classes = sorted(np.unique(labels))
print(f"Unique classes in data: {unique_classes}")
print(f"Total samples: {len(labels)}")
print()

# Calculate F1 score for each class directly
f1_per_class = f1_score(labels, predictions, labels=unique_classes, average=None)

print("F1 Score for Each Class:")
print("-"*60)
for cls, f1 in zip(unique_classes, f1_per_class):
    count = np.sum(labels == cls)
    print(f"Class {cls}: F1 Score = {f1:.4f} (n={count} samples)")

print()

# Calculate average F1 score
f1_average = np.mean(f1_per_class)

print("Average F1 Score:")
print("-"*60)
print(f"Average F1: {f1_average:.4f}")
print()

# Confusion Matrix
print("Confusion Matrix:")
print("-"*60)
cm = confusion_matrix(labels, predictions, labels=unique_classes)
print(f"{'':>10}", end='')
for cls in unique_classes:
    print(f"Pred {cls:>4}", end='')
print()
for i, cls in enumerate(unique_classes):
    print(f"True {cls:>4} |", end='')
    for j in range(len(unique_classes)):
        print(f"{cm[i, j]:>8}", end='')
    print()
print()

# Detailed Classification Report
print("Detailed Classification Report:")
print("-"*60)
print(classification_report(labels, predictions, labels=unique_classes, target_names=[f"Class {cls}" for cls in unique_classes]))
print()

# Additional statistics
accuracy = np.sum(labels == predictions) / len(labels)
print("Additional Metrics:")
print("-"*60)
print(f"Overall Accuracy: {accuracy:.4f}")
print()

# Distribution of labels and predictions
print("Label Distribution:")
print("-"*60)
for cls in unique_classes:
    count_label = np.sum(labels == cls)
    count_pred = np.sum(predictions == cls)
    print(f"Class {cls}: Ground Truth = {count_label}, Predictions = {count_pred}")
print()

print("="*60)
