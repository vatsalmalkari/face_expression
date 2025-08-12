import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from model import EmotionCNN 

def get_test_loader(test_dir='archive/test', batch_size=32):
    # Non-augmented transforms for the test data
    test_transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    test_dataset = datasets.ImageFolder(root=test_dir, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    return test_loader, test_dataset.classes

def evaluate_model(model_path='models/improved_model.pt'):

    # Get test data loader and class names
    test_loader, class_names = get_test_loader()
    print(f"Evaluating model on test data with {len(class_names)} classes: {class_names}")

    # Initialize the model and load the trained weights
    model = EmotionCNN(num_classes=len(class_names))
    device = torch.device("cpu")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    test_labels, test_preds = [], []
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            
            # For overall accuracy
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # For confusion matrix and classification report
            test_labels.extend(labels.cpu().numpy())
            test_preds.extend(predicted.cpu().numpy())
    
    print(f'\nAccuracy of the model: {100 * correct / total:.2f}%')
    
    conf_matrix = confusion_matrix(test_labels, test_preds, labels=range(len(class_names)))
    disp = ConfusionMatrixDisplay(conf_matrix, display_labels=class_names)
    disp.plot(cmap='Blues', xticks_rotation='vertical')
    plt.title('Confusion Matrix')
    plt.show()

    print('Classification Report:')
    print(classification_report(test_labels, test_preds, target_names=class_names, zero_division=0))

    
if __name__ == '__main__':
    evaluate_model()