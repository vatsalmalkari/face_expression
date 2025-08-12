import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import os
from model import EmotionCNN
from data_loaders import get_data_loaders

model_path = "models/improved_model.pt"  
device = torch.device("cpu")
model = EmotionCNN() 
model = model.to(device)

if os.path.exists(model_path):
    print("Loading model...")
    model.load_state_dict(torch.load(model_path, map_location=device))
    print("Model loaded, no training")
else:
    print("Model not found, training.")
def train_model(num_epochs=50, patience=10):
    train_loader, val_loader, test_loader, classes = get_data_loaders()
    device = torch.device("cpu")
    model = EmotionCNN(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
    train_losses, val_losses, val_accuracies = [], [], []
    best_val_loss, epochs_no_improve, best_model_path = float('inf'), 0, 'improved_model.pt'

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        train_losses.append(running_loss / len(train_loader))

        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        current_val_loss = val_loss / len(val_loader)
        val_losses.append(current_val_loss)
        val_accuracies.append(100 * correct / total)

        print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_losses[-1]:.4f}, '
              f'Val Loss: {val_losses[-1]:.4f}, Val Accuracy: {val_accuracies[-1]:.2f}%')
        scheduler.step(current_val_loss)

        if current_val_loss < best_val_loss:
            best_val_loss = current_val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)
            print("Validation loss improved. Continue")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print("Early stopping.")
                break

    plt.figure(figsize=(12, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.show()

    plt.figure(figsize=(12, 5))
    plt.plot(val_accuracies, label='Validation Accuracy')
    plt.title('Validation Accuracy')
    plt.legend()
    plt.show()
    
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        evaluate_model(model, test_loader, device)

def evaluate_model(model, data_loader, device):
    model.eval()
    test_labels, test_preds, correct, total = [], [], 0, 0
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            test_labels.extend(labels.cpu().numpy())
            test_preds.extend(predicted.cpu().numpy())

    print(f'Final Accuracy: {100 * correct / total:.2f}%')
    
    conf_matrix = confusion_matrix(test_labels, test_preds)
    disp = ConfusionMatrixDisplay(conf_matrix, display_labels=data_loader.dataset.classes)
    disp.plot()
    plt.title('Confusion Matrix')
    plt.show()

    print('Classification Report:')
    print(classification_report(test_labels, test_preds, target_names=data_loader.dataset.classes, zero_division=0))

if __name__ == '__main__':
    train_model()