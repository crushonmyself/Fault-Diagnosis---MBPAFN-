import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os
import time
import warnings
import pandas as pd
from model import MBPAFN

# 参数与配置
torch.manual_seed(100)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 字体设置
from matplotlib import rcParams

rcParams['font.family'] = 'Times New Roman'
rcParams['font.sans-serif'] = ['SimSun'] + rcParams['font.sans-serif']
rcParams['font.size'] = 10

warnings.filterwarnings('ignore')

# 设置随机种子
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# 设置保存路径
IMAGE_WIDTH = 3.15
IMAGE_HEIGHT = 3.15
DPI = 300
SAVE_DIR = "path"
MODEL_DIR = "path"
CSV_DIR = "path"
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(CSV_DIR, exist_ok=True)
IMAGE_FORMAT = "tiff"


def train_model(model, train_dataloader, test_dataloader, criterion, optimizer, num_epochs=10):
    model.train()
    train_losses, train_accuracies = [], []
    test_losses, test_accuracies = [], []
    epoch_numbers = []

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    current_model_dir = os.path.join(MODEL_DIR, f"bearing_fault_{timestamp}")
    os.makedirs(current_model_dir, exist_ok=True)

    best_train_acc = 0.0
    best_test_acc = 0.0
    best_test_model_path = ""

    for epoch in range(num_epochs):
        epoch_numbers.append(epoch + 1)

        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_dataloader:
            if inputs.dim() > 2:
                inputs = inputs.squeeze()

            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()


        epoch_loss = running_loss / len(train_dataloader)
        epoch_accuracy = correct / total
        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_accuracy)


        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for inputs, labels in test_dataloader:
                if inputs.dim() > 2:
                    inputs = inputs.squeeze()

                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                test_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()


        test_loss /= len(test_dataloader)
        test_accuracy = test_correct / test_total
        test_losses.append(test_loss)
        test_accuracies.append(test_accuracy)


        print(f"Epoch [{epoch + 1}/{num_epochs}] - "
              f"Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_accuracy:.4f} | "
              f"Test Loss: {test_loss:.4f}, Test Acc: {test_accuracy:.4f}")


        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': epoch_loss,
            'train_acc': epoch_accuracy,
            'test_loss': test_loss,
            'test_acc': test_accuracy,
        }
        torch.save(checkpoint, os.path.join(current_model_dir, f"epoch_{epoch + 1}.pth"))

        # 保存最佳模型
        if epoch_accuracy > best_train_acc:
            best_train_acc = epoch_accuracy
            torch.save(model.state_dict(), os.path.join(current_model_dir, "best_train_model.pth"))

        if test_accuracy > best_test_acc:
            best_test_acc = test_accuracy
            best_test_model_path = os.path.join(current_model_dir, "best_test_model.pth")
            torch.save(model.state_dict(), best_test_model_path)
            print(f"  ↳ Saved new best test model with accuracy: {best_test_acc:.4f}")


    final_checkpoint = {
        'epoch': num_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_losses[-1],
        'train_acc': train_accuracies[-1],
        'test_loss': test_losses[-1],
        'test_acc': test_accuracies[-1],
    }
    torch.save(final_checkpoint, os.path.join(current_model_dir, "final_model.pth"))


    training_curve_df = pd.DataFrame({
        'Epoch': epoch_numbers,
        'Train_Loss': train_losses,
        'Train_Accuracy': train_accuracies,
        'Test_Loss': test_losses,
        'Test_Accuracy': test_accuracies
    })
    training_curve_df.to_csv(os.path.join(CSV_DIR, "training_curves.csv"), index=False)

    return train_losses, train_accuracies, test_losses, test_accuracies, best_test_model_path



def tsne_visualization(data, labels, title, filename):
    # 设置字体
    rcParams['font.family'] = 'sans-serif'
    rcParams['font.sans-serif'] = ['SimSun', 'Times New Roman']
    rcParams['font.size'] = 10


    if isinstance(data, torch.Tensor):
        data = data.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()

    print(f"Performing t-SNE on {len(data)} samples...")


    tsne = TSNE(n_components=2, random_state=SEED, perplexity=30, n_iter=1000)
    data_2d = tsne.fit_transform(data)


    tsne_df = pd.DataFrame({
        'TSNE1': data_2d[:, 0],
        'TSNE2': data_2d[:, 1],
        'Class': labels
    })
    tsne_df.to_csv(os.path.join(CSV_DIR, f"{filename}.csv"), index=False)
    print(f"Saved t-SNE data to CSV: {os.path.join(CSV_DIR, f'{filename}.csv')}")

    plt.figure(figsize=(1.2 * IMAGE_WIDTH, IMAGE_HEIGHT))

    cmap = plt.cm.get_cmap('tab10', NUM_CLASSES)
    scatter = plt.scatter(data_2d[:, 0], data_2d[:, 1], c=labels, cmap=cmap, s=10, alpha=1)

    cbar = plt.colorbar(scatter, ticks=range(NUM_CLASSES))
    cbar.set_label('Fault Class')

    plt.title(title, fontsize=rcParams['font.size'])
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"{filename}.{IMAGE_FORMAT}"), format=IMAGE_FORMAT, dpi=DPI)
    plt.close()
    print(f"Saved t-SNE plot: {filename}.{IMAGE_FORMAT}")


def plot_confusion_matrix(labels, preds, num_classes, filename):
    cm = confusion_matrix(labels, preds)

    cm_df = pd.DataFrame(cm,
                         index=[f"True_Class_{i}" for i in range(num_classes)],
                         columns=[f"Pred_Class_{i}" for i in range(num_classes)])
    cm_df.to_csv(os.path.join(CSV_DIR, f"{filename}.csv"))
    print(f"Saved confusion matrix data to CSV: {os.path.join(CSV_DIR, f'{filename}.csv')}")

    predictions_df = pd.DataFrame({
        'True_Label': labels,
        'Predicted_Label': preds
    })
    predictions_df.to_csv(os.path.join(CSV_DIR, "test_predictions.csv"), index=False)
    print(f"Saved test predictions data to CSV: {os.path.join(CSV_DIR, 'test_predictions.csv')}")

    plt.figure(figsize=(1.1 * IMAGE_WIDTH, IMAGE_HEIGHT))

    ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
                     xticklabels=[f"c{i}" for i in range(num_classes)],
                     yticklabels=[f"c{i}" for i in range(num_classes)])

    plt.xlabel('Predicted Fault Class', fontsize=rcParams['font.size'])
    plt.ylabel('True Fault Class', fontsize=rcParams['font.size'])
    plt.title('Confusion Matrix', fontsize=rcParams['font.size'])

    for _, spine in ax.spines.items():
        spine.set_visible(True)
        spine.set_linewidth(0.7)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"{filename}.{IMAGE_FORMAT}"), format=IMAGE_FORMAT, dpi=DPI)
    plt.close()
    print(f"Saved confusion matrix: {filename}.{IMAGE_FORMAT}")


def main(train_dataloader, test_dataloader):
    print("=" * 80)
    print("轴承故障诊断模型初始化")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MBPAFN(input_length=2048, num_classes=NUM_CLASSES).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数总数: {total_params:,}")

    print("\n" + "=" * 80)
    print("开始训练轴承故障诊断模型")
    print("=" * 80)

    start_time = time.time()

    train_losses, train_accuracies, test_losses, test_accuracies, best_model_path = train_model(
        model, train_dataloader, test_dataloader, criterion, optimizer, num_epochs=NUM_EPOCHS
    )

    training_time = time.time() - start_time
    print(f"\n训练完成! 耗时: {training_time:.2f} 秒 ({training_time / 60:.2f} 分钟)")

    print("\n" + "=" * 80)
    print("在测试集上进行最终评估")
    print("=" * 80)

    print(f"加载最佳测试模型: {best_model_path}")
    model.load_state_dict(torch.load(best_model_path))
    model.eval()

    all_preds = []
    all_labels = []
    test_loss = 0.0
    test_correct = 0
    test_total = 0

    with torch.no_grad():
        for inputs, labels in test_dataloader:
            if inputs.dim() > 2:
                inputs = inputs.squeeze()

            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_loss /= len(test_dataloader)
    test_accuracy = test_correct / test_total

    print(f"最终测试损失: {test_loss:.4f}")
    print(f"最终测试准确率: {test_accuracy:.4f}")

    print("\n分类报告:")
    print(classification_report(
        all_labels,
        all_preds,
        digits=4,
        target_names=[f"故障类型 {i}" for i in range(NUM_CLASSES)]
    ))

    print("\n" + "=" * 80)
    print("提取特征用于可视化")
    print("=" * 80)

    model.eval()
    train_features = []
    train_labels_list = []
    with torch.no_grad():
        for inputs, labels in train_dataloader:
            if inputs.dim() > 2:
                inputs = inputs.squeeze()

            inputs = inputs.to(device)
            features = model.feature_extractor(inputs)
            train_features.append(features.cpu().numpy())
            train_labels_list.append(labels.numpy())

    train_features = np.vstack(train_features)
    train_labels_list = np.concatenate(train_labels_list)
    print(f"训练特征形状: {train_features.shape}")

    test_features = []
    test_labels_list = []
    with torch.no_grad():
        for inputs, labels in test_dataloader:
            if inputs.dim() > 2:
                inputs = inputs.squeeze()

            inputs = inputs.to(device)
            features = model.feature_extractor(inputs)
            test_features.append(features.cpu().numpy())
            test_labels_list.append(labels.numpy())

    test_features = np.vstack(test_features)
    test_labels_list = np.concatenate(test_labels_list)
    print(f"测试特征形状: {test_features.shape}")

    # 合并所有特征
    all_features = np.vstack((train_features, test_features))
    all_labels_combined = np.concatenate((train_labels_list, test_labels_list))
    print(f"合并特征形状: {all_features.shape}")

    # 原始数据准备（用于t-SNE可视化）
    print("\n准备原始振动数据用于可视化...")

    # 收集原始训练数据
    original_train_data = []
    original_train_labels = []
    for inputs, labels in train_dataloader:
        if inputs.dim() > 2:
            inputs = inputs.squeeze()
        original_train_data.append(inputs.numpy())
        original_train_labels.append(labels.numpy())

    original_train_data = np.vstack(original_train_data)
    original_train_labels = np.concatenate(original_train_labels)

    # 收集原始测试数据
    original_test_data = []
    original_test_labels = []
    for inputs, labels in test_dataloader:
        if inputs.dim() > 2:
            inputs = inputs.squeeze()
        original_test_data.append(inputs.numpy())
        original_test_labels.append(labels.numpy())

    original_test_data = np.vstack(original_test_data)
    original_test_labels = np.concatenate(original_test_labels)

    # 合并所有原始数据
    all_original_data = np.vstack((original_train_data, original_test_data))
    all_original_labels = np.concatenate((original_train_labels, original_test_labels))

    # 展平原始数据 (samples, signal_length)
    original_train_data_flat = original_train_data.reshape(original_train_data.shape[0], -1)
    original_test_data_flat = original_test_data.reshape(original_test_data.shape[0], -1)
    all_original_data_flat = all_original_data.reshape(all_original_data.shape[0], -1)

    print(f"原始训练数据形状: {original_train_data_flat.shape}")
    print(f"原始测试数据形状: {original_test_data_flat.shape}")
    print(f"合并原始数据形状: {all_original_data_flat.shape}")

    # 生成可视化结果
    print("\n" + "=" * 80)
    print("生成可视化结果")
    print("=" * 80)

    # t-SNE可视化 - 训练集原始数据
    print("生成训练集原始振动信号t-SNE图...")
    tsne_visualization(original_train_data_flat, original_train_labels,
                       "训练集原始振动信号t-SNE", "train_original_vibration_tsne")

    print("生成测试集原始振动信号t-SNE图...")
    tsne_visualization(original_test_data_flat, original_test_labels,
                       "测试集原始振动信号t-SNE", "test_original_vibration_tsne")

    print("生成整体原始振动信号t-SNE图...")
    tsne_visualization(all_original_data_flat, all_original_labels,
                       "整体原始振动信号t-SNE", "all_original_vibration_tsne")

    # t-SNE可视化 - 学习到的特征
    print("生成学习到的训练特征t-SNE图...")
    tsne_visualization(train_features, train_labels_list,
                       "训练集特征t-SNE可视化", "learned_train_features_tsne")

    print("生成学习到的测试特征t-SNE图...")
    tsne_visualization(test_features, test_labels_list,
                       "测试集特征t-SNE可视化", "learned_test_features_tsne")

    print("生成所有特征t-SNE图...")
    tsne_visualization(all_features, all_labels_combined,
                       "全部特征t-SNE可视化", "learned_all_features_tsne")

    # 混淆矩阵
    print("生成混淆矩阵...")
    plot_confusion_matrix(all_labels, all_preds, NUM_CLASSES, "bearing_fault_confusion_matrix")


    print("\n" + "=" * 80)
    print("所有任务完成! 结果保存在以下目录:")
    print(f"- 模型保存目录: {MODEL_DIR}")
    print(f"- 可视化结果目录: {SAVE_DIR}")
    print(f"- CSV数据目录: {CSV_DIR}")
    print("=" * 80)


# 使用示例
if __name__ == "__main__":
    # ==================== 配置参数 ====================
    NUM_CLASSES = 6
    LEARNING_RATE = 0.0001
    WEIGHT_DECAY = 1e-5
    NUM_EPOCHS = 50

    print(f"Using device: {device}")
    print(f"Number of classes: {NUM_CLASSES}")
    print(f"Number of epochs: {NUM_EPOCHS}")

    # 加载数据
    csv_file = 'file'
    window_size = 2048
    step_size = 1024
    test_ratio = 0.2
    random_seed = 42
    batch_size = 8
    num_workers = 4

    train_loader, test_loader = makeDdataLoader(csv_file, window_size, step_size, test_ratio,
                                                random_seed, batch_size, num_workers)

    # 调用主函数
    main(train_loader, test_loader)