import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, precision_score, confusion_matrix,f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import xgboost as xgb
import lightgbm as lgb

# 1. 读取Excel文件
df = pd.read_excel('data.xlsx')  # 假设你的Excel文件名为data.xlsx

# 2. 将数据分为特征和标签
X = df.values[:-1]  # 所有列除了最后一列作为特征
y = df.values[-1]   # 最后一列作为标签
y = y.reshape(-1, 1)
# 3. 将数据集分为训练集和测试集

X_train, X_test, y_train, y_test = train_test_split(X.T, y, test_size=0.3, random_state=42)

# 4. 特征缩放
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. 应用PCA进行降维
# pca = PCA(n_components=5)  # 假设我们降到2维
# X_train_pca = pca.fit_transform(X_train)
# X_test_pca = pca.transform(X_test)

# 5. 选择一个分类器模型进行训练
#clf = lgb.LGBMClassifier(n_estimators=100, random_state=42)#lightgbm
#clf = xgb.XGBClassifier(n_estimators=100, random_state=42)#XGboost
clf = RandomForestClassifier(n_estimators=100, random_state=42)#随机森林
clf.fit(X_train, y_train.ravel())

# 6. 在测试集上评估模型性能
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
recall = recall_score(y_test, y_pred, average='weighted')  # "weighted"用于处理多类别问题
precision = precision_score(y_test, y_pred, average='weighted')
f1 =f1_score(y_test, y_pred, average='weighted')
print(f'Accuracy: {accuracy:.2f}')
print(f'Recall: {recall:.2f}')
print(f'Precision: {precision:.2f}')
print(f'F1_score: {f1:.2f}')
# 7. 绘制混淆矩阵
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=clf.classes_, yticklabels=clf.classes_)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('Confusion Matrix')
plt.show()
