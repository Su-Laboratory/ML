import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
#加载模型
clf = joblib.load('clf.pkl')
# 输入待预测数据
df = pd.read_excel('test.xlsx')
X = df.values
# 特征缩放
scaler = StandardScaler()
X= scaler.fit_transform(X.T)
#预测
ypre=clf.predict(X)
ypre=ypre.reshape(1,-1)
df = pd.DataFrame(ypre)
# 将预测结果保存至Excel文件
df.to_excel('ypre.xlsx', index=False)
print(ypre)