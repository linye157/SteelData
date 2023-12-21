import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['SimHei']#用来正常显示中文标签
plt.rcParams['axes.unicode_minus']=False#用来正常显示负号
import seaborn as sns
import os
import time
import datetime
import warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['KMP_DUPLICATE_LIB_OK']='True'
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.utils.rnn import pack_sequence, pad_packed_sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error


# 创建时序数据
def create_sequences(data, seq_length):
    sequences = []
    for i in range(len(data) - seq_length):
        sequence = data[i:i + seq_length]
        sequences.append(sequence)
    return sequences

class LSTMInformer(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, seq_length):
        super(LSTMInformer, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.informer = nn.TransformerEncoderLayer(d_model=hidden_size, nhead=1)
        self.fc = nn.Linear(hidden_size + hidden_size, output_size) 

    def forward(self, x):
        # LSTM层输出
        lstm_out, _ = self.lstm(x)

        # 使用Informer进行特征提取
        informer_out = self.informer(lstm_out)

        # 将LSTM和Informer的输出连接
        combined_out = torch.cat((lstm_out, informer_out), dim=-1)  

        # 最终的全连接层
        output = self.fc(combined_out)
        return output

data = pd.read_excel('./data/IndustrialData.xlsx', skiprows=1, header=0)
pred_seq=-3 #预测的序列[-3,-2,-1]
features = data.iloc[:, :-3].values
if pred_seq==-1:
    targets = data.iloc[:, -1:].values
else:
    targets = data.iloc[:, pred_seq:pred_seq+1].values

# 数据标准化
scaler = MinMaxScaler(feature_range=(0, 1))
features_scaled = scaler.fit_transform(features)
targets_scaled = scaler.fit_transform(targets)


# 设置时间序列长度
seq_length = 8

# 创建时序特征和目标数据
X = create_sequences(features_scaled, seq_length)
y = create_sequences(targets_scaled, seq_length)

# 转换为PyTorch张量
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)


input_size = 30  # 输入特征的维度
hidden_size = 8 # LSTM和Informer的隐藏层维度
output_size = 1  # 输出的维度


# 创建模型实例
model = LSTMInformer(input_size, hidden_size, output_size, seq_length)

# 定义损失函数和优化器
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# 划分训练集和测试集
train_size = int(0.8 * len(X))
test_size = len(X) - train_size
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model_name='lstm'

model_path=f'./model/{model_name}{-pred_seq}+{hidden_size}+{seq_length}.pt'