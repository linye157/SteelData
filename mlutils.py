import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['SimHei']#用来正常显示中文标签
plt.rcParams['axes.unicode_minus']=False#用来正常显示负号
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import os
from sklearn.model_selection import train_test_split
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['KMP_DUPLICATE_LIB_OK']='True'

data = pd.read_excel('./data/IndustrialData.xlsx', skiprows=1)

pred_seq=-2 #预测的序列[-3,-2,-1] 'YS', 'TS', 'EL'

#对数据进行标准化
scaler = MinMaxScaler(feature_range=(0, 1))
data.iloc[:, :-3] = scaler.fit_transform(data.iloc[:, :-3])

#将数据集分为训练集和测试集
train, test = train_test_split(data, test_size=0.2, shuffle=False)

train_x = train.iloc[:, :-3]
train_y = train.iloc[:, pred_seq]

test_x = test.iloc[:, :-3]
test_y = test.iloc[:, pred_seq]






