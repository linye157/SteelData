from sklearn.linear_model import Lasso
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import  train_test_split
from sklearn.metrics import mean_squared_error
import xgboost as xgb
import lightgbm as lgb
import joblib
from mlutils import *

lasso = make_pipeline(RobustScaler(), Lasso(alpha=0.0005, random_state=1))
KRR = KernelRidge(alpha=0.6, kernel='polynomial', degree=2, coef0=2.5)
RF= RandomForestClassifier(n_estimators=100, random_state=42)
GBoost = GradientBoostingRegressor(n_estimators=3000, learning_rate=0.05,
                                   max_depth=4, max_features='sqrt',
                                   min_samples_leaf=15, min_samples_split=10,
                                   loss='huber', random_state=5) # 设置hue loss使其对异常值具有鲁棒性
model_xgb = xgb.XGBRegressor(colsample_bytree=0.5, gamma=0.05,
                             learning_rate=0.05, max_depth=3,
                             min_child_weight=1.8, n_estimators=2200,
                             reg_alpha=0.5, reg_lambda=0.8,
                             subsample=0.5, random_state=7, nthread=-1)
model_lgb = lgb.LGBMRegressor(objective='regression', num_leaves=5,
                              learning_rate=0.05, n_estimators=720,
                              max_bin=55, min_child_samples=20,
                              min_child_weight=0.001, verbosity=-1)

models = {'Lasso': lasso,'Kernel Ridge': KRR, 'Random Forest': RF,
          'Gradient Boosting': GBoost, 'XGBoost': model_xgb, 'LightGBM': model_lgb}


def rmsle(y, y_pred):
    return np.sqrt(mean_squared_error(y, y_pred))

#计算预测的目标值列表和真实值列表的误差平均百分比
def mape(y_true, y_pred):
    return np.mean(np.abs((y_pred - y_true) / y_true)) * 100
    
def valid(model_name,y_pred,y_true):


    # 计算预测值和真实值之间的差异
    residuals = y_true - y_pred
    max_residual = max(np.abs(residuals))

    # 绘制y=x直线
    plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], color='black', linestyle='--', label='y=x')

    # 绘制y=x+b直线
    plt.plot([min(y_true), max(y_true)], [min(y_true) + max_residual, max(y_true) + max_residual], color='red', linestyle='--', label=f'y=x+{max_residual:.3f}')

    # 绘制y=x-b直线
    plt.plot([min(y_true), max(y_true)], [min(y_true) - max_residual, max(y_true) - max_residual], color='blue', linestyle='--', label=f'y=x-{max_residual:.3f}')

    # 绘制散点图
    plt.scatter(y_true, y_pred, marker='.', color='green', label=model_name+'-'+f'{-pred_seq}')

    # 添加标签和图例
    plt.xlabel('真实值')
    plt.ylabel('预测值')
    plt.legend()

    # plt.show()
    #保存图像
    plt.savefig('./img/'+model_name+'-'f'{-pred_seq}'+'.png')
    plt.close()





for model_name, model in models.items():
    #加载保存的模型
    model=joblib.load('./model/'+model_name+'-'f'{-pred_seq}'+'.pkl')
    #预测
    pred=model.predict(test_x)
    #计算误差
    RMSE=rmsle(test_y,pred)
    MAPE=mape(test_y,pred)
    print(model_name+' RMSE:'+f'{RMSE}'+',MAPE:'+f'{MAPE}')
    #绘制图像
    valid(model_name,pred,test_y)

print('模型测试完成！')



