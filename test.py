from utils import *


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
    plt.plot([min(y_true), max(y_true)], [min(y_true) + max_residual, max(y_true) + max_residual], color='red', linestyle='--', label=f'y=x+{max_residual[0]:.3f}')

    # 绘制y=x-b直线
    plt.plot([min(y_true), max(y_true)], [min(y_true) - max_residual, max(y_true) - max_residual], color='blue', linestyle='--', label=f'y=x-{max_residual[0]:.3f}')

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

# def valid(model_name,y_pred,y_test):
#     #将预测值和真实值进行绘制两条曲线
#     RMSE=rmsle(y_test,y_pred)
#     MAPE=mape(y_test,y_pred)
#     # 创建 x 值为 1 到 y_pred 长度的数组
#     x = np.arange(1, len(y_pred) + 1)

#     # 绘制预测值和真实值的折线图
#     plt.figure(figsize=(20, 6)) 
#     plt.plot(x, y_pred, color='red', label='Predicted')
#     plt.plot(x, y_test, color='blue', label='Actual')

#     # 设置标题
#     plt.title(model_name+' RMSE:'+f'{RMSE}'+',MAPE:'+f'{MAPE}', fontsize=14)

#     # 显示图形
#     plt.show()


model = torch.load(model_path)
model.to(device)

# 在测试集上进行预测
with torch.no_grad():
    model.eval()
    y_pred = model(X_test.to(device))

# 将预测结果逆标准化
y_pred_rescaled = scaler.inverse_transform(y_pred.cpu().numpy().reshape(-1, 1))
y_test_rescaled = scaler.inverse_transform(y_test.numpy().reshape(-1, 1))

# 计算均方根误差
rmse = np.sqrt(mean_squared_error(y_test_rescaled, y_pred_rescaled))
mape1 = np.mean(np.abs((y_pred_rescaled - y_test_rescaled) / y_test_rescaled)) * 100
print(f"Root Mean Squared Error: {rmse}")
print(f"Mean Absolute Percentage Error: {mape1}")

valid(model_name,y_pred_rescaled,y_test_rescaled)