import pandas as pd
from WindPy import w
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import curve_fit
from scipy.optimize import brentq, newton

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_style("whitegrid")
sns.set_theme(font='Microsoft YaHei')

w.start()


def f(x):
    # PCA3的系数一阶导,令x=lambda*tau
    return np.exp(-x) *(x**2 + x + 1) - 1


# 定义 Svensson 模型函数
def svensson_model(t, beta0, beta1, beta2, beta3, lambda1, lambda2):
    """Svensson (Nelson-Siegel扩展) 模型"""
    # 计算第一项
    term1 = beta0
    # 计算第二项
    term2 = beta1 * (1 - np.exp(-t/lambda1)) / (t/lambda1)
    # 计算第三项
    term3 = beta2 * ((1 - np.exp(-t/lambda1)) / (t/lambda1) - np.exp(-t/lambda1))
    # 计算第四项 (Svensson扩展项)
    term4 = beta3 * ((1 - np.exp(-t/lambda2)) / (t/lambda2) - np.exp(-t/lambda2))
    
    return term1 + term2 + term3 + term4



def update_nss_params_fix_lambda():

    # 使用 brentq（需给定区间）
    root_brentq = brentq(f, 1.0, 3.0)  # 找非零的根，区间 [1, 3] 内
    # 使用 newton（需给定初始猜测）
    root_newton = newton(f, 2.0)  # 初始猜测 2.0

    fix_lambda_ = (root_brentq + root_newton) / 2 / 2.5
    fix_lambda2_ = 2.9

    def svensson_fixed_lambda1(ttm, beta0, beta1, beta2, beta3):
        """
        仅待估 beta0, beta1, beta2; lambda 固定
        """
        return svensson_model(ttm, beta0, beta1, beta2, beta3, fix_lambda_, fix_lambda2_)

    start_date = '2013-01-01'
    today = pd.Timestamp.today()
    end_date = today.strftime('%Y-%m-%d')

    bond_yield = w.edb("M1001099,M1001100,M1001101,M1001102,M1001103,M1001104,M1001105,M1001106,M1001107,M1001108,M1001109,M1004697,M1001110,M1001111,M1001112,M1001113",start_date,end_date,"Fill=Previous")

    data_array = np.array(bond_yield.Data).T

    bond_yield_df = pd.DataFrame(data_array, columns=bond_yield.Codes, index=pd.to_datetime(bond_yield.Times))

    # 创建债券代码到中文名称的映射字典
    bond_name_mapping = {
        'M1001099': '中债国债即期收益率(3个月)',
        'M1001100': '中债国债即期收益率(6个月)',
        'M1001101': '中债国债即期收益率(9个月)',
        'M1001102': '中债国债即期收益率(1年)',
        'M1001103': '中债国债即期收益率(2年)',
        'M1001104': '中债国债即期收益率(3年)',
        'M1001105': '中债国债即期收益率(4年)',
        'M1001106': '中债国债即期收益率(5年)',
        'M1001107': '中债国债即期收益率(6年)',
        'M1001108': '中债国债即期收益率(7年)',
        'M1001109': '中债国债即期收益率(8年)',
        'M1004697': '中债国债即期收益率(9年)',
        'M1001110': '中债国债即期收益率(10年)',
        'M1001111': '中债国债即期收益率(15年)',
        'M1001112': '中债国债即期收益率(20年)',
        'M1001113': '中债国债即期收益率(30年)'  # 根据实际情况调整
    }

    # 重命名列
    bond_yield_df.rename(columns=bond_name_mapping, inplace=True)

    # 参数边界约束
    bounds_nss = ([-10.0, -10.0, -10.0, -10.0],  # 下界，lambda必须>0
            [20.0, 10.0, 10.0, 10.0])     # 上界

    # 期限（年）
    maturities = np.array([0.25, 0.5, 0.75, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30]) 

    # 初始化一个空的DataFrame来存储拟合参数，索引与df相同，列是参数名
    ns_params_df_fix_lambda = pd.DataFrame(index=bond_yield_df.index, columns=['beta0', 'beta1', 'beta2', 'beta3', 'R_squared'])
    bonds_nss_fix_lambda = (bounds_nss[0], bounds_nss[1])

    # 循环遍历每一天
    for date in bond_yield_df.index:

        spot_rates_day = bond_yield_df.loc[date].values.astype(float)
        
        initial_beta0 = spot_rates_day[-4]  # 选（10年）收益率    # beta0: 长期利率，可以取长期利率的近似值
        initial_beta1 = spot_rates_day[0] - initial_beta0   # beta1: 短期因素，可以取 (短期利率 - 长期利率)
        
        initial_guess_nss = [initial_beta0, initial_beta1, 0, 0]

        try:

            popt, pcov = curve_fit(svensson_fixed_lambda1, maturities, spot_rates_day, p0=initial_guess_nss, bounds=bonds_nss_fix_lambda, maxfev=10000)

            # 计算R²
            fitted_curve_day = svensson_model(maturities, popt[0], popt[1], popt[2], popt[3], fix_lambda_, fix_lambda2_)

            residuals_day = spot_rates_day - fitted_curve_day
            r_squared_day = 1 - (np.sum(residuals_day**2) / np.sum((spot_rates_day - np.mean(spot_rates_day))**2))
            
            # 存储结果
            ns_params_df_fix_lambda.loc[date, ['beta0', 'beta1', 'beta2', 'beta3']] = popt

            ns_params_df_fix_lambda.loc[date, 'R_squared'] = r_squared_day

            # pcov 是参数的估计协方差矩阵，可用于计算参数的标准误差
            perr = np.sqrt(np.diag(pcov))

            ns_params_df_fix_lambda.loc[date, 'beta0_err'] = perr[0]
            ns_params_df_fix_lambda.loc[date, 'beta1_err'] = perr[1]
            ns_params_df_fix_lambda.loc[date, 'beta2_err'] = perr[2]
            ns_params_df_fix_lambda.loc[date, 'beta3_err'] = perr[3]
            
        except RuntimeError:
            # 如果某一天拟合失败（例如未找到最优解），则标记为NaN
            print(f"拟合在日期 {date} 失败")
            ns_params_df_fix_lambda.loc[date] = np.nan

    ns_params_df_fix_lambda.to_csv('D:/0信银理财/25三季度报告/input/nss_params_df_fix_lambda.csv')
    print("参数已保存为 ./input/nss_params_df_fix_lambda.csv")
    return ns_params_df_fix_lambda

if __name__ == '__main__':
    update_nss_params_fix_lambda()