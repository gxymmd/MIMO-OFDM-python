import numpy as np

def addSTO(signal, delay_samples):
    """
    通过零填充添加延时
    
    参数:
        signal: 输入信号
        delay_samples: 延时样本数
        
    返回:
        delayed_signal: 延时后的信号
    """
    signal = np.asarray(signal)
    
    if delay_samples == 0:
        return signal.copy()
    
    if delay_samples > 0:
        # 正向延时：在开头添加零
        delayed_signal = np.concatenate([
            np.zeros(delay_samples, dtype=signal.dtype),
            signal
        ])
    else:
        # 负向延时：在结尾添加零（相当于提前）
        delayed_signal = np.concatenate([
            signal,
            np.zeros(-delay_samples, dtype=signal.dtype)
        ])
    
    return delayed_signal