import numpy as np
import matplotlib.pyplot as plt

def qammod(data_bits, mode_type):
    if not (len(data_bits) > 0):
        raise ValueError("数据长度不能为0")
    if mode_type == "bpsk":
        mod_list = np.array([1+1j, -1-1j])
        mode_symb = np.zeros(len(data_bits), dtype=complex)
        for i in range(0, len(data_bits)):
            mode_symb[i] = mod_list[data_bits[i]]
    elif mode_type == "qpsk":
        if not (len(data_bits)%2 == 0):
            raise ValueError("数据长度必须是2的倍数")
        
        mod_list = np.array([1+1j, -1+1j, 1-1j, -1-1j])
        mode_symb = np.zeros(len(data_bits)//2, dtype=complex)
        
        for i in range(0, len(data_bits)//2):
            mode_symb[i] = mod_list[data_bits[2*i] + data_bits[2*i+1]*2]
        
        mode_symb = (1/np.sqrt(2))*mode_symb
    elif mode_type == "16qam":
        if not (len(data_bits)%4 == 0):
            raise ValueError("数据长度必须是4的倍数")
        mode_symb = np.zeros((len(data_bits)//4), dtype=(complex))
        chunks = np.array_split(data_bits, len(data_bits)//4)
        for idx, sample in enumerate(chunks):
            mode_symb[idx] = ( (1-2*sample[0]) * (2-(1-2*sample[2])) ) + 1j*( (1-2*sample[1]) * (2-(1-2*sample[3])) )
        mode_symb = mode_symb / np.sqrt(10)
    elif mode_type == "64qam":
        if not (len(data_bits)%6 == 0):
            raise ValueError("数据长度必须是6的倍数")
        mode_symb = np.zeros((len(data_bits)//6), dtype=(complex))
        chunks = np.array_split(data_bits, len(data_bits)//6)
        for idx, sample in enumerate(chunks):
            mode_symb[idx] = ( (1-2*sample[0]) * (4-(1-2*sample[2]) * (2-(1-2*sample[4]))) ) + 1j*( (1-2*sample[1]) * (4-(1-2*sample[3]) * (2-(1-2*sample[5]))) )
        mode_symb = mode_symb / np.sqrt(42)

    return mode_symb

if __name__ == "__main__":
    arr1 = np.random.randint(0, 2, size=2400)
    print(arr1)
    mode_symb = qammod(arr1, 'bpsk')
    print(mode_symb)
    plt.scatter(np.real(mode_symb), np.imag(mode_symb), alpha=0.6)
    plt.show()

    print(arr1)
    mode_symb = qammod(arr1, 'qpsk')
    print(mode_symb)
    plt.scatter(np.real(mode_symb), np.imag(mode_symb), alpha=0.6)
    plt.show()

    mode_symb = qammod(arr1, '16qam')
    print(mode_symb)
    plt.scatter(np.real(mode_symb), np.imag(mode_symb), alpha=0.6)
    plt.show()

    mode_symb = qammod(arr1, '64qam')
    print(mode_symb)
    plt.scatter(np.real(mode_symb), np.imag(mode_symb), alpha=0.6)
    plt.show()


