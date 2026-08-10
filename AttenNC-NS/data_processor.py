import os
import csv
import numpy as np


def std_dev(data):
    """计算标准差"""
    return np.std(data)

def ensure_folder_exists(folder_path):
    """确保文件夹存在，如果不存在则创建"""
    os.makedirs(folder_path, exist_ok=True)


def write_counts_to_csv(source_send_count_list, file_path, file_name):
    """将源发送计数列表写入CSV文件"""
    ensure_folder_exists(file_path)
    csv_file_path = os.path.join(file_path, file_name)
    with open(csv_file_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows([[count] for count in source_send_count_list])


def calculate_decode_probability(source_send_count_list):
    """计算每个阈值下的解码成功率概率"""
    # 这里我们保留原函数实现，但请注意它返回一个列表
    decode_probability = []
    for i in range(1, 61):
        decode_success_count = sum(1 for j in source_send_count_list if j <= i)
        decode_probability.append(decode_success_count / len(source_send_count_list))
    return decode_probability


def write_results_to_csv(name, decode_probabilities, avg_overhead, std_dev_count, avg_s_f, data_folder):
    """将结果（包括解码概率、平均开销和标准差）写入CSV文件"""
    filename = os.path.join(data_folder, f'{name}.csv')
    ensure_folder_exists(data_folder)
    overhead_row_index = 1
    with open(filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['sent packet', 'Probability', 'avg_overhead', 'std_dev', 'avg_s_f'])
        # 遍历概率值列表，同时生成序号，并写入文件
        for index, prob in enumerate(decode_probabilities, start=1):
            # 判断当前行是否为指定的avg_overhead写入行
            if index == overhead_row_index:
                writer.writerow([index, prob, avg_overhead, std_dev_count, avg_s_f])
            else:
                # 对于其他行，avg_overhead列留空或写入特定值（例如None或''）
                writer.writerow([index, prob, ''])