# -*- coding: utf-8 -*-

# @Date  : 2022/12/26
# @Author: YoungZ
# @Email : xzge@wind.com.cn
# @Desc  :

import os
import sys
import os.path as osp
import shutil
import traceback

def add_path(path):
    if path not in sys.path:
        sys.path.insert(0, path)

this_dir = os.path.dirname(__file__)
add_path(this_dir)

from step1_data_split import split_and_move_data
from step2_labelme2coco import create_coco_data


def create_coco(root_dir, classname_to_id):
    new_labeled_data = osp.join(root_dir, 'newdata')  # 修改为实际合并后的目录名
    train_data = osp.join(root_dir, 'train')
    test_data  = osp.join(root_dir, 'test')

    print('step1 将新标注的数据集按比例划分至已有的训练集和测试集')
    split_and_move_data(new_labeled_data, train_data, test_data, train_data_ratio=0.9)

    print('生成coco数据集')
    create_coco_data(classname_to_id, root_dir)




if __name__ == '__main__':
    '''
    ####  脚本说明  ####
    将根目录下新标注的样本按比例划分至train、test文件夹中，然后，重新生成annotations
    ####  文件夹结构说明  ####
    annotations:  生成的coco汇总数据
    train:        划分的训练样本
    test:         划分的测试/验证样本
    new_data:     新标注的样本
    '''
    root_dir = r'/dataset_dir/'
    classname_to_id = {"A": 1, "B": 2, "C": 3}  # 请根据实际类别修改
    create_coco(root_dir, classname_to_id)