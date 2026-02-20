# -*- coding: utf-8 -*-

# @Time    : 2022/05/05
# @Author  : xyang.favor
# @Func    : 对段落、标题等区域进行文本行内缩，并保存到labelme的标注文件中

import os
import argparse
import cv2
import copy
import time
import glob
import json
import base64
import shutil
import numpy as np

from tqdm import tqdm

# 如果文件夹不存在，则创建
def check_exit_dir(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

curdir = os.path.abspath(os.path.dirname(__file__))

TEXT_DET_URL = os.environ.get("TEXT_DET_URL", "http://localhost:8000/TextDet")
need_inner_classes = ['Text', 'Title', 'Table title', 'Table notes', 'Table endnotes']  # 需要内缩的类别 # 表格版面分析类别
class_colors_info = {
    'Text': [255, 255, 0],  # bgr, rgb：[0, 255, 255]
    'Title': [211, 0, 148],  # bgr, rgb：[148, 0, 211]
    'Table': [0, 255, 0],  # bgr, rgb：[0, 255, 0]
    'Table title': [0, 0, 255],  # bgr, rgb：[255, 0, 0]
    'Table notes': [0, 0, 139],  # bgr, rgb：[139, 0, 0]
    'Table endnotes': [0, 255, 127],  # bgr, rgb：[127, 255, 0]
}

# 用于格式化保存json文件的
class MyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return super(MyEncoder, self).default(obj)
        
# 计算函数运算时间的修饰器
def time_info(print_info='the func'):
    def decorator(func):
        def wrapper(*args, **kwargs):
            start_time = time.time()
            result = func(*args, **kwargs)
            print(f"{print_info} use time: {np.round(time.time() - start_time, 4)}s")
            return result
        return wrapper
    return decorator

def get_images(pic_dir):
    """获得文件夹下所有图片路径，并存放在列表中.
    """
    pic_names = []
    # for ext in ['jpg', 'png', 'bmp', 'jpeg', '.jfif']:
    #     pic_paths.extend(glob.glob(os.path.join(pic_dir, '*.{}'.format(ext))))

    for file in os.listdir(pic_dir):
        if file.split('.')[-1] in ['jpg', 'png', 'bmp', 'jpeg', '.jfif']:
            pic_names.append(file)
    return pic_names

# 将numpy格式的文本行检测框转换为list形式的检测框、list形式的文本框中心点、list形式的文本框中心点y坐标
def convert_npbox_list(boxes_np):
    boxes_list = []
    boxes_points_list = []
    boxes_height_list = []
    for box in boxes_np:
        if isinstance(box, list):
            boxes_list.append(box)
        else:
            boxes_list.append(box.tolist())
        x1, y1, x2, y2, x3, y3, x4, y4 = box[0][0], box[0][1], box[1][0], box[1][1],\
                                         box[2][0], box[2][1], box[3][0], box[3][1]
        boxes_points_list.append([int((x1+x2+x3+x4)/4), int((y1+y2+y3+y4)/4)])
        boxes_height_list.append(int((y3+y4-y1-y2)/2))
    return boxes_list, boxes_points_list, boxes_height_list

# 读取json文件
def load_labelme_json(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        tag_labels_info = f.read()
    f.close()
    return json.loads(tag_labels_info)

# 根据屏幕分辨率显示图片
def imshow_resize(image):
    img = image.copy()
    h, w = image.shape[:2]
    ratio = w / h
    if 1980 / ratio > 1000:
        new_h = 1000
        new_w = int(1000*ratio)
    else:
        new_h = int(1980/ratio)
        new_w = 1980
    img = cv2.resize(img, (new_w, new_h))
    return img

# 将文本框外扩一定比例
def larger_boxes(boxes, h, w):
    # left, top, right, bottom = rect_box[0], rect_box[1], rect_box[2], rect_box[3]
    left, top, right, bottom = 0, 0, w, h
    boxes_large = []
    for box in boxes:
        x1, y1, x2, y2, x3, y3, x4, y4 = box[0][0], box[0][1], box[1][0], box[1][1], \
                                         box[2][0], box[2][1], box[3][0], box[3][1]
        box_left_new = min(x1, x4)
        box_top_new = min(y1, y2)
        box_right_new = max(x2, x3)
        box_bottom_new = max(y3, y4)
        # box_new = (box_left_new, box_top_new, box_right_new, box_bottom_new)
        h_offset = int(round((box_bottom_new - box_top_new) * 0.13))
        w_offset = int(round((box_bottom_new - box_top_new) * 0.2))
        # w_offset, h_offset = 0, 0
        box_left_final = box_left_new - w_offset if (box_left_new - w_offset) > left else left + 1
        box_top_final = box_top_new - h_offset if (box_top_new - h_offset) > top else top + 1
        box_right_final = box_right_new + w_offset if (box_right_new + w_offset) < right else right - 1
        box_bottom_final = box_bottom_new + h_offset if (box_bottom_new + h_offset) < bottom else bottom - 1
        # box_final = (box_left_final, box_top_final, box_right_final, box_bottom_final)
        box_final = [[box_left_final, box_top_final], [box_right_final, box_top_final],
                     [box_right_final, box_bottom_final], [box_left_final, box_bottom_final]]
        boxes_large.append(box_final)
    return boxes_large
# 将四点式的文本行检测框转换成两点式
def convert_four_points_two(boxes_list):
    boxes_two = []
    y1_list = []
    for box in boxes_list:
        x1, y1, x3, y3 = int(box[0][0]), int(box[0][1]), int(box[2][0]), int(box[2][1])
        box_ft = (x1, y1, x3, y3)
        y1_list.append(y1)
        boxes_two.append(box_ft)

    y1_list_np = np.array(y1_list)
    sort_y_index = y1_list_np.argsort()
    tmp_boxes_np = np.array(boxes_two)
    tmp_boxes = tmp_boxes_np[sort_y_index].tolist()

    return tmp_boxes

# 将文本行内缩的类
class InnerShrinkBoxArea:
    def __init__(self):
        pass

    def compute_IOU(self, rec1, rec2):
        """
        计算两个矩形框的交并比。
        :param rec1: (x0,y0,x1,y1)      (x0,y0)代表矩形左上的顶点，（x1,y1）代表矩形右下的顶点。下同。
        :param rec2: (x0,y0,x1,y1)
        :return: 交并比IOU.
        """
        left_column_max = max(rec1[0], rec2[0])
        right_column_min = min(rec1[2], rec2[2])
        up_row_max = max(rec1[1], rec2[1])
        down_row_min = min(rec1[3], rec2[3])
        # 两矩形无相交区域的情况
        if left_column_max >= right_column_min or down_row_min <= up_row_max:
            return 0
        # 两矩形有相交区域的情况
        else:
            S1 = (rec1[2] - rec1[0]) * (rec1[3] - rec1[1])
            S2 = (rec2[2] - rec2[0]) * (rec2[3] - rec2[1])
            S_cross = (down_row_min - up_row_max) * (right_column_min - left_column_max)
            return S_cross / (S1 + S2 - S_cross)

    #
    def _find_inner_boxes(self, image, out_points_list, text_boxes, boxes_points):
        """
        将不同文本行划分到区域内
        :param image:  原图
        :param out_points_list: 当前区域的坐标，若为矩形则两点，若为多边形则多个点
        :param text_boxes:  文本行检测框
        :param boxes_points:  文本行检测框的中心点
        :return:
        """
        inner_boxes = []
        inner_points = []
        inner_y_list = []
        if len(out_points_list) == 2:
            tag_box_x1 = int(out_points_list[0][0])
            tag_box_y1 = int(out_points_list[0][1])
            tag_box_x3 = int(out_points_list[1][0])
            tag_box_y3 = int(out_points_list[1][1])

            for idx, t_point in enumerate(boxes_points):
                tp_x, tp_y = t_point[0], t_point[1]
                if (tp_x > tag_box_x1 and tp_y >= tag_box_y1 and tp_x <= tag_box_x3 and tp_y <= tag_box_y3):
                    inner_points.append(t_point)
                    inner_boxes.append(text_boxes[idx])
                    inner_y_list.append([text_boxes[idx][0][0],
                                         text_boxes[idx][0][1],
                                         int((text_boxes[idx][0][1]+text_boxes[idx][2][1])/2),
                                         text_boxes[idx][2][1]])
        else:
            mask_ori = np.zeros(image.shape[:2], dtype=np.uint8)
            mask_area = mask_ori.copy()
            out_area_polygon = np.array(out_points_list, np.int32)
            cv2.fillConvexPoly(mask_area, out_area_polygon, (255, 255, 255))
            # show_pic = imshow_resize(mask)
            # cv2.imshow('mask', show_pic)
            # cv2.waitKey(0)

            for idx, t_box in enumerate(text_boxes):
                cur_box_polygon = np.array(t_box, np.int32)
                cur_box_mask = mask_ori.copy()
                cv2.fillConvexPoly(cur_box_mask, cur_box_polygon, (255, 255, 255))
                mult_mask = cur_box_mask * mask_area

                if mult_mask.any() > 0:
                    # show_pic = imshow_resize(mult_mask)
                    # cv2.imshow('mask', show_pic)
                    # cv2.waitKey(0)
                    inner_points.append(boxes_points[idx])
                    inner_boxes.append(t_box)
                    inner_y_list.append([t_box[0][0],
                                         t_box[0][1],
                                         int((t_box[0][1] + t_box[2][1]) / 2),
                                         t_box[2][1]])

        return inner_boxes, inner_points, inner_y_list
    def cluster_y(self, y_list, y_th=10):
        """
        根据y坐标聚类横向框线
        :param y_list: 检测框的y坐标
        :param y_th: y坐标之间的最大差值
        :return:
        """
        if y_th == 40 * 0.5:
            y_th = 10
        cluster_hlines = []
        tmp_hline = []
        cluster_hindex = []
        tmp_index = []
        begin = y_list[0]
        for idx, y in enumerate(y_list):
            if y - begin < y_th:
                tmp_hline.append(y)
                tmp_index.append(idx)
            else:
                cluster_hlines.append(tmp_hline)
                cluster_hindex.append(tmp_index)
                tmp_hline = [y]
                tmp_index = [idx]
            begin = y
        cluster_hlines.append(tmp_hline)
        cluster_hindex.append(tmp_index)
        return cluster_hlines, cluster_hindex

    def judge_inner(self, y1, y2, th=10):
        """
        判断是否两个矩形框是否在同一行，若y1在[y2-th,y2+th]范围内，则代码两个矩形框在同一行
        :param y1: 矩形框1的y坐标
        :param y2: 矩形框2的y坐标
        :param th: 相差阈值
        :return:
        """
        if y1 <= y2 + th and y1 >= y2 - th:
            return True
        else:
            return False

    def cluster_y_list(self, inner_y_list, y_th=10):
        """
        根据y坐标聚类横向框线
        :param y_list: 检测框的y坐标[x1, y1, (y1+y3)/2, y3]， x1用来区分相同y坐标文本
        :param y_th: y坐标之间的最大差值
        :return:
        """
        if y_th == 40 * 0.5:
            y_th = 10
        cluster_y_dict = {}
        y_list = copy.deepcopy(inner_y_list)
        while len(y_list) > 1:
            x1, y1, y_m, y3 = y_list[0]
            cluster_y_dict[str(y_list[0])] = [y_list[0]]
            rm_index = [y_list[0]]
            for idx in range(len(y_list) - 1):
                x1_later, y1_later, y_m_later, y3_later = y_list[idx + 1]
                if self.judge_inner(y1, y1_later, y_th) or self.judge_inner(y_m, y_m_later, y_th) or \
                        self.judge_inner(y3, y3_later, y_th):
                    if str(y_list[0]) not in cluster_y_dict:
                        cluster_y_dict[str(y_list[0])] = [y_list[0]]
                        rm_index.append(y_list[0])
                        cluster_y_dict[str(y_list[0])].append(y_list[idx + 1])
                    else:
                        cluster_y_dict[str(y_list[0])].append(y_list[idx + 1])
                    rm_index.append(y_list[idx + 1])
            for i in rm_index:
                y_list.remove(i)
            if len(y_list) == 1:
                cluster_y_dict[str(y_list[0])] = [y_list[0]]

        return cluster_y_dict

    # 根据y坐标以及文本框中心点，将同一行文本聚类
    def merge_hortext_by_points(self, need_merge_points, merge_y_pixel=10):
        tmp_boxes_points = copy.deepcopy(need_merge_points)
        text_y_list = [p[1] for p in need_merge_points]
        text_y_np = np.array(text_y_list)
        sort_y_index = text_y_np.argsort()
        tmp_points_np = np.array(tmp_boxes_points)
        tmp_points_np = tmp_points_np[sort_y_index]
        # 聚类同一行文本
        text_y_list.sort()
        cluster_hortext_y, cluster_hortext_index = self.cluster_y(text_y_list, merge_y_pixel)
        print(f"cluster_hortext_index: {cluster_hortext_index}")
        cluster_texts_points = []
        for index in cluster_hortext_index:
            cur_text_point = tmp_points_np[index].tolist()
            cluster_texts_points.append(cur_text_point)
        return cluster_texts_points

    def texts_have_same_height(self, height_list, th=15):
        min_h = min(height_list)
        max_h = max(height_list)
        if max_h - min_h > th:
            return False
        else:
            return True
    def merge_hortext_by_boxes(self, inner_points, inner_boxes, inner_y_list, merge_y_pixel=10):
        """
        根据文本行检测框合并同一行文本
        :param inner_points:
        :param inner_boxes:
        :param inner_y_list:
        :param merge_y_pixel:
        :return:
        """
        cluster_y_dict = self.cluster_y_list(inner_y_list)

        cluster_texts_info = {}
        for idx, key_y in enumerate(cluster_y_dict):
            cluster_texts_info[idx] = {}
            cur_text_points = []
            cur_text_boxes = []
            text_h_list = []
            for tmp_ylist in cluster_y_dict[key_y]:
                cur_idx = inner_y_list.index(tmp_ylist)
                cur_text_points.append(inner_points[cur_idx])
                cur_text_boxes.append(inner_boxes[cur_idx])
                text_h_list.append(tmp_ylist[3] - tmp_ylist[1])
            same_h = self.texts_have_same_height(text_h_list, 15)
            cluster_texts_info[idx]['same_height'] = same_h
            cluster_texts_info[idx]['points'] = cur_text_points
            cluster_texts_info[idx]['boxes'] = cur_text_boxes
        return cluster_texts_info

    # 确定每行的box区域，若同一行有多个文本，则合并区域box
    def _inner_line_area(self, inner_boxes, inner_points, cluster_text_points):
        line_info = []
        for key_i in cluster_text_points:
            points = cluster_text_points[key_i]['points']
            if len(points) > 1:
                first_p_idx = inner_points.index(points[0])
                first_box = inner_boxes[first_p_idx]
                min_x1, min_y1, max_x2, min_y2, max_x3, max_y3, min_x4, max_y4 = first_box[0][0], first_box[0][1], \
                                                                                 first_box[1][0], first_box[1][1], \
                                                                                 first_box[2][0], first_box[2][1], \
                                                                                 first_box[3][0], first_box[3][1]
                for line_p in points:
                    cur_p_idx = inner_points.index(line_p)
                    cur_box = inner_boxes[cur_p_idx]
                    cur_x1, cur_y1, cur_x2, cur_y2, cur_x3, cur_y3, cur_x4, cur_y4 = cur_box[0][0], cur_box[0][1], \
                                                                                     cur_box[1][0], cur_box[1][1], \
                                                                                     cur_box[2][0], cur_box[2][1], \
                                                                                     cur_box[3][0], cur_box[3][1]
                    min_x1 = min(min_x1, cur_x1)
                    min_y1 = min(min_y1, cur_y1)
                    max_x2 = max(max_x2, cur_x2)
                    min_y2 = min(min_y2, cur_y2)
                    max_x3 = max(max_x3, cur_x3)
                    max_y3 = max(max_y3, cur_y3)
                    min_x4 = min(min_x4, cur_x4)
                    max_y4 = max(max_y4, cur_y4)
                line_info.append([[min_x1, min_y1], [max_x2, min_y2], [max_x3, max_y3], [min_x4, max_y4]])
            elif len(points) == 1:
                cur_p_idx = inner_points.index(points[0])
                cur_box = inner_boxes[cur_p_idx]
                line_info.append(cur_box)
        return line_info


    def compute_avg_value(self, x_list, pixel_th=5):
        x_list.sort()
        mean_x_dict = {}
        cluster_x1, _ = self.cluster_y(x_list, pixel_th)
        for x1_l in cluster_x1:
            mean_x_dict[int(np.mean(x1_l))] = x1_l
        return mean_x_dict
    def generate_segment_area(self, line_area_info, cluster_texts_info):
        """
        根据每行文本确定分割区域的多边形坐标
        :param line_area_info:  [(x1, y1, x3, y3), (x1, y1, x3, y3),...]，代表每行文本的左上右下坐标，其中每行文本可能包含多个文本框
        :param cluster_texts_info:  每行文本中包含的文本框，文本框可能有多个
        :return:
        """
        area_points_list = []
        if len(line_area_info) > 1:
            x1_list = [line[0] for line in line_area_info]
            x3_list = [line[2] for line in line_area_info]
            mean_x1_dict = self.compute_avg_value(x1_list)
            mean_x3_dict = self.compute_avg_value(x3_list)

            # 需二次判断同行文本尺寸是否不一致，若不一致需先合并同行文本，再进行内缩

            for idx, line_a in enumerate(line_area_info[:-1]):
                cur_x1, cur_y1, cur_x3, cur_y3 = line_a
                later_x1, later_y1, later_x3, later_y3 = line_area_info[idx + 1]
                if idx == 0:
                    for mean_x1 in mean_x1_dict:
                        if cur_x1 in mean_x1_dict[mean_x1]:
                            final_mean_x1 = mean_x1
                    area_points_list.append([final_mean_x1, cur_y1])
                    area_points_list.append([cur_x3, cur_y1])

                if cur_x3 >= later_x3 - 5 and cur_x3 <= later_x3 + 5:
                    for mean_x3 in mean_x3_dict:
                        if cur_x3 in mean_x3_dict[mean_x3]:
                            final_mean_x3 = mean_x3
                    if int((cur_y3 + later_y1) / 2) >= cur_y3:
                        area_points_list.append([int(final_mean_x3), int((cur_y3 + later_y1) / 2)])
                    else:
                        area_points_list.append([int(final_mean_x3), cur_y3])
                else:
                    if int((cur_y3 + later_y1) / 2) >= cur_y3:
                        area_points_list.append([cur_x3, int((cur_y3 + later_y1) / 2)])
                        area_points_list.append([later_x3, int((cur_y3 + later_y1) / 2)])
                    else:
                        area_points_list.append([cur_x3, cur_y3])
                        area_points_list.append([later_x3, cur_y3])
                    # area_points_list.append([cur_x3, min(int((cur_y3 + later_y1) / 2), int((cur_y1 + later_y3) / 2))])
                    # area_points_list.append([later_x3, min(int((cur_y3 + later_y1) / 2), int((cur_y1 + later_y3) / 2))])

            for mean_x3 in mean_x3_dict:
                if later_x3 in mean_x3_dict[mean_x3]:
                    final_mean_x3 = mean_x3
            area_points_list.append([final_mean_x3, later_y3])

            line_area_info.reverse()
            for idx, line_a in enumerate(line_area_info[:-1]):
                cur_x1, cur_y1, cur_x3, cur_y3 = line_a
                later_x1, later_y1, later_x3, later_y3 = line_area_info[idx + 1]
                if idx == 0:
                    for mean_x1 in mean_x1_dict:
                        if cur_x1 in mean_x1_dict[mean_x1]:
                            final_mean_x1 = mean_x1
                    area_points_list.append([final_mean_x1, cur_y3])

                if cur_x1 >= later_x1 - 5 and cur_x1 <= later_x1 + 5:
                    for mean_x1 in mean_x1_dict:
                        if cur_x1 in mean_x1_dict[mean_x1]:
                            final_mean_x1 = mean_x1
                    area_points_list.append([int(final_mean_x1), max(int((cur_y1 + later_y3) / 2), int((cur_y3 + later_y1) / 2))])

                else:
                    area_points_list.append([cur_x1, max(int((cur_y1 + later_y3) / 2), int((cur_y3 + later_y1) / 2))])
                    area_points_list.append([later_x1, max(int((cur_y1 + later_y3) / 2), int((cur_y3 + later_y1) / 2))])

            for mean_x1 in mean_x1_dict:
                if later_x1 in mean_x1_dict[mean_x1]:
                    final_mean_x1 = mean_x1
            area_points_list.append([final_mean_x1, later_y1])
            
        elif len(line_area_info) == 1:
            if cluster_texts_info[0]['same_height']:
                cur_x1, cur_y1, cur_x3, cur_y3 = line_area_info[0]
                area_points_list.append([cur_x1, cur_y1])
                area_points_list.append([cur_x3, cur_y1])
                area_points_list.append([cur_x3, cur_y3])
                area_points_list.append([cur_x1, cur_y3])
                area_points_list.append([cur_x1, cur_y1])
            else:
                in_boxes = cluster_texts_info[0]['boxes']
                x1_list = [b[0][0] for b in in_boxes]
                x1_list = np.array(x1_list)
                sort_x_index = x1_list.argsort()
                tmp_boxes_np = np.array(in_boxes)
                tmp_boxes = tmp_boxes_np[sort_x_index].tolist()
                area_points_list.append([tmp_boxes[0][0][0], tmp_boxes[0][0][1]])
                for idx, cur_box in enumerate(tmp_boxes[:-1]):
                    cur_y1, cur_x3 = tmp_boxes[idx][1][1], tmp_boxes[idx][1][0]
                    later_x1, later_y1 = tmp_boxes[idx+1][0][0], tmp_boxes[idx+1][0][1]
                    if cur_x3 <= later_x1:
                        point_x = int((cur_x3 + later_x1)/2)
                    else:
                        if cur_y1 > later_y1:
                            point_x = later_x1
                        else:
                            point_x = cur_x3
                    if cur_y1 >= later_y1 - 10 and cur_y1 <= later_y1 + 10:
                        point_y = max(cur_y1, later_y1)
                        area_points_list.append([point_x, point_y])
                    else:
                        area_points_list.append([point_x, cur_y1])
                        area_points_list.append([point_x, later_y1])
                final_y1, final_x3, final_y3 = tmp_boxes[-1][1][1], tmp_boxes[-1][1][0], tmp_boxes[-1][2][1]
                area_points_list.append([final_x3, final_y1])
                area_points_list.append([final_x3, final_y3])

                tmp_boxes.reverse()
                for idx, cur_box in enumerate(tmp_boxes[:-1]):
                    cur_x4, cur_y4 = tmp_boxes[idx][3][0], tmp_boxes[idx][3][1]
                    later_x3, later_y3 = tmp_boxes[idx+1][2][0], tmp_boxes[idx+1][2][1]
                    if cur_x4 >= later_x3:
                        point_x = int((cur_x4 + later_x3)/2)
                    else:
                        if cur_y4 > later_y3:
                            point_x = later_x3
                        else:
                            point_x = cur_x4
                    if cur_y4 >= later_y3 - 10 and cur_y4 <= later_y3 + 10:
                        point_y = max(cur_y4, later_y3)
                        area_points_list.append([point_x, point_y])
                    else:
                        area_points_list.append([point_x, cur_y4])
                        area_points_list.append([point_x, later_y3])
                first_x1, first_y1, first_y3 = tmp_boxes[-1][0][0], tmp_boxes[-1][0][1], tmp_boxes[-1][2][1]
                area_points_list.append([first_x1, first_y3])
                area_points_list.append([first_x1, first_y1])

        return area_points_list
def get_segment_area(image, cur_area_points, boxes_list, boxes_points_list, is_debug=False):

    # 根据标注box将db文本检测框进行划分，得到标注box内的检测框以及检测框中心点
    inner_boxes, inner_points, inner_y_list = inner_area._find_inner_boxes(image, cur_area_points, boxes_list, boxes_points_list)

    # inner_boxes_ft = larger_boxes(inner_boxes, cur_rect_box)
    if len(inner_boxes) > 1:
        # 根据文本框中心点将文本框进行同行合并

        cluster_texts_info = inner_area.merge_hortext_by_boxes(inner_points, inner_boxes, inner_y_list, 10)
        if is_debug:
            img = image.copy()
            for key_i in cluster_texts_info:
                img = draw_points(img, cluster_texts_info[key_i]['points'], key_i, False)
            debug_img = imshow_resize(img)
            cv2.imshow('cluster_texts_points', debug_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        # 得到每行文本的最大范围（最大外接矩形，即包含改行所有的文本框）
        line_area_info = inner_area._inner_line_area(inner_boxes, inner_points, cluster_texts_info)
        # 将文本框进行外扩
        line_area_info_ft = convert_four_points_two(line_area_info)

        if is_debug:
            img = image.copy()
            img = draw_bounding_box(img, line_area_info_ft, 0, False)
            debug_img = imshow_resize(img)
            cv2.imshow('line_area_info_ft', debug_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        # 根据已有每行文本的box，得到分割的点坐标
        area_points_list = inner_area.generate_segment_area(line_area_info_ft, cluster_texts_info)
        if is_debug:
            img = image.copy()
            img = draw_polygon(img, area_points_list, 0, False)
            debug_img = imshow_resize(img)
            cv2.imshow('line_area_info_ft', debug_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    elif len(inner_boxes) == 1:

        boxes_ft = convert_four_points_two(inner_boxes)
        # print(f"boxes_ft: {boxes_ft}")
        area_points_list = []
        cur_x1, cur_y1, cur_x3, cur_y3 = int(boxes_ft[0][0]), int(boxes_ft[0][1]), \
                                         int(boxes_ft[0][2]), int(boxes_ft[0][3])
        area_points_list.append([cur_x1, cur_y1])
        area_points_list.append([cur_x3, cur_y1])
        area_points_list.append([cur_x3, cur_y3])
        area_points_list.append([cur_x1, cur_y3])
        area_points_list.append([cur_x1, cur_y1])
    else:
        area_points_list = []
        # cur_larger_box = larger_boxes()
        cur_rect_box = [int(cur_area_points[0][0]), int(cur_area_points[0][1]),
                        int(cur_area_points[1][0]), int(cur_area_points[1][1])]
        cur_x1, cur_y1, cur_x3, cur_y3 = int(cur_rect_box[0]), int(cur_rect_box[1]), \
                                         int(cur_rect_box[2]), int(cur_rect_box[3])
        area_points_list.append([cur_x1, cur_y1])
        area_points_list.append([cur_x3, cur_y1])
        area_points_list.append([cur_x3, cur_y3])
        area_points_list.append([cur_x1, cur_y3])
        area_points_list.append([cur_x1, cur_y1])

    return area_points_list

# 内缩文本框类
inner_area = InnerShrinkBoxArea()

draw_colors = {
    0: (0, 0, 255),
    1: (0, 255, 0),
    2: (255, 0, 0)
}
def draw_points(image, points, color_type=0, is_show=False):
    img = image.copy()
    if color_type in draw_colors:
        colors = draw_colors[color_type]
    else:
        colors = tuple(np.random.randint(0, 255, size=(3), dtype=np.int).tolist())

    for p in points:
        x, y = p
        cv2.circle(img, (x, y), 5, colors, 4)

    if is_show:
        cv2.imshow('img_boxes', img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return img

def draw_polygon(image, area_points_list, color_type=0, is_show=False):
    img = image.copy()
    if color_type in draw_colors:
        colors = draw_colors[color_type]
    else:
        colors = tuple(np.random.randint(0, 255, size=(3), dtype=np.int).tolist())

    for idx, p in enumerate(area_points_list[:-1]):
        x, y = p
        x_later, y_later = area_points_list[idx+1]
        cv2.line(img, (x, y), (x_later, y_later), colors, 2)

    if is_show:
        cv2.imshow('img_boxes', img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return img


def draw_bounding_box(image, boxes, color_type=0, is_show=False):
    img = image.copy()
    if color_type in draw_colors:
        colors = draw_colors[color_type]
    else:
        colors = tuple(np.random.randint(0, 255, size=(3), dtype=np.int).tolist())

    for box in boxes:
        if isinstance(box[0], list):
            x1, y1, x2, y2, x3, y3, x4, y4 = box[0][0], box[0][1], box[1][0], box[1][1], \
                                             box[2][0], box[2][1], box[3][0], box[3][1]
            cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), colors, 2)
            cv2.line(img, (int(x2), int(y2)), (int(x3), int(y3)), colors, 2)
            cv2.line(img, (int(x3), int(y3)), (int(x4), int(y4)), colors, 2)
            cv2.line(img, (int(x4), int(y4)), (int(x1), int(y1)), colors, 2)
        else:
            x1, y1, x3, y3 = box
            cv2.rectangle(img, (x1, y1), (x3, y3), colors, 2)

    if is_show:
        cv2.imshow('img_boxes', img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return img

@time_info('imshow classes')
def imshow_various_class(img_path, is_debug=False):
    # 读取图片和对应预标注文件
    image = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), -1)
    img = image.copy()
    h, w = image.shape[:2]
    plt_img = image.copy()

    # 调用文本检测服务
    res = text_det_service(TEXT_DET_URL, img)
    boxes_ft = res['Data']

    boxes_list, boxes_points_list, boxes_height_list = convert_npbox_list(boxes_ft)

    boxes_list = larger_boxes(boxes_list, h, w)

    # 检测框预览图
    det_box_img = draw_bounding_box(image, boxes_ft)

    # 读取预标注文件并生成不同类的分割区域
    json_path = os.path.splitext(img_path)[0] + '.json'
    tag_labels = load_labelme_json(json_path)
    need_modify_labels = tag_labels['shapes']
    for idx, each_rect in enumerate(need_modify_labels):
        if each_rect['label'] == 'table':
            cur_rect_label = 'Table'
        elif each_rect['label'] == 'Table Caption':
            cur_rect_label = 'Table caption'
        else:
            cur_rect_label = each_rect['label']

        draw_color = class_colors_info[cur_rect_label]
        if cur_rect_label in need_inner_classes:
            ori_area_points_list = each_rect['points']

            area_points_list = get_segment_area(image, ori_area_points_list, boxes_list, boxes_points_list, is_debug=is_debug)

            for p_i, p in enumerate(area_points_list[:-1]):
                cv2.line(plt_img, (int(p[0]), int(p[1])),
                         (int(area_points_list[p_i + 1][0]), int(area_points_list[p_i + 1][1])), draw_color, 2)
        else:
            cur_rect_box = [int(each_rect['points'][0][0]), int(each_rect['points'][0][1]),
                            int(each_rect['points'][1][0]), int(each_rect['points'][1][1])]
            cv2.rectangle(plt_img, (cur_rect_box[0], cur_rect_box[1]), (cur_rect_box[2], cur_rect_box[3]), draw_color, 2)
    show_pic = imshow_resize(plt_img)
    det_box_img = imshow_resize(det_box_img)
    comb_img = np.concatenate([det_box_img, show_pic], axis=1)
    # cv2.imshow('img', comb_img)
    # cv2.waitKey(0)
    return comb_img
import requests
# 调用文本检测服务
@time_info("Text Detection by service")
def text_det_service(url, image):
    if isinstance(image, np.ndarray):
        img = image.copy()
    elif isinstance(image, str):
        img = cv2.imdecode(np.fromfile(image, dtype=np.uint8), 1)

    b64_img = cv2.imencode('.png', img)[1].tobytes()

    img_base64 = base64.b64encode(b64_img)
    img_base64_str = img_base64.decode("utf-8")
    request = {
        "Img": img_base64_str,
        "BizModel": "Bidding",
        "Param": {"Slice": {"DoSlice": True}, "BBoxRefine": {"Refine": True}}
    }

    result_raw = requests.post(url, json=request)
    result = result_raw.json()
    return result

def save_boxes_info(img_path, texts_save_dir):


    # 读取图片和对应预标注文件
    image = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), 1)
    img = image.copy()

    img_name = os.path.basename(img_path)
    texts_save_path = os.path.join(texts_save_dir, os.path.splitext(img_name)[0] + '.json')

    if texts_save_dir != "":
        check_exit_dir(texts_save_dir)
        if not os.path.exists(texts_save_path):
            # 调用文本检测服务
            res = text_det_service(TEXT_DET_URL, img)
            text_boxes = res['Data']
            # json.dump(res, open(texts_save_path, 'w'), indent=4, cls=MyEncoder)  # indent=4 更加美观显示
            with open(texts_save_path, 'w') as f:
                json.dump(res, f, indent=4)
        else:
            with open(texts_save_path, 'r', encoding='utf-8') as f:
                res = json.load(f)
            text_boxes = res['Data']
            print('使用本地文本定位结果，文本数量为{}'.format(len(text_boxes)))
    else:
        # 调用文本检测服务
        res = text_det_service(TEXT_DET_URL, img)
        text_boxes = res['Data']

    # # 调用文本检测服务
    # res = text_det_service(TEXT_DET_URL, img)
    # text_boxes = res['Data']

    boxes_list, boxes_points_list, boxes_height_list = convert_npbox_list(text_boxes)

    # 读取预标注文件并生成不同类的分割区域
    json_path = os.path.splitext(img_path)[0] + '.json'
    tag_labels = load_labelme_json(json_path)
    need_modify_labels = tag_labels['shapes']
    img_tag_info = []
    for idx, each_rect in enumerate(need_modify_labels):
        cur_box_info = {}
        if each_rect['label'] == 'table':
            cur_rect_label = 'Table'
        elif each_rect['label'] == 'Table Caption':
            cur_rect_label = 'Table caption'
        elif each_rect['label'] == 'Tetx':
            cur_rect_label = 'Text'
        else:
            cur_rect_label = each_rect['label']

        if cur_rect_label in need_inner_classes:
            cur_area_points_list = each_rect['points']

            area_points_list = get_segment_area(image, cur_area_points_list, boxes_list, boxes_points_list)
            cur_box_info["points"] = area_points_list
        else:
            area_points_list = []
            cur_x1, cur_y1, cur_x3, cur_y3 = int(each_rect['points'][0][0]), int(each_rect['points'][0][1]), \
                                             int(each_rect['points'][1][0]), int(each_rect['points'][1][1])
            area_points_list.append([cur_x1, cur_y1])
            area_points_list.append([cur_x3, cur_y1])
            area_points_list.append([cur_x3, cur_y3])
            area_points_list.append([cur_x1, cur_y3])
            area_points_list.append([cur_x1, cur_y1])
            cur_box_info["points"] = area_points_list
        cur_box_info["label"] = cur_rect_label
        cur_box_info["group_id"] = None
        cur_box_info["shape_type"] = "polygon"
        cur_box_info["flags"] = {}
        img_tag_info.append(cur_box_info)
    return img_tag_info
def inference_one_img(img_path, save_path, texts_save_dir):
    with open(img_path, "rb") as imageFile:
        img_base64 = base64.b64encode(imageFile.read())

    image = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), 1)
    h, w = image.shape[:2]

    img_tag_info = save_boxes_info(img_path, texts_save_dir)

    # 保存为图片的labelme格式
    img_info = {}
    img_info['version'] = "4.5.7"
    img_info['flags'] = {}
    img_info['shapes'] = img_tag_info
    img_info['imagePath'] = os.path.basename(img_path)
    img_info['imageData'] = str(img_base64, encoding='utf-8')
    img_info['imageHeight'] = h
    img_info['imageWidth'] = w

    # 保存图片与标注json文件
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    img_save_path = os.path.join(save_path, os.path.basename(img_path))
    img_table_json_path = os.path.splitext(img_save_path)[0] + '.json'
    json.dump(img_info, open(img_table_json_path, 'w', encoding='utf-8'), ensure_ascii=False,
              indent=4, cls=MyEncoder)  # indent=4 更加美观显示
    shutil.copy(img_path, img_save_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate inner-shrunk labelme annotations.")
    parser.add_argument("--imgs-dir", required=True, help="Directory with input images")
    parser.add_argument("--save-dir", required=True, help="Directory to save processed images and JSON")
    parser.add_argument("--texts-save-dir", required=True, help="Directory to cache text detection results")
    parser.add_argument("--skip-no-json", action="store_true", help="Skip images without existing JSON")
    args = parser.parse_args()

    imgs_list = get_images(args.imgs_dir)
    for img_name in tqdm(imgs_list):
        img_p = os.path.join(args.imgs_dir, img_name)
        if args.skip_no_json and not os.path.exists(os.path.splitext(img_p)[0] + '.json'):
            continue
        inference_one_img(img_p, args.save_dir, args.texts_save_dir)
