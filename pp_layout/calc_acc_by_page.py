import os
import argparse
import cv2
import json
import time
import traceback
import numpy as np
from tqdm import tqdm

import sys
def add_path(path):
    if path not in sys.path:
        sys.path.insert(0, path)
this_dir = os.path.dirname(os.path.dirname(__file__))
add_path(this_dir)

from tools_test.config_test import texts_save_dir, OCR_save_dir, wrong_dir, wrong_table_dir, debug_dir, iou_comp_classes, debug_flag, need_comp_classes
from tools_test.tools_common import check_exit_dir, result_transform_for_detect_test, convert_coco_label2tag, convert_labelme_label2tag
from tools_test.tools_common import init_class_rw_info, updata_rw_info, rw_info_analysis
from tools_test.tools_show import draw_texts_distribute, draw_wrong_img
# from forward_inference import layout_inference
from tools_test.get_text_msg import get_text_bboxes, get_text_OCR

import datetime
import utils.Logger as Logger
current_date = datetime.datetime.now().strftime('%Y-%m-%d')
logger = Logger.get_logger("compute_acc_log_{}".format(current_date))


check_exit_dir(texts_save_dir)
check_exit_dir(wrong_dir)
check_exit_dir(wrong_table_dir)
check_exit_dir(debug_dir)
check_exit_dir(OCR_save_dir)

# 对文本行信息进行分配
def text_distribute(image, label_msgs, pred_msgs, text_bboxes):
    """
    :param image: 图片
    :param label_msgs:标注信息
    :param pred_msgs: 预测信息
    :param text_bboxes: 文本框信息
    :return:
    """
    # 按面积进行从大到小排序
    label_msgs.sort(key=lambda x: ((x['bbox'][2] - x['bbox'][0]) * (x['bbox'][3] - x['bbox'][1])), reverse=True)
    pred_msgs.sort(key=lambda x: ((x['bbox'][2] - x['bbox'][0]) * (x['bbox'][3] - x['bbox'][1])), reverse=True)

    # 将文本框分配至所属的Layout框(根据文本框中心点)
    for text_bbox in text_bboxes:
        t_x1, t_y1, t_x2, t_y2 = text_bbox
        cent_x, cent_y = 0.5*(t_x1 + t_x2), 0.5*(t_y1 + t_y2)

        for m, label_msg in enumerate(label_msgs):
            l_x1, l_y1, l_x2, l_y2 = label_msg['bbox']
            if (cent_x>l_x1) and (cent_x<l_x2) and (cent_y>l_y1) and (cent_y<l_y2):
                label_msgs[m]['texts_bboxes'].append([t_x1, t_y1, t_x2, t_y2])
        for n, pred_msg in enumerate(pred_msgs):
            p_x1, p_y1, p_x2, p_y2 = pred_msg['bbox']
            if (cent_x>p_x1) and (cent_x<p_x2) and (cent_y>p_y1) and (cent_y<p_y2):
                pred_msgs[n]['texts_bboxes'].append([t_x1, t_y1, t_x2, t_y2])

    # 对框内的文本进行排序，方便对比
    for m in range(len(label_msgs)):
        l_text_bboxes = label_msgs[m]['texts_bboxes']
        l_text_bboxes.sort(key=lambda x: (x[0], x[1]))
    for n in range(len(pred_msgs)):
        p_text_bboxes = pred_msgs[n]['texts_bboxes']
        p_text_bboxes.sort(key=lambda x: (x[0], x[1]))

    # 文本分类结果显示
    if debug_flag:
        draw_texts_distribute(image.copy(), label_msgs, img_path=debug_dir+'0_label_text_dis.jpg')
        draw_texts_distribute(image.copy(), pred_msgs,  img_path=debug_dir+'0_pred_text_dis.jpg')

    return label_msgs, pred_msgs

# 数组计算iou
def calc_iou(bbox1, bbox2):
    if not isinstance(bbox1, np.ndarray):
        bbox1 = np.array(bbox1)
    if not isinstance(bbox2, np.ndarray):
        bbox2 = np.array(bbox2)
    xmin1, ymin1, xmax1, ymax1, = np.split(bbox1, 4, axis=-1)
    xmin2, ymin2, xmax2, ymax2, = np.split(bbox2, 4, axis=-1)

    area1 = (xmax1 - xmin1) * (ymax1 - ymin1)
    area2 = (xmax2 - xmin2) * (ymax2 - ymin2)

    ymin = np.maximum(ymin1, np.squeeze(ymin2, axis=-1))
    xmin = np.maximum(xmin1, np.squeeze(xmin2, axis=-1))
    ymax = np.minimum(ymax1, np.squeeze(ymax2, axis=-1))
    xmax = np.minimum(xmax1, np.squeeze(xmax2, axis=-1))

    h = np.maximum(ymax - ymin, 0)
    w = np.maximum(xmax - xmin, 0)
    intersect = h * w

    union = area1 + np.squeeze(area2, axis=-1) - intersect
    return intersect / union
# 边框匹配
def bbox_match(label_msgs, pred_msgs):
    """
    对比真实标注结果和预测结果mask最大iou的类别是否相同，若相同则计算后续文本行是否一致，若相同则算正确，
    若文本行类别不同或者文本行不相同则算错误。
    :param label_msgs:
    :param pred_msgs:
    :return:
    """
    if len(pred_msgs)>0:
        for label_msg in label_msgs:
            label_bbox = np.array(label_msg['bbox'])

            preb_bboxes = []
            for pred_msg in pred_msgs:
                preb_bboxes.append(pred_msg['bbox'])
            preb_bboxes = np.array(preb_bboxes)

            iou_info = calc_iou(label_bbox, preb_bboxes)


            if label_msg['label'] in iou_comp_classes:  # 图片类的，使用iou作为定位标准
                indexs = np.where(iou_info > 0.5)[0]
                indexs = indexs.tolist()
                for index in indexs:
                    match_data = pred_msgs[index]
                    label_msg['match'].append({'label': match_data['label'], 'bbox': match_data['bbox']})
            else:                                       # 其他类别，使用文本行定位匹配结果进行判断
                indexs = np.where(iou_info > 0.2)[0]
                indexs = indexs.tolist()
                l_text_bboxes = label_msg['texts_bboxes']
                for index in indexs:
                    p_text_bboxes = pred_msgs[index]['texts_bboxes']
                    if l_text_bboxes==p_text_bboxes:
                        match_data = pred_msgs[index]
                        label_msg['match'].append({'label':match_data['label'], 'bbox':match_data['bbox']})
    return label_msgs

# 根据匹配结果更新rw_info
def updata_rw_info(rw_info, updata_msgs, compare_class, data_type='label', save_special_label='Table'):
    assert data_type in ['label', 'pred']
    all_right_flag = True

    has_wrong_special_label = False

    text_bbox_list = list(filter(lambda x: x['label'] == compare_class, updata_msgs))
    text_num = len(text_bbox_list)

    legal_text_num = 0
    for updata in updata_msgs:
        if updata['label'] == compare_class:
            if len(updata['match'])<1:  # 无匹配情况
                break
            else:
                for match in updata['match']:
                    if updata['label'] == match['label']:
                        legal_text_num += 1

                        break

    if text_num == legal_text_num:
        rw_info['{}_{}'.format(data_type, 'all_classes')]['right_num'] += 1
        rw_info['{}_{}'.format(data_type, compare_class)]['right_num'] += 1
    else:
        rw_info['{}_{}'.format(data_type, 'all_classes')]['wrong_num'] += 1
        rw_info['{}_{}'.format(data_type, compare_class)]['wrong_num'] += 1
        all_right_flag = False
    return rw_info, all_right_flag, has_wrong_special_label

# 对标注、预测结果进行对比
def label_pred_compare(img_name, image, label_msgs, pred_msgs, all_rw_info, compare_class):
    """
    :param image:图片
    :param label_msgs:标注信息
    :param pred_msgs: 预测信息
    :return:
    """
    label_msgs = bbox_match(label_msgs, pred_msgs)
    pred_msgs = bbox_match(pred_msgs, label_msgs)

    all_rw_info, all_right_flag_1, has_wrong_table_1 = updata_rw_info(all_rw_info, label_msgs, compare_class, data_type='label')
    all_rw_info, all_right_flag_2, has_wrong_table_2 = updata_rw_info(all_rw_info, pred_msgs, compare_class, data_type='pred')

    print(all_right_flag_1, all_right_flag_2)

    if (all_right_flag_1 and all_right_flag_2) == False:  # 绘图
        draw_wrong_img(image.copy(), label_msgs, pred_msgs, img_path=wrong_dir + compare_class+ '_' + img_name)


    return all_rw_info, (all_right_flag_1 and all_right_flag_2)
def result_to_text(data_msg_org):
    data_msg_new = []
    change_labels = ['Text', 'Title', 'Table title', 'Table notes', 'Figure title', 'Figure endnotes']
    for data in data_msg_org:
        if data['label'] in change_labels:
            data['label'] = 'Text'

    return data_msg_org

def result_to_table(data_msg_org):
    data_msg_new = []
    change_labels = ['Table']
    for data in data_msg_org:
        if data['label'] in change_labels:
            data_msg_new.append(data)

    return data_msg_new

# 计算准确率
def compute_acc(img_name, img_path, label_msgs, all_rw_info, url, compare_class='Text'):
    """
    :param img_path: 图片路径
    :param label_msg: 标注信息
    :return:
    """
    pdf_name = img_name.split('_')[0]+'.pdf'
    img_page = img_name.split('_')[1].split('.')[0]
    image = cv2.imread(img_path)

    # 获取文本信息
    text_bboxes = get_text_bboxes(image, img_path)
    text_OCR_results = get_text_OCR(image, img_path)

    # 获取版面预测结果
    from client_pdf2html import pdf2html_Layout
    bboxes, labels_text = pdf2html_Layout(image, text_OCR_results, url=url, bizmodel='AliceReader_test')

    # 获取版面预测结果
    # from rt_detr_Layout import Layout_RT_DETR
    # bboxes, labels_text = Layout_RT_DETR(img_path)
    # bboxes, labels, labels_text, mask_contours = layout_inference(image, img_path.split("/")[-1])

    pred_msgs = result_transform_for_detect_test(bboxes, labels_text) # 对预测结果进行转换

    # 将文本定位框划分至其所属的版面框中
    label_msgs, pred_msgs = text_distribute(image, label_msgs, pred_msgs, text_bboxes)

    if compare_class=='Table':
        label_msgs = result_to_table(label_msgs)
        pred_msgs = result_to_table(pred_msgs)
    else:
        label_msgs = result_to_text(label_msgs)
        pred_msgs = result_to_text(pred_msgs)

    result_flag = False
    if len(label_msgs)>0 or len(pred_msgs)>0:
        # 对标注、预测结果进行对比
        all_rw_info, result_flag = label_pred_compare(img_name, image, label_msgs, pred_msgs, all_rw_info, compare_class)

    return all_rw_info, result_flag
def calc_acc(eval_json_dir, compare_class, url):
    img_dir = eval_json_dir
    # 读取验证集json文件，并得到标注区域结果
    all_labels_info = convert_labelme_label2tag(eval_json_dir)
    ###########################################################

    loop = tqdm(all_labels_info)

    # 初始化准确率信息
    all_rw_info = init_class_rw_info(use_classes=need_comp_classes)

    acc_msg = ''
    for img_id in loop:
        img_name, label_msgs = all_labels_info[img_id][0], all_labels_info[img_id][1:]
        img_path = os.path.join(img_dir, img_name)

        try:
            print(img_name)
            # 对比label、pred信息，更新数据统计
            all_rw_info, result_flag = compute_acc(img_name, img_path, label_msgs, all_rw_info, url=url, compare_class=compare_class)
            # 数据打印显示
            acc_msg = rw_info_analysis(all_rw_info, logger)
        except:
            print(f"{img_name} got wrong!---------------")
            print(traceback.print_exc())


    return acc_msg

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate layout accuracy from LabelMe annotations.")
    parser.add_argument("--url", default=os.environ.get("LAYOUT_URL", "http://localhost:8000/Layout"), help="Layout API URL")
    parser.add_argument("--compare-class", default="Text", help="Class to compare (e.g. Text, Table)")
    parser.add_argument("--eval-json-dir", action="append", required=True, help="Directory containing images + JSON labels (repeatable)")
    args = parser.parse_args()

    acc_msg_list = []
    for eval_dir in args.eval_json_dir:
        acc_msg = calc_acc(eval_dir, args.compare_class, args.url)
        acc_msg_list.append(f"{os.path.basename(eval_dir)} {acc_msg}")

    time.sleep(1)
    for acc_msg in acc_msg_list:
        print(acc_msg)
