import os
import cv2
import json
import base64
import requests
import numpy as np

from tools_test.tools_common import check_exit_dir
from tools_test.config_test import text_det_url, texts_save_dir, text_OCR_url, OCR_save_dir

import utils.Logger as Logger
logger = Logger.get_logger("compute_acc_log")

def points4_2_xyxy(text_bboxes):
    text_boxes_new = []
    for textline in text_bboxes['TextLines']:
        p0, p2 = textline['TextRegion']['P0'], textline['TextRegion']['P2']
        text_boxes_new.append([p0[0], p0[1], p2[0], p2[1]])
    return text_boxes_new

def filter_small_text(text_bboxes):
    text_boxes_new = []
    for bbox in text_bboxes:
        if bbox[2]-bbox[0]>30:
            text_boxes_new.append(bbox)
    return text_boxes_new

# cv2转base64
def cv2_base64(image):
    base64_str = cv2.imencode('.jpg', image)[1].tobytes()
    base64_str = str(base64.b64encode(base64_str), 'utf-8')
    return base64_str

# 调用文本检测服务
def text_det_service(url, image):
    logger.info('调用服务对文本进行定位')
    # start_time = time.time()
    if isinstance(image, np.ndarray):
        img = image.copy()
    elif isinstance(image, str):
        img = cv2.imdecode(np.fromfile(image, dtype=np.uint8), 1)

    # img_base64_str = cv2_base64(img)
    b64_img = cv2.imencode('.png', img)[1].tostring()
    img_base64 = base64.b64encode(b64_img)
    img_base64_str = img_base64.decode("utf-8")

    # print(f"convert_data_use_time: {np.round(time.time() - start_time, 4)}s")
    request = {
        "Img": img_base64_str,
        "BizModel": "Bidding",
        "Param": {"Slice": {"DoSlice": True}, "BBoxRefine": {"Refine": True}}
    }

    result_raw = requests.post(url, json=request)
    result = result_raw.json()
    return result
# 获取图片对应的文本信息
def get_text_bboxes(img, img_path):
    """
    进行判断本地是否有保存好的文本检测框，若有则读取本地文本检测框保存json文件，若没有则调用线上服务进行文本行检测
    :param img:
    :param img_path:
    :return:
    """
    img_name = os.path.basename(img_path)
    texts_save_path = os.path.join(texts_save_dir, os.path.splitext(img_name)[0] + '.json')

    if texts_save_dir != "":
        check_exit_dir(texts_save_dir)
        if not os.path.exists(texts_save_path):
            # 调用文本检测服务
            res = text_det_service(text_det_url, img)
            text_boxes = res['Data']
            # json.dump(res, open(texts_save_path, 'w'), indent=4, cls=MyEncoder)  # indent=4 更加美观显示
            with open(texts_save_path, 'w') as f:
                json.dump(res, f, indent=4)
        else:
            with open(texts_save_path, 'r', encoding='utf-8') as f:
                res = json.load(f)
            text_boxes = res['Data']
            logger.info('使用本地文本定位结果，文本数量为{}'.format(len(text_boxes)))
    else:
        # 调用文本检测服务
        res = text_det_service(text_det_url, img)
        text_boxes = res['Data']

    text_bboxes = points4_2_xyxy(text_boxes)      # 坐标变换
    text_bboxes = filter_small_text(text_bboxes)  # 过滤的文本定位结果，避免拆分后的标点符号产生影响。

    return text_bboxes


# OCR结果转换
def ocr_text_transform(results):

    textlines_result = []
    for result in results:
        textlines = result['TextLines']
        for textline in textlines:
            text_region = textline['TextRegion']
            text = textline['Text']
            text_bbox = [int(text_region['P0'][0]), int(text_region['P0'][1]), int(text_region['P2'][0]), int(text_region['P2'][1]), text]

            textlines_result.append({'Text':text, 'TextRegion':text_region})

    return textlines_result
# 调用服务获取文本识别信息--[新版]
def text_OCR_service(img, url=None, biz_model="Text"):
    if url is None:
        url = text_OCR_url
    str_img = cv2_base64(img)
    data = {}
    data['Img'] = str_img
    data['BizModel'] = biz_model
    try:
        req = requests.post(url, json=data)
        results = json.loads(req.text)
        results = ocr_text_transform(results['Data']['TextBlocks'])
        return results
    except Exception as e:
        print('error', e)
        raise

# 获取图片对应的文本信息
def get_text_OCR(img, img_path):
    """
    进行判断本地是否有保存好的文本检测框，若有则读取本地文本检测框保存json文件，若没有则调用线上服务进行文本行检测
    :param img:
    :param img_path:
    :return:
    """
    img_name = os.path.basename(img_path)
    OCR_save_path = os.path.join(OCR_save_dir, os.path.splitext(img_name)[0] + '.json')

    if OCR_save_dir != "":
        check_exit_dir(OCR_save_dir)
        if not os.path.exists(OCR_save_path):
            # 调用文本检测服务
            res = text_OCR_service(img, text_OCR_url)

            with open(OCR_save_path, 'w', encoding='utf-8') as f:
                json.dump(res, f, indent=2, ensure_ascii=False)
        else:
            with open(OCR_save_path, 'r', encoding='utf-8') as f:
                res = json.load(f)
            logger.info('使用本地文本定位结果，文本数量为{}'.format(len(res)))
    else:
        # 调用文本检测服务
        res = text_det_service(text_det_url, img)



    return res
