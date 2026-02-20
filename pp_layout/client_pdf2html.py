import os
import fitz
import requests
import json
import cv2
import base64
from A1_get_pdf_text_span_bboxes import get_txt_info

# cv2转base64
def cv2_base64(image):
    base64_str = cv2.imencode('.jpg', image)[1].tobytes()
    base64_str = str(base64.b64encode(base64_str), 'utf-8')
    return base64_str

def get_pdf_image(pdf_name, pdf_dir, img_pg, zoom_x=2, zoom_y=2, rotation_angle=0):

    pdf_path = os.path.join(pdf_dir, pdf_name)
    # 打开PDF文件
    pdf = fitz.open(pdf_path)

    page = pdf[img_pg]
    # 设置缩放和旋转系数
    trans = fitz.Matrix(zoom_x, zoom_y).preRotate(rotation_angle)
    pm = page.getPixmap(matrix=trans, alpha=False)
    pm.writePNG('tmp.jpg')
    img = cv2.imread('tmp.jpg')

    return img

def get_pdf_span(pdf_path, page, zoom_ratio=2):
    span_msg = get_txt_info(pdf_path)['data']
    span_msg = list(filter(lambda x: str(x['page'])==page, span_msg))
    text_results = []
    for msg in span_msg:
        # text_results.append([msg['x1']*zoom_ratio, msg['y1']*zoom_ratio, msg['x2']*zoom_ratio, msg['y2']*zoom_ratio, msg['text']])

        x1 = msg['x1']*zoom_ratio
        y1 = msg['y1']*zoom_ratio
        x2 = msg['x2']*zoom_ratio
        y2 = msg['y2']*zoom_ratio

        text_results.append({'Text': msg['text'], 'TextRegion': {'P0': [x1, y1], 'P1': [x2, y1],
                                                                 'P2': [x2, y2], 'P3': [x1, y2]}})
    return text_results


def result_2_bbox(results):
    bboxes = []
    labels_text = []

    list1 = ["Titles", "TextBlocks", "Figures"] # , "Headers", "Footers"
    list2 = ["Title", "Text", "Figure"]# , "Header", "Footer"
    for ii, type in enumerate(list1):
        try:
            tmp_type_list = results[type]
            if len(tmp_type_list)>0:
                for data in tmp_type_list:
                    [x1, y1], [x2, y2] = data['{}Region'.format(list1[ii][:-1])]['P0'], data['{}Region'.format(list1[ii][:-1])]['P2']
                    bboxes.append([x1, y1, x2, y2])
                    labels_text.append(list2[ii])

        except Exception as e:
            a = 1
    try:
        tmp_table_list = results['Tables']
        if len(tmp_table_list) > 0:
            for table_data in tmp_table_list:
                try:
                    data = table_data['Table']

                    [x1, y1], [x2, y2] = data['TableRegion']['P0'],  data['TableRegion']['P2']
                    bboxes.append([x1, y1, x2, y2])
                    labels_text.append('Table')
                except Exception as e:
                    a = 1

                try:
                    data = table_data['TableTitle']

                    [x1, y1], [x2, y2] = data['TableTitleRegion']['P0'],  data['TableTitleRegion']['P2']
                    bboxes.append([x1, y1, x2, y2])
                    labels_text.append('Table title')
                except Exception as e:
                    a = 1

                try:
                    datas = table_data['TableNotes']
                    for data in datas:
                        [x1, y1], [x2, y2] = data['TableNoteRegion']['P0'],  data['TableNoteRegion']['P2']
                        bboxes.append([x1, y1, x2, y2])
                        labels_text.append('Table notes')
                except Exception as e:
                    a = 1

    except Exception as e:
        a = 1

    return bboxes, labels_text





def pdf2html_Layout(image, text_results=[], url=None, bizmodel='to_html'):
    if url is None:
        url = os.environ.get("LAYOUT_URL", "http://localhost:8000/Layout")
    str_img = cv2_base64(image)
    data = {}
    data['Img'] = str_img
    data["BizModel"] = bizmodel
    # text_results = get_pdf_span(pdf_path, page, zoom_ratio=2)
    parm = {"NeedRegions": ["Titles", "TextBlocks", "Tables", "Figures", "Headers", "Footers", "Others"], 'TextLines':text_results}
    data["Param"] = parm

    try:
        req = requests.post(url, json=data)
        results = json.loads(req.text)['Data']
        if 'test' in bizmodel:
            bboxes = results['bboxes']
            labels_text = results['labels_text']
        else:
            bboxes, labels_text = result_2_bbox(results)
        return bboxes, labels_text
    except Exception as e:
        print('error', e)
        raise



if __name__ == '__main__':
    pdf_name = r'example.pdf'
    pdf_dir = r'./data'
    img_pg = 1
    get_pdf_image(pdf_name, pdf_dir, img_pg, zoom_x=2, zoom_y=2, rotation_angle=0)
