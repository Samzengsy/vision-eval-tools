import cv2
import imgviz
import numpy as np
import traceback

# 绘制文本分配结果
def draw_texts_distribute(image, label_msgs, img_path='text_dis.jpg'):
    try:
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        clsv = imgviz.label_colormap(n_label=(len(label_msgs) + 1))
        for i in range(len(label_msgs)):
            color_tmp = (int(clsv[i + 1][0]), int(clsv[i + 1][1]), int(clsv[i + 1][2]))
            x1, y1, x2, y2 = label_msgs[i]['bbox']
            cv2.rectangle(image, (x1, y1), (x2, y2), color_tmp, 3, cv2.LINE_AA)
            for j in range(len(label_msgs[i]['texts_bboxes'])):
                x1, y1, x2, y2 = label_msgs[i]['texts_bboxes'][j]
                cv2.rectangle(image, (x1, y1), (x2, y2), color_tmp, 1, cv2.LINE_AA)

        cv2.imwrite(img_path, image)
    except Exception as e:
        print(traceback.print_exc())

# 绘制匹配结果
def draw_match_results(img_tmp, updata_msgs, x_offset=0):
    for updata in updata_msgs:
        bbox = updata['bbox']
        x1, y1, x2, y2 = bbox[0] + x_offset, bbox[1], bbox[2] + x_offset, bbox[3]

        if len(updata['match']) < 1:  # 无匹配情况
            match_result = 'loujian'
            match_result_txt = 'unmatch'
        else:  # 有匹配情况，判断标签是否一致
            match_Flag = False
            for match in updata['match']:
                if updata['label'] == match['label']:
                    match_Flag = True
                    break
            if match_Flag:
                match_result = 'right'
                match_result_txt = ' '
            else:
                match_result = 'wrong'

                match_result_txt = updata['label']
                for match in updata['match']:
                    match_result_txt = '{} ### {}'.format(match_result_txt, match['label'])

        if match_result == 'loujian':
            color_tmp, line_width = (0,0,255), 3
        elif match_result == 'wrong':
            color_tmp, line_width = (255, 0, 255), 2
        else:
            color_tmp, line_width = (255, 0, 0), 1

        cv2.rectangle(img_tmp, (x1, y1), (x2, y2), color_tmp, line_width, cv2.LINE_AA)
        cv2.putText(img_tmp, match_result_txt, (int(x1 + 2), int(y1)), cv2.FONT_HERSHEY_SIMPLEX, line_width, color_tmp, 1)

    return img_tmp

# 绘制错误较多的图片
def draw_wrong_img(image, label_msgs, pred_msgs, img_path='wrong.jpg'):
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h_tmp, w_tmp = image.shape[0], image.shape[1]
    img_tmp = np.zeros((h_tmp, 2 * w_tmp, 3), np.uint8)
    img_tmp[:, :w_tmp, :] = image
    img_tmp[:, w_tmp:, :] = image

    img_tmp = draw_match_results(img_tmp, label_msgs)
    img_tmp = draw_match_results(img_tmp, pred_msgs, x_offset=w_tmp)

    cv2.imwrite(img_path, img_tmp)