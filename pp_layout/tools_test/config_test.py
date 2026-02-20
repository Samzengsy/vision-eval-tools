import os

####  默认配置信息  ####
# 需要对比的类别
# need_comp_classes = ['Table', 'Text', 'Title', 'Table title', 'Table notes', 'Figure']
need_comp_classes = ['Table', 'Text', 'Title', 'Table title', 'Table notes', 'Figure', 'Figure title', 'Figure endnotes']

iou_comp_classes = ['Figure'] # 'Figure', 'Header', 'Footer'
# need_comp_classes = ['Table', 'Text', 'Table title', 'Table notes']
# 是否选择debug模式，debug模式时，对中间过程图片进行存储
debug_flag = True
# 保存错误较多的图片路径
wrong_dir = "./output/wrong_result/"
wrong_table_dir = "./output/wrong_table/"
# debug时保存的文件路径
debug_dir = "./output/debug_result/"
# 文本检测服务地址
text_det_url = os.environ.get("TEXT_DET_URL", "http://localhost:8000/TextDet")
# 文本行检测结果保存的路径
texts_save_dir = os.environ.get("TEXT_DET_CACHE_DIR", "./output/text_det_cache")
# OCR服务地址
text_OCR_url = os.environ.get("TEXT_OCR_URL", "http://localhost:8000/OCR")
# OCR结果保存路径
OCR_save_dir = os.environ.get("TEXT_OCR_CACHE_DIR", "./output/ocr_cache")
