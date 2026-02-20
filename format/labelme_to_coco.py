import os
import cv2
import json
import numpy as np
import glob
import shutil
from sklearn.model_selection import train_test_split
np.random.seed(41)


class Lableme2CoCo:

    def __init__(self, classname_to_id):
        self.images = []
        self.annotations = []
        self.categories = []
        self.img_id = 0
        self.ann_id = 0
        self.classname_to_id = classname_to_id

    def save_coco_json(self, instance, save_path):
        json.dump(instance, open(save_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=4)  # indent=2 更加美观显示

    # 由json文件构建COCO
    def to_coco(self, json_path_list):
        self._init_categories()
        for json_path in json_path_list:
            try:
                obj = self.read_jsonfile(json_path)
                image_info = self._image(obj, json_path)
                if image_info is None:
                    continue
                    
                self.images.append(image_info)
                shapes = obj['shapes']
                for shape in shapes:
                    if shape['label'] in self.classname_to_id.keys():
                        annotation = self._annotation(shape)
                        self.annotations.append(annotation)
                        self.ann_id += 1
                self.img_id += 1
            except Exception as e:
                print(f"处理文件 {json_path} 时出错: {str(e)}")
                continue
        instance = {}
        instance['info'] = 'spytensor created'
        instance['license'] = ['license']
        instance['images'] = self.images
        instance['annotations'] = self.annotations
        instance['categories'] = self.categories
        return instance

    # 构建类别
    def _init_categories(self):
        for k, v in self.classname_to_id.items():
            category = {}
            category['id'] = v
            category['name'] = k
            self.categories.append(category)

    # 构建COCO的image字段
    def _image(self, obj, path):
        image = {}
        json_file_dir = os.path.dirname(path)
        imgname = obj['imagePath']
        img_path = os.path.join(json_file_dir, imgname)
        
        # 检查图片文件是否存在
        if not os.path.exists(img_path):
            print(f"警告: 图片文件不存在 {img_path}")
            return None
            
        img_x = cv2.imread(img_path)
        if img_x is None:
            print(f"警告: 无法读取图片 {img_path}")
            return None
        h, w = img_x.shape[:-1]
        image['height'] = h
        image['width'] = w
        image['id'] = self.img_id
        image['file_name'] = obj['imagePath']
        # image['file_name'] = os.path.basename(path).replace(".json", ".jpg")
        return image

    # 构建COCO的annotation字段
    def _annotation(self, shape):
        label = shape['label']
        points = shape['points']
        annotation = {}
        annotation['id'] = self.ann_id
        annotation['image_id'] = self.img_id
        annotation['category_id'] = int(self.classname_to_id[label])
        annotation['segmentation'] = [np.asarray(points).flatten().tolist()]
        annotation['bbox'] = self._get_box(points)
        annotation['iscrowd'] = 0
        annotation['area'] = 1.0
        return annotation

    # 读取json文件，返回一个json对象
    def read_jsonfile(self, path):
        with open(path, "r", encoding='utf-8') as f:
            return json.load(f)

    # COCO的格式： [x1,y1,w,h] 对应COCO的bbox格式
    def _get_box(self, points):
        min_x = min_y = np.inf
        max_x = max_y = 0
        for x, y in points:
            min_x = min(min_x, x)
            min_y = min(min_y, y)
            max_x = max(max_x, x)
            max_y = max(max_y, y)
        return [min_x, min_y, max_x - min_x, max_y - min_y]

def get_json_file(json_dir):
    path_list = []
    for file in os.listdir(json_dir):
        if file.endswith('.json'):
            json_path = os.path.join(json_dir, file)
            path_list.append(json_path)
    return path_list



def create_coco_data(classname_to_id, coco_train_root_path):
    ###############################  手动完成数据集划分  #################################
    train_data_dir = os.path.join(coco_train_root_path, "train")
    val_data_dir = os.path.join(coco_train_root_path, "test")
    train_path, val_path = get_json_file(train_data_dir), get_json_file(val_data_dir)
    print("使用已分好的数据集 train_n:", len(train_path), 'val_n:', len(val_path))
    ###################################################################################

    coco_instances_dir = os.path.join(coco_train_root_path, "annotations")
    train_data_dir = os.path.join(coco_train_root_path, "train")
    val_data_dir = os.path.join(coco_train_root_path, "test")
    train_instances_path = '{}/instances_train.json'.format(coco_instances_dir)
    val_instances_path   = '{}/instances_test.json'.format(coco_instances_dir)

    # 创建文件夹
    if not os.path.exists(train_data_dir):
        os.makedirs(train_data_dir)
    if not os.path.exists(val_data_dir):
        os.makedirs(val_data_dir)
    if not os.path.exists(coco_instances_dir):
        os.makedirs(coco_instances_dir)


    # 把训练集转化为COCO的json格式
    l2c_train = Lableme2CoCo(classname_to_id)
    train_instance = l2c_train.to_coco(train_path)
    l2c_train.save_coco_json(train_instance, train_instances_path)

    # 把验证集转化为COCO的json格式
    l2c_val = Lableme2CoCo(classname_to_id)
    val_instance = l2c_val.to_coco(val_path)
    l2c_val.save_coco_json(val_instance, val_instances_path)


if __name__ == '__main__':
    # 0为背景
    classname_to_id = {"horizon_fake": 1, "vertical_fake": 2}   # coco数据集中要保留的标签
    coco_train_root_path = r"./data/coco_dataset"

    create_coco_data(classname_to_id, coco_train_root_path)
