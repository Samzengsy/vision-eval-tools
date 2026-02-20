import os
import json
import argparse
import cv2
import numpy as np
from matplotlib import pyplot as plt
from tqdm import tqdm

def calculate_iou(box1, box2):
    """计算两个矩形框的IoU"""
    print(f"Debug - box1: {box1}, box2: {box2}")  # 打印坐标调试
    
    # 确保坐标是[x1,y1,x2,y2]格式
    if len(box1) != 2 or len(box1[0]) != 2 or len(box1[1]) != 2:
        print(f"Error: Invalid box1 format: {box1}")
        return 0.0
    if len(box2) != 2 or len(box2[0]) != 2 or len(box2[1]) != 2:
        print(f"Error: Invalid box2 format: {box2}")
        return 0.0
        
    # 提取坐标点
    x1_min, y1_min = min(box1[0][0], box1[1][0]), min(box1[0][1], box1[1][1])
    x1_max, y1_max = max(box1[0][0], box1[1][0]), max(box1[0][1], box1[1][1])
    
    x2_min, y2_min = min(box2[0][0], box2[1][0]), min(box2[0][1], box2[1][1])
    x2_max, y2_max = max(box2[0][0], box2[1][0]), max(box2[0][1], box2[1][1])
    
    # 计算交集区域
    x_left = max(x1_min, x2_min)
    y_top = max(y1_min, y2_min)
    x_right = min(x1_max, x2_max)
    y_bottom = min(y1_max, y2_max)
    
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    
    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    
    # 计算并集区域
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    
    union_area = box1_area + box2_area - intersection_area
    
    return intersection_area / union_area

def compare_samples(train_dir, pred_dir, output_dir):
    """比较训练和预测样本"""
    if not output_dir:
        raise ValueError("output_dir is required")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 定义需要比较的标签
    TARGET_LABELS = {"title", "meta", "body"}
    
    report = []
    failed_samples = []
    
    # 获取所有训练json文件
    train_files = [f for f in os.listdir(train_dir) if f.endswith('.json')]
    
    for train_file in tqdm(train_files, desc="Comparing files"):
        pred_file = train_file  # 假设文件名相同
        
        # 检查预测文件是否存在
        if not os.path.exists(os.path.join(pred_dir, pred_file)):
            report.append(f"Warning: {pred_file} not found in prediction directory")
            continue
            
        # 读取文件
        with open(os.path.join(train_dir, train_file)) as f:
            train_data = json.load(f)
        with open(os.path.join(pred_dir, pred_file)) as f:
            pred_data = json.load(f)
        
        # 过滤出目标标签的shapes
        train_shapes = [shape for shape in train_data['shapes'] if shape['label'] in TARGET_LABELS]
        pred_shapes = [shape for shape in pred_data['shapes'] if shape['label'] in TARGET_LABELS]
        
        # 如果过滤后的训练数据为空，跳过这个文件
        if len(train_shapes) == 0:
            report.append(f"{train_file}: No target labels found in training data, skipping")
            continue
            
        # 检查shapes数量
        if len(train_shapes) != len(pred_shapes):
            report.append(f"{train_file}: Shape count mismatch (train: {len(train_shapes)}, pred: {len(pred_shapes)})")
            failed_samples.append(train_file)
            continue
            
        # 检查标签和计算IoU
        matched_pred_indices = set()
        failed_indices = []
        all_matched = True
        
        for i, train_shape in enumerate(train_shapes):
            best_iou = 0
            best_match_idx = -1
            
            # 寻找最佳匹配的预测框
            for j, pred_shape in enumerate(pred_shapes):
                if j in matched_pred_indices:
                    continue
                if train_shape['label'] == pred_shape['label']:
                    iou = calculate_iou(train_shape['points'], pred_shape['points'])
                    if iou > best_iou:
                        best_iou = iou
                        best_match_idx = j
            
            # 检查是否找到有效匹配
            iou_threshold = 0.6 if train_shape['label'] == 'meta' else 0.75
            if best_match_idx == -1 or best_iou < iou_threshold:
                print(f"Debug: {train_file} shape {i} failed - best_iou={best_iou:.2f}, label={train_shape['label']}, threshold={iou_threshold}")
                failed_indices.append(i)
                all_matched = False
            else:
                matched_pred_indices.add(best_match_idx)
                print(f"Debug: {train_file} shape {i} matched - iou={best_iou:.2f}")
                
        # 检查是否所有预测框都被匹配
        if len(matched_pred_indices) != len(pred_shapes):
            all_matched = False
            
        if not all_matched:
            report.append(f"{train_file}: Not all boxes matched (IoU >= threshold and same label)")
            failed_samples.append((train_file, failed_indices))
            print(f"Debug: {train_file} failed with indices {failed_indices}")
        else:
            report.append(f"{train_file}: Passed all checks (all boxes matched)")
            print(f"Debug: {train_file} passed all checks")
# 计算成功率
    total_samples = len(train_files)
    passed_samples = len([r for r in report if "Passed all checks" in r])
    # 计算实际参与比较的样本数（排除跳过的样本）
    skipped_samples = len([r for r in report if "skipping" in r])
    actual_compared_samples = total_samples - skipped_samples
    success_rate = passed_samples / actual_compared_samples * 100 if actual_compared_samples > 0 else 0
    
    # 添加统计信息到报告
    report.append("\n===== 统计结果 =====")
    report.append(f"总样本数: {total_samples}")
    report.append(f"跳过样本数 (无目标标签): {skipped_samples}")
    report.append(f"实际比较样本数: {actual_compared_samples}")
    report.append(f"通过样本数: {passed_samples}")
    report.append(f"成功率: {success_rate:.2f}%")
    report.append(f"目标标签: {', '.join(TARGET_LABELS)}")
    
    # 生成报告
    with open(os.path.join(output_dir, "report.txt"), 'w') as f:
        f.write("\n".join(report))
    
    print("Comparison completed. Report saved to", os.path.join(output_dir, "report.txt"))
    print("\n===== 统计结果 =====")
    print(f"总样本数: {total_samples}")
    print(f"跳过样本数 (无目标标签): {skipped_samples}")
    print(f"实际比较样本数: {actual_compared_samples}")
    print(f"通过样本数: {passed_samples}")
    print(f"成功率: {success_rate:.2f}%")
    print(f"目标标签: {', '.join(TARGET_LABELS)}")
    
    # 可视化失败的样本
    if failed_samples:
        print("Generating visualizations for failed samples...")
        visualize_failed_samples_filtered(failed_samples, train_dir, pred_dir, output_dir, TARGET_LABELS)


def visualize_failed_samples_filtered(failed_samples, train_dir, pred_dir, output_dir, target_labels):
    """为失败的样本生成可视化对比图（只显示目标标签）"""
    for sample_info in failed_samples:
        sample = sample_info[0] if isinstance(sample_info, tuple) else sample_info
        failed_indices = sample_info[1] if isinstance(sample_info, tuple) else []
        
        try:
            # 读取json数据
            train_json_path = os.path.join(train_dir, sample)
            pred_json_path = os.path.join(pred_dir, sample)
            
            if not os.path.exists(train_json_path):
                print(f"Error: Train JSON file not found at {train_json_path}")
                continue
            if not os.path.exists(pred_json_path):
                print(f"Error: Pred JSON file not found at {pred_json_path}")
                continue
                
            with open(train_json_path) as f:
                train_data = json.load(f)
            with open(pred_json_path) as f:
                pred_data = json.load(f)
                
            # 过滤出目标标签的shapes
            train_shapes = [shape for shape in train_data['shapes'] if shape['label'] in target_labels]
            pred_shapes = [shape for shape in pred_data['shapes'] if shape['label'] in target_labels]
            
            # 检查imagePath是否存在
            if 'imagePath' not in train_data or 'imagePath' not in pred_data:
                print(f"Error: imagePath missing in JSON for {sample}")
                continue
                
            # 读取训练图片
            train_img_path = os.path.join(train_dir, train_data['imagePath'])
            
            if not os.path.exists(train_img_path):
                print(f"Error: Train image not found at {train_img_path}")
                continue
                
            base_img = cv2.imread(train_img_path)
            if base_img is None:
                print(f"Error: Failed to read train image at {train_img_path}")
                continue
                
            # 创建副本用于绘制预测框
            pred_img = base_img.copy()
            
            # 定义标签颜色映射
            colors_dict = {
                'title': (255, 0, 0),    # 红色
                'meta': (0, 255, 0),      # 绿色
                'body': (0, 0, 255)       # 蓝色
            }
            
            # 在原始图片上绘制训练标注框和标签（只绘制目标标签）
            for i, shape in enumerate(train_shapes):
                points = np.array(shape['points'], dtype=np.int32)
                # 不符合要求的框用红色，符合要求的用绿色
                color = (0, 0, 255) if i in failed_indices else (0, 255, 0)
                cv2.rectangle(base_img, tuple(points[0]), tuple(points[1]), color, 2)
                # 在框的左上角添加标签文本
                cv2.putText(base_img, shape['label'], 
                           (points[0][0], points[0][1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors_dict.get(shape['label'], (255,255,255)), 1)
# 对于失败的框，显示对应的预测框信息
                if i in failed_indices:
                    # 找到最佳匹配的预测框
                    best_iou = 0
                    best_pred_label = "none"
                    for j, pred_shape in enumerate(pred_shapes):
                        if shape['label'] == pred_shape['label']:
                            iou = calculate_iou(shape['points'], pred_shape['points'])
                            if iou > best_iou:
                                best_iou = iou
                                best_pred_label = pred_shape['label']
                    
                    # 在框的右下角显示预测框信息
                    cv2.putText(base_img, f"Pred: {best_pred_label} (IoU:{best_iou:.2f})",
                               (points[1][0], points[1][1] + 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                
            # 在副本上绘制预测标注框和标签（只绘制目标标签）
            for shape in pred_shapes:
                points = np.array(shape['points'], dtype=np.int32)
                cv2.rectangle(pred_img, tuple(points[0]), tuple(points[1]), (0, 0, 255), 2)
                # 在框的左上角添加标签文本
                cv2.putText(pred_img, shape['label'],
                           (points[0][0], points[0][1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors_dict.get(shape['label'], (255,255,255)), 1)
            
            # 添加图片标题，显示过滤信息
            title_train = f"Ground Truth (Target Labels Only)"
            title_pred = f"Prediction (Target Labels Only)"
            
            # 在图片顶部添加标题
            cv2.putText(base_img, title_train, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(pred_img, title_pred, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # 添加统计信息
            stats_train = f"GT: {len(train_shapes)} boxes"
            stats_pred = f"Pred: {len(pred_shapes)} boxes"
            cv2.putText(base_img, stats_train, (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(pred_img, stats_pred, (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # 拼接图片
            combined = np.hstack((base_img, pred_img))
            
            # 确保输出目录存在
            os.makedirs(output_dir, exist_ok=True)
            
            # 保存结果
            output_path = os.path.join(output_dir, f"comparison_{sample.replace('.json', '.png')}")
            if not cv2.imwrite(output_path, combined):
                print(f"Error: Failed to save visualization to {output_path}")
            else:
                print(f"Visualization saved to {output_path}")
                
        except Exception as e:
            print(f"Error processing {sample}: {str(e)}")
            continue



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare LabelMe annotations with predictions.")
    parser.add_argument("--train-dir", required=True, help="Directory with ground-truth LabelMe JSON files")
    parser.add_argument("--pred-dir", required=True, help="Directory with predicted LabelMe JSON files")
    parser.add_argument("--output-dir", required=True, help="Directory for reports and visualizations")
    args = parser.parse_args()

    compare_samples(args.train_dir, args.pred_dir, args.output_dir)
