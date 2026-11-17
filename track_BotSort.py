import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

import csv
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from boxmot import BotSort

# 添加 FastReID 路径以支持导入其配置与模型体系
PROJECT_ROOT = Path(__file__).resolve().parent
FASTREID_ROOT = PROJECT_ROOT / 'FastReID'
if str(FASTREID_ROOT) not in sys.path:
    sys.path.insert(0, str(FASTREID_ROOT))

from fastreid.config import get_cfg
from fastreid.modeling import build_model
from fastreid.utils.checkpoint import Checkpointer


class FastReIDFeatureExtractor:
    """
    针对 FastReID 训练的 MGN-R50-ibn 线虫 ReID 模型的特征提取适配器。
    无缝对接 BoxMOT 的 get_features(xyxys, img) 接口协议。
    """
    def __init__(self, weights_path: Path, config_path: Path, device: str = 'cuda:0'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        cfg = get_cfg()
        cfg.merge_from_file(str(config_path))
        cfg.MODEL.WEIGHTS = str(weights_path)
        cfg.MODEL.BACKBONE.PRETRAIN = False
        cfg.MODEL.DEVICE = str(self.device)
        
        self.input_size = cfg.INPUT.SIZE_TEST  # [100, 150] -> (H, W)
        
        print(f"[*] 正在从 {weights_path} 初始化 FastReID 线虫重识别模型...")
        self.model = build_model(cfg)
        self.model.eval()
        Checkpointer(self.model).load(str(weights_path))
        self.model.to(self.device)
        print(f"[√] FastReID 模型加载成功！运行设备: {self.device}, 输入尺寸: (H={self.input_size[0]}, W={self.input_size[1]})")

    @torch.no_grad()
    def get_features(self, xyxys: np.ndarray, img: np.ndarray) -> np.ndarray:
        """
        提取边界框对应区域的真实 2048 维线虫 ReID 特征并进行 L2 归一化。
        :param xyxys: 检测框坐标 (N, 4)
        :param img: 原始图像 (H, W, C), BGR 格式
        :return: L2 归一化后的特征矩阵 (N, 2048)
        """
        if xyxys is None or len(xyxys) == 0:
            return np.empty((0, 2048), dtype=np.float32)

        h, w = img.shape[:2]
        crops = []
        target_w, target_h = self.input_size[1], self.input_size[0]

        for box in xyxys:
            x1, y1, x2, y2 = [int(round(coord)) for coord in box[:4]]
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(x1 + 1, min(w, x2))
            y2 = max(y1 + 1, min(h, y2))
            
            crop = img[y1:y2, x1:x2]
            crop = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
            # 转为 RGB 并转为 Tensor (3, H, W)
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop_tensor = torch.from_numpy(crop_rgb).permute(2, 0, 1).float()
            crops.append(crop_tensor)

        # 批处理提取特征（FastReID 会在内部根据 cfg.MODEL.PIXEL_MEAN/STD 进行标准化）
        batch = torch.stack(crops, dim=0).to(self.device)
        features = self.model({'images': batch})
        # L2 归一化（余弦距离计算必需）
        features = torch.nn.functional.normalize(features, p=2, dim=-1)
        return features.cpu().numpy().astype(np.float32)


def get_video_cfg(path):
    video = cv2.VideoCapture(path)
    size = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = int(video.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 25
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video.release()
    return fourcc, size, fps


def counting(image_plot, result, class_names, colors):
    if result.boxes is None or len(result.boxes) == 0:
        return image_plot
    classes = result.boxes.cls.cpu().detach().numpy().astype(int)
    unique_classes, counts = np.unique(classes, return_counts=True)
    return image_plot


def transform_mot(result):
    if result.boxes is None or len(result.boxes) == 0:
        return np.empty((0, 6), dtype=np.float32)
    mot_result = []
    for i in range(result.boxes.shape[0]):
        box = result.boxes.xyxy[i].cpu().detach().numpy().tolist()
        conf = float(result.boxes.conf[i])
        cls = float(result.boxes.cls[i])
        mot_result.append(box + [conf, cls])
    return np.array(mot_result, dtype=np.float32)


def estimate_speed(tracks, fps, frame_id, speeds_dict, csv_writer):
    for track in tracks:
        track_id = int(track[4])
        x1, y1, x2, y2 = track[:4]
        center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])

        if track_id not in speeds_dict:
            speeds_dict[track_id] = {"previous_center": center, "speeds": [], "frame_count": 0, "centers": []}

        if frame_id <= 1 or speeds_dict[track_id]["frame_count"] == 0:
            speed = 0.0
            speeds_dict[track_id]["previous_center"] = center
        else:
            previous_center = np.array(speeds_dict[track_id]["previous_center"])
            distance = np.linalg.norm(center - previous_center)
            speed = distance
            speeds_dict[track_id]["previous_center"] = center

        speeds_dict[track_id]["speeds"].append(speed)
        speeds_dict[track_id]["centers"].append(center)
        speeds_dict[track_id]["frame_count"] += 1


def save_average_speed(speeds_dict, frame_id, fps, csv_writer):
    second = (frame_id - 1) // fps + 1
    for track_id, data in speeds_dict.items():
        if data["frame_count"] >= fps:
            avg_speed = np.mean(data["speeds"])
            avg_center = np.mean(data["centers"], axis=0)

            avg_speed_str = f"{avg_speed:.3f}"
            avg_center_x = f"{avg_center[0]:.3f}"
            avg_center_y = f"{avg_center[1]:.3f}"

            csv_writer.writerow([second, track_id, avg_speed_str, avg_center_x, avg_center_y])

            speeds_dict[track_id]["speeds"] = []
            speeds_dict[track_id]["centers"] = []
            speeds_dict[track_id]["frame_count"] = 0


def create_effective_botsort(reid_extractor: FastReIDFeatureExtractor = None,
                             with_reid: bool = True,
                             device: str = 'cuda:0',
                             appearance_thresh: float = 0.25,
                             match_thresh: float = 0.8,
                             track_high_thresh: float = 0.5,
                             track_low_thresh: float = 0.01,
                             new_track_thresh: float = 0.6,
                             track_buffer: int = 30,
                             frame_rate: float = 2.5) -> BotSort:
    """
    构建 BotSort 跟踪器实例，支持完全开启或关闭 FastReID 重识别。
    """
    # 初始化原生 BotSort (with_reid=False 防止调用原版错误的 ReidAutoBackend)
    tracker = BotSort(
        reid_weights=None,
        device=device,
        half=False,
        per_class=True,
        track_high_thresh=track_high_thresh,
        track_low_thresh=track_low_thresh,
        new_track_thresh=new_track_thresh,
        track_buffer=track_buffer,
        match_thresh=match_thresh,
        proximity_thresh=0.5,
        appearance_thresh=appearance_thresh,
        cmc_method="sof",
        frame_rate=frame_rate,
        fuse_first_associate=False,
        with_reid=False,
    )
    
    if with_reid and reid_extractor is not None:
        # 真正激活 ReID 逻辑，并绑定 FastReID 提取器
        tracker.with_reid = True
        tracker.model = reid_extractor
    else:
        # 彻底关闭 ReID 逻辑，退化为纯几何与运动学跟踪
        tracker.with_reid = False
        tracker.model = None

    return tracker


def resolve_yolo_weights(preferred: str = 'runs/train/exp6/weights/best.pt') -> str:
    candidates = [preferred, 'best.pt', 'best1.pt', 'best1_converted.pt', 'worm-egg.pt', 'yolov8n.pt']
    for cand in candidates:
        if cand and os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"未找到可用的 YOLO 权重文件，已尝试: {candidates}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="WormReIDTracker - 基于 FastReID 线虫权重的 BotSort 目标跟踪")
    parser.add_argument('--video-dir', type=str, default='video', help='输入视频目录')
    parser.add_argument('--video', type=str, default=None, help='指定单个视频文件进行测试')
    parser.add_argument('--yolo-weights', type=str, default=None, help='YOLO 检测模型权重 (默认自动查找 best1.pt/best.pt)')
    parser.add_argument('--with-reid', action='store_true', default=True, help='开启 FastReID 线虫重识别特征追踪 (默认开启)')
    parser.add_argument('--no-reid', dest='with_reid', action='store_false', help='彻底关闭 ReID，不加载 resnet50 权重，使用纯运动学跟踪')
    parser.add_argument('--save-video', '--save-vid', dest='save_video', action='store_true', default=True, help='保存带有标注轨迹的跟踪视频 (默认开启)')
    parser.add_argument('--no-save-video', '--no-save-vid', dest='save_video', action='store_false', help='不保存跟踪视频 (仅输出 txt 轨迹文件，大幅提升运行速度)')
    parser.add_argument('--reid-weights', type=str, default='resnet50_model_best.pt', help='FastReID 线虫特征权重')
    parser.add_argument('--reid-cfg', type=str, default='FastReID/configs/Worm/mgn_R50-ibn.yml', help='FastReID 配置文件')
    parser.add_argument('--output-dir', type=str, default='youtube-tracker-fastreid', help='跟踪结果保存目录')
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu', help='运算设备')
    parser.add_argument('--imgsz', type=int, default=640, help='YOLO 推理尺寸')
    parser.add_argument('--conf', type=float, default=0.25, help='YOLO 检测置信度阈值')
    parser.add_argument('--appearance-thresh', type=float, default=0.25, help='ReID 外观特征余弦距离门限')
    parser.add_argument('--estimate-speed', action='store_true', default=False, help='是否输出速度统计 CSV')
    parser.add_argument('--max-frames', type=int, default=None, help='最大处理帧数 (用于调试)')
    args = parser.parse_args()

    # 1. 自动选择检测模型权重
    yolo_weight_path = resolve_yolo_weights(args.yolo_weights)
    print(f"[*] 加载 YOLO 检测模型: {yolo_weight_path}")
    model = YOLO(yolo_weight_path)

    # 2. 构建 FastReID 提取器 (仅在启用 ReID 时加载权重)
    if args.with_reid:
        reid_extractor = FastReIDFeatureExtractor(
            weights_path=Path(args.reid_weights),
            config_path=Path(args.reid_cfg),
            device=args.device
        )
    else:
        reid_extractor = None
        print("[*] 已完全关闭 ReID 功能 (跳过加载 resnet50_model_best.pt)，将使用纯运动学 (IoU + 卡尔曼滤波) 跟踪。")

    class_names = model.model.names if hasattr(model.model, 'names') else model.names
    num_classes = len(class_names)
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(num_classes, 3), dtype='uint8')

    os.makedirs(args.output_dir, exist_ok=True)

    # 3. 收集待处理视频
    if args.video:
        video_files = [Path(args.video)]
    else:
        video_dir = Path(args.video_dir)
        video_files = [video_dir / f for f in os.listdir(video_dir) if f.endswith(('.avi', '.mp4', '.mkv'))]

    print(f"[*] 共发现 {len(video_files)} 个视频文件待处理。")

    for v_idx, video_path in enumerate(video_files, 1):
        video_name = video_path.stem
        video_output_dir = os.path.join(args.output_dir, video_name)
        os.makedirs(video_output_dir, exist_ok=True)

        fourcc, size, fps = get_video_cfg(str(video_path))
        video_output = cv2.VideoWriter(
            os.path.join(video_output_dir, f'{video_name}.avi'),
            fourcc, fps, size
        )

        txt_output_path = os.path.join(video_output_dir, f'{video_name}.txt')
        csv_output_path = os.path.join(video_output_dir, f'{video_name}_speed_centroids.csv')

        # 为每个视频初始化一个新的 BotSort 实例（重置轨迹编号与状态）
        tracker = create_effective_botsort(
            reid_extractor=reid_extractor,
            with_reid=args.with_reid,
            device=args.device,
            appearance_thresh=args.appearance_thresh,
            frame_rate=fps
        )

        speeds_dict = {}
        csv_file = None
        csv_writer = None
        if args.estimate_speed:
            csv_file = open(csv_output_path, 'w', newline='')
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(["Second", "Track_ID", "Speed(px/s)", "Centroid_X", "Centroid_Y"])

        print(f"\n[{v_idx}/{len(video_files)}] 开始跟踪视频: {video_path.name} (FPS: {fps}, 分辨率: {size})")

        with open(txt_output_path, 'w') as txt_file:
            frame_id = 1
            for result in model.predict(
                source=str(video_path),
                stream=True,
                imgsz=args.imgsz,
                conf=args.conf,
                save=False,
                verbose=False
            ):
                image_plot = result.orig_img.copy()
                mot_input = transform_mot(result)

                try:
                    # 此处 tracker.update 会自动调用 reid_extractor.get_features 提取真实的 FastReID 特征
                    tracks = tracker.update(mot_input, image_plot)
                except Exception as e:
                    # 容错跳过异常帧
                    tracks = []

                # 绘制检测框与类别信息
                if result.boxes is not None:
                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy.cpu().detach().numpy().astype(int)[0]
                        cls = int(box.cls.cpu().detach().numpy()[0])
                        label = f"{class_names[cls]}"
                        color = (0, 0, 255) if label == 'worm' else (tuple(int(c) for c in colors[cls]) if 0 <= cls < num_classes else (255, 0, 0))
                        cv2.rectangle(image_plot, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(image_plot, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                # 写入 MOT 格式 TXT 轨迹文件，并在画面上标注 Track ID
                for track in tracks:
                    bbox = track[:4]
                    track_id = int(track[4])
                    txt_file.write(
                        f'{frame_id},{track_id},{bbox[0]:.2f},{bbox[1]:.2f},'
                        f'{(bbox[2] - bbox[0]):.2f},{(bbox[3] - bbox[1]):.2f},-1,-1,-1\n'
                    )
                    # 在画面上标出 Track ID
                    cv2.putText(
                        image_plot,
                        f"ID: {track_id}",
                        (int(bbox[0]), int(bbox[1]) - 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                if args.estimate_speed and csv_writer is not None:
                    estimate_speed(tracks, fps, frame_id, speeds_dict, csv_writer)
                    save_average_speed(speeds_dict, frame_id, fps, csv_writer)

                image_plot = counting(image_plot, result, class_names, colors)
                video_output.write(image_plot)

                if frame_id % 500 == 0:
                    print(f"  -> 已处理 {frame_id} 帧...")

                if args.max_frames and frame_id >= args.max_frames:
                    print(f"  -> 达到最大指定帧数 {args.max_frames}，提前结束当前视频测试。")
                    break

                frame_id += 1

        video_output.release()
        if csv_file:
            csv_file.close()

        print(f"[√] 视频 {video_path.name} 处理完毕！结果保存在: {video_output_dir}")

    print(f"\n==========================================")
    print(f"[√] 所有视频跟踪完成！输出保存在: {args.output_dir}")


if __name__ == '__main__':
    main()
