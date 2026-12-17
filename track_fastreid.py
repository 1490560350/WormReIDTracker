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

# Add FastReID to sys.path for config and model imports
PROJECT_ROOT = Path(__file__).resolve().parent
FASTREID_ROOT = PROJECT_ROOT / 'FastReID'
if str(FASTREID_ROOT) not in sys.path:
    sys.path.insert(0, str(FASTREID_ROOT))

from fastreid.config import get_cfg
from fastreid.modeling import build_model
from fastreid.utils.checkpoint import Checkpointer


class FastReIDFeatureExtractor:
    """FastReID MGN-R50-ibn feature extractor adapter for BoxMOT's get_features(xyxys, img) interface."""
    def __init__(self, weights_path: Path, config_path: Path, device: str = 'cuda:0',
                 preprocess: str = 'opencv', cuda_graphs: bool = True):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        if preprocess not in ('opencv', 'cuda'):
            raise ValueError(f"Unknown ReID preprocess method: {preprocess}")
        if preprocess == 'cuda' and self.device.type != 'cuda':
            raise ValueError("CUDA preprocessing requires a CUDA device; use opencv instead.")
        self.preprocess = preprocess
        self.cuda_graphs = cuda_graphs and self.device.type == 'cuda'
        self._cuda_graph_cache = {}
        
        cfg = get_cfg()
        cfg.merge_from_file(str(config_path))
        cfg.MODEL.WEIGHTS = str(weights_path)
        cfg.MODEL.BACKBONE.PRETRAIN = False
        cfg.MODEL.DEVICE = str(self.device)
        
        self.input_size = cfg.INPUT.SIZE_TEST  # [100, 150] -> (H, W)
        
        print(f"[*] Loading FastReID model from {weights_path}...")
        self.model = build_model(cfg)
        self.model.eval()
        Checkpointer(self.model).load(str(weights_path))
        self.model.to(self.device)
        print(f"[+] FastReID model loaded (device: {self.device}, input: {self.input_size[0]}x{self.input_size[1]})")

    @staticmethod
    def _cubic_axis(starts, ends, output_size):
        """OpenCV INTER_CUBIC coordinates with replicated crop boundaries."""
        positions = (torch.arange(output_size, device=starts.device) + 0.5)
        positions = positions[None, :] * ((ends - starts).float()[:, None] / output_size) - 0.5
        lower = positions.floor()
        fraction = positions - lower
        coefficient = -0.75
        first = coefficient * fraction * (1 - fraction).square()
        second = (coefficient + 2) * fraction.pow(3) - (coefficient + 3) * fraction.square() + 1
        remaining = 1 - fraction
        third = (coefficient + 2) * remaining.pow(3) - (coefficient + 3) * remaining.square() + 1
        weights = torch.stack((first, second, third, 1 - first - second - third), dim=-1)
        indices = lower.long()[..., None] + torch.arange(-1, 3, device=starts.device)
        indices = indices.clamp_min(0).minimum((ends - starts - 1)[:, None, None])
        return indices + starts[:, None, None], weights

    def _preprocess(self, xyxys, img, method):
        height, width = img.shape[:2]
        bounds = np.rint(np.asarray(xyxys)[:, :4]).astype(np.int64)
        bounds[:, 0] = bounds[:, 0].clip(0, width - 1)
        bounds[:, 1] = bounds[:, 1].clip(0, height - 1)
        bounds[:, 2] = np.maximum(bounds[:, 0] + 1, bounds[:, 2].clip(max=width))
        bounds[:, 3] = np.maximum(bounds[:, 1] + 1, bounds[:, 3].clip(max=height))
        target_height, target_width = self.input_size
        if method == 'opencv':
            # Upload uint8 in a single batch, then convert to float on the target device.
            crops = np.empty((len(bounds), target_height, target_width, 3), dtype=img.dtype)
            for index, (x1, y1, x2, y2) in enumerate(bounds):
                crop = cv2.resize(img[y1:y2, x1:x2], (target_width, target_height),
                                  interpolation=cv2.INTER_CUBIC)
                cv2.cvtColor(crop, cv2.COLOR_BGR2RGB, dst=crops[index])
            return torch.from_numpy(crops).to(self.device).permute(0, 3, 1, 2).float().contiguous()

        if method != 'cuda' or self.device.type != 'cuda':
            raise ValueError("CUDA preprocessing requires a CUDA device.")
        if img.dtype != np.uint8:
            raise ValueError("CUDA preprocessing requires uint8 images; use opencv otherwise.")
        image = torch.from_numpy(np.ascontiguousarray(img)).to(self.device).reshape(-1, 3)
        bounds = torch.from_numpy(bounds).to(self.device)
        batches = []
        # Bound temporary cubic interpolation storage when a frame has many detections.
        for chunk in bounds.split(32):
            xs, x_weights = self._cubic_axis(chunk[:, 0], chunk[:, 2], target_width)
            ys, y_weights = self._cubic_axis(chunk[:, 1], chunk[:, 3], target_height)
            pixels = image[ys[:, :, :, None, None] * width + xs[:, None, None, :, :]].float()
            horizontal = (pixels * x_weights[:, None, None, :, :, None]).sum(dim=4)
            resized = (horizontal * y_weights[:, :, :, None, None]).sum(dim=2)
            # Match the original uint8 resize before the model's pixel normalization.
            batches.append(resized.round_().clamp_(0, 255))
        return torch.cat(batches).flip(-1).permute(0, 3, 1, 2).contiguous()

    def clear_cuda_graph_cache(self):
        """Release captured buffers before processing a different video."""
        self._cuda_graph_cache.clear()

    def _forward_features(self, batch):
        use_graph = self.cuda_graphs and batch.device.type == 'cuda' and not self.model.training
        key = (tuple(batch.shape), batch.dtype, batch.device)
        if use_graph and key not in self._cuda_graph_cache and len(self._cuda_graph_cache) < 8:
            # Keep each actual batch shape so convolution algorithms and FP32 inputs match eager inference.
            expected = torch.nn.functional.normalize(self.model({'images': batch.clone()}), p=2, dim=-1)
            with torch.cuda.device(batch.device):
                stream = torch.cuda.Stream(device=batch.device)
                stream.wait_stream(torch.cuda.current_stream(batch.device))
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self.model({'images': batch.clone()})
                torch.cuda.current_stream(batch.device).wait_stream(stream)
                static_input = torch.empty_like(batch)
                static_input.copy_(batch)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    features = self.model({'images': static_input})
                    static_features = torch.nn.functional.normalize(features, p=2, dim=-1)
                static_input.copy_(batch)
                graph.replay()
                if torch.equal(static_features, expected):
                    self._cuda_graph_cache[key] = (graph, static_input, static_features)
                else:
                    # A backend that changes the captured numerics keeps using eager inference.
                    self._cuda_graph_cache[key] = None
                    return expected

        cached = self._cuda_graph_cache.get(key) if use_graph else None
        if cached is None:
            return torch.nn.functional.normalize(self.model({'images': batch}), p=2, dim=-1)
        graph, static_input, static_features = cached
        # FastReID normalizes images in place, so restore the entire input before every replay.
        static_input.copy_(batch)
        graph.replay()
        return static_features

    @torch.no_grad()
    def get_features(self, xyxys: np.ndarray, img: np.ndarray) -> np.ndarray:
        """Extract L2-normalized 2048-d ReID embeddings for BGR image crops."""
        if xyxys is None or len(xyxys) == 0:
            return np.empty((0, 2048), dtype=np.float32)

        batch = self._preprocess(xyxys, img, self.preprocess)
        features = self._forward_features(batch)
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
    data = result.boxes.data
    if isinstance(data, torch.Tensor):
        data = data.detach().cpu().numpy()
    # The optional track ID occupies column 4 in tracked Ultralytics results.
    return np.asarray(data[:, [0, 1, 2, 3, data.shape[1] - 2, data.shape[1] - 1]],
                      dtype=np.float32).copy()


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
                             track_buffer: int = 100,
                             frame_rate: float = 2.5) -> BotSort:
    """Create a BotSort tracker with optional FastReID feature extraction."""
    # Initialize with with_reid=False to bypass BoxMOT's default ReidAutoBackend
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
        tracker.with_reid = True
        tracker.model = reid_extractor
    else:
        tracker.with_reid = False
        tracker.model = None

    return tracker


def resolve_yolo_weights(preferred: str = 'runs/train/exp6/weights/best.pt') -> str:
    candidates = [preferred, 'best.pt', 'best1.pt', 'best1_converted.pt', 'worm-egg.pt', 'yolov8n.pt']
    for cand in candidates:
        if cand and os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"No available YOLO weights found; tried: {candidates}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="WormReIDTracker - BotSort tracking with FastReID")
    parser.add_argument('--video-dir', type=str, default='video', help='Input video directory')
    parser.add_argument('--video', type=str, default=None, help='Single video file path')
    parser.add_argument('--yolo-weights', type=str, default=None, help='YOLO weights path (auto-resolved if omitted)')
    parser.add_argument('--with-reid', action='store_true', default=True, help='Enable FastReID appearance tracking (default)')
    parser.add_argument('--no-reid', dest='with_reid', action='store_false', help='Disable ReID and use motion-only tracking')
    parser.add_argument('--save-video', '--save-vid', dest='save_video', action='store_true', default=True, help='Save annotated tracking video (default)')
    parser.add_argument('--no-save-video', '--no-save-vid', dest='save_video', action='store_false', help='Skip saving video and output txt only')
    parser.add_argument('--reid-weights', type=str, default='resnet50_model_best.pt', help='FastReID weights path')
    parser.add_argument('--reid-cfg', type=str, default='FastReID/configs/Worm/mgn_R50-ibn.yml', help='FastReID config path')
    parser.add_argument('--reid-preprocess', choices=('opencv', 'cuda'), default='opencv',
                        help='ReID crop/resize backend (cuda requires a CUDA device)')
    parser.add_argument('--no-reid-cuda-graphs', action='store_true',
                        help='Disable ReID CUDA Graph replay and use eager FP32 inference')
    parser.add_argument('--output-dir', type=str, default='youtube-tracker-fastreid', help='Output directory')
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu', help='Compute device')
    parser.add_argument('--imgsz', type=int, default=1024, help='YOLO inference image size')
    parser.add_argument('--conf', type=float, default=0.25, help='YOLO confidence threshold')
    parser.add_argument('--appearance-thresh', type=float, default=0.25, help='ReID cosine distance threshold')
    parser.add_argument('--estimate-speed', action='store_true', default=False, help='Export speed statistics CSV')
    parser.add_argument('--max-frames', type=int, default=None, help='Max frames per video (for debugging)')
    args = parser.parse_args()

    # 1. Resolve YOLO detector weights
    yolo_weight_path = resolve_yolo_weights(args.yolo_weights)
    print(f"[*] Loading YOLO detector: {yolo_weight_path}")
    model = YOLO(yolo_weight_path)

    # 2. Initialize FastReID extractor only when ReID is enabled
    if args.with_reid:
        reid_extractor = FastReIDFeatureExtractor(
            weights_path=Path(args.reid_weights),
            config_path=Path(args.reid_cfg),
            device=args.device,
            preprocess=args.reid_preprocess,
            cuda_graphs=not args.no_reid_cuda_graphs
        )
    else:
        reid_extractor = None
        print("[*] ReID disabled (skipping resnet50_model_best.pt); using motion-only tracking (IoU + Kalman).")

    class_names = model.model.names if hasattr(model.model, 'names') else model.names
    num_classes = len(class_names)
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(num_classes, 3), dtype='uint8')

    os.makedirs(args.output_dir, exist_ok=True)

    # 3. Collect input videos
    if args.video:
        video_files = [Path(args.video)]
    else:
        video_dir = Path(args.video_dir)
        video_files = [video_dir / f for f in os.listdir(video_dir) if f.endswith(('.avi', '.mp4', '.mkv'))]

    print(f"[*] Found {len(video_files)} video(s) to process.")

    for v_idx, video_path in enumerate(video_files, 1):
        video_name = video_path.stem
        video_output_dir = os.path.join(args.output_dir, video_name)
        os.makedirs(video_output_dir, exist_ok=True)

        fourcc, size, fps = get_video_cfg(str(video_path))
        video_output = None
        if args.save_video:
            video_output = cv2.VideoWriter(
                os.path.join(video_output_dir, f'{video_name}.avi'),
                fourcc, fps, size
            )

        txt_output_path = os.path.join(video_output_dir, f'{video_name}.txt')
        csv_output_path = os.path.join(video_output_dir, f'{video_name}_speed_centroids.csv')

        # Initialize a fresh BotSort instance per video
        tracker = create_effective_botsort(
            reid_extractor=reid_extractor,
            with_reid=args.with_reid,
            device=args.device,
            appearance_thresh=args.appearance_thresh,
            frame_rate=fps
        )
        if reid_extractor is not None:
            reid_extractor.clear_cuda_graph_cache()

        speeds_dict = {}
        csv_file = None
        csv_writer = None
        if args.estimate_speed:
            csv_file = open(csv_output_path, 'w', newline='')
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(["Second", "Track_ID", "Speed(px/s)", "Centroid_X", "Centroid_Y"])

        print(f"\n[{v_idx}/{len(video_files)}] Tracking: {video_path.name} (FPS: {fps}, Size: {size}, Save video: {args.save_video})")

        with open(txt_output_path, 'w') as txt_file:
            frame_id = 1
            for result in model.predict(
                source=str(video_path),
                stream=True,
                imgsz=args.imgsz,
                conf=args.conf,
                device=args.device,
                save=False,
                verbose=False
            ):
                image_raw = result.orig_img
                image_plot = image_raw.copy() if args.save_video else None
                mot_input = transform_mot(result)

                try:
                    tracks = tracker.update(mot_input, image_raw)
                except Exception as e:
                    tracks = []

                # Draw detection boxes and labels only when saving video
                if args.save_video and image_plot is not None and result.boxes is not None:
                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy.cpu().detach().numpy().astype(int)[0]
                        cls = int(box.cls.cpu().detach().numpy()[0])
                        label = f"{class_names[cls]}"
                        color = (0, 0, 255) if label == 'worm' else (tuple(int(c) for c in colors[cls]) if 0 <= cls < num_classes else (255, 0, 0))
                        cv2.rectangle(image_plot, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(image_plot, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                # Write MOT-format tracks and optionally draw track IDs
                for track in tracks:
                    bbox = track[:4]
                    track_id = int(track[4])
                    txt_file.write(
                        f'{frame_id},{track_id},{bbox[0]:.2f},{bbox[1]:.2f},'
                        f'{(bbox[2] - bbox[0]):.2f},{(bbox[3] - bbox[1]):.2f},-1,-1,-1\n'
                    )
                    if args.save_video and image_plot is not None:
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

                if args.save_video and video_output is not None and image_plot is not None:
                    image_plot = counting(image_plot, result, class_names, colors)
                    video_output.write(image_plot)

                if frame_id % 500 == 0:
                    print(f"  -> Processed {frame_id} frames...")

                if args.max_frames and frame_id >= args.max_frames:
                    print(f"  -> Reached max_frames ({args.max_frames}); stopping early.")
                    break

                frame_id += 1

        if video_output is not None:
            video_output.release()
        if csv_file:
            csv_file.close()

        if args.save_video:
            print(f"[+] Done: {video_path.name} -> {video_output_dir} (video + txt)")
        else:
            print(f"[+] Done: {video_path.name} -> {video_output_dir} (txt only)")

    print(f"\n==========================================")
    print(f"[+] All videos finished! Output saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
