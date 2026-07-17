import argparse
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / 'configs' / 'yolov8_s_syncbn_fast_8xb16-500e_coco.py'
DEFAULT_CHECKPOINT = REPO_ROOT / 'weights' / 'best_coco_bbox_mAP_epoch_265.pth'


def parse_args():
    parser = argparse.ArgumentParser(description='Guardrail damage inference demo')
    parser.add_argument('--input', required=True, help='Image path')
    parser.add_argument('--output-dir', default=str(REPO_ROOT / 'runs'), help='Output directory')
    parser.add_argument('--score-thr', type=float, default=0.15, help='Score threshold')
    parser.add_argument('--device', default='cuda:0', help='Inference device')
    parser.add_argument(
        '--mmyolo-root',
        default=os.environ.get('MMYOLO_ROOT'),
        help='MMYOLO project root. Can also be provided with the MMYOLO_ROOT environment variable.')
    parser.add_argument(
        '--config',
        default=str(DEFAULT_CONFIG),
        help='Model config path')
    parser.add_argument(
        '--checkpoint',
        default=str(DEFAULT_CHECKPOINT),
        help='Model checkpoint path')
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.mmyolo_root:
        raise SystemExit(
            'Please provide --mmyolo-root or set the MMYOLO_ROOT environment variable '
            'to your local MMYOLO project path.')

    mmyolo_root = str(Path(args.mmyolo_root).resolve())
    if mmyolo_root not in sys.path:
        sys.path.insert(0, mmyolo_root)

    import mmcv
    from mmengine.config import Config
    from mmengine.logging import print_log
    from mmengine.utils import path
    from mmdet.apis import inference_detector, init_detector
    from mmyolo.registry import VISUALIZERS
    from mmyolo.utils import register_all_modules

    register_all_modules()

    config = Config.fromfile(str(Path(args.config).resolve()))
    if 'init_cfg' in config.model.backbone:
        config.model.backbone.init_cfg = None

    model = init_detector(
        config,
        str(Path(args.checkpoint).resolve()),
        device=args.device,
        cfg_options={})
    path.mkdir_or_exist(args.output_dir)

    visualizer = VISUALIZERS.build(model.cfg.visualizer)
    visualizer.dataset_meta = model.dataset_meta

    input_path = str(Path(args.input).resolve())
    result = inference_detector(model, input_path)
    image = mmcv.imread(input_path)
    image = mmcv.imconvert(image, 'bgr', 'rgb')
    filename = os.path.basename(input_path)
    out_file = os.path.join(args.output_dir, filename)

    visualizer.add_datasample(
        filename,
        image,
        data_sample=result,
        draw_gt=False,
        show=False,
        wait_time=0,
        out_file=out_file,
        pred_score_thr=args.score_thr)

    print_log(f'Result saved to {os.path.abspath(out_file)}')


if __name__ == '__main__':
    main()
