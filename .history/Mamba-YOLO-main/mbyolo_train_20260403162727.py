from ultralytics import YOLO
import argparse
import os

ROOT = os.path.abspath('.') + "/"


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='/root/datasets/NEU-DET-YOLO/neu-det.yaml', help='dataset.yaml path')
    parser.add_argument('--config', type=str, default=ROOT + 'ultralytics/cfg/models/mamba-yolo/Mamba-YOLO-T.yaml', help='model path(s)')
    parser.add_argument('--batch_size', type=int, default=8, help='batch size')
    parser.add_argument('--weights', type=str, default='', help='trained weights path for val') # [新增]
    parser.add_argument('--imgsz', '--img', '--img-size', type=int, default=640, help='inference size (pixels)')
    parser.add_argument('--task', default='train', help='train, val, test, speed or study')
    parser.add_argument('--device', default='0', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--workers', type=int, default=2, help='max dataloader workers (per RANK in DDP mode)')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--optimizer', default='SGD', help='SGD, Adam, AdamW')
    parser.add_argument('--amp', action='store_true', help='open amp')
    parser.add_argument('--project', default=ROOT + 'output_dir/mscoco', help='save to project/name')
    parser.add_argument('--name', default='mambayolo', help='save to project/name')
    parser.add_argument('--half', action='store_true', help='use FP16 half-precision inference')
    parser.add_argument('--dnn', action='store_true', help='use OpenCV DNN for ONNX inference')
    opt = parser.parse_args()
    return opt


if __name__ == '__main__':
    opt = parse_opt()
    task = opt.task
    args = {
    "data": opt.data,  # 改这里
    "epochs": opt.epochs,
    "workers": opt.workers,
    "batch": opt.batch_size,
    "optimizer": opt.optimizer,
    "device": opt.device,
    "amp": opt.amp,
    "project": os.path.join(ROOT, opt.project),  # 改这里
    "name": opt.name,
}
    # model_conf = os.path.join(ROOT, opt.config)
    # task_type = {
    #     "train": YOLO(model_conf).train(**args),
    #     "val": YOLO(model_conf).val(**args),
    #     # "test": YOLO(model_conf).test(**args),
    # }
    # task_type.get(task)
    
    # [新增] 自动确定验证权重路径
    if not opt.weights:
        opt.weights = os.path.join(os.path.join(ROOT, opt.project), opt.name, 'weights', 'best.pt')

    model_conf = os.path.join(ROOT, opt.config)
    
    # [修改] val 改为加载 weights
    task_type = {
        "train": YOLO(model_conf).train(**args),
        "val": YOLO(opt.weights).val(**args),
    }
    task_type.get(task)