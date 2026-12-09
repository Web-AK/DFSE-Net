#!/usr/bin/python3
# coding = gbk

from tqdm.auto import tqdm
import torch.optim as optim
from loss.Edge_loss import edgeSCE_loss
from components.metric_new_crop import *
from datetime import datetime
from copy import deepcopy
import torch
import os
import sys
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from components.utils_all_edge_copy_paste_final_2_img_path import get_loaders, make_dir
from components.cal_mean_std import Calculate_mean_std
import cv2
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from PIL import Image
from utilts import *
from torch.autograd import Variable
import math

# Hyperparameters setting
choose_model = 'DFSE'   ##choose model in [ACM, ALC, MLCL, RDIAN, DNA, GGL, UIU....]
model_func = access_model(choose_model)
choose_dataset = 'SIRST3' 
choose_dataset_type = 'masks_coarse' ## [masks_coarse, masks_centroid]

LEARNING_RATE = 1e-3 #default: 1e-3;    When the choose_model = 'GGL', "LEARNING_RATE = 5e-4" can be considered to obtain relatively more stable training.
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN_BATCH_SIZE = 16   #default: 16
TEST_BATCH_SIZE = 1
TEST_PATCH_BATCH_SIZE = 16
NUM_EPOCHS = 1000     #default: 1000
num_start_test_epochs = 100  #default: 100
NUM_WORKERS = 4
PATCH_SIZE = 256
PATCH_SIZE_test = 1024
CP_PROBABILITY = 0.5
clear_epoch_gap = 5
PIN_MEMORY = True
LOAD_MODEL = False
fixed_length = 120
thresh_Tb = 0.5
thresh_k = 0.5
degen = 0.97

MODEL_NAME = choose_model + '__' + choose_dataset + '__' + choose_dataset_type + '__' + str(datetime.now().strftime('%Y-%m-%d_%H-%M-%S'))


input_path = os.path.join(root_path,'dataset',choose_dataset)
demo_train_input_path = os.path.join(input_path,MODEL_NAME)

TRAIN_IMG_DIR = os.path.join('your_own_dirs', 'work_dirs',MODEL_NAME,'train/choose/img')
TRAIN_MASK_DIR = os.path.join('your_own_dirs', 'work_dirs',MODEL_NAME,'train/choose/mask')
train_points_dir = os.path.join('your_own_dirs', 'work_dirs',MODEL_NAME,'train/choose/points')
TEMP_MASK_DIR = os.path.join('your_own_dirs', 'work_dirs',MODEL_NAME)
VAL_IMG_DIR = input_path + "/val/img"
VAL_MASK_DIR = input_path + "/val/mask"

nc_img_dir =  os.path.join('your_own_dirs', 'work_dirs',MODEL_NAME,'train/no_choose/img')
nc_mask_dir =  os.path.join('your_own_dirs', 'work_dirs',MODEL_NAME,'train/no_choose/mask_pred')
nc_points_dir = os.path.join('your_own_dirs', 'work_dirs',MODEL_NAME,'train/no_choose/points')

num_images = len(os.listdir(VAL_MASK_DIR))

origin_dir = input_path + "/origin"
origin_img_dir = input_path + "/origin/img"
origin_points_dir = os.path.join(input_path,'origin',choose_dataset_type)
buffer_pred_fre = {}
def PadImg(image, times=32):
    h, w, c = image.shape
    pad_height = math.ceil(h / times) * times - h
    pad_width = math.ceil(w / times) * times - w
    image = np.pad(image, ((0, pad_height), (0, pad_width), (0, 0)), mode='constant')
    return image

def test_pred(img, net, batch_size = TEST_PATCH_BATCH_SIZE, choose_model = choose_model):
    b, c, h, w = img.shape
    patch_size = PATCH_SIZE_test
    stride = PATCH_SIZE_test

    if h > patch_size and w > patch_size:
        img_unfold = F.unfold(img, kernel_size=patch_size, stride=stride)
        img_unfold = img_unfold.reshape(b, c, patch_size, patch_size, -1).permute(0, 4, 1, 2, 3)
        patch_num = img_unfold.size(1)

        preds_list = []
        for i in range(0, patch_num, batch_size):
            end = min(i + batch_size, patch_num)
            batch_patches = img_unfold[:, i:end, :, :, :].reshape(-1, c, patch_size, patch_size)
            batch_patches = Variable(batch_patches.float())
            batch_preds = net.forward(batch_patches)
            if choose_model == 'DNA':
                preds_list.append(batch_preds[-1])
            elif choose_model == 'UIU':
                preds_list.append(batch_preds[0])
            else:
                preds_list.append(batch_preds)

        preds_unfold = torch.cat(preds_list, dim=0).permute(1, 2, 3, 0)
        preds_unfold = preds_unfold.reshape(b, -1, patch_num)
        preds = F.fold(preds_unfold, kernel_size=patch_size, stride=stride, output_size=(h, w))
    else:
        preds = net.forward(img)
        if choose_model == 'DNA':
            preds = preds[-1]
        elif choose_model == 'UIU':
            preds = preds[0]
        else:
            pass
    return preds

class SirstDataset_test(Dataset):
    def __init__(self, image_dir, img_name_list, transform=None, mode='None'):
        self.image_dir = image_dir
        self.transform = transform
        self.image_list = img_name_list
        self.mode = mode

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, index):
        img_path = os.path.join(self.image_dir, self.image_list[index])
        image = np.array(Image.open(img_path).convert("RGB"))
        h, w, _ = image.shape
        if (self.mode == 'test'):
            times = 32
            h, w, c = image.shape
            pad_height = math.ceil(h / times) * times - h
            pad_width = math.ceil(w / times) * times - w
            image = np.pad(image, ((0, pad_height), (0, pad_width), (0, 0)), mode='constant')
            if self.transform is not None:
                augmentations = self.transform(image=image)
                image = augmentations["image"]
            return image, self.image_list[index], h, w

        else:
            print("mode输入的格式不对")
            sys.exit(0)

def main():
    global buffer_pred_fre
    cal_mean, cal_std = Calculate_mean_std(origin_img_dir)

    def val_fn(loader, model, loss_fn, epoch):
        model.eval()
        loop = tqdm(loader, ncols=fixed_length)
        iou_metric.reset()
        nIoU_metric.reset()
        FA_PD_metric.reset()
        eval_losses = []
        with torch.no_grad():
            for batch_idx, (x, y, h, w) in enumerate(loop):
                x = x.to(device=DEVICE).clone().detach()
                y = y.unsqueeze(1).to(device=DEVICE).clone().detach()
                preds_no_sigmoid = test_pred(x, model)
                preds_no_sigmoid = preds_no_sigmoid[0, :, :h, :w]
                y = y[0, :, :h, :w]
                eval_losses = 0
                preds = torch.sigmoid(preds_no_sigmoid)
                iou_metric.update(preds, y)
                nIoU_metric.update(preds, y)
                FA_PD_metric.update(preds, y)
                _, IoU = iou_metric.get()
                _, nIoU = nIoU_metric.get()
                FA, PD = FA_PD_metric.get(num_images)
                loop.set_description(f"test epoch is：{epoch + 1} ")
                loop.set_postfix(IoU=IoU.item(), nIoU=nIoU.item())
        return IoU, nIoU, np.mean(eval_losses), FA, PD

    train_transform = A.Compose(
        [
            A.SomeOf([
                A.VerticalFlip(p=0.5),
                A.HorizontalFlip(p=0.5),
                A.Transpose(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Rotate(limit=45, p=0.3),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0, rotate_limit=0, p=0.5),
                A.ShiftScaleRotate(shift_limit=0, scale_limit=0.2, rotate_limit=0, p=0.5),
                A.NoOp(),
            ], 3, p=0.5),
            A.Normalize(
                mean=cal_mean,
                std=cal_std,
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
    )
    val_transforms = A.Compose(
        [
            A.Normalize(
                mean=cal_mean,
                std=cal_std,
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
    )

    test_transforms = A.Compose(
        [
            A.Normalize(
                mean=cal_mean,
                std=cal_std,
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ],
    )

    if choose_model == 'DNA' or choose_model == 'UIU':
        model = model_func(mode='train').to(DEVICE)
    else:
        model = model_func().to(DEVICE)
    model_ema = deepcopy(model)
    model_ema.eval()
    for param in model_ema.parameters():
        param.requires_grad = False

    loss_fn = edgeSCE_loss
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[200, 300], gamma=0.1)
    iou_metric = SigmoidMetric()
    nIoU_metric = SamplewiseSigmoidMetric(1, score_thresh=0.5)
    FA_PD_metric = PD_FA_2(1)

    scaler = torch.cuda.amp.GradScaler()

    num_epoch = []
    num_train_loss = []

    save_model_file_path = os.path.join('your_own_dirs', 'work_dirs', MODEL_NAME)
    make_dir(save_model_file_path)
    save_file_name = os.path.join(save_model_file_path, MODEL_NAME + '.txt')

    save_file = open(save_file_name, 'a')
    start_epoch = 0
    RESUME = False
    if RESUME:
        path_checkpoint = "./work_dirs/"
        checkpoint = torch.load(path_checkpoint)
        model.load_state_dict(checkpoint['state_dict'])
        start_epoch = checkpoint['epoch']
        optimizer.load_state_dict(checkpoint['optimizer'])

    save_file.write(
        '\n---------------------------------------start--------------------------------------------------\n')
    save_file.write(datetime.now().strftime("%Y-%m-%d, %H:%M:%S\n"))

    if choose_dataset_type == 'masks_coarse' or choose_dataset_type == 'masks_centroid':
        PKEIPG(choose_dataset, origin_img_dir, origin_points_dir, TRAIN_IMG_DIR, TRAIN_MASK_DIR, train_points_dir,
                                    nc_img_dir,nc_mask_dir, nc_points_dir)
    else:
        pass

    for epoch in range(start_epoch, NUM_EPOCHS):
        print('Current epoch {}'.format(epoch+1))

        if choose_dataset_type == 'masks_coarse' or choose_dataset_type == 'masks_centroid':
            train_ds = SirstDataset_test(
                image_dir=TRAIN_IMG_DIR,
                img_name_list=os.listdir(TRAIN_IMG_DIR),
                transform=test_transforms,
                mode='test'
            )

            train_loader_label_update = DataLoader(
                train_ds,
                batch_size=TEST_BATCH_SIZE,
                num_workers=NUM_WORKERS,
                pin_memory=PIN_MEMORY,
                shuffle=False,
            )
            '''
            TKGLU
            '''
            if (epoch+1 > 75):
                model.eval()
                if (epoch+1) % clear_epoch_gap != 0:
                    if len(buffer_pred_fre) == 0:
                        for idx, (img, name, h, w) in tqdm(enumerate(train_loader_label_update)):
                            buffer_pred_fre[name[0]] = []
                    for idx, (img, name, h, w) in tqdm(enumerate(train_loader_label_update)):
                        img = img.to(device=DEVICE)
                        with torch.no_grad():
                            output_1 = test_pred(img, model_ema)
                            output_1 = output_1[:, :, :h, :w]
                            output_1 = torch.sigmoid(output_1)
                            output_1 = output_1.cpu().data.numpy()

                        for i in range(output_1.shape[0]):
                            pred_1 = output_1[i]
                            pred_1 = pred_1[0]
                            pred_1 = np.array(pred_1, dtype='float32')
                            pred = pred_1
                        buffer_pred_fre[name[0]].append(pred)
                    print('完成第{}次预测缓存'.format(int((epoch+1) % clear_epoch_gap)))
                else:
                    print("开始标签的自更新--------")
                    for idx, (img, name, h, w) in tqdm(enumerate(train_loader_label_update)):
                        img = img.to(device=DEVICE)
                        with torch.no_grad():
                            output_1 = test_pred(img, model_ema)
                            output_1 = output_1[:, :, :h, :w]
                            output_1 = torch.sigmoid(output_1)
                            output_1 = output_1.cpu().data.numpy()

                        for i in range(output_1.shape[0]):
                            pred_1 = output_1[i]
                            pred_1 = pred_1[0]
                            pred_1 = np.array(pred_1, dtype='float32')
                            pred = pred_1
                        buffer_pred_fre[name[0]].append(pred)
                    print('完成第5次预测缓存，即将开始标签更新')
                    for idx, (img, name, h, w) in tqdm(enumerate(train_loader_label_update)):
                        current_pred = (1 / 15) * buffer_pred_fre[name[0]][0] + (2 / 15) * buffer_pred_fre[name[0]][
                            1] + (3 / 15) * buffer_pred_fre[name[0]][2] + (4 / 15) * buffer_pred_fre[name[0]][3] + (
                                                   5 / 15) * buffer_pred_fre[name[0]][4]
                        mask_label_in_path = os.path.join(TRAIN_MASK_DIR, name[0])  # 找到单点监督的掩码信息
                        prev_label = cv2.imread(mask_label_in_path, cv2.IMREAD_GRAYSCALE) / 255  # 读取当前监督中使用的伪掩码
                        current_binary_pred = update_gt_update_degen_corr(current_pred, prev_label, thresh_Tb, thresh_k,
                                                                          [h, w], degen=degen)  # degen是衰退因子
                        current_binary_pred = current_binary_pred * 255
                        cv2.imwrite(os.path.join(TRAIN_MASK_DIR, name[0]), current_binary_pred)
                    buffer_pred_fre = {}

            else:
                pass

            train_loader, val_loader = get_loaders(
                TRAIN_IMG_DIR,
                TRAIN_MASK_DIR,
                VAL_IMG_DIR,
                VAL_MASK_DIR,
                PATCH_SIZE,
                TRAIN_BATCH_SIZE,
                TEST_BATCH_SIZE,
                train_transform,
                val_transforms,
                NUM_WORKERS,
                PIN_MEMORY,
            )

        else:
            print("choose_dataset_type赋予的值不对，应该为masks_coarse或masks_centroid")
            sys.exit(0)

        model.train()
        iou_metric.reset()
        nIoU_metric.reset()
        train_losses = []

        tbar = tqdm(train_loader, ncols=fixed_length)
        for batch_idx, (data, targets, edge) in enumerate(tbar):
            data = data.to(device=DEVICE).clone().detach()
            targets = targets.unsqueeze(1).to(device=DEVICE).clone().detach()
            edge = edge.to(device=DEVICE).clone().detach()

            if choose_model == 'DNA':
                with torch.cuda.amp.autocast():
                    predictions_no_sigmoid = model(data)
                    loss_0 = loss_fn(predictions_no_sigmoid[0], targets, edge)
                    loss_1 = loss_fn(predictions_no_sigmoid[1], targets, edge)
                    loss_2 = loss_fn(predictions_no_sigmoid[2], targets, edge)
                    loss_3 = loss_fn(predictions_no_sigmoid[3], targets, edge)
                    loss = torch.mean(loss_0 + loss_1 + loss_2 + loss_3)
                predictions = torch.sigmoid(predictions_no_sigmoid[-1])

            elif choose_model == 'UIU':
                with torch.cuda.amp.autocast():
                    predictions_no_sigmoid = model(data)
                    loss_0 = loss_fn(predictions_no_sigmoid[0], targets, edge)
                    loss_1 = loss_fn(predictions_no_sigmoid[1], targets, edge)
                    loss_2 = loss_fn(predictions_no_sigmoid[2], targets, edge)
                    loss_3 = loss_fn(predictions_no_sigmoid[3], targets, edge)
                    loss_4 = loss_fn(predictions_no_sigmoid[4], targets, edge)
                    loss_5 = loss_fn(predictions_no_sigmoid[5], targets, edge)
                    loss_6 = loss_fn(predictions_no_sigmoid[6], targets, edge)
                    loss = torch.mean(loss_0 + loss_1 + loss_2 + loss_3 + loss_4 + loss_5 + loss_6)
                predictions = torch.sigmoid(predictions_no_sigmoid[0])

            else:
                with torch.cuda.amp.autocast():
                    predictions_no_sigmoid = model(data)
                    loss = loss_fn(predictions_no_sigmoid, targets, edge)
                predictions = torch.sigmoid(predictions_no_sigmoid)

            iou_metric.update(predictions, targets)
            nIoU_metric.update(predictions, targets)
            _, train_mioU = iou_metric.get()
            _, train_nioU = nIoU_metric.get()

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            train_losses.append(loss.item())
            scaler.step(optimizer)
            scaler.update()
            iters = epoch * len(train_loader) + batch_idx
            ema_ratio = min(1 - 1 / (iters + 1), 0.996)
            # EMA teacher update parameters
            for param, param_ema in zip(model.parameters(), model_ema.parameters()):
                param_ema.copy_(param_ema * ema_ratio + param.detach() * (1 - ema_ratio))
            for buffer, buffer_ema in zip(model.buffers(), model_ema.buffers()):
                buffer_ema.copy_(buffer_ema * ema_ratio + buffer.detach() * (1 - ema_ratio))

            tbar.set_description(f"train epoch is：{epoch + 1} ")
            tbar.set_postfix(loss=loss.item(), IoU=train_mioU.item(), nIoU=train_nioU.item())
        scheduler.step()
        if epoch + 1 > num_start_test_epochs:
            mioU, nioU, test_loss, fa, pd = val_fn(val_loader, model, loss_fn, epoch)

            # save model
            if (epoch + 1) % clear_epoch_gap == 0:
                checkpoint = {
                    'epoch': epoch + 1,
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    'mIoU': mioU,
                    'nIoU': nioU,
                    'PD': pd,
                    'fa':fa,
                }
                tempfile_name = os.path.join(save_model_file_path, MODEL_NAME + '_{}'.format(epoch+1)+".pth.tar")
                torch.save(checkpoint, tempfile_name)

            print(f"当前epoch:{epoch + 1}  train_mioU:{round(train_mioU, 5)}  train_nioU:{round(train_nioU, 5)} \n"
                  f"当前epoch:{epoch + 1}  mioU:{round(mioU, 5)}  nioU:{round(nioU, 5)}  FA:{round(fa * 1000000, 5)}  PD:{round(pd, 5)} \n"
                  )
            save_file.write(
                f"当前epoch:{epoch + 1}  train_mioU:{round(train_mioU, 5)}  train_nioU:{round(train_nioU, 5)} \n")
            save_file.write(
                f"epoch is:{epoch + 1}  mioU:{round(mioU, 5)}  nioU:{round(nioU, 5)}  FA:{round(fa * 1000000, 5)}  PD:{round(pd, 5)}\n")

        num_epoch.append(epoch + 1)
        num_train_loss.append(np.mean(train_losses))

    save_file.write(datetime.now().strftime("%Y-%m-%d, %H:%M:%S\n"))
    save_file.write('\n---------------------------------------end--------------------------------------------------\n')

if __name__ == "__main__":
    check_path(demo_train_input_path)
    if choose_dataset_type == 'masks_coarse' or choose_dataset_type == 'masks_centroid':
        make_dir(TRAIN_IMG_DIR)
        make_dir(TRAIN_MASK_DIR)
        make_dir(train_points_dir)

        make_dir(nc_img_dir)
        make_dir(nc_mask_dir)
        make_dir(nc_points_dir)
    else:
        print("choose_dataset_type应该为masks_coarse或masks_centroid")
        sys.exit(0)
    main()
