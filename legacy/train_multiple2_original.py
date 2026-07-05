import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torch.nn as nn
import torch.optim as optim
import PIL.Image as pilimg
import numpy as np
import torchvision.transforms as T
import pandas as pd
import hyperspy.api as hs
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, resnet34


class DATASET(Dataset):
    def __init__(self, label_list, x_tilt_list, y_tilt_list, dataset_list, transform):
        self.label_list = label_list
        self.x_tilt_list = x_tilt_list
        self.y_tilt_list = y_tilt_list
        self.dataset_list = dataset_list
        self.transform = transform

    def __len__(self):
        return len(self.dataset_list)
    
    def __getitem__(self, idx):
        img_dir = self.dataset_list[idx]
        img = pilimg.open(img_dir)
        rot_angle = np.random.randint(-90, 91)
        img = img.rotate(rot_angle)
        img = np.array(img)

        gaussian_random = [0.000001, 0.00001]
        log_count = np.random.randint(30)
        for _ in range(log_count):
            img = (img - img.min()) / (img.max() - img.min())
            img = np.log(img + 1)
            if np.random.random() < 0.5:
                img += np.random.randn(img.shape[0], img.shape[1]) * gaussian_random[np.random.randint(2)]

        img = (img - img.min()) / (img.max() - img.min())
        img = (img * 255).astype(np.uint8)
        img = pilimg.fromarray(img)
        img = self.transform(img)
        img = (img - img.min()) / (img.max() - img.min())
        label, tilt = img_dir.split("/")[-2:]
        label = self.label_list.index(label)
        x_tilt, y_tilt = tilt.split("_")[:2]
        x_tilt = self.x_tilt_list.index(int(x_tilt))
        y_tilt = self.x_tilt_list.index(int(y_tilt))
        if label == 2:
            rot_angle = 0

        return img, label, x_tilt, y_tilt, rot_angle + 90


def get_dataloader(dataset_src, label_list, x_tilt_list, y_tilt_list, batch_size, num_workers):
    transform = T.Compose([T.Resize(231),
                       T.RandomAffine(degrees=0, translate = (0.01, 0.01), interpolation = T.InterpolationMode.BILINEAR),
                       T.CenterCrop(140),
                       T.Resize(192),
                       T.PILToTensor(),
                       T.ConvertImageDtype(torch.float)])
    train_valid_ratio = (4, 1)

    dataset_list = []

    for label in label_list:
        data_list = os.listdir(f"{dataset_src}/{label}")
        for data in data_list:
            dataset_list.append(f"{dataset_src}/{label}/{data}")

    np.random.shuffle(dataset_list)

    train_dataset_list = dataset_list[:int(len(dataset_list)*train_valid_ratio[0]/(train_valid_ratio[0]+train_valid_ratio[1]))]
    valid_dataset_list = dataset_list[int(len(dataset_list)*train_valid_ratio[0]/(train_valid_ratio[0]+train_valid_ratio[1])):]

    train_dataset = DATASET(label_list, x_tilt_list, y_tilt_list, train_dataset_list, transform)
    valid_dataset = DATASET(label_list, x_tilt_list, y_tilt_list, valid_dataset_list, transform)

    train_dataloader = DataLoader(train_dataset, batch_size, shuffle = True, num_workers = num_workers)
    valid_dataloader = DataLoader(valid_dataset, batch_size, shuffle = False, num_workers = num_workers)


    return train_dataloader, valid_dataloader


class MODEL(nn.Module):
    def __init__(self, label_list, x_tilt_list, y_tilt_list):
        super(MODEL, self).__init__()
        self.phase_len = len(label_list)
        self.x_tilt_len = len(x_tilt_list)
        self.y_tilt_len = len(y_tilt_list)
        self.model = resnet34(num_classes = self.phase_len + self.x_tilt_len + self.y_tilt_len + 181, norm_layer = nn.InstanceNorm2d)
        self.model.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias = False)

    def forward(self, x):
        output = self.model(x)
        phase = output[:, :self.phase_len]
        x_tilt = output[:, self.phase_len:self.phase_len + self.x_tilt_len]
        y_tilt = output[:, -(self.y_tilt_len + 181):-181]
        rot = output[:, -181:]

        return phase, x_tilt, y_tilt, rot


#def get_model(label_list, x_tilt_list, y_tilt_list):
#
#    model = MODEL(label_list, x_tilt_list, y_tilt_list)
#    model = resnet34(num_classes = len(label_list) + len(x_tilt_list) + len(y_tilt_list))
#    model.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias = False)
#
#    return model


def train(model, device, optimizer, criterion, training_dataloader, validation_dataloader):

    model.train()
    model.to(device)
    train_loss = 0
    train_loss_phase = 0
    train_loss_xtilt = 0
    train_loss_ytilt = 0
    train_loss_rot = 0
    train_acc_phase = 0
    train_acc_xtilt = 0
    train_acc_ytilt = 0
    train_acc_rot = 0
    train_err_xtilt = 0
    train_err_ytilt = 0
    train_err_rot = 0
    for i, data in enumerate(training_dataloader):
        x, y_phase, y_xtilt, y_ytilt, y_rot = data
        x, y_phase, y_xtilt, y_ytilt, y_rot = x.to(device).float(), y_phase.to(device).long(), y_xtilt.to(device).long(), y_ytilt.to(device).long(), y_rot.to(device).long()
        optimizer.zero_grad()
        pred_phase, pred_xtilt, pred_ytilt, pred_rot = model(x)
        loss_phase = criterion(pred_phase, y_phase)
        loss_xtilt = criterion(pred_xtilt, y_xtilt)
        loss_ytilt = criterion(pred_ytilt, y_ytilt)
        loss_rot = criterion(pred_rot, y_rot)
        loss = loss_phase + loss_xtilt + loss_ytilt + loss_rot
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        train_loss_phase += loss_phase.item()
        train_loss_xtilt += loss_xtilt.item()
        train_loss_ytilt += loss_ytilt.item()
        train_loss_rot += loss_rot.item()
        pred_phase = torch.argmax(pred_phase, dim = 1)
        pred_xtilt = torch.argmax(pred_xtilt, dim = 1)
        pred_ytilt = torch.argmax(pred_ytilt, dim = 1)
        pred_rot = torch.argmax(pred_rot, dim = 1)
        train_acc_phase += (pred_phase == y_phase).sum().item()
        train_acc_xtilt += (pred_xtilt == y_xtilt).sum().item()
        train_acc_ytilt += (pred_ytilt == y_ytilt).sum().item()
        train_acc_rot += (pred_rot == y_rot).sum().item()
        train_err_xtilt += torch.sqrt((pred_xtilt - y_xtilt)**2).mean().item()
        train_err_ytilt += torch.sqrt((pred_ytilt - y_ytilt)**2).mean().item()
        train_err_rot += torch.sqrt((pred_rot - y_rot)**2).mean().item()
    
    train_loss /= (i+1)
    train_loss_phase /= (i+1)
    train_loss_xtilt /= (i+1)
    train_loss_ytilt /= (i+1)
    train_loss_rot /= (i+1)
    train_acc_phase = train_acc_phase * 100 / len(training_dataloader.dataset)
    train_acc_xtilt = train_acc_xtilt * 100 / len(training_dataloader.dataset)
    train_acc_ytilt = train_acc_ytilt * 100 / len(training_dataloader.dataset)
    train_acc_rot = train_acc_rot * 100 / len(training_dataloader.dataset)
    train_err_xtilt /= (i + 1)
    train_err_ytilt /= (i + 1)
    train_err_rot /= (i + 1)

    with torch.no_grad():
        model.eval()
        valid_loss = 0
        valid_loss_phase = 0
        valid_loss_xtilt = 0
        valid_loss_ytilt = 0
        valid_loss_rot = 0
        valid_acc_phase = 0
        valid_acc_xtilt = 0
        valid_acc_ytilt = 0
        valid_acc_rot = 0
        valid_err_xtilt = 0
        valid_err_ytilt = 0
        valid_err_rot = 0
        for i, data in enumerate(validation_dataloader):
            x, y_phase, y_xtilt, y_ytilt, y_rot = data
            x, y_phase, y_xtilt, y_ytilt, y_rot = x.to(device).float(), y_phase.to(device).long(), y_xtilt.to(device).long(), y_ytilt.to(device).long(), y_rot.to(device).long()
            pred_phase, pred_xtilt, pred_ytilt, pred_rot = model(x)
            loss_phase = criterion(pred_phase, y_phase)
            loss_xtilt = criterion(pred_xtilt, y_xtilt)
            loss_ytilt = criterion(pred_ytilt, y_ytilt)
            loss_rot = criterion(pred_rot, y_rot)
            loss = loss_phase + loss_xtilt + loss_ytilt + loss_rot
            valid_loss += loss.item()
            valid_loss_phase += loss_phase.item()
            valid_loss_xtilt += loss_xtilt.item()
            valid_loss_ytilt += loss_ytilt.item()
            valid_loss_rot += loss_rot.item()
            pred_phase = torch.argmax(pred_phase, dim = 1)
            pred_xtilt = torch.argmax(pred_xtilt, dim = 1)
            pred_ytilt = torch.argmax(pred_ytilt, dim = 1)
            pred_rot = torch.argmax(pred_rot, dim = 1)
            valid_acc_phase += (pred_phase == y_phase).sum().item()
            valid_acc_xtilt += (pred_xtilt == y_xtilt).sum().item()
            valid_acc_ytilt += (pred_ytilt == y_ytilt).sum().item()
            valid_acc_rot += (pred_rot == y_rot).sum().item()
            valid_err_xtilt += torch.sqrt((pred_xtilt - y_xtilt)**2).mean().item()
            valid_err_ytilt += torch.sqrt((pred_ytilt - y_ytilt)**2).mean().item()
            valid_err_rot += torch.sqrt((pred_rot - y_rot)**2).mean().item()
    
        valid_loss /= (i+1)
        valid_loss_phase /= (i+1)
        valid_loss_xtilt /= (i+1)
        valid_loss_ytilt /= (i+1)
        valid_loss_rot /= (i+1)
        valid_acc_phase = valid_acc_phase * 100 / len(validation_dataloader.dataset)
        valid_acc_xtilt = valid_acc_xtilt * 100 / len(validation_dataloader.dataset)
        valid_acc_ytilt = valid_acc_ytilt * 100 / len(validation_dataloader.dataset)
        valid_acc_rot = valid_acc_rot * 100 / len(validation_dataloader.dataset)
        valid_err_xtilt /= (i+1)
        valid_err_ytilt /= (i+1)
        valid_err_rot /= (i+1)

    return [[train_loss, train_loss_phase, train_loss_xtilt, train_loss_ytilt, train_loss_rot], 
            [train_acc_phase, train_acc_xtilt, train_acc_ytilt, train_acc_rot], 
            [train_err_xtilt, train_err_ytilt, train_err_rot], 
            [valid_loss, valid_loss_phase, valid_loss_xtilt, valid_loss_ytilt, valid_loss_rot], 
            [valid_acc_phase, valid_acc_xtilt, valid_acc_ytilt, train_acc_rot],
            [valid_err_xtilt, valid_err_ytilt, valid_err_rot]]

def get_train_log():
    df = pd.DataFrame({"Epoch" : [],
                       "Train loss" : [],
                       "Train loss (phase)" : [],
                       "Train loss (x tilt)" : [],
                       "Train loss (y tilt)" : [],
                       "Train loss (rot)" : [],
                       "Train acc (phase) (%)" : [],
                       "Train acc (x tilt) (%)" : [],
                       "Train acc (y tilt) (%)" : [],
                       "Train acc (rot) (%)" : [],
                       "Train err (x tilt) (mrad)" : [],
                       "Train err (y tilt) (mrad)" : [],
                       "Train err (rot) (degrees)" : [],
                       "Valid loss" : [],
                       "Valid loss (phase)" : [],
                       "Valid loss (x tilt)" : [],
                       "Valid loss (y tilt)" : [],
                       "Valid loss (rot)" : [],
                       "Valid acc (phase) (%)" : [],
                       "Valid acc (x tilt) (%)" : [],
                       "Valid acc (y tilt) (%)" : [],
                       "Valid acc (rot) (%)" : [],
                       "Valid err (x tilt) (mrad)" : [],
                       "Valid err (y tilt) (mrad)" : [],
                       "Valid err (rot) (degrees)" : [],
                       })
    
    return df

def update_train_log(df, epoch, train_loss, train_acc, train_err, valid_loss, valid_acc, valid_err):
    df_idx = len(df)
    df.loc[df_idx, "Epoch"] = epoch
    df.loc[df_idx, "Train loss"] = train_loss[0]
    df.loc[df_idx, "Train loss (phase)"] = train_loss[1]
    df.loc[df_idx, "Train loss (x tilt)"] = train_loss[2]
    df.loc[df_idx, "Train loss (y tilt)"] = train_loss[3]
    df.loc[df_idx, "Train loss (rot)"] = train_loss[4]
    df.loc[df_idx, "Train acc (phase) (%)"] = train_acc[0]
    df.loc[df_idx, "Train acc (x tilt) (%)"] = train_acc[1]
    df.loc[df_idx, "Train acc (y tilt) (%)"] = train_acc[2]
    df.loc[df_idx, "Train acc (rot) (%)"] = train_acc[3]
    df.loc[df_idx, "Train err (x tilt) (mrad)"] = train_err[0]
    df.loc[df_idx, "Train err (y tilt) (mrad)"] = train_err[1]
    df.loc[df_idx, "Train err (rot) (degrees)"] = train_err[2]
    df.loc[df_idx, "Valid loss"] = valid_loss[0]
    df.loc[df_idx, "Valid loss (phase)"] = valid_loss[1]
    df.loc[df_idx, "Valid loss (x tilt)"] = valid_loss[2]
    df.loc[df_idx, "Valid loss (y tilt)"] = valid_loss[3]
    df.loc[df_idx, "Valid loss (rot)"] = valid_loss[4]
    df.loc[df_idx, "Valid acc (phase) (%)"] = valid_acc[0]
    df.loc[df_idx, "Valid acc (x tilt) (%)"] = valid_acc[1]
    df.loc[df_idx, "Valid acc (y tilt) (%)"] = valid_acc[2]
    df.loc[df_idx, "Valid acc (rot) (%)"] = valid_acc[3]
    df.loc[df_idx, "Valid err (x tilt) (mrad)"] = valid_err[0]
    df.loc[df_idx, "Valid err (y tilt) (mrad)"] = valid_err[1]
    df.loc[df_idx, "Valid err (rot) (degrees)"] = valid_err[2]

    return df



class TESTDATASET(Dataset):
    def __init__(self, data_dir):
        data_sig = hs.load(data_dir).T.data
        self.y_len, self.x_len, self.h, self.w = data_sig.shape
        self.data_sig = data_sig.reshape(-1, self.h, self.w)

    def __len__(self):
        return len(self.data_sig)
    
    def __getitem__(self, idx):
        img = self.data_sig[idx]
        img = img.astype(np.float32)
        img = (img - img.min()) / (img.max() - img.min())
        img = img.reshape(-1, self.h, self.w)
        img = torch.from_numpy(img).float()
        return img


def sym_map_rgb(sym_map):
    rgb_map = np.zeros((sym_map.shape[0], sym_map.shape[1], 3))
    rgb_map[(sym_map == 0), 0] = 255
    rgb_map[(sym_map == 1), 1] = 255
    rgb_map = hs.signals.Signal1D(rgb_map)
    rgb_map.change_dtype("uint8")
    rgb_map.change_dtype("rgb8")
    return rgb_map


def tilt_map_rgb(tilt_map):
    tilt_map = (tilt_map - 30) * 255 / 30
    rgb_map = np.ones((tilt_map.shape[0], tilt_map.shape[1], 3)) * 255
    rgb_map[(tilt_map > 0), 0] = 255
    rgb_map[(tilt_map > 0), 1] = 255 - tilt_map[tilt_map > 0]
    rgb_map[(tilt_map > 0), 2] = 255 - tilt_map[tilt_map > 0]

    rgb_map[(tilt_map < 0), 0] = 255 + tilt_map[tilt_map < 0]
    rgb_map[(tilt_map < 0), 1] = 255 + tilt_map[tilt_map < 0]
    rgb_map[(tilt_map < 0), 2] = 255

    rgb_map = hs.signals.Signal1D(rgb_map)
    rgb_map.change_dtype("uint8")
    rgb_map.change_dtype("rgb8")
    return rgb_map

def rot_map_rgb(rot_map):
    rot_map = (rot_map - 90) * 255 / 90
    rgb_map = np.ones((rot_map.shape[0], rot_map.shape[1], 3)) * 255
    rgb_map[(rot_map > 0), 0] = 255
    rgb_map[(rot_map > 0), 1] = 255 - rot_map[rot_map > 0]
    rgb_map[(rot_map > 0), 2] = 255 - rot_map[rot_map > 0]

    rgb_map[(rot_map < 0), 0] = 255 + rot_map[rot_map < 0]
    rgb_map[(rot_map < 0), 1] = 255 + rot_map[rot_map < 0]
    rgb_map[(rot_map < 0), 2] = 255

    rgb_map = hs.signals.Signal1D(rgb_map)
    rgb_map.change_dtype("uint8")
    rgb_map.change_dtype("rgb8")
    return rgb_map
    


def test(test_data_dir, device, model):
    dataset = TESTDATASET(test_data_dir)
    dataloader = DataLoader(dataset, batch_size = 32, shuffle = False)
    
    with torch.no_grad():
        model.to(device)
        model.eval()
        for i, data in enumerate(dataloader):
            pred_sym, pred_xtilt, pred_ytilt, pred_rot = model(data.to(device).float())
            pred_sym = torch.argmax(pred_sym, dim = 1).cpu().detach()
            pred_xtilt = torch.argmax(pred_xtilt, dim = 1).cpu().detach()
            pred_ytilt = torch.argmax(pred_ytilt, dim = 1).cpu().detach()
            pred_rot = torch.argmax(pred_rot, dim = 1).cpu().detach()
            if i == 0:
                pred_sym_map = pred_sym
                pred_xtilt_map = pred_xtilt
                pred_ytilt_map = pred_ytilt
                pred_rot_map = pred_rot
            else:
                pred_sym_map = torch.concat((pred_sym_map, pred_sym), dim = 0)
                pred_xtilt_map = torch.concat((pred_xtilt_map, pred_xtilt), dim = 0)
                pred_ytilt_map = torch.concat((pred_ytilt_map, pred_ytilt), dim = 0)
                pred_rot_map = torch.concat((pred_rot_map, pred_rot), dim = 0)

        y_len = dataset.y_len
        x_len = dataset.x_len

        pred_sym_map = pred_sym_map.detach().numpy().reshape(y_len, x_len)
        pred_xtilt_map = pred_xtilt_map.detach().numpy().reshape(y_len, x_len)
        pred_ytilt_map = pred_ytilt_map.detach().numpy().reshape(y_len, x_len)
        pred_rot_map = pred_rot_map.detach().numpy().reshape(y_len, x_len)

    pred_sym_map = sym_map_rgb(pred_sym_map)
    pred_xtilt_map = tilt_map_rgb(pred_xtilt_map)
    pred_ytilt_map = tilt_map_rgb(pred_ytilt_map)
    pred_rot_map = rot_map_rgb(pred_rot_map)

    return pred_sym_map, pred_xtilt_map, pred_ytilt_map, pred_rot_map


def main():
    train_dataset_src_dir = "train_dataset"
    model_dir = "train_multiple_model2"
    DEVICE = "cuda:2"
    batch_size = 256
    num_workers = 8
    EPOCH = 100
    label_list = ["Fe", "MgO", "Zero"]
    x_tilt_list = list(np.arange(-150, 155, 5))
    y_tilt_list = list(np.arange(-150, 155, 5))
    
    training_dataloader, validation_dataloader = get_dataloader(train_dataset_src_dir,
                                                                label_list,
                                                                x_tilt_list,
                                                                y_tilt_list,
                                                                batch_size,
                                                                num_workers)

    model = MODEL(label_list, x_tilt_list, y_tilt_list)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr = 0.001)
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    try:
        os.mkdir(model_dir)
    except:
        pass

    train_log = get_train_log()


    test_data_list = ["../../1_autoencoder/new_autoencoder/new_CAE_result/FeCo_1-1_64/reconstructed_sig.dm4",
                      "../../1_autoencoder/new_autoencoder/new_CAE_result/FeCo_1-2_64/reconstructed_sig.dm4",
                      "../../1_autoencoder/new_autoencoder/new_CAE_result/FeCo_1-3_64/reconstructed_sig.dm4",
                      "../../1_autoencoder/new_autoencoder/new_CAE_result/FeCo_island_1-1_64/reconstructed_sig.dm4",
                      "../../1_autoencoder/new_autoencoder/new_CAE_result/FeCo_poly1_64/reconstructed_sig.dm4",
                      "../../1_autoencoder/new_autoencoder/new_CAE_result/FeCo_poly2_64/reconstructed_sig.dm4",
                      ]

    for epoch in range(1, EPOCH + 1):
        train_loss, train_acc, train_err, valid_loss, valid_acc, valid_err = train(model, device, optimizer, criterion, 
                                                                                    training_dataloader, validation_dataloader)
        
        train_log = update_train_log(train_log, epoch, train_loss, train_acc, train_err, valid_loss, valid_acc, valid_err)

        train_loss, train_loss_phase, train_loss_xtilt, train_loss_ytilt, train_loss_rot = train_loss
        train_acc_phase, train_acc_xtilt, train_acc_ytilt, train_acc_rot = train_acc
        train_err_xtilt, train_err_ytilt, train_err_rot = train_err
        valid_loss, valid_loss_phase, valid_loss_xtilt, valid_loss_ytilt, valid_loss_rot = valid_loss
        valid_acc_phase, valid_acc_xtilt, valid_acc_ytilt, valid_acc_rot = valid_acc
        valid_err_xtilt, valid_err_ytilt, valid_err_rot = valid_err
        
        print(f"EPOCH : {epoch}")
        print(f"Train Loss : {train_loss:.3f} | Train Loss (phase) : {train_loss_phase:.3f} | Train Loss (x tilt) : {train_loss_xtilt:.3f} | Train Loss (y tilt) : {train_loss_ytilt:.3f} | Train Loss (rot) : {train_loss_rot:.3f}")
        print(f"Train Acc (phase) : {train_acc_phase:.3f} % | Train Acc (x tilt) : {train_acc_xtilt:.3f} % | Train Acc (y tilt) : {train_acc_ytilt:.3f} % | Train Acc (rot) : {train_acc_rot:.3f} %")
        print(f"Train Error (x tilt) : {train_err_xtilt:.3f} mrad | Train Error (y tilt) : {train_err_ytilt:.3f} mrad | Train Error (rot) : {train_err_rot:.3f} degrees")
        print(f"Valid Loss : {valid_loss:.3f} | Valid Loss (phase) : {valid_loss_phase:.3f} | Valid Loss (x tilt) : {valid_loss_xtilt:.3f} | Valid Loss (y tilt) : {valid_loss_ytilt:.3f} | Valid Loss (rot) : {valid_loss_rot:.3f}")
        print(f"Valid Acc (phase) : {valid_acc_phase:.3f} % | Valid Acc (x tilt) : {valid_acc_xtilt:.3f} % | Valid Acc (y tilt) : {valid_acc_ytilt:.3f} % | Valid Acc (rot) : {valid_acc_rot:.3f} %")
        print(f"Valid Error (x tilt) : {valid_err_xtilt:.3f} mrad | Valid Error (y tilt) : {valid_err_ytilt:.3f} mrad | Valid Error (rot) : {valid_err_rot:.3f} degrees")
        
        torch.save(model.state_dict(), f"{model_dir}/model{epoch}.pt")
        train_log.to_csv(f"{model_dir}/train_log.csv")

        for test_data_dir in test_data_list:
            sym_map, xtilt_map, ytilt_map, rot_map = test(test_data_dir, device, model)
            result_folder_name = test_data_dir.split('/')[-2]
            sym_map.save(f"{model_dir}_result/{result_folder_name}/sym_map{epoch}.tif")
            xtilt_map.save(f"{model_dir}_result/{result_folder_name}/xtilt_map{epoch}.tif")
            ytilt_map.save(f"{model_dir}_result/{result_folder_name}/ytilt_map{epoch}.tif")
            rot_map.save(f"{model_dir}_result/{result_folder_name}/rot_map{epoch}.tif")


if __name__ == "__main__":
    main()

