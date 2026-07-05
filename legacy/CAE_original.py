import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import hyperspy.api as hs
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm


class CAE(nn.Module):
    def __init__(self, input_img_size, manifold_num):
        super(CAE, self).__init__()
        self.input_img_size = input_img_size
        
        self.encoder = nn.Sequential(nn.Conv2d(1, manifold_num, 5, 2, 2, bias = False),
                                     nn.ReLU(),
                                     nn.Conv2d(manifold_num, int(manifold_num / 2), 5, 2, 2, bias = False),
                                     nn.ReLU(),
                                     nn.Conv2d(int(manifold_num / 2), int(manifold_num / 4), 5, 2, 2, bias = False),
                                     nn.ReLU())
        self.manifold = nn.Sequential(nn.Linear(int(manifold_num / 4) * (int(self.input_img_size / 8)**2), manifold_num, bias = False),
                                     nn.ReLU(),
                                     nn.Linear(manifold_num, int(manifold_num / 4) * (int(self.input_img_size / 8)**2), bias = False),
                                     nn.ReLU())
        self.decoder = nn.Sequential(nn.ConvTranspose2d(int(manifold_num / 4), int(manifold_num / 2), 4, 2, 1, bias = False),
                                     nn.ReLU(),
                                     nn.ConvTranspose2d(int(manifold_num / 2), manifold_num, 4, 2, 1, bias = False),
                                     nn.ReLU(),
                                     nn.ConvTranspose2d(manifold_num, 1, 4, 2, 1, bias = False)
                                     )

    def forward(self, x):
        x = self.encoder(x)
        n, c, h, w = x.shape
        x = x.view(n, c * h * w)
        x = self.manifold(x)
        x = x.view(n, c, h, w)
        return self.decoder(x)


def get_dataset(data_dir, rebin_CBED_size):
    print("Data loading...")
    data_sig = hs.load(data_dir)
    mean_sig = data_sig.mean()
    mean_sig = (mean_sig - mean_sig.data.min()) * 255 / (mean_sig.data.max() - mean_sig.data.min())
    mean_sig.change_dtype("uint8")
    center_pos = np.round(np.array(np.where(mean_sig.data > 200)).T.mean(axis = 0)).astype(np.uint16)
    r = int(np.round(np.sqrt((mean_sig.data > 200).sum() / np.pi)))
    crop_size = (r*2+1)*200/15
    data_sig = hs.signals.Signal2D(data_sig.data[:, :, center_pos[0] - int(crop_size/2) : center_pos[0] + int(crop_size/2), center_pos[1] - int(crop_size/2) : center_pos[1] + int(crop_size/2)])

    data_shape = [data_sig.axes_manager[0].size, data_sig.axes_manager[1].size, rebin_CBED_size, rebin_CBED_size]
    data_sig = data_sig.rebin(new_shape = data_shape)

    input_data = data_sig.data.copy()
    input_data = input_data.reshape(-1, 1, rebin_CBED_size, rebin_CBED_size)

    for i in range(len(input_data)):
        input_data[i] = (input_data[i] - input_data[i].mean()) / input_data[i].std()
    CBED_idx = np.array(np.meshgrid(np.arange(data_sig.axes_manager[1].size), 
                                    np.arange(data_sig.axes_manager[0].size))).T.reshape(-1, 2)

    input_data = torch.from_numpy(input_data)
    CBED_idx = torch.from_numpy(CBED_idx)

    dataset = TensorDataset(input_data, CBED_idx)
    print("Data loaded!")
    return dataset, data_shape



def train(model, dataset, batch_size, DEVICE, EPOCH, optimizer, criterion, result_folder, rebin_CBED_size):
    print("Training Start!")
    dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = True)
    
    train_arr = []
    model.to(DEVICE)
    for epoch in tqdm(range(1, EPOCH + 1)):
        model.train()
        train_loss = 0
        for i, (x, y) in enumerate(dataloader):
            optimizer.zero_grad()
            x = x.to(DEVICE).float()
            #x = x.view(-1, rebin_CBED_size * rebin_CBED_size)
            output = model(x)
            loss = criterion(output, x)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= (i + 1)
        train_arr.append([epoch, train_loss])
    np.savetxt(f"{result_folder}/train_loss.csv", np.array(train_arr), delimiter = ",")
    print("Training Finish!")

def test(model, dataset, batch_size, DEVICE, result_folder, data_shape, rebin_CBED_size):
    print("Test Start!")
    dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = False)

    output_sig = []
    with torch.no_grad():
        model.to(DEVICE)
        model.eval()
        for i, (x, y) in enumerate(dataloader):
            x = x.to(DEVICE).float()
            #x = x.view(-1, rebin_CBED_size * rebin_CBED_size)
            output = model(x)
            output = output.cpu().detach().numpy()
            for j in range(len(output)):
                output_sig.append(output[j])
    print("Test Finish!")

    print("Save...")
    output_sig = np.array(output_sig)
    output_sig = output_sig.reshape(data_shape[1], data_shape[0], rebin_CBED_size, rebin_CBED_size)
    np.save(f"{result_folder}/reconstructed_sig.npy", output_sig)
    output_sig = hs.signals.Signal2D(output_sig)
    output_sig = (output_sig - output_sig.data.min()) * 255 / (output_sig.data.max() - output_sig.data.min())
    output_sig.change_dtype("uint8")
    try:
        output_sig.save(f"{result_folder}/reconstructed_sig.blo")
    except:
        output_sig.T.save(f"{result_folder}/reconstructed_sig.blo")

    print("Reconstructed data saved.")

def main():
    rebin_CBED_size = 192
    batch_size = 32
    manifold_num = 64
    EPOCH = 100
    lr = 0.0001
    device = "cuda:0"

    data_dir_list = ["../../0_data/FeCo_1-1.dm4",
                     "../../0_data/FeCo_1-2.dm4",
                     "../../0_data/FeCo_1-3.dm4",
                     "../../0_data/FeCo_island_1-1.dm4",
                     "../../0_data/2024-10-09 FeCo (poly)/SI data (7)/Diffraction SI (aligned).dm4",
                     "../../0_data/2024-10-09 FeCo (poly)/SI data (9)/Diffraction SI (aligned).dm4"
                     ]
    result_folder_list = ["new_CAE_result/FeCo_1-1",
                          "new_CAE_result/FeCo_1-2",
                          "new_CAE_result/FeCo_1-3",
                          "new_CAE_result/FeCo_island_1-1",
                          "new_CAE_result/FeCo_poly1",
                          "new_CAE_result/FeCo_poly2",
                          ]
    
    
    for i in range(len(data_dir_list)):
        data_dir = data_dir_list[i]
        result_folder = f"{result_folder_list[i]}_{manifold_num}"
        dataset, data_shape = get_dataset(data_dir, rebin_CBED_size)
        model = CAE(rebin_CBED_size, manifold_num)
        DEVICE = torch.device(device if torch.cuda.is_available() else "cpu")

        criterion = nn.MSELoss()
        optimizer = optim.Adam(params = model.parameters(), lr = lr)
        
        try:
            os.mkdir(result_folder)
        except:
            pass

        train(model, dataset, batch_size, DEVICE, EPOCH, optimizer, criterion, result_folder, rebin_CBED_size)
        test(model, dataset, batch_size, DEVICE, result_folder, data_shape, rebin_CBED_size)


if __name__ == "__main__":
    main()
