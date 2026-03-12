# =======================================================================================================================
# =======================================================================================================================
import os
import numpy as np
import h5py
import sys
# from modelDesign import *
from model_zxx import *
from torch.utils.tensorboard import SummaryWriter
from thop import profile
# Parameters Setting
# ========================================================
## case1
NUM_SUBCARRIERS = 624
NUM_OFDM_SYMBOLS = 12
NUM_LAYERS = 2
NUM_BITS_PER_SYMBOL = 4
print("Python interpreter path:", sys.executable)
## case2
# NUM_SUBCARRIERS = 96
# NUM_OFDM_SYMBOLS = 12
# NUM_LAYERS = 4
# NUM_BITS_PER_SYMBOL = 6

# torch.cuda.empty_cache()

train_dataset_dir = '/home/zhouxx/aiml/code/sip_baseline/data/'  # Please set parameters according to your local path of data

# Data Loading
# ========================================================
print('=====================load case1 data===============')
f = h5py.File(os.path.join(train_dataset_dir, "D1.hdf5"), 'r')
rx_signal = f['rx_signal'][:]
tx_bits = f['tx_bits'][:]
pilot = f['pilot'][:]
f.close()
print('rx_signal:', rx_signal.shape, rx_signal.dtype)
print('tx_bits:', tx_bits.shape, tx_bits.dtype)
samples = rx_signal.shape[0]
pilot = np.tile(pilot, [samples, 1, 1, 1, 1])
print('pilot:', pilot.shape, pilot.dtype)

rx_signal_train = rx_signal[:int(rx_signal.shape[0] * 0.99)]
rx_signal_val = rx_signal[int(rx_signal.shape[0] * 0.99):]
pilot_train = pilot[:int(pilot.shape[0] * 0.99)]
pilot_val = pilot[int(pilot.shape[0] * 0.99):]
tx_bits_train = tx_bits[:int(tx_bits.shape[0] * 0.99)]
tx_bits_val = tx_bits[int(tx_bits.shape[0] * 0.99):]

print('rx_signal_train:', rx_signal_train.shape, rx_signal_train.dtype)
print('tx_bits_train:', tx_bits_train.shape, tx_bits_train.dtype)
print('pilot_train:', pilot_train.shape, pilot_train.dtype)

print('rx_signal_val:', rx_signal_val.shape, rx_signal_val.dtype)
print('tx_bits_val:', tx_bits_val.shape, tx_bits_val.dtype)
print('pilot_val:', pilot_val.shape, pilot_val.dtype)

# def set_seed(seed):
#     # random.seed(seed)
#     np.random.seed(seed)
#     # torch.manual_seed(seed)
#     # if torch.cuda.is_available():
#     #     torch.cuda.manual_seed(seed)
#     #     torch.cuda.manual_seed_all(seed)
# # 设置全局随机种子
# set_seed(8)

def generator(batch, rx_signal_in, pilot_in, tx_bits_in):
    idx_tmp = np.random.choice(rx_signal_in.shape[0], batch, replace=False)
    batch_rx_signal = rx_signal_in[idx_tmp].astype(np.float32)
    batch_pilot = pilot_in[idx_tmp].astype(np.float32)
    batch_tx_bits = tx_bits_in[idx_tmp].astype(np.float32)
    return torch.from_numpy(batch_rx_signal), torch.from_numpy(batch_pilot), torch.from_numpy(batch_tx_bits)

def data_augmentation(ModelInput1, ModelInput2, label,is_dataaug,swap_symbol):
    if is_dataaug:
        #add noise
        if np.random.rand() < 0.95:
            std = torch.rand(1) * (0.3 - 0.2) + 0.2
            ModelInput1 = ModelInput1 + torch.randn_like(ModelInput1)*std.cuda()
            ModelInput2 = ModelInput2 + torch.randn_like(ModelInput2)*std.cuda()
        # print('data augmentation with noise done!')
    if swap_symbol:
        if np.random.random() < 0.75:
            sym1 = np.random.randint(0, NUM_OFDM_SYMBOLS)
            sym2 = np.random.randint(0, NUM_OFDM_SYMBOLS)
            ModelInput1[:,:,sym2,:,:] , ModelInput1[:,:,sym1,:,:] = ModelInput1[:,:,sym1,:,:], ModelInput1[:,:,sym2,:,:]
            ModelInput2[:,:,sym2,:,:] , ModelInput2[:,:,sym1,:,:] = ModelInput2[:,:,sym1,:,:], ModelInput2[:,:,sym2,:,:]
            label[:,:,sym2,:,:], label[:,:,sym1,:,:] = label[:,:,sym1,:,:], label[:,:,sym2,:,:]
    return ModelInput1, ModelInput2, label
# Model Constructing
# ========================================================
Model = Neural_receiver(subcarriers=NUM_SUBCARRIERS,
                        timesymbols=NUM_OFDM_SYMBOLS, streams=NUM_LAYERS,
                        num_bits_per_symbol=NUM_BITS_PER_SYMBOL)
Model = nn.DataParallel(Model)
Model = Model.cuda()

# model visualization
# =========================================================
# Model.eval()
# input_tensor1 = torch.randn(1, 2, 12, 624,2)
# input_tensor2 = torch.randn(1, 2, 12, 624,2)
# with torch.no_grad():
#     writer = SummaryWriter('./log')
#     writer.add_graph(Model, (input_tensor1, input_tensor2))
#     writer.close()  
# breakpoint()

#model flops and parameters
# # ==========================================
# input_tensor1 = torch.randn(1, 2, 12, 624,2)
# input_tensor2 = torch.randn(1, 2, 12, 624,2)
# flops, params = profile(Model, inputs = (input_tensor1.cuda(),input_tensor2.cuda()))
# print(f"The model has {params} parameters.\nThe model has {flops} FLOPs.")
# #查看模型的磁盘体积
# #==========================================
# torch.save(Model.state_dict(), "model.pth")
# file_size = os.path.getsize("model.pth")
# print(f"模型的磁盘体积为：{file_size} 字节")
# breakpoint()


# plot result by tensorboard
# # ==========================================
write = SummaryWriter('./log/del')
# load checkpoint
# =========================================================
def load_checkpoint(Model,optimizer):
    start_epoch = 0
    save_path = './model_zxx/'
    checkpoint_path = save_path+'checkpoint_With_noiseandswapsym_epoch_1130.tar'
    try:
        checkpoint = torch.load(checkpoint_path)
        breakpoint()
        Model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        print("=> loaded checkpoint '{}' (epoch {})".format(checkpoint_path, checkpoint['epoch']))
    except:
        print('No checkpoint found')
    # breakpoint()
    return Model,start_epoch
# Model Training and Saving
# =========================================================
start_epoch = 0
bestLoss = 0.7
total_epoch = 0
EPOCHS = 31
epoch_set = [800,150,100,50,30]
lr_set = [1e-3,3e-4,1e-4,3e-5,1e-5]

criterion = nn.BCEWithLogitsLoss().cuda()
# optimizer = torch.optim.Adam(Model.parameters())
save_path = './model_zxx/'
is_noise = True
is_swap_symbol = True
is_load_checkpoint = False

for lr,num_epoch in zip(lr_set,epoch_set):
    cout = 0
    optimizer = torch.optim.Adam(Model.parameters(), lr=lr)
    if is_load_checkpoint and cout == 0:
        Model,start_epoch = load_checkpoint(Model,optimizer)
    for epoch in range(num_epoch):
        Model.train()
        ModelInput1, ModelInput2, label = generator(8, rx_signal_train, pilot_train, tx_bits_train)
        ModelInput1, ModelInput2, label = ModelInput1.cuda(), ModelInput2.cuda(), label.cuda()
        ModelInput1, ModelInput2, label = data_augmentation(ModelInput1, ModelInput2, label,is_noise,is_swap_symbol)
        ModelOutput = Model(ModelInput1, ModelInput2)
        loss = criterion(ModelOutput, label)
        predict = torch.where(ModelOutput >= 0, 1.0, 0.0)
        score = torch.where(predict == label, 1.0, 0.0)
        acc = torch.mean(score)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        write.add_scalar('Loss/train', loss.item(), total_epoch+epoch+start_epoch)
        write.add_scalar('Acc/train', acc, total_epoch+epoch+start_epoch)
        # Model Evaluating
        if (epoch + 1) % 10 == 0:
            Model.eval()
            with torch.no_grad():
                val_ModelInput1, val_ModelInput2, val_label = generator(16, rx_signal_val, pilot_val, tx_bits_val)
                val_ModelInput1, val_ModelInput2, val_label = val_ModelInput1.cuda(), val_ModelInput2.cuda(), val_label.cuda()
                val_ModelOutput = Model(val_ModelInput1, val_ModelInput2)
                val_loss = criterion(val_ModelOutput, val_label).item()
                val_predict = torch.where(val_ModelOutput >= 0, 1.0, 0.0)
                val_score = torch.where(val_predict == val_label, 1.0, 0.0)
                val_acc = torch.mean(val_score)
                write.add_scalar('Loss/val', val_loss, total_epoch+epoch+start_epoch)
                write.add_scalar('Acc/val', val_acc, total_epoch+epoch+start_epoch)
                print(
                    'Epoch: [{0}]\t' 'Loss {loss:.4f}\t' 'Acc {acc:.4f}\t' 'val_loss {val_loss:.4f}\t' 'val_acc {val_acc:.4f}\t'.format(
                        start_epoch+total_epoch+epoch, loss=loss.item(), acc=acc, val_loss=val_loss, val_acc=val_acc))
                # breakpoint()
                # if val_loss < bestLoss:
                    # Model saving
                    # torch.save(Model, 'receiver_1b_e8002e1600.tar')
                    # print("Model saved")
                    # bestLoss = val_loss
    total_epoch = total_epoch + epoch + 1
    cout = cout + 1
write.close()
torch.save({
            'epoch': total_epoch+start_epoch,
            'model_state_dict': Model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            # 'loss': train_LOSS
            },save_path+r'702_checkpoint_noiseandswapsym'+'_epoch_{}.tar'.format(total_epoch+start_epoch))
print('Training for case_1b is finished!')
