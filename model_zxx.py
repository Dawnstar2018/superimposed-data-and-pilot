# =======================================================================================================================
# =======================================================================================================================
import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_, DropPath
from functools import partial
from timm.models.layers import to_2tuple
torch.cuda.empty_cache()
class ResBlock(nn.Module):
    def __init__(self, channel_list, H, W, **kwargs):
        super(ResBlock, self).__init__(**kwargs)
        self.channel_list = channel_list
        self._conv_1 = nn.Conv2d(self.channel_list[2], self.channel_list[0], kernel_size=3, padding='same')
        self._layer_norm_1 = nn.LayerNorm([self.channel_list[0], H, W])
        self._conv_2 = nn.Conv2d(self.channel_list[0], self.channel_list[1], kernel_size=3, padding='same')
        self._layer_norm_2 = nn.LayerNorm([self.channel_list[1], H, W])
        self._relu = nn.ReLU()

    def forward(self, inputs):
        x_ini = inputs #[16, 24, 12, 624]
        x = self._layer_norm_1(x_ini)#[16, 24, 12, 624]
        x = self._relu(x)
        x = self._conv_1(x)#[16, 24, 12, 624]
        x = self._layer_norm_2(x)#[16, 24, 12, 624]
        x = self._relu(x)
        x = self._conv_2(x)
        x_ini = x_ini + x
        return x_ini

#------------------------------replace with MetaNeXtBlock------------------------------------#、
class InceptionDWConv2d(nn.Module):
    """ Inception depthweise convolution
    """
    def __init__(self, in_channels, square_kernel_size=3, band_kernel_size1=31,band_kernel_size2 = 7, branch_ratio=0.125):
        super().__init__()
        
        # gc = int(in_channels * branch_ratio) # channel numbers of a convolution branch
        gc_hw = int(in_channels * 1/8)
        gc_w = int(in_channels * 1/8)
        gc_h = int(in_channels * 1/8)
        gc_id = int(in_channels * 5/8)
        self.dwconv_hw = nn.Conv2d(gc_hw, gc_hw, square_kernel_size, padding=square_kernel_size//2, groups=gc_hw)
        self.dwconv_w = nn.Conv2d(gc_w, gc_w, kernel_size=(1, band_kernel_size1), padding=(0, band_kernel_size1//2), groups=gc_w)
        self.dwconv_h = nn.Conv2d(gc_h, gc_h, kernel_size=(band_kernel_size2, 1), padding=(band_kernel_size2//2, 0), groups=gc_h)
        # self.split_indexes = (in_channels - 3 * gc, gc, gc, gc)
        self.split_indexes = (gc_id, gc_hw, gc_w, gc_h)
        
    def forward(self, x):
        x_id, x_hw, x_w, x_h = torch.split(x, self.split_indexes, dim=1)
        return torch.cat(
            (x_id, self.dwconv_hw(x_hw), self.dwconv_w(x_w), self.dwconv_h(x_h)), 
            dim=1)
class ConvMlp(nn.Module):
    """ MLP using 1x1 convs that keeps spatial dims
    copied from timm: https://github.com/huggingface/pytorch-image-models/blob/v0.6.11/timm/models/layers/mlp.py
    """
    def __init__(
            self, in_features, hidden_features=None, out_features=None, act_layer=nn.ReLU,
            norm_layer=None, bias=True, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        bias = to_2tuple(bias)
        # bias = tuple(bias)

        self.fc1 = nn.Conv2d(in_features, hidden_features, kernel_size=1, bias=bias[0])
        self.norm = norm_layer(hidden_features) if norm_layer else nn.Identity()
        self.act = act_layer()
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Conv2d(hidden_features, out_features, kernel_size=1, bias=bias[1])

    def forward(self, x):
        x = self.fc1(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x

class MetaNeXtBlock(nn.Module):
    """ MetaNeXtBlock Block
    Args:
        dim (int): Number of input channels.
        drop_path (float): Stochastic depth rate. Default: 0.0
        ls_init_value (float): Init value for Layer Scale. Default: 1e-6.
    """

    def __init__(
            self,
            dim,
            token_mixer=nn.Identity,
            norm_layer=nn.BatchNorm2d,
            mlp_layer=ConvMlp,
            mlp_ratio=4,
            act_layer=nn.GELU,
            ls_init_value=1e-6,
            drop_path=0.,
            
    ):
        super().__init__()
        self.token_mixer = token_mixer(dim)
        self.norm = norm_layer(dim)
        self.mlp = mlp_layer(dim, int(mlp_ratio * dim), act_layer=act_layer)
        self.gamma = nn.Parameter(ls_init_value * torch.ones(dim)) if ls_init_value else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        shortcut = x
        x = self.token_mixer(x)
        x = self.norm(x)
        x = self.mlp(x)
        # if self.gamma is not None:
        #     x = x.mul(self.gamma.reshape(1, -1, 1, 1))
        x = self.drop_path(x) + shortcut
        return x


class Z_block(nn.Module):
    def __init__(self, dim,in_chs,out_chs,depth,token_mixer,num_stage, ds_stride,**kwargs):
        super(Z_block, self).__init__(**kwargs)
        # self.in_channels = in_channels
        norm_layer=nn.BatchNorm2d
        stage_blocks = []
        ds_stride = ds_stride
        if ds_stride > 1:# original
            self.downsample = nn.Sequential(norm_layer(in_chs),
            nn.Conv2d(in_chs, out_chs, kernel_size=ds_stride, stride=1,padding='same'),)
        else:
            self.downsample = nn.Identity()
        for j in range(depth):
            stage_blocks.append(MetaNeXtBlock(dim, token_mixer=token_mixer))
        self.block = nn.Sequential(*stage_blocks)
        # in_chs = out_chs
    def forward(self, x):
        x = self.downsample(x)
        x = self.block(x)
        return x

class Z_inceptionnext(nn.Module):
    def __init__(self, in_channels,depths, dims, **kwargs):
        super(Z_inceptionnext, self).__init__(**kwargs)
        self.in_channels = in_channels #
        self.depths = depths
        self.dims = dims
        self.stage = nn.Sequential()
        norm_layer=nn.BatchNorm2d
        token_mixers=InceptionDWConv2d
        num_stage = len(depths)
        in_chs = dims[0]
        stages = []
        if not isinstance(token_mixers, (list, tuple)):
            token_mixers = [token_mixers] * num_stage
        for i in range(num_stage):
            dim = dims[i]
            out_chs = dims[i]
            depth=depths[i]
            token_mixer=token_mixers[i]
            stages.append(Z_block(dim,in_chs,out_chs,depth,token_mixer,num_stage,ds_stride=2 if i > 0 else 1,))
            in_chs = out_chs
        self.stage = nn.Sequential(*stages)

    def forward(self, x):
        x = self.stage(x)
        return x



#------------------------------replace with MetaNeXtBlock------------------------------------#
class Neural_receiver(nn.Module):
    def __init__(self, subcarriers, timesymbols, streams, num_bits_per_symbol, num_blocks=23, channel_list=[24, 160, 160],depths = [6,11,6],
                 **kwargs):
        super(Neural_receiver, self).__init__(**kwargs)
        self.subcarriers = subcarriers
        self.timesymbols = timesymbols
        self.streams = streams
        self.num_blocks = num_blocks
        self.channel_list = channel_list
        self.num_bits_per_symbol = num_bits_per_symbol

        # self.blocks = nn.Sequential()
        # for block_id in range(self.num_blocks):
        #     # block = ResBlock(channel_list=self.channel_list, H=self.timesymbols, W=self.subcarriers)
        #     # self.blocks.add_module(name='block_{}'.format(block_id), module=block)
        self.blocks = Z_inceptionnext(in_channels = self.channel_list[2],depths = (6,11,6),dims=(160,256,160))

        self._conv_1 = nn.Conv2d(4 * self.streams, self.channel_list[2], kernel_size=3, padding='same')
        self._conv_2 = nn.Conv2d(self.channel_list[1], self.streams * self.num_bits_per_symbol, kernel_size=3,
                                 padding='same')

    def forward(self, y, template_pilot):
        # y : [batch size,NUM_LAYERS,NUM_OFDM_SYMBOLS, NUM_SUBCARRIERS,2]
        # template_pilot : [batch size,NUM_LAYERS,NUM_OFDM_SYMBOLS, NUM_SUBCARRIERS,2]
        batch_size = y.shape[0]
        y = y.permute(0, 2, 3, 1, 4)  # y :  [batch size,NUM_OFDM_SYMBOLS, NUM_SUBCARRIERS,NUM_LAYERS,2]
        y = torch.reshape(y, (batch_size, self.timesymbols, self.subcarriers, self.streams * 2))
        # y :  [batch size,NUM_OFDM_SYMBOLS, NUM_SUBCARRIERS,NUM_LAYERS*2]
        template_pilot = template_pilot.permute(0, 2, 3, 1, 4)
        # p :  [batch size,NUM_OFDM_SYMBOLS, NUM_SUBCARRIERS,NUM_LAYERS,2]
        template_pilot = torch.reshape(template_pilot,
                                       (batch_size, self.timesymbols, self.subcarriers, self.streams * 2))

        z = torch.cat([y, template_pilot], dim=-1)#[16,12,624,8]
        # Channel first
        z = z.permute(0, 3, 1, 2)#[16,8,12,624]
        # Input conv
        z = self._conv_1(z)#[16, 160, 12, 624]
        # Residual blocks
        z = self.blocks(z)#[16, 24, 12, 624]
        # Output conv
        z = self._conv_2(z)#[16, 8, 12, 624]
        # z :  [batch size, NUM_LAYERS*NUM_SUBCARRIERS, NUM_BITS_PER_SYMBOL, NUM_OFDM_SYMBOLS]
        # Channel last
        z = z.permute(0, 2, 3, 1)#[16, 12, 624, 8]
        # z :  [batch size,NUM_OFDM_SYMBOLS, NUM_SUBCARRIERS, NUM_LAYERS*NUM_BITS_PER_SYMBOL]
        z = torch.reshape(z, (batch_size, self.timesymbols, self.subcarriers, self.streams, self.num_bits_per_symbol))
        # z :  [batch size,NUM_OFDM_SYMBOLS, NUM_SUBCARRIERS, NUM_LAYERS, NUM_BITS_PER_SYMBOL]
        z = z.permute(0, 3, 1, 2, 4)
        # z : [batch size, NUM_LAYERS, NUM_OFDM_SYMBOLS, NUM_SUBCARRIERS,NUM_BITS_PER_SYMBOL)
        return z
