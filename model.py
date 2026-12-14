import torch
import torch.nn as nn
from pvtv2 import pvt_v2_b2
import numpy as np
import cv2
import torch.nn.functional as F

class Conv2D(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3, padding=1, bias=False, act=True):
        super().__init__()

        self.act = act
        self.depthwise = nn.Conv2d(in_c, in_c, kernel_size, padding=padding, groups=in_c, bias=bias)
        self.pointwise = nn.Conv2d(in_c, out_c, kernel_size=1, bias=bias)
        self.batchnorm = nn.BatchNorm2d(out_c)
        self.Prelu = nn.PReLU(out_c)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.batchnorm(x)
        if self.act:
            x = self.Prelu(x)
        return x

class ResidualBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        self.c1 = nn.Sequential(
            Conv2D(in_c, out_c),
            Conv2D(out_c, out_c, act=False)
        )
        self.c2 = Conv2D(in_c, out_c, kernel_size=1, padding=0, act=False)
        self.Prelu = nn.PReLU(out_c)

    def forward(self, x):
        x1 = self.c1(x)
        x2 = self.c2(x)

        x = x1 + x2
        x = self.Prelu(x)

        return x


def save_feats_mean(x, size=(256, 256)):
    b, c, h, w = x.shape
    with torch.no_grad():
        x = x.detach().cpu().numpy()
        x = np.transpose(x[0], (1, 2, 0))
        x = np.mean(x, axis=-1)
        x = x/np.max(x)
        x = x * 255.0
        x = x.astype(np.uint8)

        if h != size[1]:
            x = cv2.resize(x, size)

        x = cv2.applyColorMap(x, cv2.COLORMAP_JET)
        x = np.array(x, dtype=np.uint8)
        return x


class DepthSeparableConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        # Depthwise convolution
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(in_c, in_c, kernel_size=3, padding=1, groups=in_c),
            nn.BatchNorm2d(in_c),
            nn.PReLU(in_c)
        )

        # Pointwise convolution
        self.pointwise_conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=1),
            nn.BatchNorm2d(out_c),
            nn.PReLU(out_c)
        )

    def forward(self, inputs):
        # Apply depthwise convolution followed by pointwise convolution
        x = self.depthwise_conv(inputs)
        x = self.pointwise_conv(x)
        return x

class conv_block(nn.Module):
    def __init__(self, in_c,  out_c):
        super().__init__()

        # First depth separable block
        self.block1 = DepthSeparableConvBlock(in_c, out_c)

        # Second depth separable block
        self.block2 = DepthSeparableConvBlock(out_c, out_c)

    def forward(self, inputs):
        x = self.block1(inputs)
        x = self.block2(x)
        return x




class channel_attention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1   = nn.Conv2d(in_planes, in_planes // 16, 1, bias=False)
        self.Prelu1 = nn.PReLU(in_planes // 16)
        self.fc2   = nn.Conv2d(in_planes // 16, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.Prelu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.Prelu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

class spatial_attention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class cbam(nn.Module):
    def __init__(self, channel):
        super().__init__()

        self.ca = channel_attention(channel)
        self.sa = spatial_attention()

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x

class partial_decoder(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.pool = nn.MaxPool2d((2, 2))

        self.c1 = ResidualBlock(in_c[0], out_c)
        self.c2 = ResidualBlock(in_c[1], out_c)
        self.c3 = ResidualBlock(out_c*2, out_c)
        self.c4 = ResidualBlock(in_c[2], out_c)
        self.c5 = ResidualBlock(out_c*2, out_c)
        self.c6 = ResidualBlock(in_c[3], out_c)
        self.c7 = ResidualBlock(out_c*2, out_c)
        self.cbam = cbam(out_c)

    def forward(self, f4, f3, f2, f1):
        x1 = self.c1(self.up(f4))
        x2 = self.c2(f3)
        x = torch.cat([x1, x2], dim=1)

        x1 = self.c3(self.up(x))
        x2 = self.c4(f2)
        x = torch.cat([x1, x2], dim=1)

        x1 = self.c5(x)
        x2 = self.c6(self.pool(f1))
        x = torch.cat([x1, x2], dim=1)
        x = self.c7(x)
        x = self.cbam(x)

        return x



class PRISM(nn.Module):
    def __init__(self, channel):
        super(PRISM, self).__init__()
        self.dilate1 = nn.Conv2d(channel, channel, kernel_size=3, dilation=1, padding=1)
        self.dilate2 = nn.Conv2d(channel, channel, kernel_size=3, dilation=3, padding=3)
        self.dilate3 = nn.Conv2d(channel, channel, kernel_size=3, dilation=5, padding=5)
        self.dilate4 = nn.Conv2d(channel, channel, kernel_size=3, dilation=7, padding=7)
        self.conv1x1 = nn.Conv2d(channel, channel, kernel_size=1, dilation=1, padding=0)
        self.convc = nn.Conv2d(channel*8, channel, kernel_size=1, dilation=1, padding=0)
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.cbam = cbam(channel)
        
        # PReLU activation
        self.prelu = nn.PReLU()

        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, x):
        dilate1_out = self.prelu(self.dilate1(x))
        dilate2_out = self.prelu(self.conv1x1(self.dilate2(x)))
        dilate3_out = self.prelu(self.conv1x1(self.dilate2(self.dilate1(x))))
        dilate4_out = self.prelu(self.conv1x1(self.dilate3(self.dilate2(self.dilate1(x)))))
        dilate5_out = self.prelu(self.conv1x1(self.dilate4(self.dilate3(self.dilate2(self.dilate1(x))))))
        max_pool_out = F.interpolate(self.max_pool(x), size=x.size()[2:], mode='bilinear', align_corners=False)
        avg_pool_out = F.interpolate(self.avg_pool(x), size=x.size()[2:], mode='bilinear', align_corners=False)

        # Concatenate along the channel dimension
        out = torch.cat((x,dilate1_out, dilate2_out, dilate3_out, dilate4_out,dilate5_out, max_pool_out, avg_pool_out), dim=1)

        # Reduce the channel dimension back to 'channel' with a 1x1 convolution
        out = self.convc(out)
        out = self.cbam(out)
        return out

        
        

class edge_block(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.c1 = ResidualBlock(in_c, out_c)
        

    def forward(self, x):
        x = self.up(x)
        x = self.c1(x)
        
        return x

class seg_block(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.c1 = ResidualBlock(in_c[0]+in_c[1], out_c)
        

    def forward(self, x, s):
        x = self.up(x)
        x = torch.cat([x, s], dim=1)
        x = self.c1(x)
        
        return x

class build_model(nn.Module):
    def __init__(self, path="pvt_v2_b2.pth"):
        super().__init__()

        """ Pre-trained Encoder """
        self.backbone = pvt_v2_b2()  # [64, 128, 320, 512]
        save_model = torch.load(path)
        model_dict = self.backbone.state_dict()
        state_dict = {k: v for k, v in save_model.items() if k in model_dict.keys()}
        model_dict.update(state_dict)
        self.backbone.load_state_dict(model_dict)

        """ Partial Decoder """
        self.cbam3 = cbam(320)
        self.cbam2 = cbam(128)
        self.cbam1 = cbam(64)
        self.pd = partial_decoder([512, 320, 128, 64], 256)
        self.db = PRISM(256)

        """ Edge Mask """
        self.e1 = edge_block(256, 128)
        self.e2 = edge_block(128, 64)
        self.e3 = edge_block(64, 32)
        self.c1 = conv_block(3, 32)
        self.c2 = conv_block(64, 32)
      
        """ 1 X 1 Conv"""

        self.y1 = nn.Conv2d(32, 1, kernel_size=1, padding=0)

        """ Segmentation Mask """
        self.s1 = seg_block([256, 128], 128)
        self.s2 = seg_block([128, 64], 64)
        self.s3 = seg_block([64, 32], 32)
       

    def forward(self, x, heatmap=False):
        """ Pre-trained Encoder """
        f1, f2, f3, f4 = self.backbone(x)
        s3 = self.cbam3(f3)
        s2 = self.cbam2(f2)
        s1 = self.cbam1(f1)

        """ Partial Decoder """
        pd = self.pd(f4, s3, s2, s1)
        pd = self.db(pd)

        """ Edge Mask """
        e1 = self.e1(pd)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        c1 = self.c1(x)
        xc = self.c2(torch.cat([e3, c1], dim=1))
        h1 = save_feats_mean(xc)
        y1 = self.y1(xc)

        """ Segmentation Mask """
        s1 = self.s1(pd, e1) + nn.functional.interpolate(torch.sigmoid(y1), scale_factor=1/4, mode="bilinear", align_corners=True)
        s2 = self.s2(s1, e2) + nn.functional.interpolate(torch.sigmoid(y1), scale_factor=1/2, mode="bilinear", align_corners=True)
        s3 = self.s3(s2, e3) + torch.sigmoid(y1)
        h2 = save_feats_mean(s3)
        y2 = self.y1(s3)

        if heatmap == True:
            return [y1, y2], [h1, h2]
        else:
            return y1, y2


if __name__ == "__main__":
    model = build_model()
    x = torch.randn((8, 3, 256, 256))
    y1, y2 = model(x)
    print(y1.shape, y2.shape)

    from ptflops import get_model_complexity_info
    flops, params = get_model_complexity_info(model, input_res=(3, 256, 256), as_strings=True, print_per_layer_stat=False)
    print('      - Flops:  ' + flops)
    print('      - Params: ' + params)