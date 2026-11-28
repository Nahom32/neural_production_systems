import math

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from torch.autograd import Variable

""" All transforms are going to operate on (channels, H, W)
    We will manually make them batch compatible.
    All functions are transforms that take in an image and output an image
"""

def batch_compatible(transform):
    """
        Takes a transform function and returns 
        another function that applies the transform
        based on the number of dimension of the data
    """
    def handle_batch(data):
        if data.dim() == 3:
            return transform(data)
        elif data.dim() == 4:

            transformed = list(map(transform, data))

            if isinstance(transformed[0], Variable) or isinstance(transformed[0], torch.Tensor) or isinstance(transformed[0], torch.cuda.FloatTensor):
                return torch.stack(transformed)
            elif isinstance(transformed[0], np.ndarray):
                return transformed
            else:
                assert False
        else:
            assert False
    batch_compatible_transform = lambda data: handle_batch(data)
    return batch_compatible_transform

def convert_image_np(inp, normalize=False):
    """Convert a Tensor to numpy image."""
    def convert(inp):
        if inp.dim() == 3:
            inp = inp.numpy().transpose((1, 2, 0))
        elif inp.dim() == 4:
            inp = inp.numpy().transpose((0, 2, 3, 1))
        else:
            assert False
        if inp.shape[-1] == 1:
            inp = np.repeat(inp, 3, axis=-1)
        if normalize:
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            inp = std * inp + mean
        inp = np.clip(inp, 0, 1)
        return inp
    return batch_compatible(convert)(inp)


######################################################
# Affine image transforms.
#
# These reproduce torchsample's Rotate, Translate and Zoom (commit ea4d1b3),
# which this code was written against, so that generated trajectories are
# unchanged. Conventions that differ from torchvision's affine:
#   * coordinates are (row, col); the matrix maps each output pixel, measured
#     from the image centre (H/2 - 0.5, W/2 - 0.5), to the input location it
#     samples from;
#   * sample locations outside the image are clamped to the border rather than
#     filled with zeros.

def affine2d(image, matrix):
    """Apply a 3x3 affine `matrix` to a (C, H, W) image about its centre,
    using bilinear interpolation."""
    _, height, width = image.size()
    rows, cols = torch.meshgrid(torch.arange(height, dtype=torch.float32),
                                torch.arange(width, dtype=torch.float32),
                                indexing='ij')
    coords = torch.stack([rows.reshape(-1), cols.reshape(-1)], dim=1)
    centre = torch.tensor([height / 2. - 0.5, width / 2. - 0.5])
    matrix = matrix.to(torch.float32)
    coords = (coords - centre) @ matrix[:2, :2].t() + matrix[:2, 2] + centre
    coords = coords.to(image.device)

    # Clamp to H-2 / W-2 so the +1 neighbour is always inside the image.
    r = coords[:, 0].clamp(0, height - 2)
    c = coords[:, 1].clamp(0, width - 2)
    r0, c0 = r.floor(), c.floor()
    dr, dc = r - r0, c - c0
    r0, c0 = r0.long(), c0.long()
    r1, c1 = r0 + 1, c0 + 1

    out = (image[:, r0, c0] * (1 - dr) * (1 - dc) +
           image[:, r1, c0] * dr * (1 - dc) +
           image[:, r0, c1] * (1 - dr) * dc +
           image[:, r1, c1] * dr * dc)
    return out.view_as(image)

def rotation(deg):
    """Rotate a (C, H, W) image by `deg` degrees about its centre."""
    theta = math.pi / 180 * deg
    matrix = torch.tensor([[math.cos(theta), -math.sin(theta), 0],
                           [math.sin(theta), math.cos(theta), 0],
                           [0, 0, 1]], dtype=torch.float32)
    return lambda image: affine2d(image, matrix)

def translation(h, v):
    """Shift a (C, H, W) image by fractions of its size: the output at row r
    samples input row r + h*H (so h > 0 moves content up), and likewise
    column c samples c + v*W (v > 0 moves content left)."""
    if not (-1 <= h <= 1 and -1 <= v <= 1):
        raise ValueError('Translation must be between -1 and 1')
    def transform(image):
        matrix = torch.tensor([[1, 0, h * image.size(1)],
                               [0, 1, v * image.size(2)],
                               [0, 0, 1]], dtype=torch.float32)
        return affine2d(image, matrix)
    return transform

def zoom(scale):
    """Scale sampling coordinates about the centre by `scale`: scale > 1
    shrinks the content, scale < 1 enlarges it."""
    matrix = torch.tensor([[scale, 0, 0],
                           [0, scale, 0],
                           [0, 0, 1]], dtype=torch.float32)
    return lambda image: affine2d(image, matrix)


######################################################

class Transform(object):
    def __init__(self, cuda):
        super(Transform, self).__init__()
        self.cuda = cuda

    def __call__(self):
        raise NotImplementedError

    def invert(self):
        raise NotImplementedError

class RandomRotate(Transform):
    """ This is a transformation _generator_

        every time you call __call__, self.deg is set. If you call __call__
        again, self.deg will be reset.

        if self.deg is set, then you can also generate the inverse transform
        which will rotate it back. But if you reset self.deg, then the 
        inverse transform will also be reset.
    """
    def __init__(self, lo, hi, cuda=False):
        super(RandomRotate, self).__init__(cuda)
        self.lo = lo
        self.hi = hi

    def __call__(self):
        self.deg = np.random.uniform(self.lo, self.hi)
        transform = rotation(self.deg)
        return batch_compatible(transform)

    def invert(self):
        inverse_deg = -self.deg
        transform = rotation(inverse_deg)
        return batch_compatible(transform)

    def __eq__(self, other):
        return self.deg == other.deg

class Rotate(Transform):
    def __init__(self, deg, cuda=False):
        super(Rotate, self).__init__(cuda)
        self.deg = deg

    def __call__(self):
        transform = rotation(self.deg)
        return batch_compatible(transform)

    def invert(self):
        inverse_deg = -self.deg
        transform = rotation(inverse_deg)
        return batch_compatible(transform)

    def __eq__(self, other):
        return self.deg == other.deg

    def get_parameter(self):
        return {'deg': self.deg}

    def get_inverse_parameter(self):
        return {'deg': 1.0/self.deg}

class CurriculumRotate(Rotate):
    def __init__(self, curriculum, cuda=False):
        self.curriculum = curriculum
        self.curr_index = 0
        super(CurriculumRotate, self).__init__(deg=self.curriculum[self.curr_index], cuda=cuda)

    def update_curriculum(self):
        self.curr_index += 1
        if self.curr_index >= len(self.curriculum)-1:
            self.curr_index = len(self.curriculum)-1
            # print('Curriculum reached saturation')
        self.deg = self.curriculum[self.curr_index]

class RandomScale(Transform):
    def __init__(self, lo, hi, cuda=False):
        super(RandomScale, self).__init__(cuda)
        self.lo = lo
        self.hi = hi

    def __call__(self):
        self.scale = np.random.rand()*(self.hi-self.lo)+self.lo
        transform = zoom(self.scale)
        return batch_compatible(transform)

    def invert(self):
        inverse_scale = 1.0/self.scale
        transform = zoom(inverse_scale)
        return batch_compatible(transform)

    def __eq__(self, other):
        return self.lo == other.lo and self.hi == other.hi

class Scale(Transform):
    def __init__(self, scale, cuda=False):
        super(Scale, self).__init__(cuda)
        self.scale = scale

    def __call__(self):
        transform = zoom(self.scale)
        return batch_compatible(transform)

    def invert(self):
        inverse_scale = 1.0/self.scale
        transform = zoom(inverse_scale)
        return batch_compatible(transform)

    def __eq__(self, other):
        return self.scale == other.scale

    def get_parameter(self):
        return {'scale': self.scale}

    def get_inverse_parameter(self):
        return {'scale': 1.0/self.scale}

class CurriculumScale(Scale):
    def __init__(self, curriculum, cuda=False):
        self.curriculum = curriculum
        self.curr_index = 0
        super(CurriculumScale, self).__init__(scale=self.curriculum[self.curr_index], cuda=cuda)

    def update_curriculum(self):
        self.curr_index += 1
        if self.curr_index >= len(self.curriculum)-1:
            self.curr_index = len(self.curriculum)-1
        self.scale = self.curriculum[self.curr_index]

class RandomTranslate(Transform):
    def __init__(self, hrange, vrange, cuda=False):
        super(RandomTranslate, self).__init__(cuda)
        self.hrange = hrange
        self.vrange = vrange

    def __call__(self):
        self.h = np.random.uniform(-self.hrange, self.hrange)
        self.v = np.random.uniform(-self.vrange, self.vrange)
        transform = translation(self.h, self.v)
        return batch_compatible(transform)

    def invert(self):
        inverse_h = -self.h
        inverse_v = -self.v
        transform = translation(inverse_h, inverse_v)
        return batch_compatible(transform)

    def __eq__(self, other):
        return self.hrange == other.hrange and self.vrange == other.vrange

class Translate(Transform):
    def __init__(self, h, v, cuda=False):
        super(Translate, self).__init__(cuda)
        self.h = h
        self.v = v

    def __call__(self):
        transform = translation(self.h, self.v)
        return batch_compatible(transform)

    def invert(self):
        inverse_h = -self.h
        inverse_v = -self.v
        transform = translation(inverse_h, inverse_v)
        return batch_compatible(transform)

    def __eq__(self, other):
        return self.h == other.h and self.v == other.v

    def get_parameter(self):
        return {'h': self.h, 'v': self.v}

    def get_inverse_parameter(self):
        return {'h': -self.h, 'v': -self.v}

class CurriculumTranslate(Translate):
    def __init__(self, curriculum, cuda=False):
        self.curriculum = curriculum
        self.curr_index = 0
        super(CurriculumTranslate, self).__init__(
            h=self.curriculum[self.curr_index][0], 
            v=self.curriculum[self.curr_index][1], cuda=cuda)

    def update_curriculum(self):
        self.curr_index += 1
        if self.curr_index >= len(self.curriculum)-1:
            self.curr_index = len(self.curriculum)-1
        self.h = self.curriculum[self.curr_index][0]
        self.v = self.curriculum[self.curr_index][1]

def flip_vertical(cuda=False):
    # hardcode this myself
    def transform(data):
        # data: (B, H, W)
        assert data.dim() == 3
        inv_index = torch.arange(data.size(1)-1, -1, -1).long()
        if cuda: inv_index = inv_index.cuda()
        data = data[:, inv_index]
        return data

    return batch_compatible(transform)

def flip_horizontal(cuda=False):
    # hardcode this myself
    def transform(data):
        # data: (B, H, W)
        assert data.dim() == 3
        inv_index = torch.arange(data.size(2)-1, -1, -1).long()
        if cuda: inv_index = inv_index.cuda()
        data = data[:, :, inv_index]
        return data

    return batch_compatible(transform)

class RandomFlip(Transform):
    def __init__(self, cuda=False):
        super(RandomFlip, self).__init__(cuda)

    def __call__(self):
        self.p = np.random.rand()
        if self.p < 0.5:
            transform = flip_vertical(cuda=self.cuda)
        else:
            transform = flip_horizontal(cuda=self.cuda)
        return batch_compatible(transform)

    def invert(self):
        inverse_p = self.p
        if self.p < 0.5:
            transform = flip_vertical(cuda=self.cuda)
        else:
            transform = flip_horizontal(cuda=self.cuda)
        return batch_compatible(transform)

class Invert(Transform):
    def __init__(self, cuda=False):
        super(Invert, self).__init__(cuda)

    def __call__(self):
        transform = lambda data: 1 - data
        return batch_compatible(transform)

    def invert(self):
        transform = lambda data: 1 - data
        return batch_compatible(transform)

class Identity(Transform):
    def __init__(self, cuda=False):
        super(Identity, self).__init__(cuda)

    def __call__(self):
        transform = lambda x: x
        return batch_compatible(transform)

    def invert(self):
        transform = lambda x: x
        return batch_compatible(transform)

    def __eq__(self, other):
        return True

    def get_parameter(self):
        return {}

    def get_inverse_parameter(self):
        return {}

class CurriculumIdentity(Identity):
    def __init__(self, cuda=False):
        self.curriculum = None
        super(CurriculumIdentity, self).__init__(cuda=cuda)

    def update_curriculum(self):
        pass

def place_subimage_in_background(bkdg_dim, rand=False):
    def transform(subimage):
        assert subimage.dim() == 3
        subimage_channels, subimage_height, subimage_width = subimage.size()
        assert subimage_height < bkdg_dim[0] and subimage_width < bkdg_dim[1]
        bkgd = torch.zeros((subimage_channels, bkdg_dim[0], bkdg_dim[1]))
        # get limits
        from_top_limit = bkdg_dim[0]-subimage_height+1
        from_left_limit = bkdg_dim[1]-subimage_width+1
        if rand:
            top = np.random.randint(0, from_top_limit)
            left = np.random.randint(0, from_left_limit)
        else:
            top = int(from_top_limit/2)
            left = int(from_left_limit/2)
        # place subimage inside background
        bkgd[:, top:top+subimage_height, left:left+subimage_width] += subimage
        return bkgd
    return batch_compatible(transform)


if __name__ == '__main__':
    import cv2
    from torchvision import datasets, transforms
    train_loader = torch.utils.data.DataLoader(
    datasets.MNIST(root='../../data', train=True, download=True,
                   transform=transforms.Compose([
                       transforms.ToTensor(),
                       # transforms.Normalize((0.1307,), (0.3081,))
                   ])), batch_size=1, shuffle=True, num_workers=4)



    for d in train_loader:
        orig = convert_image_np(d[0])
        translate_up = Translate(0.2, 0)()
        translate_down = Translate(-0.2, 0)()
        translate_left = Translate(0, 0.2)()
        translate_right = Translate(0, -0.2)()

       
        scale_small = Scale(1.7)()
        scale_large = Scale(0.6)()
        rotate_right = Rotate(45)()
        rotate_left = Rotate(-45)()
        

        d_ = place_subimage_in_background((64, 64))(d[0])
        d_num = convert_image_np(d_)
        cv2.imshow('img', d_num[0])
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        


        d_ = rotate_left(d_)
        d_ = convert_image_np(d_)
        cv2.imshow('img', d_[0])
        cv2.waitKey(0)
        cv2.destroyAllWindows()



        exit()
            

    """dummy_image = torch.from_numpy(img)
    dummy_image = dummy_image#.permute(0, 3,1,2)
    print(dummy_image.size())
    translate_up = Translate(0.2, 0)()
    translate_down = Translate(-0.2, 0)()
    translate_left = Translate(0, 0.2)()
    translate_right = Translate(0, -0.2)()

    translate_up = Translate(0.29, 0)()
    translate_down = Translate(-0.29, 0)()
    translate_left = Translate(0, 0.29)()
    translate_right = Translate(0, -0.29)()

    translate_up = Translate(0.2, 0)()
    translate_down = Translate(-0.2, 0)()
    translate_left = Translate(0, 0.2)()
    translate_right = Translate(0, -0.2)()
    scale_small = Scale(1.7)()
    scale_large = Scale(0.6)()
    rotate_right = Rotate(45)()
    dummy_image_transform = translate_down(dummy_image).numpy()
    cv2.imshow('img', dummy_image_transform)
    cv2.waitKey(0)
    cv2.destroyAllWindows()"""


#RandomFlip 
