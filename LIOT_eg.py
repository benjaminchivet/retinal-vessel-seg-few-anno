import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from PIL import Image
import math
import torch
import torch.nn.functional as F

def distance_weight_binary_pattern(img):
	'''
	Modified version of LIOT https://github.com/TY-Shi/LIOT.
    Return LIOT (down, up, right, left) and LIOT reversed (down, up, right, left)
	'''
	pad_img = np.pad(img, ((8,8)), 'constant')
	Weight = pad_img.shape[0]
	Height = pad_img.shape[1]
	sum_map = np.zeros((img.shape[0], img.shape[1], 8)).astype(np.uint8)
	direction_map = np.zeros((img.shape[0], img.shape[1], 8)).astype(np.uint8)
	direction_map_reversed = np.zeros((img.shape[0], img.shape[1], 8)).astype(np.uint8)		

	for direction in range(0,4):
		for position in range(0,8):
			if direction == 0:#Down
				new_pad = pad_img[position + 9: Weight - 7 + position, 8:-8]
			elif direction==1:#Up
				new_pad = pad_img[7 - position:-1 * (9 + position), 8:-8]
			elif direction==2:#Right
				new_pad = pad_img[8:-8, position + 9:Height - 7 + position]
			elif direction==3:#Left
				new_pad = pad_img[8:-8, 7 - position:-1 * (9 + position)]

			tmp_map = img.astype(np.int64) - new_pad.astype(np.int64)
			tmp_map[tmp_map > 0] = 1
			tmp_map[tmp_map <= 0] = 0
			direction_map[:,:,position] = tmp_map * math.pow( 2, position)
			direction_map_reversed[:,:,position] = tmp_map * math.pow( 2, 7-position)

		sum_direction = np.sum(direction_map,2)
		sum_direction_reversed = np.sum(direction_map_reversed, 2)
		sum_map[:,:,direction] = sum_direction
		sum_map[:, :, 4 + direction] = sum_direction_reversed

	return sum_map

def hessian(inputs):
    """
    Compute the Hessian matrix at each pixel of an input image using Sobel filters.
	"""
    Gx = torch.tensor(([-1,0,1],[-2,0,2],[-1,0,1]), dtype = torch.float)
    Gy = torch.tensor(([1,2,1],[0,0,0],[-1,-2,-1]), dtype = torch.float)
        
    Gxxy = torch.stack((Gx,Gx,Gy))
    Gxxy = Gxxy.unsqueeze(1)
    Gxyy = torch.stack((Gx,Gy,Gy))
    Gxyy = Gxyy.unsqueeze(1)
    x = F.conv2d(inputs, weight = Gxxy, padding = 1, groups = 1)
    x = F.conv2d(x, weight = Gxyy, padding = 1, groups = 3)
    
    hessian = torch.stack((x[:,0,:,:],x[:,1,:,:],x[:,1,:,:],x[:,2,:,:]))
    hessian = hessian.squeeze(1).numpy()
    hessian = np.transpose(hessian,(1,2,0))
    hessian = hessian.reshape((inputs.shape[-2],inputs.shape[-1],2,2))
    
    return hessian

def max_v(hessian):
    """
    Compute the eigenvector per pixel associated with the highest eigenvalue of the Hessian matrix.
    """
    w, v = np.linalg.eigh(hessian)                                 # w:(n,m,2) v:(n,m,2,2)
    idx = np.argmax(w, axis=2)                                     # (n,m)
    I, J = np.ogrid[:np.shape(hessian)[0], :np.shape(hessian)[1]]  # I:(n,1), J:(1,m)

    return v[I, J, :, idx]                                         # (n,m,2)

def rotation_coords(angle):
    """
    Generate the first eight distinct points obtained by rotating
    the vertical points (0, i) by a given angle.
    """
    sin, cos = math.sin(angle), math.cos(angle)
    seen = set()
    angle_coords = []    
    i = 1

    while len(angle_coords) < 8:
        x = int(round(-i * sin))    # rotation of (0,i): ( -i*sin, i*cos )
        y = int(round( i * cos))
        pt = (x, y)
        if pt not in seen:
            seen.add(pt)
            angle_coords.append(pt)
        i += 1

    return np.array(angle_coords)

def make_offset_dict():
    """
    Generate a dict angle:coords
    """
    angle_list = np.round(np.linspace(-np.pi, np.pi, 1000), 2).astype('float32')
    offset_dict = {}

    for angle in angle_list:
        angle_coords = rotation_coords(angle)
        offset_dict[angle] = angle_coords

    return offset_dict

def liot_ev(img, max_v, offset_dict):
    """
    Compute LIOT and LIOT reversed for the eigenvectors
    """
    keys = np.array(sorted(offset_dict.keys()), dtype=np.float32)      # (M,)
    offsets = np.stack([offset_dict[k] for k in keys], axis=0)         # (M,8,2)
    theta = np.arctan2(max_v[...,1], max_v[...,0])                     # (n,m)
    theta = np.round(theta, 2).astype(np.float32)                      # (n,m)
    idx = np.clip(np.searchsorted(keys, theta))

    off = offsets[idx]                                                 # (n,m,8,2)
    dx_offs = off[...,0]                                               # (n,m,8)
    dy_offs = off[...,1]                                               # (n,m,8)

    n,m = img.shape
    I, J = np.ogrid[:n, :m]                                            # I:(n,1), J:(1,m)
    ii = np.clip(I[...,None] + dx_offs, 0, n-1)                        # (n,m,8)
    jj = np.clip(J[...,None] + dy_offs, 0, m-1)                        # (n,m,8)

    center = img[...,None]
    cmp = center > img[ii, jj]                                         # (n,m,8)

    bits = 2**np.arange(8, dtype=np.uint8)
    codes = (cmp * bits).sum(axis=2).astype(np.uint8)                  # (n,m)
    codes_reversed = (cmp * bits[::-1]).sum(axis=2).astype(np.uint8)   # (n,m)
    return codes, codes_reversed

def load_and_save(image_path, save_path):
    """
    Load an image, compute the LIOT transformations, and save the concatenation:
    (vp, down, up, right, left, vp reversed,
    down reversed, up reversed, right reversed, left reversed)
    """
    image = np.array(Image.open(image_path))
    gray_image = image[..., 1] # commonly used to convert retinal data sets to grayscale
    torch_image = torch.from_numpy(gray_image).unsqueeze(0).unsqueeze(0).float()
    hessian_image = hessian(torch_image)
    max_v_image = max_v(hessian_image)

    liot_image = distance_weight_binary_pattern(gray_image)
    liot_ev_image = liot_ev(gray_image, max_v_image, make_offset_dict())

    liot_concatenation = np.concatenate([                                           # (n,m,10)
    liot_ev_image[0][..., None],
    liot_image[..., :4],
    liot_ev_image[1][..., None],
    liot_image[..., 4:]     
    ], axis=-1)
                                     
    np.save(save_path, liot_concatenation.transpose(2, 0, 1))                       # (10,n,m)            
    
    return None 

def main(input_dir, output_dir):
    
    print("Processing images...")
    for filename in os.listdir(input_dir):
        
        filename_no_ext, _ = os.path.splitext(filename)
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename_no_ext+"_liot_eg.npy")
        
        load_and_save(input_path, output_path)
    
    print(f"Processed images from {input_dir} and saved results to {output_dir}")

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Process images from an input directory and save results to an output directory.")
    parser.add_argument("input_dir", help="Path to the directory containing input images.")
    parser.add_argument("output_dir", help="Path to the directory where processed images will be saved.")
    
    args = parser.parse_args()
    main(args.input_dir, args.output_dir)