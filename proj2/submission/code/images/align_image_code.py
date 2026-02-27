import math
import numpy as np
import matplotlib.pyplot as plt
import skimage.transform as sktr
from skimage.transform import ProjectiveTransform
from scipy.ndimage import map_coordinates

def get_points(im1, im2, mode='rectangle'):
    print('Select 4 corresponding points in each image.')
    print('Order: Top-left, Top-right, Bottom-right, Bottom-left')
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(im1)
    plt.title('Image 1 - Select 4 points')
    plt.axis('on')
    points1 = plt.ginput(4, timeout=0)
    plt.close()
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(im2)
    plt.title('Image 2 - Select 4 corresponding points')
    plt.axis('on')
    points2 = plt.ginput(4, timeout=0)
    plt.close()
    
    return points1, points2

def compute_homography(points1, points2):
    src = np.array(points1, dtype=np.float32)
    dst = np.array(points2, dtype=np.float32)
    
    transform = ProjectiveTransform()
    transform.estimate(src, dst)
    return transform

def apply_homography_alignment(im1, im2, points1, points2):
    transform = compute_homography(points1, points2)
    h2, w2 = im2.shape[:2]
    rows, cols = np.meshgrid(np.arange(h2), np.arange(w2), indexing='ij')
    coords = np.stack([cols.ravel(), rows.ravel()], axis=1)
    coords_transformed = transform.inverse(coords)
    coords_transformed = coords_transformed.reshape(h2, w2, 2)
    im1_aligned = np.zeros_like(im2)
    
    for channel in range(im1.shape[2]):
        im1_aligned[:, :, channel] = map_coordinates(
            im1[:, :, channel], 
            [coords_transformed[:, :, 1], coords_transformed[:, :, 0]], 
            order=1, 
            mode='constant', 
            cval=0
        )
    
    return im1_aligned, im2

def align_images(im1, im2):
    points1, points2 = get_points(im1, im2)
    im1_aligned, im2_aligned = apply_homography_alignment(im1, im2, points1, points2)
    return im1_aligned, im2_aligned

def recenter(im, r, c):
    R, C, _ = im.shape
    rpad = (int) (np.abs(2*r+1 - R))
    cpad = (int) (np.abs(2*c+1 - C))
    return np.pad(
        im, [(0 if r > (R-1)/2 else rpad, 0 if r < (R-1)/2 else rpad),
             (0 if c > (C-1)/2 else cpad, 0 if c < (C-1)/2 else cpad),
             (0, 0)], 'constant')

def find_centers(p1, p2):
    cx = np.round(np.mean([p1[0], p2[0]]))
    cy = np.round(np.mean([p1[1], p2[1]]))
    return cx, cy

def align_image_centers(im1, im2, pts):
    p1, p2, p3, p4 = pts
    h1, w1, b1 = im1.shape
    h2, w2, b2 = im2.shape
    
    cx1, cy1 = find_centers(p1, p2)
    cx2, cy2 = find_centers(p3, p4)

    im1 = recenter(im1, cy1, cx1)
    im2 = recenter(im2, cy2, cx2)
    return im1, im2

def rescale_images(im1, im2, pts):
    p1, p2, p3, p4 = pts
    len1 = np.sqrt((p2[1] - p1[1])**2 + (p2[0] - p1[0])**2)
    len2 = np.sqrt((p4[1] - p3[1])**2 + (p4[0] - p3[0])**2)
    dscale = len2/len1
    if dscale < 1:
        im1 = sktr.rescale(im1, dscale)
    else:
        im2 = sktr.rescale(im2, 1./dscale)
    return im1, im2

def rotate_im1(im1, im2, pts):
    p1, p2, p3, p4 = pts
    theta1 = math.atan2(-(p2[1] - p1[1]), (p2[0] - p1[0]))
    theta2 = math.atan2(-(p4[1] - p3[1]), (p4[0] - p3[0]))
    dtheta = theta2 - theta1
    im1 = sktr.rotate(im1, dtheta*180/np.pi)
    return im1, dtheta

def match_img_size(im1, im2):
    # Make images the same size
    h1, w1, c1 = im1.shape
    h2, w2, c2 = im2.shape
    if h1 < h2:
        im2 = im2[int(np.floor((h2-h1)/2.)) : -int(np.ceil((h2-h1)/2.)), :, :]
    elif h1 > h2:
        im1 = im1[int(np.floor((h1-h2)/2.)) : -int(np.ceil((h1-h2)/2.)), :, :]
    if w1 < w2:
        im2 = im2[:, int(np.floor((w2-w1)/2.)) : -int(np.ceil((w2-w1)/2.)), :]
    elif w1 > w2:
        im1 = im1[:, int(np.floor((w1-w2)/2.)) : -int(np.ceil((w1-w2)/2.)), :]
    assert im1.shape == im2.shape
    return im1, im2

def align_images_2point(im1, im2):
    """
    Original 2-point alignment method (kept for backward compatibility).
    """
    pts = get_points_2point(im1, im2)
    im1, im2 = align_image_centers(im1, im2, pts)
    im1, im2 = rescale_images(im1, im2, pts)
    im1, angle = rotate_im1(im1, im2, pts)
    im1, im2 = match_img_size(im1, im2)
    return im1, im2

def get_points_2point(im1, im2):
    """
    Original 2-point selection method (kept for backward compatibility).
    """
    print('Please select 2 points in each image for alignment.')
    plt.imshow(im1)
    p1, p2 = plt.ginput(2)
    plt.close()
    plt.imshow(im2)
    p3, p4 = plt.ginput(2)
    plt.close()
    return (p1, p2, p3, p4)